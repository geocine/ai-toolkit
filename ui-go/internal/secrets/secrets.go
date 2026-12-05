// Package secrets keeps the user's own secret environment variables (a
// Weights & Biases key, a Civitai token, ...): sealed by the vault as
// settings secret.env.<NAME>, never read back through the API, and handed to
// every training and caption job as environment variables.
//
// A GPU server gets them two ways: at launch in AITK_SECRETS (copy_secrets),
// or later pushed into its own store (POST /v1/machines/{id}/secrets). A
// pushed value wins over the launch's env, which wins over AITK_SECRETS.
package secrets

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"slices"
	"strings"

	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// Prefix is the settings key of a secret: Prefix + name.
const Prefix = "secret.env."

// LaunchEnv is the variable a GPU server's launch carries them in: base64url
// of a JSON object {name: value} (a charset every provider accepts).
const LaunchEnv = "AITK_SECRETS"

// MaxValue is the longest value kept.
const MaxValue = 4096

var nameRule = regexp.MustCompile(`^[A-Z_][A-Z0-9_]{0,63}$`)

// CheckName: nil when name may be a secret. Names the toolkit, Python, CUDA,
// the loader or the launch itself read are refused, so a secret can't change
// how a job runs, only what it may reach.
func CheckName(name string) error {
	if !nameRule.MatchString(name) {
		return v1api.Errorf(v1api.CodeInvalidRequest, fmt.Sprintf("%q isn't an environment variable name: use capitals, digits and _ (WANDB_API_KEY)", name))
	}
	switch name {
	case "PATH", "HOME", "PWD", "SHELL", "USER", "LANG", "TMPDIR", "TZ", "PORT", "PUBLIC_IPADDR",
		"IS_AI_TOOLKIT_UI", "MODELS_PATH", "HUGGING_FACE_HUB_TOKEN", "OPEN_BUTTON_PORT":
		return reserved(name)
	}
	for _, p := range []string{"AITK_", "AI_TOOLKIT_", "HF_", "LD_", "DYLD_", "PYTHON", "CUDA_", "NVIDIA_", "NCCL_", "TORCH", "PYTORCH_", "LC_",
		"RUNPOD_", "VAST_", "QUICKPOD_", "CONTAINER_", "SSL_", "REQUESTS_", "CURL_", "HTTP_", "HTTPS_", "NO_PROXY", "ALL_PROXY"} {
		if strings.HasPrefix(name, p) {
			return reserved(name)
		}
	}
	return nil
}

func reserved(name string) error {
	return v1api.Errorf(v1api.CodeInvalidRequest, fmt.Sprintf("%s is read by the toolkit, Python, CUDA or the GPU server itself, so it can't be a secret (the Hugging Face token has its own place)", name))
}

// Names lists the saved secrets' names, sorted. It reads keys only, so it
// works while the vault is sealed.
func Names(ctx context.Context) ([]string, error) {
	rows, err := state.DB.QueryContext(ctx, `SELECT key FROM settings WHERE key LIKE ? ORDER BY key`, Prefix+"%")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []string{}
	for rows.Next() {
		var k string
		if err := rows.Scan(&k); err != nil {
			return nil, err
		}
		out = append(out, strings.TrimPrefix(k, Prefix))
	}
	return out, rows.Err()
}

// Set saves (or replaces) a secret.
func Set(ctx context.Context, name, value string) error {
	if err := CheckName(name); err != nil {
		return err
	}
	if value == "" {
		return v1api.Errorf(v1api.CodeInvalidRequest, "value is empty")
	}
	if len(value) > MaxValue {
		return v1api.Errorf(v1api.CodeInvalidRequest, fmt.Sprintf("value is longer than %d bytes", MaxValue))
	}
	if strings.ContainsAny(value, "\x00\r\n") {
		return v1api.Errorf(v1api.CodeInvalidRequest, "value has a line break or NUL; an environment variable can't carry it")
	}
	return state.SetSetting(ctx, Prefix+name, value)
}

// Delete removes a secret; false when there was none.
func Delete(ctx context.Context, name string) (bool, error) {
	res, err := state.DB.ExecContext(ctx, `DELETE FROM settings WHERE key = ?`, Prefix+name)
	if err != nil {
		return false, err
	}
	n, _ := res.RowsAffected()
	return n > 0, nil
}

// Values reads the named secrets (every saved one when names is nil). A
// name that isn't saved is an error naming it.
func Values(ctx context.Context, names []string) (map[string]string, error) {
	if names == nil {
		var err error
		if names, err = Names(ctx); err != nil {
			return nil, err
		}
	}
	out := make(map[string]string, len(names))
	for _, n := range names {
		v, ok, err := state.Setting(ctx, Prefix+n)
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, v1api.Errorf(v1api.CodeInvalidRequest, fmt.Sprintf("no secret named %s is saved on this server (see Secrets)", n))
		}
		out[n] = v
	}
	return out, nil
}

// Encode is the AITK_SECRETS value for vals.
func Encode(vals map[string]string) (string, error) {
	b, err := json.Marshal(vals)
	if err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(b), nil
}

func decode(v string) (map[string]string, error) {
	b, err := base64.RawURLEncoding.DecodeString(strings.TrimSpace(v))
	if err != nil {
		return nil, err
	}
	var out map[string]string
	return out, json.Unmarshal(b, &out)
}

// Env is what a job adds to environ: the launch's AITK_SECRETS, then the
// saved ones. A name environ already sets (the launch's own env) is skipped
// for AITK_SECRETS; a saved (pushed) one replaces it. Names CheckName refuses
// are dropped, whoever wrote them. Errors are logged by the caller and never
// stop a job.
func Env(ctx context.Context, environ []string) ([]string, error) {
	has := map[string]bool{}
	for _, kv := range environ {
		if k, _, ok := strings.Cut(kv, "="); ok {
			has[k] = true
		}
	}
	vals := map[string]string{}
	var errs []string
	if raw := os.Getenv(LaunchEnv); strings.TrimSpace(raw) != "" {
		launched, err := decode(raw)
		if err != nil {
			errs = append(errs, LaunchEnv+" can't be read: "+err.Error())
		}
		for k, v := range launched {
			if !has[k] {
				vals[k] = v
			}
		}
	}
	if state.DB != nil {
		saved, err := Values(ctx, nil)
		if err != nil {
			errs = append(errs, "saved secrets: "+err.Error())
		}
		for k, v := range saved {
			vals[k] = v
		}
	}
	names := make([]string, 0, len(vals))
	for k := range vals {
		if CheckName(k) == nil && !strings.ContainsAny(vals[k], "\x00") {
			names = append(names, k)
		}
	}
	slices.Sort(names)
	out := make([]string, 0, len(names))
	for _, k := range names {
		out = append(out, k+"="+vals[k])
	}
	if len(errs) > 0 {
		return out, fmt.Errorf("%s", strings.Join(errs, "; "))
	}
	return out, nil
}
