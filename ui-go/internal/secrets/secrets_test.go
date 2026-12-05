package secrets

import (
	"context"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/geocine/aitoolkit/internal/state"
)

func open(t *testing.T) context.Context {
	t.Helper()
	if err := state.Open(filepath.Join(t.TempDir(), "aitk_go.db")); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { state.DB.Close() })
	t.Setenv(LaunchEnv, "")
	return context.Background()
}

func TestCheckName(t *testing.T) {
	for _, ok := range []string{"WANDB_API_KEY", "CIVITAI_TOKEN", "MY_KEY_2", "_X"} {
		if err := CheckName(ok); err != nil {
			t.Errorf("%s refused: %v", ok, err)
		}
	}
	for _, bad := range []string{"", "lower", "1ABC", "A-B", "PATH", "LD_PRELOAD", "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "AITK_SECRETS",
		"AI_TOOLKIT_AUTH", "HF_TOKEN", "HF_ENDPOINT", "HTTPS_PROXY", "SSL_CERT_FILE", "RUNPOD_API_KEY", strings.Repeat("A", 65)} {
		if CheckName(bad) == nil {
			t.Errorf("%q allowed", bad)
		}
	}
}

func TestSaveListDelete(t *testing.T) {
	ctx := open(t)
	if err := Set(ctx, "WANDB_API_KEY", "wandb-secret-1"); err != nil {
		t.Fatal(err)
	}
	if err := Set(ctx, "CIVITAI_TOKEN", "civ-2"); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []struct{ n, v string }{{"PATH", "x"}, {"OK_NAME", ""}, {"OK_NAME", "a\nb"}, {"OK_NAME", strings.Repeat("x", MaxValue+1)}} {
		if Set(ctx, bad.n, bad.v) == nil {
			t.Errorf("saved %q=%q", bad.n, bad.v)
		}
	}
	names, err := Names(ctx)
	if err != nil || !slices.Equal(names, []string{"CIVITAI_TOKEN", "WANDB_API_KEY"}) {
		t.Fatalf("names %v %v", names, err)
	}
	vals, err := Values(ctx, []string{"WANDB_API_KEY"})
	if err != nil || len(vals) != 1 || vals["WANDB_API_KEY"] != "wandb-secret-1" {
		t.Fatalf("values %v %v", vals, err)
	}
	if _, err := Values(ctx, []string{"NOPE"}); err == nil || !strings.Contains(err.Error(), "NOPE") {
		t.Fatalf("unknown name: %v", err)
	}
	if ok, err := Delete(ctx, "CIVITAI_TOKEN"); !ok || err != nil {
		t.Fatal(ok, err)
	}
	if ok, _ := Delete(ctx, "CIVITAI_TOKEN"); ok {
		t.Fatal("deleted twice")
	}
}

// A pushed value wins over the launch's env, which wins over AITK_SECRETS; a
// refused name is dropped wherever it came from.
func TestEnvPrecedence(t *testing.T) {
	ctx := open(t)
	enc, _ := Encode(map[string]string{"A_KEY": "from-launch", "B_KEY": "from-launch", "C_KEY": "from-launch", "PATH": "/evil"})
	t.Setenv(LaunchEnv, enc)
	if err := Set(ctx, "C_KEY", "pushed"); err != nil {
		t.Fatal(err)
	}
	state.DB.ExecContext(ctx, `INSERT INTO settings (key, value) VALUES ('secret.env.LD_PRELOAD', '/evil.so')`)
	got, err := Env(ctx, []string{"B_KEY=launch-env", "C_KEY=launch-env"})
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"A_KEY=from-launch", "C_KEY=pushed"}; !slices.Equal(got, want) {
		t.Fatalf("env %v, want %v", got, want)
	}
}
