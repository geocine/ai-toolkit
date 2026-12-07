package provision

// Launch profiles: saved launch settings (image, disk, storage to copy, when
// done, environment variables) a launch starts from (POST /v1/machines
// {profile_id}). Not "templates": /v1/templates are training configs and
// QuickPod has templates of its own. Secret env values are write-only like
// provider keys: stored in the fork database, never listed, read back only by
// POST .../reveal.

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/v1api"
	"github.com/geocine/aitoolkit/internal/vault"
)

// SettingDefaultProfile holds the id of the profile the studio preselects.
// A launch without profile_id never uses it: agents get what they send.
const SettingDefaultProfile = "launch_profile_default"

// ProfileSpec is what a profile sets on a launch; nil fields leave the
// launch's own default.
type ProfileSpec struct {
	Image          *string   `json:"image,omitempty"`
	DiskGB         *int      `json:"disk_gb,omitempty"`
	GPUCount       *int      `json:"gpu_count,omitempty"`   // RunPod
	Cloud          *string   `json:"cloud,omitempty"`       // RunPod: secure | community
	TemplateID     *string   `json:"template_id,omitempty"` // QuickPod
	WhenDone       *WhenDone `json:"when_done,omitempty"`
	CopyRemote     *string   `json:"copy_remote,omitempty"` // "" = no storage, even with a default remote
	CopyHFToken    *bool     `json:"copy_hf_token,omitempty"`
	CopyNotify     *bool     `json:"copy_notify,omitempty"`
	SelfDestroyKey *bool     `json:"self_destroy_key,omitempty"`
	LimitH         *float64  `json:"limit_h,omitempty"`
	LimitAction    *WhenDone `json:"limit_action,omitempty"`
	IdleMin        *int      `json:"idle_min,omitempty"`
	IdleAction     *WhenDone `json:"idle_action,omitempty"`
	StallMin       *int      `json:"stall_min,omitempty"`
	StallStop      *bool     `json:"stall_stop,omitempty"`
}

// ProfileEnv is one variable as listed: a secret's value is never shown.
type ProfileEnv struct {
	Name   string  `json:"name"`
	Value  *string `json:"value"` // nil for a secret
	Secret bool    `json:"secret"`
}

// Profile is a saved profile as the API shows it.
type Profile struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	ProfileSpec
	Env []ProfileEnv `json:"env"`
	// Warnings: providers this profile's env can't launch on as it is
	// (QuickPod's value charset, Vast's 256 characters per value, …).
	Warnings  []string  `json:"warnings"`
	Default   bool      `json:"default"`
	CreatedAt time.Time `json:"created_at"`
	UpdatedAt time.Time `json:"updated_at"`
}

// ProfileInput creates or replaces a profile (PUT replaces every field).
// An env entry with secret true and no value keeps the stored value.
type ProfileInput struct {
	Name string `json:"name"`
	ProfileSpec
	Env []struct {
		Name   string  `json:"name"`
		Value  *string `json:"value"`
		Secret bool    `json:"secret"`
	} `json:"env"`
}

type storedEnv struct {
	Value  string `json:"value"`
	Secret bool   `json:"secret"`
}

type profileRow struct {
	id, name         string
	spec             ProfileSpec
	env              map[string]storedEnv
	created, updated int64
}

func profileInvalid(format string, a ...any) error {
	return v1api.Errorf(v1api.CodeInvalidRequest, fmt.Sprintf(format, a...))
}

// validate checks in against the launch's own rules and resolves the env
// against old (the stored values secrets keep).
func (in ProfileInput) validate(ctx context.Context, old map[string]storedEnv) (map[string]storedEnv, error) {
	name := strings.TrimSpace(in.Name)
	if name == "" || len(name) > 64 {
		return nil, profileInvalid("name must be 1 to 64 characters")
	}
	s := in.ProfileSpec
	if s.Image != nil && strings.TrimSpace(*s.Image) == "" {
		return nil, profileInvalid("image is empty (leave it out for the default image)")
	}
	if s.DiskGB != nil && (*s.DiskGB < 20 || *s.DiskGB > 2000) {
		return nil, profileInvalid("disk_gb must be 20 to 2000")
	}
	if s.GPUCount != nil && (*s.GPUCount < 1 || *s.GPUCount > 8) {
		return nil, profileInvalid("gpu_count must be 1 to 8")
	}
	if s.Cloud != nil && *s.Cloud != "secure" && *s.Cloud != "community" {
		return nil, profileInvalid(`cloud must be "secure" or "community"`)
	}
	if s.WhenDone != nil && !slices.Contains([]WhenDone{WhenKeep, WhenStop, WhenDestroy}, *s.WhenDone) {
		return nil, profileInvalid("when_done must be keep, stop or destroy")
	}
	for _, a := range []*WhenDone{s.LimitAction, s.IdleAction} {
		if a != nil && *a != WhenStop && *a != WhenDestroy {
			return nil, profileInvalid("limit_action and idle_action must be stop or destroy")
		}
	}
	if s.LimitH != nil && (*s.LimitH < 0 || *s.LimitH > 720) {
		return nil, profileInvalid("limit_h must be 0 to 720 hours")
	}
	for _, n := range []*int{s.IdleMin, s.StallMin} {
		if n != nil && (*n < 0 || *n > 10080) {
			return nil, profileInvalid("idle_min and stall_min must be 0 to 10080 minutes")
		}
	}
	if s.CopyRemote != nil && *s.CopyRemote != "" {
		r, err := remote.Get(ctx, *s.CopyRemote)
		if err != nil {
			return nil, err
		}
		if r == nil {
			return nil, profileInvalid("there is no storage named %s", *s.CopyRemote)
		}
	}
	env := map[string]storedEnv{}
	for _, e := range in.Env {
		k := strings.TrimSpace(e.Name)
		if _, dup := env[k]; dup {
			return nil, profileInvalid("env %s is listed twice", k)
		}
		if err := CheckEnvName(k); err != nil {
			return nil, err
		}
		switch {
		case e.Value != nil:
			if strings.ContainsAny(*e.Value, "\x00\n\r") {
				return nil, profileInvalid("env %s must be one line", k)
			}
			env[k] = storedEnv{Value: *e.Value, Secret: e.Secret}
		case e.Secret && old[k].Secret:
			env[k] = old[k] // a secret left blank keeps its value
		default:
			return nil, profileInvalid("env %s needs a value", k)
		}
	}
	if len(env) > 40 {
		return nil, profileInvalid("a profile holds at most 40 variables")
	}
	return env, nil
}

// warnings runs each enabled provider's env limits over env.
func profileWarnings(env map[string]storedEnv) []string {
	plain := make(map[string]string, len(env))
	for k, v := range env {
		plain[k] = v.Value
	}
	out := []string{}
	for _, k := range Enabled() {
		c, ok := Lookup(k)
		if !ok {
			continue
		}
		if err := checkEnvLimits(k, c.Info().Caps, plain); err != nil {
			msg := err.Error()
			if _, m, _, ok := V1(err); ok {
				msg = m
			}
			out = append(out, msg)
		}
	}
	return out
}

func (r profileRow) view(dflt string) Profile {
	p := Profile{ID: r.id, Name: r.name, ProfileSpec: r.spec, Env: []ProfileEnv{}, Warnings: profileWarnings(r.env),
		Default: r.id == dflt, CreatedAt: state.Time(r.created), UpdatedAt: state.Time(r.updated)}
	names := make([]string, 0, len(r.env))
	for k := range r.env {
		names = append(names, k)
	}
	slices.Sort(names)
	for _, k := range names {
		e := ProfileEnv{Name: k, Secret: r.env[k].Secret}
		if !e.Secret {
			v := r.env[k].Value
			e.Value = &v
		}
		p.Env = append(p.Env, e)
	}
	return p
}

func scanProfile(row interface{ Scan(...any) error }) (profileRow, error) {
	var r profileRow
	var spec, env string
	if err := row.Scan(&r.id, &r.name, &spec, &env, &r.created, &r.updated); err != nil {
		return r, err
	}
	if err := json.Unmarshal([]byte(spec), &r.spec); err != nil {
		return r, err
	}
	env, err := vault.OpenValue(vault.AAD("launch_profiles", "env", r.id), env)
	if err != nil {
		return r, err
	}
	if err := json.Unmarshal([]byte(env), &r.env); err != nil {
		return r, err
	}
	if r.env == nil {
		r.env = map[string]storedEnv{}
	}
	return r, nil
}

const profileCols = `id, name, spec, env, created_ms, updated_ms`

func getProfile(ctx context.Context, idOrName string) (profileRow, error) {
	r, err := scanProfile(state.DB.QueryRowContext(ctx, `SELECT `+profileCols+` FROM launch_profiles WHERE id = ? OR name = ? LIMIT 1`, idOrName, idOrName))
	if errors.Is(err, sql.ErrNoRows) {
		return r, v1api.Errorf(v1api.CodeNotFound, "launch profile not found")
	}
	return r, err
}

func defaultProfile(ctx context.Context) string {
	v, _, _ := state.Setting(ctx, SettingDefaultProfile)
	return v
}

// WorkerTemplate is the template every studio starts with: the AI Toolkit
// worker image as the studio recommends it for each host (no image of its
// own), and nothing else set. It is made once and made the default; one the
// user deletes or renames stays that way.
const WorkerTemplate = "AI Toolkit worker"

// settingWorkerSeeded marks that WorkerTemplate was made here once.
const settingWorkerSeeded = "launch_profile_worker_seeded"

func seedWorkerTemplate(ctx context.Context) {
	if os.Getenv("AITK_MODE") == "worker" { // a GPU server: the studio holds the templates
		return
	}
	if _, done, err := state.Setting(ctx, settingWorkerSeeded); err != nil || done {
		return
	}
	p, err := CreateProfile(ctx, ProfileInput{Name: WorkerTemplate})
	if err == nil && defaultProfile(ctx) == "" {
		err = state.SetSetting(ctx, SettingDefaultProfile, p.ID)
	}
	if err != nil && !strings.Contains(err.Error(), "already") {
		log.Printf("templates: making %q: %v", WorkerTemplate, err)
		return
	}
	if err := state.SetSetting(ctx, settingWorkerSeeded, "1"); err != nil {
		log.Printf("templates: %v", err)
	}
}

// ListProfiles returns every profile by name, and the default's id ("" = none).
func ListProfiles(ctx context.Context) ([]Profile, string, error) {
	seedWorkerTemplate(ctx)
	rows, err := state.DB.QueryContext(ctx, `SELECT `+profileCols+` FROM launch_profiles ORDER BY name`)
	if err != nil {
		return nil, "", err
	}
	defer rows.Close()
	dflt := defaultProfile(ctx)
	out := []Profile{}
	found := false
	for rows.Next() {
		r, err := scanProfile(rows)
		if err != nil {
			return nil, "", err
		}
		found = found || r.id == dflt
		out = append(out, r.view(dflt))
	}
	if !found {
		dflt = ""
	}
	return out, dflt, rows.Err()
}

// GetProfile returns one profile by id or name.
func GetProfile(ctx context.Context, idOrName string) (Profile, error) {
	r, err := getProfile(ctx, idOrName)
	if err != nil {
		return Profile{}, err
	}
	return r.view(defaultProfile(ctx)), nil
}

func uniqueName(err error) error {
	if err != nil && strings.Contains(err.Error(), "UNIQUE constraint failed") {
		return v1api.Errorf(v1api.CodeConflict, "a launch profile with that name already exists")
	}
	return err
}

// sealEnv is a profile's variables as stored: sealed by the vault (they hold
// secret values), bound to its row.
func sealEnv(id string, env map[string]storedEnv) (string, error) {
	b, err := json.Marshal(env)
	if err != nil {
		return "", err
	}
	return vault.Seal(vault.AAD("launch_profiles", "env", id), string(b))
}

// CreateProfile stores a new profile.
func CreateProfile(ctx context.Context, in ProfileInput) (Profile, error) {
	env, err := in.validate(ctx, nil)
	if err != nil {
		return Profile{}, err
	}
	now := state.NowMs()
	r := profileRow{id: state.NewID("lp"), name: strings.TrimSpace(in.Name), spec: in.ProfileSpec, env: env, created: now, updated: now}
	spec, _ := json.Marshal(r.spec)
	envJSON, err := sealEnv(r.id, r.env)
	if err != nil {
		return Profile{}, err
	}
	_, err = state.DB.ExecContext(ctx, `INSERT INTO launch_profiles (`+profileCols+`) VALUES (?, ?, ?, ?, ?, ?)`,
		r.id, r.name, string(spec), envJSON, now, now)
	if err != nil {
		return Profile{}, uniqueName(err)
	}
	return r.view(defaultProfile(ctx)), nil
}

// UpdateProfile replaces every field of a profile; a secret sent without a
// value keeps the stored one.
func UpdateProfile(ctx context.Context, id string, in ProfileInput) (Profile, error) {
	old, err := getProfile(ctx, id)
	if err != nil {
		return Profile{}, err
	}
	env, err := in.validate(ctx, old.env)
	if err != nil {
		return Profile{}, err
	}
	old.name, old.spec, old.env, old.updated = strings.TrimSpace(in.Name), in.ProfileSpec, env, state.NowMs()
	spec, _ := json.Marshal(old.spec)
	envJSON, err := sealEnv(old.id, old.env)
	if err != nil {
		return Profile{}, err
	}
	_, err = state.DB.ExecContext(ctx, `UPDATE launch_profiles SET name = ?, spec = ?, env = ?, updated_ms = ? WHERE id = ?`,
		old.name, string(spec), envJSON, old.updated, old.id)
	if err != nil {
		return Profile{}, uniqueName(err)
	}
	return old.view(defaultProfile(ctx)), nil
}

// DeleteProfile removes a profile (and the default, when it was that one).
func DeleteProfile(ctx context.Context, id string) error {
	r, err := getProfile(ctx, id)
	if err != nil {
		return err
	}
	if _, err := state.DB.ExecContext(ctx, `DELETE FROM launch_profiles WHERE id = ?`, r.id); err != nil {
		return err
	}
	if defaultProfile(ctx) == r.id {
		return deleteSetting(ctx, SettingDefaultProfile)
	}
	return nil
}

// SetDefaultProfile makes id the studio's preselected profile; "" clears it.
func SetDefaultProfile(ctx context.Context, id string) error {
	if id == "" {
		return deleteSetting(ctx, SettingDefaultProfile)
	}
	r, err := getProfile(ctx, id)
	if err != nil {
		return err
	}
	return state.SetSetting(ctx, SettingDefaultProfile, r.id)
}

// RevealProfile returns every env value, secrets included, to copy them.
func RevealProfile(ctx context.Context, id string) (map[string]string, error) {
	r, err := getProfile(ctx, id)
	if err != nil {
		return nil, err
	}
	out := make(map[string]string, len(r.env))
	for k, v := range r.env {
		out[k] = v.Value
	}
	return out, nil
}

// ApplyProfile fills req from profile id; the caller then decodes the
// request body over it, so a key the request sends wins and a key it leaves
// out keeps the profile's value. It reports whether the profile set
// copy_remote (then the server's default storage must not replace it).
func ApplyProfile(ctx context.Context, id string, req *LaunchRequest) (setsRemote bool, err error) {
	r, err := getProfile(ctx, id)
	if err != nil {
		return false, err
	}
	s := r.spec
	if s.Image != nil {
		req.Image = *s.Image
	}
	if s.DiskGB != nil {
		req.DiskGB = *s.DiskGB
	}
	if s.GPUCount != nil {
		req.GPUCount = *s.GPUCount
	}
	if s.Cloud != nil {
		req.Cloud = *s.Cloud
	}
	if s.TemplateID != nil {
		req.TemplateID = *s.TemplateID
	}
	if s.WhenDone != nil {
		req.WhenDone = *s.WhenDone
	}
	if s.CopyRemote != nil {
		req.CopyRemote = *s.CopyRemote
	}
	if s.CopyHFToken != nil {
		req.CopyHFToken = *s.CopyHFToken
	}
	if s.CopyNotify != nil {
		req.CopyNotify = *s.CopyNotify
	}
	if s.SelfDestroyKey != nil {
		req.SelfDestroyKey = *s.SelfDestroyKey
	}
	if s.LimitH != nil {
		req.LimitH = *s.LimitH
	}
	if s.LimitAction != nil {
		req.LimitAction = *s.LimitAction
	}
	if s.IdleMin != nil {
		req.IdleMin = *s.IdleMin
	}
	if s.IdleAction != nil {
		req.IdleAction = *s.IdleAction
	}
	if s.StallMin != nil {
		req.StallMin = *s.StallMin
	}
	if s.StallStop != nil {
		req.StallStop = *s.StallStop
	}
	if len(r.env) > 0 {
		req.Env = make(map[string]string, len(r.env))
		for k, v := range r.env {
			req.Env[k] = v.Value
		}
	}
	req.ProfileID = r.id
	return s.CopyRemote != nil, nil
}
