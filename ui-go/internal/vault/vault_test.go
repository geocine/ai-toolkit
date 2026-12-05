package vault_test

import (
	"context"
	"encoding/base64"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/vault"
)

const secretValue = "hf_supersecretvalue123"

// fixture is a fork database with secrets stored before the vault existed.
func fixture(t *testing.T) (dir, dbPath string) {
	t.Helper()
	dir = t.TempDir()
	dbPath = filepath.Join(dir, "aitk_go.db")
	if err := state.Open(dbPath); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { vault.Close(); state.DB.Close() })
	ctx := context.Background()
	for _, q := range []string{
		`INSERT INTO settings (key, value) VALUES ('secret.hf_token', '` + secretValue + `')`,
		`INSERT INTO settings (key, value) VALUES ('provision.key.runpod', 'rpa_` + secretValue + `')`,
		`INSERT INTO settings (key, value) VALUES ('plain.thing', 'not a secret')`,
		`INSERT INTO remotes (id, name, kind, config, secret, created_at) VALUES ('rem_1', 's3', 's3', '{}', '{"secret_access_key":"` + secretValue + `"}', 1)`,
	} {
		if _, err := state.DB.ExecContext(ctx, q); err != nil {
			t.Fatal(err)
		}
	}
	return dir, dbPath
}

// rawContains reports whether the database file (and its WAL) still holds s.
func rawContains(t *testing.T, dbPath, s string) bool {
	t.Helper()
	for _, p := range []string{dbPath, dbPath + "-wal"} {
		b, err := os.ReadFile(p)
		if err == nil && strings.Contains(string(b), s) {
			return true
		}
	}
	return false
}

func setEnv(t *testing.T, v string) { t.Setenv(vault.EnvKey, v) }

func TestSealsLegacySecretsAndScrubs(t *testing.T) {
	setEnv(t, "")
	dir, dbPath := fixture(t)
	ctx := context.Background()
	// before: the plain value is in the file
	state.DB.ExecContext(ctx, `PRAGMA wal_checkpoint(TRUNCATE)`)
	if !rawContains(t, dbPath, secretValue) {
		t.Fatal("fixture: expected the plain secret in the database file")
	}
	keyFile := filepath.Join(dir, vault.KeyFileName)
	if err := vault.Open(ctx, state.DB, keyFile); err != nil {
		t.Fatal(err)
	}
	st := vault.Current(ctx)
	if st.State != vault.StateOpen || st.KeySource != "file" || st.Unencrypted != 0 {
		t.Fatalf("status: %+v", st)
	}
	if _, err := os.Stat(keyFile); err != nil {
		t.Fatalf("key file: %v", err)
	}
	if rawContains(t, dbPath, secretValue) {
		t.Fatal("the plain secret is still in the database file after sealing")
	}
	// reads still give the value; a plain setting is untouched
	if v, _, err := state.Setting(ctx, "secret.hf_token"); err != nil || v != secretValue {
		t.Fatalf("hf token: %q %v", v, err)
	}
	var plain string
	state.DB.QueryRowContext(ctx, `SELECT value FROM settings WHERE key = 'plain.thing'`).Scan(&plain)
	if plain != "not a secret" {
		t.Fatalf("plain setting changed: %q", plain)
	}
	// a new write is sealed
	if err := state.SetSetting(ctx, "provision.key.vast", "vast-"+secretValue); err != nil {
		t.Fatal(err)
	}
	var raw string
	state.DB.QueryRowContext(ctx, `SELECT value FROM settings WHERE key = 'provision.key.vast'`).Scan(&raw)
	if !vault.IsSealed(raw) || strings.Contains(raw, secretValue) {
		t.Fatalf("stored: %q", raw)
	}
}

func TestSealedValueBoundToItsRow(t *testing.T) {
	setEnv(t, "")
	dir, _ := fixture(t)
	ctx := context.Background()
	if err := vault.Open(ctx, state.DB, filepath.Join(dir, vault.KeyFileName)); err != nil {
		t.Fatal(err)
	}
	// copy the sealed HF token into the RunPod key's row
	var raw string
	state.DB.QueryRowContext(ctx, `SELECT value FROM settings WHERE key = 'secret.hf_token'`).Scan(&raw)
	state.DB.ExecContext(ctx, `UPDATE settings SET value = ? WHERE key = 'provision.key.runpod'`, raw)
	if _, _, err := state.Setting(ctx, "provision.key.runpod"); err == nil {
		t.Fatal("a sealed value moved to another row opened")
	}
}

func TestMovesOntoEnvKeyAndNeverRecreates(t *testing.T) {
	setEnv(t, "")
	dir, dbPath := fixture(t)
	ctx := context.Background()
	keyFile := filepath.Join(dir, vault.KeyFileName)
	if err := vault.Open(ctx, state.DB, keyFile); err != nil {
		t.Fatal(err)
	}
	vault.Close()

	// AITK_VAULT_KEY set: the keyring moves onto it, the file goes
	envKey := base64.StdEncoding.EncodeToString([]byte("0123456789abcdef0123456789abcdef"))
	setEnv(t, envKey)
	if err := vault.Open(ctx, state.DB, keyFile); err != nil {
		t.Fatal(err)
	}
	if st := vault.Current(ctx); st.State != vault.StateOpen || st.KeySource != "env" {
		t.Fatalf("status: %+v", st)
	}
	if _, err := os.Stat(keyFile); !os.IsNotExist(err) {
		t.Fatal("the key file was left on the volume")
	}
	if v, _, err := state.Setting(ctx, "secret.hf_token"); err != nil || v != secretValue {
		t.Fatalf("after the move: %q %v", v, err)
	}
	vault.Close()

	var ringBefore string
	state.DB.QueryRowContext(ctx, `SELECT value FROM vault WHERE name = 'keyring'`).Scan(&ringBefore)
	for _, tc := range []struct{ name, env string }{
		{"key unset", ""},
		{"wrong key", base64.StdEncoding.EncodeToString([]byte("ffffffffffffffffffffffffffffffff"))},
		{"too short", "short"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setEnv(t, tc.env)
			if err := vault.Open(ctx, state.DB, keyFile); err != nil {
				t.Fatal(err)
			}
			defer vault.Close()
			st := vault.Current(ctx)
			if st.State != vault.StateSealed || st.Problem == "" {
				t.Fatalf("status: %+v", st)
			}
			if _, _, err := state.Setting(ctx, "secret.hf_token"); err == nil {
				t.Fatal("a secret read while sealed")
			}
			if err := state.SetSetting(ctx, "secret.hf_token", "x"); err == nil {
				t.Fatal("a secret written while sealed")
			}
			if _, err := os.Stat(keyFile); !os.IsNotExist(err) {
				t.Fatal("a new key file was made over the existing secrets")
			}
			var ring string
			state.DB.QueryRowContext(ctx, `SELECT value FROM vault WHERE name = 'keyring'`).Scan(&ring)
			if ring != ringBefore {
				t.Fatal("the keyring was replaced")
			}
		})
	}
	// the right key again opens everything
	setEnv(t, envKey)
	if err := vault.Open(ctx, state.DB, keyFile); err != nil {
		t.Fatal(err)
	}
	if v, _, err := state.Setting(ctx, "secret.hf_token"); err != nil || v != secretValue {
		t.Fatalf("reopened: %q %v", v, err)
	}
	if rawContains(t, dbPath, secretValue) {
		t.Fatal("plain secret in the database file")
	}
}

func TestRotate(t *testing.T) {
	setEnv(t, "a passphrase that is long enough to be a vault key")
	dir, _ := fixture(t)
	ctx := context.Background()
	if err := vault.Open(ctx, state.DB, filepath.Join(dir, vault.KeyFileName)); err != nil {
		t.Fatal(err)
	}
	var before string
	state.DB.QueryRowContext(ctx, `SELECT secret FROM remotes WHERE id = 'rem_1'`).Scan(&before)
	st, err := vault.Rotate(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if st.ActiveTerm != 2 || st.Terms != 2 {
		t.Fatalf("status: %+v", st)
	}
	var after string
	state.DB.QueryRowContext(ctx, `SELECT secret FROM remotes WHERE id = 'rem_1'`).Scan(&after)
	if after == before || !vault.IsSealed(after) {
		t.Fatal("the remote's secret was not re-sealed")
	}
	got, err := vault.OpenValue(vault.AAD("remotes", "secret", "rem_1"), after)
	if err != nil || !strings.Contains(got, secretValue) {
		t.Fatalf("after rotate: %q %v", got, err)
	}
}

// Off (a GPU server): values pass through as they are.
func TestOff(t *testing.T) {
	v, err := vault.Seal("x.y/1", "plain")
	if err != nil || v != "plain" {
		t.Fatalf("%q %v", v, err)
	}
}

// Secrets the user names (secret.env.*) count as their own kind, not as the
// Hugging Face token.
func TestCountsOtherSecretsApart(t *testing.T) {
	setEnv(t, "")
	dir, _ := fixture(t)
	ctx := context.Background()
	if err := vault.Open(ctx, state.DB, filepath.Join(dir, vault.KeyFileName)); err != nil {
		t.Fatal(err)
	}
	if err := state.SetSetting(ctx, "secret.env.WANDB_API_KEY", "w"); err != nil {
		t.Fatal(err)
	}
	n := map[string]int{}
	for _, c := range vault.Current(ctx).Encrypted {
		n[c.Kind] = c.N
	}
	if n["hf_token"] != 1 || n["env_secrets"] != 1 {
		t.Fatalf("counts %v", n)
	}
}
