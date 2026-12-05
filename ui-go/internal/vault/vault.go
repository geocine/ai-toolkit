// Package vault encrypts this server's secrets at rest: storage keys,
// provider API keys, launch profiles' variables, GPU servers' tokens,
// notification addresses, the download links' signing key and the Hugging
// Face token.
//
// The design follows HashiCorp Vault's barrier (its code is not used):
//
//   - Data keys: a keyring of random 256-bit AES-GCM keys, each with a term.
//     A value is sealed with the active term's key; older terms stay to open
//     what they sealed until a rotation re-seals it.
//   - The root key wraps the keyring (AES-GCM too). It comes from the
//     AITK_VAULT_KEY environment variable, kept outside the data volume (the
//     auto-unseal of a deployment); without it, from a key file beside the
//     database, which only keeps secrets out of a stray copy of the database.
//   - Each sealed value is bound to where it is stored (table, column and row)
//     as GCM additional data, so a value copied to another row does not open.
//   - A root key that does not open the keyring seals the vault: secrets fail
//     to read, and nothing is ever re-created over them.
//
// A sealed value is "vault:v1:" + base64url(term | nonce | ciphertext+tag).
// Anything without the prefix is a value from before the vault (or from a
// server where it is off, a GPU server) and reads as it is; Open re-seals
// such values in place.
package vault

import (
	"context"
	"crypto/aes"
	"crypto/cipher"
	"crypto/hkdf"
	"crypto/rand"
	"crypto/sha256"
	"database/sql"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/v1api"
)

// EnvKey holds the root key: 32 random bytes in base64 (or hex), or a
// passphrase of at least 32 characters.
const EnvKey = "AITK_VAULT_KEY"

// KeyFileName is the fallback root key's file, beside the database.
const KeyFileName = "vault.key"

const (
	prefix   = "vault:v1:"
	termSize = 4
	nonceLen = 12
)

// States (Status.State).
const (
	// StateOff: not used on this server (a GPU server: its secrets come in by
	// environment at every start). Values are stored as they are.
	StateOff = "off"
	// StateOpen: sealing and opening values.
	StateOpen = "open"
	// StateSealed: the root key is missing or wrong; secrets can't be read or written.
	StateSealed = "sealed"
)

// ErrSealed: a secret was needed while the vault is sealed.
var ErrSealed = v1api.Errorf(v1api.CodeConflict, "this server's secrets are locked: its vault key is missing or wrong (see Secrets)")

type dataKey struct {
	Term      uint32    `json:"term"`
	Key       []byte    `json:"key"`
	Installed time.Time `json:"installed"`
}

type keyring struct {
	Active uint32    `json:"active"`
	Keys   []dataKey `json:"keys"`
}

func (k *keyring) find(term uint32) *dataKey {
	for i := range k.Keys {
		if k.Keys[i].Term == term {
			return &k.Keys[i]
		}
	}
	return nil
}

// wrapped is the keyring as stored: sealed with the root key.
type wrapped struct {
	Ring string `json:"ring"` // base64(nonce | ciphertext+tag)
	By   string `json:"by"`   // the root key's source when it was wrapped: env | file
	Root string `json:"root"` // the root key's fingerprint, to name a mismatch
}

// Status is what GET /v1/vault shows. It never holds key material.
type Status struct {
	State string `json:"state"`
	// KeySource: env (AITK_VAULT_KEY) or file (KeyFile, beside the data).
	KeySource string `json:"key_source,omitempty"`
	KeyFile   string `json:"key_file,omitempty"`
	// ActiveTerm is the data key new values are sealed with; Terms counts the
	// keys kept to open older values.
	ActiveTerm  uint32     `json:"active_term,omitempty"`
	Terms       int        `json:"terms,omitempty"`
	RotatedAt   *time.Time `json:"rotated_at,omitempty"`
	Problem     string     `json:"problem,omitempty"`
	Encrypted   []Count    `json:"encrypted"`
	Unencrypted int        `json:"unencrypted"`
}

// Count is how many stored values of one kind are sealed.
type Count struct {
	Kind  string `json:"kind"`
	Label string `json:"label"`
	N     int    `json:"n"`
}

// Column is where secrets are stored: Col of Table's rows matching Where,
// named by ID. Its values are bound to "Table.Col/<id>".
type Column struct {
	Kind, Label    string
	Table, ID, Col string
	Where          string
}

// Columns lists every stored secret. A new secret column is added here and
// sealed through Seal and Open with the same AAD (AAD).
var Columns = []Column{
	{Kind: "storage", Label: "Storage keys", Table: "remotes", ID: "id", Col: "secret", Where: "1=1"},
	{Kind: "provider_keys", Label: "GPU provider API keys", Table: "settings", ID: "key", Col: "value", Where: "key LIKE 'provision.key.%'"},
	{Kind: "hf_token", Label: "Hugging Face token", Table: "settings", ID: "key", Col: "value", Where: "key LIKE 'secret.%' AND key NOT LIKE 'secret.env.%'"},
	{Kind: "env_secrets", Label: "Other secrets", Table: "settings", ID: "key", Col: "value", Where: "key LIKE 'secret.env.%'"},
	{Kind: "notify", Label: "Notification addresses", Table: "settings", ID: "key", Col: "value", Where: "key = 'notify.config'"},
	{Kind: "link_key", Label: "Download link signing key", Table: "settings", ID: "key", Col: "value", Where: "key = 'links.key'"},
	{Kind: "profiles", Label: "Launch profile variables", Table: "launch_profiles", ID: "id", Col: "env", Where: "1=1"},
	{Kind: "server_tokens", Label: "GPU server tokens", Table: "machines", ID: "id", Col: "token", Where: "1=1"},
}

// SecretSetting reports whether a settings row holds a secret (sealed by
// state.Setting and state.SetSetting).
func SecretSetting(key string) bool {
	return strings.HasPrefix(key, "provision.key.") || strings.HasPrefix(key, "secret.") || key == "notify.config" || key == "links.key"
}

// AAD binds a value to where it is stored.
func AAD(table, col, id string) string { return table + "." + col + "/" + id }

var (
	mu      sync.RWMutex
	state   = StateOff
	ring    *keyring
	status  = Status{State: StateOff}
	db      *sql.DB
	getenv  = os.Getenv
	keyPath string
)

// Open starts the vault on d (the fork database, migrated: it has the vault
// table) with keyFile as the fallback key's path, then seals every stored
// secret that is not sealed with the active key yet. A missing or wrong key
// leaves the vault sealed (Status says why) and returns nil: the server runs,
// and only what needs a secret fails.
func Open(ctx context.Context, d *sql.DB, keyFile string) error {
	mu.Lock()
	db, keyPath = d, keyFile
	err := openLocked(ctx)
	mu.Unlock()
	if err != nil {
		return err
	}
	if State() != StateOpen {
		log.Printf("vault: sealed: %s", Current(ctx).Problem)
		return nil
	}
	n, err := reseal(ctx)
	if err != nil {
		return fmt.Errorf("vault: sealing stored secrets: %w", err)
	}
	if n > 0 {
		log.Printf("vault: sealed %d stored secret(s)", n)
	}
	return nil
}

// Close turns the vault off and drops its keys (tests).
func Close() {
	mu.Lock()
	defer mu.Unlock()
	if ring != nil {
		for i := range ring.Keys {
			clear(ring.Keys[i].Key)
		}
	}
	state, ring, status, db = StateOff, nil, Status{State: StateOff}, nil
}

func sealedWith(problem string) {
	state, ring = StateSealed, nil
	status = Status{State: StateSealed, Problem: problem, KeyFile: keyPath}
}

func openLocked(ctx context.Context) error {
	var raw string
	err := db.QueryRowContext(ctx, `SELECT value FROM vault WHERE name = 'keyring'`).Scan(&raw)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return err
	}
	envRoot, envErr := envKey()
	if envErr != nil {
		sealedWith(envErr.Error())
		return nil
	}

	// first start: a keyring, wrapped by the env key, else by a new key file
	if errors.Is(err, sql.ErrNoRows) {
		root, source := envRoot, "env"
		if root == nil {
			if root, err = fileKey(true); err != nil {
				return err
			}
			source = "file"
		}
		k := make([]byte, 32)
		rand.Read(k)
		r := &keyring{Active: 1, Keys: []dataKey{{Term: 1, Key: k, Installed: time.Now().UTC()}}}
		if err := persist(ctx, r, root, source); err != nil {
			return err
		}
		opened(r, source)
		log.Printf("vault: created, key from %s", sourceName(source))
		return nil
	}

	var w wrapped
	if err := json.Unmarshal([]byte(raw), &w); err != nil {
		return fmt.Errorf("vault: stored keyring: %w", err)
	}
	if envRoot != nil {
		if r, err := unwrap(w, envRoot); err == nil {
			if w.By != "env" {
				// moved onto the env key: the file's key opens nothing now
				if err := persist(ctx, r, envRoot, "env"); err != nil {
					return err
				}
			}
			removeKeyFile()
			opened(r, "env")
			return nil
		}
	}
	fk, ferr := fileKey(false)
	if fk != nil {
		if r, err := unwrap(w, fk); err == nil {
			if envRoot != nil {
				// AITK_VAULT_KEY was just set: wrap the keyring with it and
				// take the key off the volume
				if err := persist(ctx, r, envRoot, "env"); err != nil {
					return err
				}
				removeKeyFile()
				log.Printf("vault: moved onto %s; removed %s", EnvKey, keyPath)
				opened(r, "env")
				return nil
			}
			opened(r, "file")
			return nil
		}
	}
	switch {
	case envRoot != nil:
		sealedWith(EnvKey + " doesn't open this server's secrets: they were locked with another key (" + w.Root + "). Set " + EnvKey + " back to that key.")
	case w.By == "env":
		sealedWith("This server's secrets are locked with " + EnvKey + " (" + w.Root + "), which isn't set now. Set it again in the server's environment and restart.")
	case ferr != nil:
		sealedWith("The vault key file " + keyPath + " can't be read: " + ferr.Error())
	default:
		sealedWith("The vault key file " + keyPath + " is missing or doesn't open this server's secrets (" + w.Root + "). Put the original file back, or set " + EnvKey + " to the key they were locked with.")
	}
	return nil
}

func opened(r *keyring, source string) {
	state, ring = StateOpen, r
	status = Status{State: StateOpen, KeySource: source}
	if source == "file" {
		status.KeyFile = keyPath
	}
}

func sourceName(s string) string {
	if s == "env" {
		return EnvKey
	}
	return keyPath
}

// envKey parses AITK_VAULT_KEY: nil when unset.
func envKey() ([]byte, error) {
	v := strings.TrimSpace(getenv(EnvKey))
	if v == "" {
		return nil, nil
	}
	return parseRoot(v)
}

func parseRoot(v string) ([]byte, error) {
	for _, dec := range []func(string) ([]byte, error){base64.StdEncoding.DecodeString, base64.RawStdEncoding.DecodeString,
		base64.URLEncoding.DecodeString, base64.RawURLEncoding.DecodeString, hex.DecodeString} {
		if b, err := dec(v); err == nil && len(b) == 32 {
			return b, nil
		}
	}
	if len(v) < 32 {
		return nil, fmt.Errorf("%s is too short: use 32 random bytes in base64 (openssl rand -base64 32) or a passphrase of at least 32 characters", EnvKey)
	}
	return hkdf.Key(sha256.New, []byte(v), []byte("aitk-vault"), "root key", 32)
}

// fileKey reads the key file; create makes it (0600) when it is missing.
func fileKey(create bool) ([]byte, error) {
	b, err := os.ReadFile(keyPath)
	if err == nil {
		return parseRoot(strings.TrimSpace(string(b)))
	}
	if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	if !create {
		return nil, nil
	}
	k := make([]byte, 32)
	rand.Read(k)
	f, err := os.OpenFile(keyPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return nil, fmt.Errorf("vault: creating %s: %w", keyPath, err)
	}
	_, werr := f.WriteString(base64.StdEncoding.EncodeToString(k) + "\n")
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		return nil, fmt.Errorf("vault: writing %s: %w", keyPath, werr)
	}
	return k, nil
}

func removeKeyFile() {
	if keyPath == "" {
		return
	}
	if err := os.Remove(keyPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		log.Printf("vault: removing %s: %v", keyPath, err)
	}
}

func fingerprint(root []byte) string {
	h := sha256.Sum256(append([]byte("aitk-vault-root:"), root...))
	return "key " + hex.EncodeToString(h[:4])
}

func gcmOf(key []byte) cipher.AEAD {
	b, err := aes.NewCipher(key)
	if err != nil {
		panic(err) // keys are always 32 bytes
	}
	g, err := cipher.NewGCM(b)
	if err != nil {
		panic(err)
	}
	return g
}

const ringAAD = "vault/keyring"

func persist(ctx context.Context, r *keyring, root []byte, by string) error {
	plain, err := json.Marshal(r)
	if err != nil {
		return err
	}
	defer clear(plain)
	g := gcmOf(root)
	nonce := make([]byte, nonceLen)
	rand.Read(nonce)
	ct := g.Seal(nonce, nonce, plain, []byte(ringAAD))
	w, _ := json.Marshal(wrapped{Ring: base64.StdEncoding.EncodeToString(ct), By: by, Root: fingerprint(root)})
	_, err = db.ExecContext(ctx, `INSERT INTO vault (name, value) VALUES ('keyring', ?)
		ON CONFLICT(name) DO UPDATE SET value = excluded.value`, string(w))
	return err
}

func unwrap(w wrapped, root []byte) (*keyring, error) {
	ct, err := base64.StdEncoding.DecodeString(w.Ring)
	if err != nil || len(ct) < nonceLen {
		return nil, errors.New("vault: stored keyring is damaged")
	}
	plain, err := gcmOf(root).Open(nil, ct[:nonceLen], ct[nonceLen:], []byte(ringAAD))
	if err != nil {
		return nil, err
	}
	defer clear(plain)
	var r keyring
	if err := json.Unmarshal(plain, &r); err != nil || r.find(r.Active) == nil {
		return nil, errors.New("vault: stored keyring is damaged")
	}
	return &r, nil
}

// State is the vault's state: off, open or sealed.
func State() string {
	mu.RLock()
	defer mu.RUnlock()
	return state
}

// IsSealed reports whether v is a sealed value.
func IsSealed(v string) bool { return strings.HasPrefix(v, prefix) }

// Seal seals plain for the place aad names. With the vault off it returns
// plain as it is.
func Seal(aad, plain string) (string, error) {
	mu.RLock()
	defer mu.RUnlock()
	switch state {
	case StateOff:
		return plain, nil
	case StateSealed:
		return "", ErrSealed
	}
	return sealWith(ring.find(ring.Active), aad, plain), nil
}

func sealWith(k *dataKey, aad, plain string) string {
	out := make([]byte, termSize+nonceLen, termSize+nonceLen+len(plain)+16)
	binary.BigEndian.PutUint32(out, k.Term)
	rand.Read(out[termSize:])
	out = gcmOf(k.Key).Seal(out, out[termSize:], []byte(plain), []byte(aad))
	return prefix + base64.RawURLEncoding.EncodeToString(out)
}

// OpenValue opens a stored value for the place aad names. A value without the
// vault's prefix is returned as it is (stored before the vault, or on a
// server where it is off).
func OpenValue(aad, stored string) (string, error) {
	if !IsSealed(stored) {
		return stored, nil
	}
	mu.RLock()
	defer mu.RUnlock()
	if state != StateOpen {
		return "", ErrSealed
	}
	plain, _, err := openWith(ring, aad, stored)
	return plain, err
}

func openWith(r *keyring, aad, stored string) (string, uint32, error) {
	raw, err := base64.RawURLEncoding.DecodeString(strings.TrimPrefix(stored, prefix))
	if err != nil || len(raw) < termSize+nonceLen+16 {
		return "", 0, fmt.Errorf("vault: the stored secret for %s is damaged", aad)
	}
	term := binary.BigEndian.Uint32(raw)
	k := r.find(term)
	if k == nil {
		return "", term, fmt.Errorf("vault: the stored secret for %s was sealed with key %d, which this vault doesn't have", aad, term)
	}
	plain, err := gcmOf(k.Key).Open(nil, raw[termSize:termSize+nonceLen], raw[termSize+nonceLen:], []byte(aad))
	if err != nil {
		return "", term, fmt.Errorf("vault: the stored secret for %s doesn't open here (moved or altered)", aad)
	}
	return string(plain), term, nil
}

// Rotate adds a new data key, makes it the active one and re-seals every
// stored secret with it. The keys before it stay in the keyring (a value
// written meanwhile by an older process still opens).
func Rotate(ctx context.Context) (Status, error) {
	mu.Lock()
	if state != StateOpen {
		mu.Unlock()
		return Status{}, ErrSealed
	}
	root, source, err := currentRoot()
	if err != nil {
		mu.Unlock()
		return Status{}, err
	}
	next := &keyring{Active: ring.Active + 1, Keys: append([]dataKey(nil), ring.Keys...)}
	k := make([]byte, 32)
	rand.Read(k)
	next.Keys = append(next.Keys, dataKey{Term: next.Active, Key: k, Installed: time.Now().UTC()})
	if err := persist(ctx, next, root, source); err != nil {
		mu.Unlock()
		return Status{}, err
	}
	ring = next
	mu.Unlock()
	n, err := reseal(ctx)
	if err != nil {
		return Status{}, err
	}
	log.Printf("vault: rotated to key %d; re-sealed %d secret(s)", next.Active, n)
	return Current(ctx), nil
}

// currentRoot is the root key the vault was opened with.
func currentRoot() ([]byte, string, error) {
	if status.KeySource == "env" {
		r, err := envKey()
		if err != nil || r == nil {
			return nil, "", errors.New("vault: " + EnvKey + " changed since this server started: restart it first")
		}
		return r, "env", nil
	}
	r, err := fileKey(false)
	if err != nil || r == nil {
		return nil, "", errors.New("vault: the key file " + keyPath + " is gone: restart the server")
	}
	return r, "file", nil
}

// reseal seals every stored secret that is plain or sealed with an older
// key, then rewrites the database file so no plain copy stays in its free
// pages or write-ahead log. It returns how many values it changed.
func reseal(ctx context.Context) (int, error) {
	mu.RLock()
	defer mu.RUnlock()
	if state != StateOpen {
		return 0, ErrSealed
	}
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback()
	n := 0
	for _, c := range Columns {
		rows, err := tx.QueryContext(ctx, `SELECT `+c.ID+`, `+c.Col+` FROM `+c.Table+` WHERE `+c.Where)
		if err != nil {
			return 0, err
		}
		type change struct{ id, v string }
		var todo []change
		for rows.Next() {
			var id, v string
			if err := rows.Scan(&id, &v); err != nil {
				rows.Close()
				return 0, err
			}
			aad := AAD(c.Table, c.Col, id)
			plain := v
			if IsSealed(v) {
				p, term, err := openWith(ring, aad, v)
				if err != nil {
					rows.Close()
					return 0, err
				}
				if term == ring.Active {
					continue
				}
				plain = p
			}
			todo = append(todo, change{id, sealWith(ring.find(ring.Active), aad, plain)})
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return 0, err
		}
		for _, t := range todo {
			if _, err := tx.ExecContext(ctx, `UPDATE `+c.Table+` SET `+c.Col+` = ? WHERE `+c.ID+` = ?`, t.v, t.id); err != nil {
				return 0, err
			}
		}
		n += len(todo)
	}
	if err := tx.Commit(); err != nil {
		return 0, err
	}
	if n > 0 {
		Scrub(ctx, db)
	}
	return n, nil
}

// Scrub rewrites a SQLite database so deleted or replaced values are gone
// from its file and write-ahead log.
func Scrub(ctx context.Context, d *sql.DB) {
	if _, err := d.ExecContext(ctx, `PRAGMA wal_checkpoint(TRUNCATE)`); err != nil {
		log.Printf("vault: checkpoint: %v", err)
	}
	if _, err := d.ExecContext(ctx, `VACUUM`); err != nil {
		log.Printf("vault: vacuum: %v", err)
	}
	d.ExecContext(ctx, `PRAGMA wal_checkpoint(TRUNCATE)`)
}

// Current is the vault's status with what it holds.
func Current(ctx context.Context) Status {
	mu.RLock()
	defer mu.RUnlock()
	s := status
	s.Encrypted = []Count{}
	if state == StateOpen {
		s.ActiveTerm, s.Terms = ring.Active, len(ring.Keys)
		at := ring.find(ring.Active).Installed
		s.RotatedAt = &at
	}
	if db == nil {
		return s
	}
	for _, c := range Columns {
		rows, err := db.QueryContext(ctx, `SELECT `+c.Col+` FROM `+c.Table+` WHERE `+c.Where)
		if err != nil {
			continue
		}
		cnt := Count{Kind: c.Kind, Label: c.Label}
		for rows.Next() {
			var v string
			if rows.Scan(&v) == nil {
				if IsSealed(v) {
					cnt.N++
				} else {
					s.Unencrypted++
				}
			}
		}
		rows.Close()
		s.Encrypted = append(s.Encrypted, cnt)
	}
	return s
}
