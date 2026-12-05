// Package remote is storage outside the GPU machine: where checkpoints are
// uploaded and where portable jobs live so another server (on another
// provider) can continue them. A remote is a row in the fork database; its
// kind picks the client (fs here; s3 and hf register themselves).
package remote

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/vault"
)

// Object is a stored file.
type Object struct {
	Key      string    `json:"key"`
	Size     int64     `json:"size"`
	Modified time.Time `json:"modified"`
}

// Progress receives the bytes transferred so far.
type Progress func(done int64)

// Client talks to one remote. Keys are slash-separated paths relative to the
// remote's configured prefix (bucket prefix, path in repo, base folder).
type Client interface {
	// Put uploads a local file to key and returns a URL (or URI) for it.
	Put(ctx context.Context, key, localPath string, progress Progress) (string, error)
	// Get downloads key to localPath (written atomically).
	Get(ctx context.Context, key, localPath string, progress Progress) error
	// PutBytes / GetBytes are for small documents such as manifests.
	PutBytes(ctx context.Context, key string, data []byte) error
	GetBytes(ctx context.Context, key string) ([]byte, error)
	// Stat returns the object, or nil and ErrNotFound when it is missing.
	Stat(ctx context.Context, key string) (*Object, error)
	// List returns every object under prefix ("" for all), sorted by key.
	List(ctx context.Context, prefix string) ([]Object, error)
	Delete(ctx context.Context, key string) error
	// Check verifies the remote is reachable and writable.
	Check(ctx context.Context) error
}

// Linker is a Client that can hand out a time-limited URL anyone can download
// key from, straight from the store (S3 and its kin: a presigned GET).
// filename is the name the browser saves it as.
type Linker interface {
	DownloadURL(ctx context.Context, key, filename string, ttl time.Duration) (string, error)
}

// ErrNotFound is returned (wrapped is fine) for a missing key.
var ErrNotFound = errors.New("remote object not found")

// Factory builds a client from a remote's config and secret (both JSON).
type Factory func(config, secret json.RawMessage) (Client, error)

var (
	factoriesMu sync.RWMutex
	factories   = map[string]Factory{}
)

// RegisterKind makes a kind available ("fs", "s3", "hf").
func RegisterKind(kind string, f Factory) {
	factoriesMu.Lock()
	factories[kind] = f
	factoriesMu.Unlock()
}

// Kinds lists the registered kinds.
func Kinds() []string {
	factoriesMu.RLock()
	defer factoriesMu.RUnlock()
	out := make([]string, 0, len(factories))
	for k := range factories {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// Remote is a configured target. Secret is never serialized.
type Remote struct {
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Kind      string          `json:"kind"`
	Config    json.RawMessage `json:"config"`
	CreatedAt time.Time       `json:"created_at"`
	// FromEnv: the environment configures it (AITK_S3_*, AITK_HF_*,
	// AITK_REMOTES), so every start writes it again: delete or change it
	// there, not here.
	FromEnv bool            `json:"from_env"`
	Secret  json.RawMessage `json:"-"`
}

var fromEnv sync.Map // remote name -> true

// MarkFromEnv records that the environment configures the remote named name
// (bootstrap, at start).
func MarkFromEnv(name string) { fromEnv.Store(name, true) }

func isFromEnv(name string) bool { _, ok := fromEnv.Load(name); return ok }

// NewClient builds the client for r.
func NewClient(r *Remote) (Client, error) {
	factoriesMu.RLock()
	f, ok := factories[r.Kind]
	factoriesMu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("unknown remote kind %q", r.Kind)
	}
	return f(r.Config, r.Secret)
}

// Create stores a remote after checking its client can be built.
func Create(ctx context.Context, name, kind string, config, secret json.RawMessage) (*Remote, error) {
	if len(config) == 0 {
		config = json.RawMessage(`{}`)
	}
	if len(secret) == 0 {
		secret = json.RawMessage(`{}`)
	}
	r := &Remote{ID: state.NewID("rem"), Name: name, Kind: kind, Config: config, Secret: secret,
		CreatedAt: state.Time(state.NowMs())}
	if _, err := NewClient(r); err != nil {
		return nil, err
	}
	sealed, err := sealSecret(r.ID, r.Secret)
	if err != nil {
		return nil, err
	}
	_, err = state.DB.ExecContext(ctx, `INSERT INTO remotes (id, name, kind, config, secret, created_at) VALUES (?, ?, ?, ?, ?, ?)`,
		r.ID, r.Name, r.Kind, string(r.Config), sealed, r.CreatedAt.UnixMilli())
	if err != nil {
		return nil, err
	}
	return r, nil
}

func scan(row interface{ Scan(...any) error }) (*Remote, error) {
	var r Remote
	var config, secret string
	var created int64
	if err := row.Scan(&r.ID, &r.Name, &r.Kind, &config, &secret, &created); err != nil {
		return nil, err
	}
	secret, err := vault.OpenValue(vault.AAD("remotes", "secret", r.ID), secret)
	if err != nil {
		return nil, err
	}
	r.Config, r.Secret, r.CreatedAt = json.RawMessage(config), json.RawMessage(secret), state.Time(created)
	r.FromEnv = isFromEnv(r.Name)
	return &r, nil
}

// Get finds a remote by id or name; nil when there is none.
func Get(ctx context.Context, idOrName string) (*Remote, error) {
	r, err := scan(state.DB.QueryRowContext(ctx, `SELECT id, name, kind, config, secret, created_at FROM remotes
		WHERE id = ? OR name = ? LIMIT 1`, idOrName, idOrName))
	if err == sql.ErrNoRows {
		return nil, nil
	}
	return r, err
}

// List returns every remote by name.
func List(ctx context.Context) ([]*Remote, error) {
	rows, err := state.DB.QueryContext(ctx, `SELECT id, name, kind, config, secret, created_at FROM remotes ORDER BY name`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []*Remote{}
	for rows.Next() {
		r, err := scan(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

// Upsert creates the remote named name, or replaces its kind, config and
// secret when it exists (bootstrap from env re-applies on every start).
func Upsert(ctx context.Context, name, kind string, config, secret json.RawMessage) (*Remote, error) {
	existing, err := Get(ctx, name)
	if err != nil {
		return nil, err
	}
	if existing == nil || existing.Name != name {
		return Create(ctx, name, kind, config, secret)
	}
	r := &Remote{ID: existing.ID, Name: name, Kind: kind, Config: config, Secret: secret, CreatedAt: existing.CreatedAt}
	if _, err := NewClient(r); err != nil {
		return nil, err
	}
	sealed, err := sealSecret(r.ID, secret)
	if err != nil {
		return nil, err
	}
	_, err = state.DB.ExecContext(ctx, `UPDATE remotes SET kind = ?, config = ?, secret = ? WHERE id = ?`,
		kind, string(config), sealed, r.ID)
	return r, err
}

// sealSecret is a remote's secret as stored: sealed by the vault, bound to its row.
func sealSecret(id string, secret json.RawMessage) (string, error) {
	return vault.Seal(vault.AAD("remotes", "secret", id), string(secret))
}

// Delete removes a remote; false when there was none.
func Delete(ctx context.Context, id string) (bool, error) {
	res, err := state.DB.ExecContext(ctx, `DELETE FROM remotes WHERE id = ?`, id)
	if err != nil {
		return false, err
	}
	n, _ := res.RowsAffected()
	return n > 0, nil
}

// Open is Get + NewClient.
func Open(ctx context.Context, idOrName string) (*Remote, Client, error) {
	r, err := Get(ctx, idOrName)
	if err != nil {
		return nil, nil, err
	}
	if r == nil {
		return nil, nil, fmt.Errorf("remote %q: %w", idOrName, ErrNotFound)
	}
	c, err := NewClient(r)
	return r, c, err
}
