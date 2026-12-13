package portable

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strconv"
	"time"

	"github.com/geocine/aitoolkit/internal/lossdb"
	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// RunSample is one sample image of a run kept on a remote.
type RunSample struct {
	Key  string `json:"key"`
	Name string `json:"name"`
	Size int64  `json:"size"`
	Step *int   `json:"step"`
	// Index is the sample prompt's position in the config (from the file name).
	Index *int `json:"index"`
	// URL loads it straight from the bucket for a few hours (remotes with
	// links); otherwise files/raw serves the studio's copy.
	URL string `json:"url,omitempty"`
}

// sampleLinkTTL: long enough for a page left open, short of S3's 7-day cap.
const sampleLinkTTL = 6 * time.Hour

// RunView is GET /v1/portable/jobs/{name}/view: what a run kept on a remote
// shows after its GPU server is gone (its manifest, read-only).
type RunView struct {
	Name       string          `json:"name"`
	State      string          `json:"state"`
	Step       int             `json:"step"`
	TotalSteps *int            `json:"total_steps"`
	Config     json.RawMessage `json:"config"`
	Datasets   []string        `json:"datasets"`
	UpdatedAt  time.Time       `json:"updated_at"`
	Training   bool            `json:"training"`
	TrainingOn string          `json:"training_on"`
	Samples    []RunSample     `json:"samples"`
	Chosen     *state.Chosen   `json:"chosen"`
	Outcome    *state.Outcome  `json:"outcome"`
	Links      bool            `json:"links"`
	HasLoss    bool            `json:"has_loss"`
	HasLog     bool            `json:"has_log"`
}

var sampleFile = regexp.MustCompile(`^\d+__(\d+)_(\d+)\.[A-Za-z0-9]+$`)

func ViewRun(ctx context.Context, remoteName, name string) (RunView, error) {
	c, m, err := runManifest(ctx, remoteName, name)
	if err != nil {
		return RunView{}, err
	}
	linker, links := c.(remote.Linker)
	v := RunView{Name: m.Name, State: m.State, Step: m.Step, TotalSteps: m.TotalSteps, Config: m.Config, Datasets: m.Datasets,
		UpdatedAt: m.UpdatedAt, Samples: []RunSample{}, Chosen: m.Chosen, Outcome: m.Outcome, Links: links}
	if v.Datasets == nil {
		v.Datasets = []string{}
	}
	if m.Lease != nil && time.Now().Before(m.Lease.ExpiresAt) {
		v.Training, v.TrainingOn = true, m.Lease.NodeLabel
	}
	for _, f := range m.Samples {
		s := RunSample{Key: f.Key, Name: path.Base(f.Name), Size: f.Size, Step: f.Step}
		if g := sampleFile.FindStringSubmatch(s.Name); g != nil {
			st, _ := strconv.Atoi(g[1])
			ix, _ := strconv.Atoi(g[2])
			if s.Step == nil {
				s.Step = &st
			}
			s.Index = &ix
		}
		if links {
			if u, err := linker.DownloadURL(ctx, f.Key, s.Name, sampleLinkTTL); err == nil {
				s.URL = u
			}
		}
		v.Samples = append(v.Samples, s)
	}
	for _, f := range m.Files {
		switch path.Base(f.Name) {
		case "loss_log.db":
			v.HasLoss = true
		case "log.txt":
			v.HasLog = true
		}
	}
	return v, nil
}

// RunLoss reads the loss log a run synced to its remote.
func RunLoss(ctx context.Context, remoteName, name string, q lossdb.Query) (lossdb.Series, error) {
	p, err := cachedRunFile(ctx, remoteName, name, "loss_log.db")
	if err != nil || p == "" {
		return lossdb.Empty(), err
	}
	return lossdb.Read(ctx, p, q)
}

// RunLogPath is the local copy of the log.txt a run synced ("" when it has none).
func RunLogPath(ctx context.Context, remoteName, name string) (string, error) {
	return cachedRunFile(ctx, remoteName, name, "log.txt")
}

// RunFilePath is a local copy of one of the run's files (for a remote that
// hands out no links).
func RunFilePath(ctx context.Context, remoteName, name, key string) (string, string, error) {
	c, m, err := runManifest(ctx, remoteName, name)
	if err != nil {
		return "", "", err
	}
	for _, list := range [][]File{m.Files, m.Samples} {
		for _, f := range list {
			if f.Key == key {
				p, err := cacheGet(ctx, c, f)
				return p, path.Base(f.Name), err
			}
		}
	}
	return "", "", v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("%s has no file %q", name, key))
}

// cachedRunFile downloads the run's file named base (once per content) and
// returns its local path, or "" when the run has none.
func cachedRunFile(ctx context.Context, remoteName, name, base string) (string, error) {
	c, m, err := runManifest(ctx, remoteName, name)
	if err != nil {
		return "", err
	}
	for _, f := range m.Files {
		if path.Base(f.Name) == base {
			return cacheGet(ctx, c, f)
		}
	}
	return "", nil
}

// cacheDir holds downloaded copies, named by content: a re-synced loss log is
// a new file, an unchanged one is read again from here. Copies unused for a
// week are dropped.
func cacheDir() string { return filepath.Join(filepath.Dir(state.Path()), "portable-cache") }

func cacheGet(ctx context.Context, c remote.Client, f File) (string, error) {
	id := f.SHA256
	if id == "" {
		h := sha256.Sum256([]byte(f.Key))
		id = hex.EncodeToString(h[:])
	}
	dir := cacheDir()
	p := filepath.Join(dir, id+path.Ext(f.Name))
	if _, err := os.Stat(p); err == nil {
		now := time.Now()
		_ = os.Chtimes(p, now, now)
		return p, nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	if err := c.Get(ctx, f.Key, p, nil); err != nil {
		return "", v1api.Errorf(v1api.CodeRemoteFailed, err.Error())
	}
	pruneCache(dir)
	return p, nil
}

func pruneCache(dir string) {
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if info, err := e.Info(); err == nil && time.Since(info.ModTime()) > 7*24*time.Hour {
			_ = os.Remove(filepath.Join(dir, e.Name()))
		}
	}
}
