package portable

// Run metadata that must outlive the GPU server: the dataset a run started
// from, the checkpoint picked and the rating. They live in fork state on the
// server that trained, and in the job manifest on the sync remote; a studio
// whose worker is gone reads and rates them there.

import (
	"context"
	"encoding/json"
	"log"
	"os"
	"path/filepath"
	"slices"

	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/settings"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/store"
	"github.com/geocine/aitoolkit/internal/v1api"
)

func loadSnapshot(ctx context.Context, jobID string) []DatasetManifest {
	raw, err := state.DatasetsAtStart(ctx, jobID)
	if err != nil || raw == nil {
		return nil
	}
	var out []DatasetManifest
	if json.Unmarshal(raw, &out) != nil {
		return nil
	}
	return out
}

// DatasetChange compares a dataset now with what the run started from.
type DatasetChange struct {
	Name    string   `json:"name"`
	Files   int      `json:"files"`   // at start
	Images  int      `json:"images"`  // at start, not counting captions
	Added   []string `json:"added"`   // files there now, not at start
	Removed []string `json:"removed"` // at start, gone now (or set aside)
	Changed []string `json:"changed"` // same path, other content (an edited caption)
	Missing bool     `json:"missing"` // the dataset folder is not on this server
}

// Snapshot is GET /v1/jobs/{id}/dataset-snapshot.
type Snapshot struct {
	Recorded bool            `json:"recorded"` // false: the run never started with sync on
	Datasets []DatasetChange `json:"datasets"`
}

var imageExts = []string{".jpg", ".jpeg", ".png", ".webp", ".bmp"}

// JobSnapshot compares what each dataset held when the run's latest attempt
// started with what it holds now.
func JobSnapshot(ctx context.Context, jobID string) (Snapshot, error) {
	snap := loadSnapshot(ctx, jobID)
	out := Snapshot{Recorded: snap != nil, Datasets: []DatasetChange{}}
	if snap == nil {
		return out, nil
	}
	root, err := settings.DatasetsRoot(ctx)
	if err != nil {
		return out, err
	}
	for _, d := range snap {
		ch := DatasetChange{Name: d.Name, Files: len(d.Files), Added: []string{}, Removed: []string{}, Changed: []string{}}
		at := map[string]string{}
		for _, f := range d.Files {
			at[f.Path] = f.SHA256
			if slices.Contains(imageExts, filepath.Ext(f.Path)) {
				ch.Images++
			}
		}
		dir := filepath.Join(root, d.Name)
		if st, err := os.Stat(dir); err != nil || !st.IsDir() {
			ch.Missing = true
			out.Datasets = append(out.Datasets, ch)
			continue
		}
		now, err := scanDataset(ctx, dir)
		if err != nil {
			return out, err
		}
		seen := map[string]bool{}
		for _, f := range now {
			seen[f.Path] = true
			switch sha, ok := at[f.Path]; {
			case !ok:
				ch.Added = append(ch.Added, f.Path)
			case sha != f.SHA256:
				ch.Changed = append(ch.Changed, f.Path)
			}
		}
		for _, f := range d.Files {
			if !seen[f.Path] {
				ch.Removed = append(ch.Removed, f.Path)
			}
		}
		out.Datasets = append(out.Datasets, ch)
	}
	return out, nil
}

// PushMeta writes the job's chosen checkpoint and rating into its manifest
// on the sync remote, so they outlive this server. A job without sync, or
// never synced, has nothing to update.
func PushMeta(ctx context.Context, jobID string) {
	j, err := store.GetJob(ctx, jobID)
	if err != nil || j == nil {
		return
	}
	_, c, _, err := syncTarget(ctx, j)
	if err != nil {
		return
	}
	chosen, _ := state.GetChosen(ctx, jobID)
	outcome, _ := state.GetOutcome(ctx, jobID)
	if err := updateManifest(ctx, c, j.Name, func(m *Manifest) { m.Chosen, m.Outcome = chosen, outcome }); err != nil {
		log.Printf("portable: meta of %s: %v", j.Name, err)
	}
}

func updateManifest(ctx context.Context, c remote.Client, name string, fn func(*Manifest)) error {
	m, err := readManifest(ctx, c, name)
	if err != nil {
		return err
	}
	if m == nil {
		return v1api.Errorf(v1api.CodeNotFound, "no run named "+name+" on that storage")
	}
	fn(m)
	return writeManifest(ctx, c, m)
}

// RateRemote sets (or, with nil, clears) the rating of a run kept on a
// remote, for a run whose server is gone (the studio's runs on storage).
func RateRemote(ctx context.Context, remoteName, name string, o *state.Outcome) error {
	if err := ValidName(name); err != nil {
		return v1api.Errorf(v1api.CodeInvalidRequest, err.Error())
	}
	_, c, err := remote.Open(ctx, remoteName)
	if err != nil {
		return remoteErr(remoteName, err)
	}
	return updateManifest(ctx, c, name, func(m *Manifest) { m.Outcome = o })
}
