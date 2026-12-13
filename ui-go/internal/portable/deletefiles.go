package portable

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// DeletedFiles is what DeleteRunFiles removed.
type DeletedFiles struct {
	Name    string   `json:"name"`
	Deleted []string `json:"deleted"` // the keys
	Bytes   int64    `json:"bytes"`
	// Resume: the run can still be continued on a GPU server (its newest
	// step checkpoint, or its final LoRA, is still there)
	Resume bool `json:"resume"`
}

// DeleteRunFiles deletes some of a stored run's files (keys as
// ListRunFiles gives them): out of its manifest first, then the objects.
// A run training somewhere (live lease) is refused: its server's next sync
// would upload them again. Keys the manifest does not name are refused, so
// nothing else in the bucket can be deleted through here.
func DeleteRunFiles(ctx context.Context, remoteName, name string, keys []string) (DeletedFiles, error) {
	out := DeletedFiles{Name: name, Deleted: []string{}}
	if err := ValidName(name); err != nil {
		return out, v1api.Errorf(v1api.CodeInvalidRequest, err.Error())
	}
	if len(keys) == 0 {
		return out, v1api.Errorf(v1api.CodeInvalidRequest, "keys is empty: name the files to delete")
	}
	r, c, err := remote.Open(ctx, remoteName)
	if err != nil {
		return out, remoteErr(remoteName, err)
	}
	unlock := lockManifest(name)
	defer unlock()
	m, err := readManifest(ctx, c, name)
	if err != nil {
		return out, v1api.Errorf(v1api.CodeRemoteFailed, err.Error())
	}
	if m == nil {
		return out, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("no run %q on %s", name, r.Name))
	}
	if m.Lease != nil && time.Now().Before(m.Lease.ExpiresAt) {
		return out, v1api.Errorf(v1api.CodeConflict, fmt.Sprintf("%s is training on %s: stop it first, or its next sync uploads these files again", name, m.Lease.NodeLabel))
	}
	want := map[string]bool{}
	for _, k := range keys {
		want[k] = true
	}
	var gone []File
	keep := func(list []File) []File {
		kept := make([]File, 0, len(list))
		for _, f := range list {
			if want[f.Key] {
				gone = append(gone, f)
				delete(want, f.Key)
				continue
			}
			kept = append(kept, f)
		}
		return kept
	}
	files, samples := keep(m.Files), keep(m.Samples)
	if len(want) > 0 {
		// an older checkpoint the manifest doesn't name: only its object goes
		older, err := olderCheckpoints(ctx, c, m)
		if err != nil {
			return out, v1api.Errorf(v1api.CodeRemoteFailed, err.Error())
		}
		keep(older)
	}
	if len(want) > 0 {
		missing := make([]string, 0, len(want))
		for k := range want {
			missing = append(missing, k)
		}
		slices.Sort(missing)
		return out, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("%s has no file %q (list them with GET /v1/portable/jobs/%s/files)", name, missing[0], name))
	}
	// the manifest first: it is the commit point, so an interrupted delete
	// leaves unreferenced objects at worst, never a manifest naming a gone file
	m.Files, m.Samples = files, samples
	if m.Chosen != nil && slices.ContainsFunc(gone, func(f File) bool { return f.Name == m.Chosen.File }) {
		m.Chosen = nil
	}
	if err := writeManifest(ctx, c, m); err != nil {
		return out, v1api.Errorf(v1api.CodeRemoteFailed, err.Error())
	}
	for _, f := range gone {
		if err := c.Delete(ctx, f.Key); err != nil && !errors.Is(err, remote.ErrNotFound) {
			return out, v1api.Errorf(v1api.CodeRemoteFailed, fmt.Sprintf("%s left the run's list, but deleting it failed: %v", f.Name, err))
		}
		out.Deleted = append(out.Deleted, f.Key)
		out.Bytes += f.Size
	}
	// an older checkpoint doesn't count: continuing downloads only the manifest's files
	out.Resume = resumable(m.Files)
	return out, nil
}

// resumable: a run can be continued from these files: a step checkpoint or
// its final LoRA is there.
func resumable(files []File) bool {
	for _, f := range files {
		if k := fileKind(f, false); k == "lora" || k == "checkpoint" {
			return true
		}
	}
	return false
}
