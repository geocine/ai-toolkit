package portable

import (
	"context"
	"sort"
	"strings"

	"github.com/geocine/aitoolkit/internal/remote"
)

// olderCheckpoints lists the step checkpoints a run's remote still holds
// besides the ones its manifest names: the sync keeps them when the run's
// keep_checkpoints says so (all by default), but the manifest only names
// what a resume needs (the newest). Newest first.
func olderCheckpoints(ctx context.Context, c remote.Client, m *Manifest) ([]File, error) {
	objs, err := c.List(ctx, jobKey(m.Name, "files/"))
	if err != nil {
		return nil, err
	}
	named := map[string]bool{}
	for _, list := range [][]File{m.Files, m.Samples} {
		for _, f := range list {
			named[f.Key] = true
		}
	}
	var out []File
	for _, o := range objs {
		file := o.Key[strings.LastIndex(o.Key, "/")+1:]
		if named[o.Key] || !isCheckpoint(file) {
			continue
		}
		step := stepOf(file)
		if step < 0 {
			continue
		}
		out = append(out, File{Name: file, Key: o.Key, Size: o.Size, Step: &step})
	}
	sort.SliceStable(out, func(i, j int) bool { return *out[i].Step > *out[j].Step })
	return out, nil
}
