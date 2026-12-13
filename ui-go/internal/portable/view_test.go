package portable

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/geocine/aitoolkit/internal/lossdb"
	"github.com/geocine/aitoolkit/internal/remote"
)

// Older checkpoints the sync kept (keep_checkpoints) are listed and deletable
// though the manifest names only the newest, and a stored run has a view.
func TestOlderCheckpointsAndView(t *testing.T) {
	ctx := context.Background()
	shared := t.TempDir()
	a := newNode(t, shared)
	j := setupJob(t, a, "shared")
	if _, err := SyncJob(ctx, j.ID, ReasonStart); err != nil {
		t.Fatal(err)
	}
	key := jobKey(jobName, "files/0123456789abcdef/"+jobName+"_000000100.safetensors")
	p := filepath.Join(shared, filepath.FromSlash(key))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte("old weights"), 0o644); err != nil {
		t.Fatal(err)
	}
	listed, err := ListRunFiles(ctx, "shared", jobName)
	if err != nil {
		t.Fatal(err)
	}
	var found *RunFile
	for i := range listed.Files {
		if listed.Files[i].Key == key {
			found = &listed.Files[i]
		}
	}
	if found == nil || found.Kind != "checkpoint" || !found.Older || found.Step == nil || *found.Step != 100 || found.Size != int64(len("old weights")) {
		t.Fatalf("the older checkpoint is not listed right: %+v", found)
	}
	v, err := ViewRun(ctx, "shared", jobName)
	if err != nil || v.Name != jobName || v.Samples == nil {
		t.Fatalf("view: %+v %v", v, err)
	}
	if _, err := RunLoss(ctx, "shared", jobName, lossdb.Query{Limit: 10, Stride: 1, AfterStep: -1}); err != nil {
		t.Fatalf("loss: %v", err)
	}
	_, c, err := remote.Open(ctx, "shared")
	if err != nil {
		t.Fatal(err)
	}
	if err := updateManifest(ctx, c, jobName, func(m *Manifest) { m.Lease = nil }); err != nil {
		t.Fatal(err)
	}
	got, err := DeleteRunFiles(ctx, "shared", jobName, []string{key})
	if err != nil || len(got.Deleted) != 1 {
		t.Fatalf("delete the older checkpoint: %+v %v", got, err)
	}
	if _, err := os.Stat(p); !os.IsNotExist(err) {
		t.Fatalf("the object is still there: %v", err)
	}
}
