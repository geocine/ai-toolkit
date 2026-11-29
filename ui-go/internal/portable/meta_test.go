package portable

import (
	"context"
	"testing"

	"github.com/geocine/aitoolkit/internal/state"
)

// The dataset a run started from, its pick and its rating outlive the
// server: they are in the manifest on the remote, and the studio can rate a
// run there when its server is gone.
func TestRunMetaOnRemote(t *testing.T) {
	ctx := context.Background()
	shared := t.TempDir()
	a := newNode(t, shared)
	j := setupJob(t, a, "shared")
	a.use()

	if s, err := JobSnapshot(ctx, j.ID); err != nil || s.Recorded {
		t.Fatalf("snapshot before any start: %+v %v", s, err)
	}
	if _, err := SyncJob(ctx, j.ID, ReasonStart); err != nil {
		t.Fatal(err)
	}
	m := manifestOn(t, shared)
	if len(m.DatasetsAtStart) != 1 || m.DatasetsAtStart[0].Name != "set1" || len(m.DatasetsAtStart[0].Files) != 3 {
		t.Fatalf("datasets at start %+v", m.DatasetsAtStart)
	}
	s, err := JobSnapshot(ctx, j.ID)
	if err != nil || !s.Recorded || len(s.Datasets) != 1 {
		t.Fatalf("snapshot %+v %v", s, err)
	}
	if d := s.Datasets[0]; d.Images != 2 || len(d.Added)+len(d.Removed)+len(d.Changed) != 0 {
		t.Fatalf("unchanged dataset reported %+v", d)
	}

	// an edited caption and a new photo after the start show as changes
	write(t, a.ds("set1", "a.txt"), "caption a, edited")
	write(t, a.ds("set1", "c.png"), "png-c")
	s, _ = JobSnapshot(ctx, j.ID)
	if d := s.Datasets[0]; len(d.Changed) != 1 || d.Changed[0] != "a.txt" || len(d.Added) != 1 || d.Added[0] != "c.png" {
		t.Fatalf("changes %+v", d)
	}
	// a later checkpoint sync keeps the start's snapshot, not the edited set
	if _, err := SyncJob(ctx, j.ID, ReasonCheckpoint); err != nil {
		t.Fatal(err)
	}
	if m := manifestOn(t, shared); len(m.DatasetsAtStart[0].Files) != 3 {
		t.Fatalf("snapshot moved with a checkpoint sync: %+v", m.DatasetsAtStart)
	}

	// rating on the server goes to the remote
	o, _ := state.NewOutcome("great", "sharp likeness at step 20")
	if err := state.SetOutcome(ctx, j.ID, o); err != nil {
		t.Fatal(err)
	}
	PushMeta(ctx, j.ID)
	if m := manifestOn(t, shared); m.Outcome == nil || m.Outcome.Rating != "great" {
		t.Fatalf("outcome on remote %+v", m.Outcome)
	}

	// the studio re-rates the run on the remote; the server's next sync
	// keeps that when it has none of its own
	state.SetOutcome(ctx, j.ID, nil)
	poor, _ := state.NewOutcome("poor", "")
	if err := RateRemote(ctx, "shared", jobName, poor); err != nil {
		t.Fatal(err)
	}
	if _, err := SyncJob(ctx, j.ID, ReasonCheckpoint); err != nil {
		t.Fatal(err)
	}
	if m := manifestOn(t, shared); m.Outcome == nil || m.Outcome.Rating != "poor" {
		t.Fatalf("studio rating lost: %+v", m.Outcome)
	}
	list, err := ListRemoteJobs(ctx, "shared")
	if err != nil || len(list) != 1 || list[0].Outcome == nil || list[0].Outcome.Rating != "poor" || list[0].DatasetFiles != 3 {
		t.Fatalf("listing %+v %v", list, err)
	}
	if err := RateRemote(ctx, "shared", "nope", poor); code(err) != "not_found" {
		t.Errorf("unknown run: %v", err)
	}
	if _, err := state.NewOutcome("meh", ""); err == nil {
		t.Error("bad rating accepted")
	}
}
