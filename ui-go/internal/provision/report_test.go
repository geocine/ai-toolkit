package provision

import (
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/testutil"
)

// A report read while the server was up stays after it goes offline: its
// runs, and why when done ended it.
func TestReportKeptAfterOffline(t *testing.T) {
	if err := state.Open(filepath.Join(testutil.TempDir(t), "aitk_go.db")); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { state.DB.Close() })
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer tok" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		switch r.URL.Path {
		case "/v1/jobs":
			w.Write([]byte(`{"items":[{"id":"j1","name":"hyewon_kr2","type":"train","state":"failed","info":"Error: out of memory","step":0,
				"total_steps":2000,"config":{"config":{"process":[{"datasets":[{"folder_path":"/app/ai-toolkit/datasets/hyewon/"}]}]}},"policy":{"sync_remote":"mega"},"latest_checkpoint":null}]}`))
		case "/v1/lifecycle":
			w.Write([]byte(`{"mode":"destroy","state":"acting","reason":"results are safe on remotes; destroying via quickpod","cause":"done",
				"action":"destroy","results":[{"job_name":"hyewon_kr2","safe":true,"via":"none","detail":"no checkpoints to keep"}]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()
	oldBase, oldClient := reportBase, reportClient
	reportBase = func(string) string { return srv.URL }
	reportClient = func() *http.Client { return srv.Client() }
	t.Cleanup(func() { reportBase, reportClient = oldBase, oldClient })

	ctx := context.Background()
	rep, err := fetchReport(ctx, "mch_1", "tok")
	if err != nil {
		t.Fatal(err)
	}
	saveReport(ctx, "mch_1", rep)

	// a fresh process reads it back from the database
	reportMu.Lock()
	delete(reportCache, "mch_1")
	reportMu.Unlock()
	got := lastReport(ctx, "mch_1")
	if got == nil || len(got.Runs) != 1 || got.Runs[0].Name != "hyewon_kr2" || got.Runs[0].State != "failed" ||
		got.Runs[0].SyncRemote == nil || *got.Runs[0].SyncRemote != "mega" || len(got.Runs[0].Datasets) != 1 || got.Runs[0].Datasets[0] != "hyewon" {
		t.Fatalf("runs = %+v", got)
	}
	if got.Lifecycle == nil || got.Lifecycle.Cause != "done" || len(got.Lifecycle.Results) != 1 || got.Lifecycle.Results[0].Detail != "no checkpoints to keep" {
		t.Fatalf("lifecycle = %+v", got.Lifecycle)
	}

	forgetReport(ctx, "mch_1")
	if lastReport(ctx, "mch_1") != nil {
		t.Fatal("a forgotten machine's report stays")
	}
	if _, err := fetchReport(ctx, "mch_1", "wrong"); err == nil {
		t.Fatal("a rejected token still made a report")
	}
}
