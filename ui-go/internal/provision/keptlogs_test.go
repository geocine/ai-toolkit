package provision

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"testing"

	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/testutil"
)

// The studio copies the server's log and each run's as they grow, keeps them
// across a log that starts over, and stops copying a run once it ended.
func TestKeptLogsCopyAsTheyGrow(t *testing.T) {
	if err := state.Open(filepath.Join(testutil.TempDir(t), "aitk_go.db")); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { state.DB.Close() })
	var mu sync.Mutex
	logs := map[string]string{"/v1/server/log": "boot\n", "/v1/jobs/j1/log": "step 1\n"}
	reads := map[string]int{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		text, ok := logs[r.URL.Path]
		if !ok {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		reads[r.URL.Path]++
		off, _ := strconv.ParseInt(r.URL.Query().Get("offset"), 10, 64)
		off = min(off, int64(len(text)))
		json.NewEncoder(w).Encode(map[string]any{"offset": off, "next_offset": len(text), "size": len(text), "text": text[off:]})
	}))
	defer srv.Close()
	oldBase, oldClient := reportBase, reportClient
	reportBase = func(string) string { return srv.URL }
	reportClient = func() *http.Client { return srv.Client() }
	t.Cleanup(func() { reportBase, reportClient = oldBase, oldClient })

	ctx := context.Background()
	rep := &Report{Runs: []ReportRun{{ID: "j1", Name: "hyewon", State: "running"}}}
	copyLogs(ctx, "mch_1", "tok", rep)
	mu.Lock()
	logs["/v1/server/log"] += "lifecycle: waiting\n"
	logs["/v1/jobs/j1/log"] += "step 2\n"
	mu.Unlock()
	copyLogs(ctx, "mch_1", "tok", rep)
	// the server's disk was replaced: its log starts over
	mu.Lock()
	logs["/v1/server/log"] = "new\n"
	mu.Unlock()
	rep.Runs[0].State = "completed"
	copyLogs(ctx, "mch_1", "tok", rep)
	copyLogs(ctx, "mch_1", "tok", rep)

	dir := keptDir("mch_1")
	server, _ := os.ReadFile(filepath.Join(dir, "server.log"))
	if got := string(server); got != "boot\nlifecycle: waiting\n\n--- the log started over here ---\nnew\n" {
		t.Fatalf("server log = %q", got)
	}
	run, _ := os.ReadFile(runFile(dir, "j1"))
	if string(run) != "step 1\nstep 2\n" {
		t.Fatalf("run log = %q", run)
	}
	mu.Lock()
	if n := reads["/v1/jobs/j1/log"]; n != 3 {
		t.Errorf("run log read %d times, want 3 (not again once ended and copied)", n)
	}
	mu.Unlock()

	if runFile(dir, "../x") != "" || keptDir("../x") != "" {
		t.Fatal("a path outside the kept logs was accepted")
	}
	forgetKeptLogs("mch_1")
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatal("a forgotten machine's logs stay")
	}
}
