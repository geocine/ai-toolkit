package lifecycle

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/geocine/aitoolkit/internal/paths"
	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/settings"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/store"
	"github.com/geocine/aitoolkit/internal/testutil"
	"github.com/geocine/aitoolkit/internal/uploads"
)

const ddl = `
CREATE TABLE "Settings" ("id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT, "key" TEXT NOT NULL, "value" TEXT NOT NULL);
CREATE UNIQUE INDEX "Settings_key_key" ON "Settings"("key");
CREATE TABLE "Queue" ("id" INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT, "gpu_ids" TEXT NOT NULL, "is_running" BOOLEAN NOT NULL DEFAULT false);
CREATE TABLE "Job" ("id" TEXT NOT NULL PRIMARY KEY, "name" TEXT NOT NULL, "gpu_ids" TEXT NOT NULL, "job_config" TEXT NOT NULL,
  "created_at" DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, "updated_at" DATETIME NOT NULL, "status" TEXT NOT NULL DEFAULT 'stopped',
  "stop" BOOLEAN NOT NULL DEFAULT false, "return_to_queue" BOOLEAN NOT NULL DEFAULT false, "step" INTEGER NOT NULL DEFAULT 0,
  "total_steps" INTEGER, "info" TEXT NOT NULL DEFAULT '', "speed_string" TEXT NOT NULL DEFAULT '', "queue_position" INTEGER NOT NULL DEFAULT 0,
  "pid" INTEGER, "job_type" TEXT NOT NULL DEFAULT 'train', "job_ref" TEXT, "save_now" BOOLEAN NOT NULL DEFAULT false,
  "sample_now" BOOLEAN NOT NULL DEFAULT false);
CREATE UNIQUE INDEX "Job_name_key" ON "Job"("name");
`

type env_ struct {
	root, shared string
}

func setup(t *testing.T) *env_ {
	t.Helper()
	root := testutil.TempDir(t)
	dbPath := filepath.Join(root, "aitk_db.db")
	db, err := sql.Open("sqlite", store.FileURI(dbPath))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(ddl); err != nil {
		t.Fatal(err)
	}
	db.Close()
	paths.ToolkitRoot, paths.DBPath = root, dbPath
	paths.DefaultTrainFolder = filepath.Join(root, "output")
	paths.DefaultDatasetsFolder = filepath.Join(root, "datasets")
	paths.DefaultDataRoot = filepath.Join(root, "data")
	settings.Flush()
	if err := store.Open(dbPath); err != nil {
		t.Fatal(err)
	}
	if err := state.Open(filepath.Join(root, "aitk_go.db")); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { store.DB.Close(); state.DB.Close() })
	shared := filepath.Join(root, "shared")
	os.MkdirAll(shared, 0o755)
	cfg, _ := json.Marshal(map[string]string{"path": shared})
	if _, err := remote.Create(context.Background(), "shared", "fs", cfg, nil); err != nil {
		t.Fatal(err)
	}
	pollEvery = 20 * time.Millisecond
	return &env_{root: root, shared: shared}
}

func write(t *testing.T, p, data string) {
	t.Helper()
	os.MkdirAll(filepath.Dir(p), 0o755)
	if err := os.WriteFile(p, []byte(data), 0o644); err != nil {
		t.Fatal(err)
	}
}

// finishedJob creates a job that ran and ended with status (and, with
// checkpoint, a final model file in its folder).
func (e *env_) finishedJob(t *testing.T, name, status, info string, checkpoint bool) *store.Job {
	t.Helper()
	ctx := context.Background()
	cfg, _ := json.Marshal(map[string]any{"job": "extension", "config": map[string]any{"name": name,
		"process": []any{map[string]any{"type": "diffusion_trainer", "training_folder": filepath.Join(e.root, "output")}}}})
	j, err := store.CreateJob(ctx, store.NewJob{Name: name, GpuIDs: "0", JobConfig: string(cfg)})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := state.StartAttempt(ctx, j.ID, 0, false); err != nil {
		t.Fatal(err)
	}
	if checkpoint {
		write(t, filepath.Join(e.root, "output", name, name+".safetensors"), "final weights of "+name)
	}
	if _, err := state.EndAttempt(ctx, j.ID, status, info, 20); err != nil {
		t.Fatal(err)
	}
	j, err = store.UpdateJob(ctx, j.ID, store.Fields{"status": status, "info": info, "step": 20, "total_steps": 20})
	if err != nil {
		t.Fatal(err)
	}
	return j
}

// fakeProvider records calls.
type fakeProvider struct {
	mu    sync.Mutex
	calls []string
	err   error
}

func (f *fakeProvider) Name() string { return "fake" }
func (f *fakeProvider) Stop(context.Context) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, "stop")
	return "stopped", f.err
}
func (f *fakeProvider) Destroy(context.Context) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, "destroy")
	return "destroyed", f.err
}
func (f *fakeProvider) Calls() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.calls...)
}

func startManager(t *testing.T, c Config, p Provider) *Manager {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	c, err := normalize(c)
	if err != nil {
		t.Fatal(err)
	}
	m := newManager(ctx, c, p)
	mgrMu.Lock()
	mgr = m
	mgrMu.Unlock()
	return m
}

func waitState(t *testing.T, m *Manager, want string) Status {
	t.Helper()
	deadline := time.Now().Add(30 * time.Second)
	for {
		m.evaluate()
		s := m.Snapshot()
		if s.State == want {
			return s
		}
		if time.Now().After(deadline) {
			t.Fatalf("state %s (%s), want %s", s.State, s.Reason, want)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestDestroyAfterVerifiedSync(t *testing.T) {
	e := setup(t)
	ctx := context.Background()
	j := e.finishedJob(t, "lora_a", "completed", "Job completed", true)
	rn := "shared"
	state.SetPolicy(ctx, j.ID, state.Policy{SyncRemote: &rn})

	p := &fakeProvider{}
	m := startManager(t, Config{Mode: ModeDestroy, DelayS: 0, DryRun: true}, p)
	s := waitState(t, m, StateDone)
	if !strings.Contains(s.Reason, "dry run") || len(p.Calls()) != 0 {
		t.Fatalf("dry run called the provider or said %q: %v", s.Reason, p.Calls())
	}
	if len(s.Results) != 1 || !s.Results[0].Safe || s.Results[0].Via != "sync:shared" {
		t.Fatalf("results: %+v", s.Results)
	}
	// the saver pushed the final file itself (no sync had run)
	if _, err := os.Stat(filepath.Join(e.shared, "jobs", "lora_a", "manifest.json")); err != nil {
		t.Fatal(err)
	}
	// done stays done for that ending
	m.evaluate()
	if m.Snapshot().State != StateDone {
		t.Fatal("re-armed after done")
	}

	// for real (fake provider): a config change decides afresh
	f := false
	if _, err := Update(ctx, Patch{DryRun: &f}); err != nil {
		t.Fatal(err)
	}
	waitState(t, m, StateDone)
	if c := p.Calls(); len(c) != 1 || c[0] != "destroy" {
		t.Fatalf("provider calls %v", c)
	}
}

func TestHeldWhenResultsOnlyHere(t *testing.T) {
	e := setup(t)
	e.finishedJob(t, "lora_b", "completed", "Job completed", true)
	p := &fakeProvider{}
	m := startManager(t, Config{Mode: ModeStop}, p)
	s := waitState(t, m, StateHeld)
	if !strings.Contains(s.Reason, "results only on this server") || len(p.Calls()) != 0 {
		t.Fatalf("%q %v", s.Reason, p.Calls())
	}
	if len(s.Results) != 1 || s.Results[0].Safe {
		t.Fatalf("%+v", s.Results)
	}
}

func TestUploadSaverReplacesMismatch(t *testing.T) {
	e := setup(t)
	ctx := context.Background()
	j := e.finishedJob(t, "lora_c", "completed", "Job completed", true)
	// the upload remote holds an object of the wrong size: not proof
	rn := "shared"
	state.SetPolicy(ctx, j.ID, state.Policy{AutoUploadRemote: &rn})
	write(t, filepath.Join(e.shared, "jobs", "lora_c", "lora_c.safetensors"), "short")
	uctx, cancel := context.WithCancel(ctx)
	defer cancel()
	go uploads.Run(uctx)
	res := verifyJob(ctx, j)
	// the upload saver re-uploads the newest file, so the second Stat matches
	if !res.Safe || res.Via != "upload:shared" {
		t.Fatalf("%+v", res)
	}
	o, _ := os.Stat(filepath.Join(e.shared, "jobs", "lora_c", "lora_c.safetensors"))
	if o.Size() != int64(len("final weights of lora_c")) {
		t.Fatalf("remote size %d", o.Size())
	}
}

func TestCountdownCancelExtendAndNewJob(t *testing.T) {
	e := setup(t)
	ctx := context.Background()
	e.finishedJob(t, "lora_d", "completed", "Job completed", false)
	p := &fakeProvider{}
	m := startManager(t, Config{Mode: ModeDestroy, DelayS: 600}, p)
	m.evaluate()
	s := m.Snapshot()
	if s.State != StateCountdown || s.Deadline == nil || s.JobName == nil || *s.JobName != "lora_d" {
		t.Fatalf("%+v", s)
	}
	first := *s.Deadline
	if s, err := Extend(5 * time.Minute); err != nil || !s.Deadline.Equal(first.Add(5*time.Minute)) {
		t.Fatalf("extend: %v %+v", err, s)
	}
	if _, err := Now(); err != nil {
		t.Fatal(err)
	}
	// /now acts at once; no checkpoints means nothing to keep
	waitState(t, m, StateDone)
	if c := p.Calls(); len(c) != 1 {
		t.Fatalf("calls %v", c)
	}

	// a new job ends: countdown again; cancel holds for that ending
	j2 := e.finishedJob(t, "lora_e", "completed", "Job completed", false)
	waitState(t, m, StateCountdown)
	if _, err := Cancel(); err != nil {
		t.Fatal(err)
	}
	m.evaluate()
	if s := m.Snapshot(); s.State != StateCancelled {
		t.Fatalf("%+v", s)
	}
	if _, err := Cancel(); !errors.Is(err, ErrConflict) {
		t.Fatalf("second cancel: %v", err)
	}
	// a restart keeps it cancelled
	m2 := startManager(t, Config{Mode: ModeDestroy, DelayS: 600}, p)
	m2.restoreHandled()
	m2.evaluate()
	if s := m2.Snapshot(); s.State != StateCancelled {
		t.Fatalf("after restart: %+v", s)
	}
	m = m2

	// work queued: back to waiting, and /now is refused while it runs
	store.UpdateJob(ctx, j2.ID, store.Fields{"status": "queued"})
	s = waitState(t, m, StateWaiting)
	if !strings.Contains(s.Reason, "lora_e") {
		t.Fatalf("%q", s.Reason)
	}
	if _, err := Now(); !errors.Is(err, ErrConflict) {
		t.Fatalf("now while queued: %v", err)
	}
	// it ends again: a new countdown, which a queued job cancels
	state.StartAttempt(ctx, j2.ID, 20, false)
	state.EndAttempt(ctx, j2.ID, "completed", "", 20)
	store.UpdateJob(ctx, j2.ID, store.Fields{"status": "completed"})
	waitState(t, m, StateCountdown)
	store.UpdateJob(ctx, j2.ID, store.Fields{"status": "running"})
	s = waitState(t, m, StateWaiting)
	if !strings.Contains(s.Reason, "countdown cancelled") {
		t.Fatalf("%q", s.Reason)
	}
}

func TestTriggerOn(t *testing.T) {
	e := setup(t)
	e.finishedJob(t, "lora_f", "error", "Traceback: boom", false)
	m := startManager(t, Config{Mode: ModeStop, DelayS: 600}, &fakeProvider{})
	m.evaluate()
	if s := m.Snapshot(); s.State != StateWaiting || !strings.Contains(s.Reason, "failed") {
		t.Fatalf("%+v", s)
	}
	on := OnAny
	if _, err := Update(context.Background(), Patch{On: &on}); err != nil {
		t.Fatal(err)
	}
	if s := m.Snapshot(); s.State != StateCountdown {
		t.Fatalf("%+v", s)
	}
	keep := ModeKeep
	if s, _ := Update(context.Background(), Patch{Mode: &keep}); s.State != StateOff {
		t.Fatalf("%+v", s)
	}
	bad := "explode"
	if _, err := Update(context.Background(), Patch{Mode: &bad}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("%v", err)
	}
}

func TestConfigFromEnv(t *testing.T) {
	t.Setenv("AITK_WHEN_DONE", "destroy")
	t.Setenv("AITK_WHEN_DONE_DELAY", "90s")
	t.Setenv("AITK_WHEN_DONE_ON", "any")
	t.Setenv("AITK_WHEN_DONE_DRY_RUN", "1")
	c, err := normalize(configFromEnv(Config{DelayS: 600}))
	if err != nil || c != (Config{Mode: ModeDestroy, On: OnAny, DelayS: 90, DryRun: true, LimitAction: ModeStop, IdleAction: ModeStop, IdleGPU: DefaultIdleGPU}) {
		t.Fatalf("%+v %v", c, err)
	}
	t.Setenv("AITK_WHEN_DONE_DELAY", "5")
	if c := configFromEnv(Config{}); c.DelayS != 300 {
		t.Fatalf("bare minutes: %+v", c)
	}
}

// provider HTTP: recorded against an httptest server, never the real APIs

type recorded struct {
	method, path, auth, body string
	query, apiKey            string // raw query; X-API-Key
}

func fakeAPI(t *testing.T, answer func(r recorded) (int, string)) (*httptest.Server, *[]recorded) {
	t.Helper()
	var mu sync.Mutex
	var got []recorded
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		rec := recorded{r.Method, r.URL.Path, r.Header.Get("Authorization"), string(b), r.URL.RawQuery, r.Header.Get("X-API-Key")}
		mu.Lock()
		got = append(got, rec)
		mu.Unlock()
		status, body := answer(rec)
		w.WriteHeader(status)
		io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv, &got
}

// clearProviderEnv unsets every variable detectProvider reads.
func clearProviderEnv(t *testing.T) {
	t.Helper()
	for _, k := range []string{"AITK_WHEN_DONE_PROVIDER", "AITK_WHEN_DONE_CMD", "RUNPOD_POD_ID", "RUNPOD_API_KEY", "AITK_RUNPOD_API_KEY",
		"CONTAINER_ID", "CONTAINER_API_KEY", "AITK_VAST_API_KEY", "CONTAINER_LABEL", "QUICKPOD_PORT_8675", "AITK_QUICKPOD_API_KEY"} {
		t.Setenv(k, "")
	}
}

// fakeRunPod points both RunPod API bases at srv (v2 under /v2, v1 under /v1).
func fakeRunPod(t *testing.T, srv *httptest.Server) {
	t.Helper()
	runpodAPI, runpodV1API = srv.URL, srv.URL+"/v1"
	t.Cleanup(func() { runpodAPI, runpodV1API = "https://api.runpod.io", "https://rest.runpod.io/v1" })
}

func TestRunPodTerminate(t *testing.T) {
	srv, got := fakeAPI(t, func(r recorded) (int, string) {
		if r.method == "POST" {
			return http.StatusOK, `{"id":"abc123","status":"RUNNING","actions":["stop","restart","terminate"]}`
		}
		return http.StatusNoContent, ""
	})
	fakeRunPod(t, srv)
	clearProviderEnv(t)
	t.Setenv("RUNPOD_POD_ID", "abc123")
	t.Setenv("RUNPOD_API_KEY", "pod-key")
	t.Setenv("AITK_RUNPOD_API_KEY", "full-key")
	p := detectProvider()
	if p.Name() != "runpod" || p.(*runPod).podKey {
		t.Fatalf("%s %+v", p.Name(), p)
	}
	detail, err := p.Destroy(context.Background())
	if err != nil || !strings.Contains(detail, "terminated") || strings.Contains(detail, "v1") {
		t.Fatalf("%q %v", detail, err)
	}
	if _, err := p.Stop(context.Background()); err != nil {
		t.Fatal(err)
	}
	g := *got
	if len(g) != 2 || g[0].method != "DELETE" || g[0].path != "/v2/pods/abc123" || g[0].auth != "Bearer full-key" || g[0].body != "" {
		t.Fatalf("%+v", g)
	}
	if g[1].method != "POST" || g[1].path != "/v2/pods/abc123/action" || g[1].auth != "Bearer full-key" || g[1].body != `{"action":"stop"}` {
		t.Fatalf("%+v", g[1])
	}
}

func TestRunPodPodKeyFallsBackToStop(t *testing.T) {
	// a full key (AITK_RUNPOD_API_KEY) whose terminate v2 refuses stops through v2
	srv, got := fakeAPI(t, func(r recorded) (int, string) {
		if r.method == "DELETE" {
			return http.StatusForbidden, `{"error":"insufficient permissions"}`
		}
		return http.StatusOK, `{"id":"abc123","status":"EXITED"}`
	})
	fakeRunPod(t, srv)
	p := &runPod{id: "abc123", key: "full-key"}
	detail, err := p.Destroy(context.Background())
	if err != nil || !strings.Contains(detail, "stopped") || strings.Contains(detail, "v1") || !strings.Contains(detail, "AITK_RUNPOD_API_KEY") {
		t.Fatalf("%q %v", detail, err)
	}
	if g := *got; len(g) != 2 || g[0].method+" "+g[0].path != "DELETE /v2/pods/abc123" ||
		g[1].method+" "+g[1].path != "POST /v2/pods/abc123/action" || g[1].auth != "Bearer full-key" {
		t.Fatalf("%+v", g)
	}

	// the pod's own RUNPOD_API_KEY before the cutoff: both terminates and the
	// v2 stop are refused, and the v1 stop is the one that works
	t.Cleanup(func() { now = time.Now })
	now = func() time.Time { return v1Retire.Add(-time.Hour) }
	srvPod, gotPod := fakeAPI(t, func(r recorded) (int, string) {
		if r.method == "POST" && r.path == "/v1/pods/abc123/stop" {
			return http.StatusOK, `{"id":"abc123","desiredStatus":"EXITED"}`
		}
		return http.StatusForbidden, `{"error":"insufficient permissions"}`
	})
	fakeRunPod(t, srvPod)
	clearProviderEnv(t)
	t.Setenv("RUNPOD_POD_ID", "abc123")
	t.Setenv("RUNPOD_API_KEY", "pod-key")
	pod := detectProvider()
	if rp, ok := pod.(*runPod); !ok || !rp.podKey {
		t.Fatalf("%+v", pod)
	}
	detail, err = pod.Destroy(context.Background())
	if err != nil || !strings.Contains(detail, "stopped through API v1") || !strings.Contains(detail, "the API key may not terminate") ||
		!strings.Contains(detail, "AITK_RUNPOD_API_KEY") {
		t.Fatalf("%q %v", detail, err)
	}
	want := []string{"DELETE /v2/pods/abc123", "DELETE /v1/pods/abc123", "POST /v2/pods/abc123/action", "POST /v1/pods/abc123/stop"}
	if g := *gotPod; len(g) != len(want) {
		t.Fatalf("%+v", g)
	}
	for i, w := range want {
		if r := (*gotPod)[i]; r.method+" "+r.path != w || r.auth != "Bearer pod-key" {
			t.Fatalf("call %d: %+v, want %s", i, r, w)
		}
	}

	// other errors are errors, not a silent stop
	srv2, _ := fakeAPI(t, func(recorded) (int, string) { return http.StatusInternalServerError, "boom" })
	runpodAPI = srv2.URL
	if _, err := p.Destroy(context.Background()); err == nil || !strings.Contains(err.Error(), "500") {
		t.Fatalf("%v", err)
	}
	if _, err := (&runPod{id: "x"}).Destroy(context.Background()); err == nil {
		t.Fatal("no key accepted")
	}
}

// The pod-scoped key v2 refuses is retried on v1 until v1 retires.
func TestRunPodPodKeyFallsBackToV1(t *testing.T) {
	srv, got := fakeAPI(t, func(r recorded) (int, string) {
		if strings.HasPrefix(r.path, "/v2/") {
			return http.StatusUnauthorized, `{"error":"unauthorized"}`
		}
		if r.method == "POST" {
			return http.StatusOK, `{"id":"abc123","desiredStatus":"EXITED"}`
		}
		return http.StatusNoContent, ""
	})
	fakeRunPod(t, srv)
	t.Cleanup(func() { now = time.Now })
	clearProviderEnv(t)
	t.Setenv("RUNPOD_POD_ID", "abc123")
	t.Setenv("RUNPOD_API_KEY", "pod-key")
	p := detectProvider()
	if rp, ok := p.(*runPod); !ok || !rp.podKey || rp.key != "pod-key" {
		t.Fatalf("%+v", p)
	}

	now = func() time.Time { return v1Retire.Add(-time.Hour) }
	detail, err := p.Destroy(context.Background())
	if err != nil || !strings.Contains(detail, "terminated through API v1") || !strings.Contains(detail, "2026-11-15") {
		t.Fatalf("%q %v", detail, err)
	}
	if detail, err := p.Stop(context.Background()); err != nil || !strings.Contains(detail, "stopped through API v1") {
		t.Fatalf("%q %v", detail, err)
	}
	g := *got
	want := []string{"DELETE /v2/pods/abc123", "DELETE /v1/pods/abc123", "POST /v2/pods/abc123/action", "POST /v1/pods/abc123/stop"}
	if len(g) != len(want) {
		t.Fatalf("%+v", g)
	}
	for i, w := range want {
		if g[i].method+" "+g[i].path != w || g[i].auth != "Bearer pod-key" {
			t.Fatalf("call %d: %+v, want %s", i, g[i], w)
		}
	}
	if g[1].body != "" || g[3].body != "" {
		t.Fatalf("v1 calls carry no body: %+v", g)
	}

	// on and after the cutoff v1 is never tried: the refusal is the answer
	*got = nil
	now = func() time.Time { return v1Retire }
	if _, err := p.Destroy(context.Background()); err == nil || !strings.Contains(err.Error(), "401") {
		t.Fatalf("after the cutoff: %v", err)
	}
	for _, r := range *got {
		if !strings.HasPrefix(r.path, "/v2/") {
			t.Fatalf("v1 called after the cutoff: %+v", *got)
		}
	}
	if len(*got) != 2 {
		t.Fatalf("terminate, then stop: %+v", *got)
	}

	// a full key (AITK_RUNPOD_API_KEY) never falls back to v1
	*got = nil
	now = func() time.Time { return v1Retire.Add(-time.Hour) }
	if _, err := (&runPod{id: "abc123", key: "full-key"}).Stop(context.Background()); err == nil {
		t.Fatal("refused full key stopped")
	}
	if g := *got; len(g) != 1 || g[0].path != "/v2/pods/abc123/action" {
		t.Fatalf("%+v", g)
	}
}

func TestQuickPodStopAndDestroy(t *testing.T) {
	srv, got := fakeAPI(t, func(r recorded) (int, string) {
		if strings.HasSuffix(r.path, "/destroypod") {
			return http.StatusOK, `{"message":"Pod destroy command sent","pod_uuid":"a1b2c3d4-e5f6"}`
		}
		return http.StatusOK, `{"result":"Pod stop command sent"}`
	})
	quickpodAPI = srv.URL
	t.Cleanup(func() { quickpodAPI = "https://api.quickpod.org" })
	clearProviderEnv(t)
	t.Setenv("CONTAINER_LABEL", "a1b2c3d4-e5f6")
	t.Setenv("QUICKPOD_PORT_8675", "40123")
	t.Setenv("AITK_QUICKPOD_API_KEY", "qpk_abc.secret")
	p := detectProvider()
	if p.Name() != "quickpod" {
		t.Fatal(p.Name())
	}
	detail, err := p.Destroy(context.Background())
	if err != nil || !strings.Contains(detail, "destroyed") || !strings.Contains(detail, "Pod destroy command sent") {
		t.Fatalf("%q %v", detail, err)
	}
	detail, err = p.Stop(context.Background())
	if err != nil || !strings.Contains(detail, "stopped") || !strings.Contains(detail, "Pod stop command sent") {
		t.Fatalf("%q %v", detail, err)
	}
	g := *got
	if len(g) != 2 {
		t.Fatalf("%+v", g)
	}
	for i, path := range []string{"/update/api/destroypod", "/update/api/stoppod"} {
		r := g[i]
		if r.method != "GET" || r.path != path || r.query != "pod_uuid=a1b2c3d4-e5f6" || r.apiKey != "qpk_abc.secret" || r.auth != "ApiKey qpk_abc.secret" {
			t.Fatalf("call %d: %+v", i, r)
		}
	}

	// a non-2xx answer is a failure that carries QuickPod's text; a refused
	// destroy falls back to stop
	srv2, got2 := fakeAPI(t, func(r recorded) (int, string) {
		if strings.HasSuffix(r.path, "/destroypod") {
			return http.StatusForbidden, `{"error":"forbidden"}`
		}
		return http.StatusInternalServerError, `{"message":"machine offline"}`
	})
	quickpodAPI = srv2.URL
	if _, err := p.Stop(context.Background()); err == nil || !strings.Contains(err.Error(), "machine offline") {
		t.Fatalf("%v", err)
	}
	if _, err := p.Destroy(context.Background()); err == nil || !strings.Contains(err.Error(), "forbidden") || !strings.Contains(err.Error(), "stop") {
		t.Fatalf("%v", err)
	}
	if n := len(*got2); n != 3 {
		t.Fatalf("stop, then destroy and its stop fallback: %+v", *got2)
	}
	if _, err := (&quickPod{id: "x"}).Stop(context.Background()); err == nil {
		t.Fatal("no key accepted")
	}

	// a refused destroy whose stop works is a stop, and says the key may not destroy
	srv3, got3 := fakeAPI(t, func(r recorded) (int, string) {
		if strings.HasSuffix(r.path, "/destroypod") {
			return http.StatusForbidden, `{"error":"forbidden"}`
		}
		return http.StatusOK, `{"message":"Pod stop command sent"}`
	})
	quickpodAPI = srv3.URL
	detail, err = p.Destroy(context.Background())
	if err != nil || !strings.Contains(detail, "stopped") || !strings.Contains(detail, "the API key may not destroy") ||
		!strings.Contains(detail, "Pod stop command sent") {
		t.Fatalf("%q %v", detail, err)
	}
	g3 := *got3
	if len(g3) != 2 {
		t.Fatalf("destroy, then stop: %+v", g3)
	}
	for i, path := range []string{"/update/api/destroypod", "/update/api/stoppod"} {
		r := g3[i]
		if r.method != "GET" || r.path != path || r.query != "pod_uuid=a1b2c3d4-e5f6" || r.apiKey != "qpk_abc.secret" || r.auth != "ApiKey qpk_abc.secret" {
			t.Fatalf("call %d: %+v", i, r)
		}
	}

	// the explicit choice works without the port mapping; detection needs all three
	t.Setenv("QUICKPOD_PORT_8675", "")
	if p := detectProvider(); p.Name() != "exit" {
		t.Fatalf("without QUICKPOD_PORT_8675: %s", p.Name())
	}
	t.Setenv("AITK_WHEN_DONE_PROVIDER", "quickpod")
	if p := detectProvider(); p.Name() != "quickpod" {
		t.Fatal(p.Name())
	}
}

// QuickPod is detected after RunPod and Vast.ai, so their order is unchanged.
func TestDetectionOrder(t *testing.T) {
	clearProviderEnv(t)
	t.Setenv("CONTAINER_LABEL", "a1b2c3d4")
	t.Setenv("QUICKPOD_PORT_8675", "40123")
	t.Setenv("AITK_QUICKPOD_API_KEY", "qpk_abc.secret")
	t.Setenv("CONTAINER_ID", "4242")
	t.Setenv("CONTAINER_API_KEY", "inst-key")
	if p := detectProvider(); p.Name() != "vast" {
		t.Fatalf("vast and quickpod env: %s", p.Name())
	}
	t.Setenv("RUNPOD_POD_ID", "abc123")
	if p := detectProvider(); p.Name() != "runpod" {
		t.Fatalf("runpod, vast and quickpod env: %s", p.Name())
	}
	t.Setenv("AITK_WHEN_DONE_CMD", "true")
	if p := detectProvider(); p.Name() != "command" {
		t.Fatalf("with a command: %s", p.Name())
	}
}

func TestVastDestroyAndStop(t *testing.T) {
	srv, got := fakeAPI(t, func(r recorded) (int, string) { return http.StatusOK, `{"success": true}` })
	vastAPI = srv.URL + "/api/v0"
	t.Cleanup(func() { vastAPI = "https://console.vast.ai/api/v0" })
	t.Setenv("RUNPOD_POD_ID", "")
	t.Setenv("CONTAINER_ID", "4242")
	t.Setenv("CONTAINER_API_KEY", "inst-key")
	p := detectProvider()
	if p.Name() != "vast" {
		t.Fatal(p.Name())
	}
	if _, err := p.Destroy(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Stop(context.Background()); err != nil {
		t.Fatal(err)
	}
	g := *got
	if len(g) != 2 || g[0].method != "DELETE" || g[0].path != "/api/v0/instances/4242/" || g[0].auth != "Bearer inst-key" {
		t.Fatalf("%+v", g)
	}
	if g[1].method != "PUT" || !strings.Contains(g[1].body, `"state":"stopped"`) {
		t.Fatalf("%+v", g[1])
	}
	// success: false is a failure
	srv2, _ := fakeAPI(t, func(recorded) (int, string) { return http.StatusOK, `{"success": false, "msg": "nope"}` })
	vastAPI = srv2.URL + "/api/v0"
	if _, err := p.Destroy(context.Background()); err == nil || !strings.Contains(err.Error(), "nope") {
		t.Fatalf("%v", err)
	}
}

func TestCommandAndExitProviders(t *testing.T) {
	cmd := "echo action=$AITK_WHEN_DONE_ACTION"
	if runtime.GOOS == "windows" {
		cmd = "echo action=%AITK_WHEN_DONE_ACTION%"
	}
	t.Setenv("AITK_WHEN_DONE_CMD", cmd)
	p := detectProvider()
	if p.Name() != "command" {
		t.Fatal(p.Name())
	}
	detail, err := p.Destroy(context.Background())
	if err != nil || !strings.Contains(detail, "action=destroy") {
		t.Fatalf("%q %v", detail, err)
	}
	t.Setenv("AITK_WHEN_DONE_CMD", "")
	t.Setenv("RUNPOD_POD_ID", "")
	t.Setenv("CONTAINER_ID", "")
	exited := make(chan struct{})
	SetExit(func() { close(exited) })
	exitDelay = 0
	p = detectProvider()
	if p.Name() != "exit" {
		t.Fatal(p.Name())
	}
	if _, err := p.Stop(context.Background()); err != nil {
		t.Fatal(err)
	}
	select {
	case <-exited:
	case <-time.After(5 * time.Second):
		t.Fatal("exit not called")
	}
}

// Caption jobs are work while they run but never arm when done; an inference
// engine neither holds nor arms it.
func TestOnlyTrainingRunsArm(t *testing.T) {
	e := setup(t)
	ctx := context.Background()
	cap := e.finishedJob(t, "set_caption", "completed", "Captioning completed", false)
	store.UpdateJob(ctx, cap.ID, store.Fields{"job_type": "caption"})
	m := startManager(t, Config{Mode: ModeDestroy, DelayS: 600}, &fakeProvider{})
	m.evaluate()
	if s := m.Snapshot(); s.State != StateWaiting || !strings.Contains(s.Reason, "no job has finished") {
		t.Fatalf("finished caption job: %+v", s)
	}
	run := e.finishedJob(t, "lora_t", "completed", "Job completed", false)
	waitState(t, m, StateCountdown)

	// a running caption job holds the countdown like any work
	store.UpdateJob(ctx, cap.ID, store.Fields{"status": "running"})
	waitState(t, m, StateWaiting)
	store.UpdateJob(ctx, cap.ID, store.Fields{"status": "completed"})
	if s := waitState(t, m, StateCountdown); *s.JobName != "lora_t" {
		t.Fatalf("armed by %v", *s.JobName)
	}

	// a running engine does not hold it, and stopping it does not disarm it
	eng := e.finishedJob(t, "engine", "running", "Engine ready", false)
	store.UpdateJob(ctx, eng.ID, store.Fields{"job_type": "inference", "status": "running"})
	m.evaluate()
	if s := m.Snapshot(); s.State != StateCountdown {
		t.Fatalf("with an engine running: %+v", s)
	}
	store.UpdateJob(ctx, eng.ID, store.Fields{"status": "stopped"})
	m.evaluate()
	if s := m.Snapshot(); s.State != StateCountdown || *s.JobName != run.Name {
		t.Fatalf("after the engine stopped: %+v", s)
	}
}

// With on any, an interrupted run that was not resumed is an ending.
func TestInterruptedEndsAfterGrace(t *testing.T) {
	e := setup(t)
	e.finishedJob(t, "lora_i", "error", "Job process terminated with signal SIGKILL.", false)
	m := startManager(t, Config{Mode: ModeStop, On: OnAny, DelayS: 600}, &fakeProvider{})
	m.evaluate()
	if s := m.Snapshot(); s.State != StateWaiting {
		t.Fatalf("within the grace: %+v", s)
	}
	m.now = func() time.Time { return time.Now().Add(interruptGrace + time.Second) }
	m.evaluate()
	if s := m.Snapshot(); s.State != StateCountdown {
		t.Fatalf("after the grace: %+v", s)
	}
}

// An ending acted on is not acted on again after a restart, and transfers in
// flight hold the action at the deadline.
func TestDonePersistsAndTransfersHold(t *testing.T) {
	e := setup(t)
	e.finishedJob(t, "lora_p", "completed", "Job completed", false)
	p := &fakeProvider{}
	m := startManager(t, Config{Mode: ModeStop, DelayS: 0}, p)
	work := "1 upload(s)"
	m.transfers = func(context.Context) string { return work }
	m.evaluate()
	if s := m.Snapshot(); s.State != StateCountdown || !strings.Contains(s.Reason, "waiting for 1 upload(s)") {
		t.Fatalf("with an upload in flight: %+v", s)
	}
	if _, err := Now(); !errors.Is(err, ErrConflict) {
		t.Fatalf("now with an upload in flight: %v", err)
	}
	work = ""
	waitState(t, m, StateDone)

	m2 := startManager(t, Config{Mode: ModeStop, DelayS: 0}, p)
	m2.transfers = func(context.Context) string { return "" }
	m2.restoreHandled()
	m2.evaluate()
	time.Sleep(50 * time.Millisecond)
	if s := m2.Snapshot(); s.State != StateWaiting || !strings.Contains(s.Reason, "already handled") {
		t.Fatalf("after restart: %+v", s)
	}
	if c := p.Calls(); len(c) != 1 {
		t.Fatalf("calls %v", c)
	}
}

func TestTriggersFromEnv(t *testing.T) {
	t.Setenv("AITK_WHEN_DONE_LIMIT", "10")
	t.Setenv("AITK_WHEN_DONE_LIMIT_ACTION", "destroy")
	t.Setenv("AITK_WHEN_DONE_IDLE", "45m")
	t.Setenv("AITK_WHEN_DONE_IDLE_GPU", "8%")
	t.Setenv("AITK_WHEN_DONE_STALL", "20")
	t.Setenv("AITK_WHEN_DONE_STALL_STOP", "1")
	c, err := normalize(configFromEnv(Config{DelayS: 600}))
	if err != nil || c.LimitH != 10 || c.LimitAction != ModeDestroy || c.IdleMin != 45 || c.IdleAction != ModeStop ||
		c.IdleGPU != 8 || c.StallMin != 20 || !c.StallStop {
		t.Fatalf("%+v %v", c, err)
	}
	if _, err := normalize(Config{LimitAction: "explode"}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("bad action: %v", err)
	}
}

func runningJob(t *testing.T, name string, step int) *store.Job {
	t.Helper()
	ctx := context.Background()
	j, err := store.CreateJob(ctx, store.NewJob{Name: name, GpuIDs: "0", JobConfig: "{}"})
	if err != nil {
		t.Fatal(err)
	}
	j, err = store.UpdateJob(ctx, j.ID, store.Fields{"status": "running", "step": step, "total_steps": 1000})
	if err != nil {
		t.Fatal(err)
	}
	return j
}

// The time limit acts while a run is still going, as a stop (not a
// destroy), and does not act again after.
func TestTimeLimit(t *testing.T) {
	setup(t)
	runningJob(t, "lora_limit", 10)
	p := &fakeProvider{}
	m := startManager(t, Config{Mode: ModeKeep, LimitH: 10, LimitAction: ModeDestroy}, p)
	m.transfers = func(context.Context) string { return "" }
	clock := time.Now()
	m.now = func() time.Time { return clock }
	m.loadLimit()
	m.evaluate()
	if s := m.Snapshot(); s.State != StateWaiting || s.LimitAt == nil {
		t.Fatalf("before the limit: %+v", s)
	}
	clock = clock.Add(10*time.Hour - 5*time.Minute) // inside the warning
	m.evaluate()
	s := m.Snapshot()
	if s.State != StateCountdown || s.Cause != CauseLimit || s.Action != ModeDestroy || !strings.Contains(s.Reason, "time limit") {
		t.Fatalf("warning: %+v", s)
	}
	// extending moves the limit itself
	if s, err := Extend(time.Hour); err != nil || s.LimitAt == nil || !s.LimitAt.Equal(*s.Deadline) {
		t.Fatalf("extend: %+v %v", s, err)
	}
	clock = clock.Add(2 * time.Hour)
	s = waitState(t, m, StateDone)
	if c := p.Calls(); len(c) != 1 || c[0] != "stop" || !strings.Contains(s.Reason, "a run was still going") || s.LimitAt != nil {
		t.Fatalf("acted %v: %+v", c, s)
	}
}

// Idle: no run and the GPU low for idle_min, then the countdown and act. A
// busy GPU keeps it from arming.
func TestIdle(t *testing.T) {
	setup(t)
	p := &fakeProvider{}
	m := startManager(t, Config{Mode: ModeKeep, IdleMin: 30, DelayS: 0}, p)
	m.transfers = func(context.Context) string { return "" }
	util := 60.0
	m.gpuUtil = func(context.Context) (float64, bool) { return util, true }
	clock := time.Now()
	m.now = func() time.Time { return clock }
	m.evaluate()
	clock = clock.Add(40 * time.Minute)
	m.evaluate()
	if s := m.Snapshot(); s.State != StateWaiting || s.IdleSince != nil {
		t.Fatalf("busy GPU: %+v", s)
	}
	util = 1
	clock = clock.Add(time.Minute)
	m.evaluate()
	if s := m.Snapshot(); s.IdleSince == nil || s.State != StateWaiting {
		t.Fatalf("idle starts: %+v", s)
	}
	clock = clock.Add(31 * time.Minute)
	s := waitState(t, m, StateDone)
	if c := p.Calls(); len(c) != 1 || c[0] != "stop" || s.Cause != CauseIdle {
		t.Fatalf("acted %v: %+v", c, s)
	}
}

// A run stuck on one step is reported once and, with stall_stop, stopped.
func TestStall(t *testing.T) {
	setup(t)
	j := runningJob(t, "lora_stuck", 42)
	var stopped []string
	StopJob = func(_ context.Context, id string) error { stopped = append(stopped, id); return nil }
	t.Cleanup(func() { StopJob = nil })
	m := startManager(t, Config{Mode: ModeKeep, StallMin: 20, StallStop: true}, &fakeProvider{})
	clock := time.Now()
	m.now = func() time.Time { return clock }
	m.evaluate()
	clock = clock.Add(10 * time.Minute)
	m.evaluate()
	clock = clock.Add(11 * time.Minute)
	m.evaluate()
	m.evaluate()
	deadline := time.Now().Add(5 * time.Second)
	for len(stopped) == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if len(stopped) != 1 || stopped[0] != j.ID {
		t.Fatalf("stopped %v", stopped)
	}
}

// A run that never reached a step is not stalled while its log still grows
// (a model download or start-up printing progress); once the log goes quiet
// it is, flagged as starting.
func TestStallCountsLogOutput(t *testing.T) {
	setup(t)
	j := runningJob(t, "lora_download", 0)
	var stopped []string
	StopJob = func(_ context.Context, id string) error { stopped = append(stopped, id); return nil }
	t.Cleanup(func() { StopJob = nil })
	m := startManager(t, Config{Mode: ModeKeep, StallMin: 20, StallStop: true}, &fakeProvider{})
	size := int64(100)
	m.mu.Lock()
	m.logSize = func(context.Context, *store.Job) int64 { return size }
	m.mu.Unlock()
	clock := time.Now()
	m.now = func() time.Time { return clock }
	for i := 0; i < 4; i++ { // 60 min of download output at step 0
		m.evaluate()
		clock = clock.Add(15 * time.Minute)
		size += 4096
	}
	m.evaluate()
	time.Sleep(50 * time.Millisecond)
	if len(stopped) != 0 {
		t.Fatalf("stopped while the log grew: %v", stopped)
	}
	clock = clock.Add(21 * time.Minute) // silent
	m.evaluate()
	deadline := time.Now().Add(5 * time.Second)
	for len(stopped) == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if len(stopped) != 1 || stopped[0] != j.ID {
		t.Fatalf("stopped %v", stopped)
	}
}

// A Generate engine that keeps printing (loading, downloading, making
// images) keeps the server from idling with the GPU low; a quiet one does not.
func TestIdleWaitsForEngineOutput(t *testing.T) {
	setup(t)
	ctx := context.Background()
	kind := "inference"
	e, err := store.CreateJob(ctx, store.NewJob{Name: "engine_x", GpuIDs: "0", JobConfig: "{}", JobType: &kind})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.UpdateJob(ctx, e.ID, store.Fields{"status": "running"}); err != nil {
		t.Fatal(err)
	}
	p := &fakeProvider{}
	m := startManager(t, Config{Mode: ModeKeep, IdleMin: 30, DelayS: 0}, p)
	m.transfers = func(context.Context) string { return "" }
	m.gpuUtil = func(context.Context) (float64, bool) { return 0, true }
	size := int64(10)
	m.mu.Lock()
	m.logSize = func(context.Context, *store.Job) int64 { return size }
	m.mu.Unlock()
	clock := time.Now()
	m.now = func() time.Time { return clock }
	for i := 0; i < 6; i++ { // an hour of download progress, GPU at 0%
		size += 1 << 20
		m.evaluate()
		if s := m.Snapshot(); s.IdleSince != nil || s.State != StateWaiting {
			t.Fatalf("idle while the engine printed: %+v", s)
		}
		clock = clock.Add(10 * time.Minute)
	}
	m.evaluate() // the log stopped growing: idle starts
	if s := m.Snapshot(); s.IdleSince == nil {
		t.Fatalf("idle should start: %+v", s)
	}
	clock = clock.Add(31 * time.Minute)
	s := waitState(t, m, StateDone)
	if c := p.Calls(); len(c) != 1 || c[0] != "stop" || s.Cause != CauseIdle {
		t.Fatalf("acted %v: %+v", c, s)
	}
}
