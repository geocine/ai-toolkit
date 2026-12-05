package v1

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/geocine/aitoolkit/internal/photocheck"
	"github.com/geocine/aitoolkit/internal/provision"
	"github.com/geocine/aitoolkit/internal/settings"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/store"
)

// faceGPU is a GPU server that runs face checks: the dataset routes of
// fakeGPU, plus POST and GET .../photos/faces. old: a release without the
// result route (GET answers 404).
type faceGPU struct {
	*fakeGPU
	started bool
	text    bool
	old     bool
}

func (f *faceGPU) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if !strings.HasSuffix(r.URL.Path, "/photos/faces") {
		f.fakeGPU.ServeHTTP(w, r)
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	switch {
	case r.Method == "POST":
		var b struct{ Text bool }
		json.NewDecoder(r.Body).Decode(&b)
		f.started, f.text = true, b.Text
		w.WriteHeader(201)
		w.Write([]byte(`{}`))
	case f.old:
		http.Error(w, `{"error":{"code":"not_found","message":"no route"}}`, 404)
	case !f.started:
		w.Write([]byte(`{"state":"none"}`))
	default:
		// the copy's shas differ from the ones here on purpose: the result
		// must come back re-keyed by file
		json.NewEncoder(w).Encode(map[string]any{
			"state": "done", "job_id": "job-there", "algo": photocheck.FaceAlgo, "model": "sface-test",
			"items": map[string]any{
				"there-a": map[string]any{"faces": []any{}, "frame_sharp": 0.5, "text_checked": true},
				"there-b": map[string]any{"faces": []any{}, "frame_sharp": 0.25},
			},
			"identity": map[string]any{"faces": []string{"there-a:0", "there-b:0", "there-gone:0"}, "cos": "AAAA"},
			"checked":  []string{"there-a", "there-b", "there-gone"},
			"files": []map[string]string{
				{"file": "a.jpg", "sha256": "there-a"},
				{"file": "b.jpg", "sha256": "there-b"},
				{"file": "gone.jpg", "sha256": "there-gone"},
			},
		})
	}
}

func sha(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }

func TestRemoteFaces(t *testing.T) {
	e := setup(t)
	gpu := &faceGPU{fakeGPU: &fakeGPU{datasets: map[string]map[string]string{}, token: "tok"}}
	srv := httptest.NewServer(gpu)
	defer srv.Close()
	prev := relayTarget
	relayTarget = func(context.Context, string) (provision.RelayTarget, error) {
		return provision.RelayTarget{MachineID: "m1", BaseURL: srv.URL, Token: "tok", Simulated: true}, nil
	}
	remotePoll = 10 * time.Millisecond
	prevGone := machineGone
	machineGone = func(context.Context, string) string { return "" }
	t.Cleanup(func() { relayTarget, machineGone = prev, prevGone })

	imgA, imgB := photoScene(61), photoScene(62)
	dir := photoSet(t, e, "set", map[string][]byte{"a.jpg": imgA, "b.jpg": imgB})

	// no Python here (the studio API): only on a GPU server
	was := photocheck.FacesAvailable
	photocheck.FacesAvailable = false
	t.Cleanup(func() { photocheck.FacesAvailable = was })
	want(t, e.call(t, "POST", "/v1/datasets/set/photos/faces", map[string]any{}), 409, "conflict")

	want(t, e.call(t, "POST", "/v1/datasets/set/photos/faces", map[string]any{"machine_id": "m1", "text": true}), 202, "")
	task := waitTask(t, e, "set")
	if task["state"] != "done" || task["kind"] != "faces" || !gpu.text {
		t.Fatalf("task: %v (text passed on: %v)", task, gpu.text)
	}
	if _, left := gpu.datasets["set-faces"]; left {
		t.Fatal("the working copy was left on the GPU server")
	}

	// kept here under these photos' shas
	ctx := context.Background()
	a, b := sha(imgA), sha(imgB)
	rows, err := state.GetPhotoFaces(ctx, []string{a, b}, photocheck.FaceAlgo)
	if err != nil || len(rows) != 2 {
		t.Fatalf("rows: %v %v", rows, err)
	}
	var fd photocheck.FaceData
	json.Unmarshal(rows[a], &fd)
	if fd.FrameSharp != 0.5 || !fd.TextChecked {
		t.Fatalf("a.jpg's row: %s", rows[a])
	}
	set, err := state.GetPhotoSet(ctx, dir)
	if err != nil || set == nil {
		t.Fatalf("set: %v", err)
	}
	var id photocheck.Identity
	json.Unmarshal(set.Identity, &id)
	if id.JobID != "job-there" || id.Model != "sface-test" || id.SetSig != photocheck.SetSig([]string{a, b}) ||
		strings.Join(id.Faces, ",") != a+":0,"+b+":0,there-gone:0" {
		t.Fatalf("identity: %+v", id)
	}

	// the review shows the check that ran there
	rv := settledReview(t, "set", "")
	if rv.Faces.State != "done" || rv.Faces.Checked != 2 || rv.Faces.Machine != "m1" || rv.Faces.Detail != "checked 2 photos on m1" {
		t.Fatalf("review faces: %+v", rv.Faces)
	}

	// a GPU server from before this release: a clear failure, the copy removed
	gpu.old, gpu.started = true, false
	want(t, e.call(t, "POST", "/v1/datasets/set/photos/faces", map[string]any{"machine_id": "m1"}), 202, "")
	task = waitTask(t, e, "set")
	if task["state"] != "failed" || !strings.Contains(task["error"].(string), "older release") {
		t.Fatalf("old GPU server: %v", task)
	}
	if _, left := gpu.datasets["set-faces"]; left {
		t.Fatal("the working copy was left on the old GPU server")
	}

	// the GPU server deleted while it checks: the task ends at once
	gpu.old, gpu.started = false, false
	machineGone = func(context.Context, string) string { return "was deleted" }
	want(t, e.call(t, "POST", "/v1/datasets/set/photos/faces", map[string]any{"machine_id": "m1"}), 202, "")
	task = waitTask(t, e, "set")
	if task["state"] != "failed" || !strings.Contains(task["error"].(string), "m1 was deleted") {
		t.Fatalf("deleted GPU server: %v", task)
	}
}

// TestFaceResult: a GPU server hands back its finished face check, read in
// first (its faces.json goes), with the shas the job covered and the photos'.
func TestFaceResult(t *testing.T) {
	e := setup(t)
	ctx := context.Background()
	imgA, imgB := photoScene(71), photoScene(72)
	dir := photoSet(t, e, "set", map[string][]byte{"a.jpg": imgA, "b.jpg": imgB})
	a, b := sha(imgA), sha(imgB)
	get := func() map[string]any {
		t.Helper()
		r := e.call(t, "GET", "/v1/datasets/set/photos/faces", nil)
		want(t, r, 200, "")
		return r.json(t)
	}
	if v := get(); v["state"] != "none" || len(v["items"].(map[string]any)) != 0 {
		t.Fatalf("before a check: %v", v)
	}

	typ := photocheck.FaceJobType
	cfg := `{"config":{"process":[{"files":[{"file":"a.jpg","sha256":"` + a + `"}]}]}}`
	j, err := store.CreateJob(ctx, store.NewJob{Name: "set_faces_1", GpuIDs: "cpu", JobConfig: cfg, JobType: &typ, JobRef: &dir})
	if err != nil {
		t.Fatal(err)
	}
	store.UpdateJob(ctx, j.ID, store.Fields{"status": "completed"})
	training, _ := settings.TrainingFolder(ctx)
	out := filepath.Join(training, j.Name, photocheck.FaceResultFile)
	os.MkdirAll(filepath.Dir(out), 0o755)
	res, _ := json.Marshal(photocheck.FaceJobResult{Algo: photocheck.FaceAlgo, Model: "sface-test",
		Items:  map[string]photocheck.FaceData{a: {FrameSharp: 0.75}},
		Matrix: photocheck.FaceMatrix{Faces: []string{}, Cos: ""}})
	os.WriteFile(out, res, 0o644)

	v := get()
	if v["state"] != "done" || v["job_id"] != j.ID || v["model"] != "sface-test" {
		t.Fatalf("result: %v", v)
	}
	if it, _ := v["items"].(map[string]any)[a].(map[string]any); it == nil || it["frame_sharp"] != 0.75 {
		t.Fatalf("items: %v", v["items"])
	}
	if ch := v["checked"].([]any); len(ch) != 1 || ch[0] != a {
		t.Fatalf("checked: %v, want only a.jpg (the job's list)", ch)
	}
	var files []string
	for _, f := range v["files"].([]any) {
		m := f.(map[string]any)
		files = append(files, m["file"].(string)+"="+m["sha256"].(string))
	}
	slices.Sort(files)
	if !slices.Equal(files, []string{"a.jpg=" + a, "b.jpg=" + b}) {
		t.Fatalf("files: %v", files)
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Fatal("faces.json was not read in")
	}
	// read again: the same answer from what was kept
	if v := get(); v["state"] != "done" || v["items"].(map[string]any)[a] == nil {
		t.Fatalf("second read: %v", v)
	}
}
