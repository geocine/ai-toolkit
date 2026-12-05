package v1

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/geocine/aitoolkit/internal/provision"
)

// fakeGPU is the part of a GPU server's /v1/datasets the dataset tools use.
type fakeGPU struct {
	mu        sync.Mutex
	datasets  map[string]map[string]string // name -> file -> content
	captioned bool
	token     string
	copied    []string       // files PUT, in order
	body      map[string]any // the last caption request
}

func (f *fakeGPU) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if r.Header.Get("Authorization") != "Bearer "+f.token {
		http.Error(w, `{"error":{"code":"unauthorized","message":"no"}}`, 401)
		return
	}
	p := strings.TrimPrefix(r.URL.Path, "/v1/datasets")
	switch {
	case r.Method == "POST" && p == "":
		var b struct{ Name string }
		json.NewDecoder(r.Body).Decode(&b)
		f.datasets[b.Name] = map[string]string{}
		w.WriteHeader(201)
		w.Write([]byte(`{}`))
		return
	}
	parts := strings.SplitN(strings.TrimPrefix(p, "/"), "/", 3)
	ds := f.datasets[parts[0]]
	switch {
	case ds == nil:
		http.Error(w, `{"error":{"code":"not_found","message":"no dataset"}}`, 404)
	case r.Method == "DELETE" && len(parts) == 1:
		delete(f.datasets, parts[0])
		w.Write([]byte(`{}`))
	case r.Method == "PUT" && len(parts) == 3 && parts[1] == "files":
		b, _ := io.ReadAll(r.Body)
		ds[parts[2]] = string(b)
		f.copied = append(f.copied, parts[0]+"/"+parts[2])
		w.Write([]byte(`{}`))
	case r.Method == "POST" && len(parts) == 2 && parts[1] == "caption":
		f.captioned = true
		f.body = map[string]any{}
		json.NewDecoder(r.Body).Decode(&f.body)
		w.WriteHeader(201)
		w.Write([]byte(`{}`))
	case r.Method == "GET" && len(parts) == 1:
		type item struct {
			File    string  `json:"file"`
			Caption *string `json:"caption"`
		}
		var items []item
		for file := range ds {
			if strings.HasSuffix(file, ".txt") {
				continue
			}
			txt := strings.TrimSuffix(file, filepath.Ext(file)) + ".txt"
			if f.captioned {
				if _, ok := ds[txt]; !ok {
					ds[txt] = "a photo of " + file
				}
			}
			var c *string
			if v, ok := ds[txt]; ok {
				c = &v
			}
			items = append(items, item{file, c})
		}
		out := map[string]any{"items": items, "caption_job": nil}
		if f.captioned {
			out["caption_job"] = map[string]any{"status": "completed", "step": 3, "total_steps": 3}
		}
		json.NewEncoder(w).Encode(out)
	default:
		http.Error(w, `{"error":{"code":"not_found","message":"?"}}`, 404)
	}
}

func TestRemoteCaptionAndSend(t *testing.T) {
	e := setup(t)
	gpu := &fakeGPU{datasets: map[string]map[string]string{}, token: "tok"}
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

	want(t, e.call(t, "POST", "/v1/datasets", map[string]any{"name": "set"}), 201, "")
	dir := filepath.Join(e.datasets, "set")
	for _, f := range []string{"a.jpg", "b.jpg", "c.jpg"} {
		os.WriteFile(filepath.Join(dir, f), []byte("img "+f), 0o644)
	}
	os.WriteFile(filepath.Join(dir, "b.txt"), []byte("mine"), 0o644)

	want(t, e.call(t, "POST", "/v1/datasets/set/caption", map[string]any{"captioner": "Qwen3VLCaptioner", "machine_id": "m1"}), 202, "")
	task := waitTask(t, e, "set")
	if task["state"] != "done" || task["kind"] != "caption" {
		t.Fatalf("task: %v", task)
	}
	read := func(f string) string { b, _ := os.ReadFile(filepath.Join(dir, f)); return string(b) }
	if read("a.txt") != "a photo of a.jpg" || read("c.txt") != "a photo of c.jpg" || read("b.txt") != "mine" {
		t.Fatalf("captions: a=%q b=%q c=%q", read("a.txt"), read("b.txt"), read("c.txt"))
	}
	if _, left := gpu.datasets["set-captioning"]; left {
		t.Fatal("the working copy was left on the GPU server")
	}

	// only chosen photos: just b.jpg goes (without its caption), recaption is
	// forced, b's caption is replaced and the others are left alone
	gpu.captioned, gpu.copied = false, nil
	want(t, e.call(t, "POST", "/v1/datasets/set/caption", map[string]any{"captioner": "Qwen3VLCaptioner", "machine_id": "m1", "files": []string{"b.jpg"}}), 202, "")
	if task := waitTask(t, e, "set"); task["state"] != "done" || task["total"] != float64(1) {
		t.Fatalf("chosen: %v", task)
	}
	if strings.Join(gpu.copied, ",") != "set-captioning/b.jpg" || gpu.body["recaption"] != true || gpu.body["files"] != nil {
		t.Fatalf("copied %v, body %v", gpu.copied, gpu.body)
	}
	if read("b.txt") != "a photo of b.jpg" || read("a.txt") != "a photo of a.jpg" || read("c.txt") != "a photo of c.jpg" {
		t.Fatalf("chosen captions: a=%q b=%q c=%q", read("a.txt"), read("b.txt"), read("c.txt"))
	}
	want(t, e.call(t, "POST", "/v1/datasets/set/caption", map[string]any{"machine_id": "m1", "files": []string{}}), 400, "invalid_request")
	want(t, e.call(t, "POST", "/v1/datasets/set/caption", map[string]any{"machine_id": "m1", "files": []string{"../x.jpg"}}), 400, "invalid_request")
	want(t, e.call(t, "POST", "/v1/datasets/set/caption", map[string]any{"machine_id": "m1", "files": []string{"a.txt"}}), 400, "invalid_request")
	want(t, e.call(t, "POST", "/v1/datasets/set/caption", map[string]any{"files": []string{"a.jpg"}}), 400, "invalid_request")
	os.WriteFile(filepath.Join(dir, "b.txt"), []byte("mine"), 0o644)

	// send: the photos and captions land under the dataset's name
	gpu.captioned = false
	want(t, e.call(t, "POST", "/v1/datasets/set/send", map[string]any{"machine_id": "m1"}), 202, "")
	if task := waitTask(t, e, "set"); task["state"] != "done" {
		t.Fatalf("send: %v", task)
	}
	got := gpu.datasets["set"]
	if got["a.jpg"] != "img a.jpg" || got["b.txt"] != "mine" || got["a.txt"] != "a photo of a.jpg" {
		t.Fatalf("sent: %v", got)
	}
	// the GPU server deleted: "N files on m1" goes with it
	machineGone = func(context.Context, string) string { return "was deleted" }
	if task := e.call(t, "GET", "/v1/datasets/set", nil).json(t)["remote_task"]; task != nil {
		t.Fatalf("a copy on a deleted GPU server still shows: %v", task)
	}
	machineGone = func(context.Context, string) string { return "" }
	// again without replace: refused, the copy there is left alone
	want(t, e.call(t, "POST", "/v1/datasets/set/send", map[string]any{"machine_id": "m1"}), 202, "")
	if task := waitTask(t, e, "set"); task["state"] != "failed" || !strings.Contains(task["error"].(string), "already has") {
		t.Fatalf("second send: %v", task)
	}
	want(t, e.call(t, "POST", "/v1/datasets/set/send", map[string]any{}), 400, "invalid_request")
}

func waitTask(t *testing.T, e *env, name string) map[string]any {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for {
		r := e.call(t, "GET", "/v1/datasets/"+name, nil)
		task, _ := r.json(t)["remote_task"].(map[string]any)
		if task != nil && (task["state"] == "done" || task["state"] == "failed") && !remoteBusy(name) {
			return task
		}
		if time.Now().After(deadline) {
			t.Fatalf("task did not finish: %v", task)
		}
		time.Sleep(20 * time.Millisecond)
	}
}
