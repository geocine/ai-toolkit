package v1

import (
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/geocine/aitoolkit/internal/netguard"
)

func waitFetch(t *testing.T, e *env, id string) map[string]any {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		r := e.call(t, "GET", "/v1/files/fetches/"+id, nil)
		want(t, r, 200, "")
		m := r.json(t)
		if m["state"] != "running" {
			return m
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("fetch did not finish")
	return nil
}

func TestFetchFile(t *testing.T) {
	e := setup(t)
	saved := fetchClient
	fetchClient = netguard.NewClient(netguard.Options{AllowLoopback: true, Timeout: netguard.NoTimeout})
	t.Cleanup(func() { fetchClient = saved })

	content := []byte(strings.Repeat("lora-bytes-", 5000))
	sum := sha256.Sum256(content)
	sha := hex.EncodeToString(sum[:])
	src := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.ServeContent(w, r, "x.safetensors", time.Time{}, strings.NewReader(string(content)))
	}))
	defer src.Close()

	// a pull lands in models/loras with the asked name
	r := e.call(t, "POST", "/v1/files/fetch", map[string]any{"url": src.URL + "/a?sig=secret", "path": "loras/mine.safetensors", "sha256": sha})
	want(t, r, 202, "")
	got := waitFetch(t, e, r.json(t)["id"].(string))
	if got["state"] != "done" || got["reused"] != false {
		t.Fatalf("first fetch: %v", got)
	}
	if strings.Contains(got["source"].(string), "secret") {
		t.Errorf("the link's signature was kept: %v", got["source"])
	}
	dst := filepath.Join(e.models, "loras", "mine.safetensors")
	if b, _ := os.ReadFile(dst); string(b) != string(content) {
		t.Fatal("content differs")
	}

	// the same bytes again: nothing is downloaded
	r = e.call(t, "POST", "/v1/files/fetch", map[string]any{"url": src.URL + "/a", "path": "loras/mine.safetensors", "sha256": sha})
	if got = waitFetch(t, e, r.json(t)["id"].(string)); got["reused"] != true || got["state"] != "done" {
		t.Fatalf("second fetch not reused: %v", got)
	}

	// another file under that name is never overwritten: <name>-<sha8>
	other := []byte("different weights")
	osum := sha256.Sum256(other)
	osha := hex.EncodeToString(osum[:])
	src2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(other) }))
	defer src2.Close()
	r = e.call(t, "POST", "/v1/files/fetch", map[string]any{"url": src2.URL, "path": "loras/mine.safetensors", "sha256": osha})
	got = waitFetch(t, e, r.json(t)["id"].(string))
	if got["state"] != "done" || got["path"] != "loras/mine-"+osha[:8]+".safetensors" {
		t.Fatalf("collision: %v", got)
	}
	if b, _ := os.ReadFile(dst); string(b) != string(content) {
		t.Fatal("the existing file was overwritten")
	}

	// wrong hash: failed, and nothing is left behind
	bad := strings.Repeat("0", 64)
	r = e.call(t, "POST", "/v1/files/fetch", map[string]any{"url": src.URL, "path": "loras/bad.safetensors", "sha256": bad})
	if got = waitFetch(t, e, r.json(t)["id"].(string)); got["state"] != "failed" || !strings.Contains(got["error"].(string), "mismatch") {
		t.Fatalf("bad hash: %v", got)
	}
	if _, err := os.Stat(filepath.Join(e.models, "loras", "bad.safetensors")); err == nil {
		t.Error("a file with the wrong hash was put in place")
	}
	if parts, _ := os.ReadDir(filepath.Join(e.models, "loras", ".parts")); len(parts) != 0 {
		t.Errorf("parts left: %d", len(parts))
	}

	// the hash route and the lora list see it
	r = e.call(t, "GET", "/v1/files/hash?root=models&path=loras/mine.safetensors", nil)
	want(t, r, 200, "")
	if r.json(t)["sha256"] != sha {
		t.Errorf("hash: %s", r.body)
	}
	r = e.call(t, "GET", "/v1/loras", nil)
	want(t, r, 200, "")
	if !strings.Contains(string(r.body), "mine.safetensors") || strings.Contains(string(r.body), ".parts") {
		t.Errorf("loras: %s", r.body)
	}
}

func TestFetchRefuses(t *testing.T) {
	e := setup(t)
	sha := strings.Repeat("a", 64)
	for _, b := range []map[string]any{
		{"url": "file:///etc/passwd", "path": "loras/x.safetensors", "sha256": sha},
		{"url": "http://example.com/x", "path": "loras/x.safetensors"},
		{"url": "http://example.com/x", "path": "loras/x.safetensors", "sha256": "nothex"},
		{"url": "http://example.com/x", "root": "training", "path": "x.safetensors", "sha256": sha},
		{"url": "http://example.com/x", "path": "loras/.hidden", "sha256": sha},
	} {
		r := e.call(t, "POST", "/v1/files/fetch", b)
		if r.code == 202 {
			t.Errorf("%v accepted", b)
		}
	}
	// the default client refuses loopback (the SSRF guard)
	content := []byte("x")
	sum := sha256.Sum256(content)
	src := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(content) }))
	defer src.Close()
	r := e.call(t, "POST", "/v1/files/fetch", map[string]any{"url": src.URL, "path": "loras/y.safetensors", "sha256": hex.EncodeToString(sum[:])})
	want(t, r, 202, "")
	if got := waitFetch(t, e, r.json(t)["id"].(string)); got["state"] != "failed" {
		t.Errorf("loopback fetch was allowed: %v", got)
	}
}
