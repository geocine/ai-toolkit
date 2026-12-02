package v1

import (
	"archive/zip"
	"bytes"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// A dataset exported as a zip comes back the same when imported: photos,
// captions and control images, without caches or set-aside originals.
func TestDatasetArchiveRoundTrip(t *testing.T) {
	e := setup(t)
	src := filepath.Join(e.datasets, "alice")
	files := map[string]string{
		"a.jpg":                       "jpeg-bytes",
		"a.txt":                       "a photo of alice",
		"b.png":                       "png-bytes",
		"b.txt":                       "alice smiling",
		"_controls/a.png":             "depth",
		"_latent_cache/a.safetensors": "cache",
		".set_aside/a.jpg":            "original",
		".hidden":                     "x",
	}
	for rel, c := range files {
		p := filepath.Join(src, filepath.FromSlash(rel))
		os.MkdirAll(filepath.Dir(p), 0o755)
		os.WriteFile(p, []byte(c), 0o644)
	}

	r := e.do(t, "GET", "/v1/datasets/alice/archive", nil, nil)
	want(t, r, 200, "")
	if ct := r.hdr.Get("Content-Type"); ct != "application/zip" {
		t.Fatalf("content type %q", ct)
	}
	zr, err := zip.NewReader(bytes.NewReader(r.body), int64(len(r.body)))
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, f := range zr.File {
		names = append(names, f.Name)
	}
	sort.Strings(names)
	wantNames := []string{"alice/_controls/a.png", "alice/a.jpg", "alice/a.txt", "alice/b.png", "alice/b.txt"}
	if strings.Join(names, ",") != strings.Join(wantNames, ",") {
		t.Fatalf("zip holds %v, want %v", names, wantNames)
	}

	// back in, as a new dataset
	want(t, e.call(t, "POST", "/v1/datasets", map[string]any{"name": "alice2"}), 201, "")
	r = e.do(t, "POST", "/v1/datasets/alice2/archive", bytes.NewReader(r.body), map[string]string{"Content-Type": "application/zip"})
	want(t, r, 200, "")
	for _, rel := range []string{"a.jpg", "a.txt", "b.png", "b.txt", "_controls/a.png"} {
		got, err := os.ReadFile(filepath.Join(e.datasets, "alice2", filepath.FromSlash(rel)))
		if err != nil || string(got) != files[rel] {
			t.Errorf("%s after the round trip: %q, %v", rel, got, err)
		}
	}

	want(t, e.do(t, "GET", "/v1/datasets/nope/archive", nil, nil), 404, "")
}
