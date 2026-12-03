package relay

import "testing"

func TestOldMediaName(t *testing.T) {
	for in, want := range map[string]string{
		"v1/media/img/%2Fdata%2Fset/a.jpg": "api/img/%2Fdata%2Fset/a.jpg",
		"v1/media/files/x/y.safetensors":   "api/files/x/y.safetensors",
		"v1/media/art/x/a.mp3":             "api/audio/art/x/a.mp3",
		"v1/media/upload":                  "api/img/upload",
		"v1/media/uploads":                 "v1/media/uploads",
		"v1/inference/stream/r1":           "api/inference/stream/r1",
		"v1/scripts":                       "api/scripts",
		"v1/datasets":                      "v1/datasets",
	} {
		if got := oldMediaName(in); got != want {
			t.Errorf("%s: %s, want %s", in, got, want)
		}
	}
}
