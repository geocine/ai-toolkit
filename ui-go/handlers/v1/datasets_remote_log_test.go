package v1

import (
	"slices"
	"testing"
)

func TestTailLines(t *testing.T) {
	text := "half a line\nLoading model\n\x1b[32mok\x1b[0m\nDownloading: 10%\rDownloading: 50%\rDownloading: 90%\r\n\n  \ncaption 1/22\n"
	got := tailLines(text, true, 3)
	want := []string{"ok", "Downloading: 90%", "caption 1/22"}
	if !slices.Equal(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
	if got := tailLines("first\nsecond\n", false, 10); !slices.Equal(got, []string{"first", "second"}) {
		t.Fatalf("uncut: %q", got)
	}
}
