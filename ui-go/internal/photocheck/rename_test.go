package photocheck

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/testutil"
)

func TestFixRename(t *testing.T) {
	s := setupService(t)
	dated := func(seed int, when string) []byte {
		return testutil.WithExif(testutil.JPEG(testutil.Scene(seed, 1200, 900), 90), 1, when, "", "")
	}
	s.write(t, map[string][]byte{
		"IMG_9.jpg":             dated(401, "2026:05:03 10:00:00"),
		"IMG_9.txt":             []byte("third"),
		".thumbs/IMG_9.jpg.jpg": {1, 2, 3},
		"PXL_1.JPG":             dated(402, "2026:05:01 10:00:00"),
		"PXL_1.txt":             []byte("first"),
		"zz.png":                testutil.PNG(testutil.Scene(403, 900, 900)),
		"a.jpg":                 dated(404, "2026:05:02 10:00:00"),
		"sub/b.jpg":             scene(405),
		".set_aside/old.jpg":    scene(406),
	})
	s.settled(t, Options{})
	keep := DecisionKeep
	if _, err := SaveSettings(s.ctx, s.dir, SettingsPatch{Decisions: map[string]*Decision{"a.jpg": &keep}, Reference: json.RawMessage(`"zz.png"`)}); err != nil {
		t.Fatal(err)
	}

	// a preview changes nothing on disk
	fx := s.fix(t, false, FixOp{Op: "rename", Name: "anna"})
	want := "rename PXL_1.JPG>anna_001.jpg, rename a.jpg>anna_002.jpg, rename IMG_9.jpg>anna_003.jpg, rename sub/b.jpg>sub/anna_004.jpg, rename zz.png>anna_005.png"
	if got := changesOf(fx); got != want {
		t.Fatalf("preview:\n got %s\nwant %s", got, want)
	}
	if !s.exists("IMG_9.jpg") || s.exists("anna_001.jpg") {
		t.Fatal("a preview renamed files")
	}

	// apply: by when taken, undated last by name, captions and thumbs along
	fx = s.fix(t, true, FixOp{Op: "rename", Name: "anna"})
	if got := changesOf(fx); got != want {
		t.Fatalf("apply:\n got %s\nwant %s", got, want)
	}
	for rel, text := range map[string]string{"anna_001.txt": "first", "anna_003.txt": "third"} {
		if got := string(s.read(t, rel)); got != text {
			t.Errorf("%s = %q, want %q", rel, got, text)
		}
	}
	for _, rel := range []string{"anna_002.jpg", "anna_005.png", "sub/anna_004.jpg", ".thumbs/anna_003.jpg.jpg", ".set_aside/old.jpg"} {
		if !s.exists(rel) {
			t.Errorf("%s missing", rel)
		}
	}
	for _, rel := range []string{"IMG_9.jpg", "IMG_9.txt", "PXL_1.JPG", "PXL_1.txt", "zz.png", "a.jpg", "sub/b.jpg", ".thumbs/IMG_9.jpg.jpg"} {
		if s.exists(rel) {
			t.Errorf("%s left behind", rel)
		}
	}
	// decisions and the reference follow the content
	r := s.settled(t, Options{})
	if it := itemByFile(r, "anna_002.jpg"); it == nil || it.Decision != DecisionKeep {
		t.Errorf("decision lost: %+v", it)
	}
	if r.Reference != "anna_005.png" {
		t.Errorf("reference %q, want anna_005.png", r.Reference)
	}

	// names handed round: by name now, so the order changes and every photo moves
	fx = s.fix(t, true, FixOp{Op: "rename", Name: "b", Order: "name"})
	if got := changesOf(fx); !strings.HasPrefix(got, "rename anna_001.jpg>b_001.jpg") {
		t.Fatalf("by name: %s", got)
	}
	// again to the same names: nothing moves
	if fx = s.fix(t, true, FixOp{Op: "rename", Name: "b", Order: "name"}); len(fx.Changes) != 0 {
		t.Fatalf("same names: %s", changesOf(fx))
	}

	var ue *UserError
	for _, op := range []FixOp{{Op: "rename"}, {Op: "rename", Name: "../x"}, {Op: "rename", Name: ".hidden"}, {Op: "rename", Name: "a", Order: "size"}} {
		if _, err := ApplyFix(s.ctx, s.dir, FixRequest{Ops: []FixOp{op}, Apply: true}); !errors.As(err, &ue) {
			t.Errorf("%+v: %v, want a 400", op, err)
		}
	}
	// a stray file holding a new name stops it before anything moves
	s.write(t, map[string][]byte{"c_002.txt": []byte("orphan")})
	if _, err := ApplyFix(s.ctx, s.dir, FixRequest{Ops: []FixOp{{Op: "rename", Name: "c", Order: "name"}}, Apply: true}); !errors.As(err, &ue) || !strings.Contains(err.Error(), "c_002.txt") {
		t.Fatalf("orphan caption: %v", err)
	}
	if !s.exists("b_001.jpg") {
		t.Fatal("a refused rename moved files")
	}
}

func TestFixRenameSameStem(t *testing.T) {
	s := setupService(t)
	s.write(t, map[string][]byte{"s.jpg": scene(411), "s.png": testutil.PNG(testutil.Scene(412, 600, 600)), "s.txt": []byte("shared")})
	s.settled(t, Options{})
	var ue *UserError
	if _, err := ApplyFix(s.ctx, s.dir, FixRequest{Ops: []FixOp{{Op: "rename", Name: "x"}}}); !errors.As(err, &ue) || !strings.Contains(err.Error(), "rename_same_stem") {
		t.Fatalf("same stem: %v", err)
	}
	// both in one request: the shared caption is split first
	fx := s.fix(t, true, FixOp{Op: "rename_same_stem"}, FixOp{Op: "rename", Name: "x", Order: "name"})
	if got := changesOf(fx); got != "rename_same_stem s.png>s_2.png, rename s_2.png>x_001.png, rename s.jpg>x_002.jpg" {
		t.Fatalf("got %s", got)
	}
	if string(s.read(t, "x_001.txt")) != "shared" || string(s.read(t, "x_002.txt")) != "shared" {
		t.Fatal("captions")
	}
}

func TestFixRenameFaceCrop(t *testing.T) {
	s := setupService(t)
	s.write(t, map[string][]byte{"p.jpg": testutil.JPEG(testutil.Scene(421, 1500, 2000), 92), "q.jpg": testutil.JPEG(testutil.Scene(422, 1500, 2000), 92)})
	s.settled(t, Options{})
	rows := map[string][]byte{}
	for _, f := range []string{"p.jpg", "q.jpg"} {
		b, _ := json.Marshal(oneFace(0.10, 200))
		rows[s.sha(t, f)] = b
	}
	if err := state.PutPhotoFaces(s.ctx, rows, FaceAlgo); err != nil {
		t.Fatal(err)
	}
	s.settled(t, Options{})
	s.fix(t, true, FixOp{Op: "face_crops", Max: 1})
	fx := s.fix(t, true, FixOp{Op: "rename", Name: "n", Order: "name"})
	if got := changesOf(fx); got != "rename p.jpg>n_001.jpg, rename q.jpg>n_002.jpg, rename p__face.jpg>n_001__face.jpg" {
		t.Fatalf("got %s", got)
	}
	if it := itemByFile(fx.Review, "n_001__face.jpg"); it == nil || it.Parent != "n_001.jpg" {
		t.Fatalf("crop after rename %+v", it)
	}
}

func TestFixRenameRestoreConflictAndStaleThumb(t *testing.T) {
	s := setupService(t)
	s.write(t, map[string][]byte{
		"ella_001.jpg": scene(431),
		"ella_002.jpg": scene(432),
		"ella_003.jpg": scene(433),
	})
	s.settled(t, Options{})
	sha1 := s.sha(t, "ella_001.jpg")
	sha2 := s.sha(t, "ella_002.jpg")

	// Leave out ella_001.jpg, then rename remaining photos so ella_001.jpg is taken by sha2.
	s.fix(t, true, FixOp{Op: "set_aside", Files: []string{"ella_001.jpg"}})
	// Plant a stale .png thumb at ella_001.jpg to ensure rename purges stale destination thumbs.
	s.write(t, map[string][]byte{".thumbs/ella_001.jpg.png": []byte("stale-thumb")})
	s.fix(t, true, FixOp{Op: "rename", Name: "ella", Order: "name"})
	if s.exists(".thumbs/ella_001.jpg.png") {
		t.Fatal("stale destination thumb survived rename")
	}
	if s.sha(t, "ella_001.jpg") != sha2 {
		t.Fatalf("ella_001.jpg after rename should be sha2")
	}

	// Restoring .set_aside/ella_001.jpg must not overwrite ella_001.jpg; it lands on ella_001_2.jpg.
	fx := s.fix(t, true, FixOp{Op: "restore", Files: []string{".set_aside/ella_001.jpg", "ella_001.jpg"}})
	if fx.Review.Total != 3 || s.sha(t, "ella_001.jpg") != sha2 || s.sha(t, "ella_001_2.jpg") != sha1 {
		t.Fatalf("restore after rename lost or overwrote photo: total=%d changes=%s", fx.Review.Total, changesOf(fx))
	}
}

func TestFixEdgeCasesAudit(t *testing.T) {
	t.Run("case-only same stem splits and renames", func(t *testing.T) {
		s := setupService(t)
		s.write(t, map[string][]byte{
			"Photo.jpg": scene(441),
			"photo.png": testutil.PNG(testutil.Scene(442, 600, 600)),
			"photo.txt": []byte("shared"),
		})
		s.settled(t, Options{})
		fx := s.fix(t, true, FixOp{Op: "rename_same_stem"}, FixOp{Op: "rename", Name: "x", Order: "name"})
		if fx.Review.Total != 2 {
			t.Fatalf("expected 2 items after split+rename, got %d", fx.Review.Total)
		}
	})

	t.Run("overlapping rename preserves distinct original backup targets", func(t *testing.T) {
		s := setupService(t)
		s.write(t, map[string][]byte{
			"p_001.jpg": scene(451),
			"p_002.jpg": scene(452),
		})
		s.settled(t, Options{})
		s.fix(t, true, FixOp{Op: "crop", Crops: []Crop{
			{File: "p_001.jpg", X: 0.05, Y: 0.05, W: 0.85, H: 0.85},
			{File: "p_002.jpg", X: 0.05, Y: 0.05, W: 0.85, H: 0.85},
		}})
		// Add a photo sorting before p_001 so p_001 -> p_002 and p_002 -> p_003 (overlapping!)
		s.write(t, map[string][]byte{"a_first.jpg": scene(450)})
		s.settled(t, Options{})
		fx := s.fix(t, true, FixOp{Op: "rename", Name: "p", Order: "name"})
		targets := map[string]bool{}
		for _, o := range fx.Review.Originals {
			targets[o.Of] = true
		}
		if !targets["p_002.jpg"] || !targets["p_003.jpg"] || len(targets) != 2 {
			t.Fatalf("overlapping rename corrupted original targets: %+v", fx.Review.Originals)
		}
	})

	t.Run("boundary fractional crop clamps to >= 1px", func(t *testing.T) {
		r := windowRect(1000, 1000, Crop{X: 0.9999, Y: 0.9999, W: 0.0001, H: 0.0001})
		if r.Dx() < 1 || r.Dy() < 1 {
			t.Fatalf("empty windowRect: %v", r)
		}
		w, h := cropSize(1000, 1000, Crop{X: 0.9999, Y: 0.9999, W: 0.0001, H: 0.0001, Width: 256})
		if w != 256 || h < 1 {
			t.Fatalf("bad cropSize: %dx%d", w, h)
		}
	})
}
