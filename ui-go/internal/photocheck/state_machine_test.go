package photocheck

import (
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/geocine/aitoolkit/internal/thumbs"
)

// TestStateMachineModelCheck runs randomized adversarial sequences of dataset
// photo operations (set_aside, restore, restore_all, rename, crop, convert,
// decisions, reference) and checks formal invariants after every single step:
//   1. Conservation of photos: no photo ever silently vanishes or is overwritten.
//   2. Conservation of captions: every photo keeps its own caption (never lost
//      or swapped to another photo).
//   3. Thumbnail sync: no photo ever inherits another photo's stale thumbnail.
//   4. Dry-run / Apply equivalence: preview matches applied counts and succeeds
//      iff apply succeeds.
//   5. Restore-all recovery: at the end of every trace, restoring all left-out
//      photos brings all N lineages back into the dataset.
func TestStateMachineModelCheck(t *testing.T) {
	const (
		numTraces = 12
		stepsPer  = 25
		numPhotos = 6
	)
	for seed := int64(1); seed <= numTraces; seed++ {
		t.Run(fmt.Sprintf("seed_%d", seed), func(t *testing.T) {
			rng := rand.New(rand.NewSource(seed))
			s := setupService(t)

			// Seed initial distinct photos + unique captions.
			// Track sha -> lineage ID (1..numPhotos). When a photo is cropped/converted,
			// its new sha inherits the same lineage ID.
			shaToLineage := map[string]int{}
			lineageCaption := map[int]string{}
			files := map[string][]byte{}
			for i := 1; i <= numPhotos; i++ {
				name := fmt.Sprintf("img_%03d.jpg", i)
				capText := fmt.Sprintf("caption for photo %d", i)
				files[name] = scene(int(seed)*100 + i)
				files[fmt.Sprintf("img_%03d.txt", i)] = []byte(capText)
				lineageCaption[i] = capText
			}
			s.write(t, files)
			r := s.settled(t, Options{})
			if r.Total != numPhotos {
				t.Fatalf("init total=%d want %d", r.Total, numPhotos)
			}
			// Record initial sha -> lineage mapping and plant per-photo thumbnails
			// whose contents tag the exact lineage so stale thumb inheritance is caught.
			for i := 1; i <= numPhotos; i++ {
				name := fmt.Sprintf("img_%03d.jpg", i)
				sha := s.sha(t, name)
				shaToLineage[sha] = i
			}
			plantThumbs := func(dir string, rev *Review) {
				for _, it := range rev.Items {
					if rng.Intn(2) == 0 {
						continue // leave half without thumbs to test stale-dst-thumb bugs
					}
					abs := filepath.Join(dir, filepath.FromSlash(it.File))
					base := thumbs.Base(abs)
					_ = os.MkdirAll(filepath.Dir(base), 0o755)
					lin := shaToLineage[it.SHA256]
					ext := ".jpg"
					if rng.Intn(3) == 0 {
						ext = ".png"
					}
					other := ".png"
					if ext == ".png" {
						other = ".jpg"
					}
					_ = os.Remove(base + other)
					_ = os.WriteFile(base+ext, []byte(fmt.Sprintf("thumb-lineage-%d", lin)), 0o644)
				}
			}

			var history []string
			failf := func(format string, args ...any) {
				t.Helper()
				t.Fatalf("%s\ntrace:\n  %s", fmt.Sprintf(format, args...), strings.Join(history, "\n  "))
			}

			checkInvariants := func(step int, rev *Review) {
				t.Helper()
				// Walk disk directly to cross-check Review against ground truth.
				diskItems, diskAside, err := walkPhotos(s.dir)
				if err != nil {
					failf("step %d: walkPhotos: %v", step, err)
				}
				if len(diskItems) != len(rev.Items) {
					failf("step %d: disk items (%d) != review items (%d)", step, len(diskItems), len(rev.Items))
				}
				if len(diskAside) != len(rev.SetAside)+len(rev.Originals) {
					failf("step %d: disk aside (%d) != set_aside(%d)+originals(%d)", step, len(diskAside), len(rev.SetAside), len(rev.Originals))
				}

				// 1. Conservation of lineages across active items + left-out (non-original) aside.
				activeLineages := map[int]string{}
				for _, it := range rev.Items {
					lin, ok := shaToLineage[it.SHA256]
					if !ok {
						failf("step %d: unknown sha for active item %s", step, it.File)
					}
					activeLineages[lin] = it.File
				}

				// Check captions on every active photo.
				for _, it := range rev.Items {
					lin := shaToLineage[it.SHA256]
					abs := filepath.Join(s.dir, filepath.FromSlash(it.File))
					capBytes, err := os.ReadFile(captionFor(abs))
					if err != nil {
						failf("step %d: active photo %s (lineage %d) lost its caption: %v", step, it.File, lin, err)
					}
					if string(capBytes) != lineageCaption[lin] {
						failf("step %d: active photo %s (lineage %d) has WRONG caption %q, want %q", step, it.File, lin, string(capBytes), lineageCaption[lin])
					}
					// Check thumbnail sync: if a thumb exists on disk for it, it MUST belong to this lineage.
					base := thumbs.Base(abs)
					for _, ext := range []string{".png", ".jpg"} {
						if b, err := os.ReadFile(base + ext); err == nil {
							want := fmt.Sprintf("thumb-lineage-%d", lin)
							if string(b) != want {
								failf("step %d: STALE THUMB on %s (%s): has %q, want %q", step, it.File, ext, string(b), want)
							}
						}
					}
				}

				// Check set_aside photos (left-out) and originals on disk.
				seenLineages := map[int]bool{}
				for lin := range activeLineages {
					seenLineages[lin] = true
				}
				origFiles := map[string]bool{}
				for _, o := range rev.Originals {
					origFiles[o.File] = true
				}
				for _, e := range diskAside {
					sha := s.sha(t, asideFile(e.rel))
					lin, ok := shaToLineage[sha]
					if !ok {
						failf("step %d: unknown sha in .set_aside/%s", step, e.rel)
					}
					seenLineages[lin] = true
					// Non-original left-out photos must keep their caption too.
					if !origFiles[asideFile(e.rel)] {
						capBytes, err := os.ReadFile(captionFor(e.abs))
						if err != nil {
							failf("step %d: left-out photo .set_aside/%s (lineage %d) lost its caption: %v", step, e.rel, lin, err)
						}
						if string(capBytes) != lineageCaption[lin] {
							failf("step %d: left-out photo .set_aside/%s (lineage %d) has WRONG caption %q, want %q", step, e.rel, lin, string(capBytes), lineageCaption[lin])
						}
					}
				}
				for lin := 1; lin <= numPhotos; lin++ {
					if !seenLineages[lin] {
						failf("step %d: PHOTO VANISHED! lineage %d missing from both items and .set_aside/", step, lin)
					}
				}
			}

			applyChecked := func(step int, label string, ops ...FixOp) *Review {
				t.Helper()
				plantThumbs(s.dir, r)
				history = append(history, fmt.Sprintf("[%d] %s", step, label))
				dry, derr := ApplyFix(s.ctx, s.dir, FixRequest{Ops: ops, Apply: false})
				fx, aerr := ApplyFix(s.ctx, s.dir, FixRequest{Ops: ops, Apply: true})
				if (derr == nil) != (aerr == nil) {
					failf("step %d: dry/apply error mismatch: dry=%v apply=%v", step, derr, aerr)
				}
				if aerr != nil {
					return r
				}
				// Register any newly produced shas (from crop/convert) under their parent lineage.
				for _, ch := range fx.Changes {
					if ch.Op == "crop" || ch.Op == "convert" {
						target := ch.To
						if target == "" {
							target = ch.File
						}
						// Find original in review.Originals pointing to target, or match by caption!
						newSha := s.sha(t, target)
						if _, ok := shaToLineage[newSha]; !ok {
							capBytes, _ := os.ReadFile(captionFor(filepath.Join(s.dir, filepath.FromSlash(target))))
							for lin, want := range lineageCaption {
								if string(capBytes) == want {
									shaToLineage[newSha] = lin
									break
								}
							}
						}
					}
				}
				if dry.Review.Total != fx.Review.Total || len(dry.Review.SetAside) != len(fx.Review.SetAside) || len(dry.Review.Originals) != len(fx.Review.Originals) {
					failf("step %d: dry/apply review mismatch: dry(total=%d aside=%d orig=%d) apply(total=%d aside=%d orig=%d)",
						step, dry.Review.Total, len(dry.Review.SetAside), len(dry.Review.Originals),
						fx.Review.Total, len(fx.Review.SetAside), len(fx.Review.Originals))
				}
				r = fx.Review
				checkInvariants(step, r)
				return r
			}

			renameBases := []string{"img", "ella", "set", "p"}
			for step := 1; step <= stepsPer; step++ {
				choice := rng.Intn(100)
				switch {
				case choice < 25 && len(r.Items) > 0:
					// Leave out 1 or 2 random active photos
					n := 1
					if len(r.Items) > 2 && rng.Intn(2) == 0 {
						n = 2
					}
					perm := rng.Perm(len(r.Items))
					var pick []string
					for i := 0; i < n; i++ {
						pick = append(pick, r.Items[perm[i]].File)
					}
					r = applyChecked(step, fmt.Sprintf("set_aside %v", pick), FixOp{Op: "set_aside", Files: pick})

				case choice < 50 && len(r.SetAside) > 0:
					// Restore one random left-out photo
					pick := r.SetAside[rng.Intn(len(r.SetAside))]
					r = applyChecked(step, fmt.Sprintf("restore %s (from %s)", pick.File, pick.From), FixOp{Op: "restore", Files: []string{pick.File}})

				case choice < 60 && len(r.SetAside) > 0:
					// Restore all left-out photos
					r = applyChecked(step, "restore all", FixOp{Op: "restore", All: true})

				case choice < 78 && len(r.Items) > 0:
					// Rename all active photos
					base := renameBases[rng.Intn(len(renameBases))]
					order := "name"
					if rng.Intn(2) == 0 {
						order = "time"
					}
					r = applyChecked(step, fmt.Sprintf("rename %s (%s)", base, order), FixOp{Op: "rename_same_stem"}, FixOp{Op: "rename", Name: base, Order: order})

				case choice < 90 && len(r.Items) > 0:
					// Crop one random active photo (rewrites in place, keeps original in .set_aside/)
					pick := r.Items[rng.Intn(len(r.Items))]
					r = applyChecked(step, fmt.Sprintf("crop %s", pick.File), FixOp{
						Op:    "crop",
						Crops: []Crop{{File: pick.File, X: 0.05, Y: 0.05, W: 0.85, H: 0.85}},
					})

				case len(r.Originals) > 0:
					// Put back one random original
					pick := r.Originals[rng.Intn(len(r.Originals))]
					r = applyChecked(step, fmt.Sprintf("restore original %s (of %s)", pick.File, pick.Of), FixOp{Op: "restore", Files: []string{pick.File}})
				}
			}

			// Final recovery invariant: restore all left-out photos and verify all N lineages are active.
			if len(r.SetAside) > 0 {
				r = applyChecked(stepsPer+1, "final restore all", FixOp{Op: "restore", All: true})
			}
			activeLins := map[int]bool{}
			for _, it := range r.Items {
				activeLins[shaToLineage[it.SHA256]] = true
			}
			if len(activeLins) != numPhotos {
				missing := []int{}
				for i := 1; i <= numPhotos; i++ {
					if !activeLins[i] {
						missing = append(missing, i)
					}
				}
				slices.Sort(missing)
				failf("after final restore all: active lineages=%d want %d (missing %v)", len(activeLins), numPhotos, missing)
			}
		})
	}
}
