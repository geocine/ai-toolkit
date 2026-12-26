package photocheck

import (
	"cmp"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/geocine/aitoolkit/internal/collation"
)

// The rename op: every photo in the dataset (not the left-out ones) becomes
// <name>_001<ext>, _002, … in the order asked for, with its caption and
// thumbs. A photo stays in its subfolder; a face crop is named after its
// photo (<new stem>__face). Decisions, the reference, crops and the face
// check are kept by content, so they follow without a change. Applied in
// two passes (every photo to a temporary name, then to its new one), so
// names may be handed round; a failure moves back what had moved.

// renameName is a base name the op takes: no path, no leading dot.
var renameName = regexp.MustCompile(`^[\p{L}\p{N}][\p{L}\p{N} _.-]{0,79}$`)

type renamePlan struct {
	e      *entry
	from   string
	to     string
	tmpAbs string
}

func (f *fixer) rename(name, order string) error {
	name = strings.TrimSpace(name)
	if !renameName.MatchString(name) || strings.HasSuffix(name, ".") {
		return badRequest("name %q: use letters, digits, spaces, _ . or -, starting with a letter or digit (at most 80)", name)
	}
	if order == "" {
		order = "time"
	}
	if order != "time" && order != "name" {
		return badRequest("order %q: use time or name", order)
	}
	items := slices.Clone(f.s.items)
	if len(items) == 0 {
		return badRequest("no photo to rename")
	}

	// photos sharing a stem share one caption: the rename would have to split it
	stems := map[string]string{}
	for _, e := range items {
		st := strings.ToLower(stemOf(e.rel))
		if other, ok := stems[st]; ok {
			return badRequest("%s and %s share a name and a caption; rename those first (rename_same_stem)", other, e.rel)
		}
		stems[st] = e.rel
	}

	// face crops are named after their photo, the rest numbered in order
	parentOf := map[*entry]*entry{}
	bySha := map[string]*entry{}
	for _, e := range items {
		if sha := f.shaOf(e); sha != "" {
			bySha[sha] = e
		}
	}
	var photos []*entry
	for _, e := range items {
		if p := bySha[f.s.set.Derived[e.sha]]; e.sha != "" && p != nil && p != e {
			parentOf[e] = p
			continue
		}
		photos = append(photos, e)
	}
	taken := func(e *entry) string {
		if e.m != nil && e.m.Exif != nil {
			return e.m.Exif.Time
		}
		return ""
	}
	slices.SortStableFunc(photos, func(a, b *entry) int {
		if order == "time" {
			ta, tb := taken(a), taken(b)
			if (ta == "") != (tb == "") {
				if ta == "" {
					return 1
				}
				return -1
			}
			if c := cmp.Compare(ta, tb); c != 0 {
				return c
			}
		}
		return collation.Compare(a.rel, b.rel)
	})

	width := max(3, len(fmt.Sprint(len(photos))))
	newStem := map[*entry]string{}
	var plans []renamePlan
	planned := map[string]bool{}
	add := func(e *entry, stem string) {
		to := stem + strings.ToLower(path.Ext(e.rel))
		for n := 2; planned[strings.ToLower(stemOf(to))]; n++ {
			to = fmt.Sprintf("%s_%d%s", stem, n, strings.ToLower(path.Ext(e.rel)))
		}
		planned[strings.ToLower(stemOf(to))] = true
		newStem[e] = stemOf(to)
		plans = append(plans, renamePlan{e: e, from: e.rel, to: to})
	}
	for i, e := range photos {
		dir := path.Dir(e.rel)
		stem := fmt.Sprintf("%s_%0*d", name, width, i+1)
		if dir != "." {
			stem = dir + "/" + stem
		}
		add(e, stem)
	}
	for _, e := range items {
		if p := parentOf[e]; p != nil {
			add(e, newStem[p]+faceCropSuffix)
		}
	}

	// nothing else in the dataset may hold a new name: a file that is not
	// one of these photos, or a caption that is not one of theirs
	ours := map[string]bool{}
	for _, e := range items {
		ours[strings.ToLower(e.rel)] = true
		ours[strings.ToLower(stemOf(e.rel))+".txt"] = true
	}
	for _, p := range plans {
		for _, rel := range []string{p.to, stemOf(p.to) + ".txt"} {
			if !ours[strings.ToLower(rel)] && exists(filepath.Join(f.s.dir, filepath.FromSlash(rel))) {
				return badRequest("%s is already in the dataset and is not one of its photos or captions; move it or pick another name", rel)
			}
		}
	}

	if f.apply {
		if err := f.renameOnDisk(plans); err != nil {
			return err
		}
	}
	retargets := map[string]string{}
	for _, p := range plans {
		if p.from == p.to {
			continue
		}
		p.e.rel, p.e.abs = p.to, filepath.Join(f.s.dir, filepath.FromSlash(p.to))
		retargets[p.from] = p.to
		f.change(Change{File: p.from, Op: "rename", To: p.to})
	}
	// update backup-original targets in one simultaneous pass so overlapping
	// renames (e.g. p_001 -> p_002, p_002 -> p_003) never cascade onto each other
	for rel, o := range f.s.of {
		if to, ok := retargets[o.of]; ok {
			f.setOf(rel, &original{of: to, sha: o.sha})
		}
	}
	sortEntries(f.s.items)
	return nil
}

// renameOnDisk moves every photo to a temporary name, then to its new one;
// on a failure the moves made so far are undone, last first.
func (f *fixer) renameOnDisk(plans []renamePlan) error {
	type done struct{ from, to string }
	var moved []done
	undo := func(err error) error {
		var errs []error
		for i := len(moved) - 1; i >= 0; i-- {
			if uerr := move(moved[i].to, moved[i].from, captionMoves); uerr != nil {
				errs = append(errs, uerr)
			}
		}
		if len(errs) > 0 {
			return fmt.Errorf("rename: %w; and moving back failed: %v", err, errors.Join(errs...))
		}
		return fmt.Errorf("rename: %w (nothing was renamed)", err)
	}
	for i := range plans {
		p := &plans[i]
		if p.from == p.to {
			continue
		}
		f.settle(p.e)
		dir := filepath.Dir(p.e.abs)
		p.tmpAbs = filepath.Join(dir, fmt.Sprintf("aitk-rename-%d-%d%s", os.Getpid(), i, strings.ToLower(filepath.Ext(p.e.abs))))
		if err := move(p.e.abs, p.tmpAbs, captionMoves); err != nil {
			return undo(err)
		}
		moved = append(moved, done{p.e.abs, p.tmpAbs})
	}
	for _, p := range plans {
		if p.from == p.to {
			continue
		}
		to := filepath.Join(f.s.dir, filepath.FromSlash(p.to))
		if err := move(p.tmpAbs, to, captionMoves); err != nil {
			return undo(err)
		}
		moved = append(moved, done{p.tmpAbs, to})
	}
	return nil
}
