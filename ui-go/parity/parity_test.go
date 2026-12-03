// Package parity checks what the fork still shares with upstream: its
// database schema (ui/prisma/schema.prisma) and the job editor the studio
// ports from upstream's new-job form. Run after every rebase onto upstream:
//
//	go test ./parity/
//
// A failure lists exactly what upstream added, removed or changed that the
// fork does not cover yet. The tests read upstream's own files, so nothing
// here needs updating by hand.
package parity

import (
	"bufio"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/geocine/aitoolkit/internal/store"
)

var upstreamUI = filepath.Join("..", "..", "ui")

// prismaModels parses model blocks of schema.prisma into model -> fields.
func prismaModels(t *testing.T) map[string][]string {
	t.Helper()
	f, err := os.Open(filepath.Join(upstreamUI, "prisma", "schema.prisma"))
	if err != nil {
		t.Skipf("upstream schema not found: %v", err)
	}
	defer f.Close()
	models := map[string][]string{}
	var current string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if i := strings.Index(line, "//"); i >= 0 {
			line = strings.TrimSpace(line[:i])
		}
		switch {
		case line == "":
		case strings.HasPrefix(line, "model ") && strings.HasSuffix(line, "{"):
			current = strings.Fields(line)[1]
			models[current] = nil
		case line == "}":
			current = ""
		case current != "" && !strings.HasPrefix(line, "@@"):
			models[current] = append(models[current], strings.Fields(line)[0])
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return models
}

// TestSchemaDrift fails when upstream's Prisma schema and the columns the
// store reads and writes disagree.
func TestSchemaDrift(t *testing.T) {
	upstream := prismaModels(t)
	for model, fields := range upstream {
		goCols, ok := store.Tables[model]
		if !ok {
			t.Errorf("upstream model %s is not mapped in internal/store", model)
			continue
		}
		have := map[string]bool{}
		for _, c := range goCols {
			have[c] = true
		}
		for _, f := range fields {
			if !have[f] {
				t.Errorf("upstream added %s.%s; add it to internal/store (struct, columns, scan)", model, f)
			}
			delete(have, f)
		}
		for c := range have {
			t.Errorf("internal/store uses %s.%s, which upstream no longer has", model, c)
		}
	}
	for model := range store.Tables {
		if _, ok := upstream[model]; !ok {
			t.Errorf("internal/store maps %s, which upstream no longer has", model)
		}
	}
}
