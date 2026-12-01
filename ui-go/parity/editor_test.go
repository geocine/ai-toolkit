package parity

// The studio's job editor (ui-go/studio/src/components/editor) is a port of
// upstream's new-job form (ui/src/app/jobs/new/SimpleJob.tsx). The model
// archs, defaults and arch-switch logic are compiled in from upstream as-is;
// the form itself is hand-ported. These tests fail when upstream's form grows
// something the port does not have, so a rebase cannot quietly drop parity.

import (
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

var (
	simpleJob  = filepath.Join(upstreamUI, "src", "app", "jobs", "new", "SimpleJob.tsx")
	optionsTsx = filepath.Join(upstreamUI, "src", "app", "jobs", "new", "options.tsx")
	editorDir  = filepath.Join("..", "studio", "src", "components", "editor")
)

func read(t *testing.T, p string) string {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return strings.ReplaceAll(string(b), "\r\n", "\n")
}

func editorSource(t *testing.T) string {
	t.Helper()
	files, _ := filepath.Glob(filepath.Join(editorDir, "*.tsx"))
	ts, _ := filepath.Glob(filepath.Join(editorDir, "*.ts"))
	var b strings.Builder
	for _, f := range append(files, ts...) {
		b.WriteString(read(t, f))
	}
	if b.Len() == 0 {
		t.Fatal("no editor sources under " + editorDir)
	}
	return b.String()
}

var templateIndex = regexp.MustCompile(`\[\$\{[^}]+\}\]`)

// every config path upstream's form writes, normalized: [${i}] -> [N]
func upstreamPaths(t *testing.T) []string {
	src := read(t, simpleJob)
	re := regexp.MustCompile("['\"`]config\\.process\\[0\\]\\.([^'\"`\\s]+)['\"`]")
	seen := map[string]bool{}
	for _, m := range re.FindAllStringSubmatch(src, -1) {
		p := templateIndex.ReplaceAllString(m[1], "[N]")
		if strings.Contains(p, "${") {
			continue // built from a loop variable: covered by the loop's own fixed paths
		}
		seen[p] = true
	}
	out := make([]string, 0, len(seen))
	for p := range seen {
		out = append(out, p)
	}
	sort.Strings(out)
	return out
}

// TestEditorWritesUpstreamPaths: each path upstream's form edits appears in the
// studio editor (written as `${P}train.lr`, `${dp}.flip_x` for datasets[i],
// `${sp}.samples[...]` for sample.*, `${path}.` for validation_config).
func TestEditorWritesUpstreamPaths(t *testing.T) {
	ed := editorSource(t)
	// how the port spells a prefix it builds once
	alias := map[string]string{
		"datasets[N].":             "${dp}.",
		"sample.":                  "${sp}.",
		"train.validation_config.": "${path}.",
		"train.validation_config":  "train.validation_config",
		"sample.samples[N].":       "${sp}.samples[${i}].",
		"train.validation_config.validation_items[N].": "${path}.validation_items[${i}].",
	}
	missing := []string{}
	for _, p := range upstreamPaths(t) {
		candidates := []string{"${P}" + p, "'" + p + "'"}
		if leaf, ok := strings.CutPrefix(p, "datasets[N]."); ok {
			// dataset fields built from a key: pathField('...', 'folder_path'), the audio checkbox loop
			candidates = append(candidates, "'"+leaf+"'")
		}
		for pre, spelled := range alias {
			if strings.HasPrefix(p, pre) {
				candidates = append(candidates, spelled+strings.TrimPrefix(p, pre))
			}
		}
		found := false
		for _, c := range candidates {
			c = strings.ReplaceAll(c, "[N]", "[${i}]")
			if strings.Contains(ed, c) {
				found = true
				break
			}
		}
		if !found {
			missing = append(missing, p)
		}
	}
	if len(missing) > 0 {
		t.Errorf("upstream's new-job form writes paths the studio editor has no field for (port them into components/editor/sections.tsx):\n  %s", strings.Join(missing, "\n  "))
	}
}

// TestEditorKnowsArchSections: every section an arch can add or switch off
// (options.tsx AdditionalSections / DisableableSections) that upstream's form
// acts on is handled by the studio editor too. Sections only the Generate
// page reads (sample.multi_ctrl_imgs) are not the form's.
func TestEditorKnowsArchSections(t *testing.T) {
	src := read(t, optionsTsx)
	form := read(t, simpleJob)
	ed := editorSource(t)
	for _, typ := range []string{"DisableableSections", "AdditionalSections"} {
		block := regexp.MustCompile(`type ` + typ + ` =([^;]+);`).FindStringSubmatch(src)
		if block == nil {
			t.Fatalf("options.tsx: type %s not found", typ)
		}
		for _, m := range regexp.MustCompile(`'([^']+)'`).FindAllStringSubmatch(block[1], -1) {
			s := m[1]
			if !strings.Contains(form, "'"+s+"'") {
				continue
			}
			handled := strings.Contains(ed, "'"+s+"'")
			if leaf, ok := strings.CutPrefix(s, "datasets."); ok && !handled {
				handled = strings.Contains(ed, "'"+leaf+"'") // the audio checkbox loop: `datasets.${k}`
			}
			if !handled {
				t.Errorf("%s %q is used by upstream's form but not by the studio editor", typ, s)
			}
		}
	}
}

// TestEditorOptionLists: the option lists upstream writes inline in its form
// match the studio's copies (sections.tsx), value for value.
func TestEditorOptionLists(t *testing.T) {
	src := read(t, simpleJob)
	ed := read(t, filepath.Join(editorDir, "sections.tsx"))
	values := func(s string) []string {
		out := []string{}
		for _, m := range regexp.MustCompile(`value: '([^']*)'`).FindAllStringSubmatch(s, -1) {
			out = append(out, m[1])
		}
		return out
	}
	// upstream: the options={[...]} right after a label
	upstreamList := func(label string) []string {
		i := strings.Index(src, `label="`+label+`"`)
		if i < 0 {
			t.Fatalf("SimpleJob.tsx: no field labelled %q", label)
		}
		rest := src[i:]
		start := strings.Index(rest, "options={[")
		end := strings.Index(rest[start:], "]}")
		return values(rest[start : start+end])
	}
	studioList := func(name string) []string {
		i := strings.Index(ed, "export const "+name)
		if i < 0 {
			t.Fatalf("sections.tsx: no %s", name)
		}
		rest := ed[i:]
		return values(rest[:strings.Index(rest, "];")])
	}
	for label, name := range map[string]string{
		"Optimizer":         "optimizerOptions",
		"Timestep Type":     "timestepTypeOptions",
		"Timestep Bias":     "timestepBiasOptions",
		"Loss Type":         "lossTypeOptions",
		"Target Type":       "targetTypeOptions",
		"LoKr Factor":       "lokrFactorOptions",
		"Data Type":         "saveDtypeOptions",
		"Validation Sigmas": "validationSigmaOptions",
		"Caption Extension": "captionExtOptions",
		"Sampler":           "samplerOptions",
	} {
		up, st := upstreamList(label), studioList(name)
		if strings.Join(up, ",") != strings.Join(st, ",") {
			t.Errorf("%s: upstream offers %v, the studio editor %v (update %s in sections.tsx)", label, up, st, name)
		}
	}
	// resolutions: upstream's two checkbox columns
	m := regexp.MustCompile(`\[(\d+(?:, \d+)*)\],\s*\[(\d+(?:, \d+)*)\],\s*\]\.map\(resGroup`).FindStringSubmatch(src)
	if m == nil {
		t.Fatal("SimpleJob.tsx: resolution groups not found")
	}
	want := m[1] + ", " + m[2]
	got := regexp.MustCompile(`resolutionChoices = \[([^\]]+)\]`).FindStringSubmatch(ed)
	if got == nil || got[1] != want {
		t.Errorf("resolutions: upstream %s, studio %v", want, got)
	}
}

// TestEditorComponents: the components upstream's form imports. A new one is
// a new capability (a modal, an uploader) the port has to look at.
func TestEditorComponents(t *testing.T) {
	src := read(t, simpleJob)
	known := map[string]string{
		"@/components/formInputs":           "fields.tsx",
		"@/components/Card":                 "Section.tsx",
		"@/components/DocModal":             "fields.tsx DocButton",
		"@/components/UpsamplePromptsModal": "PromptTools.tsx UpsampleDialog",
		"@/components/PromptBoxEditorModal": "PromptTools.tsx BoxEditorDialog",
		"@/components/AddSingleImageModal":  "MediaPick.tsx",
		"@/components/SampleControlImage":   "MediaPick.tsx",
		"@/extensions/modelArchs":           "compiled in: studio/upstream/entry.ts",
		"@/helpers/basic":                   "shim: studio/upstream/shims/basic.ts",
		"@/utils/basic":                     "compiled in",
		"@/types":                           "types",
		"./options":                         "compiled in",
		"./jobConfig":                       "compiled in",
		"./utils":                           "compiled in",
		"react":                             "",
		"lucide-react":                      "",
		"react-icons/io5":                   "shim: studio/upstream/shims/icons.tsx",
	}
	for _, m := range regexp.MustCompile(`(?m)from '([^']+)';`).FindAllStringSubmatch(src, -1) {
		if _, ok := known[m[1]]; !ok {
			t.Errorf("SimpleJob.tsx imports %q, new since the studio editor was ported: port what it does, then add it here", m[1])
		}
	}
}

// TestGenerateComponents: what upstream's Generate page imports. The studio's
// pages/Generate.tsx ports it; a new import is a capability to look at.
func TestGenerateComponents(t *testing.T) {
	src := read(t, filepath.Join(upstreamUI, "src", "app", "generate", "page.tsx"))
	known := map[string]string{
		"@/app/jobs/new/options":                 "compiled in: getGenerateDefaults",
		"@/components/ConfirmModal":              "confirm()",
		"@/components/formInputs":                "studio inputs",
		"@/components/generate/GenerateFooter":   "Generate.tsx EngineLog",
		"@/components/generate/LoraBrowserModal": "components/LoraLibrary.tsx (every server)",
		"@/components/layout":                    "studio layout",
		"@/extensions/modelArchs":                "compiled in",
		"@/helpers/basic":                        "shim",
		"@/helpers/inferenceJobConfig":           "compiled in",
		"@/hooks/useGPUInfo":                     "GET /v1/system",
		"@/hooks/usePollLoop":                    "the status effect",
		"@/utils/api":                            "lib/api.ts",
		"@/utils/basic":                          "compiled in",
		"@/utils/engineStream":                   "compiled in",
		"@/utils/jobs":                           "/v1/jobs start, stop, kill",
		"@/utils/queue":                          "jobs.start runs the queue",
		"@headlessui/react":                      "",
		"lucide-react":                           "",
		"next/navigation":                        "",
		"react":                                  "",
	}
	for _, m := range regexp.MustCompile(`from '([^']+)'`).FindAllStringSubmatch(src, -1) {
		if _, ok := known[m[1]]; !ok {
			t.Errorf("generate/page.tsx imports %q, new since pages/Generate.tsx was ported: port what it does, then add it here", m[1])
		}
	}
	// the engine routes the page calls exist on the Go side
	for _, route := range []string{"health", "generate", "cancel/", "stream/", "status", "outputs/delete"} {
		if !strings.Contains(src, route) {
			t.Errorf("upstream's page no longer calls %q: check pages/Generate.tsx", route)
		}
	}
}
