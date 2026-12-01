package v1

// GET /v1/loras: the LoRA files on this server, for inference and for
// copying to another server (files.fetch there, from a signed
// /v1/files/content link here). Two places hold them: each training run's
// folder (its step saves and final save) and <models>/loras (uploads and
// copies from other servers).

import (
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/geocine/aitoolkit/internal/v1api"
)

// Lora is one LoRA file. Root and Path name it for /v1/files/* and links;
// AbsPath is what an inference request's model.loras[].path takes.
type Lora struct {
	Name     string `json:"name"`
	Root     string `json:"root"` // training | models
	Path     string `json:"path"` // under the root
	AbsPath  string `json:"abs_path"`
	Run      string `json:"run"` // the training run's folder, "" under models
	Size     int64  `json:"size"`
	Modified string `json:"modified"`
	SHA256   string `json:"sha256,omitempty"` // with ?hash=true
}

func isWeights(name string) bool {
	return strings.HasSuffix(strings.ToLower(name), ".safetensors") && !strings.HasPrefix(name, ".")
}

func listLoras(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	withHash := r.URL.Query().Get("hash") == "true"
	out := []Lora{}
	add := func(root, base, full string, info fs.FileInfo, run string) {
		rel, err := filepath.Rel(base, full)
		if err != nil {
			return
		}
		l := Lora{Name: info.Name(), Root: root, Path: filepath.ToSlash(rel), AbsPath: full, Run: run, Size: info.Size(), Modified: string(v1api.Time(info.ModTime()))}
		if withHash {
			l.SHA256, _ = cachedHash(ctx, full)
		}
		out = append(out, l)
	}
	if training, err := rootDir(ctx, "training"); err == nil {
		runs, _ := os.ReadDir(training)
		for _, run := range runs {
			if !run.IsDir() || strings.HasPrefix(run.Name(), ".") {
				continue
			}
			files, _ := os.ReadDir(filepath.Join(training, run.Name()))
			for _, f := range files {
				if f.IsDir() || !isWeights(f.Name()) || strings.Contains(f.Name(), "optimizer") {
					continue
				}
				if info, err := f.Info(); err == nil {
					add("training", training, filepath.Join(training, run.Name(), f.Name()), info, run.Name())
				}
			}
		}
	}
	if models, err := rootDir(ctx, "models"); err == nil {
		base := filepath.Join(models, "loras")
		_ = filepath.WalkDir(base, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if d.IsDir() {
				rel, _ := filepath.Rel(base, p)
				if strings.HasPrefix(d.Name(), ".") && p != base || strings.Count(filepath.ToSlash(rel), "/") >= 5 {
					return filepath.SkipDir
				}
				return nil
			}
			if isWeights(d.Name()) {
				if info, err := d.Info(); err == nil {
					add("models", models, p, info, "")
				}
			}
			return nil
		})
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Modified > out[j].Modified })
	v1api.Items(w, out)
}
