package v1

// GET /v1/datasets/{name}/archive: the dataset as a zip, the same shape
// POST /v1/datasets/{name}/archive takes back (photos, their captions, control
// images; one folder named after the dataset, which the import strips). Left
// out: ai-toolkit's caches (rebuilt by the trainer), hidden files and folders
// (.set_aside: originals a photo fix replaced). Streamed, so a large dataset
// never sits in memory; also signable (POST /v1/links) for a browser download
// or another server's import by URL.

import (
	"archive/zip"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/geocine/aitoolkit/internal/bundles"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// stored as-is: already compressed, deflating them again only costs CPU
var storedExt = map[string]bool{".jpg": true, ".jpeg": true, ".png": true, ".webp": true, ".gif": true, ".avif": true, ".heic": true,
	".mp4": true, ".mov": true, ".webm": true, ".mkv": true, ".mp3": true, ".flac": true, ".ogg": true, ".m4a": true, ".zip": true, ".safetensors": true}

func downloadDatasetArchive(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	dir, ok := datasetDir(w, r, name, true)
	if !ok {
		return
	}
	type entry struct {
		rel  string
		full string
		info fs.FileInfo
	}
	var files []entry
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if p == dir {
			return nil
		}
		base := d.Name()
		if strings.HasPrefix(base, ".") || (d.IsDir() && bundles.IsCacheDir(base)) {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		if d.IsDir() || !d.Type().IsRegular() {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(dir, p)
		files = append(files, entry{filepath.ToSlash(rel), p, info})
		return nil
	})
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	w.Header().Set("Content-Type", "application/zip")
	w.Header().Set("Content-Disposition", `attachment; filename="`+name+`.zip"`)
	w.Header().Set("Cache-Control", "no-store")
	if r.Method == http.MethodHead {
		return
	}
	zw := zip.NewWriter(w)
	for _, f := range files {
		h, err := zip.FileInfoHeader(f.info)
		if err != nil {
			return
		}
		h.Name = name + "/" + f.rel
		h.Method = zip.Deflate
		if storedExt[strings.ToLower(filepath.Ext(f.rel))] {
			h.Method = zip.Store
		}
		h.Modified = f.info.ModTime().UTC().Truncate(time.Second)
		dst, err := zw.CreateHeader(h)
		if err != nil {
			return // the client went away: the response is already under way
		}
		src, err := os.Open(f.full)
		if err != nil {
			continue
		}
		_, err = io.Copy(dst, src)
		src.Close()
		if err != nil {
			return
		}
	}
	_ = zw.Close()
}
