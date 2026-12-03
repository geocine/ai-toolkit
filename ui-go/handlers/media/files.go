package media

import (
	"errors"
	"io"
	"log"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/google/uuid"

	"github.com/geocine/aitoolkit/internal/httpx"
)

var mediaExtRe = regexp.MustCompile(`(?i)\.(jpg|jpeg|png|bmp|gif|tiff|webp|mp4|mp3|wav|flac|ogg)$`)

func exists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// imgUpload is POST /api/img/upload: save multipart `files` under <DATA_ROOT>/images
// with uuid names, keeping each upload's extension.
func imgUpload(w http.ResponseWriter, r *http.Request) {
	fail := func(err error) {
		log.Printf("Upload error: %v", err)
		httpx.Error(w, http.StatusInternalServerError, "Error uploading files")
	}
	rt, err := roots(r.Context())
	if err != nil {
		fail(err)
		return
	}
	if rt.Data == "" {
		httpx.Error(w, http.StatusInternalServerError, "Data root path not found")
		return
	}
	imgRoot := filepath.Join(rt.Data, "images")
	mr, err := r.MultipartReader()
	if err != nil {
		fail(err)
		return
	}
	saved := []string{}
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			break
		}
		if err != nil {
			fail(err)
			return
		}
		if part.FormName() != "files" {
			part.Close()
			continue
		}
		name, isFile := uploadName(part.Header.Get("Content-Disposition"))
		if !isFile {
			// a plain string field: upstream's file.arrayBuffer() throws
			fail(errors.New("files entry is not a file"))
			return
		}
		ext := name[strings.LastIndex(name, ".")+1:]
		if ext == "" {
			ext = "jpg"
		}
		if err := os.MkdirAll(imgRoot, 0o755); err != nil {
			fail(err)
			return
		}
		dest := filepath.Join(imgRoot, uuid.NewString()+"."+ext)
		if err := writeStream(dest, part); err != nil {
			fail(err)
			return
		}
		saved = append(saved, dest)
	}
	if len(saved) == 0 {
		httpx.Error(w, http.StatusBadRequest, "No files provided")
		return
	}
	httpx.OK(w, map[string]any{"message": "Files uploaded successfully", "files": saved})
}

// uploadName is the raw filename parameter (File.name; Go's FileName() would
// strip directories) and whether the part is a file at all.
func uploadName(disposition string) (string, bool) {
	_, params, err := mime.ParseMediaType(disposition)
	if err != nil {
		return "", false
	}
	name, ok := params["filename"]
	return name, ok
}

func writeStream(dest string, src io.Reader) error {
	f, err := os.Create(dest)
	if err != nil {
		return err
	}
	if _, err := io.Copy(f, src); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
