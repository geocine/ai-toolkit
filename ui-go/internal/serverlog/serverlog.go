// Package serverlog keeps a GPU server's own log (everything it writes with
// the log package) in a file next to its database, so the studio API that
// manages it can copy it while it runs (GET /v1/server/log) and keep it after
// the server is gone. The file grows across restarts of the same disk and
// starts over (the old one kept as server.log.1) past Max.
package serverlog

import (
	"io"
	"log"
	"os"
	"path/filepath"
	"sync"
)

// Max is the size past which the log starts over.
var Max int64 = 64 << 20

var (
	mu   sync.Mutex
	path string
)

// Path is the log file, or "" when Start was not called (not a worker).
func Path() string {
	mu.Lock()
	defer mu.Unlock()
	return path
}

// Start tees the log package's output into the file at p.
func Start(p string) error {
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(p, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return err
	}
	mu.Lock()
	path = p
	mu.Unlock()
	log.SetOutput(io.MultiWriter(os.Stderr, &file{f: f, size: st.Size(), path: p}))
	return nil
}

type file struct {
	mu   sync.Mutex
	f    *os.File
	size int64
	path string
}

func (w *file) Write(b []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.f == nil {
		return len(b), nil
	}
	if w.size+int64(len(b)) > Max {
		w.f.Close()
		os.Rename(w.path, w.path+".1")
		f, err := os.OpenFile(w.path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err != nil {
			w.f = nil
			return len(b), nil // stderr still has it
		}
		w.f, w.size = f, 0
	}
	n, err := w.f.Write(b)
	w.size += int64(n)
	if err != nil {
		return len(b), nil // never fail the log call: stderr still has it
	}
	return len(b), nil
}
