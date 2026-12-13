// Package logwin serves a window of a log file by byte offset: a run's
// log.txt, a worker's server.log, and the copies the studio API keeps.
package logwin

import (
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/geocine/aitoolkit/internal/v1api"
)

const (
	DefaultLimit = 64 << 10
	MaxLimit     = 1 << 20
)

// Serve answers {offset, next_offset, size, text} for path. A negative offset
// counts from the end. The window is trimmed to whole UTF-8 characters so
// clients can append chunks; next_offset is where the next read starts. A
// missing file is an empty log.
func Serve(w http.ResponseWriter, r *http.Request, path string) {
	q := r.URL.Query()
	offset, limit := int64(0), int64(DefaultLimit)
	if s := q.Get("offset"); s != "" {
		n, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			v1api.Fail(w, v1api.CodeInvalidRequest, "offset must be an integer")
			return
		}
		offset = n
	}
	if s := q.Get("limit"); s != "" {
		n, err := strconv.ParseInt(s, 10, 64)
		if err != nil || n <= 0 {
			v1api.Fail(w, v1api.CodeInvalidRequest, "limit must be a positive integer")
			return
		}
		limit = min(n, MaxLimit)
	}
	f, err := os.Open(path)
	if os.IsNotExist(err) {
		v1api.OK(w, map[string]any{"offset": 0, "next_offset": 0, "size": 0, "text": ""})
		return
	}
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	size := st.Size()
	if offset < 0 {
		offset = max(size+offset, 0)
	}
	offset = min(offset, size)
	n := min(limit, size-offset)
	// read a few bytes either side to land on character boundaries
	buf := make([]byte, n+utf8.UTFMax)
	read, err := f.ReadAt(buf, offset)
	if err != nil && err != io.EOF {
		v1api.Internal(w, r, err)
		return
	}
	buf = buf[:read]
	start := 0
	for start < len(buf) && start < utf8.UTFMax && !utf8.RuneStart(buf[start]) {
		start++
	}
	end := min(int(n), len(buf))
	if offset+int64(end) < size {
		// drop a trailing character the window cut in half
		for i := end - 1; i >= max(start, end-utf8.UTFMax); i-- {
			if utf8.RuneStart(buf[i]) {
				if !utf8.FullRune(buf[i:end]) {
					end = i
				}
				break
			}
		}
	}
	if end < start {
		end = start
	}
	v1api.OK(w, map[string]any{
		"offset":      offset + int64(start),
		"next_offset": offset + int64(end),
		"size":        size,
		"text":        strings.ToValidUTF8(string(buf[start:end]), "�"),
	})
}
