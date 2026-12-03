// Package media ports the media and file routes: serving dataset/training
// files (ui/cron/fileServer.ts plus the Next routes under api/img, api/files,
// api/audio/art), captions, image upload/delete, file delete and zips.
package media

import (
	"net/http"
	"strings"

	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/settings"
)

// roots is swappable so tests need no database.
var roots = settings.Roots

func datasetsRoot(r *http.Request) (string, error) {
	rt, err := roots(r.Context())
	return rt.Datasets, err
}

func Register(mux *http.ServeMux) {
	// GET patterns also answer HEAD
	for _, p := range servePrefixes {
		httpx.Handle(mux, "GET "+p.prefix+"{path...}", func(w http.ResponseWriter, r *http.Request) { serveFile(w, r, p.prefix, p.kind) })
	}
	httpx.Handle(mux, "POST /v1/media/upload", imgUpload)
	httpx.Handle(mux, "POST /api/img/upload", imgUpload) // old name, for the relay (internal/provision/relay)
}

// Intercept serves GET/HEAD file requests before ServeMux sees them, like the
// front file server does. ServeMux cleans paths and redirects a literal `//`
// (what a proxy that decodes %2F forwards for /api/img/%2Fapp%2F...) to a
// double-escaped Location; serving here keeps those requests working.
func Intercept(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet || r.Method == http.MethodHead {
			p := r.URL.EscapedPath()
			for _, sp := range servePrefixes {
				if strings.HasPrefix(p, sp.prefix) {
					serveFile(w, r, sp.prefix, sp.kind)
					return
				}
			}
		}
		next.ServeHTTP(w, r)
	})
}
