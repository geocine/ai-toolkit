// Package datasets holds the LoRA upload ported from upstream's
// api/loras/upload (chunked, resumable), served as POST /v1/loras/upload for
// the studio's LoRA library.
package datasets

import (
	"net/http"

	"github.com/geocine/aitoolkit/internal/httpx"
)

func Register(mux *http.ServeMux) {
	httpx.Handle(mux, "POST /v1/loras/upload", uploadLora)
	httpx.Handle(mux, "POST /api/loras/upload", uploadLora) // old name, for the relay (internal/provision/relay)
}
