package v1

import (
	"net/http"

	"github.com/geocine/aitoolkit/internal/v1api"
	"github.com/geocine/aitoolkit/internal/vault"
)

// getVault is GET /v1/vault: whether this server's secrets are encrypted,
// where its key comes from, and what it holds (never a value or a key).
func getVault(w http.ResponseWriter, r *http.Request) {
	v1api.OK(w, vault.Current(r.Context()))
}

// rotateVault is POST /v1/vault/rotate: a new data key, every stored secret
// re-sealed with it.
func rotateVault(w http.ResponseWriter, r *http.Request) {
	if vault.State() == vault.StateOff {
		v1api.Fail(w, v1api.CodeConflict, "this server keeps no secrets of its own: a GPU server gets them from the studio at every start")
		return
	}
	s, err := vault.Rotate(r.Context())
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.OK(w, s)
}
