package v1

import (
	"net/http"

	"github.com/geocine/aitoolkit/internal/secrets"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// The user's own secret environment variables (internal/secrets): names
// only ever come back, never a value.

type secretName struct {
	Name string `json:"name"`
}

// listSecrets is GET /v1/secrets: the saved names.
func listSecrets(w http.ResponseWriter, r *http.Request) {
	names, err := secrets.Names(r.Context())
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	items := make([]secretName, 0, len(names))
	for _, n := range names {
		items = append(items, secretName{n})
	}
	v1api.Items(w, items)
}

// putSecret is PUT /v1/secrets/{name} {value}: saves or replaces it. 204.
func putSecret(w http.ResponseWriter, r *http.Request) {
	var b struct {
		Value string `json:"value"`
	}
	if !v1api.Decode(w, r, &b) {
		return
	}
	if err := secrets.Set(r.Context(), r.PathValue("name"), b.Value); err != nil {
		v1api.Respond(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// deleteSecret is DELETE /v1/secrets/{name}. 204, or 404 when none is saved.
func deleteSecret(w http.ResponseWriter, r *http.Request) {
	ok, err := secrets.Delete(r.Context(), r.PathValue("name"))
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	if !ok {
		v1api.Fail(w, v1api.CodeNotFound, "no secret named "+r.PathValue("name"))
		return
	}
	w.WriteHeader(http.StatusNoContent)
}
