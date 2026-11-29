package v1machines

// /v1/launch-profiles: saved launch settings (internal/provision/profiles.go).
// Writes and reveal hold secrets, so an open server takes them only from
// this machine (guard), like provider keys.

import (
	"net/http"

	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/provision"
	"github.com/geocine/aitoolkit/internal/v1api"
)

func registerProfiles(mux *http.ServeMux) {
	httpx.Handle(mux, "GET /v1/launch-profiles", listProfiles)
	httpx.Handle(mux, "POST /v1/launch-profiles", createProfile)
	httpx.Handle(mux, "PUT /v1/launch-profiles/default", setDefaultProfile)
	httpx.Handle(mux, "GET /v1/launch-profiles/{id}", getProfile)
	httpx.Handle(mux, "PUT /v1/launch-profiles/{id}", updateProfile)
	httpx.Handle(mux, "DELETE /v1/launch-profiles/{id}", deleteProfile)
	httpx.Handle(mux, "POST /v1/launch-profiles/{id}/reveal", revealProfile)
}

func listProfiles(w http.ResponseWriter, r *http.Request) {
	items, dflt, err := provision.ListProfiles(r.Context())
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	var d any
	if dflt != "" {
		d = dflt
	}
	v1api.OK(w, map[string]any{"items": items, "default_id": d})
}

func getProfile(w http.ResponseWriter, r *http.Request) {
	p, err := provision.GetProfile(r.Context(), r.PathValue("id"))
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.OK(w, p)
}

func createProfile(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	var in provision.ProfileInput
	if !v1api.Decode(w, r, &in) {
		return
	}
	p, err := provision.CreateProfile(r.Context(), in)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.Created(w, p)
}

func updateProfile(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	var in provision.ProfileInput
	if !v1api.Decode(w, r, &in) {
		return
	}
	p, err := provision.UpdateProfile(r.Context(), r.PathValue("id"), in)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.OK(w, p)
}

func deleteProfile(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	if err := provision.DeleteProfile(r.Context(), r.PathValue("id")); err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.NoContent(w)
}

func setDefaultProfile(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	var in struct {
		ID *string `json:"id"`
	}
	if !v1api.Decode(w, r, &in) {
		return
	}
	id := ""
	if in.ID != nil {
		id = *in.ID
	}
	if err := provision.SetDefaultProfile(r.Context(), id); err != nil {
		v1api.Respond(w, r, err)
		return
	}
	listProfiles(w, r)
}

// revealProfile answers every env value, secrets included, to copy them.
func revealProfile(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	env, err := provision.RevealProfile(r.Context(), r.PathValue("id"))
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	v1api.OK(w, map[string]any{"env": env})
}
