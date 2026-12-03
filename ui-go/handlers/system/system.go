// Package system ports the machine-level routes: api/cpu, api/gpu,
// api/monitor (SSE), api/model_archs, api/ostris_cloud and api/scripts.
package system

import (
	"encoding/json"
	"net/http"

	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/sysstats"
)

func Register(mux *http.ServeMux) {
	httpx.Handle(mux, "POST /v1/scripts", scripts)
	httpx.Handle(mux, "POST /api/scripts", scripts) // old name, for the relay (internal/provision/relay)
}

// /api/cpu keeps its own load baseline, like systeminformation's
// module-level currentLoad state.
var cpuLoad sysstats.LoadSampler

// Dead subscribers whose queue backs up this far are dropped (upstream's
// desiredSize < -120 backstop).
const monitorBacklog = 120

type cloudStatus struct {
	Enabled bool             `json:"enabled"`
	AppURL  string           `json:"appUrl,omitempty"`
	Balance *json.RawMessage `json:"balance,omitempty"`
	Error   string           `json:"error,omitempty"`
}
