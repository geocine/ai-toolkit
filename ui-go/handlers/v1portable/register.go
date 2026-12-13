// Package v1portable serves portable jobs (docs/headless.md, "Portable
// jobs"): listing and importing jobs from a remote, and per-job sync.
package v1portable

import (
	"errors"
	"github.com/geocine/aitoolkit/internal/jobview"
	"mime"
	"net/http"
	"time"

	"github.com/geocine/aitoolkit/internal/bg"
	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/logwin"
	"github.com/geocine/aitoolkit/internal/lossdb"
	"github.com/geocine/aitoolkit/internal/portable"
	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/store"
	"github.com/geocine/aitoolkit/internal/v1api"
	"github.com/geocine/aitoolkit/internal/worker"
)

// Register serves the routes and installs the sync loop and start guard.
func Register(mux *http.ServeMux) {
	worker.StartGuard = portable.StartGuard
	bg.Go("portable", portable.Run)

	httpx.Handle(mux, "GET /v1/portable/jobs", listJobs)
	httpx.Handle(mux, "POST /v1/portable/import", importJob)
	httpx.Handle(mux, "DELETE /v1/portable/jobs/{name}", deleteRun)
	httpx.Handle(mux, "GET /v1/portable/jobs/{name}/files", runFiles)
	httpx.Handle(mux, "GET /v1/portable/jobs/{name}/files/link", runFileLink)
	httpx.Handle(mux, "POST /v1/portable/jobs/{name}/files/delete", deleteRunFiles)
	httpx.Handle(mux, "GET /v1/portable/jobs/{name}/files/raw", runFileRaw)
	httpx.Handle(mux, "GET /v1/portable/jobs/{name}/view", viewRun)
	httpx.Handle(mux, "GET /v1/portable/jobs/{name}/loss", runLoss)
	httpx.Handle(mux, "GET /v1/portable/jobs/{name}/log", runLog)
	httpx.Handle(mux, "PUT /v1/portable/jobs/{name}/outcome", rateRun)
	httpx.Handle(mux, "DELETE /v1/portable/jobs/{name}/outcome", rateRun)
	httpx.Handle(mux, "GET /v1/jobs/{id}/sync", getSync)
	httpx.Handle(mux, "POST /v1/jobs/{id}/sync", postSync)
}

func listJobs(w http.ResponseWriter, r *http.Request) {
	name := r.URL.Query().Get("remote")
	if name == "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "remote is required")
		return
	}
	items, err := portable.ListRemoteJobs(r.Context(), name)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.Items(w, items)
}

// deleteRun deletes a run's copy on a remote (?remote=, &force=1 even while
// its lease is live). Local jobs and files are untouched.
func deleteRun(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	name := q.Get("remote")
	if name == "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "remote is required")
		return
	}
	force := q.Get("force") == "1" || q.Get("force") == "true"
	out, err := portable.DeleteRemoteRun(r.Context(), name, r.PathValue("name"), force)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.OK(w, out)
}

// deleteRunFiles is POST /v1/portable/jobs/{name}/files/delete?remote=
// {keys}: deletes some of a stored run's files (409 while it trains).
func deleteRunFiles(w http.ResponseWriter, r *http.Request) {
	rem := r.URL.Query().Get("remote")
	if rem == "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "remote is required")
		return
	}
	var b struct {
		Keys []string `json:"keys"`
	}
	if !v1api.Decode(w, r, &b) {
		return
	}
	out, err := portable.DeleteRunFiles(r.Context(), rem, r.PathValue("name"), b.Keys)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.OK(w, out)
}

// runFiles lists a run's files on a remote (?remote=).
func runFiles(w http.ResponseWriter, r *http.Request) {
	name := r.URL.Query().Get("remote")
	if name == "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "remote is required")
		return
	}
	out, err := portable.ListRunFiles(r.Context(), name, r.PathValue("name"))
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.OK(w, out)
}

// runFileLink is a direct download link for one file (?remote=&key=), good
// for 15 minutes. The file comes straight from the store, not through here.
// rateRun is PUT /v1/portable/jobs/{name}/outcome?remote= {rating, note?}:
// rates a run kept on a remote (its server may be gone); DELETE clears it.
func rateRun(w http.ResponseWriter, r *http.Request) {
	rem := r.URL.Query().Get("remote")
	if rem == "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "remote is required")
		return
	}
	var o *state.Outcome
	if r.Method != http.MethodDelete {
		var b struct {
			Rating string `json:"rating"`
			Note   string `json:"note"`
		}
		if !v1api.Decode(w, r, &b) {
			return
		}
		var err error
		if o, err = state.NewOutcome(b.Rating, b.Note); err != nil {
			v1api.Fail(w, v1api.CodeInvalidRequest, err.Error())
			return
		}
	}
	if err := portable.RateRemote(r.Context(), rem, r.PathValue("name"), o); err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.OK(w, map[string]any{"name": r.PathValue("name"), "outcome": o})
}

func runFileLink(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	if q.Get("remote") == "" || q.Get("key") == "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "remote and key are required")
		return
	}
	out, err := portable.RunFileLink(r.Context(), q.Get("remote"), r.PathValue("name"), q.Get("key"))
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	v1api.OK(w, out)
}

// runFileRaw serves one of a run's files for an <img>: a redirect to the
// bucket's signed link, or the studio's cached copy when the remote has none.
func runFileRaw(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	if q.Get("remote") == "" || q.Get("key") == "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "remote and key are required")
		return
	}
	link, err := portable.RunFileLink(r.Context(), q.Get("remote"), r.PathValue("name"), q.Get("key"))
	if err == nil {
		w.Header().Set("Cache-Control", "private, max-age=600")
		http.Redirect(w, r, link.URL, http.StatusFound)
		return
	}
	p, filename, err2 := portable.RunFilePath(r.Context(), q.Get("remote"), r.PathValue("name"), q.Get("key"))
	if err2 != nil {
		v1api.Respond(w, r, err)
		return
	}
	w.Header().Set("Cache-Control", "private, max-age=3600")
	w.Header().Set("Content-Disposition", mime.FormatMediaType("inline", map[string]string{"filename": filename}))
	http.ServeFile(w, r, p)
}

func viewRun(w http.ResponseWriter, r *http.Request) {
	out, err := portable.ViewRun(r.Context(), r.URL.Query().Get("remote"), r.PathValue("name"))
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.OK(w, out)
}

func runLoss(w http.ResponseWriter, r *http.Request) {
	q, err := lossdb.ParseQuery(r.URL.Query())
	if err != nil {
		v1api.Fail(w, v1api.CodeInvalidRequest, err.Error())
		return
	}
	out, err := portable.RunLoss(r.Context(), r.URL.Query().Get("remote"), r.PathValue("name"), q)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.OK(w, out)
}

// runLog is a window of the log.txt a run synced, by byte offset like
// GET /v1/jobs/{id}/log.
func runLog(w http.ResponseWriter, r *http.Request) {
	p, err := portable.RunLogPath(r.Context(), r.URL.Query().Get("remote"), r.PathValue("name"))
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	if p == "" {
		v1api.OK(w, map[string]any{"offset": 0, "next_offset": 0, "size": 0, "text": ""})
		return
	}
	logwin.Serve(w, r, p)
}

func importJob(w http.ResponseWriter, r *http.Request) {
	var req portable.ImportRequest
	if !v1api.Decode(w, r, &req) {
		return
	}
	job, err := portable.Import(r.Context(), req)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	view, err := jobview.View(r.Context(), job)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	v1api.Created(w, view)
}

func jobOr404(w http.ResponseWriter, r *http.Request) *store.Job {
	j, err := store.GetJob(r.Context(), r.PathValue("id"))
	if err != nil {
		v1api.Internal(w, r, err)
		return nil
	}
	if j == nil {
		v1api.Fail(w, v1api.CodeNotFound, "job not found")
		return nil
	}
	return j
}

func syncError(w http.ResponseWriter, r *http.Request, err error) {
	switch {
	case errors.Is(err, portable.ErrNotSynced):
		v1api.Fail(w, v1api.CodeConflict, "job has no sync_remote in its policy")
	case errors.Is(err, portable.ErrLeaseLost):
		v1api.Fail(w, v1api.CodeConflict, err.Error())
	case errors.Is(err, remote.ErrNotFound):
		v1api.Fail(w, v1api.CodeNotFound, err.Error())
	default:
		v1api.Fail(w, v1api.CodeRemoteFailed, err.Error())
	}
}

func getSync(w http.ResponseWriter, r *http.Request) {
	j := jobOr404(w, r)
	if j == nil {
		return
	}
	st, lease, err := portable.CurrentStatus(r.Context(), j)
	if err != nil && !errors.Is(err, portable.ErrNotSynced) {
		syncError(w, r, err)
		return
	}
	st.Lease = lease
	v1api.OK(w, statusBody(st))
}

func postSync(w http.ResponseWriter, r *http.Request) {
	j := jobOr404(w, r)
	if j == nil {
		return
	}
	st, err := portable.SyncJob(r.Context(), j.ID, portable.ReasonManual)
	if err != nil {
		syncError(w, r, err)
		return
	}
	v1api.OK(w, statusBody(st))
}

func statusBody(st portable.Status) map[string]any {
	var at any
	if st.LastSyncAt != nil {
		at = v1api.Time(*st.LastSyncAt)
	}
	var remoteName any
	if st.Remote != "" {
		remoteName = st.Remote
	}
	return map[string]any{"remote": remoteName, "last_sync_at": at, "last_error": st.LastError, "step": st.Step,
		"lease": leaseBody(st.Lease)}
}

func leaseBody(l *portable.Lease) any {
	if l == nil {
		return nil
	}
	return map[string]any{"node_id": l.NodeID, "node_label": l.NodeLabel,
		"heartbeat_at": v1api.Time(l.HeartbeatAt), "expires_at": v1api.Time(l.ExpiresAt),
		"expired": time.Now().After(l.ExpiresAt)}
}
