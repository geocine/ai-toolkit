package v1

import (
	"context"
	"net/http"

	"github.com/geocine/aitoolkit/internal/store"
	"github.com/geocine/aitoolkit/internal/v1api"
)

type queueView struct {
	GpuIDs       string   `json:"gpu_ids"`
	Running      bool     `json:"running"`
	CurrentJobID *string  `json:"current_job_id"`
	Queued       int      `json:"queued"`
	QueuedJobIDs []string `json:"queued_job_ids"`
}

func queueOf(ctx context.Context, q *store.Queue) (queueView, error) {
	v := queueView{GpuIDs: q.GpuIDs, Running: q.IsRunning, QueuedJobIDs: []string{}}
	cur, err := store.FindFirstJob(ctx, store.JobQuery{
		Where: `"gpu_ids" = ? AND "status" IN ('running', 'stopping')`, Args: []any{q.GpuIDs},
	})
	if err != nil {
		return v, err
	}
	if cur != nil {
		v.CurrentJobID = &cur.ID
	}
	queued, err := store.FindJobs(ctx, store.JobQuery{
		Where:   `"gpu_ids" = ? AND "status" = 'queued'`,
		Args:    []any{q.GpuIDs},
		OrderBy: `"queue_position" ASC, "created_at" ASC`,
	})
	v.Queued = len(queued)
	for _, j := range queued {
		v.QueuedJobIDs = append(v.QueuedJobIDs, j.ID)
	}
	return v, err
}

func listQueues(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	qs, err := store.ListQueues(ctx, `"gpu_ids" ASC`)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	items := make([]queueView, 0, len(qs))
	for _, q := range qs {
		v, err := queueOf(ctx, q)
		if err != nil {
			v1api.Internal(w, r, err)
			return
		}
		items = append(items, v)
	}
	v1api.Items(w, items)
}

// queueAction starts (creating it if needed) or stops a GPU queue.
func queueAction(run bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ctx := r.Context()
		gpu := r.PathValue("gpu_ids")
		q, err := store.GetQueueByGPU(ctx, gpu)
		if err != nil {
			v1api.Internal(w, r, err)
			return
		}
		switch {
		case q == nil && !run:
			v1api.Fail(w, v1api.CodeNotFound, "no queue for gpu_ids "+gpu)
			return
		case q == nil:
			if q, err = store.CreateQueue(ctx, gpu, true); err != nil {
				v1api.Internal(w, r, err)
				return
			}
		case q.IsRunning != run:
			if err := store.SetQueueRunning(ctx, q.ID, run); err != nil {
				v1api.Internal(w, r, err)
				return
			}
			q.IsRunning = run
		}
		v, err := queueOf(ctx, q)
		if err != nil {
			v1api.Internal(w, r, err)
			return
		}
		v1api.OK(w, v)
	}
}

// reorderQueue sets queue_position for queued jobs on gpu_ids according to
// job_ids (any queued jobs on gpu_ids not listed stay after them in their
// existing order).
func reorderQueue(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	gpu := r.PathValue("gpu_ids")
	var b struct {
		JobIDs []string `json:"job_ids"`
	}
	if !v1api.Decode(w, r, &b) {
		return
	}
	if len(b.JobIDs) == 0 {
		v1api.Fail(w, v1api.CodeInvalidRequest, "job_ids is required")
		return
	}
	q, err := store.GetQueueByGPU(ctx, gpu)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	if q == nil {
		v1api.Fail(w, v1api.CodeNotFound, "no queue for gpu_ids "+gpu)
		return
	}
	queued, err := store.FindJobs(ctx, store.JobQuery{
		Where:   `"gpu_ids" = ? AND "status" = 'queued'`,
		Args:    []any{gpu},
		OrderBy: `"queue_position" ASC, "created_at" ASC`,
	})
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	byID := make(map[string]*store.Job, len(queued))
	for _, j := range queued {
		byID[j.ID] = j
	}
	seen := make(map[string]bool, len(queued))
	ordered := make([]*store.Job, 0, len(queued))
	for _, id := range b.JobIDs {
		if j, ok := byID[id]; ok && !seen[id] {
			seen[id] = true
			ordered = append(ordered, j)
		}
	}
	for _, j := range queued {
		if !seen[j.ID] {
			ordered = append(ordered, j)
		}
	}
	for i, j := range ordered {
		pos := (i + 1) * 1000
		if j.QueuePosition == pos {
			continue
		}
		if _, err := store.UpdateJob(ctx, j.ID, store.Fields{"queue_position": pos}); err != nil {
			v1api.Internal(w, r, err)
			return
		}
	}
	v, err := queueOf(ctx, q)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	v1api.OK(w, v)
}
