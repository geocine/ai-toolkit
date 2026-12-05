package v1

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"net/http"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/geocine/aitoolkit/internal/jobview"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/store"
	"github.com/geocine/aitoolkit/internal/studioapi"
	"github.com/geocine/aitoolkit/internal/supervisor"
	"github.com/geocine/aitoolkit/internal/templates"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// captionJobs are the dataset folder's caption jobs, newest first (upstream
// links them by job_ref = the folder, like its dataset page does).
func captionJobs(ctx context.Context, dir string) ([]*store.Job, error) {
	return store.FindJobs(ctx, store.JobQuery{Where: `"job_type" = 'caption' AND "job_ref" = ?`, Args: []any{dir},
		OrderBy: `"created_at" DESC`})
}

// latestCaptionJob is the dataset's newest caption job, or nil.
func latestCaptionJob(ctx context.Context, dir string) (*jobview.Job, error) {
	jobs, err := captionJobs(ctx, dir)
	if err != nil || len(jobs) == 0 {
		return nil, err
	}
	return jobview.View(ctx, jobs[0])
}

// captionDataset creates a caption job for the dataset with upstream's
// captioner defaults and queues it: POST /v1/datasets/{name}/caption.
func captionDataset(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	name := r.PathValue("name")
	dir, ok := datasetDir(w, r, name, true)
	if !ok {
		return
	}
	var b struct {
		templates.CaptionRequest
		GpuIDs    *string `json:"gpu_ids"`
		MachineID string  `json:"machine_id"`
		// Files: caption only these photos (paths as datasets.get lists
		// them), replacing their captions; the others are left alone
		Files *[]string `json:"files"`
	}
	if !v1api.Decode(w, r, &b) {
		return
	}
	var only map[string]bool
	if b.Files != nil {
		var err error
		if only, err = chosenFiles(dir, *b.Files); err != nil {
			v1api.Respond(w, r, err)
			return
		}
		if b.MachineID == "" {
			v1api.Fail(w, v1api.CodeInvalidRequest, "captioning chosen photos runs on a GPU server: pass machine_id")
			return
		}
		yes := true
		b.Recaption = &yes
	}
	if b.MachineID != "" {
		remoteCaption(w, r, name, dir, b.MachineID, b.CaptionRequest, b.GpuIDs, only)
		return
	}
	if studioapi.Enabled() {
		v1api.Fail(w, v1api.CodeConflict, "Captioning needs a GPU: pass machine_id, a ready GPU server, to caption there.")
		return
	}
	jobs, err := captionJobs(ctx, dir)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	for _, j := range jobs {
		if busy(j.Status) {
			v1api.Fail(w, v1api.CodeConflict, "already captioning this dataset: job "+j.Name)
			return
		}
	}
	jobName := name + "_caption_" + time.Now().UTC().Format("20060102_150405")
	res, err := templates.RenderCaption(ctx, b.CaptionRequest, dir, jobName)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	raw, err := json.Marshal(res.Config)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	cfg, err := checkConfig(raw)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	gpu := "0"
	if b.GpuIDs != nil && strings.TrimSpace(*b.GpuIDs) != "" {
		gpu = strings.TrimSpace(*b.GpuIDs)
	}
	if runtime.GOOS == "darwin" {
		gpu = "mps"
	}
	max, err := store.MaxQueuePosition(ctx)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	typ := "caption"
	j, err := store.CreateJob(ctx, store.NewJob{Name: jobName, GpuIDs: gpu, JobConfig: cfg,
		QueuePosition: max + 1000, JobType: &typ, JobRef: &dir})
	if errors.Is(err, store.ErrUniqueViolation) {
		v1api.Fail(w, v1api.CodeConflict, "a job named "+jobName+" already exists")
		return
	}
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	// a caption job writes into the dataset: nothing to sync, upload or
	// resume elsewhere. Explicit "" and false, because nil fields take the
	// server's defaults (AITK_SYNC_REMOTE, ...) on the supervisor's next pass.
	none, no := "", false
	if err := state.SetPolicy(ctx, j.ID, state.Policy{AutoResume: &no, AutoUploadRemote: &none, SyncRemote: &none}); err != nil {
		v1api.Internal(w, r, err)
		return
	}
	if err := supervisor.Requeue(ctx, j, "Job queued"); err != nil {
		v1api.Internal(w, r, err)
		return
	}
	if j, err = store.GetJob(ctx, j.ID); err != nil || j == nil {
		v1api.Internal(w, r, errors.Join(err, errors.New("caption job vanished")))
		return
	}
	v, err := jobview.View(ctx, j)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	v1api.JSON(w, http.StatusCreated, struct {
		*jobview.Job
		Warnings []string `json:"warnings"`
	}{v, res.Warnings})
}

// chosenFiles checks files against the dataset's photos: each must be one
// (as datasets.get lists it), and the list must name at least one.
func chosenFiles(dir string, files []string) (map[string]bool, error) {
	if len(files) == 0 {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "files is empty: leave it out to caption the whole dataset")
	}
	media := map[string]bool{}
	if err := walkDataset(dir, func(rel string, _ fs.FileInfo) {
		if isMedia(rel) {
			media[rel] = true
		}
	}); err != nil {
		return nil, err
	}
	only := map[string]bool{}
	for _, f := range files {
		f = strings.ReplaceAll(f, `\`, "/")
		if !media[f] {
			return nil, v1api.Errorf(v1api.CodeInvalidRequest, "files: "+strconv.Quote(f)+" isn't a photo in this dataset")
		}
		only[f] = true
	}
	return only, nil
}
