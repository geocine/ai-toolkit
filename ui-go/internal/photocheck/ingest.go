package photocheck

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/geocine/aitoolkit/internal/settings"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/store"
)

// FaceJobType is the job_type of a face check.
const FaceJobType = "photo_faces"

// FaceResultFile is what the face job writes in its job folder.
const FaceResultFile = "faces.json"

// LatestFaceJob is the newest photo_faces job for a dataset folder (its
// job_ref), or nil when there is none or the job database is not open.
func LatestFaceJob(ctx context.Context, dir string) (*store.Job, error) {
	if store.DB == nil {
		return nil, nil
	}
	return store.FindFirstJob(ctx, store.JobQuery{
		Where:   `"job_type" = ? AND "job_ref" = ?`,
		Args:    []any{FaceJobType, filepath.Clean(dir)},
		OrderBy: `"created_at" DESC`,
	})
}

// faceJobState maps a job's status onto FacesState.State.
func faceJobState(j *store.Job) string {
	if j == nil {
		return "none"
	}
	switch j.Status {
	case "queued":
		return "queued"
	case "running", "stopping":
		return "running"
	case "completed":
		return "done"
	case "error":
		return "failed"
	case "stopped":
		return "stopped"
	}
	return "none"
}

// ingestFaces reads a finished face job into the cache (section 12.4): when
// the newest photo_faces job for dir has completed and is not the one the
// stored identity came from, its faces.json rows go into photo_faces, its
// matrix and set signature into photo_sets.identity, and the file is
// deleted (job folders travel in bundles). A second call is a no-op, and a
// missing file after an ingest is fine. set is updated in place. It
// returns the job (nil when none).
func ingestFaces(ctx context.Context, dir string, set *state.PhotoSet) (*store.Job, error) {
	job, err := LatestFaceJob(ctx, dir)
	if err != nil || job == nil || job.Status != "completed" {
		return job, err
	}
	if id := storedIdentity(set); id != nil && id.JobID == job.ID {
		return job, nil
	}
	training, err := settings.TrainingFolder(ctx)
	if err != nil {
		return job, err
	}
	file := filepath.Join(training, job.Name, FaceResultFile)
	data, err := os.ReadFile(file)
	if errors.Is(err, fs.ErrNotExist) {
		return job, nil
	}
	if err != nil {
		return job, err
	}
	var res FaceJobResult
	if err := json.Unmarshal(data, &res); err != nil {
		return job, fmt.Errorf("read %s: %w", file, err)
	}
	shas := make([]string, 0, len(res.Items))
	for sha := range res.Items {
		shas = append(shas, sha)
	}
	if listed := jobShas(job.JobConfig); len(listed) > 0 {
		shas = listed
	}
	if err := storeFaces(ctx, set, res, shas, job.ID); err != nil {
		return job, err
	}
	os.Remove(file)
	return job, nil
}

// storeFaces keeps one face check's result for a set: its rows in
// photo_faces, its matrix and the signature of shas (the photos it covered)
// in the set's identity. set is updated in place; the caller holds the
// folder's lock.
func storeFaces(ctx context.Context, set *state.PhotoSet, res FaceJobResult, shas []string, jobID string) error {
	algo := res.Algo
	if algo == 0 {
		algo = FaceAlgo
	}
	rows := make(map[string][]byte, len(res.Items))
	for sha, fd := range res.Items {
		if fd.Algo == 0 {
			fd.Algo = algo
		}
		b, err := json.Marshal(fd)
		if err != nil {
			return err
		}
		rows[sha] = b
	}
	if err := state.PutPhotoFaces(ctx, rows, algo); err != nil {
		return err
	}
	model := res.Model
	if model == "" {
		model = FaceModel
	}
	id := Identity{FaceMatrix: res.Matrix, SetSig: SetSig(shas), Model: model, JobID: jobID, At: state.NowMs()}
	if id.Faces == nil {
		id.Faces = []string{}
	}
	b, err := json.Marshal(id)
	if err != nil {
		return err
	}
	set.Identity = b
	set.UpdatedAt = 0
	return state.PutPhotoSet(ctx, set)
}

// FaceResultView is a dataset's last face check as another server reads it
// (GET /v1/datasets/{name}/photos/faces): the studio API runs the check on a
// GPU server and keeps the result itself. Files maps the photos here to the
// shas the rows and the matrix use, so the reader can re-key them to its
// own copies.
type FaceResultView struct {
	State   string              `json:"state"` // FacesState.State
	JobID   string              `json:"job_id,omitempty"`
	Info    string              `json:"info,omitempty"` // why a failed check failed
	Algo    int                 `json:"algo"`
	Model   string              `json:"model"`
	Items   map[string]FaceData `json:"items"` // by sha256
	Matrix  FaceMatrix          `json:"identity"`
	Checked []string            `json:"checked"` // the shas the check covered
	Files   []FileRef           `json:"files"`   // the photos here and their shas
}

// FaceResult reads a dataset's newest face check in (when it finished since
// the last read) and answers what it found. Before the check finishes the
// view carries only its state.
func FaceResult(ctx context.Context, dir string) (*FaceResultView, error) {
	dir = filepath.Clean(dir)
	unlock := lockDir(dir)
	set, err := loadSet(ctx, dir)
	var job *store.Job
	if err == nil {
		job, err = ingestFaces(ctx, dir, set)
	}
	unlock()
	if err != nil {
		return nil, err
	}
	v := &FaceResultView{State: faceJobState(job), Items: map[string]FaceData{}, Checked: []string{}, Files: []FileRef{}, Algo: FaceAlgo}
	if job != nil {
		v.JobID, v.Info = job.ID, job.Info
	}
	id := storedIdentity(set)
	if v.State != "done" || id == nil || id.JobID != v.JobID {
		return v, nil
	}
	v.Model, v.Matrix = id.Model, id.FaceMatrix
	if v.Checked = jobShas(job.JobConfig); v.Checked == nil {
		v.Checked = []string{}
	}
	if v.Files, _, err = FaceFiles(ctx, dir); err != nil {
		return nil, err
	}
	shas := make([]string, 0, len(v.Files))
	for _, f := range v.Files {
		shas = append(shas, f.SHA256)
	}
	rows, err := state.GetPhotoFaces(ctx, shas, FaceAlgo)
	if err != nil {
		return nil, err
	}
	for sha, b := range rows {
		var fd FaceData
		if json.Unmarshal(b, &fd) == nil {
			v.Items[sha] = fd
		}
	}
	return v, nil
}

// IngestRemoteFaces keeps a face check another server ran on a copy of this
// dataset (FaceResult there): its rows and matrix re-keyed from the copy's
// shas to the photos here, matched by file. A photo the copy changed (a
// converted format, say) has no match and stays unchecked. It answers how
// many photos got a result.
func IngestRemoteFaces(ctx context.Context, dir string, r *FaceResultView, jobID string) (int, error) {
	dir = filepath.Clean(dir)
	here, _, err := FaceFiles(ctx, dir)
	if err != nil {
		return 0, err
	}
	byFile := make(map[string]string, len(here))
	for _, f := range here {
		byFile[f.File] = f.SHA256
	}
	local := map[string]string{} // the copy's sha -> the sha here
	for _, f := range r.Files {
		if sha, ok := byFile[f.File]; ok {
			local[f.SHA256] = sha
		}
	}
	res := FaceJobResult{Algo: r.Algo, Model: r.Model, Items: map[string]FaceData{}, Matrix: FaceMatrix{Cos: r.Matrix.Cos, Faces: make([]string, len(r.Matrix.Faces))}}
	for sha, fd := range r.Items {
		if l, ok := local[sha]; ok {
			res.Items[l] = fd
		}
	}
	// the matrix keeps every face (its cosines are by position); a face of a
	// photo with no match here keeps the copy's sha and matches nothing
	for i, f := range r.Matrix.Faces {
		sha, idx, _ := strings.Cut(f, ":")
		if l, ok := local[sha]; ok {
			f = l + ":" + idx
		}
		res.Matrix.Faces[i] = f
	}
	shas := []string{}
	for _, sha := range r.Checked {
		if l, ok := local[sha]; ok {
			shas = append(shas, l)
		}
	}
	unlock := lockDir(dir)
	defer unlock()
	set, err := loadSet(ctx, dir)
	if err != nil {
		return 0, err
	}
	return len(res.Items), storeFaces(ctx, set, res, shas, jobID)
}

// jobShas are the photo shas a face job's config lists (section 12.2).
func jobShas(cfg string) []string {
	var c struct {
		Config struct {
			Process []struct {
				Files []struct {
					SHA256 string `json:"sha256"`
				} `json:"files"`
			} `json:"process"`
		} `json:"config"`
	}
	if json.Unmarshal([]byte(cfg), &c) != nil {
		return nil
	}
	var out []string
	for _, p := range c.Config.Process {
		for _, f := range p.Files {
			if f.SHA256 != "" {
				out = append(out, f.SHA256)
			}
		}
	}
	return out
}

// storedIdentity decodes the stored identity, nil when none or unreadable.
func storedIdentity(set *state.PhotoSet) *Identity {
	if set == nil || len(set.Identity) == 0 {
		return nil
	}
	var id Identity
	if json.Unmarshal(set.Identity, &id) != nil {
		return nil
	}
	return &id
}

// facesState is the face check's state for the set: the job's state, and
// whether the set changed since the stored check (stale: the current shas'
// signature differs; added: current photos with no face row).
func facesState(job *store.Job, id *Identity, shas []string, faced map[string]bool) FacesState {
	st := FacesState{Available: FacesAvailable, OnGPU: FacesOnGPU, State: faceJobState(job)}
	if job != nil {
		st.JobID = job.ID
	}
	if id == nil {
		return st
	}
	// checked on a GPU server and kept here (IngestRemoteFaces): no job here
	// says so, the stored check does
	if job == nil && st.State == "none" {
		st.State = "done"
	}
	st.Stale = id.SetSig != SetSig(shas)
	for _, s := range shas {
		if !faced[s] {
			st.Added++
		}
	}
	return st
}
