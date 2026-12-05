package v1

// The face check on a GPU server, for a dataset kept here (the studio API has
// no Python to run it): copy the dataset onto the GPU server under a working
// name, run the check there, read its result back (GET .../photos/faces
// there), keep it here re-keyed to these photos, and remove the copy. Like
// the remote caption, this server drives it, so a closed tab stops nothing;
// the task is the dataset's remote_task (kind faces).

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"path/filepath"
	"strings"
	"time"

	"github.com/geocine/aitoolkit/internal/photocheck"
	"github.com/geocine/aitoolkit/internal/provision/relay"
	"github.com/geocine/aitoolkit/internal/settings"
	"github.com/geocine/aitoolkit/internal/v1api"
)

const taskChecking = "checking"

// faceResult is GET /v1/datasets/{name}/photos/faces: the newest face check
// and, once it is done, what it found (photocheck.FaceResultView).
func faceResult(w http.ResponseWriter, r *http.Request) {
	dir, ok := datasetDir(w, r, r.PathValue("name"), true)
	if !ok {
		return
	}
	v, err := photocheck.FaceResult(r.Context(), dir)
	if err != nil {
		photoFail(w, r, err)
		return
	}
	v1api.OK(w, v)
}

// remoteFaces starts a face check on a GPU server: 202 with the task.
func remoteFaces(w http.ResponseWriter, r *http.Request, name, dir, machineID string, text bool) {
	target, machine, err := machineTarget(r.Context(), machineID)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	if remoteBusy(name) {
		v1api.Fail(w, v1api.CodeConflict, "this dataset is already being sent, captioned or checked")
		return
	}
	t := &RemoteTask{Kind: "faces", MachineID: machineID, Machine: machine, Remote: name + "-faces", State: taskCopying,
		StartedAt: time.Now().UTC().Truncate(time.Second)}
	remoteMu.Lock()
	remoteTasks[name] = t
	remoteMu.Unlock()
	saveRemoteTask(name, t)
	startRemote(name, func(ctx context.Context) error {
		if err := copyDataset(ctx, name, dir, target, t, true, nil); err != nil {
			return err
		}
		path := "/v1/datasets/" + url.PathEscape(t.Remote) + "/photos/faces"
		if err := relay.CallJSON(ctx, target, http.MethodPost, path, map[string]bool{"text": text}, nil); err != nil {
			return fmt.Errorf("starting the face check on %s: %w", t.Machine, err)
		}
		update(name, t, func() { t.State, t.Detail = taskChecking, "checking faces on "+t.Machine })
		return followFaces(ctx, name, t)
	})
	v1api.JSON(w, http.StatusAccepted, remoteTaskView(r.Context(), name))
}

// followFaces reads the face check on the GPU server until it ends, keeps its
// result here, then removes the working copy there.
func followFaces(ctx context.Context, name string, t *RemoteTask) error {
	target, err := relayTarget(ctx, t.MachineID)
	if err != nil {
		return fmt.Errorf("%s is gone or not ready: check faces again on another GPU server", t.Machine)
	}
	root, err := settings.DatasetsRoot(ctx)
	if err != nil {
		return err
	}
	dir := filepath.Join(root, name)
	ds := "/v1/datasets/" + url.PathEscape(t.Remote)
	cleanup := func() {
		if err := relay.Call(ctx, target, http.MethodDelete, ds, nil, "", nil); err != nil {
			log.Printf("datasets: removing %s on %s: %v", t.Remote, t.Machine, err)
		}
	}
	misses := 0
	for {
		if why := machineGone(ctx, t.MachineID); why != "" {
			return fmt.Errorf("%s %s: check faces again on another GPU server", t.Machine, why)
		}
		var v photocheck.FaceResultView
		err := relay.Call(ctx, target, http.MethodGet, ds+"/photos/faces", nil, "", &v)
		var ce *relay.CallError
		switch {
		case errors.As(err, &ce) && (ce.Status == http.StatusNotFound || ce.Status == http.StatusMethodNotAllowed):
			// the route is missing (the copy was made a moment ago): a GPU
			// server from before this release
			cleanup()
			return fmt.Errorf("%s runs an older release that cannot hand back a face check: start a new GPU server", t.Machine)
		case err != nil:
			if misses++; misses >= unreachableMisses() {
				return fmt.Errorf("lost %s while checking faces (it hasn't answered for %s; rented GPU servers sometimes drop off): check faces again on a GPU server that answers", t.Machine, unreachableFor)
			}
			update(name, t, func() { t.Detail = fmt.Sprintf("can't reach %s: waiting for it to come back", t.Machine) })
		case v.State == "done":
			n, err := photocheck.IngestRemoteFaces(ctx, dir, &v, v.JobID)
			cleanup()
			if err != nil {
				return fmt.Errorf("keeping the face check from %s: %w", t.Machine, err)
			}
			update(name, t, func() { t.State, t.Detail = taskDone, fmt.Sprintf("checked %d photos on %s", n, t.Machine) })
			changed(ctx, name)
			return nil
		case v.State == "failed" || v.State == "stopped":
			cleanup()
			update(name, t, func() {
				t.State, t.Error = taskFailed, strings.TrimSpace("the face check on "+t.Machine+" ended "+v.State+": "+v.Info)
			})
			return nil
		default:
			misses = 0
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(remotePoll):
		}
	}
}

// withRemoteFaces puts a face check running (or last run) on a GPU server for
// this dataset into the review's faces, when no check ran here.
func withRemoteFaces(ctx context.Context, name string, faces *photocheck.FacesState) {
	if faces.JobID != "" && faces.Available {
		return
	}
	t := remoteTaskView(ctx, name)
	if t == nil || t.Kind != "faces" {
		return
	}
	faces.Machine, faces.Detail, faces.Error = t.Machine, t.Detail, t.Error
	switch t.State {
	case taskCopying:
		faces.State = "queued"
	case taskChecking:
		faces.State = "running"
	case taskFailed:
		faces.State = "failed"
	case taskDone:
		faces.State = "done"
	}
}
