package v1

// A dataset kept on this server (the studio API keeps datasets too, so they
// outlive the GPU servers) with a GPU server lending its trainer:
//
//   - send: copy the dataset onto a GPU server, photos and captions, to train
//     on it there (POST /v1/datasets/{name}/send);
//   - caption there: copy it onto the GPU server under a working name, run the
//     caption job there, and bring the captions back while it runs
//     (POST /v1/datasets/{name}/caption with machine_id).
//
// This server drives both in the background, so a closed browser tab stops
// nothing. A caption written back never replaces one edited here since the
// copy was made. The task is GET /v1/datasets/{name} remote_task.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/jobview"
	"github.com/geocine/aitoolkit/internal/provision"
	"github.com/geocine/aitoolkit/internal/provision/relay"
	"github.com/geocine/aitoolkit/internal/settings"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/templates"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// RemoteTask is a dataset's send or remote caption.
type RemoteTask struct {
	Kind      string    `json:"kind"`       // send | caption | faces
	MachineID string    `json:"machine_id"` // the GPU server
	Machine   string    `json:"machine"`    // its name
	Remote    string    `json:"remote"`     // the dataset's name there
	State     string    `json:"state"`      // copying | captioning | checking | done | failed
	Done      int       `json:"done"`       // files copied
	Total     int       `json:"total"`      // files to copy
	Captioned int       `json:"captioned"`  // captions written back here
	Kept      int       `json:"kept"`       // captions edited here meanwhile, left as they are
	Detail    string    `json:"detail"`
	Error     string    `json:"error"`
	StartedAt time.Time `json:"started_at"`
	UpdatedAt time.Time `json:"updated_at"`
	// what each caption was when copied (file -> text, "" for none): a caption
	// that differs here now was edited meanwhile
	Sent map[string]string `json:"sent,omitempty"`
	// the caption request, kept to say what ran
	Captioner string `json:"captioner,omitempty"`
	// the job on the GPU server and the last lines of its log: what it is
	// doing (downloading the model, loading it, captioning)
	JobID string   `json:"job_id,omitempty"`
	Log   []string `json:"log,omitempty"`
}

const (
	taskCopying    = "copying"
	taskCaptioning = "captioning"
	taskDone       = "done"
	taskFailed     = "failed"
)

var (
	remoteMu      sync.Mutex
	remoteTasks   = map[string]*RemoteTask{} // by dataset name
	remoteRunning = map[string]bool{}
	// remotePoll is how often a remote caption job is read (tests shorten it)
	remotePoll = 5 * time.Second
)

func remoteKey(name string) string { return "dataset.remote." + name }

// loadRemoteTask is the dataset's task: in memory, else as stored.
func loadRemoteTask(ctx context.Context, name string) *RemoteTask {
	remoteMu.Lock()
	t := remoteTasks[name]
	remoteMu.Unlock()
	if t != nil {
		return t
	}
	if state.DB == nil {
		return nil
	}
	v, ok, err := state.Setting(ctx, remoteKey(name))
	if err != nil || !ok || v == "" {
		return nil
	}
	var st RemoteTask
	if json.Unmarshal([]byte(v), &st) != nil {
		return nil
	}
	remoteMu.Lock()
	if remoteTasks[name] == nil {
		remoteTasks[name] = &st
	}
	t = remoteTasks[name]
	remoteMu.Unlock()
	return t
}

// saveRemoteTask keeps t (a copy) for name.
func saveRemoteTask(name string, t *RemoteTask) {
	remoteMu.Lock()
	t.UpdatedAt = time.Now().UTC().Truncate(time.Second)
	b, _ := json.Marshal(t)
	remoteMu.Unlock()
	if state.DB != nil {
		if err := state.SetSetting(context.Background(), remoteKey(name), string(b)); err != nil {
			log.Printf("datasets: %v", err)
		}
	}
}

// remoteTaskView is the task as the API shows it (without the snapshot), and
// resumes a caption that was running when the server restarted.
func remoteTaskView(ctx context.Context, name string) *RemoteTask {
	t := loadRemoteTask(ctx, name)
	if t == nil {
		return nil
	}
	// a copy on a GPU server that was deleted went with it: "N files on X" is
	// no longer true (a failure still shows, it says why)
	if t.State == taskDone {
		if g := machineGone(ctx, t.MachineID); g == "is gone" || g == "was deleted" {
			return nil
		}
	}
	remoteMu.Lock()
	running := remoteRunning[name]
	view := *t
	view.Sent = nil
	remoteMu.Unlock()
	if !running && t.State == taskCaptioning {
		startRemote(name, func(ctx context.Context) error { return followCaption(ctx, name, t) })
	} else if !running && t.State == taskChecking {
		startRemote(name, func(ctx context.Context) error { return followFaces(ctx, name, t) })
	} else if !running && t.State == taskCopying {
		update(name, t, func() { t.State, t.Error = taskFailed, "stopped when this server restarted; start it again" })
		view.State, view.Error = t.State, t.Error
	}
	return &view
}

// update changes t under the lock and keeps it.
func update(name string, t *RemoteTask, fn func()) {
	remoteMu.Lock()
	fn()
	remoteMu.Unlock()
	saveRemoteTask(name, t)
}

// startRemote runs fn for name in the background, one at a time per dataset.
func startRemote(name string, fn func(context.Context) error) bool {
	remoteMu.Lock()
	if remoteRunning[name] {
		remoteMu.Unlock()
		return false
	}
	remoteRunning[name] = true
	remoteMu.Unlock()
	go func() {
		defer func() {
			remoteMu.Lock()
			delete(remoteRunning, name)
			remoteMu.Unlock()
		}()
		t := loadRemoteTask(context.Background(), name)
		if err := fn(context.Background()); err != nil && t != nil {
			log.Printf("datasets: %s on %s: %v", t.Kind, name, err)
			update(name, t, func() { t.State, t.Error = taskFailed, err.Error() })
		}
	}()
	return true
}

func remoteBusy(name string) bool {
	remoteMu.Lock()
	defer remoteMu.Unlock()
	return remoteRunning[name]
}

// relayTarget finds a ready GPU server (tests replace it).
var relayTarget = func(ctx context.Context, id string) (provision.RelayTarget, error) {
	return provision.Default.RelayTarget(ctx, id)
}

// machineTarget resolves a ready GPU server and its name.
func machineTarget(ctx context.Context, id string) (provision.RelayTarget, string, error) {
	if strings.TrimSpace(id) == "" {
		return provision.RelayTarget{}, "", v1api.Errorf(v1api.CodeInvalidRequest, "machine_id is required: the GPU server to use")
	}
	t, err := relayTarget(ctx, id)
	if err != nil {
		return t, "", err
	}
	name := id
	if provision.Default != nil {
		if m, err := provision.Default.Get(ctx, id, false); err == nil && m.Name != "" {
			name = m.Name
		}
	}
	return t, name, nil
}

// sendDataset copies the dataset onto a GPU server: POST /v1/datasets/{name}/send
// {machine_id, as?, replace?}. 202 with the task.
func sendDataset(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")
	dir, ok := datasetDir(w, r, name, true)
	if !ok {
		return
	}
	var b struct {
		MachineID string `json:"machine_id"`
		As        string `json:"as"`
		Replace   bool   `json:"replace"`
	}
	if !v1api.Decode(w, r, &b) {
		return
	}
	as := strings.TrimSpace(b.As)
	if as == "" {
		as = name
	}
	if err := validDatasetName(as); err != nil {
		v1api.Fail(w, v1api.CodeInvalidRequest, err.Error())
		return
	}
	target, machine, err := machineTarget(r.Context(), b.MachineID)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	if remoteBusy(name) {
		v1api.Fail(w, v1api.CodeConflict, "this dataset is already being sent, captioned or checked")
		return
	}
	t := &RemoteTask{Kind: "send", MachineID: b.MachineID, Machine: machine, Remote: as, State: taskCopying,
		StartedAt: time.Now().UTC().Truncate(time.Second)}
	remoteMu.Lock()
	remoteTasks[name] = t
	remoteMu.Unlock()
	saveRemoteTask(name, t)
	replace := b.Replace
	startRemote(name, func(ctx context.Context) error {
		if err := copyDataset(ctx, name, dir, target, t, replace, nil); err != nil {
			return err
		}
		update(name, t, func() {
			t.State, t.Detail = taskDone, fmt.Sprintf("%d files on %s as %s", t.Total, t.Machine, t.Remote)
		})
		return nil
	})
	v1api.JSON(w, http.StatusAccepted, remoteTaskView(r.Context(), name))
}

// remoteCaption starts a caption on a GPU server for a dataset kept here.
func remoteCaption(w http.ResponseWriter, r *http.Request, name, dir, machineID string, req templates.CaptionRequest, gpu *string, only map[string]bool) {
	target, machine, err := machineTarget(r.Context(), machineID)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	if remoteBusy(name) {
		v1api.Fail(w, v1api.CodeConflict, "this dataset is already being sent, captioned or checked")
		return
	}
	t := &RemoteTask{Kind: "caption", MachineID: machineID, Machine: machine, Remote: name + "-captioning", State: taskCopying,
		StartedAt: time.Now().UTC().Truncate(time.Second), Captioner: req.Captioner}
	remoteMu.Lock()
	remoteTasks[name] = t
	remoteMu.Unlock()
	saveRemoteTask(name, t)
	startRemote(name, func(ctx context.Context) error {
		if err := copyDataset(ctx, name, dir, target, t, true, only); err != nil {
			return err
		}
		body := map[string]any{}
		raw, _ := json.Marshal(req)
		json.Unmarshal(raw, &body)
		if gpu != nil {
			body["gpu_ids"] = *gpu
		}
		if err := relay.CallJSON(ctx, target, http.MethodPost, "/v1/datasets/"+url.PathEscape(t.Remote)+"/caption", body, nil); err != nil {
			return fmt.Errorf("starting the caption job on %s: %w", t.Machine, err)
		}
		update(name, t, func() { t.State, t.Detail = taskCaptioning, "captioning on "+t.Machine })
		return followCaption(ctx, name, t)
	})
	v1api.JSON(w, http.StatusAccepted, remoteTaskView(r.Context(), name))
}

// copyDataset puts every photo and caption of dir onto the GPU server as
// t.Remote (replacing a dataset of that name when replace). With only, just
// those photos go, without their captions (they are captioned afresh).
func copyDataset(ctx context.Context, name, dir string, target provision.RelayTarget, t *RemoteTask, replace bool, only map[string]bool) error {
	var files []string
	sent := map[string]string{}
	if err := walkDataset(dir, func(rel string, info fs.FileInfo) {
		if isMedia(rel) && (only == nil || only[rel]) {
			files = append(files, rel)
			cap := ""
			if b, err := os.ReadFile(captionPath(filepath.Join(dir, filepath.FromSlash(rel)))); err == nil {
				cap = string(b)
				if only == nil {
					files = append(files, strings.TrimSuffix(rel, path.Ext(rel))+".txt")
				}
			}
			sent[rel] = cap
		}
	}); err != nil {
		return err
	}
	if len(sent) == 0 {
		return errors.New("the dataset has no photos")
	}
	update(name, t, func() { t.Total, t.Done, t.Sent = len(files), 0, sent })
	ds := "/v1/datasets/" + url.PathEscape(t.Remote)
	var have struct{}
	if err := relay.Call(ctx, target, http.MethodGet, ds+"?limit=1", nil, "", &have); err == nil {
		if !replace {
			return fmt.Errorf("%s already has a dataset named %s; send it under another name or replace it", t.Machine, t.Remote)
		}
		if err := relay.Call(ctx, target, http.MethodDelete, ds, nil, "", nil); err != nil {
			return fmt.Errorf("replacing %s on %s: %w", t.Remote, t.Machine, err)
		}
	}
	if err := relay.CallJSON(ctx, target, http.MethodPost, "/v1/datasets", map[string]string{"name": t.Remote}, nil); err != nil {
		return fmt.Errorf("creating %s on %s: %w", t.Remote, t.Machine, err)
	}
	for i, rel := range files {
		f, err := os.Open(filepath.Join(dir, filepath.FromSlash(rel)))
		if err != nil {
			return err
		}
		segs := strings.Split(rel, "/")
		for k, s := range segs {
			segs[k] = url.PathEscape(s)
		}
		err = relay.Call(ctx, target, http.MethodPut, ds+"/files/"+strings.Join(segs, "/"), f, "application/octet-stream", nil)
		f.Close()
		if err != nil {
			return fmt.Errorf("copying %s to %s: %w", rel, t.Machine, err)
		}
		if i%5 == 4 || i == len(files)-1 {
			update(name, t, func() { t.Done = i + 1; t.Detail = fmt.Sprintf("copying to %s", t.Machine) })
		}
	}
	return nil
}

// followCaption reads the remote caption job until it ends, writing captions
// back as they appear, then removes the working copy there.
func followCaption(ctx context.Context, name string, t *RemoteTask) error {
	target, err := relayTarget(ctx, t.MachineID)
	if err != nil {
		return fmt.Errorf("%s is gone or not ready: the captions written so far are kept", t.Machine)
	}
	root, err := settings.DatasetsRoot(ctx)
	if err != nil {
		return err
	}
	dir := filepath.Join(root, name)
	ds := "/v1/datasets/" + url.PathEscape(t.Remote)
	misses := 0
	for {
		var d struct {
			Items []struct {
				File    string  `json:"file"`
				Caption *string `json:"caption"`
			} `json:"items"`
			CaptionJob *jobview.Job `json:"caption_job"`
		}
		if why := machineGone(ctx, t.MachineID); why != "" {
			return fmt.Errorf("%s %s: the captions written so far are kept. Caption again on another GPU server to do the rest", t.Machine, why)
		}
		if err := relay.Call(ctx, target, http.MethodGet, ds+"?limit=5000", nil, "", &d); err != nil {
			if misses++; misses >= unreachableMisses() {
				return fmt.Errorf("lost %s while captioning (it hasn't answered for %s; rented GPU servers sometimes drop off): the captions written so far are kept. Caption again on a GPU server that answers to do the rest", t.Machine, unreachableFor)
			}
			update(name, t, func() { t.Detail = fmt.Sprintf("can't reach %s: waiting for it to come back", t.Machine) })
		} else {
			misses = 0
			wrote, kept := 0, 0
			for _, it := range d.Items {
				if it.Caption == nil {
					continue
				}
				was, ok := t.Sent[it.File]
				if !ok || *it.Caption == was {
					continue
				}
				local := filepath.Join(dir, filepath.FromSlash(it.File))
				now := ""
				if b, err := os.ReadFile(captionPath(local)); err == nil {
					now = string(b)
				}
				if now == *it.Caption {
					continue
				}
				if now != was { // edited here since the copy: the user's wins
					kept++
					continue
				}
				if _, err := os.Stat(local); err != nil {
					continue // removed here meanwhile
				}
				if err := writeAtomic(captionPath(local), strings.NewReader(*it.Caption)); err != nil {
					return err
				}
				wrote++
			}
			j := d.CaptionJob
			var lines []string
			if j != nil {
				lines = jobLogTail(ctx, target, j.ID)
			}
			update(name, t, func() {
				t.Captioned, t.Kept = t.Captioned+wrote, kept
				if j != nil {
					t.JobID = j.ID
					if lines != nil {
						t.Log = lines
					}
					total := len(t.Sent)
					if j.TotalSteps != nil {
						total = *j.TotalSteps
					}
					switch {
					case j.Status == "queued":
						t.Detail = fmt.Sprintf("waiting on %s: its GPU is busy with another job", t.Machine)
					case j.Step == 0 && strings.TrimSpace(j.Info) != "":
						t.Detail = fmt.Sprintf("captioning on %s: %s", t.Machine, strings.TrimSpace(j.Info))
					case j.Step == 0:
						t.Detail = fmt.Sprintf("captioning on %s: loading the model (the first time, it downloads it)", t.Machine)
					default:
						t.Detail = fmt.Sprintf("captioning on %s: %d of %d", t.Machine, j.Step, total)
					}
				}
			})
			if wrote > 0 {
				changed(ctx, name)
			}
			if j != nil && !busy(j.Status) {
				// a last read already happened above; remove the working copy
				if err := relay.Call(ctx, target, http.MethodDelete, ds, nil, "", nil); err != nil {
					log.Printf("datasets: removing %s on %s: %v", t.Remote, t.Machine, err)
				}
				update(name, t, func() {
					if j.Status == "completed" {
						t.State, t.Detail = taskDone, fmt.Sprintf("captioned on %s", t.Machine)
					} else {
						why := strings.TrimSpace(j.Info)
						if why == "" && len(t.Log) > 0 {
							why = t.Log[len(t.Log)-1]
						}
						t.State, t.Error = taskFailed, strings.TrimSpace("the caption job on "+t.Machine+" ended "+j.Status+": "+why)
					}
				})
				return nil
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(remotePoll):
		}
	}
}

// machineGone says why a GPU server can no longer run a remote task (it was
// stopped, terminated or failed), or "" while it may.
var machineGone = func(ctx context.Context, id string) string {
	if provision.Default == nil {
		return ""
	}
	m, err := provision.Default.Get(ctx, id, false)
	if err != nil {
		return "is gone"
	}
	switch m.Status {
	case provision.StatusStopping, provision.StatusStopped:
		return "was stopped"
	case provision.StatusTerminating, provision.StatusTerminated:
		return "was deleted"
	case provision.StatusFailed:
		return "failed"
	}
	if m.EndedAt != nil {
		return "was deleted"
	}
	return ""
}

// unreachableFor is how long a GPU server may not answer before its remote
// task is given up: rented servers drop off for a while (their host loses
// its link, the container restarts) and often come back.
const unreachableFor = 5 * time.Minute

func unreachableMisses() int { return max(12, int(unreachableFor/remotePoll)) }

// logTailLines is how many log lines a remote task keeps.
const logTailLines = 40

var ansiCodes = regexp.MustCompile(`\x1b\[[0-9;?]*[A-Za-z]`)

// jobLogTail is the end of a job's log on a GPU server, as lines (nil when
// it can't be read): progress bars redrawn with \r keep their last state.
func jobLogTail(ctx context.Context, target provision.RelayTarget, jobID string) []string {
	var c struct {
		Offset int64  `json:"offset"`
		Text   string `json:"text"`
	}
	if err := relay.Call(ctx, target, http.MethodGet, "/v1/jobs/"+url.PathEscape(jobID)+"/log?offset=-16384", nil, "", &c); err != nil {
		return nil
	}
	return tailLines(c.Text, c.Offset > 0, logTailLines)
}

// tailLines splits a log's end into its last n lines; cut drops the first
// line, which the window may have started in the middle of.
func tailLines(text string, cut bool, n int) []string {
	text = ansiCodes.ReplaceAllString(text, "")
	parts := strings.Split(text, "\n")
	if cut && len(parts) > 0 {
		parts = parts[1:]
	}
	out := []string{}
	for _, l := range parts {
		l = strings.TrimRight(l, "\r")
		if i := strings.LastIndex(l, "\r"); i >= 0 {
			l = l[i+1:]
		}
		if l = strings.TrimRight(l, " \t"); strings.TrimSpace(l) != "" {
			out = append(out, l)
		}
	}
	if len(out) > n {
		out = out[len(out)-n:]
	}
	return out
}
