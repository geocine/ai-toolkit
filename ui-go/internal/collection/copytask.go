package collection

import (
	"context"
	"fmt"
	"os"
	"path"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/portable"
	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// CopyTask tracks a background copy of a LoRA (and optional run samples) into
// the collection so the UI can show real percentage progress and the copy
// continues even if the user closes the modal or leaves the page.
type CopyTask struct {
	ID           string    `json:"id"`
	Remote       string    `json:"remote"`
	Name         string    `json:"name"`
	Run          string    `json:"run,omitempty"`
	Key          string    `json:"key"`
	State        string    `json:"state"` // copying, done, failed
	Phase        string    `json:"phase"` // downloading, uploading, samples
	BytesDone    int64     `json:"bytes_done"`
	BytesTotal   int64     `json:"bytes_total"`
	SamplesDone  int       `json:"samples_done"`
	SamplesTotal int       `json:"samples_total"`
	Percent      int       `json:"percent"`
	LoraID       string    `json:"lora_id,omitempty"`
	Error        string    `json:"error,omitempty"`
	StartedAt    time.Time `json:"started_at"`
	UpdatedAt    time.Time `json:"updated_at"`
}

const copyRetain = 15 * time.Minute

var (
	copyMu    sync.Mutex
	copyTasks = map[string]*CopyTask{}
)

// ListCopyTasks returns active and recently finished copy tasks (newest first).
// When remoteName is non-empty, only tasks for that remote (by id or name) are returned.
func ListCopyTasks(ctx context.Context, remoteName string) []CopyTask {
	var matchID, matchName string
	if remoteName != "" {
		if r, err := remote.Get(ctx, remoteName); err == nil && r != nil {
			matchID, matchName = r.ID, r.Name
		} else {
			matchID, matchName = remoteName, remoteName
		}
	}
	now := time.Now().UTC()
	copyMu.Lock()
	defer copyMu.Unlock()
	out := []CopyTask{}
	for id, t := range copyTasks {
		if t.State != "copying" && now.Sub(t.UpdatedAt) > copyRetain {
			delete(copyTasks, id)
			continue
		}
		if remoteName != "" && t.Remote != remoteName && t.Remote != matchID && t.Remote != matchName {
			continue
		}
		out = append(out, *t)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].StartedAt.After(out[j].StartedAt) })
	return out
}

func updateCopyTask(id string, fn func(*CopyTask)) {
	copyMu.Lock()
	if t := copyTasks[id]; t != nil {
		fn(t)
		t.UpdatedAt = time.Now().UTC()
	}
	copyMu.Unlock()
}

type validatedAdd struct {
	client    remote.Client
	remoteID  string
	key       string
	name      string
	src       Source
	size      int64
}

func validateAdd(ctx context.Context, req AddRequest) (*validatedAdd, error) {
	r, c, err := open(ctx, req.Remote)
	if err != nil {
		return nil, err
	}
	key := strings.TrimLeft(req.Key, "/")
	if key == "" {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "key is required")
	}
	if strings.HasPrefix(key, "collection/") {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "that file is already in the collection")
	}
	if !strings.HasSuffix(strings.ToLower(key), ".safetensors") {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "a LoRA is a .safetensors file")
	}
	src := Source{Kind: "key", Key: key}
	var size int64
	if req.Run != "" {
		files, err := portable.ListRunFiles(ctx, req.Remote, req.Run)
		if err != nil {
			return nil, err
		}
		found := false
		for _, f := range files.Files {
			if f.Key == key && (f.Kind == "lora" || f.Kind == "checkpoint") {
				found = true
				size = f.Size
				src = Source{Kind: "run", Run: req.Run, Step: f.Step, Key: key}
			}
		}
		if !found {
			return nil, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("%s is not a LoRA or checkpoint of %s", key, req.Run))
		}
	} else if len(req.Samples) > 0 {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "samples come with a run")
	} else if st, err := c.Stat(ctx, key); err == nil && st != nil {
		size = st.Size
	}
	if len(req.From) > 0 {
		src.Kind, src.From = "merge", req.From
	}
	name, err := cleanName(req.Name, path.Base(key))
	if err != nil {
		return nil, err
	}
	return &validatedAdd{client: c, remoteID: r.ID, key: key, name: name, src: src, size: size}, nil
}

// StartAdd validates req synchronously and copies the LoRA (and optional run
// samples) into the collection in a background goroutine with live progress.
func StartAdd(ctx context.Context, req AddRequest) (*CopyTask, error) {
	v, err := validateAdd(ctx, req)
	if err != nil {
		return nil, err
	}
	now := time.Now().UTC()
	task := &CopyTask{
		ID:           newID("cp_"),
		Remote:       v.remoteID,
		Name:         v.name,
		Run:          req.Run,
		Key:          v.key,
		State:        "copying",
		Phase:        "downloading",
		BytesTotal:   v.size,
		SamplesTotal: len(req.Samples),
		Percent:      0,
		StartedAt:    now,
		UpdatedAt:    now,
	}
	copyMu.Lock()
	copyTasks[task.ID] = task
	snap := *task
	copyMu.Unlock()

	go func() {
		bg := context.Background()
		hasSamples := len(req.Samples) > 0
		dlWeight, ulWeight := 50.0, 48.0
		if hasSamples {
			dlWeight, ulWeight = 42.0, 42.0
		}
		pctOf := func(done, total int64) float64 {
			if total <= 0 {
				return 0
			}
			r := float64(done) / float64(total)
			if r < 0 {
				return 0
			}
			if r > 1 {
				return 1
			}
			return r
		}
		card, err := runAdd(bg, req, v, addHooks{
			onDownload: func(done int64) {
				updateCopyTask(task.ID, func(t *CopyTask) {
					t.Phase = "downloading"
					t.BytesDone = done
					if done > t.BytesTotal {
						t.BytesTotal = done
					}
					t.Percent = int(pctOf(done, t.BytesTotal) * dlWeight)
				})
			},
			onUploadStart: func(total int64) {
				updateCopyTask(task.ID, func(t *CopyTask) {
					t.Phase = "uploading"
					t.BytesDone = 0
					t.BytesTotal = total
					t.Percent = int(dlWeight)
				})
			},
			onUpload: func(done int64) {
				updateCopyTask(task.ID, func(t *CopyTask) {
					t.Phase = "uploading"
					t.BytesDone = done
					t.Percent = int(dlWeight + pctOf(done, t.BytesTotal)*ulWeight)
				})
			},
			onSample: func(done, total int) {
				updateCopyTask(task.ID, func(t *CopyTask) {
					t.Phase = "samples"
					t.SamplesDone = done
					t.SamplesTotal = total
					base := dlWeight + ulWeight
					if total > 0 {
						t.Percent = min(99, int(base+(float64(done)/float64(total))*(99.0-base)))
					}
				})
			},
		})
		if err != nil {
			updateCopyTask(task.ID, func(t *CopyTask) {
				t.State = "failed"
				t.Error = err.Error()
			})
			return
		}
		updateCopyTask(task.ID, func(t *CopyTask) {
			t.State = "done"
			t.Percent = 100
			t.SamplesDone = t.SamplesTotal
			t.LoraID = card.ID
		})
	}()

	return &snap, nil
}

type addHooks struct {
	onDownload    remote.Progress
	onUploadStart func(total int64)
	onUpload      remote.Progress
	onSample      func(done, total int)
}

func runAdd(ctx context.Context, req AddRequest, v *validatedAdd, h addHooks) (*Card, error) {
	local, sum, size, err := pullProgress(ctx, v.client, v.key, h.onDownload)
	if err != nil {
		return nil, remoteFail(err)
	}
	defer os.Remove(local)
	id := newID("lr_")
	card := &Card{
		ID: id, Name: v.name, Description: req.Description, Usage: req.Usage,
		Triggers: cleanTriggers(req.Triggers), Strength: 1, BaseModel: req.BaseModel,
		Source: v.src, Samples: []Sample{}, CreatedAt: time.Now().UTC(),
	}
	if req.Strength != nil {
		card.Strength = *req.Strength
	}
	card.UpdatedAt = card.CreatedAt
	card.File = File{Key: lorasPrefix + id + "/" + modelName, Size: size, SHA256: sum}
	if h.onUploadStart != nil {
		h.onUploadStart(size)
	}
	if _, err := v.client.Put(ctx, card.File.Key, local, h.onUpload); err != nil {
		return nil, remoteFail(err)
	}
	if err := writeJSON(ctx, v.client, cardKey(id), card); err != nil {
		return nil, remoteFail(err)
	}
	if len(req.Samples) > 0 {
		if h.onSample != nil {
			h.onSample(0, len(req.Samples))
		}
		if _, err := addRunSamples(ctx, req.Remote, req.Run, req.Samples, id, h.onSample); err != nil {
			return nil, err
		}
		if card, err = getCard(ctx, v.client, id); err != nil {
			return nil, err
		}
	}
	if req.DeleteSource && req.Run == "" {
		_ = v.client.Delete(ctx, v.key)
	}
	sign(ctx, v.client, card)
	return card, nil
}
