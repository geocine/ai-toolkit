package provision

import (
	"context"
	"encoding/json"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"sync"

	"github.com/geocine/aitoolkit/internal/state"
)

// Kept logs: the studio API copies each GPU server's own log (GET
// /v1/server/log) and every run's log (GET /v1/jobs/{id}/log) as they grow,
// on the same 10 s read as the report, into <data dir>/machine-logs/<machine
// id>/. They stay after the server stops, crashes or is terminated, and go
// only when the machine is forgotten.

// keptMax is how much of one log is kept; past it the copy stops, marked.
var keptMax int64 = 256 << 20

// keptChunk is one read; keptReads bounds the reads per log per pass, so a
// long log catches up over a few passes instead of one long one.
const (
	keptChunk = 1 << 20
	keptReads = 16
)

// KeptLog is one kept log: the server's ("server") or a run's (its job id).
type KeptLog struct {
	ID    string `json:"id"`
	Name  string `json:"name"`
	State string `json:"state,omitempty"`
	Size  int64  `json:"size"`
	// the copy stopped at keptMax
	Full bool `json:"full"`
}

// KeptLogs lists what is kept for a machine, the server's own log first.
type KeptLogs struct {
	Items []KeptLog `json:"items"`
}

type keptRec struct {
	Name   string `json:"name"`
	State  string `json:"state,omitempty"`
	Offset int64  `json:"offset"` // the next byte to read on the server
	Size   int64  `json:"size"`   // the server's size at the last read
	Kept   int64  `json:"kept"`   // bytes in the copy
	Full   bool   `json:"full"`
	// read once more after the run ended: nothing more will come
	Ended bool `json:"ended"`
}

type keptIndex struct {
	Server *keptRec            `json:"server"`
	Runs   map[string]*keptRec `json:"runs"`
}

var keptMu sync.Map // machine id -> *sync.Mutex

func keptLock(id string) func() {
	v, _ := keptMu.LoadOrStore(id, &sync.Mutex{})
	m := v.(*sync.Mutex)
	m.Lock()
	return m.Unlock
}

// keptRoot is where kept logs live: beside the database.
var keptRoot = func() string {
	if state.DB == nil {
		return ""
	}
	return filepath.Join(filepath.Dir(state.Path()), "machine-logs")
}

func keptDir(id string) string {
	root := keptRoot()
	if root == "" || id == "" || filepath.Base(id) != id {
		return ""
	}
	return filepath.Join(root, id)
}

func readIndex(dir string) *keptIndex {
	idx := &keptIndex{Runs: map[string]*keptRec{}}
	if b, err := os.ReadFile(filepath.Join(dir, "index.json")); err == nil {
		json.Unmarshal(b, idx)
	}
	if idx.Runs == nil {
		idx.Runs = map[string]*keptRec{}
	}
	return idx
}

func writeIndex(dir string, idx *keptIndex) {
	b, err := json.Marshal(idx)
	if err != nil {
		return
	}
	tmp := filepath.Join(dir, "index.json.tmp")
	if os.WriteFile(tmp, b, 0o600) == nil {
		os.Rename(tmp, filepath.Join(dir, "index.json"))
	}
}

// runFile is a run's kept log; the id is the server's job id (checked).
func runFile(dir, jobID string) string {
	if jobID == "" || filepath.Base(jobID) != jobID {
		return ""
	}
	return filepath.Join(dir, "runs", jobID+".log")
}

// copyLogs brings the machine's kept logs up to date with what it has now.
func copyLogs(ctx context.Context, id, token string, rep *Report) {
	dir := keptDir(id)
	if dir == "" {
		return
	}
	unlock := keptLock(id)
	defer unlock()
	if os.MkdirAll(filepath.Join(dir, "runs"), 0o700) != nil {
		return
	}
	idx := readIndex(dir)
	base := reportBase(id)
	if idx.Server == nil {
		idx.Server = &keptRec{Name: "Server"}
	}
	pull(ctx, base+"/v1/server/log", token, filepath.Join(dir, "server.log"), idx.Server)
	for _, run := range rep.Runs {
		f := runFile(dir, run.ID)
		if f == "" {
			continue
		}
		rec := idx.Runs[run.ID]
		if rec == nil {
			rec = &keptRec{}
			idx.Runs[run.ID] = rec
		}
		rec.Name, rec.State = run.Name, run.State
		active := run.State == "running" || run.State == "queued" || run.State == "stopping"
		if !active && rec.Ended && rec.Offset >= rec.Size {
			continue // ended, and read to the end after that
		}
		pull(ctx, base+"/v1/jobs/"+url.PathEscape(run.ID)+"/log", token, f, rec)
		rec.Ended = !active
	}
	writeIndex(dir, idx)
}

// pull appends what the server has past rec.Offset to file.
func pull(ctx context.Context, logURL, token, file string, rec *keptRec) {
	if rec.Full {
		return
	}
	for range keptReads {
		var c struct {
			Offset     int64  `json:"offset"`
			NextOffset int64  `json:"next_offset"`
			Size       int64  `json:"size"`
			Text       string `json:"text"`
		}
		u := logURL + "?offset=" + strconv.FormatInt(rec.Offset, 10) + "&limit=" + strconv.Itoa(keptChunk)
		if err := getJSON(ctx, u, token, &c); err != nil {
			return
		}
		text := c.Text
		if c.Size < rec.Offset {
			// the log started over (a new disk, or the server's log rotated)
			if !appendKept(file, "\n--- the log started over here ---\n", rec) {
				return
			}
			rec.Offset = 0
			continue
		}
		if text != "" {
			if rec.Kept+int64(len(text)) > keptMax {
				text, rec.Full = "\n--- kept copy stops here: it reached its size limit ---\n", true
			}
			if !appendKept(file, text, rec) {
				return
			}
		}
		rec.Offset, rec.Size = c.NextOffset, c.Size
		if rec.Full || c.Text == "" || rec.Offset >= c.Size {
			return
		}
	}
}

func appendKept(file, text string, rec *keptRec) bool {
	f, err := os.OpenFile(file, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return false
	}
	n, _ := f.WriteString(text)
	f.Close()
	rec.Kept += int64(n)
	return true
}

// KeptLogs lists the machine's kept logs: the server's own log, then the
// runs, newest name first.
func (s *Service) KeptLogs(ctx context.Context, idOrName string) (KeptLogs, error) {
	r, err := s.row(ctx, idOrName)
	if err != nil {
		return KeptLogs{}, err
	}
	id := r.ID
	out := KeptLogs{Items: []KeptLog{}}
	dir := keptDir(id)
	if dir == "" {
		return out, nil
	}
	unlock := keptLock(id)
	idx := readIndex(dir)
	unlock()
	if idx.Server != nil && idx.Server.Kept > 0 {
		out.Items = append(out.Items, KeptLog{ID: "server", Name: "Server", Size: idx.Server.Kept, Full: idx.Server.Full})
	}
	var runs []KeptLog
	for jid, r := range idx.Runs {
		if r.Kept > 0 {
			runs = append(runs, KeptLog{ID: jid, Name: r.Name, State: r.State, Size: r.Kept, Full: r.Full})
		}
	}
	sort.Slice(runs, func(i, j int) bool { return runs[i].Name < runs[j].Name })
	out.Items = append(out.Items, runs...)
	return out, nil
}

// KeptLogPath is the file of one kept log ("server" or a run's job id), for
// a window read; "" when there is none.
func (s *Service) KeptLogPath(ctx context.Context, idOrName, log string) (string, error) {
	r, err := s.row(ctx, idOrName)
	if err != nil {
		return "", err
	}
	dir := keptDir(r.ID)
	if dir == "" {
		return "", nil
	}
	if log == "server" {
		return filepath.Join(dir, "server.log"), nil
	}
	return runFile(dir, log), nil
}

// forgetKeptLogs removes a forgotten machine's kept logs.
func forgetKeptLogs(id string) {
	if dir := keptDir(id); dir != "" {
		unlock := keptLock(id)
		os.RemoveAll(dir)
		unlock()
	}
}
