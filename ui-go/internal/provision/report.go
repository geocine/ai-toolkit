package provision

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/netguard"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/tunnel"
)

// A GPU server's report is what it last told this studio API about its runs
// and its when done, read through its tunnel. It is kept after the server
// goes offline (stopped, exited, unreachable), so the studio can still say
// which runs it had, how they ended, where their results went, and why the
// server stopped itself. Read every reportEvery while the tunnel is up.

// Report is Machine.last_report.
type Report struct {
	At        time.Time        `json:"at"`
	Runs      []ReportRun      `json:"runs"`
	Lifecycle *ReportLifecycle `json:"lifecycle"`
}

// ReportRun is one job as the server listed it.
type ReportRun struct {
	ID         string `json:"id"`
	Name       string `json:"name"`
	Type       string `json:"type"`
	State      string `json:"state"`
	Info       string `json:"info"`
	Step       int    `json:"step"`
	TotalSteps *int   `json:"total_steps"`
	// the trainer's speed as it prints it, e.g. "2.85 sec/iter"
	Speed      string  `json:"speed"`
	UpdatedAt  string  `json:"updated_at"`
	SyncRemote *string `json:"sync_remote"`
	// the newest checkpoint file, when there is one
	Checkpoint *string `json:"checkpoint"`
	// the datasets it trains on: their folder names
	Datasets []string `json:"datasets"`
}

// ReportLifecycle is the server's when done, trimmed to what explains an ending.
type ReportLifecycle struct {
	Mode    string         `json:"mode"`
	State   string         `json:"state"`
	Reason  string         `json:"reason"`
	Cause   string         `json:"cause"`
	Action  string         `json:"action"`
	Results []ReportResult `json:"results"`
}

// ReportResult is the results check for one finished job.
type ReportResult struct {
	JobName string `json:"job_name"`
	Safe    bool   `json:"safe"`
	Via     string `json:"via"`
	Detail  string `json:"detail"`
}

const (
	reportEvery = 10 * time.Second
	reportMax   = 8 << 20
	reportKey   = "provision.report."
)

var (
	reportMu    sync.Mutex
	reportBusy  = map[string]bool{}
	reportLast  = map[string]time.Time{}
	reportCache = map[string]*Report{}
	reportHTTP  *http.Client
	reportOnce  sync.Once
)

// reportTick reads, in the background, the report of every machine whose
// tunnel is up and that was not read in the last reportEvery.
func (s *Service) reportTick(ctx context.Context) {
	rows, err := listRows(ctx, true)
	if err != nil {
		return
	}
	now := s.now()
	for _, r := range rows {
		if r.EndedAt != nil || r.Token == "" || r.Simulated != Simulated.Load() || !tunnelUp(r.ID) {
			continue
		}
		reportMu.Lock()
		due := !reportBusy[r.ID] && now.Sub(reportLast[r.ID]) >= reportEvery
		if due {
			reportBusy[r.ID] = true
		}
		reportMu.Unlock()
		if !due {
			continue
		}
		id, token := r.ID, r.Token
		go func() {
			rep, err := fetchReport(ctx, id, token)
			reportMu.Lock()
			reportBusy[id], reportLast[id] = false, s.now()
			reportMu.Unlock()
			if err != nil {
				return // offline between the check and the read: the last report stays
			}
			rep.At = s.now().UTC()
			saveReport(ctx, id, rep)
			copyLogs(ctx, id, token, rep)
		}()
	}
}

// reportBase is where a machine's report is read (its tunnel; tests swap it).
var reportBase = tunnel.URL

var reportClient = func() *http.Client {
	reportOnce.Do(func() { reportHTTP = netguard.NewClient(netguard.Options{Tunnel: true}) })
	return reportHTTP
}

// fetchReport reads GET /v1/jobs and GET /v1/lifecycle through the tunnel.
func fetchReport(ctx context.Context, id, token string) (*Report, error) {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	base := reportBase(id)
	var jobs struct {
		Items []struct {
			ID         string `json:"id"`
			Name       string `json:"name"`
			Type       string `json:"type"`
			State      string `json:"state"`
			Info       string `json:"info"`
			Step       int    `json:"step"`
			TotalSteps *int   `json:"total_steps"`
			Speed      string `json:"speed"`
			UpdatedAt  string `json:"updated_at"`
			Policy     struct {
				SyncRemote *string `json:"sync_remote"`
			} `json:"policy"`
			LatestCheckpoint *struct {
				Name string `json:"name"`
			} `json:"latest_checkpoint"`
			Config struct {
				Config struct {
					Process []struct {
						Datasets []struct {
							FolderPath string `json:"folder_path"`
						} `json:"datasets"`
					} `json:"process"`
				} `json:"config"`
			} `json:"config"`
		} `json:"items"`
	}
	if err := getJSON(ctx, base+"/v1/jobs", token, &jobs); err != nil {
		return nil, err
	}
	rep := &Report{Runs: []ReportRun{}}
	for _, j := range jobs.Items {
		run := ReportRun{ID: j.ID, Name: j.Name, Type: j.Type, State: j.State, Info: Clip(j.Info, 300), Step: j.Step,
			TotalSteps: j.TotalSteps, Speed: j.Speed, UpdatedAt: j.UpdatedAt, SyncRemote: j.Policy.SyncRemote}
		run.Datasets = []string{}
		for _, p := range j.Config.Config.Process {
			for _, d := range p.Datasets {
				if n := folderName(d.FolderPath); n != "" && !slices.Contains(run.Datasets, n) {
					run.Datasets = append(run.Datasets, n)
				}
			}
		}
		if j.LatestCheckpoint != nil && j.LatestCheckpoint.Name != "" {
			n := j.LatestCheckpoint.Name
			run.Checkpoint = &n
		}
		rep.Runs = append(rep.Runs, run)
		if len(rep.Runs) == 50 {
			break
		}
	}
	var lc ReportLifecycle
	if err := getJSON(ctx, base+"/v1/lifecycle", token, &lc); err == nil {
		lc.Reason = Clip(lc.Reason, 500)
		if lc.Results == nil {
			lc.Results = []ReportResult{}
		}
		rep.Lifecycle = &lc
	}
	return rep, nil
}

// folderName is a dataset folder's last part, on either path style.
func folderName(p string) string {
	p = strings.TrimRight(strings.ReplaceAll(p, "\\", "/"), "/")
	if i := strings.LastIndex(p, "/"); i >= 0 {
		p = p[i+1:]
	}
	return p
}

func getJSON(ctx context.Context, url, token string, into any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	res, err := reportClient().Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return fmt.Errorf("%s answered %s", url, res.Status)
	}
	return json.NewDecoder(io.LimitReader(res.Body, reportMax)).Decode(into)
}

func saveReport(ctx context.Context, id string, rep *Report) {
	b, err := json.Marshal(rep)
	if err != nil {
		return
	}
	reportMu.Lock()
	reportCache[id] = rep
	reportMu.Unlock()
	if state.DB == nil {
		return
	}
	if err := state.SetSetting(context.WithoutCancel(ctx), reportKey+id, string(b)); err != nil {
		log.Printf("provision: report %s: %v", id, err)
	}
}

// lastReport is the machine's kept report, or nil.
func lastReport(ctx context.Context, id string) *Report {
	reportMu.Lock()
	rep, ok := reportCache[id]
	reportMu.Unlock()
	if ok {
		return rep
	}
	if state.DB != nil {
		if v, found, err := state.Setting(ctx, reportKey+id); err == nil && found && v != "" {
			var r Report
			if json.Unmarshal([]byte(v), &r) == nil {
				rep = &r
			}
		}
	}
	reportMu.Lock()
	reportCache[id] = rep
	reportMu.Unlock()
	return rep
}

// forgetReport drops a forgotten machine's report.
func forgetReport(ctx context.Context, id string) {
	reportMu.Lock()
	delete(reportCache, id)
	delete(reportLast, id)
	reportMu.Unlock()
	if state.DB != nil {
		deleteSetting(ctx, reportKey+id)
	}
}
