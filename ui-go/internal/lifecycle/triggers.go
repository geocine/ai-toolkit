package lifecycle

// Triggers besides "the runs are done" (AITK_WHEN_DONE_ON):
//
//   - a time limit (AITK_WHEN_DONE_LIMIT): a fixed deadline that acts
//     whatever is running, warned limitWarn ahead. A destroy turns into a
//     stop when a run is still going or results are only on the server, so
//     nothing is lost;
//   - an idle server (AITK_WHEN_DONE_IDLE): no run, no transfer, no new log
//     output from a Generate engine (one loading or downloading its model
//     prints; one in use prints per image) and every GPU under
//     AITK_WHEN_DONE_IDLE_GPU percent for that long, then the usual
//     countdown and results check;
//   - a stalled run (AITK_WHEN_DONE_STALL): a running job with no new step
//     and no new log output for that long is reported once (StallEvent,
//     which notify sends), and stopped too with AITK_WHEN_DONE_STALL_STOP.
//     The log counts so a model download or start-up that still prints is
//     not taken for a hang; one that went silent is.

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/geocine/aitoolkit/internal/events"
	"github.com/geocine/aitoolkit/internal/settings"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/store"
	"github.com/geocine/aitoolkit/internal/sysstats"
)

// Causes: what armed the countdown (Status.Cause).
const (
	CauseDone  = "done"
	CauseLimit = "limit"
	CauseIdle  = "idle"
	CauseNow   = "now"
)

// StallEvent is emitted once per stalled run; its data is a Stall.
const StallEvent = "lifecycle.stalled"

// Stall describes a run with no new step and no log output.
type Stall struct {
	JobID    string `json:"job_id"`
	JobName  string `json:"job_name"`
	Step     int    `json:"step"`
	Starting bool   `json:"starting"` // no step yet: stuck downloading or starting up
	Minutes  int    `json:"minutes"`
	Stopping bool   `json:"stopping"`
}

// StopJob stops a run. handlers/v1, which owns the trainer process, sets it.
var StopJob func(ctx context.Context, id string) error

var (
	// limitWarn is how long before the time limit the countdown starts.
	limitWarn = 10 * time.Minute
	// gpuEvery spaces the GPU utilisation reads of the idle trigger.
	gpuEvery = 30 * time.Second
)

// DefaultIdleGPU is AITK_WHEN_DONE_IDLE_GPU's default, in percent.
const DefaultIdleGPU = 5

const limitKey = "lifecycle.limit_at"

// limitRecord keeps the limit's deadline across restarts, with the hours it
// was computed from: a different limit starts over from now.
type limitRecord struct {
	H  float64   `json:"h"`
	At time.Time `json:"at"`
}

type stallTrack struct {
	step  int
	log   int64 // log.txt size (-1: none yet)
	since time.Time
	told  bool
}

func hours(h float64) time.Duration { return time.Duration(h * float64(time.Hour)) }

// fmtHours: "10 h", "1.5 h", "45 min".
func fmtHours(h float64) string {
	if h < 1 {
		return strconv.Itoa(int(math.Round(h*60))) + " min"
	}
	return strconv.FormatFloat(h, 'f', -1, 64) + " h"
}

// parseMinutes reads a duration ("30m", "2h") or a bare number of minutes.
func parseMinutes(key, v string) (int, bool) {
	if d, err := time.ParseDuration(v); err == nil && d >= 0 {
		return int(d.Minutes()), true
	}
	if n, err := strconv.Atoi(v); err == nil && n >= 0 {
		return n, true
	}
	log.Printf("lifecycle: %s %q is not a duration (e.g. 30m)", key, v)
	return 0, false
}

// parseHours reads a duration ("10h", "90m") or a bare number of hours.
func parseHours(key, v string) (float64, bool) {
	if d, err := time.ParseDuration(v); err == nil && d >= 0 {
		return d.Hours(), true
	}
	if n, err := strconv.ParseFloat(v, 64); err == nil && n >= 0 {
		return n, true
	}
	log.Printf("lifecycle: %s %q is not a duration (e.g. 10h)", key, v)
	return 0, false
}

func triggersFromEnv(c Config) Config {
	if v := env("AITK_WHEN_DONE_LIMIT"); v != "" {
		if h, ok := parseHours("AITK_WHEN_DONE_LIMIT", v); ok {
			c.LimitH = h
		}
	}
	if v := env("AITK_WHEN_DONE_LIMIT_ACTION"); v != "" {
		c.LimitAction = v
	}
	if v := env("AITK_WHEN_DONE_IDLE"); v != "" {
		if n, ok := parseMinutes("AITK_WHEN_DONE_IDLE", v); ok {
			c.IdleMin = n
		}
	}
	if v := env("AITK_WHEN_DONE_IDLE_ACTION"); v != "" {
		c.IdleAction = v
	}
	if v := env("AITK_WHEN_DONE_IDLE_GPU"); v != "" {
		if n, err := strconv.Atoi(strings.TrimSuffix(v, "%")); err == nil {
			c.IdleGPU = n
		}
	}
	if v := env("AITK_WHEN_DONE_STALL"); v != "" {
		if n, ok := parseMinutes("AITK_WHEN_DONE_STALL", v); ok {
			c.StallMin = n
		}
	}
	if v, ok := boolEnv("AITK_WHEN_DONE_STALL_STOP"); ok {
		c.StallStop = v
	}
	return c
}

func normalizeTriggers(c Config) (Config, error) {
	for _, a := range []*string{&c.LimitAction, &c.IdleAction} {
		*a = strings.ToLower(strings.TrimSpace(*a))
		if *a == "" {
			*a = ModeStop
		}
		if *a != ModeStop && *a != ModeDestroy {
			return c, failf(ErrInvalid, "limit_action and idle_action must be stop or destroy")
		}
	}
	if c.LimitH < 0 || c.LimitH > 24*30 {
		return c, failf(ErrInvalid, "limit_h must be between 0 (off) and 720")
	}
	if c.IdleMin < 0 || c.IdleMin > 7*24*60 {
		return c, failf(ErrInvalid, "idle_min must be between 0 (off) and 10080")
	}
	if c.StallMin < 0 || c.StallMin > 7*24*60 {
		return c, failf(ErrInvalid, "stall_min must be between 0 (off) and 10080")
	}
	if c.IdleGPU <= 0 {
		c.IdleGPU = DefaultIdleGPU
	}
	if c.IdleGPU > 100 {
		return c, failf(ErrInvalid, "idle_gpu_pct must be between 1 and 100")
	}
	return c, nil
}

// loadLimit sets the time limit's deadline at boot: the stored one when it
// was made for the same hours (a restart keeps it), else now + the limit.
func (m *Manager) loadLimit() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cfg.LimitH <= 0 {
		m.limitAt = nil
		return
	}
	if state.DB != nil {
		if v, ok, err := state.Setting(m.ctx, limitKey); err == nil && ok && v != "" {
			var rec limitRecord
			if json.Unmarshal([]byte(v), &rec) == nil && rec.H == m.cfg.LimitH && !rec.At.IsZero() {
				at := rec.At
				m.limitAt = &at
				m.fill()
				return
			}
		}
	}
	at := m.now().Add(hours(m.cfg.LimitH))
	m.setLimitLocked(&at)
}

// setLimitLocked sets (nil: clears) the deadline and keeps it. Caller holds mu.
func (m *Manager) setLimitLocked(at *time.Time) {
	if at != nil {
		t := at.UTC().Truncate(time.Second)
		at = &t
	}
	m.limitAt = at
	m.fill()
	if state.DB == nil {
		return
	}
	v := ""
	if at != nil {
		b, _ := json.Marshal(limitRecord{H: m.cfg.LimitH, At: *at})
		v = string(b)
	}
	if err := state.SetSetting(context.WithoutCancel(m.ctx), limitKey, v); err != nil {
		log.Printf("lifecycle: %v", err)
	}
}

// armLocked starts a countdown for key. Caller holds mu.
func (m *Manager) armLocked(key, cause, action string, deadline time.Time, reason string) {
	m.armedKey, m.cause, m.action = key, cause, action
	m.st.Results = []JobResult{}
	d := deadline.UTC().Truncate(time.Second)
	m.set(StateCountdown, &d, reason)
}

// limitLocked handles the time limit; true when it decided the state.
func (m *Manager) limitLocked(now time.Time, active *store.Job, work string) bool {
	if m.limitAt == nil {
		return false
	}
	if now.Before(m.limitAt.Add(-limitWarn)) {
		if m.cause == CauseLimit && m.st.State == StateCountdown {
			m.armedKey, m.cause = "", "" // extended past the warning: decide afresh
		}
		return false
	}
	if m.st.State != StateCountdown || m.armedKey != CauseLimit {
		d := *m.limitAt
		if d.Before(now) {
			d = now.Add(time.Minute) // past while the server was down: a short warning
		}
		action := m.cfg.LimitAction
		m.armLocked(CauseLimit, CauseLimit, action, d, fmt.Sprintf("time limit of %s reached at %s UTC; %s unless cancelled or extended",
			fmtHours(m.cfg.LimitH), d.UTC().Format("15:04"), actionWord(action)))
	}
	if !now.Before(*m.st.Deadline) {
		if work != "" {
			m.set(StateCountdown, m.st.Deadline, "time limit reached; waiting for "+work+" to finish")
			return true
		}
		m.startActLocked(active != nil)
	}
	return true
}

// idleLocked handles the idle trigger; true when it decided the state.
func (m *Manager) idleLocked(now time.Time, gpuBusy bool, work string) bool {
	if m.cfg.IdleMin <= 0 {
		m.idleSince = nil
		return false
	}
	if gpuBusy || work != "" {
		m.idleSince = nil
		if m.cause == CauseIdle && m.st.State == StateCountdown {
			m.armedKey, m.cause = "", ""
		}
		return false
	}
	if m.idleSince == nil {
		t := now.UTC().Truncate(time.Second)
		m.idleSince = &t
	}
	key := "idle@" + m.idleSince.Format(time.RFC3339)
	if m.stopKey == key {
		return true // cancelled, held, failed or done for this idle stretch
	}
	if now.Sub(*m.idleSince) < time.Duration(m.cfg.IdleMin)*time.Minute {
		return false
	}
	if m.st.State != StateCountdown || m.armedKey != key {
		action := m.cfg.IdleAction
		m.armLocked(key, CauseIdle, action, now.Add(time.Duration(m.cfg.DelayS)*time.Second), fmt.Sprintf(
			"idle for %d min (no run, no engine output, GPU under %d%%); %s in %s unless cancelled", m.cfg.IdleMin, m.cfg.IdleGPU,
			actionWord(action), time.Duration(m.cfg.DelayS)*time.Second))
	}
	if !now.Before(*m.st.Deadline) {
		m.startActLocked(false)
	}
	return true
}

// checkStallsLocked reports (once) each running job with no new step and no
// new log output for StallMin, and stops it with StallStop. logs holds each
// job's log.txt size. Caller holds mu.
func (m *Manager) checkStallsLocked(running []*store.Job, logs map[string]int64, now time.Time) {
	if m.cfg.StallMin <= 0 {
		m.stalls = nil
		return
	}
	if m.stalls == nil {
		m.stalls = map[string]*stallTrack{}
	}
	seen := map[string]bool{}
	for _, j := range running {
		if j.Status != "running" {
			continue
		}
		seen[j.ID] = true
		t, size := m.stalls[j.ID], logs[j.ID]
		if t == nil || t.step != j.Step || t.log != size {
			m.stalls[j.ID] = &stallTrack{step: j.Step, log: size, since: now}
			continue
		}
		if t.told || now.Sub(t.since) < time.Duration(m.cfg.StallMin)*time.Minute {
			continue
		}
		t.told = true
		stop := m.cfg.StallStop && StopJob != nil
		s := Stall{JobID: j.ID, JobName: j.Name, Step: j.Step, Starting: j.Step == 0, Minutes: int(now.Sub(t.since).Minutes()), Stopping: stop}
		log.Printf("lifecycle: run %s has had no new step or log output for %d min (step %d)%s", j.Name, s.Minutes, j.Step, map[bool]string{true: "; stopping it", false: ""}[stop])
		events.Emit(context.WithoutCancel(m.ctx), StallEvent, j.ID, s)
		if stop {
			id := j.ID
			go func() {
				if err := StopJob(context.WithoutCancel(m.ctx), id); err != nil {
					log.Printf("lifecycle: stopping stalled run %s: %v", id, err)
				}
			}()
		}
	}
	for id := range m.stalls {
		if !seen[id] {
			delete(m.stalls, id)
		}
	}
}

// enginesActiveLocked reports whether a Generate engine printed since the
// last look: one loading or downloading its model, or one making images.
// logs holds each running engine's log.txt size. Caller holds mu.
func (m *Manager) enginesActiveLocked(logs map[string]int64) bool {
	moved := false
	for id, size := range logs {
		if was, ok := m.engineLogs[id]; !ok || was != size {
			moved = true
		}
	}
	m.engineLogs = logs
	return moved
}

// logSize is the size of the job's log.txt, -1 when there is none.
func logSize(ctx context.Context, j *store.Job) int64 {
	root, err := settings.TrainingFolder(ctx)
	if err != nil {
		return -1
	}
	st, err := os.Stat(filepath.Join(root, j.Name, "log.txt"))
	if err != nil {
		return -1
	}
	return st.Size()
}

// gpuBusy reports whether any GPU is at or above threshold percent, read at
// most every gpuEvery. A server whose GPUs cannot be read counts as idle.
func (m *Manager) gpuBusy(ctx context.Context, threshold int) bool {
	m.gpuMu.Lock()
	defer m.gpuMu.Unlock()
	now := m.now()
	if !m.gpuAt.IsZero() && now.Sub(m.gpuAt) < gpuEvery {
		return m.gpuWas
	}
	u, ok := m.gpuUtil(ctx)
	m.gpuAt, m.gpuWas = now, ok && u >= float64(threshold)
	return m.gpuWas
}

// readGPU is the highest utilisation across the GPUs (nvidia-smi).
func readGPU(ctx context.Context) (float64, bool) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	out, err := sysstats.QueryNvidiaSmi(ctx)
	if err != nil {
		return 0, false
	}
	gpus := sysstats.ParseRouteGPUs(out)
	if len(gpus) == 0 {
		return 0, false
	}
	top := 0.0
	for _, g := range gpus {
		if v := float64(g.Utilization.GPU); !math.IsNaN(v) && v > top {
			top = v
		}
	}
	return top, true
}
