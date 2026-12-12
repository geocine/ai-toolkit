// Package lifecycle is "when done" for rented GPU servers: once every queue
// is idle and the last job reached the trigger state, it counts down
// (AITK_WHEN_DONE_DELAY) and then stops or destroys the server through its
// provider (RunPod, Vast.ai, a custom command, or a process exit), but only
// after proving the finished jobs' results are on a remote. When they are
// not, it stays up and says so. The countdown is visible and controllable
// over /v1/lifecycle and as lifecycle.state events (which notify turns into
// "Destroying in 10 min" messages). See docs/headless.md, "When done".
package lifecycle

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/bundles"
	"github.com/geocine/aitoolkit/internal/events"
	"github.com/geocine/aitoolkit/internal/jobstate"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/store"
	"github.com/geocine/aitoolkit/internal/uploads"
)

// Event is the event type carrying Status on every change.
const Event = "lifecycle.state"

// Modes (AITK_WHEN_DONE).
const (
	ModeKeep    = "keep"
	ModeStop    = "stop"
	ModeDestroy = "destroy"
)

// Triggers (AITK_WHEN_DONE_ON).
const (
	OnCompleted = "completed"
	OnAny       = "any" // completed or failed
)

// States.
const (
	StateOff       = "off"       // mode keep
	StateWaiting   = "waiting"   // work is running, or the last job did not end in the trigger state
	StateCountdown = "countdown" // deadline set
	StateVerifying = "verifying" // checking (and pushing) results to remotes
	StateActing    = "acting"    // calling the provider
	StateHeld      = "held"      // results not safe off the server: staying up
	StateCancelled = "cancelled" // the user cancelled this countdown; re-arms after the next job
	StateDone      = "done"      // the provider accepted (or dry run)
	StateFailed    = "failed"    // the provider call failed: staying up
)

// Config is the when-done setting (fork setting lifecycle.config; env wins at boot).
type Config struct {
	Mode   string `json:"mode"`
	On     string `json:"on"`
	DelayS int    `json:"delay_s"`
	DryRun bool   `json:"dry_run"`
	// triggers.go: a time limit, an idle server, a stalled run (0: off)
	LimitH      float64 `json:"limit_h"`
	LimitAction string  `json:"limit_action"`
	IdleMin     int     `json:"idle_min"`
	IdleAction  string  `json:"idle_action"`
	IdleGPU     int     `json:"idle_gpu_pct"`
	StallMin    int     `json:"stall_min"`
	StallStop   bool    `json:"stall_stop"`
}

// DefaultDelay is AITK_WHEN_DONE_DELAY's default.
const DefaultDelay = 10 * time.Minute

// Status is GET /v1/lifecycle and the data of lifecycle.state.
type Status struct {
	Mode     string     `json:"mode"`
	On       string     `json:"on"`
	DelayS   int        `json:"delay_s"`
	DryRun   bool       `json:"dry_run"`
	State    string     `json:"state"`
	Deadline *time.Time `json:"deadline"`
	Reason   string     `json:"reason"`
	Provider string     `json:"provider"`
	// what armed the countdown (done, limit, idle, now) and what it will do
	// (stop or destroy); empty while nothing is armed
	Cause  string `json:"cause"`
	Action string `json:"action"`
	// the triggers' settings, the time limit's deadline and since when the
	// server has been idle (null: off, or busy)
	LimitH      float64    `json:"limit_h"`
	LimitAction string     `json:"limit_action"`
	LimitAt     *time.Time `json:"limit_at"`
	IdleMin     int        `json:"idle_min"`
	IdleAction  string     `json:"idle_action"`
	IdleGPU     int        `json:"idle_gpu_pct"`
	IdleSince   *time.Time `json:"idle_since"`
	StallMin    int        `json:"stall_min"`
	StallStop   bool       `json:"stall_stop"`
	// the last job to end (what armed the countdown)
	JobID     *string     `json:"job_id"`
	JobName   *string     `json:"job_name"`
	Results   []JobResult `json:"results"`
	UpdatedAt time.Time   `json:"updated_at"`
}

const configKey = "lifecycle.config"

// handledKey remembers, across restarts, the ending that was already dealt
// with (cancelled, held, failed or done), so a restarted server does not count
// down and act on it again. Older servers stored a bare key: a cancel.
const handledKey = "lifecycle.cancelled"

type handled struct {
	Key   string `json:"key"`
	State string `json:"state"`
}

// restoreHandled keeps an ending handled before a restart handled.
func (m *Manager) restoreHandled() {
	if state.DB == nil || m.cfg.Mode == ModeKeep {
		return
	}
	v, ok, _ := state.Setting(m.ctx, handledKey)
	if !ok || v == "" {
		return
	}
	h := handled{Key: v, State: StateCancelled}
	if strings.HasPrefix(v, "{") && json.Unmarshal([]byte(v), &h) != nil {
		return
	}
	m.stopKey = h.Key
	switch h.State {
	case StateCancelled:
		m.st.State, m.st.Reason = StateCancelled, "cancelled (before the server restarted): it stays up until the next job finishes"
	default:
		m.st.State, m.st.Reason = StateWaiting, "the last ending was already handled ("+h.State+") before the server restarted; waiting for the next job"
	}
}

// remember persists (or, with "", forgets) the handled ending.
func (m *Manager) remember(key, st string) {
	if state.DB == nil {
		return
	}
	v := ""
	if key != "" {
		b, _ := json.Marshal(handled{Key: key, State: st})
		v = string(b)
	}
	if err := state.SetSetting(context.WithoutCancel(m.ctx), handledKey, v); err != nil {
		log.Printf("lifecycle: %v", err)
	}
}

// verifyTimeout bounds how long the results check may push and wait.
var verifyTimeout = 15 * time.Minute

// beforeAct hooks run (bounded) right before the provider is called:
// notify flushes its queue so "destroying now" reaches the phone.
var (
	hooksMu   sync.Mutex
	beforeAct []func(context.Context)
)

// OnBeforeAct registers a hook run before the server is stopped or destroyed.
func OnBeforeAct(fn func(context.Context)) {
	hooksMu.Lock()
	beforeAct = append(beforeAct, fn)
	hooksMu.Unlock()
}

// Manager holds the state machine; one per process (see Start).
type Manager struct {
	mu       sync.Mutex
	cfg      Config
	st       Status
	provider Provider
	armedKey string // the ended attempt the countdown is for
	stopKey  string // an attempt the user cancelled for, or that ended held/failed/done
	busy     bool   // verify/act running
	ctx      context.Context
	// lastLogged is the state last written to the log
	lastLogged string
	now        func() time.Time
	// transfers reports work in flight besides jobs (tests replace it)
	transfers func(context.Context) string

	cause, action string     // the armed countdown's (triggers.go)
	actActive     bool       // a job was running when the act started
	limitAt       *time.Time // the time limit's deadline
	idleSince     *time.Time // idle (no run, no transfer, no engine output, GPU low) since
	stalls        map[string]*stallTrack
	engineLogs    map[string]int64                        // each running engine's log.txt size at the last look
	logSize       func(context.Context, *store.Job) int64 // tests replace it
	gpuMu         sync.Mutex
	gpuAt         time.Time
	gpuWas        bool
	gpuUtil       func(context.Context) (float64, bool) // tests replace it
}

var (
	mgrMu sync.Mutex
	mgr   *Manager
)

func current() *Manager {
	mgrMu.Lock()
	defer mgrMu.Unlock()
	return mgr
}

// ErrConflict marks a request that does not fit the current state (409).
var ErrConflict = errors.New("conflict")

// ErrInvalid marks a bad request (400).
var ErrInvalid = errors.New("invalid")

// reqError carries a message for the API and its kind (ErrConflict, ErrInvalid).
type reqError struct {
	kind error
	msg  string
}

func (e *reqError) Error() string { return e.msg }
func (e *reqError) Unwrap() error { return e.kind }

func failf(kind error, format string, args ...any) error {
	return &reqError{kind: kind, msg: fmt.Sprintf(format, args...)}
}

func normalize(c Config) (Config, error) {
	c.Mode = strings.ToLower(strings.TrimSpace(c.Mode))
	c.On = strings.ToLower(strings.TrimSpace(c.On))
	if c.Mode == "" {
		c.Mode = ModeKeep
	}
	if c.On == "" {
		c.On = OnCompleted
	}
	switch c.Mode {
	case ModeKeep, ModeStop, ModeDestroy:
	default:
		return c, failf(ErrInvalid, "mode must be keep, stop or destroy")
	}
	switch c.On {
	case OnCompleted, OnAny:
	default:
		return c, failf(ErrInvalid, "on must be completed or any")
	}
	if c.DelayS < 0 {
		return c, failf(ErrInvalid, "delay must not be negative")
	}
	return normalizeTriggers(c)
}

func boolEnv(key string) (bool, bool) {
	switch strings.ToLower(env(key)) {
	case "1", "true", "yes", "on":
		return true, true
	case "0", "false", "no", "off":
		return false, true
	}
	return false, false
}

// configFromEnv lays AITK_WHEN_DONE, AITK_WHEN_DONE_DELAY,
// AITK_WHEN_DONE_ON and AITK_WHEN_DONE_DRY_RUN over the stored config.
func configFromEnv(c Config) Config {
	if v := env("AITK_WHEN_DONE"); v != "" {
		c.Mode = v
	}
	if v := env("AITK_WHEN_DONE_ON"); v != "" {
		c.On = v
	}
	if v := env("AITK_WHEN_DONE_DELAY"); v != "" {
		if d, err := time.ParseDuration(v); err == nil && d >= 0 {
			c.DelayS = int(d.Seconds())
		} else if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			c.DelayS = n * 60 // a bare number is minutes
		} else {
			log.Printf("lifecycle: AITK_WHEN_DONE_DELAY %q is not a duration (e.g. 10m)", v)
		}
	}
	if v, ok := boolEnv("AITK_WHEN_DONE_DRY_RUN"); ok {
		c.DryRun = v
	}
	return triggersFromEnv(c)
}

func loadConfig(ctx context.Context) Config {
	c := Config{DelayS: int(DefaultDelay.Seconds())}
	if state.DB != nil {
		if v, ok, err := state.Setting(ctx, configKey); err == nil && ok {
			json.Unmarshal([]byte(v), &c)
		}
	}
	c = configFromEnv(c)
	n, err := normalize(c)
	if err != nil {
		log.Printf("lifecycle: %v; keeping the server (mode keep)", err)
		n, _ = normalize(Config{Mode: ModeKeep, On: OnCompleted, DelayS: int(DefaultDelay.Seconds())})
	}
	return n
}

func saveConfig(ctx context.Context, c Config) error {
	b, _ := json.Marshal(c)
	return state.SetSetting(ctx, configKey, string(b))
}

// tick is how often the trigger is re-evaluated (besides on job events).
var tick = 3 * time.Second

// Start creates the manager and runs it until ctx ends.
func Start(ctx context.Context) {
	m := newManager(ctx, loadConfig(ctx), detectProvider())
	m.restoreHandled()
	m.loadLimit()
	mgrMu.Lock()
	mgr = m
	mgrMu.Unlock()
	if m.cfg.Mode != ModeKeep {
		dry := ""
		if m.cfg.DryRun {
			dry = " (dry run)"
		}
		log.Printf("lifecycle: when done: %s via %s after %s, on %s%s", m.cfg.Mode, m.provider.Name(),
			time.Duration(m.cfg.DelayS)*time.Second, m.cfg.On, dry)
	}
	if m.limitAt != nil {
		log.Printf("lifecycle: time limit: %s at %s UTC", m.cfg.LimitAction, m.limitAt.Format("2006-01-02 15:04"))
	}
	if m.cfg.IdleMin > 0 {
		log.Printf("lifecycle: when idle for %d min (GPU under %d%%): %s", m.cfg.IdleMin, m.cfg.IdleGPU, m.cfg.IdleAction)
	}
	if m.cfg.StallMin > 0 {
		log.Printf("lifecycle: a run with no new step or log output for %d min is reported (stopped: %t)", m.cfg.StallMin, m.cfg.StallStop)
	}
	m.run(ctx)
}

func newManager(ctx context.Context, c Config, p Provider) *Manager {
	m := &Manager{cfg: c, provider: p, ctx: ctx, now: time.Now, transfers: transfers, gpuUtil: readGPU, logSize: logSize}
	m.st = Status{State: StateWaiting, Results: []JobResult{}}
	if c.Mode == ModeKeep {
		m.st.State, m.st.Reason = StateOff, "when done: keep the server"
	}
	m.fill()
	return m
}

func (m *Manager) run(ctx context.Context) {
	ch, cancel := events.Subscribe(events.Filter{Types: map[string]bool{
		events.JobState: true, events.JobAttempt: true, events.JobCreated: true, events.JobDeleted: true}})
	defer cancel()
	t := time.NewTicker(tick)
	defer t.Stop()
	m.evaluate()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ch:
			m.evaluate()
		case <-t.C:
			m.evaluate()
		}
	}
}

// fill copies the config into the status (caller holds mu or owns m).
func (m *Manager) fill() {
	m.st.Mode, m.st.On, m.st.DelayS, m.st.DryRun = m.cfg.Mode, m.cfg.On, m.cfg.DelayS, m.cfg.DryRun
	m.st.Provider = m.provider.Name()
	c := m.cfg
	m.st.LimitH, m.st.LimitAction, m.st.IdleMin, m.st.IdleAction, m.st.IdleGPU, m.st.StallMin, m.st.StallStop =
		c.LimitH, c.LimitAction, c.IdleMin, c.IdleAction, c.IdleGPU, c.StallMin, c.StallStop
	m.st.LimitAt, m.st.IdleSince = copyTime(m.limitAt), copyTime(m.idleSince)
	switch m.st.State {
	case StateCountdown, StateVerifying, StateActing, StateHeld, StateDone, StateFailed:
		m.st.Cause, m.st.Action = m.cause, m.action
		if m.st.Action == "" {
			m.st.Action = m.cfg.Mode
		}
	default:
		m.st.Cause, m.st.Action = "", ""
	}
	if m.st.Results == nil {
		m.st.Results = []JobResult{}
	}
}

// set changes the state and emits the event when anything visible changed.
// Caller holds mu.
func (m *Manager) set(st string, deadline *time.Time, reason string) {
	prev := m.st
	m.st.State, m.st.Deadline, m.st.Reason = st, deadline, reason
	m.fill()
	if prev.State == m.st.State && eqTime(prev.Deadline, m.st.Deadline) && prev.Reason == m.st.Reason &&
		prev.Mode == m.st.Mode && prev.DelayS == m.st.DelayS && prev.On == m.st.On && prev.DryRun == m.st.DryRun &&
		prev.Cause == m.st.Cause && prev.Action == m.st.Action && eqTime(prev.LimitAt, m.st.LimitAt) &&
		eqTime(prev.IdleSince, m.st.IdleSince) && prev.LimitH == m.st.LimitH && prev.LimitAction == m.st.LimitAction &&
		prev.IdleMin == m.st.IdleMin && prev.IdleAction == m.st.IdleAction && prev.IdleGPU == m.st.IdleGPU &&
		prev.StallMin == m.st.StallMin && prev.StallStop == m.st.StallStop {
		return
	}
	m.emitLocked()
}

func (m *Manager) emitLocked() {
	m.st.UpdatedAt = m.now().UTC().Truncate(time.Millisecond)
	snap := m.snapshotLocked()
	// synchronous, so events keep their order (Emit never blocks on subscribers)
	events.Emit(context.WithoutCancel(m.ctx), Event, "", snap)
	if snap.State != m.lastLogged {
		m.lastLogged = snap.State
		log.Printf("lifecycle: %s: %s", snap.State, snap.Reason)
	}
}

func copyTime(t *time.Time) *time.Time {
	if t == nil {
		return nil
	}
	c := *t
	return &c
}

func eqTime(a, b *time.Time) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return a.Equal(*b)
}

func (m *Manager) snapshotLocked() Status {
	s := m.st
	s.Results = append([]JobResult{}, m.st.Results...)
	s.Deadline, s.LimitAt, s.IdleSince = copyTime(m.st.Deadline), copyTime(m.st.LimitAt), copyTime(m.st.IdleSince)
	return s
}

// Snapshot returns the current status.
func (m *Manager) Snapshot() Status {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.snapshotLocked()
}

// lastEnd is the newest ended job: what decides the trigger.
type lastEnd struct {
	job   *store.Job
	key   string // job id + attempt n: one countdown per ending
	state string // client state
	at    time.Time
}

// training reports whether j is a training run: what arms when done. Caption
// jobs are work while they run but their ending arms nothing (the user is
// still preparing a run); inference engines neither hold nor arm it (an
// engine runs until stopped, and destroying the server ends it anyway).
func training(j *store.Job) bool { return j.JobType == "" || j.JobType == "train" }

// transfers describes bundle imports/pushes and remote uploads still in
// flight ("" when none): ending the server under them loses what they carry.
func transfers(ctx context.Context) string {
	var parts []string
	if state.DB != nil {
		if tasks, err := bundles.ListTasks(ctx, ""); err == nil {
			for _, t := range tasks {
				if t.State == bundles.TaskQueued || t.State == bundles.TaskRunning {
					parts = append(parts, "bundle "+t.Kind)
					break
				}
			}
		}
		for _, st := range []string{uploads.Queued, uploads.Running} {
			if us, err := uploads.List(ctx, "", st); err == nil && len(us) > 0 {
				parts = append(parts, fmt.Sprintf("%d upload(s)", len(us)))
				break
			}
		}
	}
	return strings.Join(parts, ", ")
}

// survey reads the jobs: the first queued/running/stopping one, every
// running one, every running Generate engine, and the training run that
// ended last.
func survey(ctx context.Context) (active *store.Job, running, engines []*store.Job, last *lastEnd, err error) {
	jobs, err := store.FindJobs(ctx, store.JobQuery{OrderBy: `"created_at" ASC`})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	for _, j := range jobs {
		if j.JobType == "inference" {
			if j.Status == "running" {
				engines = append(engines, j)
			}
			continue
		}
		switch j.Status {
		case "queued", "running", "stopping":
			if active == nil {
				active = j
			}
			if j.Status == "running" {
				running = append(running, j)
			}
			continue
		}
		if !training(j) {
			continue
		}
		st := jobstate.FromStatus(j.Status, j.Step, j.Info)
		if st == jobstate.Draft {
			continue
		}
		at, n := j.UpdatedAt.Time, 0
		if a, err := state.LastAttempt(ctx, j.ID); err == nil && a != nil {
			n = a.N
			if a.EndedAt != nil {
				at = *a.EndedAt
			}
		}
		if last == nil || at.After(last.at) {
			last = &lastEnd{job: j, key: j.ID + "#" + strconv.Itoa(n), state: st, at: at}
		}
	}
	return active, running, engines, last, nil
}

// interruptGrace is how long an interrupted run may sit before when done
// (on any) takes it as its ending: an auto-resume requeues it well before.
var interruptGrace = 2 * time.Minute

func (m *Manager) triggers(l *lastEnd) bool {
	switch l.state {
	case jobstate.Completed:
		return true
	case jobstate.Failed:
		return m.cfg.On == OnAny
	case jobstate.Interrupted:
		return m.cfg.On == OnAny && !m.now().Before(l.at.Add(interruptGrace))
	}
	return false
}

// evaluate moves the state machine on from what the jobs look like now. The
// time limit comes first (it acts whatever runs), then new work (which
// cancels a countdown), the runs-done trigger, and the idle trigger.
func (m *Manager) evaluate() {
	ctx := m.ctx
	active, running, engines, last, err := survey(ctx)
	if err != nil {
		if ctx.Err() == nil {
			log.Printf("lifecycle: %v", err)
		}
		return
	}
	m.mu.Lock()
	idleOn, threshold := m.cfg.IdleMin > 0, m.cfg.IdleGPU
	m.mu.Unlock()
	gpuBusy := idleOn && active == nil && m.gpuBusy(ctx, threshold)
	work := m.transfers(ctx)
	runLogs, engineLogs := map[string]int64{}, map[string]int64{}
	for _, j := range running {
		runLogs[j.ID] = m.logSize(ctx, j)
	}
	for _, j := range engines {
		engineLogs[j.ID] = m.logSize(ctx, j)
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	now := m.now()
	m.checkStallsLocked(running, runLogs, now)
	// an engine still printing (loading, downloading, making images) is not idle
	gpuBusy = m.enginesActiveLocked(engineLogs) || gpuBusy
	if m.cfg.Mode == ModeKeep && m.limitAt == nil && m.cfg.IdleMin == 0 {
		if m.stopKey != "" && m.cause != "" {
			return // a time limit or idle ending that was dealt with: its outcome stays
		}
		m.armedKey, m.cause = "", ""
		m.set(StateOff, nil, "when done: keep the server")
		return
	}
	if m.busy {
		if active != nil && m.cause != CauseLimit && (m.st.State == StateVerifying || m.st.State == StateActing) {
			// act sees the state change and stands down before calling the provider
			m.set(StateWaiting, nil, "cancelled: job "+active.Name+" was queued")
		}
		return
	}
	if m.limitLocked(now, active, work) {
		return
	}
	if active != nil {
		m.idleSince = nil
		reason := "job " + active.Name + " is " + jobstate.FromStatus(active.Status, active.Step, active.Info)
		if m.st.State == StateCountdown {
			reason = "countdown cancelled: job " + active.Name + " was queued"
		}
		// new work: whatever was decided for the previous ending is over
		if m.stopKey != "" {
			m.remember("", "")
		}
		m.armedKey, m.stopKey, m.cause = "", "", ""
		m.st.JobID, m.st.JobName = nil, nil
		m.set(StateWaiting, nil, reason)
		return
	}
	handled := false // the last ending was already dealt with: its state stays
	if last != nil {
		id, name := last.job.ID, last.job.Name
		m.st.JobID, m.st.JobName = &id, &name
		if m.cfg.Mode != ModeKeep && m.triggers(last) {
			if last.key == m.stopKey {
				handled = true
			} else {
				if m.st.State != StateCountdown || m.armedKey != last.key {
					m.armLocked(last.key, CauseDone, m.cfg.Mode, now.Add(time.Duration(m.cfg.DelayS)*time.Second), fmt.Sprintf(
						"job %s %s; %s in %s unless cancelled", name, last.state, actionWord(m.cfg.Mode), time.Duration(m.cfg.DelayS)*time.Second))
				}
				if m.st.Deadline != nil && !now.Before(*m.st.Deadline) {
					// bundles and uploads still moving: act once they settle
					if work != "" {
						m.set(StateCountdown, m.st.Deadline, "waiting for "+work+" to finish")
						return
					}
					m.startActLocked(false)
				}
				return
			}
		}
	}
	if m.idleLocked(now, gpuBusy, work) || handled {
		return
	}
	if last == nil && m.stopKey == "now" {
		return // an explicit /now with no jobs: its outcome stays
	}
	m.armedKey, m.cause = "", ""
	switch {
	case last == nil:
		m.set(StateWaiting, nil, "no job has finished yet")
	case m.cfg.Mode == ModeKeep:
		m.set(StateWaiting, nil, "when done: keep the server")
	default:
		m.set(StateWaiting, nil, fmt.Sprintf("last job %s ended %s (when done on %s)", last.job.Name, last.state, m.cfg.On))
	}
}

func actionWord(mode string) string {
	if mode == ModeStop {
		return "stopping the server"
	}
	return "destroying the server"
}

// startActLocked verifies results and acts in the background. Caller holds mu.
func (m *Manager) startActLocked(active bool) {
	m.busy, m.actActive = true, active
	key := m.armedKey
	m.st.Results = []JobResult{}
	m.set(StateVerifying, nil, "checking the finished jobs' results are on a remote")
	go m.act(key)
}

func (m *Manager) act(key string) {
	defer func() {
		if r := recover(); r != nil {
			log.Printf("lifecycle: panic: %v", r)
			m.mu.Lock()
			m.busy, m.stopKey = false, key
			m.remember(key, StateFailed)
			m.set(StateFailed, nil, fmt.Sprintf("internal error: %v", r))
			m.mu.Unlock()
		}
	}()
	ctx, cancel := context.WithTimeout(m.ctx, verifyTimeout)
	results, safe := verifyAll(ctx)
	cancel()

	m.mu.Lock()
	m.st.Results = results
	if m.st.State != StateVerifying {
		// cancelled (or mode changed) while verifying
		m.busy = false
		m.emitLocked()
		m.mu.Unlock()
		return
	}
	mode, dry, p, cause := m.action, m.cfg.DryRun, m.provider, m.cause
	if mode == "" {
		mode = m.cfg.Mode
	}
	note := ""
	if cause == CauseLimit && mode == ModeDestroy && (!safe || m.actActive) {
		// the time limit still ends the server, but keeps its disk
		mode, m.action = ModeStop, ModeStop
		if m.actActive {
			note = " (stopping, not destroying: a run was still going)"
		} else {
			note = " (stopping, not destroying: results only on this server)"
		}
	}
	if !safe && cause != CauseLimit {
		m.busy, m.stopKey = false, key
		m.remember(key, StateHeld)
		m.set(StateHeld, nil, "results only on this server, not "+strings.TrimSuffix(actionWord(mode), " the server")+": "+unsafeSummary(results))
		m.mu.Unlock()
		return
	}
	verb := "destroying"
	if mode == ModeStop {
		verb = "stopping"
	}
	reason := "results are safe on remotes; " + verb + " via " + p.Name()
	if cause == CauseLimit {
		reason = "time limit: " + verb + " via " + p.Name() + note
	}
	if dry {
		reason += " (dry run)"
	}
	m.set(StateActing, nil, reason)
	m.mu.Unlock()

	hooksMu.Lock()
	hooks := append([]func(context.Context){}, beforeAct...)
	hooksMu.Unlock()
	hctx, hcancel := context.WithTimeout(m.ctx, 15*time.Second)
	for _, h := range hooks {
		h(hctx)
	}
	hcancel()

	m.mu.Lock()
	if m.st.State != StateActing {
		m.busy = false // cancelled in the last seconds
		m.mu.Unlock()
		return
	}
	m.mu.Unlock()

	var detail string
	var err error
	if dry {
		detail = "dry run: would " + map[string]string{ModeStop: "stop", ModeDestroy: "destroy"}[mode] + " via " + p.Name()
		log.Printf("lifecycle: %s", detail)
	} else if mode == ModeStop {
		detail, err = p.Stop(m.ctx)
	} else {
		detail, err = p.Destroy(m.ctx)
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.busy, m.stopKey = false, key
	if err != nil {
		m.remember(key, StateFailed)
		m.set(StateFailed, nil, "could not end the server, staying up: "+err.Error())
		return
	}
	m.remember(key, StateDone)
	if cause == CauseLimit {
		m.setLimitLocked(nil) // done: a restarted server does not stop again
	}
	m.set(StateDone, nil, detail+note)
}

func unsafeSummary(rs []JobResult) string {
	var parts []string
	for _, r := range rs {
		if !r.Safe {
			parts = append(parts, r.JobName+": "+r.Detail)
		}
	}
	return strings.Join(parts, "; ")
}

// verifyAll checks every job that ran and ended here.
func verifyAll(ctx context.Context) ([]JobResult, bool) {
	jobs, err := store.FindJobs(ctx, store.JobQuery{OrderBy: `"created_at" ASC`})
	if err != nil {
		return []JobResult{{JobName: "(jobs)", Detail: err.Error()}}, false
	}
	out := []JobResult{}
	safe := true
	for _, j := range jobs {
		switch jobstate.FromStatus(j.Status, j.Step, j.Info) {
		case jobstate.Completed, jobstate.Failed, jobstate.Stopped, jobstate.Interrupted:
		default:
			continue
		}
		r := verifyJob(ctx, j)
		safe = safe && r.Safe
		out = append(out, r)
	}
	return out, safe
}

// Get returns the status (zero Status when the manager is not running).
func Get() (Status, error) {
	m := current()
	if m == nil {
		return Status{}, errors.New("lifecycle is not running")
	}
	return m.Snapshot(), nil
}

// Cancel stops the countdown (or a pending verify); the server stays up until
// a new job runs and ends.
func Cancel() (Status, error) {
	m := current()
	if m == nil {
		return Status{}, errors.New("lifecycle is not running")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	switch m.st.State {
	case StateCountdown, StateVerifying, StateActing:
	default:
		return m.snapshotLocked(), failf(ErrConflict, "nothing to cancel (state %s)", m.st.State)
	}
	m.stopKey = m.armedKey
	m.remember(m.stopKey, StateCancelled)
	switch m.cause {
	case CauseLimit:
		m.setLimitLocked(nil)
		m.set(StateCancelled, nil, "time limit cancelled: the server stays up")
	case CauseIdle:
		m.set(StateCancelled, nil, "cancelled: the server stays up until it is used and idle again")
	default:
		m.set(StateCancelled, nil, "cancelled: the server stays up until the next job finishes")
	}
	return m.snapshotLocked(), nil
}

// Extend pushes the deadline out by d.
func Extend(d time.Duration) (Status, error) {
	m := current()
	if m == nil {
		return Status{}, errors.New("lifecycle is not running")
	}
	if d <= 0 || d > 7*24*time.Hour {
		return Status{}, failf(ErrInvalid, "minutes must be between 1 and 10080")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.st.State != StateCountdown || m.st.Deadline == nil {
		return m.snapshotLocked(), failf(ErrConflict, "no countdown to extend (state %s)", m.st.State)
	}
	base := *m.st.Deadline
	if now := m.now(); base.Before(now) {
		base = now
	}
	next := base.Add(d).UTC().Truncate(time.Second)
	if m.cause == CauseLimit {
		m.setLimitLocked(&next)
	}
	m.set(StateCountdown, &next, fmt.Sprintf("extended by %s", d))
	return m.snapshotLocked(), nil
}

// Now skips the countdown: verify the results and act at once. Refused while
// a job is queued or running, or with mode keep.
func Now() (Status, error) {
	m := current()
	if m == nil {
		return Status{}, errors.New("lifecycle is not running")
	}
	active, _, _, last, err := survey(m.ctx)
	if err != nil {
		return Status{}, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cfg.Mode == ModeKeep {
		return m.snapshotLocked(), failf(ErrConflict, "when done is keep; set mode stop or destroy first")
	}
	if m.busy {
		return m.snapshotLocked(), failf(ErrConflict, "already %s", m.st.State)
	}
	if active != nil {
		return m.snapshotLocked(), failf(ErrConflict, "job %s is %s", active.Name, active.Status)
	}
	if work := m.transfers(m.ctx); work != "" {
		return m.snapshotLocked(), failf(ErrConflict, "%s still in flight", work)
	}
	m.armedKey, m.cause, m.action = "now", CauseNow, m.cfg.Mode
	if last != nil {
		m.armedKey = last.key
	}
	m.startActLocked(false)
	return m.snapshotLocked(), nil
}

// Patch changes the configuration at runtime (and persists it). A change
// restarts the decision: a running countdown starts over with the new delay.
type Patch struct {
	Mode   *string `json:"mode"`
	On     *string `json:"on"`
	DelayS *int    `json:"delay_s"`
	DryRun *bool   `json:"dry_run"`
	// a new limit_h counts from now (0 turns it off)
	LimitH      *float64 `json:"limit_h"`
	LimitAction *string  `json:"limit_action"`
	IdleMin     *int     `json:"idle_min"`
	IdleAction  *string  `json:"idle_action"`
	IdleGPU     *int     `json:"idle_gpu_pct"`
	StallMin    *int     `json:"stall_min"`
	StallStop   *bool    `json:"stall_stop"`
}

// Update applies p.
func Update(ctx context.Context, p Patch) (Status, error) {
	m := current()
	if m == nil {
		return Status{}, errors.New("lifecycle is not running")
	}
	m.mu.Lock()
	c := m.cfg
	if p.Mode != nil {
		c.Mode = *p.Mode
	}
	if p.On != nil {
		c.On = *p.On
	}
	if p.DelayS != nil {
		c.DelayS = *p.DelayS
	}
	if p.DryRun != nil {
		c.DryRun = *p.DryRun
	}
	if p.LimitH != nil {
		c.LimitH = *p.LimitH
	}
	if p.LimitAction != nil {
		c.LimitAction = *p.LimitAction
	}
	if p.IdleMin != nil {
		c.IdleMin = *p.IdleMin
	}
	if p.IdleAction != nil {
		c.IdleAction = *p.IdleAction
	}
	if p.IdleGPU != nil {
		c.IdleGPU = *p.IdleGPU
	}
	if p.StallMin != nil {
		c.StallMin = *p.StallMin
	}
	if p.StallStop != nil {
		c.StallStop = *p.StallStop
	}
	c, err := normalize(c)
	if err != nil {
		m.mu.Unlock()
		return Status{}, err
	}
	if err := saveConfig(ctx, c); err != nil {
		m.mu.Unlock()
		return Status{}, err
	}
	changed := c != m.cfg
	newLimit := p.LimitH != nil && (c.LimitH != m.cfg.LimitH || m.limitAt == nil)
	m.cfg = c
	if newLimit {
		if c.LimitH > 0 {
			at := m.now().Add(hours(c.LimitH))
			m.setLimitLocked(&at)
		} else {
			m.setLimitLocked(nil)
		}
	}
	if changed && !m.busy {
		// an explicit change decides afresh, even for an ending that was
		// cancelled or held: a countdown starts over with the new delay
		m.armedKey, m.stopKey, m.cause = "", "", ""
		m.remember("", "")
		// not emitted: evaluate (below) publishes where it lands, so a
		// countdown that only changed its delay is not reported as cancelled
		m.st.State, m.st.Deadline, m.st.Reason = StateWaiting, nil, "configuration changed"
	} else if m.busy && c.Mode == ModeKeep && m.cause != CauseLimit && m.cause != CauseIdle {
		m.set(StateCancelled, nil, "when done set to keep")
	}
	m.mu.Unlock()
	m.evaluate()
	return m.Snapshot(), nil
}
