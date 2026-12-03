// Package studioapi is the studio API, the no-GPU mode: this server creates
// and tracks GPU servers but never trains. main turns it on (--studio-api or
// AITK_STUDIO_API), re-roots the data dir, skips the trainer's loops and puts
// Gate in front of the mux (docs/studio-api.md).
package studioapi

import (
	"errors"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"

	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/v1api"
)

var enabled atomic.Bool

// Enable turns studio API mode on for the life of the process.
func Enable() { enabled.Store(true) }

// Enabled reports whether this server is the studio API.
func Enabled() bool { return enabled.Load() }

// SetForTest switches the mode and returns a restore func for t.Cleanup, so one
// test enabling studio API mode never leaks into the rest of its package.
func SetForTest(on bool) (restore func()) {
	prev := enabled.Swap(on)
	return func() { enabled.Store(prev) }
}

// FromEnv: AITK_STUDIO_API is 1, true or yes (case-insensitive).
func FromEnv() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("AITK_STUDIO_API"))) {
	case "1", "true", "yes":
		return true
	}
	return false
}

// DataDir is flag > AITK_STUDIO_API_DIR > os.UserConfigDir()/aitk-studio-api
// (Windows %AppData%\aitk-studio-api, macOS ~/Library/Application Support/aitk-studio-api,
// Linux ~/.config/aitk-studio-api). Created with mode 0700 (chmod'ed to 0700 if it exists).
func DataDir(flagValue string) (string, error) {
	dir := strings.TrimSpace(flagValue)
	if dir == "" {
		dir = strings.TrimSpace(os.Getenv("AITK_STUDIO_API_DIR"))
	}
	if dir == "" {
		base, err := os.UserConfigDir()
		if err != nil {
			return "", errors.New("studio API: no user config dir (" + err.Error() + "); pass --data-dir or set AITK_STUDIO_API_DIR")
		}
		dir = filepath.Join(base, "aitk-studio-api")
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(abs, 0o700); err != nil {
		return "", err
	}
	// MkdirAll leaves an existing dir as it was; the keys live here
	if err := os.Chmod(abs, 0o700); err != nil {
		return "", err
	}
	return abs, nil
}

// SkippedLoops are bg loops that need the trainer, job folders or dataset folders.
var SkippedLoops = []string{"bundles", "bundles-bootstrap", "portable", "lifecycle", "uploads", "uploads-auto"}

// RunningLoops are the bg loops reviewed as safe on the studio API. A test fails
// when a registered loop is in neither list, so a new loop cannot slip in unreviewed.
var RunningLoops = []string{"machines", "notify", "photocheck-gc"}

// BindRefusal is why the studio API will not listen on a reachable address
// without a token.
const BindRefusal = "The studio API on a reachable address holds your provider keys: set AI_TOOLKIT_AUTH, or listen on 127.0.0.1."

// CheckBind refuses a non-loopback host without an env token. API keys cannot
// exist yet on a fresh database, so only AI_TOOLKIT_AUTH counts.
func CheckBind(host, token string) error {
	if loopbackName(host) || token != "" {
		return nil
	}
	return errors.New(BindRefusal)
}

// loopbackName: localhost or a loopback IP ("" and 0.0.0.0 are every
// interface, so not loopback).
func loopbackName(h string) bool {
	h = strings.TrimSuffix(strings.TrimPrefix(strings.TrimSpace(h), "["), "]")
	if strings.EqualFold(h, "localhost") {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && ip.IsLoopback()
}

// HostAllowed: Host is 127.0.0.1, [::1] or localhost (any port), the host of
// AITK_PUBLIC_URL, or a host listed in AITK_ALLOWED_HOSTS (comma list, host or
// host:port, case-insensitive). An entry without a port matches any port.
func HostAllowed(host string) bool {
	host = strings.TrimSpace(host)
	if host == "" {
		return false
	}
	name := host
	if h, _, err := net.SplitHostPort(host); err == nil {
		name = h
	}
	if loopbackName(name) {
		return true
	}
	// the operator declared the public name, so a rebinding page cannot use
	// it; MCP's in-process calls carry it as their Host (links.Origin)
	if u, err := url.Parse(strings.TrimSpace(os.Getenv("AITK_PUBLIC_URL"))); err == nil && u.Host != "" && hostMatches(u.Host, host, name) {
		return true
	}
	for _, a := range strings.Split(os.Getenv("AITK_ALLOWED_HOSTS"), ",") {
		if a = strings.TrimSpace(a); a != "" && hostMatches(a, host, name) {
			return true
		}
	}
	return false
}

// LocalCaller is a loopback peer that also named this machine as its Host
// (localhost, a loopback IP, AITK_PUBLIC_URL's host or AITK_ALLOWED_HOSTS).
// A DNS-rebound page reaches the server from 127.0.0.1 too, but its Host is
// still the attacker's name, so it is not a local caller.
func LocalCaller(r *http.Request) bool {
	return httpx.LoopbackPeer(r) && HostAllowed(r.Host)
}

// hostMatches: entry (host or host:port) names host as sent, or its name
// without the port.
func hostMatches(entry, host, name string) bool {
	return strings.EqualFold(entry, host) || strings.EqualFold(entry, name)
}

// Refusal answers a request that needs the trainer.
const Refusal = "This server is the studio API (no GPU, no trainer): it creates and tracks GPU servers. Do this on a GPU server: add one on the Servers page, or create one with machines.launch."

// HostRefusal answers an open studio API reached under a name it does not know.
const HostRefusal = "This studio API only answers on 127.0.0.1 or localhost. Set AITK_ALLOWED_HOSTS to add a name."

// writeRoots are refused for every method but GET and HEAD: their reads answer
// from the empty schema and the empty data dir.
var writeRoots = []string{"/v1/jobs", "/v1/queues", "/v1/bundles", "/v1/uploads", "/v1/portable", "/v1/files"}

// Datasets live here too, so they outlive the GPU servers: every dataset
// write is Go alone and served, but the face check, which needs the
// trainer's Python, is not. Captioning is served: without machine_id it
// answers that it needs a GPU server, with one it runs there.
var datasetPython = []string{"/photos/faces"}

// refusedRoots are refused for every method: the loop behind them does not run
// here (lifecycle is in SkippedLoops), so even a read has nothing to answer.
var refusedRoots = []string{"/v1/lifecycle"}

// Allowed reports whether a request is served in studio API mode. It refuses
// only what is known to need the trainer; unknown paths fall through to the
// mux's not_found.
func Allowed(method, path string) bool {
	// dataset photos and their thumbnails (public media reads; /api/img is the old name)
	if (strings.HasPrefix(path, "/v1/media/img/") || strings.HasPrefix(path, "/api/img/")) && (method == http.MethodGet || method == http.MethodHead) {
		return true
	}
	if strings.HasPrefix(path, "/v1/media/") {
		return false
	}
	if strings.HasPrefix(path, "/api/") || strings.HasPrefix(path, "/v1/system/") || underAny(path, refusedRoots) {
		return false
	}
	if path == "/v1/datasets" || strings.HasPrefix(path, "/v1/datasets/") {
		for _, s := range datasetPython {
			if strings.HasSuffix(path, s) && method != http.MethodGet && method != http.MethodHead {
				return false
			}
		}
		return true
	}
	if !strings.HasPrefix(path, "/v1/") || method == http.MethodGet || method == http.MethodHead {
		return true
	}
	// deleting a run's copy on a remote, or rating it, needs only the remote
	if method == http.MethodDelete && strings.HasPrefix(path, "/v1/portable/jobs/") {
		return true
	}
	if method == http.MethodPut && strings.HasPrefix(path, "/v1/portable/jobs/") && strings.HasSuffix(path, "/outcome") {
		return true
	}
	return !underAny(path, writeRoots)
}

// underAny: path is one of roots or below one.
func underAny(path string, roots []string) bool {
	for _, root := range roots {
		if path == root || strings.HasPrefix(path, root+"/") {
			return true
		}
	}
	return false
}

// Gate answers what Allowed refuses, and on an open server (httpx.IsOpen())
// refuses a Host that HostAllowed rejects (DNS rebinding). Outside studio API
// mode it is a no-op.
func Gate(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !Enabled() {
			next.ServeHTTP(w, r)
			return
		}
		// a page on evil.com re-resolved to 127.0.0.1 is same-origin to CORS
		// and a loopback peer to the open-server guard; only its Host gives it
		// away. With a token the page cannot send the bearer header.
		// the worker tunnel is exempt: it refuses any request with an Origin
		// (every browser page sends one) and its handshake needs the token
		if httpx.IsOpen() && !HostAllowed(r.Host) && r.URL.Path != tunnelPath {
			refuse(w, r, http.StatusForbidden, v1api.CodeForbidden, HostRefusal)
			return
		}
		if !Allowed(r.Method, r.URL.Path) {
			refuse(w, r, http.StatusConflict, v1api.CodeConflict, Refusal)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// tunnelPath is internal/tunnel.Path (a worker dials it under whatever
// name reaches this server: host.docker.internal, a LAN address).
const tunnelPath = "/v1/fleet/tunnel"

// refuse answers in the shape the path's clients read: upstream's
// {"error": msg} under /api/, the /v1 envelope everywhere else.
func refuse(w http.ResponseWriter, r *http.Request, status int, code, msg string) {
	if strings.HasPrefix(r.URL.Path, "/api/") {
		httpx.JSON(w, status, map[string]string{"error": msg})
		return
	}
	v1api.Fail(w, code, msg)
}
