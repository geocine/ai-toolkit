// Command server is the Go backend for ai-toolkit: the HTTP API of the
// upstream Next.js UI (ui/src/app/api) plus its job queue worker (ui/cron),
// against the same database, job folders and Python entry point (run.py).
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/geocine/aitoolkit/handlers/media"
	"github.com/geocine/aitoolkit/internal/bg"
	"github.com/geocine/aitoolkit/internal/bootstrap"
	"github.com/geocine/aitoolkit/internal/events"
	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/imagecheck"
	"github.com/geocine/aitoolkit/internal/lifecycle"
	"github.com/geocine/aitoolkit/internal/mcpserver"
	"github.com/geocine/aitoolkit/internal/mode"
	"github.com/geocine/aitoolkit/internal/notify"
	"github.com/geocine/aitoolkit/internal/paths"
	"github.com/geocine/aitoolkit/internal/photocheck"
	"github.com/geocine/aitoolkit/internal/provision/sim"
	"github.com/geocine/aitoolkit/internal/server"
	"github.com/geocine/aitoolkit/internal/serverlog"
	"github.com/geocine/aitoolkit/internal/settings"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/vault"
	"github.com/geocine/aitoolkit/internal/store"
	"github.com/geocine/aitoolkit/internal/studioapi"
	"github.com/geocine/aitoolkit/internal/supervisor"
	"github.com/geocine/aitoolkit/internal/tunnel"
	"github.com/geocine/aitoolkit/internal/v1api"
	"github.com/geocine/aitoolkit/internal/worker"
)

func main() {
	if len(os.Args) > 1 && os.Args[1] == worker.RelayArg {
		os.Exit(worker.RunRelay(os.Args[2:]))
	}
	if len(os.Args) > 1 && os.Args[1] == "image-check" {
		os.Exit(imagecheck.RunCLI(os.Args[2:]))
	}

	defaultPort := 8675
	if v, err := strconv.Atoi(os.Getenv("PORT")); err == nil {
		defaultPort = v
	}
	port := flag.Int("port", defaultPort, "port to listen on (env PORT)")
	host := flag.String("host", "0.0.0.0", "address to listen on")
	noWorker := flag.Bool("no-worker", false, "do not run the job queue worker (e.g. while the Next worker runs)")
	studioAPIFlag := flag.Bool("studio-api", false, "studio API mode: no GPU or trainer; creates and tracks GPU servers (env AITK_STUDIO_API=1)")
	dataDir := flag.String("data-dir", "", "studio API mode: where the databases live (env AITK_STUDIO_API_DIR; default <user config dir>/aitk-studio-api)")
	flag.Parse()
	m, err := mode.FromEnv(*studioAPIFlag || studioapi.FromEnv())
	if err != nil {
		log.Fatal(err)
	}
	mode.Set(m)
	if m == mode.StudioAPI {
		studioapi.Enable()
		// no Python here: the face check (a photo_faces job) runs on a GPU
		// server this studio rents, and its result comes back here
		photocheck.FacesAvailable = false
		photocheck.FacesOnGPU = true
	}
	hostSet := false
	flag.Visit(func(f *flag.Flag) { hostSet = hostSet || f.Name == "host" })
	var tunnelClient *tunnel.Client
	if m == mode.Worker {
		// reached only through the tunnel: nothing listens off this machine
		*host = "127.0.0.1"
		tunnelClient, err = workerTunnel()
		if err != nil {
			log.Fatal(err)
		}
		// its own log, on its disk: the studio API copies it as it grows
		if err := serverlog.Start(filepath.Join(paths.ToolkitRoot, "server.log")); err != nil {
			log.Printf("server log: %v", err)
		}
	}

	// the checkout this binary was started in, before studio API mode moves
	// the root: its studio build is still worth serving
	checkoutRoot := paths.ToolkitRoot
	var studioAPIDir string
	if studioapi.Enabled() {
		if !hostSet {
			*host = "127.0.0.1"
		}
		if err := studioapi.CheckBind(*host, os.Getenv("AI_TOOLKIT_AUTH")); err != nil {
			log.Fatal(err)
		}
		dir, err := openStudioAPI(*dataDir)
		if err != nil {
			log.Fatalf("studio API: %v", err)
		}
		studioAPIDir = dir
	} else {
		log.Printf("TOOLKIT_ROOT: %s", paths.ToolkitRoot)
		if err := store.Open(paths.DBPath); err != nil {
			log.Fatal(err)
		}
		if err := state.Open(state.Path()); err != nil {
			log.Fatal(err)
		}
	}
	// the vault seals secrets at rest where the studio runs; a GPU server
	// gets its secrets by environment at every start, so it has none to keep
	if m != mode.Worker {
		ctx := context.Background()
		keyFile := filepath.Join(filepath.Dir(state.Path()), vault.KeyFileName)
		if err := vault.Open(ctx, state.DB, keyFile); err != nil {
			log.Fatal(err)
		}
		if vault.State() == vault.StateOpen {
			if err := settings.MoveHFToken(ctx); err != nil {
				log.Printf("vault: moving the Hugging Face token: %v", err)
			}
		}
	}
	// env configuration (remotes, defaults) before anything uses it
	if err := bootstrap.Apply(context.Background()); err != nil {
		log.Fatalf("bootstrap: %v", err)
	}

	mux := server.NewMux()
	switch {
	case m.StudioUI():
		// the studio is this server's UI
		mux.Handle("/", studioAPIRoot())
	default:
		mux.Handle("/", workerRoot())
	}
	// the studio at /studio/, so one server URL works from a phone
	studioDir := ""
	if m.StudioUI() {
		studioDir = resolveStudioDir(checkoutRoot)
	}
	if studioDir != "" {
		log.Printf("Serving studio from %s at /studio/", studioDir)
		mux.Handle("/studio/", http.StripPrefix("/studio", spa(studioDir)))
		mux.Handle("/studio", http.RedirectHandler("/studio/", http.StatusMovedPermanently))
		notify.SetLocalStudio(true)
	}

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()

	inner, handler := newHandler(mux)
	// simulate before the watcher's first tick, so simulated machines are
	// refreshed and real ones are left alone
	if sim.Enabled() {
		stopSim, err := sim.Start(ctx, inner)
		if err != nil {
			log.Fatalf("simulate: %v", err)
		}
		defer stopSim()
		sim.WarnIfReachable(*host)
	}

	// when done (AITK_WHEN_DONE) on a machine without a provider API: exit cleanly
	lifecycle.SetExit(cancel)
	if studioapi.Enabled() {
		// no trainer, job folders or datasets here
		bg.Skip(studioapi.SkippedLoops...)
	} else {
		// the supervisor runs even with --no-worker: recovery and events matter
		// whichever process launched the job
		go supervisor.Run(ctx)
	}
	go events.Prune(ctx)
	bg.Start(ctx)
	if !studioapi.Enabled() {
		if !*noWorker {
			go worker.Run(ctx)
		}
		go bootstrap.ImportOnBoot(ctx)
	}

	mcpserver.SetAPI(handler)
	if !m.MCP() {
		// agents reach a worker through its studio API's /mcp
		handler = withoutMCP(handler)
	}
	if tunnelClient != nil {
		tunnelClient.Handler = handler
		go func() {
			if err := tunnelClient.Run(ctx); err != nil {
				log.Fatal(err)
			}
		}()
	}
	srv := &http.Server{
		Addr:              net.JoinHostPort(*host, strconv.Itoa(*port)),
		Handler:           handler,
		ReadHeaderTimeout: 30 * time.Second,
	}
	go func() {
		<-ctx.Done()
		shutdown, done := context.WithTimeout(context.Background(), 5*time.Second)
		defer done()
		srv.Shutdown(shutdown)
	}()
	if m == mode.Worker {
		log.Printf("Worker mode: reached only through the tunnel to %s.", tunnelClient.URL)
	} else if m.StudioUI() && studioDir == "" {
		log.Printf("No studio build found (cd studio && npm run build, or set AITK_STUDIO_DIR).")
	}
	if studioapi.Enabled() {
		studio := "No studio build found (cd studio && npm run build, or set AITK_STUDIO_DIR)."
		if studioDir != "" {
			studio = "Studio at http://" + net.JoinHostPort(browseHost(*host), strconv.Itoa(*port)) + "/studio/"
		}
		log.Printf("Studio API mode: no trainer. Databases in %s. %s", studioAPIDir, studio)
	}
	log.Printf("Listening on http://%s", srv.Addr)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(err)
	}
}

// resolveStudioDir is the first of AITK_STUDIO_DIR (when set, the only
// candidate), studio/dist next to the executable (`go build` in ui-go/) and
// <root>/ui-go/studio/dist that holds a build.
func resolveStudioDir(root string) string {
	var dirs []string
	if dir := os.Getenv("AITK_STUDIO_DIR"); dir != "" {
		dirs = []string{dir}
	} else {
		if exe, err := os.Executable(); err == nil {
			dirs = append(dirs, filepath.Join(filepath.Dir(exe), "studio", "dist"))
		}
		dirs = append(dirs, filepath.Join(root, "ui-go", "studio", "dist"))
	}
	for _, dir := range dirs {
		if st, err := os.Stat(filepath.Join(dir, "index.html")); err == nil && !st.IsDir() {
			return dir
		}
	}
	return ""
}

// newHandler is the request chain. media.Intercept serves the media GETs
// before the mux, which would otherwise redirect a proxy-decoded
// `/api/img//abs/path` (see media). studioapi.Gate refuses trainer routes on
// the studio API (a no-op otherwise). inner is the chain below Auth: simulated
// GPU servers serve it behind their own token, so a simulated machine on the
// studio API is gated too.
func newHandler(mux http.Handler) (inner, handler http.Handler) {
	inner = studioapi.Gate(media.Intercept(mux))
	return inner, httpx.AllowIPs(httpx.CORS(httpx.Auth(inner)))
}

// openStudioAPI opens the studio API's databases in its data dir: it moves
// the root there (so datasets, output and files are its own empty folders),
// creates the upstream database from the embedded schema, replaces one an
// older version made, and keeps the files private to this user.
func openStudioAPI(dataDir string) (string, error) {
	dir, err := studioapi.DataDir(dataDir)
	if err != nil {
		return "", err
	}
	paths.SetRoot(dir)
	if _, err := os.Stat(paths.DBPath); errors.Is(err, os.ErrNotExist) {
		if err := store.Create(paths.DBPath); err != nil {
			return "", err
		}
	}
	if err := store.Open(paths.DBPath); err != nil {
		if !store.IsOutOfDate(err) {
			return "", err
		}
		// an older binary made it; the studio API has no checkout to migrate with
		backup, err := store.Recreate(paths.DBPath)
		if err != nil {
			return "", fmt.Errorf("recreate %s: %w", paths.DBPath, err)
		}
		log.Printf("Studio API database was made by an older version: moved it to %s and created a new one with its settings.", backup)
		if err := store.Open(paths.DBPath); err != nil {
			return "", err
		}
	}
	// AI_TOOLKIT_GO_DB, else aitk_go.db in the data dir (the root moved)
	goDB := state.Path()
	if err := state.Open(goDB); err != nil {
		return "", err
	}
	// the fork database holds the provider keys; the 0700 dir covers files
	// SQLite creates later (a no-op on Windows)
	for _, db := range []string{goDB, paths.DBPath} {
		for _, side := range []string{"", "-wal", "-shm"} {
			if _, err := os.Stat(db + side); err == nil {
				if err := os.Chmod(db+side, 0o600); err != nil {
					return "", err
				}
			}
		}
	}
	return dir, nil
}

// studioAPIRoot answers / where the studio is the UI (studio, studio-api):
// the exact path / goes to the studio, anything else is a miss.
// workerRoot answers / on a worker: it has no UI of its own.
func workerRoot() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/" {
			http.Error(w, "This GPU server is a worker: manage it from its studio API.", http.StatusNotFound)
			return
		}
		notFound(w, r)
	})
}

// withoutMCP answers /mcp with 404 on a worker.
func withoutMCP(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/mcp" || strings.HasPrefix(r.URL.Path, "/mcp/") {
			v1api.Fail(w, v1api.CodeNotFound, "this GPU server is a worker: agents reach it through its studio API's /mcp")
			return
		}
		next.ServeHTTP(w, r)
	})
}

// workerTunnel is the tunnel a worker keeps to its studio API, checked
// before anything starts so a misconfigured worker fails at once.
func workerTunnel() (*tunnel.Client, error) {
	raw := os.Getenv("AITK_STUDIO_API_URL")
	if strings.TrimSpace(raw) == "" {
		return nil, errors.New("AITK_MODE=worker needs AITK_STUDIO_API_URL, the studio API that manages this server; to run it on its own, set AITK_MODE=studio")
	}
	if _, err := tunnel.CheckURL(raw); err != nil {
		return nil, err
	}
	c := &tunnel.Client{URL: raw, MachineID: os.Getenv("AITK_MACHINE_ID"), Token: os.Getenv("AI_TOOLKIT_AUTH")}
	if c.MachineID == "" || c.Token == "" {
		return nil, errors.New("AITK_MODE=worker needs AITK_MACHINE_ID and AI_TOOLKIT_AUTH, which the studio API sets when it launches the server")
	}
	// the studio API reads this server's runs and when done every 10 s and
	// keeps the last answer: give it time to read why the server is ending
	lifecycle.OnBeforeAct(func(ctx context.Context) {
		select {
		case <-time.After(12 * time.Second):
		case <-ctx.Done():
		}
	})
	return c, nil
}

func studioAPIRoot() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/" {
			http.Redirect(w, r, "/studio/", http.StatusFound)
			return
		}
		notFound(w, r)
	})
}

// browseHost is the address a browser on this machine opens for a listen
// address (every interface → 127.0.0.1).
func browseHost(host string) string {
	if host == "" || host == "0.0.0.0" || host == "::" {
		return "127.0.0.1"
	}
	return host
}

// notFound answers a path nothing serves: the /v1 error under /v1, a plain
// 404 otherwise.
func notFound(w http.ResponseWriter, r *http.Request) {
	if strings.HasPrefix(r.URL.Path, "/v1/") || r.URL.Path == "/v1" {
		v1api.Fail(w, v1api.CodeNotFound, "no such endpoint: "+r.Method+" "+r.URL.Path)
		return
	}
	http.NotFound(w, r)
}

// spa serves dir, falling back to index.html for client-side routes.
func spa(dir string) http.Handler {
	files := http.FileServer(http.Dir(dir))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if p := r.URL.Path; strings.HasPrefix(p, "/api/") || p == "/mcp" || strings.HasPrefix(p, "/v1/") || p == "/v1" {
			notFound(w, r)
			return
		}
		p := filepath.Join(dir, filepath.FromSlash(filepath.Clean("/"+r.URL.Path)))
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			if strings.HasPrefix(r.URL.Path, "/assets/") {
				// Vite puts a content hash in these names
				w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
			} else {
				w.Header().Set("Cache-Control", "no-cache")
			}
			files.ServeHTTP(w, r)
			return
		}
		// revalidate the shell so a new image's UI shows up on the next load
		w.Header().Set("Cache-Control", "no-cache")
		http.ServeFile(w, r, filepath.Join(dir, "index.html"))
	})
}
