// Package v1auth serves browser sign-in to the studio (internal/session):
// GitHub, or the server's token traded for a session cookie so the browser
// does not keep it. Agents and workers use bearer credentials instead; these
// routes answer 404 where the studio is not served (a worker).
package v1auth

import (
	"crypto/subtle"
	"log"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/session"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// studioPath is where a finished sign-in lands (the studio's sign-in screen
// reads signin_error from the query).
const studioPath = "/studio/"

func Register(mux *http.ServeMux) {
	httpx.Handle(mux, "GET /v1/auth/session", only(getSession))
	httpx.Handle(mux, "POST /v1/auth/login", only(login))
	httpx.Handle(mux, "POST /v1/auth/logout", only(logout))
	httpx.Handle(mux, "GET /v1/auth/github/start", only(githubStart))
	httpx.Handle(mux, "GET "+session.CallbackPath, only(githubCallback))
}

func only(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !session.Enabled() {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		h(w, r)
	}
}

// SessionView is GET /v1/auth/session.
type SessionView struct {
	// Open: the server needs no credentials (no AI_TOOLKIT_AUTH, no API key).
	Open     bool             `json:"open"`
	SignedIn bool             `json:"signed_in"`
	Session  *session.Session `json:"session"`
	// GitHub: GitHub sign-in is set up (AITK_GITHUB_CLIENT_ID, _SECRET, _USERS).
	GitHub bool `json:"github"`
	// MultiServer (AITK_STUDIO_MULTI_SERVER=1): the studio served here also
	// shows the Servers page, to add servers by URL and token. Off, it works
	// with this server and the GPU servers it creates only.
	MultiServer bool `json:"multi_server"`
}

func multiServer() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("AITK_STUDIO_MULTI_SERVER"))) {
	case "1", "true", "yes":
		return true
	}
	return false
}

func getSession(w http.ResponseWriter, r *http.Request) {
	v := SessionView{Open: httpx.IsOpen(), GitHub: session.GitHubConfigured(), MultiServer: multiServer()}
	if s, ok := session.Lookup(r); ok {
		v.SignedIn, v.Session = true, &s
	}
	v1api.OK(w, v)
}

// cross refuses a write from another origin (the cookie routes' CSRF check;
// a browser always sends Origin on POST).
func cross(w http.ResponseWriter, r *http.Request) bool {
	o := r.Header.Get("Origin")
	if o == "" {
		return false // not a browser: nothing a cookie could be abused for
	}
	if httpx.SameOrigin(o, r) {
		return false
	}
	v1api.Fail(w, v1api.CodeForbidden, "sign-in from another origin ("+o+")")
	return true
}

// failed serializes and slows wrong tokens: guessing gets one try a second.
var failed sync.Mutex

func login(w http.ResponseWriter, r *http.Request) {
	if cross(w, r) {
		return
	}
	var body struct {
		Token string `json:"token"`
	}
	if err := httpx.DecodeJSON(r, &body); err != nil || body.Token == "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "token is required")
		return
	}
	want := os.Getenv("AI_TOOLKIT_AUTH")
	ok := (want != "" && subtle.ConstantTimeCompare([]byte(body.Token), []byte(want)) == 1) || state.VerifyKey(r.Context(), body.Token)
	if !ok {
		failed.Lock()
		time.Sleep(time.Second)
		failed.Unlock()
		v1api.Fail(w, v1api.CodeUnauthorized, "that token is not this server's AI_TOOLKIT_AUTH or an active API key")
		return
	}
	s, err := session.Start(w, r, "token", "token")
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	v1api.OK(w, SessionView{Open: httpx.IsOpen(), SignedIn: true, Session: &s, GitHub: session.GitHubConfigured()})
}

func logout(w http.ResponseWriter, r *http.Request) {
	if cross(w, r) {
		return
	}
	if r.URL.Query().Get("all") == "1" {
		// signing out everywhere needs a session (or the token) here
		if _, ok := session.Lookup(r); !ok && !httpx.Authenticated(r) {
			v1api.Fail(w, v1api.CodeUnauthorized, "sign in first")
			return
		}
		session.EndAll(r.Context())
	}
	if err := session.End(w, r); err != nil {
		v1api.Internal(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func githubStart(w http.ResponseWriter, r *http.Request) {
	if !session.GitHubConfigured() {
		v1api.Fail(w, v1api.CodeNotFound, "GitHub sign-in is not set up: set AITK_GITHUB_CLIENT_ID, AITK_GITHUB_CLIENT_SECRET and AITK_GITHUB_USERS")
		return
	}
	session.StartGitHub(w, r)
}

func githubCallback(w http.ResponseWriter, r *http.Request) {
	if !session.GitHubConfigured() {
		http.Redirect(w, r, studioPath+"?signin_error=github", http.StatusFound)
		return
	}
	_, err := session.FinishGitHub(w, r)
	if err == nil {
		http.Redirect(w, r, studioPath, http.StatusFound)
		return
	}
	q := url.Values{"signin_error": {"github"}}
	if e, ok := err.(*session.SignInError); ok {
		q.Set("signin_error", e.Code)
		if e.Login != "" {
			q.Set("login", e.Login)
		}
	}
	log.Printf("GitHub sign-in refused: %v", err)
	http.Redirect(w, r, studioPath+"?"+q.Encode(), http.StatusFound)
}
