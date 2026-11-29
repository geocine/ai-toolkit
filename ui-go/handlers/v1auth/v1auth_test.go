package v1auth

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/session"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/testutil"
)

const host = "studio.test"

type env struct {
	t *testing.T
	h http.Handler
}

func setup(t *testing.T) *env {
	dir := testutil.TempDir(t)
	if err := state.Open(filepath.Join(dir, "aitk_go.db")); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { state.DB.Close(); state.DB = nil })
	prev := session.Enabled
	session.Enabled = func() bool { return true }
	t.Cleanup(func() { session.Enabled = prev })
	t.Setenv("AI_TOOLKIT_AUTH", "admin-token-123")
	t.Setenv("AITK_GITHUB_CLIENT_ID", "")
	t.Setenv("AITK_GITHUB_CLIENT_SECRET", "")
	t.Setenv("AITK_GITHUB_USERS", "")
	t.Setenv("AITK_CORS_ORIGINS", "https://other.example")

	mux := http.NewServeMux()
	Register(mux)
	mux.HandleFunc("/v1/jobs", func(w http.ResponseWriter, r *http.Request) {
		if !httpx.Authenticated(r) {
			t.Error("reached /v1/jobs unauthenticated")
		}
		w.WriteHeader(http.StatusTeapot)
	})
	return &env{t: t, h: httpx.CORS(httpx.Auth(mux))}
}

// do sends a request; kv are header pairs, a "Cookie" pair is the cookie value.
func (e *env) do(method, target, body string, kv ...string) *httptest.ResponseRecorder {
	var r *http.Request
	if body != "" {
		r = httptest.NewRequest(method, target, strings.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
	} else {
		r = httptest.NewRequest(method, target, nil)
	}
	r.Host = host
	r.RemoteAddr = "198.51.100.7:5000"
	for i := 0; i+1 < len(kv); i += 2 {
		r.Header.Set(kv[i], kv[i+1])
	}
	w := httptest.NewRecorder()
	e.h.ServeHTTP(w, r)
	return w
}

func cookie(w *httptest.ResponseRecorder, name string) *http.Cookie {
	for _, c := range w.Result().Cookies() {
		if c.Name == name {
			return c
		}
	}
	return nil
}

func view(t *testing.T, w *httptest.ResponseRecorder) SessionView {
	t.Helper()
	var v SessionView
	if err := json.Unmarshal(w.Body.Bytes(), &v); err != nil {
		t.Fatalf("session body %s: %v", w.Body, err)
	}
	return v
}

func TestTokenSignIn(t *testing.T) {
	e := setup(t)
	const self = "http://" + host

	v := view(t, e.do("GET", "/v1/auth/session", ""))
	if v.Open || v.SignedIn || v.GitHub {
		t.Fatalf("fresh session = %+v", v)
	}
	if w := e.do("POST", "/v1/auth/login", `{"token":"wrong"}`, "Origin", self); w.Code != 401 {
		t.Fatalf("wrong token = %d", w.Code)
	}
	if w := e.do("POST", "/v1/auth/login", `{"token":"admin-token-123"}`, "Origin", "https://evil.example"); w.Code != 403 {
		t.Fatalf("login from another origin = %d", w.Code)
	}
	w := e.do("POST", "/v1/auth/login", `{"token":"admin-token-123"}`, "Origin", self)
	c := cookie(w, session.PlainCookieName)
	// the cookie outlives the session's TTL: the server row slides, the cookie does not
	if w.Code != 200 || c == nil || !c.HttpOnly || c.Secure || c.SameSite != http.SameSiteLaxMode || c.Path != "/" ||
		c.MaxAge <= int(session.TTL/time.Second) {
		t.Fatalf("login = %d %s cookie %+v", w.Code, w.Body, c)
	}
	jar := c.Name + "=" + c.Value
	if v := view(t, e.do("GET", "/v1/auth/session", "", "Cookie", jar)); !v.SignedIn || v.Session.Method != "token" {
		t.Fatalf("signed-in session = %+v", v)
	}

	for _, c := range []struct {
		name, method string
		kv           []string
		want         int
	}{
		{"read, no Origin", "GET", nil, 418},
		{"read, same Origin", "GET", []string{"Origin", self}, 418},
		{"read, other Origin", "GET", []string{"Origin", "https://evil.example"}, 401},
		{"CORS origin gets no cookie auth", "GET", []string{"Origin", "https://other.example"}, 401},
		{"write, same Origin", "POST", []string{"Origin", self}, 418},
		{"write, no Origin", "POST", nil, 401},
		{"write, other Origin", "POST", []string{"Origin", "https://evil.example"}, 401},
		{"WebSocket, no Origin", "GET", []string{"Upgrade", "websocket"}, 401},
		{"WebSocket, other Origin", "GET", []string{"Upgrade", "websocket", "Origin", "https://evil.example"}, 401},
		{"WebSocket, same Origin", "GET", []string{"Upgrade", "websocket", "Origin", self}, 418},
	} {
		if w := e.do(c.method, "/v1/jobs", "", append([]string{"Cookie", jar}, c.kv...)...); w.Code != c.want {
			t.Errorf("%s: %d, want %d", c.name, w.Code, c.want)
		}
	}
	if w := e.do("GET", "/v1/jobs", "", "Cookie", session.PlainCookieName+"=forged"); w.Code != 401 {
		t.Errorf("forged cookie = %d", w.Code)
	}
	// over https the plain cookie is not read
	if w := e.do("GET", "/v1/jobs", "", "Cookie", jar, "X-Forwarded-Proto", "https"); w.Code != 401 {
		t.Errorf("plain cookie over https = %d", w.Code)
	}

	w = e.do("POST", "/v1/auth/logout", "", "Cookie", jar, "Origin", self)
	if c := cookie(w, session.PlainCookieName); w.Code != 204 || c == nil || c.MaxAge >= 0 {
		t.Fatalf("logout = %d cookie %+v", w.Code, c)
	}
	if w := e.do("GET", "/v1/jobs", "", "Cookie", jar); w.Code != 401 {
		t.Errorf("after logout the old cookie = %d", w.Code)
	}

	// a worker takes no cookies and has no sign-in routes
	w = e.do("POST", "/v1/auth/login", `{"token":"admin-token-123"}`, "Origin", self)
	jar = session.PlainCookieName + "=" + cookie(w, session.PlainCookieName).Value
	session.Enabled = func() bool { return false }
	if w := e.do("GET", "/v1/jobs", "", "Cookie", jar); w.Code != 401 {
		t.Errorf("worker took a cookie: %d", w.Code)
	}
	if w := e.do("GET", "/v1/auth/session", ""); w.Code != 404 {
		t.Errorf("worker sign-in route = %d", w.Code)
	}
}

func TestSecureCookie(t *testing.T) {
	e := setup(t)
	w := e.do("POST", "/v1/auth/login", `{"token":"admin-token-123"}`, "Origin", "https://"+host, "X-Forwarded-Proto", "https")
	c := cookie(w, session.CookieName)
	if w.Code != 200 || c == nil || !c.Secure || !c.HttpOnly || c.Path != "/" || c.Domain != "" {
		t.Fatalf("https login = %d cookie %+v", w.Code, c)
	}
	if w := e.do("GET", "/v1/jobs", "", "Cookie", c.Name+"="+c.Value, "X-Forwarded-Proto", "https"); w.Code != 418 {
		t.Errorf("__Host- cookie over https = %d", w.Code)
	}
}

// fakeGitHub answers the token exchange (checking PKCE) and /user with the
// account in *who.
func fakeGitHub(t *testing.T, who *struct {
	Login string `json:"login"`
	ID    int64  `json:"id"`
}) {
	challenges := map[string]string{} // code -> challenge
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/authorize":
			q := r.URL.Query()
			if q.Get("client_id") != "cid" || q.Get("code_challenge_method") != "S256" || q.Get("scope") != "" {
				t.Errorf("authorize query %v", q)
			}
			code := "code-" + q.Get("state")[:6]
			challenges[code] = q.Get("code_challenge")
			http.Redirect(w, r, q.Get("redirect_uri")+"?code="+code+"&state="+url.QueryEscape(q.Get("state")), http.StatusFound)
		case "/token":
			r.ParseForm()
			sum := sha256.Sum256([]byte(r.Form.Get("code_verifier")))
			if r.Form.Get("client_secret") != "secret" || challenges[r.Form.Get("code")] != base64.RawURLEncoding.EncodeToString(sum[:]) {
				json.NewEncoder(w).Encode(map[string]string{"error": "bad_verification_code"})
				return
			}
			json.NewEncoder(w).Encode(map[string]string{"access_token": "gho_x"})
		case "/user":
			if r.Header.Get("Authorization") != "Bearer gho_x" {
				w.WriteHeader(401)
				return
			}
			json.NewEncoder(w).Encode(who)
		default:
			w.WriteHeader(404)
		}
	}))
	t.Cleanup(srv.Close)
	a, tk, api := session.GitHubAuthorizeURL, session.GitHubTokenURL, session.GitHubAPIURL
	session.GitHubAuthorizeURL, session.GitHubTokenURL, session.GitHubAPIURL = srv.URL+"/authorize", srv.URL+"/token", srv.URL
	t.Cleanup(func() { session.GitHubAuthorizeURL, session.GitHubTokenURL, session.GitHubAPIURL = a, tk, api })
}

func TestGitHubSignIn(t *testing.T) {
	e := setup(t)
	t.Setenv("AITK_GITHUB_CLIENT_ID", "cid")
	t.Setenv("AITK_GITHUB_CLIENT_SECRET", "secret")
	t.Setenv("AITK_GITHUB_USERS", "Geocine")
	who := &struct {
		Login string `json:"login"`
		ID    int64  `json:"id"`
	}{"geocine", 42}
	fakeGitHub(t, who)

	if v := view(t, e.do("GET", "/v1/auth/session", "")); !v.GitHub {
		t.Fatal("GitHub not reported as set up")
	}
	// signIn runs the whole flow and returns the callback's redirect and cookie
	signIn := func(tamper bool) (string, *http.Cookie) {
		t.Helper()
		w := e.do("GET", "/v1/auth/github/start", "", "X-Forwarded-Proto", "https")
		flow := cookie(w, "aitk_oauth")
		if w.Code != 302 || flow == nil || flow.Path != session.CallbackPath || !flow.Secure {
			t.Fatalf("start = %d cookie %+v", w.Code, flow)
		}
		loc, _ := url.Parse(w.Header().Get("Location"))
		if got := loc.Query().Get("redirect_uri"); got != "https://"+host+session.CallbackPath {
			t.Fatalf("redirect_uri = %s", got)
		}
		res, err := (&http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}).Get(loc.String())
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
		back, _ := url.Parse(res.Header.Get("Location"))
		target := back.RequestURI()
		if tamper {
			target = strings.Replace(target, "state=", "state=x", 1)
		}
		w = e.do("GET", target, "", "Cookie", flow.Name+"="+flow.Value, "X-Forwarded-Proto", "https")
		if w.Code != 302 {
			t.Fatalf("callback = %d %s", w.Code, w.Body)
		}
		return w.Header().Get("Location"), cookie(w, session.CookieName)
	}

	loc, c := signIn(false)
	if loc != studioPath || c == nil {
		t.Fatalf("sign-in landed on %s with cookie %+v", loc, c)
	}
	v := view(t, e.do("GET", "/v1/auth/session", "", "Cookie", c.Name+"="+c.Value, "X-Forwarded-Proto", "https"))
	if !v.SignedIn || v.Session.User != "geocine" || v.Session.Method != "github" {
		t.Fatalf("session = %+v", v)
	}

	if loc, c := signIn(true); !strings.Contains(loc, "signin_error=state") || c != nil {
		t.Errorf("tampered state: %s %+v", loc, c)
	}
	// the name now belongs to another account: the pinned id decides
	who.ID = 99
	if loc, c := signIn(false); !strings.Contains(loc, "signin_error=not_allowed") || c != nil {
		t.Errorf("name taken over: %s %+v", loc, c)
	}
	// the pinned account renamed itself: still in
	who.Login, who.ID = "geocine-renamed", 42
	if loc, c := signIn(false); loc != studioPath || c == nil {
		t.Errorf("renamed account: %s %+v", loc, c)
	}
	who.Login, who.ID = "someone", 7
	if loc, _ := signIn(false); !strings.Contains(loc, "signin_error=not_allowed") || !strings.Contains(loc, "login=someone") {
		t.Errorf("unlisted account: %s", loc)
	}
	// a cancelled consent comes back as error=access_denied
	if w := e.do("GET", session.CallbackPath+"?error=access_denied", ""); !strings.Contains(w.Header().Get("Location"), "signin_error=denied") {
		t.Errorf("denied: %s", w.Header().Get("Location"))
	}
}
