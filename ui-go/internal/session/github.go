package session

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/geocine/aitoolkit/internal/state"
)

// GitHub sign-in: the authorization code flow with state and PKCE, asking for
// no scopes (GET /user needs none). The GitHub token is used once to learn
// who signed in and then dropped.
//
//	AITK_GITHUB_CLIENT_ID, AITK_GITHUB_CLIENT_SECRET  an OAuth App's credentials
//	AITK_GITHUB_USERS                                  who may sign in (comma list)
//
// The first sign-in of a listed name pins that account's numeric id; from
// then on the id decides, so a rename, or someone later taking the name,
// changes nothing.

// GitHub's endpoints (tests point them at a fake).
var (
	GitHubAuthorizeURL = "https://github.com/login/oauth/authorize"
	GitHubTokenURL     = "https://github.com/login/oauth/access_token"
	GitHubAPIURL       = "https://api.github.com"
)

// CallbackPath is where GitHub sends the browser back; the OAuth App's
// callback URL is <origin> + CallbackPath.
const CallbackPath = "/v1/auth/github/callback"

const flowCookie = "aitk_oauth"

var client = &http.Client{Timeout: 20 * time.Second}

func clientID() string     { return strings.TrimSpace(os.Getenv("AITK_GITHUB_CLIENT_ID")) }
func clientSecret() string { return strings.TrimSpace(os.Getenv("AITK_GITHUB_CLIENT_SECRET")) }

// Users is AITK_GITHUB_USERS, lowercased.
func Users() []string {
	var out []string
	for _, u := range strings.Split(os.Getenv("AITK_GITHUB_USERS"), ",") {
		if u = strings.ToLower(strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(u), "@"))); u != "" {
			out = append(out, u)
		}
	}
	return out
}

// GitHubConfigured: the OAuth App and at least one allowed user are set.
func GitHubConfigured() bool {
	return clientID() != "" && clientSecret() != "" && len(Users()) > 0
}

// Origin is the scheme and host the browser used, for the callback URL.
// GitHub only sends the browser back to the OAuth App's registered callback,
// so a forged Host gets nowhere.
func Origin(r *http.Request) string {
	scheme := "http"
	if Secure(r) {
		scheme = "https"
	}
	host := r.Host
	if fh := strings.TrimSpace(strings.Split(r.Header.Get("X-Forwarded-Host"), ",")[0]); fh != "" {
		host = fh
	}
	return scheme + "://" + host
}

func random() string {
	b := make([]byte, 32)
	rand.Read(b)
	return base64.RawURLEncoding.EncodeToString(b)
}

// StartGitHub redirects the browser to GitHub, keeping state and the PKCE
// verifier in a short-lived cookie scoped to the callback.
func StartGitHub(w http.ResponseWriter, r *http.Request) {
	st, verifier := random(), random()
	http.SetCookie(w, &http.Cookie{
		Name: flowCookie, Value: st + "." + verifier, Path: CallbackPath, MaxAge: 600,
		HttpOnly: true, Secure: Secure(r), SameSite: http.SameSiteLaxMode,
	})
	sum := sha256.Sum256([]byte(verifier))
	q := url.Values{
		"client_id":             {clientID()},
		"redirect_uri":          {Origin(r) + CallbackPath},
		"state":                 {st},
		"code_challenge":        {base64.RawURLEncoding.EncodeToString(sum[:])},
		"code_challenge_method": {"S256"},
		"allow_signup":          {"false"},
	}
	http.Redirect(w, r, GitHubAuthorizeURL+"?"+q.Encode(), http.StatusFound)
}

// SignInError is a refused GitHub sign-in; Code goes back to the studio.
type SignInError struct {
	Code  string // "state", "denied", "not_allowed", "github"
	Login string
	Err   error
}

func (e *SignInError) Error() string {
	if e.Err != nil {
		return e.Code + ": " + e.Err.Error()
	}
	return e.Code
}

// FinishGitHub checks the callback, asks GitHub who signed in, and starts a
// session for an allowed account.
func FinishGitHub(w http.ResponseWriter, r *http.Request) (Session, error) {
	q := r.URL.Query()
	c, err := r.Cookie(flowCookie)
	http.SetCookie(w, &http.Cookie{Name: flowCookie, Value: "", Path: CallbackPath, MaxAge: -1, HttpOnly: true, Secure: Secure(r), SameSite: http.SameSiteLaxMode})
	if q.Get("error") != "" {
		return Session{}, &SignInError{Code: "denied", Err: errors.New(q.Get("error"))}
	}
	if err != nil {
		return Session{}, &SignInError{Code: "state", Err: errors.New("no sign-in in progress (it expires after 10 minutes)")}
	}
	st, verifier, _ := strings.Cut(c.Value, ".")
	if got := q.Get("state"); st == "" || verifier == "" || subtle.ConstantTimeCompare([]byte(got), []byte(st)) != 1 {
		return Session{}, &SignInError{Code: "state", Err: errors.New("state does not match")}
	}
	token, err := exchange(r.Context(), q.Get("code"), verifier, Origin(r)+CallbackPath)
	if err != nil {
		return Session{}, &SignInError{Code: "github", Err: err}
	}
	login, id, err := whoami(r.Context(), token)
	if err != nil {
		return Session{}, &SignInError{Code: "github", Err: err}
	}
	ok, err := Allowed(r.Context(), login, id)
	if err != nil {
		return Session{}, &SignInError{Code: "github", Err: err}
	}
	if !ok {
		return Session{}, &SignInError{Code: "not_allowed", Login: login}
	}
	return Start(w, r, login, "github")
}

func exchange(ctx context.Context, code, verifier, redirect string) (string, error) {
	if code == "" {
		return "", errors.New("no code in the callback")
	}
	form := url.Values{
		"client_id": {clientID()}, "client_secret": {clientSecret()},
		"code": {code}, "redirect_uri": {redirect}, "code_verifier": {verifier},
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, GitHubTokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")
	res, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer res.Body.Close()
	var body struct {
		AccessToken string `json:"access_token"`
		Error       string `json:"error"`
		Description string `json:"error_description"`
	}
	if err := json.NewDecoder(io.LimitReader(res.Body, 1<<16)).Decode(&body); err != nil {
		return "", fmt.Errorf("token exchange: HTTP %d", res.StatusCode)
	}
	if body.AccessToken == "" {
		if body.Error != "" {
			return "", fmt.Errorf("token exchange: %s %s", body.Error, body.Description)
		}
		return "", fmt.Errorf("token exchange: HTTP %d, no token", res.StatusCode)
	}
	return body.AccessToken, nil
}

func whoami(ctx context.Context, token string) (string, int64, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(GitHubAPIURL, "/")+"/user", nil)
	if err != nil {
		return "", 0, err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Accept", "application/vnd.github+json")
	res, err := client.Do(req)
	if err != nil {
		return "", 0, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return "", 0, fmt.Errorf("GET /user: HTTP %d", res.StatusCode)
	}
	var u struct {
		Login string `json:"login"`
		ID    int64  `json:"id"`
	}
	if err := json.NewDecoder(io.LimitReader(res.Body, 1<<20)).Decode(&u); err != nil || u.Login == "" || u.ID == 0 {
		return "", 0, errors.New("GET /user: no login or id")
	}
	return u.Login, u.ID, nil
}

func pinKey(user string) string { return "github_user_id:" + user }

// Allowed decides a GitHub account: an id pinned to a listed name gets in
// under any login; a listed login with no pin yet gets in and is pinned; a
// listed login whose pin is another id (the name changed hands) does not.
func Allowed(ctx context.Context, login string, id int64) (bool, error) {
	users := Users()
	sid := strconv.FormatInt(id, 10)
	for _, u := range users {
		pinned, _, err := state.Setting(ctx, pinKey(u))
		if err != nil {
			return false, err
		}
		if pinned == sid {
			return true, nil
		}
	}
	l := strings.ToLower(login)
	if !slices.Contains(users, l) {
		return false, nil
	}
	pinned, ok, err := state.Setting(ctx, pinKey(l))
	if err != nil {
		return false, err
	}
	if ok && pinned != "" {
		return false, nil // pinned to another account (checked above)
	}
	return true, state.SetSetting(ctx, pinKey(l), sid)
}
