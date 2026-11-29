// Package session signs browsers in to the studio: a server-side session in
// the fork database, sent as an HttpOnly cookie, started by GitHub sign-in
// (github.go) or by the server's token. Agents and workers keep their bearer
// credentials; a cookie is never accepted on a worker (sessions exist only
// where the studio is served, mode.StudioUI).
package session

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/geocine/aitoolkit/internal/mode"
	"github.com/geocine/aitoolkit/internal/state"
)

const (
	// CookieName is the session cookie over https: __Host- keeps it to this
	// exact host, path / and Secure.
	CookieName = "__Host-aitk_session"
	// PlainCookieName is the cookie over plain http (http://127.0.0.1 while
	// testing), where browsers refuse Secure cookies.
	PlainCookieName = "aitk_session"
	// TTL is how long a session lasts since it was last used.
	TTL = 30 * 24 * time.Hour
	// cookieAge is the cookie's own lifetime, the most browsers keep one: the
	// session row decides when a session ends (TTL since last use), so the
	// cookie must outlive it however long the session slides.
	cookieAge = 400 * 24 * time.Hour
	// slideEvery bounds how often use pushes the expiry out (one write per
	// session per interval, not per request).
	slideEvery = 10 * time.Minute
)

// Session is a signed-in browser.
type Session struct {
	User    string    `json:"user"`   // GitHub login, or "token"
	Method  string    `json:"method"` // "github" or "token"
	Created time.Time `json:"created_at"`
	Expires time.Time `json:"expires_at"`
}

// Enabled reports whether this server takes sessions: only where the studio
// is served (tests switch it).
var Enabled = func() bool { return mode.Current().StudioUI() }

// Secure: the browser reached this server over https (directly, or through a
// proxy that says so). A spoofed X-Forwarded-Proto on plain http only makes
// the browser drop the cookie.
func Secure(r *http.Request) bool {
	return r.TLS != nil || strings.EqualFold(strings.TrimSpace(r.Header.Get("X-Forwarded-Proto")), "https")
}

func cookieName(r *http.Request) string {
	if Secure(r) {
		return CookieName
	}
	return PlainCookieName
}

func hash(v string) string {
	s := sha256.Sum256([]byte(v))
	return hex.EncodeToString(s[:])
}

// Lookup returns the request's live session, sliding its expiry with use.
func Lookup(r *http.Request) (Session, bool) {
	if !Enabled() || state.DB == nil {
		return Session{}, false
	}
	c, err := r.Cookie(cookieName(r))
	if err != nil || c.Value == "" || len(c.Value) > 128 {
		return Session{}, false
	}
	return lookup(r.Context(), hash(c.Value))
}

func lookup(ctx context.Context, id string) (Session, bool) {
	var s Session
	var created, seen, expires int64
	err := state.DB.QueryRowContext(ctx, `SELECT user, method, created_ms, seen_ms, expires_ms FROM sessions WHERE id = ?`, id).
		Scan(&s.User, &s.Method, &created, &seen, &expires)
	if err != nil {
		return Session{}, false
	}
	now := time.Now()
	if now.UnixMilli() >= expires {
		return Session{}, false
	}
	if now.Sub(time.UnixMilli(seen)) >= slideEvery {
		expires = now.Add(TTL).UnixMilli()
		state.DB.ExecContext(ctx, `UPDATE sessions SET seen_ms = ?, expires_ms = ? WHERE id = ?`, now.UnixMilli(), expires, id)
	}
	s.Created, s.Expires = time.UnixMilli(created), time.UnixMilli(expires)
	return s, true
}

// Start creates a session for user and sets its cookie.
func Start(w http.ResponseWriter, r *http.Request, user, method string) (Session, error) {
	if !Enabled() || state.DB == nil {
		return Session{}, errors.New("sessions are off on this server")
	}
	b := make([]byte, 32)
	if _, err := rand.Read(b); err != nil {
		return Session{}, err
	}
	value := base64.RawURLEncoding.EncodeToString(b)
	now := time.Now()
	s := Session{User: user, Method: method, Created: now, Expires: now.Add(TTL)}
	ctx := r.Context()
	state.DB.ExecContext(ctx, `DELETE FROM sessions WHERE expires_ms <= ?`, now.UnixMilli())
	if _, err := state.DB.ExecContext(ctx, `INSERT INTO sessions (id, user, method, created_ms, seen_ms, expires_ms) VALUES (?, ?, ?, ?, ?, ?)`,
		hash(value), user, method, now.UnixMilli(), now.UnixMilli(), s.Expires.UnixMilli()); err != nil {
		return Session{}, err
	}
	http.SetCookie(w, &http.Cookie{
		Name: cookieName(r), Value: value, Path: "/", MaxAge: int(cookieAge / time.Second),
		HttpOnly: true, Secure: Secure(r), SameSite: http.SameSiteLaxMode,
	})
	return s, nil
}

// End deletes the request's session (if any) and clears its cookie.
func End(w http.ResponseWriter, r *http.Request) error {
	var err error
	if c, e := r.Cookie(cookieName(r)); e == nil && c.Value != "" && state.DB != nil {
		_, err = state.DB.ExecContext(r.Context(), `DELETE FROM sessions WHERE id = ?`, hash(c.Value))
	}
	http.SetCookie(w, &http.Cookie{
		Name: cookieName(r), Value: "", Path: "/", MaxAge: -1,
		HttpOnly: true, Secure: Secure(r), SameSite: http.SameSiteLaxMode,
	})
	return err
}

// EndAll deletes every session (sign out everywhere).
func EndAll(ctx context.Context) (int64, error) {
	if state.DB == nil {
		return 0, nil
	}
	res, err := state.DB.ExecContext(ctx, `DELETE FROM sessions`)
	if err != nil {
		return 0, err
	}
	return res.RowsAffected()
}
