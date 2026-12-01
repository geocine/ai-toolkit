package v1

// Server-to-server copies of model files (a LoRA trained on one GPU server,
// used for inference on another): POST /v1/files/fetch has this server pull
// one file from a URL (a signed /v1/files/content link on the other server,
// or a presigned bucket URL) into its models folder. Nothing passes through
// the browser or the studio unless the other server is only reachable
// through the studio's relay.
//
// The rules, so a fetch can neither be turned against this network nor leave
// a bad file behind:
//   - the dial goes through netguard (public addresses only, checked when
//     connecting), http(s) only, no redirects;
//   - sha256 is required and checked before the file is put in place: the
//     bytes usually travel plain http between rented servers;
//   - bytes land in <dir>/.parts/<sha>.part and are renamed when complete, so
//     a half file is never listed or loaded; a retry resumes with Range;
//   - one fetch per file (sha) at a time: asking again returns that task;
//   - an existing file is never overwritten: the same bytes are reused, a
//     different file of the same name gets <name>-<sha8>.<ext>;
//   - the URL (a bearer secret for that one file) is kept without its query.

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/netguard"
	"github.com/geocine/aitoolkit/internal/safepath"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// FetchTask is one pull into the models folder.
type FetchTask struct {
	ID        string     `json:"id"`
	State     string     `json:"state"` // running | done | failed
	Source    string     `json:"source"`
	Root      string     `json:"root"`
	Path      string     `json:"path"`     // final path under the root (may differ from the asked one: never overwritten)
	FullPath  string     `json:"abs_path"` // on this server, e.g. for an inference request's model.loras[].path
	SHA256    string     `json:"sha256"`
	Bytes     int64      `json:"bytes"`
	Total     int64      `json:"total"`
	Reused    bool       `json:"reused"` // the file was already here: nothing was downloaded
	Error     string     `json:"error"`
	StartedAt time.Time  `json:"started_at"`
	EndedAt   *time.Time `json:"ended_at"`
}

var fetches = struct {
	sync.Mutex
	byID  map[string]*FetchTask
	bySHA map[string]*FetchTask // running ones, root+sha
}{byID: map[string]*FetchTask{}, bySHA: map[string]*FetchTask{}}

// fetchClient dials only public addresses (tests and AITK_PROVISION_SIMULATE
// swap it for one that allows loopback).
var fetchClient = func() *http.Client {
	c := netguard.NewClient(netguard.Options{Timeout: netguard.NoTimeout, HeaderTimeout: 60 * time.Second})
	c.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return c
}()

func init() {
	if os.Getenv("AITK_PROVISION_SIMULATE") == "1" {
		c := netguard.NewClient(netguard.Options{AllowLoopback: true, Timeout: netguard.NoTimeout})
		c.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
		fetchClient = c
	}
}

type fetchBody struct {
	URL    string `json:"url"`
	Root   string `json:"root"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Size   int64  `json:"size"`
}

func redactURL(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return ""
	}
	u.RawQuery, u.User, u.Fragment = "", nil, ""
	return u.String()
}

func fetchFile(w http.ResponseWriter, r *http.Request) {
	var b fetchBody
	if !v1api.Decode(w, r, &b) {
		return
	}
	u, err := url.Parse(b.URL)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "url must be an http(s) URL")
		return
	}
	if b.Root == "" {
		b.Root = "models"
	}
	if b.Root != "models" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "root must be models: fetched files go to the models folder")
		return
	}
	b.SHA256 = strings.ToLower(strings.TrimSpace(b.SHA256))
	if len(b.SHA256) != 64 || strings.Trim(b.SHA256, "0123456789abcdef") != "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "sha256 (64 hex characters) is required: it is checked before the file is put in place")
		return
	}
	dir, err := rootDir(r.Context(), b.Root)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	rel := strings.TrimPrefix(path.Clean("/"+strings.ReplaceAll(b.Path, `\`, "/")), "/")
	if rel == "" || rel == "." || strings.HasPrefix(path.Base(rel), ".") {
		v1api.Fail(w, v1api.CodeInvalidRequest, "path must name a file under the models folder, e.g. loras/my_lora.safetensors")
		return
	}
	full := safepath.Resolve(filepath.Join(dir, filepath.FromSlash(rel)), []string{dir})
	if full == "" {
		v1api.Fail(w, v1api.CodeForbidden, "path is outside the models folder")
		return
	}

	fetches.Lock()
	if t := fetches.bySHA[b.Root+"|"+b.SHA256]; t != nil {
		cp := *t
		fetches.Unlock()
		v1api.JSON(w, http.StatusAccepted, cp)
		return
	}
	t := &FetchTask{ID: newFetchID(), State: "running", Source: redactURL(b.URL), Root: b.Root, Path: rel, FullPath: full, SHA256: b.SHA256, Total: b.Size, StartedAt: time.Now().UTC()}
	fetches.byID[t.ID] = t
	fetches.bySHA[b.Root+"|"+b.SHA256] = t
	fetches.Unlock()

	go runFetch(context.WithoutCancel(r.Context()), t, b.URL, dir)
	fetches.Lock()
	cp := *t
	fetches.Unlock()
	v1api.JSON(w, http.StatusAccepted, cp)
}

func newFetchID() string {
	var b [6]byte
	_, _ = rand.Read(b[:])
	return "f_" + hex.EncodeToString(b[:])
}

func fetchUpdate(t *FetchTask, fn func(t *FetchTask)) {
	fetches.Lock()
	fn(t)
	fetches.Unlock()
}

func fetchFinish(t *FetchTask, err error) {
	now := time.Now().UTC()
	fetches.Lock()
	defer fetches.Unlock()
	t.EndedAt = &now
	if err != nil {
		t.State, t.Error = "failed", err.Error()
	} else {
		t.State = "done"
	}
	delete(fetches.bySHA, t.Root+"|"+t.SHA256)
	// keep the last 100 finished tasks
	if len(fetches.byID) > 100 {
		old := []*FetchTask{}
		for _, x := range fetches.byID {
			if x.EndedAt != nil {
				old = append(old, x)
			}
		}
		sort.Slice(old, func(i, j int) bool { return old[i].EndedAt.Before(*old[j].EndedAt) })
		for _, x := range old[:max(0, len(fetches.byID)-100)] {
			delete(fetches.byID, x.ID)
		}
	}
}

// placeFor picks where the file goes: the asked path, the same bytes already
// there (reuse), or <name>-<sha8>.<ext> next to a different file of that name.
func fetchPlace(ctx context.Context, full, sha string) (string, bool, error) {
	for _, cand := range []string{full, fetchSuffix(full, sha[:8])} {
		st, err := os.Stat(cand)
		if os.IsNotExist(err) {
			return cand, false, nil
		}
		if err != nil {
			return "", false, err
		}
		if st.IsDir() {
			continue
		}
		if have, err := cachedHash(ctx, cand); err == nil && have == sha {
			return cand, true, nil
		}
	}
	return "", false, fmt.Errorf("%s and %s both exist with other contents", filepath.Base(full), filepath.Base(fetchSuffix(full, sha[:8])))
}

func fetchSuffix(p, s string) string {
	ext := filepath.Ext(p)
	return strings.TrimSuffix(p, ext) + "-" + s + ext
}

func runFetch(ctx context.Context, t *FetchTask, rawURL, root string) {
	dst, reused, err := fetchPlace(ctx, t.FullPath, t.SHA256)
	if err != nil {
		fetchFinish(t, err)
		return
	}
	relOf := func(p string) string { r, _ := filepath.Rel(root, p); return filepath.ToSlash(r) }
	fetchUpdate(t, func(t *FetchTask) { t.FullPath, t.Path = dst, relOf(dst) })
	if reused {
		fetchUpdate(t, func(t *FetchTask) { t.Reused = true })
		fetchFinish(t, nil)
		return
	}
	parts := filepath.Join(filepath.Dir(dst), ".parts")
	if err := os.MkdirAll(parts, 0o755); err != nil {
		fetchFinish(t, err)
		return
	}
	part := filepath.Join(parts, t.SHA256+".part")
	if err := fetchDownload(ctx, t, rawURL, part); err != nil {
		fetchFinish(t, fmt.Errorf("download from %s: %w", t.Source, err))
		return
	}
	got, err := fetchHashFile(part)
	if err != nil {
		fetchFinish(t, err)
		return
	}
	if got != t.SHA256 {
		_ = os.Remove(part)
		fetchFinish(t, fmt.Errorf("sha256 mismatch: got %s, want %s; the file was discarded", got, t.SHA256))
		return
	}
	// never overwrite: another fetch or an upload may have taken the name meanwhile
	if _, err := os.Stat(dst); err == nil {
		if dst, reused, err = fetchPlace(ctx, t.FullPath, t.SHA256); err != nil || reused {
			_ = os.Remove(part)
			if reused {
				fetchUpdate(t, func(t *FetchTask) { t.FullPath, t.Path, t.Reused = dst, relOf(dst), true })
			}
			fetchFinish(t, err)
			return
		}
	}
	if err := retryLocked(func() error { return os.Rename(part, dst) }); err != nil {
		fetchFinish(t, err)
		return
	}
	fetchUpdate(t, func(t *FetchTask) { t.FullPath, t.Path = dst, relOf(dst) })
	_, _ = cachedHash(ctx, dst) // remembered, so the next fetch of these bytes is a reuse
	fetchFinish(t, nil)
}

// download appends to part from where it stopped (Range), up to 3 attempts.
func fetchDownload(ctx context.Context, t *FetchTask, rawURL, part string) error {
	var last error
	for attempt := 0; attempt < 3; attempt++ {
		if attempt > 0 {
			time.Sleep(time.Duration(attempt) * 2 * time.Second)
		}
		var have int64
		if st, err := os.Stat(part); err == nil {
			have = st.Size()
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
		if err != nil {
			return err
		}
		if have > 0 {
			req.Header.Set("Range", "bytes="+strconv.FormatInt(have, 10)+"-")
		}
		res, err := fetchClient.Do(req)
		if err != nil {
			last = err
			continue
		}
		flags := os.O_CREATE | os.O_WRONLY | os.O_APPEND
		switch {
		case res.StatusCode == http.StatusPartialContent && have > 0:
		case res.StatusCode == http.StatusOK:
			flags = os.O_CREATE | os.O_WRONLY | os.O_TRUNC // the server ignored Range: start over
			have = 0
		case res.StatusCode == http.StatusRequestedRangeNotSatisfiable && have > 0:
			res.Body.Close()
			return nil // already complete; the hash decides
		default:
			res.Body.Close()
			return fmt.Errorf("HTTP %d", res.StatusCode)
		}
		total := have + res.ContentLength
		if res.ContentLength < 0 {
			total = t.Total
		}
		fetchUpdate(t, func(t *FetchTask) { t.Bytes, t.Total = have, total })
		f, err := os.OpenFile(part, flags, 0o644)
		if err != nil {
			res.Body.Close()
			return err
		}
		_, err = io.Copy(f, &fetchProgress{r: res.Body, t: t})
		res.Body.Close()
		if cerr := f.Close(); err == nil {
			err = cerr
		}
		if err == nil {
			return nil
		}
		last = err
	}
	return last
}

type fetchProgress struct {
	r io.Reader
	t *FetchTask
}

func (p *fetchProgress) Read(b []byte) (int, error) {
	n, err := p.r.Read(b)
	if n > 0 {
		fetchUpdate(p.t, func(t *FetchTask) { t.Bytes += int64(n) })
	}
	return n, err
}

func fetchHashFile(p string) (string, error) {
	f, err := os.Open(p)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func getFetch(w http.ResponseWriter, r *http.Request) {
	fetches.Lock()
	t := fetches.byID[r.PathValue("id")]
	var cp FetchTask
	if t != nil {
		cp = *t
	}
	fetches.Unlock()
	if t == nil {
		v1api.Fail(w, v1api.CodeNotFound, "no such fetch")
		return
	}
	v1api.OK(w, cp)
}

func listFetches(w http.ResponseWriter, r *http.Request) {
	fetches.Lock()
	out := make([]FetchTask, 0, len(fetches.byID))
	for _, t := range fetches.byID {
		out = append(out, *t)
	}
	fetches.Unlock()
	sort.Slice(out, func(i, j int) bool { return out[i].StartedAt.After(out[j].StartedAt) })
	v1api.Items(w, out)
}

// fileHash is GET /v1/files/hash?root=&path=: a file's sha256 (cached by
// path, size and mtime), what a fetch on another server needs.
func fileHash(w http.ResponseWriter, r *http.Request) {
	_, _, full, rel, err := resolve(r)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	st, err := os.Stat(full)
	if err != nil || st.IsDir() || rel == "" {
		v1api.Fail(w, v1api.CodeNotFound, "no such file")
		return
	}
	sum, err := cachedHash(r.Context(), full)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	v1api.OK(w, map[string]any{"sha256": sum, "size": st.Size(), "abs_path": full})
}
