// Package v1machines serves /v1/providers (GPU provider keys, offers,
// templates and the manual setup guides) and /v1/machines (GPU servers this
// server rented: launch, watch, stop, link, relay). The work is done by
// provision.Default; see docs/headless.md, "GPU providers and machines".
package v1machines

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/geocine/aitoolkit/internal/bg"
	"github.com/geocine/aitoolkit/internal/hostfit"
	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/links"
	"github.com/geocine/aitoolkit/internal/logwin"
	"github.com/geocine/aitoolkit/internal/provision"
	"github.com/geocine/aitoolkit/internal/provision/relay"
	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/secrets"
	"github.com/geocine/aitoolkit/internal/settings"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/studioapi"
	"github.com/geocine/aitoolkit/internal/tunnel"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// relayMethods are the methods the relay forwards (one route each).
var relayMethods = []string{"GET", "POST", "PUT", "PATCH", "DELETE"}

func Register(mux *http.ServeMux) {
	bg.Go("machines", func(ctx context.Context) {
		if m := provision.Default; m != nil {
			m.Run(ctx)
		}
	})
	bg.Go("machine-secrets", secretSyncLoop)

	httpx.Handle(mux, "GET /v1/providers", listProviders)
	httpx.Handle(mux, "PUT /v1/providers/{kind}", setKey)
	httpx.Handle(mux, "DELETE /v1/providers/{kind}", removeKey)
	httpx.Handle(mux, "POST /v1/providers/{kind}/test", testKey)
	httpx.Handle(mux, "POST /v1/providers/{kind}/key/reveal", revealKey)
	httpx.Handle(mux, "GET /v1/providers/{kind}/offers", offers)
	httpx.Handle(mux, "GET /v1/providers/{kind}/templates", templates)
	httpx.Handle(mux, "GET /v1/providers/{kind}/instances", instances)
	httpx.Handle(mux, "POST /v1/providers/{kind}/adopt", adopt)

	registerProfiles(mux)

	httpx.Handle(mux, "GET /v1/machines", listMachines)
	httpx.Handle(mux, "POST /v1/machines", launch)
	httpx.Handle(mux, "GET /v1/machines/{id}", getMachine)
	httpx.Handle(mux, "PATCH /v1/machines/{id}", updateMachine)
	httpx.Handle(mux, "POST /v1/machines/{id}/stop", stopMachine)
	httpx.Handle(mux, "POST /v1/machines/{id}/start", startMachine)
	httpx.Handle(mux, "POST /v1/machines/{id}/terminate", terminateMachine)
	httpx.Handle(mux, "DELETE /v1/machines/{id}", forgetMachine)
	httpx.Handle(mux, "POST /v1/machines/{id}/link", linkMachine)
	httpx.Handle(mux, "GET /v1/machines/{id}/logs", machineLogs)
	httpx.Handle(mux, "GET /v1/machines/{id}/kept-logs", keptLogs)
	httpx.Handle(mux, "GET /v1/machines/{id}/kept-logs/{log}", keptLog)
	httpx.Handle(mux, "POST /v1/machines/{id}/hf-token", sendHFToken)
	httpx.Handle(mux, "POST /v1/machines/{id}/secrets", sendSecrets)
	// a worker dials this; its handshake is the credential (internal/tunnel)
	httpx.Handle(mux, "GET "+tunnel.Path, tunnel.Default.ServeHTTP)
	for _, m := range relayMethods {
		httpx.Handle(mux, m+" /v1/machines/{id}/relay/{path...}", relayMachine)
	}
}

// ---- helpers ----

// DetailedError is an error that answers with details next to its code and
// message (v1api.FailDetails), e.g. a launch the image check blocked:
// 422 image_blocked with the checks in error.details.
type DetailedError interface {
	error
	V1Details() (code, message string, details any)
}

// respond writes err: a DetailedError with its details, an adapter error
// through provision.V1 (with Retry-After on 429), else a v1api.Problem or 500.
func respond(w http.ResponseWriter, r *http.Request, err error) {
	var d DetailedError
	if errors.As(err, &d) {
		code, msg, details := d.V1Details()
		v1api.FailDetails(w, code, msg, details)
		return
	}
	if code, msg, after, ok := provision.V1(err); ok {
		v1api.FailAfter(w, code, msg, after)
		return
	}
	v1api.Respond(w, r, err)
}

// kindOf reads {kind}; a kind that is unknown or disabled answers 404.
func kindOf(w http.ResponseWriter, r *http.Request) (provision.Kind, bool) {
	k, ok := provision.ParseKind(r.PathValue("kind"))
	if ok {
		_, ok = provision.Lookup(k)
	}
	if !ok {
		v1api.Fail(w, v1api.CodeNotFound, "unknown provider")
	}
	return k, ok
}

// localCaller: studioapi.LocalCaller. This holds in either mode; studio
// API mode's Gate checks the same Host on every route.
func localCaller(r *http.Request) bool { return studioapi.LocalCaller(r) }

// guard is the open-server guard: a server without AI_TOOLKIT_AUTH or API
// keys rents GPUs only for requests from this machine (localCaller).
func guard(w http.ResponseWriter, r *http.Request) bool {
	if !httpx.IsOpen() || localCaller(r) {
		return true
	}
	v1api.Fail(w, v1api.CodeForbidden, "Set AI_TOOLKIT_AUTH on this server before it can rent GPUs for you.")
	return false
}

// authenticated reports whether r carried this server's own credentials
// (AI_TOOLKIT_AUTH or an API key), came from a signed-in browser of this
// origin (httpx.Auth checked its session cookie), or came from this machine
// to an open server. Only then does the relay add the machine's token; a
// request that reached the relay without them (a public media GET, a signed
// link) is forwarded with no credentials and the machine decides.
func authenticated(r *http.Request) bool {
	if httpx.IsOpen() {
		return localCaller(r)
	}
	if httpx.Authenticated(r) {
		return true
	}
	scheme, token, ok := strings.Cut(r.Header.Get("Authorization"), " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") || token == "" {
		return false
	}
	if want := os.Getenv("AI_TOOLKIT_AUTH"); want != "" && subtle.ConstantTimeCompare([]byte(token), []byte(want)) == 1 {
		return true
	}
	return state.VerifyKey(r.Context(), token)
}

// boolQ reads a boolean query param: 1 or true.
func boolQ(r *http.Request, name string) bool {
	v := strings.TrimSpace(r.URL.Query().Get(name))
	return v == "1" || strings.EqualFold(v, "true")
}

// queryReader collects the first bad number of a query.
type queryReader struct {
	r   *http.Request
	err error
}

func (q *queryReader) int(name string, lo, hi int) int {
	v := strings.TrimSpace(q.r.URL.Query().Get(name))
	if v == "" || q.err != nil {
		return 0
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < lo || n > hi {
		q.err = v1api.Errorf(v1api.CodeInvalidRequest, name+" must be a whole number from "+strconv.Itoa(lo)+" to "+strconv.Itoa(hi))
		return 0
	}
	return n
}

func (q *queryReader) price(name string) float64 {
	v := strings.TrimSpace(q.r.URL.Query().Get(name))
	if v == "" || q.err != nil {
		return 0
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil || !(f > 0) || f > 1e6 {
		q.err = v1api.Errorf(v1api.CodeInvalidRequest, name+" must be a price above 0 ($/h)")
		return 0
	}
	return f
}

// decodeOptional reads an optional JSON body: an empty body leaves v as is.
func decodeOptional(w http.ResponseWriter, r *http.Request, v any) bool {
	body, err := io.ReadAll(io.LimitReader(r.Body, v1api.MaxJSONBody))
	if err != nil {
		v1api.Fail(w, v1api.CodeInvalidRequest, "could not read the request body")
		return false
	}
	if len(bytes.TrimSpace(body)) == 0 {
		return true
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	return v1api.Decode(w, r, v)
}

// ---- providers ----

func listProviders(w http.ResponseWriter, r *http.Request) {
	items, err := provision.Default.Providers(r.Context())
	if err != nil {
		respond(w, r, err)
		return
	}
	v1api.Items(w, items)
}

func setKey(w http.ResponseWriter, r *http.Request) {
	k, ok := kindOf(w, r)
	if !ok || !guard(w, r) {
		return
	}
	var in provision.ProviderUpdate
	if !v1api.Decode(w, r, &in) {
		return
	}
	v, err := provision.Default.SetKey(r.Context(), k, in)
	if err != nil {
		respond(w, r, err)
		return
	}
	v1api.OK(w, v)
}

func removeKey(w http.ResponseWriter, r *http.Request) {
	k, ok := kindOf(w, r)
	if !ok {
		return
	}
	if err := provision.Default.RemoveKey(r.Context(), k); err != nil {
		respond(w, r, err)
		return
	}
	v1api.NoContent(w)
}

// revealKey answers the key itself, so it can be copied to another setup.
// POST, so a signed-in browser's cookie counts only from this origin
// (httpx.Auth), and an open server answers only this machine (guard).
func revealKey(w http.ResponseWriter, r *http.Request) {
	k, ok := kindOf(w, r)
	if !ok || !guard(w, r) {
		return
	}
	v, err := provision.Default.RevealKey(r.Context(), k)
	if err != nil {
		respond(w, r, err)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	v1api.OK(w, v)
}

func testKey(w http.ResponseWriter, r *http.Request) {
	k, ok := kindOf(w, r)
	if !ok {
		return
	}
	res, err := provision.Default.Test(r.Context(), k)
	if err != nil {
		respond(w, r, err)
		return
	}
	v1api.OK(w, res)
}

// offerQuery parses every OfferQuery param of GET /v1/providers/{kind}/offers.
func offerQuery(r *http.Request) (provision.OfferQuery, error) {
	get := func(name string) string { return strings.TrimSpace(r.URL.Query().Get(name)) }
	qr := &queryReader{r: r}
	q := provision.OfferQuery{
		GPU:       get("gpu"),
		MinVRAMGB: qr.int("min_vram_gb", 0, 1024),
		MaxPrice:  qr.price("max_price"),
		GPUCount:  qr.int("gpu_count", 1, 16),
		Cloud:     get("cloud"),
		DiskGB:    qr.int("disk_gb", 20, 2000),
		Limit:     qr.int("limit", 1, 200),
		Image:     get("image"),
		ShowAll:   boolQ(r, "show_all"),
		Fast:      boolQ(r, "fast"),
		MaxVRAMGB: qr.int("max_vram_gb", 0, 1024),
	}
	if qr.err != nil {
		return q, qr.err
	}
	if q.Cloud != "" && q.Cloud != "secure" && q.Cloud != "community" {
		return q, v1api.Errorf(v1api.CodeInvalidRequest, "cloud must be secure or community")
	}
	if len(q.Image) > 1024 || strings.ContainsAny(q.Image, " \t\r\n") {
		return q, v1api.Errorf(v1api.CodeInvalidRequest, "image must be an image reference without spaces")
	}
	if a := get("model"); a != "" {
		q.Model = &hostfit.ModelRef{Arch: a}
	}
	return q, nil
}

func offers(w http.ResponseWriter, r *http.Request) {
	k, ok := kindOf(w, r)
	if !ok {
		return
	}
	q, err := offerQuery(r)
	if err != nil {
		respond(w, r, err)
		return
	}
	items, err := provision.Default.Offers(r.Context(), k, q)
	if err != nil {
		respond(w, r, err)
		return
	}
	v1api.Items(w, items)
}

func templates(w http.ResponseWriter, r *http.Request) {
	k, ok := kindOf(w, r)
	if !ok {
		return
	}
	items, err := provision.Default.Templates(r.Context(), k)
	if err != nil {
		respond(w, r, err)
		return
	}
	v1api.Items(w, items)
}

// ---- machines ----

func listMachines(w http.ResponseWriter, r *http.Request) {
	items, err := provision.Default.List(r.Context(), boolQ(r, "active"))
	if err != nil {
		respond(w, r, err)
		return
	}
	v1api.Items(w, items)
}

func launch(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, v1api.MaxJSONBody))
	if err != nil {
		v1api.Fail(w, v1api.CodeInvalidRequest, "couldn't read the request body")
		return
	}
	var req provision.LaunchRequest
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(body, &fields); err != nil {
		v1api.Fail(w, v1api.CodeInvalidRequest, "invalid JSON body: "+err.Error())
		return
	}
	// a launch profile first, then the body over it: a key the request sends
	// wins (false and "" included), a key it leaves out keeps the profile's
	profileRemote := false
	var pid string
	if raw, ok := fields["profile_id"]; ok && json.Unmarshal(raw, &pid) == nil && pid != "" {
		var err error
		if profileRemote, err = provision.ApplyProfile(r.Context(), pid, &req); err != nil {
			v1api.Respond(w, r, err)
			return
		}
	}
	resolved := req.ProfileID // the id, when profile_id named it by name
	if err := json.Unmarshal(body, &req); err != nil {
		v1api.Fail(w, v1api.CodeInvalidRequest, "invalid JSON body: "+err.Error())
		return
	}
	req.ProfileID = resolved
	if _, named := fields["copy_remote"]; !named && !profileRemote {
		// results go to the default remote unless the launch says otherwise
		// ("copy_remote": "" launches with none)
		if v, ok, _ := state.Setting(r.Context(), state.SettingSyncRemoteDefault); ok && v != "" {
			if rem, err := remote.Get(r.Context(), v); err == nil && rem != nil {
				req.CopyRemote = rem.Name
			}
		}
	}
	req.SelfURL = links.Origin(r, os.Getenv("AITK_PUBLIC_URL"))
	m, created, err := provision.Default.Launch(r.Context(), req, r.Header.Get("Origin"))
	if err != nil {
		respond(w, r, err)
		return
	}
	if created {
		v1api.Created(w, m)
		return
	}
	v1api.OK(w, m)
}

func getMachine(w http.ResponseWriter, r *http.Request) {
	m, err := provision.Default.Get(r.Context(), r.PathValue("id"), boolQ(r, "refresh"))
	machineOrError(w, r, m, err)
}

func updateMachine(w http.ResponseWriter, r *http.Request) {
	var p provision.MachinePatch
	if !v1api.Decode(w, r, &p) {
		return
	}
	m, err := provision.Default.Update(r.Context(), r.PathValue("id"), p)
	machineOrError(w, r, m, err)
}

func stopMachine(w http.ResponseWriter, r *http.Request) {
	m, err := provision.Default.Stop(r.Context(), r.PathValue("id"))
	machineOrError(w, r, m, err)
}

func startMachine(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	m, err := provision.Default.Start(r.Context(), r.PathValue("id"))
	machineOrError(w, r, m, err)
}

func terminateMachine(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ConfirmSelf bool `json:"confirm_self"`
	}
	if !decodeOptional(w, r, &body) {
		return
	}
	m, err := provision.Default.Terminate(r.Context(), r.PathValue("id"), body.ConfirmSelf)
	machineOrError(w, r, m, err)
}

func machineOrError(w http.ResponseWriter, r *http.Request, m provision.Machine, err error) {
	if err != nil {
		respond(w, r, err)
		return
	}
	v1api.OK(w, m)
}

func forgetMachine(w http.ResponseWriter, r *http.Request) {
	if err := provision.Default.Forget(r.Context(), r.PathValue("id"), boolQ(r, "force")); err != nil {
		respond(w, r, err)
		return
	}
	v1api.NoContent(w)
}

// linkMachine is the only response that carries a machine's token.
func linkMachine(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	l, err := provision.Default.Link(r.Context(), r.PathValue("id"))
	if err != nil {
		respond(w, r, err)
		return
	}
	v1api.OK(w, l)
}

func machineLogs(w http.ResponseWriter, r *http.Request) {
	qr := &queryReader{r: r}
	tail := qr.int("tail", 1, 100000)
	if qr.err != nil {
		respond(w, r, qr.err)
		return
	}
	l, err := provision.Default.Logs(r.Context(), r.PathValue("id"), tail)
	if err != nil {
		respond(w, r, err)
		return
	}
	v1api.OK(w, l)
}

// keptLogs lists the logs this server copied from the machine while it ran:
// its own log ("server") and each run's.
func keptLogs(w http.ResponseWriter, r *http.Request) {
	l, err := provision.Default.KeptLogs(r.Context(), r.PathValue("id"))
	if err != nil {
		respond(w, r, err)
		return
	}
	v1api.OK(w, l)
}

// keptLog is a window of one kept log by byte offset, like a run's log.
func keptLog(w http.ResponseWriter, r *http.Request) {
	p, err := provision.Default.KeptLogPath(r.Context(), r.PathValue("id"), r.PathValue("log"))
	if err != nil {
		respond(w, r, err)
		return
	}
	if p == "" {
		respond(w, r, v1api.Errorf(v1api.CodeNotFound, "no kept log "+strconv.Quote(r.PathValue("log"))))
		return
	}
	logwin.Serve(w, r, p)
}

// sendHFToken gives a running GPU server this server's Hugging Face token
// (a server otherwise gets it only when it is created with copy_hf_token), so
// a run on it can download a gated base model. 204.
func sendHFToken(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	tok, err := settings.HFToken(r.Context())
	if err != nil {
		respond(w, r, err)
		return
	}
	if strings.TrimSpace(tok) == "" {
		respond(w, r, v1api.Errorf(v1api.CodeConflict, "this server has no Hugging Face token: save one under Secrets first"))
		return
	}
	t, err := provision.Default.RelayTarget(r.Context(), r.PathValue("id"))
	if err != nil {
		respond(w, r, err)
		return
	}
	if err := relay.CallJSON(r.Context(), t, http.MethodPatch, "/v1/settings", map[string]string{"hf_token": tok}, nil); err != nil {
		respond(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// sendSecrets gives a ready GPU server saved secrets (internal/secrets):
// POST /v1/machines/{id}/secrets {names?} (every saved one when names is
// left out). Its next jobs get them. 200 {sent: [names]}.
func sendSecrets(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	var b struct {
		Names *[]string `json:"names"`
	}
	if r.ContentLength != 0 && !v1api.Decode(w, r, &b) {
		return
	}
	var names []string
	if b.Names != nil {
		if len(*b.Names) == 0 {
			respond(w, r, v1api.Errorf(v1api.CodeInvalidRequest, "names is empty: leave it out to send every saved secret"))
			return
		}
		names = *b.Names
	}
	vals, err := secrets.Values(r.Context(), names)
	if err != nil {
		respond(w, r, err)
		return
	}
	if len(vals) == 0 {
		respond(w, r, v1api.Errorf(v1api.CodeConflict, "no secrets are saved on this server: add them under Secrets first"))
		return
	}
	t, err := provision.Default.RelayTarget(r.Context(), r.PathValue("id"))
	if err != nil {
		respond(w, r, err)
		return
	}
	sent := make([]string, 0, len(vals))
	for _, n := range slices.Sorted(maps.Keys(vals)) {
		err := relay.CallJSON(r.Context(), t, http.MethodPut, "/v1/secrets/"+url.PathEscape(n), map[string]string{"value": vals[n]}, nil)
		var ce *relay.CallError
		if errors.As(err, &ce) && ce.Status == http.StatusNotFound && len(sent) == 0 {
			respond(w, r, v1api.Errorf(v1api.CodeConflict, "this GPU server runs an older release that can't take secrets; create a new one to give it them at launch"))
			return
		}
		if err != nil {
			respond(w, r, err)
			return
		}
		sent = append(sent, n)
	}
	v1api.OK(w, map[string][]string{"sent": sent})
}

// relayMachine forwards to a ready machine (internal/provision/relay).
func relayMachine(w http.ResponseWriter, r *http.Request) {
	if !guard(w, r) {
		return
	}
	t, err := provision.Default.RelayTarget(r.Context(), r.PathValue("id"))
	if err != nil {
		respond(w, r, err)
		return
	}
	relay.Serve(w, r, t, r.PathValue("path"), authenticated(r))
}
