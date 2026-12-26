package quickpod

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/geocine/aitoolkit/internal/provision"
	"github.com/geocine/aitoolkit/internal/provision/mockkit"
	"github.com/geocine/aitoolkit/internal/provision/quickpod/quickpodmock"
)

var t0 = time.Date(2026, 10, 24, 12, 0, 0, 0, time.UTC)

const key = "qpk_test1234.secretValue"

var a = adapter{}

// setup starts a mock with a FakeClock and points the adapter at it.
func setup(t *testing.T, o mockkit.Options) (*quickpodmock.Mock, *mockkit.FakeClock) {
	t.Helper()
	clock := mockkit.NewFakeClock(t0)
	o.Clock = clock
	m := quickpodmock.New(o)
	u := m.Start()
	t.Cleanup(m.Close)
	oldAPI, oldNow, oldProxy := API, now, UseProxy
	API, now = u, clock.Now
	rentCache.clear()
	t.Cleanup(func() { API, now, UseProxy = oldAPI, oldNow, oldProxy; rentCache.clear() })
	return m, clock
}

// stub points the adapter at a hand-written server (shapes the mock never sends).
func stub(t *testing.T, h http.HandlerFunc) {
	t.Helper()
	s := httptest.NewServer(h)
	t.Cleanup(s.Close)
	old := API
	API = s.URL
	rentCache.clear()
	t.Cleanup(func() { API = old; rentCache.clear() })
}

func class(t *testing.T, err error, want provision.Class) {
	t.Helper()
	if got := provision.ClassOf(err); got != want {
		t.Fatalf("class %q (%v), want %q", got, err, want)
	}
}

func lastReq(m *quickpodmock.Mock, path string) mockkit.Recorded {
	var out mockkit.Recorded
	for _, r := range m.Rec.Requests() {
		if r.Path == path {
			out = r
		}
	}
	return out
}

func TestRegisteredAndInfo(t *testing.T) {
	c, ok := provision.Lookup(provision.QuickPod)
	if !ok || c.Kind() != provision.QuickPod {
		t.Fatal("quickpod is not registered")
	}
	in := a.Info()
	if in.Stage != "stable" || in.Label != "QuickPod" || in.Caps.TemplateRequired || in.Caps.EnvFlagString ||
		in.Caps.HTTPS != "yes" || in.Caps.SelfDestroy != "key" || !in.Caps.StopKeepsDisk {
		t.Fatalf("info %+v", in)
	}
	if in.Caps.ImageDigestRef != "unconfirmed" || !in.Caps.ReportsInet || !in.Caps.ReportsDiskBW {
		t.Fatalf("image/bandwidth caps %+v", in.Caps)
	}
	if len(in.Unconfirmed) != 0 || slices.Contains(in.KeyScopes, "account:read") || !slices.Contains(in.KeyScopes, "templates:read") || in.KeysURL != "https://console.quickpod.io/settings" {
		t.Fatalf("unconfirmed/scopes %+v", in)
	}
}

func TestOffersMapping(t *testing.T) {
	m, _ := setup(t, mockkit.Options{})
	got, err := a.Offers(context.Background(), key, provision.OfferQuery{})
	if err != nil {
		t.Fatal(err)
	}
	// 1 GPU by default; the offline 4090 and the 4-GPU row are dropped.
	var ids []string
	for _, o := range got {
		ids = append(ids, o.ID)
	}
	if want := []string{"6289141", "6302336", "7000001"}; !slices.Equal(ids, want) {
		t.Fatalf("ids %v, want %v (sorted by price)", ids, want)
	}
	o := got[0]
	if o.Provider != provision.QuickPod || o.GPU != "RTX 5060 Ti" || o.GPUCount != 1 || o.VRAMGB != 16 {
		t.Fatalf("offer %+v", o)
	}
	// 0.14 compute + 0.1 $/TB-h x 100 GB / 1024
	if o.PricePerHour != 0.149766 || o.StoppedPricePerHour == nil || *o.StoppedPricePerHour != 0.009766 {
		t.Fatalf("price %v stopped %v", o.PricePerHour, o.StoppedPricePerHour)
	}
	if o.Reliability == nil || *o.Reliability != 0.982958 || o.Location != "US, Indiana, Carmel" ||
		o.MaxDiskGB == nil || *o.MaxDiskGB != 444 || !o.HTTPS || o.Availability != "available" || o.Host == nil || o.Fit != nil {
		t.Fatalf("offer fields %+v", o)
	}
	if got[1].VRAMGB != 24 || got[1].PricePerHour != 0.194648 || got[2].GPU != "RTX A6000" || got[2].VRAMGB != 48 {
		t.Fatalf("others %+v %+v", got[1], got[2])
	}
	// /rentable is public: no credentials go with it.
	r := lastReq(m, "/rentable")
	if r.Header.Get("X-API-Key") != "" || r.Header.Get("Authorization") != "" || r.RawQuery != "" {
		t.Fatalf("rentable request %+v", r)
	}
}

func TestOffersFilters(t *testing.T) {
	setup(t, mockkit.Options{})
	for _, c := range []struct {
		name string
		q    provision.OfferQuery
		want []string
	}{
		{"min vram", provision.OfferQuery{MinVRAMGB: 20}, []string{"6302336", "7000001"}},
		{"max vram exclusive", provision.OfferQuery{MaxVRAMGB: 24}, []string{"6289141"}},
		{"max vram above", provision.OfferQuery{MaxVRAMGB: 25}, []string{"6289141", "6302336"}},
		{"tier 24", provision.OfferQuery{MinVRAMGB: 21, MaxVRAMGB: 29}, []string{"6302336"}},
		{"gpu substring", provision.OfferQuery{GPU: "3090"}, []string{"6302336"}},
		{"gpu case", provision.OfferQuery{GPU: "rtx a6000"}, []string{"7000001"}},
		{"count", provision.OfferQuery{GPUCount: 4}, []string{"72868451"}},
		{"disk", provision.OfferQuery{DiskGB: 500}, []string{"6302336", "7000001"}},
		{"price", provision.OfferQuery{MaxPrice: 0.2}, []string{"6289141", "6302336"}},
		{"fast", provision.OfferQuery{Fast: true}, []string{"6289141", "7000001"}},
		{"limit", provision.OfferQuery{Limit: 1}, []string{"6289141"}},
	} {
		got, err := a.Offers(context.Background(), key, c.q)
		if err != nil {
			t.Fatal(err)
		}
		var ids []string
		for _, o := range got {
			ids = append(ids, o.ID)
		}
		if !slices.Equal(ids, c.want) {
			t.Errorf("%s: %v, want %v", c.name, ids, c.want)
		}
	}
	// The disk is priced: 500 GB on the 3090 host at 0.15 $/TB-h.
	got, _ := a.Offers(context.Background(), key, provision.OfferQuery{GPU: "3090", DiskGB: 500})
	if got[0].PricePerHour != 0.253242 || *got[0].StoppedPricePerHour != 0.073242 {
		t.Fatalf("disk price %+v", got[0])
	}
	// Below 30 GB QuickPod creates and bills 30 GB.
	got, _ = a.Offers(context.Background(), key, provision.OfferQuery{GPU: "3090", DiskGB: 10})
	if *got[0].StoppedPricePerHour != 0.004395 {
		t.Fatalf("minimum disk price %+v", *got[0].StoppedPricePerHour)
	}
}

// A 0 or missing bandwidth passes Fast (D-15); only a reported value below
// the threshold drops the host.
func TestFastUnreported(t *testing.T) {
	var r rawOffer
	r.NumGPUs, r.GPUVRAM, r.Machine.Online = 1, 24576, true
	q := provision.OfferQuery{Fast: true}
	if !keep(r, q, 100, 1) {
		t.Fatal("no bandwidth reported must pass")
	}
	r.Machine.InetDown = 499
	if keep(r, q, 100, 1) {
		t.Fatal("499 Mbps must not pass")
	}
	r.Machine.InetDown, r.Machine.DiskBW = 500, 299
	if keep(r, q, 100, 1) {
		t.Fatal("299 MB/s disk must not pass")
	}
	r.Machine.DiskBW = 300
	if !keep(r, q, 100, 1) {
		t.Fatal("500 Mbps and 300 MB/s pass")
	}
}

// A machine with less free space than max_disk_size can be rented with
// only what is free (hostfit.FromQuickPod reads it the same way).
func TestOffersMaxDiskIsFreeSpace(t *testing.T) {
	row := map[string]any{"id": 7, "gpu_type": "NVIDIA GeForce RTX 3090", "num_gpus": 1, "gpu_vram": 24576,
		"hourly_cost": 0.18, "max_disk_size": 444, "_machines": map[string]any{"online": true, "avail_disk_space": 200.6}}
	stub(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/update/offer_is_busy" {
			_, _ = w.Write([]byte("false"))
			return
		}
		json.NewEncoder(w).Encode([]map[string]any{row})
	})
	ctx := context.Background()
	got, err := a.Offers(ctx, key, provision.OfferQuery{DiskGB: 100})
	if err != nil || len(got) != 1 || got[0].MaxDiskGB == nil || *got[0].MaxDiskGB != 200 {
		t.Fatalf("offers %+v %v", got, err)
	}
	if h := got[0].Host; h == nil || int(h.DiskGB) != 200 {
		t.Fatalf("host disk %+v", got[0].Host)
	}
	if got, err := a.Offers(ctx, key, provision.OfferQuery{DiskGB: 300}); err != nil || len(got) != 0 {
		t.Fatalf("300 GB on a 200 GB-free machine kept: %+v %v", got, err)
	}
	_, err = a.Quote(ctx, key, "7", provision.OfferQuery{DiskGB: 300})
	class(t, err, provision.ClassInvalid)
	if err == nil || !strings.Contains(err.Error(), "this offer's 200 GB") {
		t.Fatalf("quote: %v", err)
	}
	// no free space reported: max_disk_size stands
	delete(row["_machines"].(map[string]any), "avail_disk_space")
	rentCache.clear()
	if got, err := a.Offers(ctx, key, provision.OfferQuery{DiskGB: 300}); err != nil || len(got) != 1 || *got[0].MaxDiskGB != 444 {
		t.Fatalf("without avail_disk_space: %+v %v", got, err)
	}
}

func TestOffersLimitCap(t *testing.T) {
	rows := make([]map[string]any, 250)
	for i := range rows {
		rows[i] = map[string]any{"id": i + 1, "gpu_type": "NVIDIA GeForce RTX 4090", "num_gpus": 1, "gpu_vram": 24564,
			"hourly_cost": 0.3, "max_disk_size": 500, "_machines": map[string]any{"online": true}}
	}
	stub(t, func(w http.ResponseWriter, r *http.Request) { json.NewEncoder(w).Encode(rows) })
	for _, c := range []struct{ limit, want int }{{0, 50}, {200, 200}, {500, 200}} {
		got, err := a.Offers(context.Background(), key, provision.OfferQuery{Limit: c.limit})
		if err != nil || len(got) != c.want {
			t.Errorf("limit %d: %d offers (%v), want %d", c.limit, len(got), err, c.want)
		}
	}
}

func TestQuote(t *testing.T) {
	m, _ := setup(t, mockkit.Options{})
	ctx := context.Background()
	o, err := a.Quote(ctx, key, "6302336", provision.OfferQuery{DiskGB: 200})
	if err != nil || o.PricePerHour != 0.209297 || o.ID != "6302336" {
		t.Fatalf("quote %+v %v", o, err)
	}
	if r := lastReq(m, "/update/offer_is_busy"); r.RawQuery != "offer_id=6302336" {
		t.Fatalf("busy check %q", r.RawQuery)
	}
	_, err = a.Quote(ctx, key, "6302336", provision.OfferQuery{DiskGB: 800})
	class(t, err, provision.ClassInvalid)
	_, err = a.Quote(ctx, key, "999", provision.OfferQuery{})
	class(t, err, provision.ClassCapacity)
	m.Occupy(6302336)
	_, err = a.Quote(ctx, key, "6302336", provision.OfferQuery{})
	class(t, err, provision.ClassCapacity)
}

func TestQuoteBusy(t *testing.T) {
	stub(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/update/offer_is_busy" {
			w.Write([]byte("true"))
			return
		}
		w.Write([]byte(`[{"id":7,"gpu_type":"NVIDIA GeForce RTX 3090","num_gpus":1,"gpu_vram":24576,"hourly_cost":0.2,"_machines":{"online":true}}]`))
	})
	_, err := a.Quote(context.Background(), key, "7", provision.OfferQuery{})
	class(t, err, provision.ClassCapacity)
}

func TestTemplates(t *testing.T) {
	m, _ := setup(t, mockkit.Options{})
	// version_tag is never read by createpod: only image_path counts.
	m.AddTemplate(quickpodmock.Template{UUID: "pinned", Name: "aitk pinned", ImagePath: "ghcr.io/geocine/aitoolkit-worker:f53a407", VersionTag: "ignored",
		DockerOptions: "--shm-size=16g -p   8675:8675"})
	// Another user's public template is listed by /templates but left out.
	m.AddTemplate(quickpodmock.Template{UUID: "theirs", Name: "aitk copy", ImagePath: "ghcr.io/someone/aitoolkit-worker:latest",
		DockerOptions: "-p 8675:8675", Public: true, UserID: quickpodmock.OtherUserID})
	// The account's own public template stays.
	m.AddTemplate(quickpodmock.Template{UUID: "mine-public", Name: "aitk shared", ImagePath: "ghcr.io/geocine/aitoolkit-worker:latest",
		DockerOptions: "-p 8675:8675", Public: true})
	got, err := a.Templates(context.Background(), key)
	if err != nil {
		t.Fatal(err)
	}
	want := []provision.Template{
		{ID: quickpodmock.AitkTemplateUUID, Name: "aitk headless", Image: "ghcr.io/geocine/aitoolkit-worker:latest", Ours: true, PublishesPort: true, HasToken: true},
		{ID: "pinned", Name: "aitk pinned", Image: "ghcr.io/geocine/aitoolkit-worker:f53a407", Ours: true, PublishesPort: true},
		{ID: "mine-public", Name: "aitk shared", Image: "ghcr.io/geocine/aitoolkit-worker:latest", Ours: true, PublishesPort: true},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("templates\n%+v\nwant\n%+v", got, want)
	}
	b, _ := json.Marshal(got)
	if strings.Contains(string(b), quickpodmock.TemplateToken) || strings.Contains(string(b), "docker_options") {
		t.Fatalf("docker_options leaked: %s", b)
	}
	r := lastReq(m, "/templates")
	if r.Header.Get("X-API-Key") != key || r.Header.Get("Authorization") != "ApiKey "+key {
		t.Fatalf("auth headers %v", r.Header)
	}
}

// createpod with the image, its port and env as an object: no template and
// no docker_options string.
func TestLaunchBody(t *testing.T) {
	m, _ := setup(t, mockkit.Options{})
	ctx := context.Background()
	spec := provision.LaunchSpec{Label: "aitk-abc", OfferID: "6302336", Image: "ghcr.io/geocine/aitoolkit-worker:f53a407", DiskGB: 150,
		Env: map[string]string{"AI_TOOLKIT_AUTH": "aitk_tok", "AITK_STUDIO_URL": "https://studio.example.com/x?a=1&b=2", "SPACED": "a b 'c' $HOME"}}
	ref, err := a.Launch(ctx, key, spec)
	if err != nil {
		t.Fatal(err)
	}
	if ref.ID == "" || ref.OfferID != "6302336" || ref.Label != "aitk-abc" {
		t.Fatalf("ref %+v (createpod answers with the pod_uuid)", ref)
	}
	r := lastReq(m, "/update/api/createpod")
	if r.Header.Get("X-API-Key") != key || r.Header.Get("Authorization") != "ApiKey "+key {
		t.Fatalf("auth headers %v", r.Header)
	}
	var body map[string]any
	if err := json.Unmarshal(r.Body, &body); err != nil {
		t.Fatal(err)
	}
	if len(body) != 6 || body["offers_id"] != 6302336.0 || body["disk_size"] != "150" || body["altname"] != "aitk-abc" ||
		body["image"] != "ghcr.io/geocine/aitoolkit-worker:f53a407" || fmt.Sprint(body["ports"]) != "[8675/http]" {
		t.Fatalf("body %v", body)
	}
	if _, has := body["template_uuid"]; has {
		t.Fatal("a template was sent with the image")
	}
	env, _ := body["env"].(map[string]any)
	if len(env) != 3 || env["SPACED"] != "a b 'c' $HOME" || env["AITK_STUDIO_URL"] != "https://studio.example.com/x?a=1&b=2" {
		t.Fatalf("env %v (values go as sent)", env)
	}
	p := m.Instances()[0]
	if p.Image != spec.Image || !p.Ports || p.Env["AI_TOOLKIT_AUTH"] != "aitk_tok" || p.TemplateUUID != "" {
		t.Fatalf("pod %+v", p)
	}

	// Another create on the same offer: busy.
	_, err = a.Launch(ctx, key, spec)
	class(t, err, provision.ClassCapacity)
}

// QuickPod before its templateless create: the image is refused, and the
// error says so without echoing a secret.
func TestLaunchImageRefused(t *testing.T) {
	m, _ := setup(t, mockkit.Options{})
	m.NoImageCreate = true
	_, err := a.Launch(context.Background(), key, provision.LaunchSpec{Label: "aitk-x", OfferID: "6302336", Image: "x/y:1", Env: map[string]string{"AI_TOOLKIT_AUTH": "aitk_secret_token"}})
	class(t, err, provision.ClassInvalid)
	if !strings.Contains(err.Error(), "templateless create isn't on") {
		t.Fatalf("error %v doesn't say why", err)
	}
	if strings.Contains(err.Error(), "aitk_secret_token") {
		t.Fatalf("error leaked the token: %v", err)
	}
}

func TestLaunchRefusesUnsafeEnv(t *testing.T) {
	m, _ := setup(t, mockkit.Options{})
	for _, env := range []map[string]string{{"A": "1\nB=2"}, {"A": "1\r"}, {"a": "1"}, {"A-B": "1"}} {
		_, err := a.Launch(context.Background(), key, provision.LaunchSpec{Label: "aitk-x", OfferID: "6302336", Image: "x/y:1", Env: env})
		class(t, err, provision.ClassInvalid)
	}
	_, err := a.Launch(context.Background(), key, provision.LaunchSpec{Label: "aitk-x", OfferID: "6302336"})
	class(t, err, provision.ClassInvalid)
	_, err = a.Launch(context.Background(), key, provision.LaunchSpec{Label: "aitk-x", OfferID: "abc", Image: "x/y:1"})
	class(t, err, provision.ClassInvalid)
	if n := len(m.Rec.Requests()); n != 0 {
		t.Fatalf("%d requests sent for refused launches", n)
	}
}

func TestLifecycle(t *testing.T) {
	m, clock := setup(t, mockkit.Options{Delays: mockkit.Delays{Provision: 3 * time.Second, Start: 6 * time.Second}})
	ctx := context.Background()
	ref, err := a.Launch(ctx, key, provision.LaunchSpec{Label: "aitk-life", OfferID: "6289141", DiskGB: 100,
		Image: "ghcr.io/geocine/aitoolkit-worker:latest", Env: map[string]string{"AI_TOOLKIT_AUTH": "aitk_tok"}})
	if err != nil {
		t.Fatal(err)
	}
	expect := func(want provision.Status) provision.Instance {
		t.Helper()
		in, err := a.Get(ctx, key, ref)
		if err != nil {
			t.Fatal(err)
		}
		if in.Status != want {
			t.Fatalf("status %s (%s), want %s", in.Status, in.ProviderStatus, want)
		}
		return in
	}
	// Resolved by offers_id + altname while the id is unknown.
	in := expect(provision.StatusCreating)
	if in.ProviderID == "" || in.Label != "aitk-life" || in.ProviderStatus != "-/running" || len(in.Endpoints) != 1 {
		t.Fatalf("creating %+v", in)
	}
	ref.ID = in.ProviderID
	clock.Advance(9 * time.Second)
	in = expect(provision.StatusRunning)
	seg, _, _ := strings.Cut(in.ProviderID, "-")
	want := []provision.Endpoint{{URL: "https://" + seg + "-8675.proxy.quickpod.io", Secure: true, Via: "proxy"}, {URL: "http://203.0.113.11:21829", Via: "direct"}}
	if !slices.Equal(in.Endpoints, want) || in.PortMissing {
		t.Fatalf("endpoints %+v", in.Endpoints)
	}
	if in.GPU != "RTX 5060 Ti" || in.GPUCount != 1 || in.VRAMGB != 16 || in.Location != "US, Indiana, Carmel" ||
		*in.PricePerHour != 0.149766 || *in.StoppedPricePerHour != 0.009766 || !in.CreatedAt.Equal(t0) ||
		!slices.Equal(in.Actions, []string{"stop", "terminate"}) {
		t.Fatalf("running %+v", in)
	}
	list, err := a.List(ctx, key, provision.LabelPrefix)
	if err != nil || len(list) != 1 || list[0].ProviderID != ref.ID {
		t.Fatalf("list %+v %v", list, err)
	}
	if list, _ := a.List(ctx, key, "other-"); len(list) != 0 {
		t.Fatalf("prefix filter %+v", list)
	}

	if err := a.Stop(ctx, key, ref.ID); err != nil {
		t.Fatal(err)
	}
	if r := lastReq(m, "/update/api/stoppod"); r.Method != http.MethodGet || r.RawQuery != "pod_uuid="+ref.ID {
		t.Fatalf("stop request %+v", r)
	}
	expect(provision.StatusStopping)
	clock.Advance(3 * time.Second)
	in = expect(provision.StatusStopped)
	if !slices.Equal(in.Actions, []string{"start", "terminate"}) {
		t.Fatalf("stopped actions %v", in.Actions)
	}
	if err := a.Start(ctx, key, ref.ID); err != nil {
		t.Fatal(err)
	}
	expect(provision.StatusStarting)
	clock.Advance(6 * time.Second)
	expect(provision.StatusRunning)

	logs, err := a.Logs(ctx, key, ref.ID, 1)
	if err != nil || logs != "aitk: listening on :8675" {
		t.Fatalf("logs %q %v", logs, err)
	}

	if err := a.Terminate(ctx, key, ref.ID); err != nil {
		t.Fatal(err)
	}
	// gpu_pods drops a destroyed pod: Get reads it as gone.
	_, err = a.Get(ctx, key, ref)
	class(t, err, provision.ClassNotFound)
	if err := a.Terminate(ctx, key, ref.ID); err != nil {
		t.Fatalf("terminate again: %v", err)
	}
	_, err = a.Get(ctx, key, provision.Ref{ID: "nope"})
	class(t, err, provision.ClassNotFound)
	err = a.Stop(ctx, key, "")
	class(t, err, provision.ClassInvalid)
}

// The 60 s creating window is measured on the adapter's clock.
func TestCreatingWindow(t *testing.T) {
	p := rawPod{Intended: "running", CreatedAt: t0.UnixMilli()}
	if s, _ := statusOf(p, t0.Add(59*time.Second)); s != provision.StatusCreating {
		t.Fatalf("59 s: %s", s)
	}
	if s, _ := statusOf(p, t0.Add(61*time.Second)); s != provision.StatusStarting {
		t.Fatalf("61 s: %s", s)
	}
}

func TestStatusTable(t *testing.T) {
	late := t0.Add(time.Hour)
	for _, c := range []struct {
		state, intended string
		destroyed       bool
		want            provision.Status
	}{
		{"running", "running", true, provision.StatusTerminated},
		{"exited", "exited", true, provision.StatusTerminated},
		{"running", "exited", false, provision.StatusStopping},
		{"running", "running", false, provision.StatusRunning},
		{"running", "", false, provision.StatusRunning},
		{"exited", "running", false, provision.StatusStarting},
		{"", "running", false, provision.StatusStarting},
		{"created", "running", false, provision.StatusStarting},
		{"exited", "exited", false, provision.StatusStopped},
		{"exited", "", false, provision.StatusStopped},
		{"dead", "running", false, provision.StatusFailed},
		{"paused", "exited", false, provision.StatusUnknown},
		{"", "", false, provision.StatusUnknown},
	} {
		p := rawPod{State: c.state, Intended: c.intended, Destroyed: c.destroyed, CreatedAt: t0.UnixMilli()}
		got, detail := statusOf(p, late)
		if got != c.want {
			t.Errorf("%q/%q destroyed=%v: %s, want %s", c.state, c.intended, c.destroyed, got, c.want)
		}
		if got == provision.StatusUnknown && !strings.Contains(detail, `"`+c.state+`"`) {
			t.Errorf("unknown detail %q lacks the raw state", detail)
		}
	}
}

func TestParse8675(t *testing.T) {
	for _, c := range []struct {
		in   string
		ip   string
		port int
		ok   bool
	}{
		{"8675 -> 1.2.3.4:40601", "1.2.3.4", 40601, true},
		// what the host agent writes: one linked entry per -p option
		{`8675 -> <a target="_new" href="http://203.0.113.11:21829">203.0.113.11:21829</a> |`, "203.0.113.11", 21829, true},
		{`7860 -> <a target="_new" href="http://1.2.3.4:40601">1.2.3.4:40601</a> |8675 -> <a target="_new" href="http://1.2.3.4:40602">1.2.3.4:40602</a> |`, "1.2.3.4", 40602, true},
		{`7860 -> <a target="_new" href="http://1.2.3.4:40601">1.2.3.4:40601</a> |`, "", 0, false},
		{"22 -> 1.2.3.4:40600 | 8675 -> 1.2.3.4:40601", "1.2.3.4", 40601, true},
		{"8675 -> 96.12.34.56:40601|22 -> 96.12.34.56:40600", "96.12.34.56", 40601, true},
		{"22 -> 1.2.3.4:40600, 8675/tcp -> 1.2.3.4:40602", "1.2.3.4", 40602, true},
		{"   8675/tcp   ->   5.6.7.8:1234   ", "5.6.7.8", 1234, true},
		{"18675 -> 1.2.3.4:40601", "", 0, false},
		{"22 -> 1.2.3.4:40600", "", 0, false},
		{"8675 -> host.example:40601", "", 0, false},
		{"8675 -> 1.2.3.4:99999", "", 0, false},
		{"8675 -> 1.2.3.4", "", 0, false},
		{"", "", 0, false},
	} {
		ip, port, ok := Parse8675(c.in)
		if ip != c.ip || port != c.port || ok != c.ok {
			t.Errorf("Parse8675(%q) = %q %d %v, want %q %d %v", c.in, ip, port, ok, c.ip, c.port, c.ok)
		}
	}
}

func TestProxyURL(t *testing.T) {
	if got := ProxyURL("a1b2c3d4-e5f6-4a7b-8c9d-0123456789ab"); got != "https://a1b2c3d4-8675.proxy.quickpod.io" {
		t.Fatalf("proxy %q", got)
	}
	UseProxy = false
	defer func() { UseProxy = true }()
	in := instanceOf(rawPod{Names: "a1b2-c3", State: "running", Intended: "running", PortMappings: "8675 -> 1.2.3.4:5"}, t0)
	if len(in.Endpoints) != 1 || in.Endpoints[0].Via != "direct" {
		t.Fatalf("UseProxy=false endpoints %+v", in.Endpoints)
	}
}

// createpod answers every failure of its database step as 406 "Database
// query failed" with the reason in message.
func TestCreate406(t *testing.T) {
	for msg, want := range map[string]provision.Class{
		"offer is busy":                                                 provision.ClassCapacity,
		"offer is occupied or offline":                                  provision.ClassCapacity,
		"offer or machine not found":                                    provision.ClassCapacity,
		"offer has no usable port range":                                provision.ClassCapacity,
		"not enough free GPU slots":                                     provision.ClassCapacity,
		"requested disk size 900GB exceeds the maximum disk size 444GB": provision.ClassInvalid,
		"pq: connection reset":                                          provision.ClassUnavailable,
	} {
		body, _ := json.Marshal(map[string]string{"error": "Database query failed", "message": msg})
		e := apiError("create", provision.Response{Status: http.StatusNotAcceptable, Body: body}, key)
		if e.Class != want || e.Message != msg {
			t.Errorf("%q: %s %q, want %s", msg, e.Class, e.Message, want)
		}
	}
}

func TestCreditErrors(t *testing.T) {
	for _, status := range []int{http.StatusPaymentRequired, http.StatusBadRequest} {
		m, _ := setup(t, mockkit.Options{})
		m.CreditStatus = status
		m.SetCredit(0.05) // 30 minutes of the 3090 at $0.19/h need $0.10
		_, err := a.Launch(context.Background(), key, provision.LaunchSpec{Label: "aitk-x", OfferID: "6302336", Image: "ghcr.io/geocine/aitoolkit-worker:latest"})
		class(t, err, provision.ClassCredit)
		var e *provision.Error
		if !errors.As(err, &e) || e.Status != status || !strings.Contains(e.Message, "$0.05 left") {
			t.Fatalf("credit error at %d: %+v", status, e)
		}
	}
	setup(t, mockkit.Options{Faults: mockkit.Faults{NoCredit: true}})
	_, err := a.Launch(context.Background(), key, provision.LaunchSpec{Label: "aitk-x", OfferID: "6302336", Image: "ghcr.io/geocine/aitoolkit-worker:latest"})
	class(t, err, provision.ClassCredit)
}

func TestCapacityAuthConflict(t *testing.T) {
	ctx := context.Background()
	setup(t, mockkit.Options{Faults: mockkit.Faults{NoCapacity: true}})
	_, err := a.Launch(ctx, key, provision.LaunchSpec{Label: "aitk-x", OfferID: "6302336", Image: "ghcr.io/geocine/aitoolkit-worker:latest"})
	class(t, err, provision.ClassCapacity)
	if e := err.(*provision.Error); e.Status != http.StatusNotAcceptable {
		t.Fatalf("status %d", e.Status)
	}

	setup(t, mockkit.Options{Faults: mockkit.Faults{Unauthorized: true}})
	_, err = a.Verify(ctx, key)
	class(t, err, provision.ClassAuth)

	m, _ := setup(t, mockkit.Options{})
	if _, err := a.Launch(ctx, key, provision.LaunchSpec{Label: "aitk-x", OfferID: "6302336", Image: "ghcr.io/geocine/aitoolkit-worker:latest"}); err != nil {
		t.Fatal(err)
	}
	pods := m.Instances()
	id := pods[0].UUID
	// Another account's pod reads as a missing one: QuickPod's 403
	// "You do not have permission" -> not_found.
	err = a.Stop(ctx, "qpk_other.key", id)
	class(t, err, provision.ClassNotFound)
	// A 403 for a key without the scope stays auth.
	if e := apiError("stop", provision.Response{Status: http.StatusForbidden, Body: []byte(`{"error":"API key does not have the required scope"}`)}, key); e.Class != provision.ClassAuth {
		t.Fatalf("scope 403 class %s", e.Class)
	}
	// Stopped, then someone else rents the GPU: start is 409 -> conflict.
	if err := a.Stop(ctx, key, id); err != nil {
		t.Fatal(err)
	}
	m.Occupy(6302336)
	err = a.Start(ctx, key, id)
	class(t, err, provision.ClassConflict)
	if e := err.(*provision.Error); e.Message != "This machine is in use at the moment (Offer is busy)" {
		t.Fatalf("conflict message %q", e.Message)
	}
	// Other provider text is kept in brackets.
	if e := apiError("start", provision.Response{Status: http.StatusConflict, Body: []byte(`{"message":"busy"}`)}, key); e.Message != "This machine is in use at the moment (busy)" {
		t.Fatalf("conflict message %q", e.Message)
	}
}

func TestRateLimited(t *testing.T) {
	setup(t, mockkit.Options{Faults: mockkit.Faults{RateLimitEvery: 2}})
	ctx := context.Background()
	if _, err := a.Verify(ctx, key); err != nil {
		t.Fatal(err)
	}
	_, err := a.Verify(ctx, key)
	class(t, err, provision.ClassRateLimited)
	if e := err.(*provision.Error); e.RetryAfter != 2*time.Second {
		t.Fatalf("retry after %v", e.RetryAfter)
	}
}

func TestVerify(t *testing.T) {
	m, _ := setup(t, mockkit.Options{})
	m.SetCredit(12.53)
	acc, err := a.Verify(context.Background(), key)
	if err != nil || acc.Credit == nil || *acc.Credit != 12.53 || acc.Detail != "$12.53 credit" {
		t.Fatalf("verify %+v %v", acc, err)
	}
	if r := lastReq(m, "/update/api/me"); r.Header.Get("X-API-Key") != key || r.Header.Get("Authorization") != "ApiKey "+key {
		t.Fatalf("auth headers %v", r.Header)
	}
}

func TestErrorClassesAndRedaction(t *testing.T) {
	for _, c := range []struct {
		op     string
		status int
		body   string
		want   provision.Class
	}{
		{"create", 400, `{"error":"insufficient_credit","current_credit":0.42}`, provision.ClassCredit},
		{"start", 409, `{"error":"insufficient_credit","action":"start"}`, provision.ClassCredit},
		{"create", 406, `{"message":"Duplicate or Invalid ID"}`, provision.ClassCapacity},
		{"create", 409, `{"message":"offer is busy"}`, provision.ClassCapacity},
		{"create", 400, `{"message":"The Offer Is Busy"}`, provision.ClassCapacity},
		{"start", 409, `{"message":"busy"}`, provision.ClassConflict},
		{"stop", 401, `{"error":"unauthorized"}`, provision.ClassAuth},
		{"stop", 403, `{"error":"forbidden"}`, provision.ClassAuth},
		{"stop", 400, `{"details":"pod_uuid is required"}`, provision.ClassInvalid},
		{"stop", 500, `oops`, provision.ClassUnavailable},
		{"stop", 502, ``, provision.ClassUnavailable},
		{"stop", 402, `{}`, provision.ClassCredit},
	} {
		e := apiError(c.op, provision.Response{Status: c.status, Body: []byte(c.body), Header: http.Header{}}, key)
		if e.Class != c.want || e.Message == "" {
			t.Errorf("%s %d %s: %s %q, want %s", c.op, c.status, c.body, e.Class, e.Message, c.want)
		}
	}
	if e := apiError("x", provision.Response{Status: 400, Body: []byte(`{"error":"","details":"d","message":"m"}`)}, key); e.Message != "d" {
		t.Errorf("first non-empty of error, details, message: %q", e.Message)
	}

	// A planted key never reaches an error.
	stub(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		w.Write([]byte(`{"error":"bad key ` + r.Header.Get("X-API-Key") + `"}`))
	})
	_, err := a.Verify(context.Background(), key)
	if err == nil || strings.Contains(err.Error(), key) || !strings.Contains(err.Error(), "[redacted]") {
		t.Fatalf("key leaked: %v", err)
	}
}

// An error that echoes the createpod body carries no env value: the machine
// token and the S3 secret are redacted like the key, on an error status and
// on a 200 without success.
func TestLaunchRedactsEnv(t *testing.T) {
	for _, status := range []int{http.StatusBadRequest, http.StatusOK} {
		stub(t, func(w http.ResponseWriter, r *http.Request) {
			b, _ := io.ReadAll(r.Body)
			w.WriteHeader(status)
			json.NewEncoder(w).Encode(map[string]string{"error": "bad docker_options in " + string(b) + " for " + r.Header.Get("X-API-Key")})
		})
		_, err := a.Launch(context.Background(), key, provision.LaunchSpec{Label: "aitk-x", OfferID: "6302336", Image: "x/y:1",
			Env: map[string]string{"AI_TOOLKIT_AUTH": "aitk_SECRETTOKEN123", "AITK_S3_SECRET_ACCESS_KEY": "S3SECRETVALUE", "AITK_X": "1"}})
		class(t, err, provision.ClassInvalid)
		msg := err.Error()
		for _, sec := range []string{"aitk_SECRETTOKEN123", "S3SECRETVALUE", key} {
			if strings.Contains(msg, sec) {
				t.Fatalf("%d: %q leaked: %s", status, sec, msg)
			}
		}
		if !strings.Contains(msg, `"AI_TOOLKIT_AUTH":"[redacted]"`) || !strings.Contains(msg, `"AITK_X":"1"`) {
			t.Fatalf("%d: message %s", status, msg)
		}
	}
}

// sim_crash: the pod reads running once (the node starts), then dead, which
// is failed, and the node stops.
func TestCrashAfterRunning(t *testing.T) {
	var mu sync.Mutex
	starts, stops := 0, 0
	factory := func(mockkit.NodeSpec) (string, func()) {
		mu.Lock()
		starts++
		mu.Unlock()
		return "http://127.0.0.1:45001", func() { mu.Lock(); stops++; mu.Unlock() }
	}
	setup(t, mockkit.Options{Faults: mockkit.Faults{CrashAfterRunning: true}, Node: factory})
	ctx := context.Background()
	ref, err := a.Launch(ctx, key, provision.LaunchSpec{Label: "aitk-crash", OfferID: "6302336", Image: "ghcr.io/geocine/aitoolkit-worker:latest",
		Env: map[string]string{"AI_TOOLKIT_AUTH": "aitk_tok"}})
	if err != nil {
		t.Fatal(err)
	}
	in, err := a.Get(ctx, key, ref)
	if err != nil || in.Status != provision.StatusRunning {
		t.Fatalf("first read %+v %v", in, err)
	}
	mu.Lock()
	if starts != 1 || stops != 0 {
		t.Fatalf("after running: %d starts, %d stops", starts, stops)
	}
	mu.Unlock()
	in, err = a.Get(ctx, key, provision.Ref{ID: in.ProviderID})
	if err != nil || in.Status != provision.StatusFailed || in.Detail != "QuickPod reports the container as dead." || in.ProviderStatus != "dead/running" {
		t.Fatalf("second read %+v %v", in, err)
	}
	mu.Lock()
	defer mu.Unlock()
	if starts != 1 || stops != 1 {
		t.Fatalf("after dead: %d starts, %d stops", starts, stops)
	}
}

// The pod runs the image with the env as sent and 8675 published: the node
// starts with our token.
func TestImagePodNode(t *testing.T) {
	var mu sync.Mutex
	var nodes []mockkit.NodeSpec
	factory := func(n mockkit.NodeSpec) (string, func()) {
		mu.Lock()
		nodes = append(nodes, n)
		mu.Unlock()
		return "http://127.0.0.1:45001", func() {}
	}
	setup(t, mockkit.Options{Node: factory})
	ctx := context.Background()
	ref, err := a.Launch(ctx, key, provision.LaunchSpec{Label: "aitk-env", OfferID: "6302336", Image: "ghcr.io/geocine/aitoolkit-worker:latest",
		Env: map[string]string{"AI_TOOLKIT_AUTH": "aitk_ours", "AITK_X": "a b"}})
	if err != nil {
		t.Fatal(err)
	}
	in, err := a.Get(ctx, key, ref)
	if err != nil || in.Status != provision.StatusRunning || in.PortMissing {
		t.Fatalf("%+v %v", in, err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(nodes) != 1 || nodes[0].Env["AI_TOOLKIT_AUTH"] != "aitk_ours" || nodes[0].Env["AITK_X"] != "a b" || nodes[0].Image != "ghcr.io/geocine/aitoolkit-worker:latest" {
		t.Fatalf("nodes %+v", nodes)
	}
}

func TestLogText(t *testing.T) {
	if got := logText(rawPod{Logs: "a<br>b<br/>"}); got != "a\nb\n" {
		t.Fatalf("tail %q", got)
	}
	got := logText(rawPod{Logs: "No Logs", ResponseLog: `Pulling ghcr.io/x\nDigest: sha256:1` + "\r"})
	if got != "QuickPod has no live log for this pod now (it may be stopped). Its last saved output:\nPulling ghcr.io/x\nDigest: sha256:1\n" {
		t.Fatalf("create output %q", got)
	}
	if got := logText(rawPod{}); got != "" {
		t.Fatalf("empty %q", got)
	}
}

func TestOffersCachesRentable(t *testing.T) {
	m, clock := setup(t, mockkit.Options{})
	ctx := context.Background()
	countRentable := func() int {
		n := 0
		for _, r := range m.Rec.Requests() {
			if r.Path == "/rentable" {
				n++
			}
		}
		return n
	}

	// Walking all 7 VRAM tiers (like gpupick.Recommend) hits /rentable once.
	for _, q := range []provision.OfferQuery{
		{MinVRAMGB: 21, MaxVRAMGB: 29, Fast: true},
		{MinVRAMGB: 28, MaxVRAMGB: 44, Fast: true},
		{MinVRAMGB: 43, MaxVRAMGB: 72, Fast: true},
		{MinVRAMGB: 72, MaxVRAMGB: 87, Fast: true},
		{MinVRAMGB: 86, MaxVRAMGB: 127, Fast: true},
		{MinVRAMGB: 126, MaxVRAMGB: 162, Fast: true},
		{MinVRAMGB: 162, Fast: true},
	} {
		if _, err := a.Offers(ctx, key, q); err != nil {
			t.Fatal(err)
		}
	}
	if n := countRentable(); n != 1 {
		t.Fatalf("7 tier queries made %d /rentable calls, want 1", n)
	}

	// Quote always reads /rentable fresh (sees newly occupied offers immediately).
	m.Occupy(6302336)
	if _, err := a.Quote(ctx, key, "6302336", provision.OfferQuery{}); provision.ClassOf(err) != provision.ClassCapacity {
		t.Fatalf("quote after occupy: %v", err)
	}
	if n := countRentable(); n != 2 {
		t.Fatalf("quote did not bypass rentable cache: %d calls", n)
	}

	// After 30 s the cache expires and Offers fetches again.
	clock.Advance(30 * time.Second)
	if _, err := a.Offers(ctx, key, provision.OfferQuery{MinVRAMGB: 21, MaxVRAMGB: 29}); err != nil {
		t.Fatal(err)
	}
	if n := countRentable(); n != 3 {
		t.Fatalf("after 30 s: %d /rentable calls, want 3", n)
	}

	// Concurrent callers share one flight and errors are never cached.
	var mu sync.Mutex
	calls := 0
	fail := true
	gate := make(chan struct{})
	stub(t, func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		calls++
		f := fail
		mu.Unlock()
		if f {
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		<-gate
		_, _ = w.Write([]byte(`[{"id":7,"gpu_type":"NVIDIA GeForce RTX 3090","num_gpus":1,"gpu_vram":24576,"hourly_cost":0.2,"_machines":{"online":true}}]`))
	})
	if _, err := a.Offers(ctx, key, provision.OfferQuery{}); provision.ClassOf(err) != provision.ClassUnavailable {
		t.Fatalf("expected 502 error, got %v", err)
	}
	mu.Lock()
	fail = false
	mu.Unlock()
	var wg sync.WaitGroup
	errs := make(chan error, 5)
	for i := range 5 {
		wg.Add(1)
		go func(minVRAM int) {
			defer wg.Done()
			_, err := a.Offers(ctx, key, provision.OfferQuery{MinVRAMGB: minVRAM})
			errs <- err
		}(i * 4)
	}
	time.Sleep(30 * time.Millisecond)
	close(gate)
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if calls != 2 {
		t.Fatalf("1 error + 5 concurrent calls made %d requests, want 2", calls)
	}
}
