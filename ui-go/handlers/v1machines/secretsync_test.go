package v1machines

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"testing"

	"github.com/geocine/aitoolkit/internal/provision"
	"github.com/geocine/aitoolkit/internal/secrets"
	"github.com/geocine/aitoolkit/internal/settings"
	"github.com/geocine/aitoolkit/internal/state"
)

// A ready GPU server is given every saved secret and the token without being
// asked, once per change: an added one goes, a removed one is removed there.
func TestSecretsGoToEveryReadyServer(t *testing.T) {
	f, _ := newEnv(t)
	ctx := context.Background()
	givenMu.Lock()
	givenTo = map[string]given{}
	givenMu.Unlock()
	var mu sync.Mutex
	var got []string
	node := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		got = append(got, r.Method+" "+r.URL.Path+" "+string(b))
		mu.Unlock()
		w.WriteHeader(http.StatusNoContent)
	}))
	defer node.Close()
	f.relay = &provision.RelayTarget{MachineID: "mch_1", BaseURL: node.URL, Token: "node-token", Simulated: true}
	take := func() []string {
		mu.Lock()
		defer mu.Unlock()
		out := got
		got = nil
		slices.Sort(out)
		return out
	}

	if err := secrets.Set(ctx, "WANDB_API_KEY", "wandb-1"); err != nil {
		t.Fatal(err)
	}
	if err := state.SetSetting(ctx, settings.HFSecret, "hf_studio_token"); err != nil {
		t.Fatal(err)
	}
	syncSecrets(ctx)
	want := []string{`PATCH /v1/settings {"hf_token":"hf_studio_token"}`, `PUT /v1/secrets/WANDB_API_KEY {"value":"wandb-1"}`}
	if g := take(); !slices.Equal(g, want) {
		t.Fatalf("first pass sent %q, want %q", g, want)
	}
	syncSecrets(ctx)
	if g := take(); len(g) != 0 {
		t.Fatalf("nothing changed but sent %q", g)
	}

	// one added and the other removed
	if err := secrets.Set(ctx, "CIVITAI_TOKEN", "civ-2"); err != nil {
		t.Fatal(err)
	}
	if _, err := secrets.Delete(ctx, "WANDB_API_KEY"); err != nil {
		t.Fatal(err)
	}
	syncSecrets(ctx)
	want = []string{`DELETE /v1/secrets/WANDB_API_KEY `, `PATCH /v1/settings {"hf_token":"hf_studio_token"}`, `PUT /v1/secrets/CIVITAI_TOKEN {"value":"civ-2"}`}
	if g := take(); !slices.Equal(g, want) {
		t.Fatalf("after a change sent %q, want %q", g, want)
	}
}
