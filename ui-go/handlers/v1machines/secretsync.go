package v1machines

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"log"
	"maps"
	"net/http"
	"net/url"
	"slices"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/provision"
	"github.com/geocine/aitoolkit/internal/provision/relay"
	"github.com/geocine/aitoolkit/internal/secrets"
	"github.com/geocine/aitoolkit/internal/settings"
)

// Every ready GPU server gets every saved secret and the Hugging Face token,
// without anyone asking: when it turns ready, and again whenever one is
// added, replaced or removed here. A secret removed here is removed there.

var secretSyncEvery = 15 * time.Second

// given is what a machine was last given: the fingerprint of the whole set,
// and the names, so one removed here can be removed there too.
type given struct {
	fp    string
	names []string
	hf    bool
}

var (
	givenMu sync.Mutex
	givenTo = map[string]given{}
)

func secretSyncLoop(ctx context.Context) {
	t := time.NewTicker(secretSyncEvery)
	defer t.Stop()
	for {
		syncSecrets(ctx)
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

// syncSecrets gives each ready machine the saved secrets when they differ
// from what it was last given.
func syncSecrets(ctx context.Context) {
	m := provision.Default
	if m == nil {
		return
	}
	machines, err := m.List(ctx, true)
	if err != nil || len(machines) == 0 {
		return
	}
	vals, err := secrets.Values(ctx, nil)
	if err != nil {
		return
	}
	hf, _ := settings.HFToken(ctx)
	fp := fingerprint(vals, hf)
	ready := map[string]bool{}
	for _, mc := range machines {
		if mc.Status != provision.StatusReady {
			continue
		}
		ready[mc.ID] = true
		givenMu.Lock()
		prev, seen := givenTo[mc.ID]
		givenMu.Unlock()
		if seen && prev.fp == fp {
			continue
		}
		if err := giveAll(ctx, mc.ID, vals, hf, prev); err != nil {
			log.Printf("secrets: giving %s its secrets: %v", mc.Name, err)
			continue
		}
		givenMu.Lock()
		givenTo[mc.ID] = given{fp: fp, names: slices.Sorted(maps.Keys(vals)), hf: hf != ""}
		givenMu.Unlock()
	}
	// a machine that is gone or not ready is given everything again when it is
	givenMu.Lock()
	for id := range givenTo {
		if !ready[id] {
			delete(givenTo, id)
		}
	}
	givenMu.Unlock()
}

func giveAll(ctx context.Context, id string, vals map[string]string, hf string, prev given) error {
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	t, err := provision.Default.RelayTarget(ctx, id)
	if err != nil {
		return err
	}
	for _, n := range slices.Sorted(maps.Keys(vals)) {
		err := relay.CallJSON(ctx, t, http.MethodPut, "/v1/secrets/"+url.PathEscape(n), map[string]string{"value": vals[n]}, nil)
		var ce *relay.CallError
		if errors.As(err, &ce) && ce.Status == http.StatusNotFound {
			break // an older worker without /v1/secrets: the token below still goes
		}
		if err != nil {
			return err
		}
	}
	for _, n := range prev.names {
		if _, kept := vals[n]; kept {
			continue
		}
		err := relay.CallJSON(ctx, t, http.MethodDelete, "/v1/secrets/"+url.PathEscape(n), nil, nil)
		var ce *relay.CallError
		if err != nil && !(errors.As(err, &ce) && ce.Status == http.StatusNotFound) {
			return err
		}
	}
	// the token: set when saved here; cleared only when it was given before
	if hf != "" || prev.hf {
		if err := relay.CallJSON(ctx, t, http.MethodPatch, "/v1/settings", map[string]string{"hf_token": hf}, nil); err != nil {
			return err
		}
	}
	return nil
}

func fingerprint(vals map[string]string, hf string) string {
	h := sha256.New()
	for _, n := range slices.Sorted(maps.Keys(vals)) {
		h.Write([]byte(n))
		h.Write([]byte{0})
		h.Write([]byte(vals[n]))
		h.Write([]byte{0})
	}
	h.Write([]byte("hf\x00" + hf))
	return hex.EncodeToString(h.Sum(nil))
}
