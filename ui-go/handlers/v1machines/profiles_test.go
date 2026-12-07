package v1machines

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/geocine/aitoolkit/internal/provision"
	"github.com/geocine/aitoolkit/internal/v1api"
)

func TestLaunchProfiles(t *testing.T) {
	f, h := newEnv(t)
	const secret = "wandb-secret-value-123"
	body := `{"name":"Faces","disk_gb":150,"when_done":"stop","copy_hf_token":true,"copy_remote":"",
		"env":[{"name":"WANDB_API_KEY","value":"` + secret + `","secret":true},{"name":"USER_NOTE","value":"hi"}]}`
	w := call(t, h, "POST", "/v1/launch-profiles", body)
	if w.Code != 201 || strings.Contains(w.Body.String(), secret) {
		t.Fatalf("create = %d %s", w.Code, w.Body)
	}
	var p provision.Profile
	json.Unmarshal(w.Body.Bytes(), &p)
	if p.ID == "" || len(p.Env) != 2 || p.Env[1].Name != "WANDB_API_KEY" || p.Env[1].Value != nil || *p.Env[0].Value != "hi" {
		t.Fatalf("profile %+v", p)
	}

	// listing never shows the secret; a second one with the same name conflicts
	if w := call(t, h, "GET", "/v1/launch-profiles", ""); w.Code != 200 || strings.Contains(w.Body.String(), secret) {
		t.Fatalf("list = %d %s", w.Code, w.Body)
	}
	if w := call(t, h, "POST", "/v1/launch-profiles", `{"name":"Faces"}`); w.Code != 409 {
		t.Errorf("duplicate name = %d", w.Code)
	}

	// names the launch would refuse are refused at save
	for _, k := range []string{"PATH", "HF_ENDPOINT", "AITK_BOOTSTRAP", "AITK_S3_BUCKET", "AI_TOOLKIT_AUTH", "LD_PRELOAD"} {
		w := call(t, h, "POST", "/v1/launch-profiles", `{"name":"bad","env":[{"name":"`+k+`","value":"x"}]}`)
		if w.Code != 422 || errCode(t, w) != v1api.CodeInvalidConfig {
			t.Errorf("%s = %d %s", k, w.Code, w.Body)
		}
	}
	if w := call(t, h, "POST", "/v1/launch-profiles", `{"name":"bad","copy_remote":"nope"}`); w.Code != 400 {
		t.Errorf("unknown storage = %d", w.Code)
	}

	// an update that leaves the secret blank keeps it; reveal reads it back
	upd := `{"name":"Faces v2","disk_gb":200,"env":[{"name":"WANDB_API_KEY","secret":true},{"name":"TZ","value":"UTC"}]}`
	if w := call(t, h, "PUT", "/v1/launch-profiles/"+p.ID, upd); w.Code != 200 {
		t.Fatalf("update = %d %s", w.Code, w.Body)
	}
	w = call(t, h, "POST", "/v1/launch-profiles/"+p.ID+"/reveal", "")
	var rev struct{ Env map[string]string }
	json.Unmarshal(w.Body.Bytes(), &rev)
	if w.Code != 200 || rev.Env["WANDB_API_KEY"] != secret || rev.Env["TZ"] != "UTC" || len(rev.Env) != 2 || w.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("reveal = %d %s", w.Code, w.Body)
	}
	// a new secret with no stored value is refused
	if w := call(t, h, "PUT", "/v1/launch-profiles/"+p.ID, `{"name":"x","env":[{"name":"USER_NEW","secret":true}]}`); w.Code != 400 {
		t.Errorf("blank new secret = %d", w.Code)
	}

	// launch: the profile first, the body over it (false wins over the profile's true)
	call(t, h, "PUT", "/v1/launch-profiles/"+p.ID, `{"name":"Faces v2","disk_gb":200,"copy_hf_token":true,"when_done":"stop","env":[{"name":"WANDB_API_KEY","secret":true},{"name":"TZ","value":"UTC"}]}`)
	w = call(t, h, "POST", "/v1/machines", `{"provider":"runpod","offer_id":"o1","max_price_per_hour":1,"profile_id":"Faces v2","copy_hf_token":false,"env":{"TZ":"Asia/Manila"}}`)
	if w.Code != 201 {
		t.Fatalf("launch = %d %s", w.Code, w.Body)
	}
	l := f.launch
	if l.DiskGB != 200 || l.WhenDone != "stop" || l.CopyHFToken || l.Env["WANDB_API_KEY"] != secret || l.Env["TZ"] != "Asia/Manila" || l.ProfileID != p.ID {
		t.Fatalf("merged launch %+v", l)
	}
	if w := call(t, h, "POST", "/v1/machines", `{"provider":"runpod","offer_id":"o1","max_price_per_hour":1,"profile_id":"gone"}`); w.Code != 404 {
		t.Errorf("unknown profile = %d", w.Code)
	}

	// default: set, shown, cleared when its profile is deleted
	w = call(t, h, "PUT", "/v1/launch-profiles/default", `{"id":"`+p.ID+`"}`)
	if w.Code != 200 || !strings.Contains(w.Body.String(), `"default_id":"`+p.ID+`"`) {
		t.Fatalf("set default = %d %s", w.Code, w.Body)
	}
	if w := call(t, h, "DELETE", "/v1/launch-profiles/"+p.ID, ""); w.Code != 204 {
		t.Fatalf("delete = %d", w.Code)
	}
	if w := call(t, h, "GET", "/v1/launch-profiles", ""); !strings.Contains(w.Body.String(), `"default_id":null`) {
		t.Errorf("default after delete: %s", w.Body)
	}

	// an open server takes profile writes and reveals only from this machine
	for _, c := range [][2]string{{"POST", "/v1/launch-profiles"}, {"POST", "/v1/launch-profiles/x/reveal"}} {
		if w := call(t, h, c[0], c[1], `{"name":"r"}`, fromRemote); w.Code != 403 {
			t.Errorf("remote %s %s = %d", c[0], c[1], w.Code)
		}
	}
}

// Every studio starts with the AI Toolkit worker template, as the default
// and with no image of its own (the recommended build); deleted, it stays
// deleted.
func TestWorkerTemplate(t *testing.T) {
	_, h := newEnv(t)
	t.Setenv("AITK_MODE", "studio")
	var l struct {
		Items     []provision.Profile `json:"items"`
		DefaultID *string             `json:"default_id"`
	}
	w := call(t, h, "GET", "/v1/launch-profiles", "")
	json.Unmarshal(w.Body.Bytes(), &l)
	if len(l.Items) != 1 || l.Items[0].Name != provision.WorkerTemplate || !l.Items[0].Default || l.Items[0].Image != nil ||
		l.DefaultID == nil || *l.DefaultID != l.Items[0].ID {
		t.Fatalf("list %d %s", w.Code, w.Body)
	}
	if w := call(t, h, "DELETE", "/v1/launch-profiles/"+l.Items[0].ID, ""); w.Code != 204 {
		t.Fatalf("delete %d %s", w.Code, w.Body)
	}
	if w := call(t, h, "GET", "/v1/launch-profiles", ""); strings.Contains(w.Body.String(), provision.WorkerTemplate) {
		t.Fatalf("the deleted template came back: %s", w.Body)
	}
}
