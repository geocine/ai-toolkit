package templates

import (
	"context"
	"testing"
)

// templates.switch keeps a config's own settings while applying what the
// upstream form does on an arch or job type change.
func TestSwitch(t *testing.T) {
	useRepo(t)
	ctx := context.Background()
	base, err := Render(ctx, RenderRequest{Arch: "krea2", Name: "n", Overrides: map[string]any{
		"config.process[0].train.lr":    0.0003,
		"config.process[0].train.steps": 1234,
	}}, Options{DatasetsRoot: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}

	res, err := Switch(ctx, SwitchRequest{Config: base.Config, Arch: "zimage:turbo"})
	if err != nil {
		t.Fatal(err)
	}
	if got := get(t, res.Config, "config", "process", 0, "model", "arch"); got != "zimage:turbo" {
		t.Fatalf("arch = %v", got)
	}
	if got := get(t, res.Config, "config", "process", 0, "train", "lr"); got != 0.0003 {
		t.Errorf("lr not kept: %v", got)
	}
	if got := get(t, res.Config, "config", "process", 0, "train", "steps"); got != float64(1234) {
		t.Errorf("steps not kept: %v", got)
	}
	if got := get(t, res.Config, "config", "process", 0, "model", "name_or_path"); got == "krea/Krea-2-Raw" {
		t.Errorf("name_or_path still krea2's: the arch defaults were not applied")
	}

	slider, err := Switch(ctx, SwitchRequest{Config: res.Config, JobType: "concept_slider"})
	if err != nil {
		t.Fatal(err)
	}
	if got := get(t, slider.Config, "config", "process", 0, "type"); got != "concept_slider" {
		t.Errorf("type = %v", got)
	}
	if s, _ := get(t, slider.Config, "config", "process", 0).(map[string]any)["slider"].(map[string]any); s == nil {
		t.Errorf("concept slider did not add the slider block")
	}
	back, err := Switch(ctx, SwitchRequest{Config: slider.Config, JobType: "diffusion_trainer"})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := get(t, back.Config, "config", "process", 0).(map[string]any)["slider"]; ok {
		t.Errorf("leaving the slider kept its block")
	}

	for _, bad := range []SwitchRequest{
		{Config: base.Config, Arch: "no_such_arch"},
		{Config: base.Config, JobType: "nope"},
		{Config: base.Config},
		{Config: map[string]any{"config": map[string]any{}}, Arch: "krea2"},
	} {
		if _, err := Switch(ctx, bad); err == nil {
			t.Errorf("%+v: no error", bad)
		}
	}
}
