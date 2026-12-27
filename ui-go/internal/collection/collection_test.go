package collection

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/geocine/aitoolkit/internal/paths"
	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/state"
)

func setup(t *testing.T) (context.Context, string) {
	t.Helper()
	ctx := context.Background()
	root := t.TempDir()
	origRoot := paths.ToolkitRoot
	paths.SetRoot(root)
	t.Setenv("AI_TOOLKIT_GO_DB", "")
	t.Cleanup(func() { paths.SetRoot(origRoot) })
	if err := state.Open(filepath.Join(root, "aitk_go.db")); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { state.DB.Close() })
	shared := filepath.Join(root, "bucket")
	cfg, _ := json.Marshal(map[string]string{"path": shared})
	if _, err := remote.Create(ctx, "shared", "fs", cfg, nil); err != nil {
		t.Fatal(err)
	}
	return ctx, shared
}

func writeObj(t *testing.T, shared, key string, data []byte) {
	t.Helper()
	p := filepath.Join(shared, filepath.FromSlash(key))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestCollection(t *testing.T) {
	ctx, shared := setup(t)
	weights := []byte("lora weights")
	writeObj(t, shared, "training/merged/out.safetensors", weights)

	// a key on the remote into the collection
	card, err := Add(ctx, AddRequest{Remote: "shared", Key: "training/merged/out.safetensors", Name: "My Style", Triggers: []string{" ohwx ", ""}, DeleteSource: true})
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(weights)
	if card.Name != "My Style" || card.File.SHA256 != hex.EncodeToString(sum[:]) || card.File.Size != int64(len(weights)) || len(card.Triggers) != 1 || card.Triggers[0] != "ohwx" || card.Strength != 1 {
		t.Fatalf("card: %+v", card)
	}
	if _, err := os.Stat(filepath.Join(shared, "training", "merged", "out.safetensors")); !os.IsNotExist(err) {
		t.Fatal("delete_source left the upload")
	}
	if _, err := Add(ctx, AddRequest{Remote: "shared", Key: card.File.Key}); err == nil {
		t.Fatal("a collection file was added again")
	}

	// a gallery image with its settings, as a sample of the LoRA
	img := filepath.Join(t.TempDir(), "a.png")
	os.WriteFile(img, []byte("png"), 0o644)
	seed := int64(42)
	it, err := AddItem(ctx, "shared", NewItem{Local: img, Ext: ".png", Item: Item{Prompt: "a cat", Seed: &seed, Settings: json.RawMessage(`{"steps":9}`), From: "generate"}}, card.ID)
	if err != nil {
		t.Fatal(err)
	}
	if it.SHA256 == "" {
		t.Fatal("gallery item missing sha256")
	}
	// dedupe returns the existing item instead of creating a duplicate
	dup, err := AddItem(ctx, "shared", NewItem{Local: img, Ext: ".png", Item: Item{Prompt: "dup"}, Dedupe: true}, card.ID)
	if err != nil {
		t.Fatal(err)
	}
	if !dup.Duplicate || dup.ID != it.ID {
		t.Fatalf("expected duplicate of %s, got %+v", it.ID, dup)
	}
	other, err := AddItem(ctx, "shared", NewItem{Local: img, Ext: ".png", Item: Item{Prompt: "a dog"}}, "")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := AddItem(ctx, "shared", NewItem{Local: img, Ext: ".exe"}, ""); err == nil {
		t.Fatal("an .exe went into the gallery")
	}
	all, err := Gallery(ctx, "shared", "")
	if err != nil || len(all) != 2 {
		t.Fatalf("gallery: %d %v", len(all), err)
	}
	mine, _ := Gallery(ctx, "shared", card.ID)
	var settings bytes.Buffer
	if len(mine) == 1 {
		json.Compact(&settings, mine[0].Settings)
	}
	if len(mine) != 1 || mine[0].ID != it.ID || settings.String() != `{"steps":9}` {
		t.Fatalf("the LoRA's samples: %+v", mine)
	}
	if card, err = LinkSamples(ctx, "shared", card.ID, []string{other.ID}); err != nil || len(card.Samples) != 2 {
		t.Fatalf("link: %+v %v", card, err)
	}
	if card, err = CoverSample(ctx, "shared", card.ID, other.ID); err != nil || card.Samples[0].ID != other.ID {
		t.Fatalf("cover: %+v %v", card, err)
	}
	p := "a black cat"
	neg := "blurry"
	model := "flux1-dev"
	newSeed := int64(42)
	steps := 28
	guidance := 3.5
	loras := []UsedLora{{ID: card.ID, Name: card.Name, Strength: 0.85}}
	if _, err := UpdateItem(ctx, "shared", it.ID, ItemEdit{
		Prompt: &p, Negative: &neg, Model: &model, Seed: &newSeed, Steps: &steps, Guidance: &guidance, LoRAs: &loras,
	}); err != nil {
		t.Fatal(err)
	}
	if card, _ = Get(ctx, "shared", card.ID); card.Samples[1].Prompt != p || card.Samples[1].Model != model ||
		card.Samples[1].Seed == nil || *card.Samples[1].Seed != 42 || card.Samples[1].Steps != 28 ||
		card.Samples[1].Guidance == nil || *card.Samples[1].Guidance != 3.5 || len(card.Samples[1].LoRAs) != 1 {
		t.Fatalf("the card's copy of the sample: %+v", card.Samples[1])
	}
	if got, err := UpdateItem(ctx, "shared", it.ID, ItemEdit{ClearSeed: true, ClearGuidance: true}); err != nil || got.Seed != nil || got.Guidance != nil {
		t.Fatalf("clear seed/guidance: %+v %v", got, err)
	}
	if card, err = UnlinkSample(ctx, "shared", card.ID, other.ID); err != nil || len(card.Samples) != 1 {
		t.Fatalf("unlink: %v", err)
	}

	// rename
	name := "My Style v2"
	if card, err = Update(ctx, "shared", card.ID, Edit{Name: &name}); err != nil || card.Name != name {
		t.Fatalf("rename: %v", err)
	}

	// stacks
	st, err := SaveStack(ctx, "shared", "", StackInput{Name: "combo", Items: []StackItem{{ID: card.ID, Strength: 0.8}}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := SaveStack(ctx, "shared", st.ID, StackInput{Name: "combo 2", Items: st.Items}); err != nil {
		t.Fatal(err)
	}
	if stacks, _ := ListStacks(ctx, "shared"); len(stacks) != 1 || stacks[0].Name != "combo 2" {
		t.Fatalf("stacks: %+v", stacks)
	}

	// an upload from the browser, in two chunks
	data := []byte("uploaded lora file")
	u, err := StartUpload(ctx, "shared", "up.safetensors", int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := PutChunk(u.ID, 5, bytes.NewReader(data)); err == nil {
		t.Fatal("a chunk at the wrong offset was taken")
	}
	PutChunk(u.ID, 0, bytes.NewReader(data[:7]))
	if _, err := FinishUpload(ctx, u.ID, FinishRequest{}); err == nil {
		t.Fatal("an incomplete upload finished")
	}
	PutChunk(u.ID, 7, bytes.NewReader(data[7:]))
	up, err := FinishUpload(ctx, u.ID, FinishRequest{Description: "d"})
	if err != nil || up.Name != "up" || up.Source.Kind != "upload" || up.File.Size != int64(len(data)) {
		t.Fatalf("upload: %+v %v", up, err)
	}
	// a stack merged on a GPU server comes back as an upload that records it
	mu, err := StartUpload(ctx, "shared", "m.safetensors", 3)
	if err != nil {
		t.Fatal(err)
	}
	PutChunk(mu.ID, 0, bytes.NewReader([]byte("abc")))
	merged, err := FinishUpload(ctx, mu.ID, FinishRequest{MergedFrom: []string{card.ID, up.ID}})
	if err != nil || merged.Source.Kind != "merge" || len(merged.Source.From) != 2 {
		t.Fatalf("merge: %+v %v", merged, err)
	}
	if err := Delete(ctx, "shared", merged.ID); err != nil {
		t.Fatal(err)
	}
	if loras, _ := List(ctx, "shared"); len(loras) != 2 {
		t.Fatalf("list: %d", len(loras))
	}

	// deleting the LoRA keeps its samples in the gallery, unmarked
	if err := Delete(ctx, "shared", card.ID); err != nil {
		t.Fatal(err)
	}
	if left, _ := Gallery(ctx, "shared", ""); len(left) != 2 || len(left[0].LoRAIDs)+len(left[1].LoRAIDs) != 0 {
		t.Fatalf("after delete: %+v", left)
	}
	if err := DeleteItem(ctx, "shared", it.ID); err != nil {
		t.Fatal(err)
	}
	if err := DeleteStack(ctx, "shared", st.ID); err != nil {
		t.Fatal(err)
	}
	// path traversal keys are rejected by both RawPath and LinkOf
	for _, bad := range []string{"collection/../runs/secret.yaml", "runs/foo", "collection/a\\..\\b"} {
		if _, err := RawPath(ctx, "shared", bad); err == nil {
			t.Fatalf("RawPath accepted bad key %q", bad)
		}
		if _, err := LinkOf(ctx, "shared", bad, "x", LinkTTL); err == nil {
			t.Fatalf("LinkOf accepted bad key %q", bad)
		}
	}

	// real image upload generates a small JPEG thumbnail (stored on remote & deleted with item),
	// and ThumbPath lazily generates a small JPEG for any collection image key
	realImg := filepath.Join(t.TempDir(), "portrait.png")
	rgba := image.NewRGBA(image.Rect(0, 0, 800, 1200))
	for y := 0; y < 1200; y++ {
		for x := 0; x < 800; x++ {
			rgba.Set(x, y, color.RGBA{uint8(x % 256), uint8(y % 256), 128, 255})
		}
	}
	f, err := os.Create(realImg)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, rgba); err != nil {
		t.Fatal(err)
	}
	f.Close()
	ti, err := AddItem(ctx, "shared", NewItem{Local: realImg, Ext: ".png", Item: Item{Prompt: "portrait"}}, "")
	if err != nil {
		t.Fatal(err)
	}
	if ti.ThumbKey == "" {
		t.Fatal("real image upload did not generate ThumbKey")
	}
	if _, err := os.Stat(filepath.Join(shared, filepath.FromSlash(ti.ThumbKey))); err != nil {
		t.Fatalf("thumb missing on remote: %v", err)
	}
	cachedThumb, err := ThumbPath(ctx, "shared", ti.Key)
	if err != nil {
		t.Fatalf("ThumbPath: %v", err)
	}
	tf, err := os.Open(cachedThumb)
	if err != nil {
		t.Fatal(err)
	}
	cfg, format, err := image.DecodeConfig(tf)
	tf.Close()
	if err != nil || format != "jpeg" || cfg.Height != galleryThumbMaxSide || cfg.Width >= cfg.Height {
		t.Fatalf("ThumbPath decoded %dx%d %s err=%v", cfg.Width, cfg.Height, format, err)
	}
	if err := DeleteItem(ctx, "shared", ti.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(shared, filepath.FromSlash(ti.ThumbKey))); !os.IsNotExist(err) {
		t.Fatalf("thumb should be deleted with item: %v", err)
	}

	// async background copy tracks progress to 100% and creates the LoRA
	writeObj(t, shared, "training/async/out.safetensors", []byte("async lora weights"))
	task, err := StartAdd(ctx, AddRequest{Remote: "shared", Key: "training/async/out.safetensors", Name: "Async LoRA"})
	if err != nil {
		t.Fatalf("StartAdd: %v", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	var final CopyTask
	for time.Now().Before(deadline) {
		for _, ct := range ListCopyTasks(ctx, "shared") {
			if ct.ID == task.ID {
				final = ct
			}
		}
		if final.State == "done" || final.State == "failed" {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if final.State != "done" || final.Percent != 100 || final.LoraID == "" {
		t.Fatalf("async copy task did not complete: %+v", final)
	}
	if _, err := Get(ctx, "shared", final.LoraID); err != nil {
		t.Fatalf("async copied LoRA missing: %v", err)
	}
}
