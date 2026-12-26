package collection

// The gallery: every image (or video) kept on the remote with how it was
// made: Generate results, run samples and uploads. A LoRA's samples are
// gallery items (Card.Samples holds a copy of each, cover first); an item
// knows which LoRAs show it (Item.LoRAIDs) so removing it updates them.
//
//	collection/gallery/<id>.<ext>   the image
//	collection/gallery/<id>.json    the Item

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/portable"
	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/v1api"
)

const galleryPrefix = "collection/gallery/"

// UsedLora is a LoRA an image was made with.
type UsedLora struct {
	// ID: the collection LoRA, when it is one.
	ID       string  `json:"id,omitempty"`
	Name     string  `json:"name"`
	Strength float64 `json:"strength"`
}

// Item is one gallery image and how it was made.
type Item struct {
	ID       string   `json:"id"`
	Key      string   `json:"key"`
	Size     int64    `json:"size"`
	SHA256   string   `json:"sha256,omitempty"`
	Kind     string   `json:"kind"` // image or video
	Prompt   string   `json:"prompt"`
	Negative string   `json:"negative,omitempty"`
	Seed     *int64   `json:"seed,omitempty"`
	Width    int      `json:"width,omitempty"`
	Height   int      `json:"height,omitempty"`
	Steps    int      `json:"steps,omitempty"`
	Guidance *float64 `json:"guidance,omitempty"`
	// Model: the base model (architecture and name or path).
	Model string     `json:"model,omitempty"`
	LoRAs []UsedLora `json:"loras,omitempty"`
	// Settings: the whole generation request, as Generate sent it, so the
	// image can be made again (like a ComfyUI workflow in a PNG).
	Settings json.RawMessage `json:"settings,omitempty"`
	// From: generate, run or upload; Run: the run a sample came from.
	From string `json:"from"`
	Run  string `json:"run,omitempty"`
	Step *int   `json:"step,omitempty"`
	// LoRAIDs: the collection LoRAs that show it as a sample.
	LoRAIDs   []string  `json:"lora_ids"`
	CreatedAt time.Time `json:"created_at"`
	URL       string    `json:"url,omitempty"`
	// Duplicate is set transiently on AddItem(..., Dedupe: true) when an
	// identical image was already in the gallery.
	Duplicate bool `json:"duplicate,omitempty"`
}

// Sample is a gallery item as a LoRA card shows it.
type Sample = Item

func itemKey(id string) string { return galleryPrefix + id + ".json" }

func mediaKind(ext string) string {
	if ext == ".mp4" || ext == ".webm" {
		return "video"
	}
	return "image"
}

func getItem(ctx context.Context, c remote.Client, id string) (*Item, error) {
	if err := checkID(id); err != nil {
		return nil, err
	}
	var it Item
	ok, err := readJSON(ctx, c, itemKey(id), &it)
	if err != nil {
		return nil, remoteFail(err)
	}
	if !ok {
		return nil, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("no image %s in the gallery", id))
	}
	if it.LoRAIDs == nil {
		it.LoRAIDs = []string{}
	}
	return &it, nil
}

func signItem(ctx context.Context, c remote.Client, it *Item) {
	if l, ok := c.(remote.Linker); ok {
		if u, err := l.DownloadURL(ctx, it.Key, path.Base(it.Key), LinkTTL); err == nil {
			it.URL = u
		}
	}
}

// Gallery lists every item, newest first, with signed links. lora: only
// the samples of that LoRA.
func Gallery(ctx context.Context, remoteName, lora string) ([]Item, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	objs, err := c.List(ctx, galleryPrefix)
	if err != nil {
		return nil, remoteFail(err)
	}
	var ids []string
	for _, o := range objs {
		if id, ok := strings.CutSuffix(strings.TrimPrefix(o.Key, galleryPrefix), ".json"); ok && checkID(id) == nil {
			ids = append(ids, id)
		}
	}
	got := make([]*Item, len(ids))
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup
	for i, id := range ids {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			if it, err := getItem(ctx, c, id); err == nil {
				got[i] = it
			}
		}()
	}
	wg.Wait()
	out := []Item{}
	for _, it := range got {
		if it == nil || (lora != "" && !contains(it.LoRAIDs, lora)) {
			continue
		}
		signItem(ctx, c, it)
		out = append(out, *it)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].CreatedAt.After(out[j].CreatedAt) })
	return out, nil
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

// NewItem is an image added to the gallery from a file (an upload or a
// Generate result the browser hands over).
type NewItem struct {
	Local  string
	Ext    string
	Item   Item // the description; ID, Key, Size, SHA256, Kind and CreatedAt are set here
	Dedupe bool // when true, return an existing item with the same sha256 instead of adding a duplicate
}

func fileSHA256(p string) (string, error) {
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

func findBySHA256(ctx context.Context, c remote.Client, sum string) (*Item, error) {
	if sum == "" {
		return nil, nil
	}
	objs, err := c.List(ctx, galleryPrefix)
	if err != nil {
		return nil, remoteFail(err)
	}
	var ids []string
	for _, o := range objs {
		if id, ok := strings.CutSuffix(strings.TrimPrefix(o.Key, galleryPrefix), ".json"); ok && checkID(id) == nil {
			ids = append(ids, id)
		}
	}
	got := make([]*Item, len(ids))
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup
	for i, id := range ids {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			if it, err := getItem(ctx, c, id); err == nil {
				got[i] = it
			}
		}()
	}
	wg.Wait()
	for _, it := range got {
		if it != nil && it.SHA256 == sum {
			return it, nil
		}
	}
	return nil, nil
}

// AddItem stores one image in the gallery; with lora, it also becomes a
// sample of that LoRA. When n.Dedupe is true and an image with the same
// SHA-256 already exists, it reuses that item (linking lora if requested) and
// marks Duplicate=true on the returned copy.
func AddItem(ctx context.Context, remoteName string, n NewItem, lora string) (*Item, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	ext := sampleExt("x" + strings.ToLower(n.Ext))
	if ext == "" {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "an image is a .png, .jpg, .webp or .gif file, a video .mp4 or .webm")
	}
	if len(n.Item.Settings) > 0 && !json.Valid(n.Item.Settings) {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "settings must be JSON")
	}
	st, err := os.Stat(n.Local)
	if err != nil {
		return nil, err
	}
	sum, err := fileSHA256(n.Local)
	if err != nil {
		return nil, err
	}
	if n.Dedupe {
		if existing, err := findBySHA256(ctx, c, sum); err != nil {
			return nil, err
		} else if existing != nil {
			if lora != "" && !contains(existing.LoRAIDs, lora) {
				if _, err := linkSamples(ctx, c, remoteName, lora, []string{existing.ID}); err != nil {
					return nil, err
				}
				existing.LoRAIDs = append(existing.LoRAIDs, lora)
			}
			signItem(ctx, c, existing)
			existing.Duplicate = true
			return existing, nil
		}
	}
	it := n.Item
	it.ID = newID("sm_")
	it.Key, it.Size, it.SHA256, it.Kind, it.CreatedAt, it.LoRAIDs = galleryPrefix+it.ID+ext, st.Size(), sum, mediaKind(ext), time.Now().UTC(), []string{}
	it.Duplicate = false
	if it.From == "" {
		it.From = "upload"
	}
	if _, err := c.Put(ctx, it.Key, n.Local, nil); err != nil {
		return nil, remoteFail(err)
	}
	if err := writeJSON(ctx, c, itemKey(it.ID), it); err != nil {
		return nil, remoteFail(err)
	}
	if lora != "" {
		if _, err := linkSamples(ctx, c, remoteName, lora, []string{it.ID}); err != nil {
			return nil, err
		}
		it.LoRAIDs = []string{lora}
	}
	signItem(ctx, c, &it)
	return &it, nil
}

// RunSample is a training sample to keep in the gallery.
type RunSample struct {
	Key      string          `json:"key"`
	Prompt   string          `json:"prompt"`
	Negative string          `json:"negative"`
	Seed     *int64          `json:"seed"`
	Width    int             `json:"width"`
	Height   int             `json:"height"`
	Settings json.RawMessage `json:"settings"`
}

// AddRunSamples copies a run's samples into the gallery (and, with lora,
// makes them its samples).
func AddRunSamples(ctx context.Context, remoteName, run string, samples []RunSample, lora string) ([]Item, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	if len(samples) == 0 {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "pick at least one sample")
	}
	files, err := portable.ListRunFiles(ctx, remoteName, run)
	if err != nil {
		return nil, err
	}
	steps := map[string]*int{}
	for _, f := range files.Files {
		if f.Kind == "sample" {
			steps[f.Key] = f.Step
		}
	}
	for _, s := range samples {
		if _, ok := steps[s.Key]; !ok {
			return nil, v1api.Errorf(v1api.CodeInvalidRequest, fmt.Sprintf("%s is not a sample of %s", s.Key, run))
		}
		if len(s.Settings) > 0 && !json.Valid(s.Settings) {
			return nil, v1api.Errorf(v1api.CodeInvalidRequest, "settings must be JSON")
		}
	}
	out := []Item{}
	var ids []string
	for _, s := range samples {
		ext := sampleExt(s.Key)
		if ext == "" {
			return nil, v1api.Errorf(v1api.CodeInvalidRequest, s.Key+" is not an image or a video")
		}
		local, _, size, err := pull(ctx, c, s.Key)
		if err != nil {
			return nil, remoteFail(err)
		}
		sum, _ := fileSHA256(local)
		it := Item{ID: newID("sm_"), Size: size, SHA256: sum, Kind: mediaKind(ext), Prompt: s.Prompt, Negative: s.Negative, Seed: s.Seed,
			Width: s.Width, Height: s.Height, Settings: s.Settings, From: "run", Run: run, Step: steps[s.Key], LoRAIDs: []string{}, CreatedAt: time.Now().UTC()}
		it.Key = galleryPrefix + it.ID + ext
		_, err = c.Put(ctx, it.Key, local, nil)
		os.Remove(local)
		if err != nil {
			return nil, remoteFail(err)
		}
		if err := writeJSON(ctx, c, itemKey(it.ID), it); err != nil {
			return nil, remoteFail(err)
		}
		ids = append(ids, it.ID)
		out = append(out, it)
	}
	if lora != "" {
		if _, err := linkSamples(ctx, c, remoteName, lora, ids); err != nil {
			return nil, err
		}
		for i := range out {
			out[i].LoRAIDs = []string{lora}
		}
	}
	for i := range out {
		signItem(ctx, c, &out[i])
	}
	return out, nil
}

// ItemEdit changes a gallery item's description and generation parameters.
type ItemEdit struct {
	Prompt   *string         `json:"prompt"`
	Negative *string         `json:"negative"`
	Model    *string         `json:"model"`
	Seed     *int64          `json:"seed"`
	ClearSeed bool           `json:"clear_seed,omitempty"`
	Steps    *int            `json:"steps"`
	Guidance *float64        `json:"guidance"`
	ClearGuidance bool       `json:"clear_guidance,omitempty"`
	Width    *int            `json:"width"`
	Height   *int            `json:"height"`
	LoRAs    *[]UsedLora     `json:"loras"`
	Settings json.RawMessage `json:"settings,omitempty"`
}

// UpdateItem edits an item and the copies on the LoRAs that show it.
func UpdateItem(ctx context.Context, remoteName, id string, e ItemEdit) (*Item, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	if len(e.Settings) > 0 && !json.Valid(e.Settings) {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "settings must be JSON")
	}
	unlock := lock(remoteName + "|" + id)
	it, err := getItem(ctx, c, id)
	if err != nil {
		unlock()
		return nil, err
	}
	if e.Prompt != nil {
		it.Prompt = *e.Prompt
	}
	if e.Negative != nil {
		it.Negative = *e.Negative
	}
	if e.Model != nil {
		it.Model = *e.Model
	}
	if e.ClearSeed {
		it.Seed = nil
	} else if e.Seed != nil {
		v := *e.Seed
		it.Seed = &v
	}
	if e.Steps != nil {
		it.Steps = max(0, *e.Steps)
	}
	if e.ClearGuidance {
		it.Guidance = nil
	} else if e.Guidance != nil {
		v := *e.Guidance
		it.Guidance = &v
	}
	if e.Width != nil {
		it.Width = max(0, *e.Width)
	}
	if e.Height != nil {
		it.Height = max(0, *e.Height)
	}
	if e.LoRAs != nil {
		it.LoRAs = *e.LoRAs
	}
	if len(e.Settings) > 0 {
		if string(e.Settings) == "null" {
			it.Settings = nil
		} else {
			it.Settings = e.Settings
		}
	}
	err = writeJSON(ctx, c, itemKey(id), it)
	unlock()
	if err != nil {
		return nil, remoteFail(err)
	}
	for _, lid := range it.LoRAIDs {
		_ = editCard(ctx, c, remoteName, lid, func(card *Card) bool {
			for i := range card.Samples {
				if card.Samples[i].ID == id {
					card.Samples[i] = *it
				}
			}
			return true
		})
	}
	signItem(ctx, c, it)
	return it, nil
}

// DeleteItem removes an image from the gallery and from the LoRAs showing it.
func DeleteItem(ctx context.Context, remoteName, id string) error {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return err
	}
	unlock := lock(remoteName + "|" + id)
	it, err := getItem(ctx, c, id)
	if err != nil {
		unlock()
		return err
	}
	if err := c.Delete(ctx, it.Key); err != nil && !errors.Is(err, remote.ErrNotFound) {
		unlock()
		return remoteFail(err)
	}
	err = remoteFail(c.Delete(ctx, itemKey(id)))
	unlock()
	if err != nil {
		return err
	}
	for _, lid := range it.LoRAIDs {
		_ = editCard(ctx, c, remoteName, lid, func(card *Card) bool { return dropSample(card, id) })
	}
	return nil
}

func dropSample(card *Card, id string) bool {
	for i, s := range card.Samples {
		if s.ID == id {
			card.Samples = append(card.Samples[:i], card.Samples[i+1:]...)
			return true
		}
	}
	return false
}

// editCard changes a card under its lock; change reports whether to save.
func editCard(ctx context.Context, c remote.Client, remoteName, id string, change func(*Card) bool) error {
	unlock := lock(remoteName + "|" + id)
	defer unlock()
	card, err := getCard(ctx, c, id)
	if err != nil {
		return err
	}
	if !change(card) {
		return nil
	}
	card.UpdatedAt = time.Now().UTC()
	return remoteFail(writeJSON(ctx, c, cardKey(id), card))
}

// editItem changes an item under its lock.
func editItem(ctx context.Context, c remote.Client, remoteName, id string, change func(*Item)) (*Item, error) {
	unlock := lock(remoteName + "|" + id)
	defer unlock()
	it, err := getItem(ctx, c, id)
	if err != nil {
		return nil, err
	}
	change(it)
	return it, remoteFail(writeJSON(ctx, c, itemKey(id), it))
}

// linkSamples makes gallery items samples of a LoRA (in the order given,
// after the ones it has).
func linkSamples(ctx context.Context, c remote.Client, remoteName, lora string, ids []string) (*Card, error) {
	if _, err := getCard(ctx, c, lora); err != nil {
		return nil, err
	}
	// validate every item exists before mutating any of them
	for _, id := range ids {
		if _, err := getItem(ctx, c, id); err != nil {
			return nil, err
		}
	}
	var items []Item
	for _, id := range ids {
		it, err := editItem(ctx, c, remoteName, id, func(it *Item) {
			if !contains(it.LoRAIDs, lora) {
				it.LoRAIDs = append(it.LoRAIDs, lora)
			}
		})
		if err != nil {
			return nil, err
		}
		items = append(items, *it)
	}
	var out *Card
	err := editCard(ctx, c, remoteName, lora, func(card *Card) bool {
		for _, it := range items {
			if sampleIndex(card, it.ID) < 0 {
				it.URL = ""
				card.Samples = append(card.Samples, it)
			}
		}
		out = card
		return true
	})
	return out, err
}
