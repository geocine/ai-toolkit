// Package collection is the LoRA collection: LoRAs kept on a remote (the S3
// bucket) apart from the runs that made them, each with a card (name,
// description, how to use it, trigger words, strength, base model) and
// sample images with their prompts, plus stacks: saved combinations of
// collection LoRAs and strengths. See docs/headless.md, "LoRA collection".
//
// On the remote:
//
//	collection/loras/<id>/card.json          the Card
//	collection/loras/<id>/model.safetensors  the LoRA
//	collection/loras/<id>/samples/<sid>.<ext>
//	collection/stacks/<id>.json              a Stack
//
// One JSON object per LoRA and per stack, so two edits never overwrite each
// other's records. A LoRA's id never changes; renaming it changes Name, the
// name a GPU server saves it under.
package collection

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/portable"
	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/v1api"
)

const (
	lorasPrefix  = "collection/loras/"
	stacksPrefix = "collection/stacks/"
	modelName    = "model.safetensors"
	// LinkTTL is how long the signed links in a listing work.
	LinkTTL = 6 * time.Hour
)

// File is the LoRA file of a card.
type File struct {
	Key    string `json:"key"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
	// URL: a signed download link (6 hours) when the remote hands them out.
	URL string `json:"url,omitempty"`
}

// Source says where a LoRA came from.
type Source struct {
	// Kind: run, upload, merge or key (any other object on the remote).
	Kind string `json:"kind"`
	Run  string `json:"run,omitempty"`
	Step *int   `json:"step,omitempty"`
	Key  string `json:"key,omitempty"`
	// From: the collection LoRAs a merge was made of (ids).
	From []string `json:"from,omitempty"`
}

// Card is one LoRA in the collection.
type Card struct {
	ID          string    `json:"id"`
	Name        string    `json:"name"`
	Description string    `json:"description"`
	Usage       string    `json:"usage"`
	Triggers    []string  `json:"trigger_words"`
	Strength    float64   `json:"strength"`
	BaseModel   string    `json:"base_model"`
	File        File      `json:"file"`
	Source      Source    `json:"source"`
	Samples     []Sample  `json:"samples"`
	CreatedAt   time.Time `json:"created_at"`
	UpdatedAt   time.Time `json:"updated_at"`
}

// StackItem is one LoRA of a stack.
type StackItem struct {
	ID       string  `json:"id"`
	Strength float64 `json:"strength"`
}

// Stack is a saved combination of collection LoRAs.
type Stack struct {
	ID          string      `json:"id"`
	Name        string      `json:"name"`
	Description string      `json:"description"`
	Items       []StackItem `json:"items"`
	CreatedAt   time.Time   `json:"created_at"`
	UpdatedAt   time.Time   `json:"updated_at"`
}

// Edit is PATCH /v1/collection/loras/{id}: the fields given change.
type Edit struct {
	Name        *string   `json:"name"`
	Description *string   `json:"description"`
	Usage       *string   `json:"usage"`
	Triggers    *[]string `json:"trigger_words"`
	Strength    *float64  `json:"strength"`
	BaseModel   *string   `json:"base_model"`
}

var (
	locksMu sync.Mutex
	locks   = map[string]*sync.Mutex{}
)

func lock(key string) func() {
	locksMu.Lock()
	m := locks[key]
	if m == nil {
		m = &sync.Mutex{}
		locks[key] = m
	}
	locksMu.Unlock()
	m.Lock()
	return m.Unlock
}

func newID(prefix string) string {
	b := make([]byte, 6)
	rand.Read(b)
	return prefix + hex.EncodeToString(b)
}

var idRe = regexp.MustCompile(`^(lr|st|sm)_[0-9a-f]{12}$`)

func checkID(id string) error {
	if !idRe.MatchString(id) {
		return v1api.Errorf(v1api.CodeInvalidRequest, fmt.Sprintf("bad id %q", id))
	}
	return nil
}

func cardKey(id string) string  { return lorasPrefix + id + "/card.json" }
func stackKey(id string) string { return stacksPrefix + id + ".json" }

func open(ctx context.Context, remoteName string) (*remote.Remote, remote.Client, error) {
	r, c, err := remote.Open(ctx, remoteName)
	if errors.Is(err, remote.ErrNotFound) {
		return nil, nil, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("remote %q not found", remoteName))
	}
	return r, c, err
}

func remoteFail(err error) error {
	if err == nil {
		return nil
	}
	var p *v1api.Problem
	if errors.As(err, &p) {
		return err
	}
	return v1api.Errorf(v1api.CodeRemoteFailed, err.Error())
}

func readJSON(ctx context.Context, c remote.Client, key string, v any) (bool, error) {
	b, err := c.GetBytes(ctx, key)
	if errors.Is(err, remote.ErrNotFound) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return true, json.Unmarshal(b, v)
}

func writeJSON(ctx context.Context, c remote.Client, key string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return c.PutBytes(ctx, key, b)
}

func getCard(ctx context.Context, c remote.Client, id string) (*Card, error) {
	if err := checkID(id); err != nil {
		return nil, err
	}
	var card Card
	ok, err := readJSON(ctx, c, cardKey(id), &card)
	if err != nil {
		return nil, remoteFail(err)
	}
	if !ok {
		return nil, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("no LoRA %s in the collection", id))
	}
	if card.Samples == nil {
		card.Samples = []Sample{}
	}
	if card.Triggers == nil {
		card.Triggers = []string{}
	}
	return &card, nil
}

// sign fills the download links when the remote hands them out.
func sign(ctx context.Context, c remote.Client, card *Card) {
	l, ok := c.(remote.Linker)
	if !ok {
		return
	}
	if u, err := l.DownloadURL(ctx, card.File.Key, fileName(card.Name), LinkTTL); err == nil {
		card.File.URL = u
	}
	for i := range card.Samples {
		s := &card.Samples[i]
		if u, err := l.DownloadURL(ctx, s.Key, path.Base(s.Key), LinkTTL); err == nil {
			s.URL = u
		}
		if s.ThumbKey != "" {
			if u, err := l.DownloadURL(ctx, s.ThumbKey, path.Base(s.ThumbKey), LinkTTL); err == nil {
				s.ThumbURL = u
			}
		}
	}
}

var unsafeName = regexp.MustCompile(`[^A-Za-z0-9._ -]+`)

// fileName is the name a LoRA is saved under: its card name, .safetensors.
func fileName(name string) string {
	n := strings.TrimSpace(unsafeName.ReplaceAllString(name, "_"))
	n = strings.TrimSuffix(n, ".safetensors")
	if n == "" || n == "." || n == ".." {
		n = "lora"
	}
	return n + ".safetensors"
}

func cleanName(name, fallback string) (string, error) {
	n := strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(name), ".safetensors"))
	if n == "" {
		n = strings.TrimSuffix(fallback, ".safetensors")
	}
	if n == "" {
		return "", v1api.Errorf(v1api.CodeInvalidRequest, "name is required")
	}
	if len(n) > 120 {
		return "", v1api.Errorf(v1api.CodeInvalidRequest, "name is longer than 120 characters")
	}
	return n, nil
}

// List is every LoRA in the collection, newest first, with signed links.
func List(ctx context.Context, remoteName string) ([]Card, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	objs, err := c.List(ctx, lorasPrefix)
	if err != nil {
		return nil, remoteFail(err)
	}
	var ids []string
	for _, o := range objs {
		if rest, ok := strings.CutPrefix(o.Key, lorasPrefix); ok {
			if id, ok := strings.CutSuffix(rest, "/card.json"); ok && checkID(id) == nil {
				ids = append(ids, id)
			}
		}
	}
	out := make([]Card, len(ids))
	errs := make([]error, len(ids))
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup
	for i, id := range ids {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			card, err := getCard(ctx, c, id)
			if err != nil {
				errs[i] = err
				return
			}
			sign(ctx, c, card)
			out[i] = *card
		}()
	}
	wg.Wait()
	cards := []Card{}
	for i := range out {
		if errs[i] == nil {
			cards = append(cards, out[i])
		}
	}
	sort.Slice(cards, func(i, j int) bool { return cards[i].CreatedAt.After(cards[j].CreatedAt) })
	return cards, nil
}

// Get is one LoRA with signed links.
func Get(ctx context.Context, remoteName, id string) (*Card, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	card, err := getCard(ctx, c, id)
	if err != nil {
		return nil, err
	}
	sign(ctx, c, card)
	return card, nil
}

// tempDir holds files on their way into the collection.
func tempDir() (string, error) {
	d := filepath.Join(filepath.Dir(state.Path()), "collection-tmp")
	return d, os.MkdirAll(d, 0o755)
}

// pull downloads key to a temp file and hashes it; remove the file after.
func pull(ctx context.Context, c remote.Client, key string) (string, string, int64, error) {
	dir, err := tempDir()
	if err != nil {
		return "", "", 0, err
	}
	f, err := os.CreateTemp(dir, "pull-*")
	if err != nil {
		return "", "", 0, err
	}
	local := f.Name()
	f.Close()
	if err := c.Get(ctx, key, local, nil); err != nil {
		os.Remove(local)
		return "", "", 0, err
	}
	sum, size, err := hashFile(local)
	if err != nil {
		os.Remove(local)
		return "", "", 0, err
	}
	return local, sum, size, nil
}

func hashFile(p string) (string, int64, error) {
	f, err := os.Open(p)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	return hex.EncodeToString(h.Sum(nil)), n, err
}

// AddRequest is POST /v1/collection/loras: a LoRA already on the remote
// (a run's LoRA or checkpoint, or any key, such as a merge a GPU server
// uploaded) copied into the collection.
type AddRequest struct {
	Remote      string   `json:"remote"`
	Run         string   `json:"run"`
	Key         string   `json:"key"`
	Name        string   `json:"name"`
	Description string   `json:"description"`
	Usage       string   `json:"usage"`
	Triggers    []string `json:"trigger_words"`
	Strength    *float64 `json:"strength"`
	BaseModel   string   `json:"base_model"`
	// Samples: run samples (with a run) to keep in the gallery as its samples.
	Samples []RunSample `json:"samples"`
	// From: for a merge, the collection LoRAs it was made of.
	From []string `json:"from"`
	// DeleteSource: remove Key after copying (a merge's upload).
	DeleteSource bool `json:"delete_source"`
}

// Add copies a LoRA on the remote into the collection.
func Add(ctx context.Context, req AddRequest) (*Card, error) {
	_, c, err := open(ctx, req.Remote)
	if err != nil {
		return nil, err
	}
	key := strings.TrimLeft(req.Key, "/")
	if key == "" {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "key is required")
	}
	if strings.HasPrefix(key, "collection/") {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "that file is already in the collection")
	}
	if !strings.HasSuffix(strings.ToLower(key), ".safetensors") {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "a LoRA is a .safetensors file")
	}
	src := Source{Kind: "key", Key: key}
	if req.Run != "" {
		files, err := portable.ListRunFiles(ctx, req.Remote, req.Run)
		if err != nil {
			return nil, err
		}
		found := false
		for _, f := range files.Files {
			if f.Key == key && (f.Kind == "lora" || f.Kind == "checkpoint") {
				found = true
				src = Source{Kind: "run", Run: req.Run, Step: f.Step, Key: key}
			}
		}
		if !found {
			return nil, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("%s is not a LoRA or checkpoint of %s", key, req.Run))
		}
	} else if len(req.Samples) > 0 {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "samples come with a run")
	}
	if len(req.From) > 0 {
		src.Kind, src.From = "merge", req.From
	}
	name, err := cleanName(req.Name, path.Base(key))
	if err != nil {
		return nil, err
	}

	local, sum, size, err := pull(ctx, c, key)
	if err != nil {
		return nil, remoteFail(err)
	}
	defer os.Remove(local)
	id := newID("lr_")
	card := &Card{ID: id, Name: name, Description: req.Description, Usage: req.Usage, Triggers: cleanTriggers(req.Triggers),
		Strength: 1, BaseModel: req.BaseModel, Source: src, Samples: []Sample{}, CreatedAt: time.Now().UTC()}
	if req.Strength != nil {
		card.Strength = *req.Strength
	}
	card.UpdatedAt = card.CreatedAt
	card.File = File{Key: lorasPrefix + id + "/" + modelName, Size: size, SHA256: sum}
	if _, err := c.Put(ctx, card.File.Key, local, nil); err != nil {
		return nil, remoteFail(err)
	}
	if err := writeJSON(ctx, c, cardKey(id), card); err != nil {
		return nil, remoteFail(err)
	}
	if len(req.Samples) > 0 {
		if _, err := AddRunSamples(ctx, req.Remote, req.Run, req.Samples, id); err != nil {
			return nil, err
		}
		if card, err = getCard(ctx, c, id); err != nil {
			return nil, err
		}
	}
	if req.DeleteSource && req.Run == "" {
		_ = c.Delete(ctx, key)
	}
	sign(ctx, c, card)
	return card, nil
}

func cleanTriggers(in []string) []string {
	out := []string{}
	for _, t := range in {
		if t = strings.TrimSpace(t); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func sampleExt(key string) string {
	ext := strings.ToLower(path.Ext(key))
	switch ext {
	case ".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm":
		return ext
	}
	return ""
}

// Update changes a LoRA's card.
func Update(ctx context.Context, remoteName, id string, e Edit) (*Card, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	if e.Name != nil {
		n, err := cleanName(*e.Name, "")
		if err != nil {
			return nil, err
		}
		e.Name = &n
	}
	var out *Card
	if err := editCard(ctx, c, remoteName, id, func(card *Card) bool {
		if e.Name != nil {
			card.Name = *e.Name
		}
		if e.Description != nil {
			card.Description = *e.Description
		}
		if e.Usage != nil {
			card.Usage = *e.Usage
		}
		if e.Triggers != nil {
			card.Triggers = cleanTriggers(*e.Triggers)
		}
		if e.Strength != nil {
			card.Strength = *e.Strength
		}
		if e.BaseModel != nil {
			card.BaseModel = *e.BaseModel
		}
		out = card
		return true
	}); err != nil {
		return nil, err
	}
	sign(ctx, c, out)
	return out, nil
}

// Delete removes a LoRA and its file. Its samples stay in the gallery; stacks
// that name it keep the id and show it as missing.
func Delete(ctx context.Context, remoteName, id string) error {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return err
	}
	if err := checkID(id); err != nil {
		return err
	}
	card, err := getCard(ctx, c, id)
	if err != nil {
		return err
	}
	for _, s := range card.Samples {
		_, _ = editItem(ctx, c, remoteName, s.ID, func(it *Item) { it.LoRAIDs = without(it.LoRAIDs, id) })
	}
	unlock := lock(remoteName + "|" + id)
	defer unlock()
	objs, err := c.List(ctx, lorasPrefix+id+"/")
	if err != nil {
		return remoteFail(err)
	}
	// the card last, so a failed delete leaves a card that can be deleted again
	for _, o := range objs {
		if !strings.HasSuffix(o.Key, "/card.json") {
			if err := c.Delete(ctx, o.Key); err != nil {
				return remoteFail(err)
			}
		}
	}
	return remoteFail(c.Delete(ctx, cardKey(id)))
}

// LinkSamples makes gallery items samples of a LoRA.
func LinkSamples(ctx context.Context, remoteName, id string, ids []string) (*Card, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	if len(ids) == 0 {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "pick at least one image")
	}
	card, err := linkSamples(ctx, c, remoteName, id, ids)
	if err != nil {
		return nil, err
	}
	sign(ctx, c, card)
	return card, nil
}

func without(list []string, s string) []string {
	out := []string{}
	for _, x := range list {
		if x != s {
			out = append(out, x)
		}
	}
	return out
}

// UnlinkSample takes a sample off a LoRA; the image stays in the gallery.
func UnlinkSample(ctx context.Context, remoteName, id, sid string) (*Card, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	var out *Card
	found := false
	if err := editCard(ctx, c, remoteName, id, func(card *Card) bool {
		found = dropSample(card, sid)
		out = card
		return found
	}); err != nil {
		return nil, err
	}
	if !found {
		return nil, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("no sample %s on %s", sid, id))
	}
	_, _ = editItem(ctx, c, remoteName, sid, func(it *Item) { it.LoRAIDs = without(it.LoRAIDs, id) })
	sign(ctx, c, out)
	return out, nil
}

// CoverSample makes a sample the LoRA's first (its cover).
func CoverSample(ctx context.Context, remoteName, id, sid string) (*Card, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	var out *Card
	found := false
	if err := editCard(ctx, c, remoteName, id, func(card *Card) bool {
		out = card
		i := sampleIndex(card, sid)
		found = i >= 0
		if i > 0 {
			s := card.Samples[i]
			card.Samples = append([]Sample{s}, append(card.Samples[:i:i], card.Samples[i+1:]...)...)
			return true
		}
		return false
	}); err != nil {
		return nil, err
	}
	if !found {
		return nil, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("no sample %s on %s", sid, id))
	}
	sign(ctx, c, out)
	return out, nil
}

func sampleIndex(card *Card, sid string) int {
	for i, s := range card.Samples {
		if s.ID == sid {
			return i
		}
	}
	return -1
}

func validCollectionKey(key string) bool {
	if !strings.HasPrefix(key, "collection/") || strings.ContainsAny(key, "\\\x00") {
		return false
	}
	cleaned := strings.TrimPrefix(path.Clean("/"+key), "/")
	return cleaned == key && strings.HasPrefix(cleaned, "collection/")
}

// RawPath is a collection file in the local cache, for a remote that hands
// out no links (fs, hf): the browser's <img> loads it through the studio.
func RawPath(ctx context.Context, remoteName, key string) (string, error) {
	if !validCollectionKey(key) {
		return "", v1api.Errorf(v1api.CodeInvalidRequest, "not a collection file")
	}
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return "", err
	}
	dir, err := tempDir()
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256([]byte(remoteName + "|" + key))
	local := filepath.Join(dir, "raw-"+hex.EncodeToString(sum[:12])+path.Ext(key))
	unlock := lock("raw|" + remoteName + "|" + key)
	defer unlock()
	if _, err := os.Stat(local); err == nil {
		return local, nil
	}
	tmp, err := os.CreateTemp(dir, ".raw-*")
	if err != nil {
		return "", err
	}
	tmpPath := tmp.Name()
	tmp.Close()
	defer os.Remove(tmpPath)
	if err := c.Get(ctx, key, tmpPath, nil); err != nil {
		return "", remoteFail(err)
	}
	if err := os.Rename(tmpPath, local); err != nil {
		return "", err
	}
	return local, nil
}

// ThumbPath returns a cached small JPEG thumbnail (max 512px) for a collection
// image key, generating it lazily from RawPath on first request (and falling
// back to RawPath for videos or non-image files).
func ThumbPath(ctx context.Context, remoteName, key string) (string, error) {
	if !validCollectionKey(key) {
		return "", v1api.Errorf(v1api.CodeInvalidRequest, "not a collection file")
	}
	dir, err := tempDir()
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256([]byte(remoteName + "|" + key))
	local := filepath.Join(dir, "thumb-"+hex.EncodeToString(sum[:12])+".jpg")
	unlock := lock("thumb|" + remoteName + "|" + key)
	defer unlock()
	if _, err := os.Stat(local); err == nil {
		return local, nil
	}
	raw, err := RawPath(ctx, remoteName, key)
	if err != nil {
		return "", err
	}
	tmp, _, _, _, _, _, err := makeThumbFile(raw, dir)
	if err != nil {
		return raw, nil
	}
	if err := os.Rename(tmp, local); err != nil {
		os.Remove(tmp)
		return raw, nil
	}
	return local, nil
}

// LinkOf signs a download link for a collection file.
func LinkOf(ctx context.Context, remoteName, key, filename string, ttl time.Duration) (string, error) {
	if !validCollectionKey(key) {
		return "", v1api.Errorf(v1api.CodeInvalidRequest, "not a collection file")
	}
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return "", err
	}
	l, ok := c.(remote.Linker)
	if !ok {
		return "", v1api.Errorf(v1api.CodeConflict, "this remote hands out no links")
	}
	u, err := l.DownloadURL(ctx, key, filename, ttl)
	return u, remoteFail(err)
}

// ---- stacks ----

// ListStacks is every stack, newest first.
func ListStacks(ctx context.Context, remoteName string) ([]Stack, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	objs, err := c.List(ctx, stacksPrefix)
	if err != nil {
		return nil, remoteFail(err)
	}
	out := []Stack{}
	for _, o := range objs {
		if !strings.HasSuffix(o.Key, ".json") {
			continue
		}
		var s Stack
		if ok, err := readJSON(ctx, c, o.Key, &s); err == nil && ok {
			if s.Items == nil {
				s.Items = []StackItem{}
			}
			out = append(out, s)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].CreatedAt.After(out[j].CreatedAt) })
	return out, nil
}

// StackInput is the body of POST and PUT /v1/collection/stacks.
type StackInput struct {
	Name        string      `json:"name"`
	Description string      `json:"description"`
	Items       []StackItem `json:"items"`
}

// SaveStack creates (id "") or replaces a stack.
func SaveStack(ctx context.Context, remoteName, id string, in StackInput) (*Stack, error) {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return nil, err
	}
	name := strings.TrimSpace(in.Name)
	if name == "" {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "name is required")
	}
	if len(in.Items) == 0 {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "a stack holds at least one LoRA")
	}
	for _, it := range in.Items {
		if err := checkID(it.ID); err != nil {
			return nil, err
		}
	}
	s := &Stack{Name: name, Description: in.Description, Items: in.Items, UpdatedAt: time.Now().UTC()}
	if id == "" {
		s.ID, s.CreatedAt = newID("st_"), s.UpdatedAt
	} else {
		if err := checkID(id); err != nil {
			return nil, err
		}
		unlock := lock(remoteName + "|" + id)
		defer unlock()
		var old Stack
		ok, err := readJSON(ctx, c, stackKey(id), &old)
		if err != nil {
			return nil, remoteFail(err)
		}
		if !ok {
			return nil, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("no stack %s", id))
		}
		s.ID, s.CreatedAt = id, old.CreatedAt
	}
	if err := writeJSON(ctx, c, stackKey(s.ID), s); err != nil {
		return nil, remoteFail(err)
	}
	return s, nil
}

// DeleteStack removes a stack (its LoRAs stay).
func DeleteStack(ctx context.Context, remoteName, id string) error {
	_, c, err := open(ctx, remoteName)
	if err != nil {
		return err
	}
	if err := checkID(id); err != nil {
		return err
	}
	if _, err := c.Stat(ctx, stackKey(id)); errors.Is(err, remote.ErrNotFound) {
		return v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("no stack %s", id))
	}
	return remoteFail(c.Delete(ctx, stackKey(id)))
}
