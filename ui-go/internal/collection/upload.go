package collection

// Uploading a LoRA from the browser: chunks append to a temp file on the
// studio, then Finish hashes it and puts it in the collection.

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/geocine/aitoolkit/internal/v1api"
)

// Upload is a LoRA file on its way in.
type Upload struct {
	ID      string    `json:"id"`
	Remote  string    `json:"remote"`
	Name    string    `json:"name"`
	Size    int64     `json:"size"`
	Offset  int64     `json:"offset"`
	Started time.Time `json:"started_at"`
	local   string
	mu      sync.Mutex
}

var (
	uploadsMu sync.Mutex
	uploads   = map[string]*Upload{}
)

// maxUpload bounds a LoRA upload (the largest LoRAs are a few GB).
const maxUpload = 16 << 30

// StartUpload opens an upload of size bytes.
func StartUpload(ctx context.Context, remoteName, name string, size int64) (*Upload, error) {
	if _, _, err := open(ctx, remoteName); err != nil {
		return nil, err
	}
	if !strings.HasSuffix(strings.ToLower(name), ".safetensors") {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "a LoRA is a .safetensors file")
	}
	if size <= 0 || size > maxUpload {
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "size must be between 1 byte and 16 GB")
	}
	dir, err := tempDir()
	if err != nil {
		return nil, err
	}
	f, err := os.CreateTemp(dir, "upload-*")
	if err != nil {
		return nil, err
	}
	f.Close()
	u := &Upload{ID: newID("up_"), Remote: remoteName, Name: name, Size: size, Started: time.Now().UTC(), local: f.Name()}
	uploadsMu.Lock()
	// drop uploads abandoned for a day
	for id, old := range uploads {
		if time.Since(old.Started) > 24*time.Hour {
			os.Remove(old.local)
			delete(uploads, id)
		}
	}
	uploads[u.ID] = u
	uploadsMu.Unlock()
	return u, nil
}

func getUpload(id string) (*Upload, error) {
	uploadsMu.Lock()
	defer uploadsMu.Unlock()
	u := uploads[id]
	if u == nil {
		return nil, v1api.Errorf(v1api.CodeNotFound, "no upload "+id+" (it expired, or the studio restarted): start again")
	}
	return u, nil
}

// PutChunk appends body at offset (which must be where the file ends).
func PutChunk(id string, offset int64, body io.Reader) (*Upload, error) {
	u, err := getUpload(id)
	if err != nil {
		return nil, err
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	if offset != u.Offset {
		return nil, v1api.Errorf(v1api.CodeConflict, fmt.Sprintf("offset %d, but the upload has %d bytes", offset, u.Offset))
	}
	f, err := os.OpenFile(u.local, os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, err
	}
	n, err := io.Copy(f, io.LimitReader(body, u.Size-u.Offset+1))
	f.Close()
	if err != nil {
		os.Truncate(u.local, u.Offset)
		return nil, err
	}
	if u.Offset+n > u.Size {
		os.Truncate(u.local, u.Offset)
		return nil, v1api.Errorf(v1api.CodeInvalidRequest, "more bytes than the size given")
	}
	u.Offset += n
	return u, nil
}

// FinishRequest describes the uploaded LoRA.
type FinishRequest struct {
	Name        string   `json:"name"`
	Description string   `json:"description"`
	Usage       string   `json:"usage"`
	Triggers    []string `json:"trigger_words"`
	Strength    *float64 `json:"strength"`
	BaseModel   string   `json:"base_model"`
	// MergedFrom: the collection LoRAs this file was merged from (a stack's
	// Merge); the card then records it as a merge, not an upload.
	MergedFrom []string `json:"merged_from"`
}

// FinishUpload puts a complete upload in the collection.
func FinishUpload(ctx context.Context, id string, req FinishRequest) (*Card, error) {
	u, err := getUpload(id)
	if err != nil {
		return nil, err
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.Offset != u.Size {
		return nil, v1api.Errorf(v1api.CodeConflict, fmt.Sprintf("the upload has %d of %d bytes", u.Offset, u.Size))
	}
	_, c, err := open(ctx, u.Remote)
	if err != nil {
		return nil, err
	}
	name, err := cleanName(req.Name, u.Name)
	if err != nil {
		return nil, err
	}
	sum, size, err := hashFile(u.local)
	if err != nil {
		return nil, err
	}
	cid := newID("lr_")
	card := &Card{ID: cid, Name: name, Description: req.Description, Usage: req.Usage, Triggers: cleanTriggers(req.Triggers),
		Strength: 1, BaseModel: req.BaseModel, Source: Source{Kind: "upload"}, Samples: []Sample{}, CreatedAt: time.Now().UTC()}
	if req.Strength != nil {
		card.Strength = *req.Strength
	}
	if len(req.MergedFrom) > 0 {
		card.Source = Source{Kind: "merge", From: req.MergedFrom}
	}
	card.UpdatedAt = card.CreatedAt
	card.File = File{Key: lorasPrefix + cid + "/" + modelName, Size: size, SHA256: sum}
	if _, err := c.Put(ctx, card.File.Key, u.local, nil); err != nil {
		return nil, remoteFail(err)
	}
	if err := writeJSON(ctx, c, cardKey(cid), card); err != nil {
		return nil, remoteFail(err)
	}
	uploadsMu.Lock()
	delete(uploads, id)
	uploadsMu.Unlock()
	os.Remove(u.local)
	sign(ctx, c, card)
	return card, nil
}

// CancelUpload drops an upload.
func CancelUpload(id string) error {
	u, err := getUpload(id)
	if err != nil {
		return err
	}
	uploadsMu.Lock()
	delete(uploads, id)
	uploadsMu.Unlock()
	os.Remove(u.local)
	return nil
}
