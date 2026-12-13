package portable

import (
	"context"
	"fmt"
	"path"
	"strings"
	"time"

	"github.com/geocine/aitoolkit/internal/remote"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// linkTTL is how long a download link works: long enough to start a big
// download, short enough that a leaked link soon stops working.
const linkTTL = 15 * time.Minute

// RunFile is one file of a run kept on a remote (its manifest's files and
// samples).
type RunFile struct {
	Name string `json:"name"`
	Key  string `json:"key"`
	Size int64  `json:"size"`
	Step *int   `json:"step"`
	// Kind: lora (the finished LoRA), checkpoint, optimizer, sample, log,
	// config or other.
	Kind string `json:"kind"`
	// Older: a step checkpoint the remote keeps (keep_checkpoints) that the
	// manifest doesn't name: downloadable, but continuing the run doesn't use it.
	Older bool `json:"older,omitempty"`
	// SHA256: the file's full hash, for a server that fetches it from a link
	// and checks it (empty for older checkpoints: their key holds only a prefix).
	SHA256 string `json:"sha256,omitempty"`
}

// RunFiles is GET /v1/portable/jobs/{name}/files.
type RunFiles struct {
	Name  string    `json:"name"`
	Step  int       `json:"step"`
	State string    `json:"state"`
	Files []RunFile `json:"files"`
	// Links: the remote hands out direct download links (S3-compatible:
	// R2, Hugging Face storage buckets, S3).
	Links bool `json:"links"`
}

// FileLink is GET /v1/portable/jobs/{name}/files/link.
type FileLink struct {
	URL       string    `json:"url"`
	Filename  string    `json:"filename"`
	Size      int64     `json:"size"`
	ExpiresAt time.Time `json:"expires_at"`
}

func fileKind(f File, sample bool) string {
	name := path.Base(f.Name)
	switch {
	case sample:
		return "sample"
	case strings.HasSuffix(name, ".safetensors") && f.Step == nil:
		return "lora"
	case strings.HasSuffix(name, ".safetensors"):
		return "checkpoint"
	case name == "optimizer.pt":
		return "optimizer"
	case name == "log.txt" || name == "loss_log.db":
		return "log"
	case name == ".job_config.json":
		return "config"
	}
	return "other"
}

// runManifest opens remoteName and reads the run's manifest (404 when absent).
func runManifest(ctx context.Context, remoteName, name string) (remote.Client, *Manifest, error) {
	if err := ValidName(name); err != nil {
		return nil, nil, v1api.Errorf(v1api.CodeInvalidRequest, err.Error())
	}
	r, c, err := remote.Open(ctx, remoteName)
	if err != nil {
		return nil, nil, remoteErr(remoteName, err)
	}
	m, err := readManifest(ctx, c, name)
	if err != nil {
		return nil, nil, v1api.Errorf(v1api.CodeRemoteFailed, err.Error())
	}
	if m == nil {
		return nil, nil, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("no run %q on %s", name, r.Name))
	}
	return c, m, nil
}

// ListRunFiles lists a run's files on a remote, the finished LoRA first.
func ListRunFiles(ctx context.Context, remoteName, name string) (RunFiles, error) {
	c, m, err := runManifest(ctx, remoteName, name)
	if err != nil {
		return RunFiles{}, err
	}
	_, links := c.(remote.Linker)
	out := RunFiles{Name: m.Name, Step: m.Step, State: m.State, Files: []RunFile{}, Links: links}
	order := map[string]int{"lora": 0, "checkpoint": 1, "sample": 2, "optimizer": 3, "log": 4, "config": 5, "other": 6}
	add := func(fs []File, sample bool) {
		for _, f := range fs {
			out.Files = append(out.Files, RunFile{Name: f.Name, Key: f.Key, Size: f.Size, Step: f.Step, Kind: fileKind(f, sample), SHA256: f.SHA256})
		}
	}
	addOlder := func(fs []File) {
		for _, f := range fs {
			out.Files = append(out.Files, RunFile{Name: f.Name, Key: f.Key, Size: f.Size, Step: f.Step, Kind: "checkpoint", Older: true})
		}
	}
	add(m.Files, false)
	// older checkpoints the remote keeps (keep_checkpoints) but the manifest doesn't name
	older, err := olderCheckpoints(ctx, c, m)
	if err != nil {
		return RunFiles{}, v1api.Errorf(v1api.CodeRemoteFailed, err.Error())
	}
	addOlder(older)
	add(m.Samples, true)
	// stable: a manifest's own order within a kind (samples by step)
	for i := 1; i < len(out.Files); i++ {
		for j := i; j > 0 && order[out.Files[j].Kind] < order[out.Files[j-1].Kind]; j-- {
			out.Files[j], out.Files[j-1] = out.Files[j-1], out.Files[j]
		}
	}
	return out, nil
}

// RunFileLink returns a direct, time-limited download link for one of the
// run's files. Only keys the run's manifest names are signed, never an
// arbitrary object in the bucket.
func RunFileLink(ctx context.Context, remoteName, name, key string) (FileLink, error) {
	c, m, err := runManifest(ctx, remoteName, name)
	if err != nil {
		return FileLink{}, err
	}
	var f *File
	for _, list := range [][]File{m.Files, m.Samples} {
		for i := range list {
			if list[i].Key == key {
				f = &list[i]
			}
		}
	}
	if f == nil && key != "" {
		older, err := olderCheckpoints(ctx, c, m)
		if err != nil {
			return FileLink{}, v1api.Errorf(v1api.CodeRemoteFailed, err.Error())
		}
		for i := range older {
			if older[i].Key == key {
				f = &older[i]
			}
		}
	}
	if f == nil || key == "" {
		return FileLink{}, v1api.Errorf(v1api.CodeNotFound, fmt.Sprintf("%s has no file %q (list them with GET /v1/portable/jobs/%s/files)", name, key, name))
	}
	l, ok := c.(remote.Linker)
	if !ok {
		return FileLink{}, v1api.Errorf(v1api.CodeInvalidRequest,
			"this remote can't hand out download links: use an S3-compatible remote (Cloudflare R2, MEGA S4, a Hugging Face storage bucket, S3)")
	}
	filename := path.Base(f.Name)
	u, err := l.DownloadURL(ctx, key, filename, linkTTL)
	if err != nil {
		return FileLink{}, v1api.Errorf(v1api.CodeRemoteFailed, err.Error())
	}
	return FileLink{URL: u, Filename: filename, Size: f.Size, ExpiresAt: time.Now().Add(linkTTL).UTC()}, nil
}
