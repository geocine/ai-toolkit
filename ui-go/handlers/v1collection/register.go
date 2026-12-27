// Package v1collection serves the LoRA collection, its gallery and stacks
// (docs/headless.md, "LoRA collection"), kept on a remote.
package v1collection

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"mime"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/geocine/aitoolkit/internal/collection"
	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/v1api"
)

// Register serves the routes.
func Register(mux *http.ServeMux) {
	httpx.Handle(mux, "GET /v1/collection/loras", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		items, err := collection.List(r.Context(), rem)
		respondItems(w, r, items, err)
	}))
	httpx.Handle(mux, "POST /v1/collection/loras", addLora)
	httpx.Handle(mux, "GET /v1/collection/copies", func(w http.ResponseWriter, r *http.Request) {
		v1api.Items(w, collection.ListCopyTasks(r.Context(), r.URL.Query().Get("remote")))
	})
	httpx.Handle(mux, "GET /v1/collection/loras/{id}", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		card, err := collection.Get(r.Context(), rem, r.PathValue("id"))
		respond(w, r, card, err)
	}))
	httpx.Handle(mux, "PATCH /v1/collection/loras/{id}", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		var e collection.Edit
		if !v1api.Decode(w, r, &e) {
			return
		}
		card, err := collection.Update(r.Context(), rem, r.PathValue("id"), e)
		respond(w, r, card, err)
	}))
	httpx.Handle(mux, "DELETE /v1/collection/loras/{id}", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		if err := collection.Delete(r.Context(), rem, r.PathValue("id")); err != nil {
			v1api.Respond(w, r, err)
			return
		}
		v1api.NoContent(w)
	}))
	httpx.Handle(mux, "POST /v1/collection/loras/{id}/samples", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		var b struct {
			IDs []string `json:"ids"`
		}
		if !v1api.Decode(w, r, &b) {
			return
		}
		card, err := collection.LinkSamples(r.Context(), rem, r.PathValue("id"), b.IDs)
		respond(w, r, card, err)
	}))
	httpx.Handle(mux, "DELETE /v1/collection/loras/{id}/samples/{sid}", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		card, err := collection.UnlinkSample(r.Context(), rem, r.PathValue("id"), r.PathValue("sid"))
		respond(w, r, card, err)
	}))
	httpx.Handle(mux, "POST /v1/collection/loras/{id}/samples/{sid}/cover", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		card, err := collection.CoverSample(r.Context(), rem, r.PathValue("id"), r.PathValue("sid"))
		respond(w, r, card, err)
	}))

	httpx.Handle(mux, "POST /v1/collection/uploads", func(w http.ResponseWriter, r *http.Request) {
		var b struct {
			Remote string `json:"remote"`
			Name   string `json:"name"`
			Size   int64  `json:"size"`
		}
		if !v1api.Decode(w, r, &b) {
			return
		}
		u, err := collection.StartUpload(r.Context(), b.Remote, b.Name, b.Size)
		if err != nil {
			v1api.Respond(w, r, err)
			return
		}
		v1api.Created(w, u)
	})
	httpx.Handle(mux, "PUT /v1/collection/uploads/{id}", func(w http.ResponseWriter, r *http.Request) {
		off, err := strconv.ParseInt(r.URL.Query().Get("offset"), 10, 64)
		if err != nil || off < 0 {
			v1api.Fail(w, v1api.CodeInvalidRequest, "offset (bytes) is required")
			return
		}
		u, err := collection.PutChunk(r.PathValue("id"), off, r.Body)
		respond(w, r, u, err)
	})
	httpx.Handle(mux, "POST /v1/collection/uploads/{id}/finish", func(w http.ResponseWriter, r *http.Request) {
		var b collection.FinishRequest
		if !v1api.Decode(w, r, &b) {
			return
		}
		card, err := collection.FinishUpload(r.Context(), r.PathValue("id"), b)
		if err != nil {
			v1api.Respond(w, r, err)
			return
		}
		v1api.Created(w, card)
	})
	httpx.Handle(mux, "DELETE /v1/collection/uploads/{id}", func(w http.ResponseWriter, r *http.Request) {
		if err := collection.CancelUpload(r.PathValue("id")); err != nil {
			v1api.Respond(w, r, err)
			return
		}
		v1api.NoContent(w)
	})

	httpx.Handle(mux, "GET /v1/collection/gallery", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		items, err := collection.Gallery(r.Context(), rem, r.URL.Query().Get("lora"))
		respondItems(w, r, items, err)
	}))
	httpx.Handle(mux, "POST /v1/collection/gallery", withRemote(addGalleryItem))
	httpx.Handle(mux, "POST /v1/collection/gallery/from-run", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		var b struct {
			Run     string                 `json:"run"`
			Samples []collection.RunSample `json:"samples"`
			Lora    string                 `json:"lora"`
		}
		if !v1api.Decode(w, r, &b) {
			return
		}
		items, err := collection.AddRunSamples(r.Context(), rem, b.Run, b.Samples, b.Lora)
		respondItems(w, r, items, err)
	}))
	httpx.Handle(mux, "PATCH /v1/collection/gallery/{id}", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		var e collection.ItemEdit
		if !v1api.Decode(w, r, &e) {
			return
		}
		it, err := collection.UpdateItem(r.Context(), rem, r.PathValue("id"), e)
		respond(w, r, it, err)
	}))
	httpx.Handle(mux, "DELETE /v1/collection/gallery/{id}", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		if err := collection.DeleteItem(r.Context(), rem, r.PathValue("id")); err != nil {
			v1api.Respond(w, r, err)
			return
		}
		v1api.NoContent(w)
	}))
	httpx.Handle(mux, "GET /v1/collection/raw", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		key := r.URL.Query().Get("key")
		wantThumb := r.URL.Query().Get("thumb") == "1" || r.URL.Query().Get("thumb") == "true"
		if wantThumb {
			local, err := collection.ThumbPath(r.Context(), rem, key)
			if err != nil {
				v1api.Respond(w, r, err)
				return
			}
			if t := mime.TypeByExtension(path.Ext(local)); t != "" {
				w.Header().Set("Content-Type", t)
			}
			w.Header().Set("Cache-Control", "private, max-age=31536000, immutable")
			http.ServeFile(w, r, local)
			return
		}
		if u, err := collection.LinkOf(r.Context(), rem, key, path.Base(key), collection.LinkTTL); err == nil && strings.HasPrefix(key, "collection/") {
			http.Redirect(w, r, u, http.StatusFound)
			return
		}
		local, err := collection.RawPath(r.Context(), rem, key)
		if err != nil {
			v1api.Respond(w, r, err)
			return
		}
		if t := mime.TypeByExtension(path.Ext(key)); t != "" {
			w.Header().Set("Content-Type", t)
		}
		w.Header().Set("Cache-Control", "private, max-age=86400")
		http.ServeFile(w, r, local)
	}))

	httpx.Handle(mux, "GET /v1/collection/stacks", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		items, err := collection.ListStacks(r.Context(), rem)
		respondItems(w, r, items, err)
	}))
	saveStack := func(w http.ResponseWriter, r *http.Request, rem string) {
		var in collection.StackInput
		if !v1api.Decode(w, r, &in) {
			return
		}
		s, err := collection.SaveStack(r.Context(), rem, r.PathValue("id"), in)
		if err != nil {
			v1api.Respond(w, r, err)
			return
		}
		if r.Method == http.MethodPost {
			v1api.Created(w, s)
			return
		}
		v1api.OK(w, s)
	}
	httpx.Handle(mux, "POST /v1/collection/stacks", withRemote(saveStack))
	httpx.Handle(mux, "PUT /v1/collection/stacks/{id}", withRemote(saveStack))
	httpx.Handle(mux, "DELETE /v1/collection/stacks/{id}", withRemote(func(w http.ResponseWriter, r *http.Request, rem string) {
		if err := collection.DeleteStack(r.Context(), rem, r.PathValue("id")); err != nil {
			v1api.Respond(w, r, err)
			return
		}
		v1api.NoContent(w)
	}))
}

func withRemote(h func(http.ResponseWriter, *http.Request, string)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		rem := r.URL.Query().Get("remote")
		if rem == "" {
			v1api.Fail(w, v1api.CodeInvalidRequest, "remote is required")
			return
		}
		h(w, r, rem)
	}
}

func respond(w http.ResponseWriter, r *http.Request, v any, err error) {
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.OK(w, v)
}

func respondItems[T any](w http.ResponseWriter, r *http.Request, items []T, err error) {
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.Items(w, items)
}

func addLora(w http.ResponseWriter, r *http.Request) {
	var req collection.AddRequest
	if !v1api.Decode(w, r, &req) {
		return
	}
	if req.Remote == "" {
		v1api.Fail(w, v1api.CodeInvalidRequest, "remote is required")
		return
	}
	if r.URL.Query().Get("async") == "1" || r.URL.Query().Get("async") == "true" {
		task, err := collection.StartAdd(r.Context(), req)
		if err != nil {
			v1api.Respond(w, r, err)
			return
		}
		v1api.JSON(w, http.StatusAccepted, task)
		return
	}
	card, err := collection.Add(r.Context(), req)
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	v1api.Created(w, card)
}

// maxGalleryFile bounds one gallery image or video.
const maxGalleryFile = 512 << 20

// addGalleryItem stores an image: multipart (file, meta: the Item as JSON)
// from the browser, or JSON {data_base64, ext, item} from an agent.
// ?lora= also makes it a sample of that LoRA.
func addGalleryItem(w http.ResponseWriter, r *http.Request, rem string) {
	var (
		meta  collection.Item
		ext   string
		local string
	)
	tmp, err := os.CreateTemp("", "gallery-*")
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	local = tmp.Name()
	defer os.Remove(local)
	if strings.HasPrefix(r.Header.Get("Content-Type"), "multipart/") {
		r.Body = http.MaxBytesReader(w, r.Body, maxGalleryFile+1<<20)
		f, hdr, err := r.FormFile("file")
		if err != nil {
			tmp.Close()
			var maxErr *http.MaxBytesError
			if errors.As(err, &maxErr) {
				v1api.Fail(w, v1api.CodeTooLarge, "the file is larger than 512 MB")
				return
			}
			v1api.Fail(w, v1api.CodeInvalidRequest, "file is required")
			return
		}
		_, err = io.Copy(tmp, f)
		f.Close()
		tmp.Close()
		if err != nil {
			v1api.Fail(w, v1api.CodeTooLarge, "the file is larger than 512 MB")
			return
		}
		ext = filepath.Ext(hdr.Filename)
		if m := r.FormValue("meta"); m != "" {
			if err := json.Unmarshal([]byte(m), &meta); err != nil {
				v1api.Fail(w, v1api.CodeInvalidRequest, "meta must be JSON: "+err.Error())
				return
			}
		}
	} else {
		var b struct {
			Data string          `json:"data_base64"`
			Ext  string          `json:"ext"`
			Item collection.Item `json:"item"`
		}
		if !v1api.Decode(w, r, &b) {
			tmp.Close()
			return
		}
		data, err := base64.StdEncoding.DecodeString(b.Data)
		if err != nil || len(data) == 0 {
			tmp.Close()
			v1api.Fail(w, v1api.CodeInvalidRequest, "data_base64 must be the file, base64")
			return
		}
		_, err = tmp.Write(data)
		tmp.Close()
		if err != nil {
			v1api.Internal(w, r, err)
			return
		}
		ext, meta = b.Ext, b.Item
		if ext != "" && !strings.HasPrefix(ext, ".") {
			ext = "." + ext
		}
	}
	dedupe := r.URL.Query().Get("dedupe") == "1" || r.URL.Query().Get("dedupe") == "true"
	it, err := collection.AddItem(r.Context(), rem, collection.NewItem{Local: local, Ext: ext, Item: meta, Dedupe: dedupe}, r.URL.Query().Get("lora"))
	if err != nil {
		v1api.Respond(w, r, err)
		return
	}
	if it.Duplicate {
		v1api.OK(w, it)
		return
	}
	v1api.Created(w, it)
}
