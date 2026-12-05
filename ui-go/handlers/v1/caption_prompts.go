package v1

// Caption prompt templates: prompts saved by name to caption a dataset with
// (POST /v1/datasets/{name}/caption takes the text as prompt). A few come
// built in; the user's own are kept in the fork settings.

import (
	"encoding/json"
	"net/http"
	"regexp"
	"slices"
	"strings"

	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/v1api"
)

type captionPrompt struct {
	ID      string `json:"id"`
	Name    string `json:"name"`
	Text    string `json:"text"`
	BuiltIn bool   `json:"built_in"`
}

const captionPromptsKey = "caption.prompts"

const (
	maxCaptionPrompts   = 100
	maxCaptionPromptLen = 4000
)

var captionPromptID = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{0,47}$`)

// a detailed prompt that keeps the trigger word in place
func personPrompt(as string) string {
	return "Caption this image as a detailed image-generation prompt. Describe all visible details clearly and confidently. " +
		"Do not use uncertain phrases like “appears to be,” “possibly,” or “seems.”\n\n" +
		"Start with “A photo of [trigger] as " + as + "” or “[trigger] as " + as + ".” Keep `[trigger]` exactly as written. No preamble. Output only the caption."
}

var builtinCaptionPrompts = []captionPrompt{
	{ID: "young-woman", Name: "Young woman, detailed", BuiltIn: true,
		Text: "Caption this image as a detailed image-generation prompt. Describe all visible details clearly and confidently. " +
			"Do not use uncertain phrases like “appears to be,” “possibly,” or “seems.”\n\n" +
			"Start with “A photo of [trigger] as a young female” or “[trigger] as a young woman.” Keep `[trigger]` exactly as written. No preamble. Output only the caption."},
	{ID: "young-man", Name: "Young man, detailed", BuiltIn: true,
		Text: "Caption this image as a detailed image-generation prompt. Describe all visible details clearly and confidently. " +
			"Do not use uncertain phrases like “appears to be,” “possibly,” or “seems.”\n\n" +
			"Start with “A photo of [trigger] as a young male” or “[trigger] as a young man.” Keep `[trigger]` exactly as written. No preamble. Output only the caption."},
	{ID: "man", Name: "Man, detailed", BuiltIn: true, Text: personPrompt("a man")},
	{ID: "woman", Name: "Woman, detailed", BuiltIn: true, Text: personPrompt("a woman")},
}

func storedCaptionPrompts(r *http.Request) ([]captionPrompt, error) {
	v, ok, err := state.Setting(r.Context(), captionPromptsKey)
	if err != nil || !ok || v == "" {
		return []captionPrompt{}, err
	}
	var out []captionPrompt
	if err := json.Unmarshal([]byte(v), &out); err != nil {
		return []captionPrompt{}, nil
	}
	return out, nil
}

func saveCaptionPrompts(r *http.Request, list []captionPrompt) error {
	b, err := json.Marshal(list)
	if err != nil {
		return err
	}
	return state.SetSetting(r.Context(), captionPromptsKey, string(b))
}

// listCaptionPrompts is GET /v1/caption-prompts: the built-in ones, then the
// user's own by name.
func listCaptionPrompts(w http.ResponseWriter, r *http.Request) {
	own, err := storedCaptionPrompts(r)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	slices.SortFunc(own, func(a, b captionPrompt) int { return strings.Compare(strings.ToLower(a.Name), strings.ToLower(b.Name)) })
	v1api.OK(w, map[string]any{"items": append(slices.Clone(builtinCaptionPrompts), own...)})
}

// putCaptionPrompt is PUT /v1/caption-prompts/{id} {name, text}: creates or
// replaces one of the user's prompts. Built-in ones stay as they are.
func putCaptionPrompt(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if !captionPromptID.MatchString(id) {
		v1api.Fail(w, v1api.CodeInvalidRequest, "id must be lowercase letters, digits and dashes (up to 48)")
		return
	}
	if slices.ContainsFunc(builtinCaptionPrompts, func(p captionPrompt) bool { return p.ID == id }) {
		v1api.Fail(w, v1api.CodeConflict, "that's a built-in prompt: save your version under another id")
		return
	}
	var body struct {
		Name string `json:"name"`
		Text string `json:"text"`
	}
	if !v1api.Decode(w, r, &body) {
		return
	}
	body.Name, body.Text = strings.TrimSpace(body.Name), strings.TrimSpace(body.Text)
	switch {
	case body.Name == "" || len(body.Name) > 80:
		v1api.Fail(w, v1api.CodeInvalidRequest, "name is required (up to 80 characters)")
		return
	case body.Text == "" || len(body.Text) > maxCaptionPromptLen:
		v1api.Fail(w, v1api.CodeInvalidRequest, "text is required (up to 4000 characters)")
		return
	}
	own, err := storedCaptionPrompts(r)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	p := captionPrompt{ID: id, Name: body.Name, Text: body.Text}
	if i := slices.IndexFunc(own, func(x captionPrompt) bool { return x.ID == id }); i >= 0 {
		own[i] = p
	} else {
		if len(own) >= maxCaptionPrompts {
			v1api.Fail(w, v1api.CodeConflict, "too many caption prompts: delete one first")
			return
		}
		own = append(own, p)
	}
	if err := saveCaptionPrompts(r, own); err != nil {
		v1api.Internal(w, r, err)
		return
	}
	v1api.OK(w, p)
}

// deleteCaptionPrompt is DELETE /v1/caption-prompts/{id}.
func deleteCaptionPrompt(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	own, err := storedCaptionPrompts(r)
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	i := slices.IndexFunc(own, func(x captionPrompt) bool { return x.ID == id })
	if i < 0 {
		v1api.Fail(w, v1api.CodeNotFound, "no caption prompt "+id+" of yours (built-in ones can't be deleted)")
		return
	}
	if err := saveCaptionPrompts(r, slices.Delete(own, i, i+1)); err != nil {
		v1api.Internal(w, r, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}
