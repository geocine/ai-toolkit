package codemode

import (
	"fmt"
	"sort"
	"strings"
)

// Param is one input of an operation. Path params are positional arguments
// (in order); query and body params go in one trailing object.
type Param struct {
	Name     string
	Type     string // TypeScript type
	In       string // "path", "query" or "body"
	Optional bool
	Doc      string
}

// Op is one /v1 operation as the `aitk` client exposes it. Ops is the single
// source for both the TypeScript declaration and the sandbox client, so the
// two cannot drift.
type Op struct {
	Group  string
	Name   string
	Method string
	Path   string // with {param} placeholders; {param...} keeps slashes
	Params []Param
	Result string // TypeScript type
	Doc    string
	Mode   string // how the body travels; "" is JSON both ways (see the Mode constants)
}

// Op modes for bodies that are not JSON.
const (
	ModeTextResponse = "response"  // the response body is returned as a string
	ModeTextRequest  = "request"   // the `text` param is the raw request body
	ModeBase64       = "base64"    // the `base64` param, decoded, is the raw request body (max MaxBinaryBytes)
	ModeMultipart    = "multipart" // the `files` param ([{name, base64}]) is sent as multipart files[]
	// ModeLink: a GET that downloads binary. Instead of calling it, the client
	// signs it (POST /v1/links with the path and query) and returns {url,
	// path, expires_at}; `ttl_s` sets the link's lifetime.
	ModeLink = "link"
)

func p(name, typ, in, doc string) Param { return Param{Name: name, Type: typ, In: in, Doc: doc} }
func opt(name, typ, in, doc string) Param {
	return Param{Name: name, Type: typ, In: in, Optional: true, Doc: doc}
}

// Ops mirrors docs/headless.md, Resources.
var Ops = []Op{
	// system
	{Group: "system", Name: "health", Method: "GET", Path: "/v1/health", Result: "Health", Doc: "Server liveness and versions."},
	{Group: "system", Name: "info", Method: "GET", Path: "/v1/system", Result: "SystemInfo", Doc: "GPUs, CPU, disks and the toolkit root."},
	{Group: "system", Name: "server_log", Method: "GET", Path: "/v1/server/log", Result: "LogChunk",
		Doc: "A slice of this GPU server's own log by byte offset, like jobs.log (empty off a GPU server). The studio keeps a copy: machines.kept_log.",
		Params: []Param{opt("offset", "number", "query", "byte offset; negative counts from the end"), opt("limit", "number", "query", "bytes, default 65536, max 1048576")}},

	// jobs
	{Group: "jobs", Name: "list", Method: "GET", Path: "/v1/jobs", Result: "Items<Job>", Doc: "Jobs, newest first.",
		Params: []Param{opt("state", "JobState", "query", "filter by client state"), opt("type", "string", "query", "filter by job type (train, caption, inference)")}},
	{Group: "jobs", Name: "create", Method: "POST", Path: "/v1/jobs", Result: "Job",
		Doc: "Create a job (state draft). Build `config` with templates.render.",
		Params: []Param{p("name", "string", "body", "unique job name (also the output folder name)"),
			p("gpu_ids", "string", "body", `GPU index list, e.g. "0" or "0,1"`),
			p("config", "JobConfig", "body", "the ai-toolkit job config object"),
			opt("type", "string", "body", "job type (default train)"),
			opt("ref", "string", "body", "free reference (e.g. dataset path for caption jobs)"),
			opt("policy", "JobPolicy", "body", "headless behavior: auto resume, auto upload, sync")}},
	{Group: "jobs", Name: "get", Method: "GET", Path: "/v1/jobs/{id}", Result: "Job", Doc: "One job with its state, attempts and latest checkpoint.",
		Params: []Param{p("id", "string", "path", "job id")}},
	{Group: "jobs", Name: "update", Method: "PATCH", Path: "/v1/jobs/{id}", Result: "Job", Doc: "Change a job that is not queued or running (409 otherwise).",
		Params: []Param{p("id", "string", "path", "job id"), opt("name", "string", "body", ""), opt("gpu_ids", "string", "body", ""),
			opt("config", "JobConfig", "body", ""), opt("policy", "JobPolicy", "body", "")}},
	{Group: "jobs", Name: "delete", Method: "DELETE", Path: "/v1/jobs/{id}", Result: "null", Doc: "Delete a job that is not running.",
		Params: []Param{p("id", "string", "path", "job id"), opt("files", "boolean", "query", "true also deletes its output folder (checkpoints, samples); default false keeps it")}},
	{Group: "jobs", Name: "choose", Method: "PUT", Path: "/v1/jobs/{id}/chosen", Result: "Job",
		Doc:    "Mark the checkpoint picked as the run's result (job.chosen): by step or file name, with the LoRA strength it works best at and a note. A step kept only on a remote is fine.",
		Params: []Param{p("id", "string", "path", "job id"), opt("step", "number", "body", ""), opt("file", "string", "body", "checkpoint file name"), opt("strength", "number", "body", "e.g. 0.9"), opt("note", "string", "body", "")}},
	{Group: "jobs", Name: "rate", Method: "PUT", Path: "/v1/jobs/{id}/outcome", Result: "Job",
		Doc:    "Record how the run turned out (job.outcome): great, okay or poor, with a note on why. Kept on the sync remote too, so it outlives the GPU server.",
		Params: []Param{p("id", "string", "path", ""), p("rating", `"great" | "okay" | "poor"`, "body", ""), opt("note", "string", "body", "")}},
	{Group: "jobs", Name: "unrate", Method: "DELETE", Path: "/v1/jobs/{id}/outcome", Result: "Job", Doc: "Clear the run's rating.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "jobs", Name: "datasetSnapshot", Method: "GET", Path: "/v1/jobs/{id}/dataset-snapshot",
		Result: "{ recorded: boolean; datasets: { name: string; files: number; images: number; added: string[]; removed: string[]; changed: string[]; missing: boolean }[] }",
		Doc:    "What the run trained on: every dataset file (captions included) as its latest attempt started, compared with the dataset now (added, removed, changed files). recorded is false for a run that never started with sync on.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "jobs", Name: "unchoose", Method: "DELETE", Path: "/v1/jobs/{id}/chosen", Result: "Job", Doc: "Clear the run's chosen checkpoint.",
		Params: []Param{p("id", "string", "path", "job id")}},
	{Group: "jobs", Name: "preflight", Method: "POST", Path: "/v1/jobs/preflight", Result: "Preflight",
		Doc: "What would go wrong or be wasted if a config ran now, before paying for the GPU: ignored keys, missing datasets, images the trainer skips, uncaptioned or trigger-less captions, low disk, a missing local model, an unreachable sync remote, a different run the sync remote already keeps under the name (blocks: it would never sync), checkpoints that will not be kept, when done with nowhere to keep the results. ok is false when anything blocks. Run it on a config or a created job before jobs.start.",
		Params: []Param{opt("config", "JobConfig", "body", "a config to check"), opt("job_id", "string", "body", "a created job (its config and policy)"),
			opt("policy", "JobPolicy", "body", "the policy the job will get (with config)"),
			opt("name", "string", "body", "the name the job will be created with (checks the sync remote for a clash)")}},
	{Group: "jobs", Name: "start", Method: "POST", Path: "/v1/jobs/{id}/start", Result: "Job",
		Doc:    "Queue the job and make sure its GPU queue runs. A job with checkpoints resumes from the latest one.",
		Params: []Param{p("id", "string", "path", "job id")}},
	{Group: "jobs", Name: "stop", Method: "POST", Path: "/v1/jobs/{id}/stop", Result: "Job", Doc: "Graceful stop: the trainer saves and exits.",
		Params: []Param{p("id", "string", "path", "job id")}},
	{Group: "jobs", Name: "kill", Method: "POST", Path: "/v1/jobs/{id}/kill", Result: "Job", Doc: "Force stop (for a hung trainer).",
		Params: []Param{p("id", "string", "path", "job id")}},
	{Group: "jobs", Name: "saveNow", Method: "POST", Path: "/v1/jobs/{id}/save_now", Result: "Job", Doc: "Save a checkpoint at the next step.",
		Params: []Param{p("id", "string", "path", "job id")}},
	{Group: "jobs", Name: "sampleNow", Method: "POST", Path: "/v1/jobs/{id}/sample_now", Result: "Job", Doc: "Generate samples at the next step.",
		Params: []Param{p("id", "string", "path", "job id")}},
	{Group: "jobs", Name: "attempts", Method: "GET", Path: "/v1/jobs/{id}/attempts", Result: "Items<Attempt>", Doc: "Every launch of the job.",
		Params: []Param{p("id", "string", "path", "job id")}},
	{Group: "jobs", Name: "log", Method: "GET", Path: "/v1/jobs/{id}/log", Result: "LogChunk",
		Doc: "A slice of log.txt by byte offset (negative offset = from the end).",
		Params: []Param{p("id", "string", "path", "job id"), opt("offset", "number", "query", "byte offset; negative counts from the end"),
			opt("limit", "number", "query", "bytes, default 65536, max 1048576")}},
	{Group: "jobs", Name: "loss", Method: "GET", Path: "/v1/jobs/{id}/loss", Result: "LossSeries", Doc: "Logged metric points (loss by default).",
		Params: []Param{p("id", "string", "path", "job id"), opt("key", "string", "query", "metric key, see the keys field"),
			opt("after_step", "number", "query", ""), opt("limit", "number", "query", ""), opt("stride", "number", "query", "")}},
	{Group: "jobs", Name: "checkpoints", Method: "GET", Path: "/v1/jobs/{id}/checkpoints", Result: "Items<Checkpoint>",
		Doc:    "Saved model files, by step (the final step-less file last).",
		Params: []Param{p("id", "string", "path", "job id"), opt("hash", "boolean", "query", "include sha256 (slow on first call)")}},
	{Group: "jobs", Name: "samples", Method: "GET", Path: "/v1/jobs/{id}/samples", Result: "Items<Sample>", Doc: "Generated samples.",
		Params: []Param{p("id", "string", "path", "job id")}},
	{Group: "jobs", Name: "sync", Method: "POST", Path: "/v1/jobs/{id}/sync", Result: "SyncStatus",
		Doc:    "Push the job's resumable state to its sync_remote now (portable jobs).",
		Params: []Param{p("id", "string", "path", "job id")}},
	{Group: "jobs", Name: "syncStatus", Method: "GET", Path: "/v1/jobs/{id}/sync", Result: "SyncStatus", Doc: "Last sync and lease of a portable job.",
		Params: []Param{p("id", "string", "path", "job id")}},

	// queues
	{Group: "queues", Name: "list", Method: "GET", Path: "/v1/queues", Result: "Items<Queue>", Doc: "GPU queues."},
	{Group: "queues", Name: "start", Method: "POST", Path: "/v1/queues/{gpu_ids}/start", Result: "Queue", Doc: "Run a GPU queue.",
		Params: []Param{p("gpu_ids", "string", "path", `e.g. "0"`)}},
	{Group: "queues", Name: "stop", Method: "POST", Path: "/v1/queues/{gpu_ids}/stop", Result: "Queue", Doc: "Stop a GPU queue (stops its running job).",
		Params: []Param{p("gpu_ids", "string", "path", `e.g. "0"`)}},
	{Group: "queues", Name: "reorder", Method: "POST", Path: "/v1/queues/{gpu_ids}/reorder", Result: "Queue", Doc: "Reorder queued jobs on a GPU queue.",
		Params: []Param{p("gpu_ids", "string", "path", `e.g. "0"`), p("job_ids", "string[]", "body", "queued job ids in the desired order")}},

	// datasets
	{Group: "datasets", Name: "list", Method: "GET", Path: "/v1/datasets", Result: "Items<Dataset>", Doc: "Datasets in the datasets folder."},
	{Group: "datasets", Name: "create", Method: "POST", Path: "/v1/datasets", Result: "Dataset", Doc: "Create an empty dataset folder.",
		Params: []Param{p("name", "string", "body", "safe folder name")}},
	{Group: "datasets", Name: "get", Method: "GET", Path: "/v1/datasets/{name}", Result: "DatasetDetail", Doc: "A dataset and a page of its items with captions.",
		Params: []Param{p("name", "string", "path", ""), opt("cursor", "string", "query", ""), opt("limit", "number", "query", "")}},
	{Group: "datasets", Name: "setCaption", Method: "PUT", Path: "/v1/datasets/{name}/captions/{file...}", Result: "DatasetItem",
		Doc:    "Write the caption of one item.",
		Params: []Param{p("name", "string", "path", ""), p("file", "string", "path", "item file name (may contain /)"), p("caption", "string", "body", "")}},
	{Group: "datasets", Name: "deleteFile", Method: "DELETE", Path: "/v1/datasets/{name}/files/{file...}", Result: "null",
		Doc: "Delete one item and its caption.", Params: []Param{p("name", "string", "path", ""), p("file", "string", "path", "")}},
	{Group: "datasets", Name: "putFile", Method: "PUT", Path: "/v1/datasets/{name}/files/{file...}", Result: "DatasetItem", Mode: ModeBase64,
		Doc: "Write one file (image, caption, ...) from base64, replacing it. For files up to 16 MiB; larger ones go by URL (importUrl).",
		Params: []Param{p("name", "string", "path", ""), p("file", "string", "path", "file name in the dataset (may contain /)"),
			p("base64", "string", "body", "file contents, base64")}},
	{Group: "datasets", Name: "uploadFiles", Method: "POST", Path: "/v1/datasets/{name}/files", Result: "UploadResult", Mode: ModeMultipart,
		Doc: "Add several files from base64 (16 MiB each at most). on_conflict says what a taken name does: replace (default), rename (saved as <stem>_2<ext>; the same content is skipped; a .txt in the same call follows its image's new name) or skip. items lists the saved names.",
		Params: []Param{p("name", "string", "path", ""), p("files", "{ name: string; base64: string }[]", "body", ""),
			opt("on_conflict", `"replace" | "rename" | "skip"`, "query", "when a file of that name exists (default replace)")}},
	{Group: "datasets", Name: "uploadArchive", Method: "POST", Path: "/v1/datasets/{name}/archive", Result: "ArchiveResult", Mode: ModeBase64,
		Doc:    "Unpack a zip of images and their captions (.txt beside each image, the same name) given as base64 (16 MiB at most; larger ones by URL with importUrl). One folder the zip wraps everything in is dropped; existing files of the same name are replaced.",
		Params: []Param{p("name", "string", "path", ""), p("base64", "string", "body", "zip contents, base64")}},
	{Group: "datasets", Name: "download", Method: "GET", Path: "/v1/datasets/{name}/archive", Result: "Link", Mode: ModeLink,
		Doc: "A signed URL that downloads the dataset as a zip (photos, captions, control images; no caches) without a token until it expires: the same shape uploadArchive and importUrl take, so another server can import it with datasets.importUrl.",
		Params: []Param{p("name", "string", "path", ""), opt("ttl_s", "number", "query", "link lifetime in seconds (default 3600, max 604800)")}},
	{Group: "datasets", Name: "importUrl", Method: "POST", Path: "/v1/datasets/{name}/import", Result: "DatasetImport",
		Doc: "The server downloads an image/video (or a zip of them) from a URL into the dataset.",
		Params: []Param{p("name", "string", "path", ""), p("url", "string", "body", "http(s) URL of an image or a zip"),
			opt("file", "string", "body", "file name to save a single image as (default from the URL)"),
			opt("caption", "string", "body", "caption to write next to a single image")}},
	{Group: "datasets", Name: "delete", Method: "DELETE", Path: "/v1/datasets/{name}", Result: "null", Doc: "Delete a dataset.",
		Params: []Param{p("name", "string", "path", "")}},
	{Group: "datasets", Name: "checkCaptions", Method: "GET", Path: "/v1/datasets/{name}/captions/check", Result: "CaptionCheck",
		Doc:    "Every caption with what is wrong with it: missing, no_trigger (the trainer prepends the trigger), trigger_case ([Trigger], or Jihan for jihan: not matched exactly), truncated (ends mid-sentence: raise caption.max_new_tokens), hedging, preamble, duplicate. Run before training.",
		Params: []Param{p("name", "string", "path", ""), opt("trigger", "string", "query", "the run's trigger word")}},
	{Group: "datasets", Name: "fixCaptions", Method: "POST", Path: "/v1/datasets/{name}/captions/fix", Result: "CaptionFix",
		Doc: "Bulk-edit captions. Ops run in order on every caption (or only files): ensure_trigger {text?} puts [trigger] (or text) first when no trigger is there, fix_trigger_case, replace {find, with, regex?}, fill_missing {caption}, strip (preambles, extra spaces), prefix {text} / suffix {text} (added once; empty captions untouched). Returns before/after; writes only with apply: true, so call it once to preview.",
		Params: []Param{p("name", "string", "path", ""), p("ops", "CaptionFixOp[]", "body", ""), opt("trigger", "string", "body", "the run's trigger word"),
			opt("files", "string[]", "body", "only these files (e.g. the flagged ones)"), opt("apply", "boolean", "body", "write the changes (default false: preview)")}},
	{Group: "datasets", Name: "caption", Method: "POST", Path: "/v1/datasets/{name}/caption", Result: "Job & { warnings: string[] }",
		Doc: "Caption the dataset's files with one of upstream's captioner models (templates.captioners): creates a job of type caption and queues it. Captions land next to each file as it goes (.txt); files that already have one are skipped unless recaption. Follow it with jobs.get or datasets.get (caption_job). 409 while one is running for the dataset.",
		Params: []Param{p("name", "string", "path", ""), opt("captioner", "string", "body", "name from templates.captioners (default: upstream's default, Qwen3OmniCaptioner)"),
			opt("model", "string", "body", "caption.model_name_or_path, e.g. one of the captioner's model_options"), opt("prompt", "string", "body", "caption.caption_prompt"),
			opt("recaption", "boolean", "body", "replace existing captions (default false)"),
			opt("files", "string[]", "body", "caption only these photos (as datasets.get lists them, e.g. captions.check's flagged ones), replacing their captions; needs machine_id"),
			opt("overrides", "Record<string, unknown>", "body", `dotted paths relative to config.process[0], e.g. {"caption.max_res": 768, "caption.quantize": false}`),
			opt("gpu_ids", "string", "body", "default 0"),
			opt("machine_id", "string", "body", "caption on this ready GPU server (machines.list) instead: the dataset is copied there, captioned, and the captions come back here as they are written (a caption edited here meanwhile is kept). Required on the studio API. Answers 202 with the task; follow datasets.get(name).remote_task")}},
	{Group: "datasets", Name: "send", Method: "POST", Path: "/v1/datasets/{name}/send", Result: "RemoteTask",
		Doc: "Copy the dataset (photos and captions) onto a ready GPU server, to train on it there. Runs in the background (202); follow datasets.get(name).remote_task until state done or failed.",
		Params: []Param{p("name", "string", "path", ""), p("machine_id", "string", "body", "the GPU server (machines.list)"),
			opt("as", "string", "body", "the dataset's name there (default the same)"), opt("replace", "boolean", "body", "replace a dataset of that name there (default: refuse)")}},

	// files
	{Group: "files", Name: "list", Method: "GET", Path: "/v1/files", Result: "FileListing", Doc: "List a folder inside an allowed root.",
		Params: []Param{p("root", "FileRoot", "query", ""), opt("path", "string", "query", "relative folder, default the root")}},
	{Group: "files", Name: "readText", Method: "GET", Path: "/v1/files/content", Result: "string", Mode: ModeTextResponse,
		Doc:    "Read a small text file (max 1 MiB) such as a caption or config.",
		Params: []Param{p("root", "FileRoot", "query", ""), p("path", "string", "query", "")}},
	{Group: "files", Name: "writeText", Method: "PUT", Path: "/v1/files/content", Result: "FileWritten", Mode: ModeTextRequest,
		Doc: "Write a text file atomically.",
		Params: []Param{p("root", "FileRoot", "query", ""), p("path", "string", "query", ""), p("text", "string", "body", "file contents"),
			opt("overwrite", "boolean", "query", "")}},
	{Group: "files", Name: "delete", Method: "DELETE", Path: "/v1/files/content", Result: "null", Doc: "Delete a file.",
		Params: []Param{p("root", "FileRoot", "query", ""), p("path", "string", "query", "")}},
	{Group: "files", Name: "link", Method: "GET", Path: "/v1/files/content", Result: "Link", Mode: ModeLink,
		Doc: "A signed URL that downloads a file (a checkpoint, a sample) without a token until it expires: hand it to a person.",
		Params: []Param{p("root", "FileRoot", "query", ""), p("path", "string", "query", ""),
			opt("download", "boolean", "query", "send as an attachment (browsers save it)"), opt("thumb", "boolean", "query", "the 300 px thumbnail of a media file"),
			opt("ttl_s", "number", "query", "lifetime in seconds (default 3600, max 604800)")}},

	// remotes and uploads
	{Group: "remotes", Name: "list", Method: "GET", Path: "/v1/remotes", Result: "Items<Remote>", Doc: "Upload / sync targets (secrets never returned)."},
	{Group: "remotes", Name: "create", Method: "POST", Path: "/v1/remotes", Result: "Remote", Doc: "Add an R2/S3, Hugging Face or shared-folder remote.",
		Params: []Param{p("name", "string", "body", ""), p("kind", `"s3" | "hf" | "fs"`, "body", ""), p("config", "RemoteConfig", "body", ""),
			opt("credentials", "RemoteCredentials", "body", "write-only")}},
	{Group: "remotes", Name: "delete", Method: "DELETE", Path: "/v1/remotes/{id}", Result: "null", Doc: "Remove a remote.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "remotes", Name: "test", Method: "POST", Path: "/v1/remotes/{id}/test", Result: "{ ok: boolean; detail: string }",
		Doc: "Check a remote is reachable and writable.", Params: []Param{p("id", "string", "path", "")}},
	{Group: "remotes", Name: "credentials", Method: "POST", Path: "/v1/remotes/{id}/credentials/reveal",
		Result: "{ id: string; name: string; kind: string; config: RemoteConfig; credentials: RemoteCredentials }",
		Doc:    "A remote with its stored keys, to copy to another setup. They are secrets: give them only to the person asking, never into logs or files.",
		Params: []Param{p("id", "string", "path", "remote id or name")}},
	{Group: "uploads", Name: "create", Method: "POST", Path: "/v1/uploads", Result: "Upload",
		Doc: "Upload a file ({remote, root, path}, or {remote, file} with a full path such as an inference output's path) or a job checkpoint ({remote, job_id, checkpoint}) in the background. It lands at <root>/<path> on the remote.",
		Params: []Param{p("remote", "string", "body", "remote id or name"), opt("root", "FileRoot", "body", ""), opt("path", "string", "body", ""),
			opt("job_id", "string", "body", ""), opt("checkpoint", "string", "body", "checkpoint file name"), opt("file", "string", "body", "a full path on the server, instead of root and path")}},
	{Group: "uploads", Name: "list", Method: "GET", Path: "/v1/uploads", Result: "Items<Upload>", Doc: "Uploads, newest first.",
		Params: []Param{opt("job_id", "string", "query", ""), opt("state", "UploadState", "query", "")}},
	{Group: "uploads", Name: "get", Method: "GET", Path: "/v1/uploads/{id}", Result: "Upload", Doc: "One upload.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "uploads", Name: "retry", Method: "POST", Path: "/v1/uploads/{id}/retry", Result: "Upload", Doc: "Queue a failed (or done) upload again.",
		Params: []Param{p("id", "string", "path", "")}},

	// settings and keys
	{Group: "settings", Name: "get", Method: "GET", Path: "/v1/settings", Result: "Settings", Doc: "Server settings."},
	{Group: "settings", Name: "update", Method: "PATCH", Path: "/v1/settings", Result: "Settings", Doc: "Change settings (hf_token is write-only).",
		Params: []Param{opt("training_folder", "string", "body", ""), opt("datasets_folder", "string", "body", ""), opt("data_root", "string", "body", ""),
			opt("models_path", "string", "body", ""), opt("hf_token", "string", "body", ""), opt("auto_resume_default", "boolean", "body", ""),
			opt("max_auto_resumes_default", "number", "body", "")}},
	{Group: "captionPrompts", Name: "list", Method: "GET", Path: "/v1/caption-prompts", Result: "Items<CaptionPrompt>", Doc: "Caption prompt templates: the built-in ones, then the user's own. Pass one's text as datasets.caption's prompt; keep [trigger] in it as written."},
	{Group: "captionPrompts", Name: "save", Method: "PUT", Path: "/v1/caption-prompts/{id}", Result: "CaptionPrompt", Doc: "Create or replace one of the user's caption prompt templates (built-in ones can't be changed).",
		Params: []Param{p("id", "string", "path", "lowercase letters, digits and dashes"), p("name", "string", "body", ""), p("text", "string", "body", "")}},
	{Group: "captionPrompts", Name: "delete", Method: "DELETE", Path: "/v1/caption-prompts/{id}", Result: "null", Doc: "Delete one of the user's caption prompt templates.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "vault", Name: "status", Method: "GET", Path: "/v1/vault", Result: "Vault", Doc: "The vault that encrypts this server's secrets (storage keys, provider keys, the Hugging Face token, launch profile variables, GPU server tokens, notification addresses): its state, where its key comes from and how many values it holds. Never returns a value or a key."},
	{Group: "secrets", Name: "list", Method: "GET", Path: "/v1/secrets", Result: "Items<{ name: string }>", Doc: "Your own secret environment variables (WANDB_API_KEY, ...) saved here, by name; values are never returned. Every training and caption job on this server gets them, and a GPU server gets them with machines.launch copy_secrets or machines.send_secrets."},
	{Group: "secrets", Name: "set", Method: "PUT", Path: "/v1/secrets/{name}", Result: "null", Doc: "Save or replace a secret (write-only, kept in the vault). name: capitals, digits and _; names the toolkit, Python, CUDA or the loader read (AITK_*, HF_*, PATH, LD_*, PYTHON*, CUDA_*, ...) are refused.",
		Params: []Param{p("name", "string", "path", ""), p("value", "string", "body", "at most 4096 bytes, one line")}},
	{Group: "secrets", Name: "delete", Method: "DELETE", Path: "/v1/secrets/{name}", Result: "null", Doc: "Remove a saved secret.", Params: []Param{p("name", "string", "path", "")}},
	{Group: "vault", Name: "rotate", Method: "POST", Path: "/v1/vault/rotate", Result: "Vault", Doc: "Rotate the vault's data key: adds a new key and re-encrypts every stored secret with it."},
	{Group: "keys", Name: "list", Method: "GET", Path: "/v1/keys", Result: "Items<ApiKey>", Doc: "Active API keys."},
	{Group: "keys", Name: "create", Method: "POST", Path: "/v1/keys", Result: "ApiKey & { key: string }", Doc: "Create a key; `key` is shown once.",
		Params: []Param{p("name", "string", "body", "")}},
	{Group: "keys", Name: "revoke", Method: "DELETE", Path: "/v1/keys/{id}", Result: "null", Doc: "Revoke a key.",
		Params: []Param{p("id", "string", "path", "")}},

	// training presets (the studio's, synced to this server)
	{Group: "presets", Name: "list", Method: "GET", Path: "/v1/presets", Result: "Items<Preset>",
		Doc:    "The user's training presets from the studio (synced to this server whenever the studio connects): each holds a complete ai-toolkit job config (base) tuned for a kind of run, plus the knobs the studio asks for and its sample prompts and caption prompt per subject. Start a config from one: set config.name, the trigger word and datasets[0].folder_path, then templates.check and jobs.create.",
		Params: []Param{opt("deleted", "boolean", "query", "include deleted ones (tombstones)")}},
	{Group: "presets", Name: "get", Method: "GET", Path: "/v1/presets/{id}", Result: "Preset", Doc: "One training preset.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "presets", Name: "put", Method: "PUT", Path: "/v1/presets/{id}", Result: "{ preset: Preset; problems: string[] }",
		Doc: "Create or replace a training preset; it appears in the studio the next time it syncs. builtIn: true with an existing built-in id stores an edit of it. problems are keys of base the trainer would ignore.",
		Params: []Param{p("id", "string", "path", "letters, digits, '.', '_', '-'"), p("name", "string", "body", ""), p("base", "JobConfig", "body", "the full ai-toolkit job config"),
			opt("description", "string", "body", ""), opt("builtIn", "boolean", "body", ""), opt("defaults", "Record<string, unknown>", "body", "the studio knobs (steps, saveEvery, resolution, optimizer, rank, lokrFactor, sampling, sampleEvery, prompts, ...)"),
			opt("promptSets", "Record<string, string[]>", "body", "sample prompts per subject"), opt("captionTemplates", "Record<string, string>", "body", "caption prompt per subject"),
			opt("notes", "{ title: string; body: string }[]", "body", "")}},
	{Group: "presets", Name: "delete", Method: "DELETE", Path: "/v1/presets/{id}", Result: "null", Doc: "Delete a training preset (the studio drops it at its next sync).",
		Params: []Param{p("id", "string", "path", "")}},

	// templates
	{Group: "templates", Name: "list", Method: "GET", Path: "/v1/templates", Result: "TemplateCatalog",
		Doc: "Model archs (from upstream's UI definitions) and the default job config."},
	{Group: "templates", Name: "render", Method: "POST", Path: "/v1/templates/render", Result: "RenderedTemplate",
		Doc: "Build a job config for an arch like the upstream UI does, then apply dotted-path overrides. Read `warnings`: they include templates.check's problems.",
		Params: []Param{opt("arch", "string", "body", "arch name from templates.list"), opt("name", "string", "body", "job name"),
			opt("datasets", "string[]", "body", "dataset names"),
			opt("overrides", "Record<string, unknown>", "body", `e.g. {"config.process[0].train.steps": 1500}`)}},
	{Group: "templates", Name: "switch", Method: "POST", Path: "/v1/templates/switch", Result: "RenderedTemplate",
		Doc: "Move an existing job config to another arch and/or job type the way upstream's new-job form does (the arch's defaults, sections and dataset controls; a concept slider's slider block in or out), keeping every other setting. The studio's job editor does the same. Read `warnings`.",
		Params: []Param{p("config", "JobConfig", "body", "the config to change"), opt("arch", "string", "body", "arch name from templates.list"),
			opt("job_type", "string", "body", "diffusion_trainer or concept_slider")}},
	{Group: "templates", Name: "fields", Method: "GET", Path: "/v1/templates/fields", Result: "TemplateFields",
		Doc:    "Every key the trainer reads from a process config, per section (process, train, train.ema_config, model, network, save, sample, datasets[], ...), with the Python default and the source's comments; read from this server's ai-toolkit code, so it matches the trainer that runs. Use it to find a setting and the section it belongs in.",
		Params: []Param{opt("section", "string", "query", "only this section and the ones nested in it, e.g. train")}},
	{Group: "templates", Name: "check", Method: "POST", Path: "/v1/templates/check", Result: "ConfigCheck",
		Doc:    "Keys in a job config that the trainer ignores (in the wrong section, or misspelled), each with where it is read or a did-you-mean. Run it on any config you build or edit before jobs.create.",
		Params: []Param{p("config", "JobConfig", "body", "")}},
	{Group: "templates", Name: "examples", Method: "GET", Path: "/v1/templates/examples", Result: "Items<TemplateExample>",
		Doc: "Upstream's example configs (config/examples): one per model family, with arch, model and network type."},
	{Group: "templates", Name: "captioners", Method: "GET", Path: "/v1/templates/captioners", Result: "CaptionCatalog",
		Doc: "Upstream's captioner models (ui/src/helpers/captionOptions.ts): each with its model choices, named caption prompts and the config defaults selecting it sets; plus the default caption job and the select options. Use with datasets.caption."},
	{Group: "templates", Name: "example", Method: "GET", Path: "/v1/templates/examples/{name}", Result: "TemplateExampleConfig",
		Doc:    "One example config, as written (yaml, with its comments) and parsed (config).",
		Params: []Param{p("name", "string", "path", "name from templates.examples")}},

	{Group: "files", Name: "hash", Method: "GET", Path: "/v1/files/hash", Result: "{ sha256: string; size: number; abs_path: string }",
		Doc:    "A file's sha256 (cached by path, size and mtime). files.fetch on another server needs it.",
		Params: []Param{p("root", "string", "query", "datasets | training | data | models"), p("path", "string", "query", "file path under the root")}},
	{Group: "files", Name: "fetch", Method: "POST", Path: "/v1/files/fetch", Result: "FetchTask",
		Doc: "Pull one model file from a URL into this server's models folder, server to server (202, a task: follow it with files.fetchStatus). " +
			"To copy a LoRA from server A to this one: files.hash and links.create {path: \"/v1/files/content?root=...&path=...\", ttl_s: 900} on A, then this on B with the link's url. " +
			"sha256 is required and checked before the file is put in place; an existing file is never overwritten (the same bytes are reused, another file of that name gets <name>-<sha8>); asking for a file already being fetched returns that task. " +
			"Only public addresses are fetched. abs_path in the result is what inference.generate takes as model.loras[].path.",
		Params: []Param{p("url", "string", "body", "http(s) URL of the file (a signed link)"), p("sha256", "string", "body", "the file's sha256"),
			p("path", "string", "body", "where it goes under models, e.g. loras/my_lora.safetensors"), opt("root", "string", "body", "models (the only one)"),
			opt("size", "number", "body", "expected size in bytes, for progress")}},
	{Group: "files", Name: "fetches", Method: "GET", Path: "/v1/files/fetches", Result: "Items<FetchTask>", Doc: "Recent fetches on this server, newest first."},
	{Group: "files", Name: "fetchStatus", Method: "GET", Path: "/v1/files/fetches/{id}", Result: "FetchTask", Doc: "One fetch: state running | done | failed, bytes/total, path, abs_path, reused, error.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "loras", Name: "list", Method: "GET", Path: "/v1/loras", Result: "Items<Lora>",
		Doc:    "The LoRA files on this server: each training run's saves (root training) and the models folder's loras/ (root models). abs_path goes in inference.generate's model.loras[].path; root+path name the file for files.hash and links.create.",
		Params: []Param{opt("hash", "boolean", "query", "include each file's sha256 (hashes new files once; slow the first time)")}},

	// inference (upstream's resident inference engine; start it with jobs.create {type: "inference", config: an InferenceEngine job} + jobs.start)
	{Group: "inference", Name: "status", Method: "GET", Path: "/v1/inference/status", Result: "{ running: boolean; engine: object | null; engines: object[] }",
		Doc:    "Whether an inference engine runs on this server. Start one with jobs.create {name: \"inference_engine_gpu0\", gpu_ids: \"0\", type: \"inference\", config: {job: \"extension\", config: {name, process: [{type: \"InferenceEngine\", device: \"cuda\", engine: {dtype: \"bf16\"}}]}}} then jobs.start; stop it with jobs.stop.",
		Params: []Param{opt("job", "string", "query", "an engine's job id when several run")}},
	{Group: "inference", Name: "health", Method: "GET", Path: "/v1/inference/health", Result: "object", Doc: "The engine's state: busy request, loaded model, VRAM, pooled components.",
		Params: []Param{opt("job", "string", "query", "")}},
	{Group: "inference", Name: "models", Method: "GET", Path: "/v1/inference/models", Result: "object", Doc: "Every model arch the engine can run, with modality and defaults.",
		Params: []Param{opt("job", "string", "query", "")}},
	{Group: "inference", Name: "queue", Method: "GET", Path: "/v1/inference/queue", Result: "object", Doc: "Queued and recent generation requests.",
		Params: []Param{opt("job", "string", "query", "")}},
	{Group: "inference", Name: "generate", Method: "POST", Path: "/v1/inference/generate", Result: "object",
		Doc: "Generate an image, video or audio clip. Pass wait: true for a JSON answer when done ({results: [{path, kind, seed, ...}]}); the files are under the engine's outputs (files.list root training). " +
			"model: {arch, name_or_path, quantize, qtype, quantize_te, qtype_te, low_vram, loras: [{path: abs_path from loras.list, strength}], lora_mode: hook | merge}; sample: {prompt, negative_prompt, width, height, num_inference_steps, guidance_scale, seed (-1 random), num_frames, fps}.",
		Params: []Param{p("model", "object", "body", ""), p("sample", "object", "body", ""), opt("wait", "boolean", "body", "true: answer with JSON when done"), opt("job", "string", "query", "")}},
	{Group: "inference", Name: "cancel", Method: "POST", Path: "/v1/inference/cancel/{request_id}", Result: "object", Doc: "Cancel a queued or running generation.",
		Params: []Param{p("request_id", "string", "path", ""), opt("job", "string", "query", "")}},
	{Group: "inference", Name: "unload", Method: "POST", Path: "/v1/inference/unload", Result: "object", Doc: "Free the loaded model and every pooled component (VRAM).",
		Params: []Param{opt("job", "string", "query", "")}},
	{Group: "inference", Name: "deleteOutputs", Method: "POST", Path: "/v1/inference/outputs/delete", Result: "object", Doc: "Delete generated files.",
		Params: []Param{p("paths", "string[]", "body", "the result paths")}},
	{Group: "inference", Name: "runScript", Method: "POST", Path: "/v1/scripts", Result: "{ ok: boolean; exitCode: number | null; stdout: string; stderr: string; result: unknown; timedOut: boolean; error?: string }",
		Doc: "Run one of the toolkit's ui_scripts/*.py (the job editor's prompt tools, e.g. upsample_ideogram4_caption.py) and wait for it; result is the JSON it printed last.",
		Params: []Param{p("script", "string", "body", "the file name under ui_scripts/, e.g. upsample_ideogram4_caption.py"), opt("args", "string[] | Record<string, unknown>", "body", "its arguments")}},
	{Group: "files", Name: "uploadImages", Method: "POST", Path: "/v1/media/upload", Result: "{ files: string[] }", Mode: ModeMultipart,
		Doc: "Store images for a job's inputs (control images, sample references) under data/images, as the job editor's upload does; files lists their paths on this server.",
		Params: []Param{p("files", "{ name: string; base64: string }[]", "body", "")}},

	// portable jobs
	{Group: "portable", Name: "list", Method: "GET", Path: "/v1/portable/jobs", Result: "Items<PortableJob>",
		Doc:    "Jobs whose resumable state is on a remote (to continue on this server).",
		Params: []Param{p("remote", "string", "query", "remote id or name")}},
	{Group: "portable", Name: "delete", Method: "DELETE", Path: "/v1/portable/jobs/{name}", Result: "PortableDeleted",
		Doc: "Delete a run's copy on a remote to free its storage: its checkpoints, optimizer state and logs, its datasets when no other run there uses them, and blobs nothing references (blobs written in the last hour are kept). Refused (409) while the run is training somewhere, unless force. Local jobs and files are untouched. It can't be undone.",
		Params: []Param{p("name", "string", "path", "the run's name (PortableJob.name)"), p("remote", "string", "query", "remote id or name"),
			opt("force", "boolean", "query", "delete even while its lease is live")}},
	{Group: "portable", Name: "rate", Method: "PUT", Path: "/v1/portable/jobs/{name}/outcome", Result: "{ name: string; outcome: Outcome | null }",
		Doc:    "Rate a run kept on a remote (great, okay or poor, and a note), when its GPU server is gone. On the studio API this is how runs get rated.",
		Params: []Param{p("name", "string", "path", ""), p("remote", "string", "query", "remote id or name"), p("rating", `"great" | "okay" | "poor"`, "body", ""), opt("note", "string", "body", "")}},
	{Group: "portable", Name: "unrate", Method: "DELETE", Path: "/v1/portable/jobs/{name}/outcome", Result: "{ name: string; outcome: null }",
		Doc: "Clear the rating of a run kept on a remote.", Params: []Param{p("name", "string", "path", ""), p("remote", "string", "query", "")}},
	{Group: "portable", Name: "files", Method: "GET", Path: "/v1/portable/jobs/{name}/files", Result: "PortableFiles",
		Doc:    "A run's files on a remote: the finished LoRA first, then the newest checkpoint, samples, optimizer state, logs and config. links says whether portable.file_link works for this remote.",
		Params: []Param{p("name", "string", "path", "the run's name (PortableJob.name)"), p("remote", "string", "query", "remote id or name")}},
	{Group: "portable", Name: "file_link", Method: "GET", Path: "/v1/portable/jobs/{name}/files/link", Result: "PortableFileLink",
		Doc:    "A direct download link for one of a run's files, straight from the bucket (S3-compatible remotes: R2, Hugging Face storage buckets, S3). Anyone with the URL can download the file until expires_at (15 minutes), so hand it only to the person asking.",
		Params: []Param{p("name", "string", "path", "the run's name"), p("remote", "string", "query", "remote id or name"), p("key", "string", "query", "PortableFiles.files[].key")}},
	{Group: "portable", Name: "view", Method: "GET", Path: "/v1/portable/jobs/{name}/view", Result: "PortableRunView",
		Doc:    "A run kept on a remote, read-only, after its GPU server is gone: state, step, config, samples (open one with portable.file_link), rating and chosen checkpoint. has_loss and has_log say whether portable.loss and portable.log have anything.",
		Params: []Param{p("name", "string", "path", "the run's name"), p("remote", "string", "query", "remote id or name")}},
	{Group: "portable", Name: "loss", Method: "GET", Path: "/v1/portable/jobs/{name}/loss", Result: "LossSeries",
		Doc: "The loss a run kept on a remote logged (its synced loss log), like jobs.loss.",
		Params: []Param{p("name", "string", "path", ""), p("remote", "string", "query", ""), opt("key", "string", "query", "metric key, see the keys field"),
			opt("after_step", "number", "query", ""), opt("limit", "number", "query", ""), opt("stride", "number", "query", "")}},
	{Group: "portable", Name: "log", Method: "GET", Path: "/v1/portable/jobs/{name}/log", Result: "LogChunk",
		Doc: "A slice of the log.txt a run kept on a remote synced, by byte offset (negative = from the end), like jobs.log.",
		Params: []Param{p("name", "string", "path", ""), p("remote", "string", "query", ""), opt("offset", "number", "query", ""), opt("limit", "number", "query", "bytes")}},
	{Group: "portable", Name: "delete_files", Method: "POST", Path: "/v1/portable/jobs/{name}/files/delete", Result: "PortableDeletedFiles",
		Doc:    "Delete some of a run's files on a remote (keys from portable.files), to free space: old samples, a checkpoint, the optimizer state. Refused (409) while the run trains, since its next sync would upload them again. resume says whether the run can still be continued (a checkpoint or its final LoRA is left); deleting optimizer.pt only makes a continued run restart its optimizer.",
		Params: []Param{p("name", "string", "path", "the run's name"), p("remote", "string", "query", "remote id or name"), p("keys", "string[]", "body", "PortableFiles.files[].key, one or more")}},
	{Group: "portable", Name: "import", Method: "POST", Path: "/v1/portable/import", Result: "Job",
		Doc: "Import a portable job from a remote and (with start) continue it here.",
		Params: []Param{p("remote", "string", "body", ""), p("name", "string", "body", "job name on the remote"),
			opt("gpu_ids", "string", "body", ""), opt("start", "boolean", "body", ""),
			opt("force", "boolean", "body", "take over a lease another live server holds")}},
	// the LoRA collection, its gallery and stacks, kept on a remote
	{Group: "collection", Name: "list", Method: "GET", Path: "/v1/collection/loras", Result: "Items<CollectionLora>",
		Doc:    "The LoRA collection on a remote, newest first: each LoRA's card (name, description, usage, trigger words, strength, base model), its file (sha256 and a signed url for files.fetch on a GPU server) and its samples (gallery items, cover first).",
		Params: []Param{p("remote", "string", "query", "remote id or name")}},
	{Group: "collection", Name: "get", Method: "GET", Path: "/v1/collection/loras/{id}", Result: "CollectionLora", Doc: "One LoRA of the collection.",
		Params: []Param{p("id", "string", "path", ""), p("remote", "string", "query", "")}},
	{Group: "collection", Name: "add", Method: "POST", Path: "/v1/collection/loras", Result: "CollectionLora",
		Doc:    "Copy a LoRA already on the remote into the collection: a run's LoRA or checkpoint (run + key from portable.files; samples brings run samples along into the gallery), or any .safetensors key (a merge a GPU server uploaded with uploads.create; delete_source removes it after).",
		Params: []Param{p("remote", "string", "body", ""), p("key", "string", "body", "the .safetensors key on the remote"), opt("run", "string", "body", "the run it belongs to"),
			opt("name", "string", "body", "defaults to the file name"), opt("description", "string", "body", ""), opt("usage", "string", "body", "how to use it"),
			opt("trigger_words", "string[]", "body", ""), opt("strength", "number", "body", "suggested strength, default 1"), opt("base_model", "string", "body", ""),
			opt("samples", "{ key: string; prompt: string; negative?: string; seed?: number; width?: number; height?: number; settings?: unknown }[]", "body", "run samples (portable.files kind sample)"),
			opt("from", "string[]", "body", "for a merge: the collection LoRAs it was made of"), opt("delete_source", "boolean", "body", ""), opt("async", "boolean", "query", "return 202 with a background CopyTask")}},
	{Group: "collection", Name: "copies", Method: "GET", Path: "/v1/collection/copies", Result: "Items<object>", Doc: "Active and recently finished background LoRA copy tasks with percentage progress.",
		Params: []Param{opt("remote", "string", "query", "remote id or name")}},
	{Group: "collection", Name: "update", Method: "PATCH", Path: "/v1/collection/loras/{id}", Result: "CollectionLora", Doc: "Rename a LoRA or change its card; only the fields given change.",
		Params: []Param{p("id", "string", "path", ""), p("remote", "string", "query", ""), opt("name", "string", "body", ""), opt("description", "string", "body", ""), opt("usage", "string", "body", ""),
			opt("trigger_words", "string[]", "body", ""), opt("strength", "number", "body", ""), opt("base_model", "string", "body", "")}},
	{Group: "collection", Name: "delete", Method: "DELETE", Path: "/v1/collection/loras/{id}", Result: "void", Doc: "Delete a LoRA and its file. Its samples stay in the gallery.",
		Params: []Param{p("id", "string", "path", ""), p("remote", "string", "query", "")}},
	{Group: "collection", Name: "addSamples", Method: "POST", Path: "/v1/collection/loras/{id}/samples", Result: "CollectionLora", Doc: "Make gallery items samples of a LoRA.",
		Params: []Param{p("id", "string", "path", ""), p("remote", "string", "query", ""), p("ids", "string[]", "body", "gallery item ids")}},
	{Group: "collection", Name: "removeSample", Method: "DELETE", Path: "/v1/collection/loras/{id}/samples/{sid}", Result: "CollectionLora", Doc: "Take a sample off a LoRA; the image stays in the gallery.",
		Params: []Param{p("id", "string", "path", ""), p("sid", "string", "path", "gallery item id"), p("remote", "string", "query", "")}},
	{Group: "collection", Name: "coverSample", Method: "POST", Path: "/v1/collection/loras/{id}/samples/{sid}/cover", Result: "CollectionLora", Doc: "Make a sample the LoRA's cover (first).",
		Params: []Param{p("id", "string", "path", ""), p("sid", "string", "path", ""), p("remote", "string", "query", "")}},
	{Group: "collection", Name: "startUpload", Method: "POST", Path: "/v1/collection/uploads", Result: "CollectionUpload",
		Doc:    "Start uploading a .safetensors LoRA from the browser in chunks (PUT ?offset=), then collection.finishUpload. Agents with the file on a GPU server use uploads.create and collection.add instead.",
		Params: []Param{p("remote", "string", "body", ""), p("name", "string", "body", "file name"), p("size", "number", "body", "bytes")}},
	{Group: "collection", Name: "finishUpload", Method: "POST", Path: "/v1/collection/uploads/{id}/finish", Result: "CollectionLora", Doc: "Put a complete upload in the collection.",
		Params: []Param{p("id", "string", "path", ""), opt("name", "string", "body", ""), opt("description", "string", "body", ""), opt("usage", "string", "body", ""),
			opt("trigger_words", "string[]", "body", ""), opt("strength", "number", "body", ""), opt("base_model", "string", "body", ""),
			opt("merged_from", "string[]", "body", "ids of the collection LoRAs the file was merged from; the card records a merge")}},
	{Group: "collection", Name: "cancelUpload", Method: "DELETE", Path: "/v1/collection/uploads/{id}", Result: "void", Doc: "Drop an unfinished upload.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "collection", Name: "gallery", Method: "GET", Path: "/v1/collection/gallery", Result: "Items<GalleryItem>",
		Doc:    "Every image kept in the gallery, newest first, with how it was made (prompt, seed, size, model, LoRAs, the full settings) and a signed url; lora: only that LoRA's samples.",
		Params: []Param{p("remote", "string", "query", ""), opt("lora", "string", "query", "a collection LoRA id")}},
	{Group: "collection", Name: "addImage", Method: "POST", Path: "/v1/collection/gallery", Result: "GalleryItem",
		Doc:    "Keep an image (or video) in the gallery, with how it was made; lora also makes it that LoRA's sample. 16 MiB of base64 at most.",
		Params: []Param{p("remote", "string", "query", ""), opt("lora", "string", "query", ""), p("data_base64", "string", "body", "the file"), p("ext", "string", "body", ".png, .jpg, .webp, .gif, .mp4 or .webm"),
			opt("item", "Partial<GalleryItem>", "body", "prompt, negative, seed, width, height, steps, guidance, model, loras, settings, from")}},
	{Group: "collection", Name: "addRunSamples", Method: "POST", Path: "/v1/collection/gallery/from-run", Result: "Items<GalleryItem>", Doc: "Copy a run's samples into the gallery (with lora, as its samples).",
		Params: []Param{p("remote", "string", "query", ""), p("run", "string", "body", ""),
			p("samples", "{ key: string; prompt: string; negative?: string; seed?: number; width?: number; height?: number; settings?: unknown }[]", "body", "portable.files kind sample"), opt("lora", "string", "body", "")}},
	{Group: "collection", Name: "updateImage", Method: "PATCH", Path: "/v1/collection/gallery/{id}", Result: "GalleryItem", Doc: "Change a gallery image's prompt or negative prompt.",
		Params: []Param{p("id", "string", "path", ""), p("remote", "string", "query", ""), opt("prompt", "string", "body", ""), opt("negative", "string", "body", "")}},
	{Group: "collection", Name: "deleteImage", Method: "DELETE", Path: "/v1/collection/gallery/{id}", Result: "void", Doc: "Delete an image from the gallery and the LoRAs showing it.",
		Params: []Param{p("id", "string", "path", ""), p("remote", "string", "query", "")}},
	{Group: "collection", Name: "stacks", Method: "GET", Path: "/v1/collection/stacks", Result: "Items<CollectionStack>", Doc: "Saved combinations of collection LoRAs and strengths.",
		Params: []Param{p("remote", "string", "query", "")}},
	{Group: "collection", Name: "createStack", Method: "POST", Path: "/v1/collection/stacks", Result: "CollectionStack", Doc: "Save a combination of collection LoRAs and strengths.",
		Params: []Param{p("remote", "string", "query", ""), p("name", "string", "body", ""), opt("description", "string", "body", ""), p("items", "{ id: string; strength: number }[]", "body", "collection LoRA ids")}},
	{Group: "collection", Name: "updateStack", Method: "PUT", Path: "/v1/collection/stacks/{id}", Result: "CollectionStack", Doc: "Replace a stack.",
		Params: []Param{p("id", "string", "path", ""), p("remote", "string", "query", ""), p("name", "string", "body", ""), opt("description", "string", "body", ""), p("items", "{ id: string; strength: number }[]", "body", "")}},
	{Group: "collection", Name: "deleteStack", Method: "DELETE", Path: "/v1/collection/stacks/{id}", Result: "void", Doc: "Delete a stack (its LoRAs stay).",
		Params: []Param{p("id", "string", "path", ""), p("remote", "string", "query", "")}},
	// events
	{Group: "events", Name: "list", Method: "GET", Path: "/v1/events", Result: "EventPage", Doc: "Events after a cursor (oldest first).",
		Params: []Param{opt("after", "number", "query", "last event id seen"), opt("job_id", "string", "query", ""),
			opt("types", "string[]", "query", "event types to include"), opt("limit", "number", "query", "max 5000"),
			opt("wait_ms", "number", "query", "long poll: when nothing is newer than after, wait up to this long (max 60000) for the next event")}},

	// run bundles
	{Group: "bundles", Name: "download", Method: "GET", Path: "/v1/jobs/{id}/bundle", Result: "Link", Mode: ModeLink,
		Doc: "A signed URL that downloads the job's run bundle (dataset + job folder + manifest zip) without a token until it expires. Hand it to a person, or to another server's bundles.import({ url }).",
		Params: []Param{p("id", "string", "path", "job id"), opt("checkpoints", "BundleCheckpoints", "query", "default latest"),
			opt("optimizer", "boolean", "query", "include optimizer.pt (default true; needed to resume exactly)"),
			opt("samples", "boolean", "query", "default true"), opt("caches", "boolean", "query", "include the datasets' ai-toolkit caches: latents, text embeddings (default true; they make a resume start fast)"),
			opt("ttl_s", "number", "query", "link lifetime in seconds (default 3600, max 604800)")}},
	{Group: "bundles", Name: "push", Method: "POST", Path: "/v1/jobs/{id}/bundle/push", Result: "BundleTask",
		Doc: "Build the job's bundle and upload it to a remote's library (bundles/<bundle>.zip + a .json summary) in the background; follow it with pushStatus or wait.",
		Params: []Param{p("id", "string", "path", "job id"), p("remote", "string", "body", "remote id or name"),
			opt("bundle", "string", "body", "library id (default <job>_step<step>)"), opt("overwrite", "boolean", "body", "replace a library bundle of that id"),
			opt("checkpoints", "BundleCheckpoints", "body", "default latest"), opt("optimizer", "boolean", "body", "default true"),
			opt("samples", "boolean", "body", "default true"), opt("caches", "boolean", "body", "dataset caches, default true")}},
	{Group: "bundles", Name: "list", Method: "GET", Path: "/v1/bundles", Result: "Items<LibraryBundle>",
		Doc:    "The run bundles in a remote's library (\"data presets\"), newest first, with their summaries.",
		Params: []Param{p("remote", "string", "query", "remote id or name")}},
	{Group: "bundles", Name: "libraryDownload", Method: "GET", Path: "/v1/bundles/content", Result: "Link", Mode: ModeLink,
		Doc: "A signed URL that downloads a library bundle's zip without a token until it expires. Hand it to a person, or to another server's bundles.import({ url }) (bundles.import({ remote, key }) is faster when that server has the remote).",
		Params: []Param{p("id", "string", "query", "library id"), p("remote", "string", "query", "remote id or name"),
			opt("ttl_s", "number", "query", "link lifetime in seconds (default 3600, max 604800)")}},
	{Group: "bundles", Name: "delete", Method: "DELETE", Path: "/v1/bundles/{id}", Result: "null", Doc: "Delete a bundle (and its summary) from a remote's library.",
		Params: []Param{p("id", "string", "path", "library id"), p("remote", "string", "query", "")}},
	{Group: "bundles", Name: "import", Method: "POST", Path: "/v1/bundles/imports", Result: "BundleTask",
		Doc: "Import a run bundle (or a legacy data/ + output/<name>/ zip) in the background: restores the dataset and job folder, creates the job with this server's paths, and with start continues training from the latest checkpoint. Give one source: url, remote + key (a library item's key), or upload_id. Name and dataset conflicts fail the task with conflict / dataset_exists; retry with name / dataset and the task's upload_id (no new download).",
		Params: []Param{opt("url", "string", "body", "http(s) URL of the zip (e.g. another server's bundles.download link)"),
			opt("remote", "string", "body", ""), opt("key", "string", "body", "object key in the remote, e.g. bundles/x.zip"),
			opt("upload_id", "string", "body", "a complete upload (createUpload/uploadChunk, or a failed import's upload_id)"),
			opt("name", "string", "body", "job name (default the bundle's); checkpoints are renamed to match"),
			opt("dataset", "string", "body", "dataset name (default the bundle's, else the job name)"),
			opt("gpu_ids", "string", "body", `default "0"`), opt("policy", "JobPolicy", "body", ""),
			opt("start", "boolean", "body", "queue the job right after import (resumes from its latest checkpoint)")}},
	{Group: "bundles", Name: "imports", Method: "GET", Path: "/v1/bundles/imports", Result: "Items<BundleTask>", Doc: "Bundle imports, newest first.",
		Params: []Param{opt("job_id", "string", "query", "")}},
	{Group: "bundles", Name: "importStatus", Method: "GET", Path: "/v1/bundles/imports/{id}", Result: "BundleTask", Doc: "One import (state, phase, bytes_done/bytes, job_id, error).",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "bundles", Name: "pushes", Method: "GET", Path: "/v1/bundles/pushes", Result: "Items<BundleTask>", Doc: "Bundle pushes, newest first.",
		Params: []Param{opt("job_id", "string", "query", "")}},
	{Group: "bundles", Name: "pushStatus", Method: "GET", Path: "/v1/bundles/pushes/{id}", Result: "BundleTask", Doc: "One push.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "bundles", Name: "createUpload", Method: "POST", Path: "/v1/bundles/uploads", Result: "BundleUpload",
		Doc:    "Open a chunked upload session for a bundle of size bytes (then uploadChunk, then import({ upload_id })).",
		Params: []Param{p("size", "number", "body", "total bytes"), opt("filename", "string", "body", "")}},
	{Group: "bundles", Name: "uploads", Method: "GET", Path: "/v1/bundles/uploads", Result: "Items<BundleUpload>", Doc: "Open upload sessions (they expire a day after their last chunk)."},
	{Group: "bundles", Name: "getUpload", Method: "GET", Path: "/v1/bundles/uploads/{id}", Result: "BundleUpload", Doc: "One upload session: bytes received so far.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "bundles", Name: "uploadChunk", Method: "PUT", Path: "/v1/bundles/uploads/{id}", Result: "BundleUpload", Mode: ModeBase64,
		Doc: "Write a chunk (base64, 16 MiB at most) at offset; re-sending a chunk is harmless.",
		Params: []Param{p("id", "string", "path", ""), p("offset", "number", "query", "byte offset, at most the bytes received"),
			p("base64", "string", "body", "chunk contents, base64")}},
	{Group: "bundles", Name: "deleteUpload", Method: "DELETE", Path: "/v1/bundles/uploads/{id}", Result: "null", Doc: "Cancel an upload session.",
		Params: []Param{p("id", "string", "path", "")}},

	// signed links
	{Group: "links", Name: "create", Method: "POST", Path: "/v1/links", Result: "Link",
		Doc:    "Sign a download path (GET /v1/files/content?..., /v1/jobs/{id}/bundle?..., /api/img|files/...): the URL works without a token until expires_at.",
		Params: []Param{p("path", "string", "body", "server path with its query"), opt("ttl_s", "number", "body", "seconds (default 3600, max 604800)")}},
	// when done (unattended runs)
	{Group: "lifecycle", Name: "get", Method: "GET", Path: "/v1/lifecycle", Result: "Lifecycle",
		Doc: "What happens to this server when the work is done: mode (keep/stop/destroy), state, countdown deadline, reason, provider, and the results check. Also the other triggers: a time limit (limit_h, limit_at), idle (idle_min, idle_since) and stalled runs (stall_min); cause says which one armed the countdown and action what it will do."},
	{Group: "lifecycle", Name: "update", Method: "PATCH", Path: "/v1/lifecycle", Result: "Lifecycle",
		Doc: "Change when done at runtime (persisted). A change restarts the decision: a countdown starts over with the new delay.",
		Params: []Param{opt("mode", "LifecycleMode", "body", ""), opt("on", `"completed" | "any"`, "body", "any also triggers on a failed last job"),
			opt("delay_s", "number", "body", "countdown length in seconds"), opt("dry_run", "boolean", "body", "log and emit events instead of calling the provider"),
			opt("limit_h", "number", "body", "time limit in hours from now (0: off); acts whatever runs, warned 10 min ahead; a destroy becomes a stop while a run is going or results are only here"),
			opt("limit_action", `"stop" | "destroy"`, "body", ""),
			opt("idle_min", "number", "body", "act after this many minutes with no run, no transfer, no new Generate engine output and every GPU under idle_gpu_pct (0: off)"),
			opt("idle_action", `"stop" | "destroy"`, "body", ""), opt("idle_gpu_pct", "number", "body", "default 5"),
			opt("stall_min", "number", "body", "report a run with no new step and no log output for this many minutes (0: off)"),
			opt("stall_stop", "boolean", "body", "also stop the stalled run")}},
	{Group: "lifecycle", Name: "cancel", Method: "POST", Path: "/v1/lifecycle/cancel", Result: "Lifecycle",
		Doc: "Cancel the countdown: the server stays up until another job runs and ends (409 when nothing is pending)."},
	{Group: "lifecycle", Name: "extend", Method: "POST", Path: "/v1/lifecycle/extend", Result: "Lifecycle", Doc: "Push the countdown deadline out (409 without a countdown).",
		Params: []Param{p("minutes", "number", "body", "")}},
	{Group: "lifecycle", Name: "now", Method: "POST", Path: "/v1/lifecycle/now", Result: "Lifecycle",
		Doc: "Skip the countdown: verify every finished job's results are on a remote, then stop/destroy. Refused (409) while a job is queued or running; never destroys unsaved results (state held)."},

	// notifications
	{Group: "notify", Name: "get", Method: "GET", Path: "/v1/notify", Result: "NotifyConfig", Doc: "Notification sinks (URLs never returned), event filter and link bases."},
	{Group: "notify", Name: "update", Method: "PATCH", Path: "/v1/notify", Result: "NotifyConfig", Doc: "Change the event filter, public/studio URLs or the sample interval.",
		Params: []Param{opt("events", "NotifyKind[] | null", "body", "kinds to send; null sends every kind"), opt("public_url", "string", "body", "this server's public URL (links)"),
			opt("studio_url", "string", "body", "studio base for tap-through links"), opt("sample_every_s", "number", "body", "min seconds between sample notifications per job")}},
	{Group: "notify", Name: "addSink", Method: "POST", Path: "/v1/notify/sinks", Result: "NotifySink",
		Doc:    "Add a sink: https://ntfy.sh/<topic> (ntfy+https://host/topic self-hosted), a Discord webhook URL, telegram://<bot token>@<chat id>, pushover://<api token>@<user key>[/<device>], or any https URL (JSON webhook). Write-only.",
		Params: []Param{p("url", "string", "body", "")}},
	{Group: "notify", Name: "deleteSink", Method: "DELETE", Path: "/v1/notify/sinks/{id}", Result: "null", Doc: "Remove a sink.",
		Params: []Param{p("id", "string", "path", "")}},
	{Group: "notify", Name: "test", Method: "POST", Path: "/v1/notify/test", Result: "Items<NotifyResult>", Doc: "Send a test notification now and report what each sink answered.",
		Params: []Param{opt("sink", "string", "body", "one sink id (default all)"), opt("message", "string", "body", "")}},
}

// Feature files (ops_<feature>.go) append to Ops and register their TS types
// and JS helpers from init(), so features never edit this file.
var (
	extraTypes []string                // TS blocks written after typesTS, in registration order
	helpers    = map[string][]string{} // group -> TS member lines written inside that group's block
)

// RegisterTypes adds a TypeScript block (type aliases / interfaces, no `export`) to the declaration.
func RegisterTypes(ts string) { extraTypes = append(extraTypes, ts) }

// RegisterHelper adds TS member lines (e.g. a wait() helper) to a group's block.
func RegisterHelper(group, ts string) { helpers[group] = append(helpers[group], ts) }

// pathParams returns the op's path params in order.
func (o Op) pathParams() []Param {
	var out []Param
	for _, p := range o.Params {
		if p.In == "path" {
			out = append(out, p)
		}
	}
	return out
}

func (o Op) restParams() []Param {
	var out []Param
	for _, p := range o.Params {
		if p.In != "path" {
			out = append(out, p)
		}
	}
	return out
}

func (o Op) signature() string {
	var args []string
	for _, p := range o.pathParams() {
		args = append(args, p.Name+": string")
	}
	if rest := o.restParams(); len(rest) > 0 {
		required := false
		fields := make([]string, 0, len(rest))
		for _, p := range rest {
			q := ""
			if p.Optional {
				q = "?"
			} else {
				required = true
			}
			field := p.Name + q + ": " + p.Type
			if p.Doc != "" {
				field = "/** " + p.Doc + " */ " + field
			}
			fields = append(fields, field)
		}
		q := "?"
		if required {
			q = ""
		}
		args = append(args, "params"+q+": { "+strings.Join(fields, "; ")+" }")
	}
	return fmt.Sprintf("%s(%s): Promise<%s>;", o.Name, strings.Join(args, ", "), o.Result)
}

// Declaration renders the TypeScript declaration of `aitk`. With search, only
// operations whose group, name, path or doc contain it are listed (types are
// always included).
func Declaration(search string) string {
	search = strings.ToLower(strings.TrimSpace(search))
	groups := map[string][]Op{}
	var order []string
	for _, o := range Ops {
		if search != "" {
			hay := strings.ToLower(o.Group + " " + o.Name + " " + o.Path + " " + o.Doc)
			if !strings.Contains(hay, search) && !strings.Contains(strings.ToLower(o.Group+"."+o.Name), search) {
				continue
			}
		}
		if _, ok := groups[o.Group]; !ok {
			order = append(order, o.Group)
		}
		groups[o.Group] = append(groups[o.Group], o)
	}
	var b strings.Builder
	b.WriteString(typesTS)
	for _, t := range extraTypes {
		b.WriteString("\n")
		b.WriteString(t)
	}
	b.WriteString("\ndeclare const aitk: {\n")
	for _, g := range order {
		fmt.Fprintf(&b, "  %s: {\n", g)
		for _, o := range groups[g] {
			fmt.Fprintf(&b, "    /** %s (%s %s) */\n    %s\n", o.Doc, o.Method, o.Path, o.signature())
		}
		if g == "jobs" {
			b.WriteString(waitTS)
		}
		if g == "bundles" {
			b.WriteString(bundleWaitTS)
		}
		for _, h := range helpers[g] {
			b.WriteString(h)
		}
		b.WriteString("  };\n")
	}
	b.WriteString("};\n")
	b.WriteString(globalsTS)
	return b.String()
}

// OpNames lists group.name for every op, sorted.
func OpNames() []string {
	out := make([]string, 0, len(Ops))
	for _, o := range Ops {
		out = append(out, o.Group+"."+o.Name)
	}
	sort.Strings(out)
	return out
}

const waitTS = `    /** Poll jobs.get until the job reaches one of the states (default: completed, failed, stopped, interrupted). Counts toward the call limit. */
    wait(id: string, options?: { until?: JobState[]; timeout_ms?: number; poll_ms?: number }): Promise<Job>;
`

const bundleWaitTS = `    /** Poll importStatus / pushStatus until the task is done or failed (failed resolves too: read error). Counts toward the call limit. */
    wait(id: string, options?: { timeout_ms?: number; poll_ms?: number }): Promise<BundleTask>;
`

const globalsTS = `
/** Wait without blocking the server (counts toward the run's time limit). */
declare function sleep(ms: number): Promise<void>;
/** A deep copy through JSON (plain data such as job configs). */
declare function structuredClone<T>(value: T): T;
/** Captured and returned as logs (1 MiB cap). */
declare const console: { log(...a: unknown[]): void; info(...a: unknown[]): void; warn(...a: unknown[]): void; error(...a: unknown[]): void };
/** Thrown by aitk calls that fail: code is the /v1 error code (not_found, conflict, ...), status the HTTP status. */
declare class AitkError extends Error { code: string; status: number; }
`

const typesTS = `type Items<T> = { items: T[]; next_cursor?: string | null };
type JobState = "draft" | "queued" | "starting" | "running" | "stopping" | "stopped" | "completed" | "failed" | "interrupted";
type JobConfig = { job: string; config: { name: string; process: Record<string, any>[] }; meta?: Record<string, any> };
type JobPolicy = { auto_resume?: boolean | null; max_auto_resumes?: number | null; auto_upload_remote?: string | null; sync_remote?: string | null; /** older checkpoints the sync remote keeps besides the newest; -1 keeps all (pick the best step later) */ keep_checkpoints?: number | null; /** keep optimizer.pt on the sync remote after the run completes, to extend it later (default false: a finished LoRA doesn't need it) */ keep_optimizer?: boolean | null };
type Attempt = { n: number; started_at: string; ended_at: string | null; end_state: string | null; end_reason: string | null; start_step: number; end_step: number | null; auto: boolean; pid: number | null };
type Checkpoint = { name: string; path: string; step: number | null; size: number; modified: string; sha256?: string };
type Sample = { name: string; path: string; step: number | null; index: number | null; modified: string; prompt?: string; seed?: number };
type Chosen = { step: number | null; file: string; strength?: number; note?: string; at: number };
type Job = {
  id: string; name: string; type: string; ref: string | null; gpu_ids: string;
  state: JobState; status: string; info: string; step: number; total_steps: number | null; speed: string;
  queue_position: number; pid: number | null; created_at: string; updated_at: string;
  config: JobConfig; policy: JobPolicy; attempts: number; last_attempt: Attempt | null; latest_checkpoint: Checkpoint | null; chosen: Chosen | null; outcome: Outcome | null;
};
type LogChunk = { offset: number; next_offset: number; size: number; text: string };
type LossSeries = { keys: string[]; key: string; points: { step: number; value: number; wall_time: number }[] };
type Queue = { gpu_ids: string; running: boolean; current_job_id: string | null; queued: number };
type Dataset = { name: string; path: string; images: number; captions: number; size: number; modified: string };
type DatasetItem = { file: string; caption: string | null; size: number; width?: number; height?: number };
type DatasetDetail = Dataset & { items: DatasetItem[]; next_cursor: string | null; caption_job: Job | null; photo_job: Job | null; remote_task: RemoteTask | null };
type RemoteTask = { kind: "send" | "caption" | "faces"; machine_id: string; machine: string; remote: string; state: "copying" | "captioning" | "checking" | "done" | "failed"; done: number; total: number; captioned: number; kept: number; detail: string; error: string; started_at: string; updated_at: string; captioner?: string };
type FetchTask = { id: string; state: "running" | "done" | "failed"; source: string; root: string; path: string; abs_path: string; sha256: string; bytes: number; total: number; reused: boolean; error: string; started_at: string; ended_at: string | null };
type Lora = { name: string; root: "training" | "models"; path: string; abs_path: string; run: string; size: number; modified: string; sha256?: string };
type CaptionOption = { value: unknown; label: string };
type Preflight = { ok: boolean; checks: { level: "block" | "warn" | "info"; message: string; fix?: string }[] };
type Preset = { id: string; name: string; description?: string; builtIn?: boolean; edited?: boolean; base: JobConfig; defaults?: Record<string, unknown>; promptSets?: Record<string, string[]>; captionTemplates?: Record<string, string>; notes?: { title: string; body: string }[]; updated_at: number; deleted?: boolean };
type CaptionFlag = "missing" | "no_trigger" | "trigger_case" | "truncated" | "hedging" | "preamble" | "duplicate";
type CaptionCheck = { items: { file: string; caption: string | null; flags: CaptionFlag[] }[]; total: number; flagged: number; counts: Partial<Record<CaptionFlag, number>>; trigger: string };
type CaptionFixOp = { op: "ensure_trigger" | "fix_trigger_case" | "replace" | "fill_missing" | "strip" | "prefix" | "suffix"; text?: string; find?: string; with?: string; regex?: boolean; caption?: string };
type CaptionFix = { changes: { file: string; before: string | null; after: string }[]; applied: boolean };
type Captioner = { name: string; label: string; group: string; defaults: Record<string, unknown>; model_options: CaptionOption[]; model2_options: CaptionOption[]; caption_prompts: Record<string, string>; additional_sections: string[]; supports_loras: boolean; cloud_loras: unknown[]; no_compile: boolean; min_new_tokens: number | null; multi_line_prompts: boolean; python_accepted: boolean };
type CaptionCatalog = { captioners: Captioner[]; default_config: JobConfig; options: Record<string, CaptionOption[]> };
type FileRoot = "datasets" | "training" | "data" | "models";
type FileListing = { root: FileRoot; path: string; items: { name: string; type: "file" | "dir"; size: number; modified: string }[] };
type FileWritten = { root: FileRoot; path: string; size: number; sha256: string };
type RemoteConfig =
  | { endpoint: string; bucket: string; region?: string; prefix?: string; path_style?: boolean }
  | { repo_id: string; repo_type?: "model" | "dataset"; private?: boolean; path_in_repo?: string; revision?: string }
  | { path: string };
type RemoteCredentials = { access_key_id: string; secret_access_key: string } | { token: string };
type Remote = { id: string; name: string; kind: "s3" | "hf" | "fs"; config: RemoteConfig; created_at: string; /** set by the environment (AITK_S3_*, AITK_REMOTES): every start writes it again, so change it there */ from_env: boolean };
type UploadState = "queued" | "running" | "done" | "failed";
type Upload = { id: string; remote_id: string; job_id: string | null; root: string; path: string; url: string | null; state: UploadState; bytes: number; bytes_done: number; sha256: string | null; error: string | null; created_at: string; updated_at: string };
type Lease = { node_id: string; node_label: string; heartbeat_at: string; expires_at: string } | null;
type SyncStatus = { remote: string | null; last_sync_at: string | null; last_error: string | null; lease: Lease };
type PortableDeleted = { name: string; objects: number; bytes: number; /** datasets removed because no other run on the remote used them */ datasets: string[] };
type PortableFile = { name: string; key: string; size: number; step: number | null; kind: "lora" | "checkpoint" | "optimizer" | "sample" | "log" | "config" | "other"; /** an older checkpoint continuing the run does not use */ older?: boolean; /** full hash, for files.fetch on a GPU server (not on older checkpoints) */ sha256?: string };
type PortableFiles = { name: string; step: number; state: string; files: PortableFile[]; /** the remote hands out direct download links (portable.file_link) */ links: boolean };
type PortableRunView = { name: string; state: string; step: number; total_steps: number | null; config: JobConfig; datasets: string[]; updated_at: string; training: boolean; training_on: string; samples: { key: string; name: string; size: number; step: number | null; index: number | null; /** straight from the bucket for 6 hours */ url?: string }[]; chosen: Chosen | null; outcome: Outcome | null; links: boolean; has_loss: boolean; has_log: boolean };
type PortableFileLink = { url: string; filename: string; size: number; expires_at: string };
type PortableDeletedFiles = { name: string; deleted: string[]; bytes: number; resume: boolean };
type GalleryItem = { id: string; key: string; size: number; kind: "image" | "video"; prompt: string; negative?: string; seed?: number; width?: number; height?: number; steps?: number; guidance?: number; /** base model */ model?: string; loras?: { id?: string; name: string; strength: number }[]; /** the whole generation request, to make it again */ settings?: unknown; from: "generate" | "run" | "upload"; run?: string; step?: number; /** collection LoRAs showing it as a sample */ lora_ids: string[]; created_at: string; /** signed, 6 hours */ url?: string };
type CollectionLora = { id: string; name: string; description: string; usage: string; trigger_words: string[]; strength: number; base_model: string; file: { key: string; size: number; sha256: string; /** signed, 6 hours: files.fetch it onto a GPU server as loras/<name>.safetensors */ url?: string }; source: { kind: "run" | "upload" | "merge" | "key"; run?: string; step?: number; key?: string; from?: string[] }; samples: GalleryItem[]; created_at: string; updated_at: string };
type CollectionStack = { id: string; name: string; description: string; items: { id: string; strength: number }[]; created_at: string; updated_at: string };
type CollectionUpload = { id: string; remote: string; name: string; size: number; offset: number; started_at: string };
type PortableJob = { name: string; step: number; state: string; lease: Lease; updated_at: string; datasets: string[]; chosen: Chosen | null; outcome: Outcome | null; dataset_files: number };
type Outcome = { rating: "great" | "okay" | "poor"; note?: string; at: number };
/** The vault: state open (encrypting), sealed (its key is missing or wrong: secrets can't be read) or off (a GPU server). key_source env is AITK_VAULT_KEY, kept outside the data; file is key_file, beside the data. */
type CaptionPrompt = { id: string; name: string; text: string; built_in: boolean };
type Vault = { state: 'open' | 'sealed' | 'off'; key_source?: 'env' | 'file'; key_file?: string; active_term?: number; terms?: number; rotated_at?: string; problem?: string; encrypted: { kind: string; label: string; n: number }[]; unencrypted: number };
type Settings = { training_folder: string; datasets_folder: string; data_root: string; models_path: string; hf_token_set: boolean; auto_resume_default: boolean; max_auto_resumes_default: number; /** the remote new jobs sync to, and GPU servers launched here copy when the launch names none */ sync_remote_default: string | null };
type ApiKey = { id: string; name: string; prefix: string; created_at: string; last_used_at: string | null };
type TemplateArch = { name: string; label: string; group: string; source: string; defaults: Record<string, [unknown, unknown]>; disable_sections: string[]; additional_sections: string[]; controls: unknown[]; is_video_model: boolean; python_arch: string; python_accepted: boolean };
type TemplateCatalog = { archs: TemplateArch[]; default_config: JobConfig; errors: string[] };
type RenderedTemplate = { config: JobConfig; warnings: string[] };
type TemplateField = { key: string; default: string; type?: string; doc?: string };
type TemplateSection = { path: string; class: string; fields: TemplateField[] };
type TemplateFields = { sections: TemplateSection[]; errors: string[] };
type ConfigProblem = { path: string; message: string; fix?: string };
type ConfigCheck = { problems: ConfigProblem[]; errors: string[] };
type TemplateExample = { name: string; file: string; arch?: string; model?: string; network?: string; error?: string };
type TemplateExampleConfig = TemplateExample & { yaml: string; config: JobConfig | null };
type AitkEvent = { id: number; type: string; job_id: string | null; at: string; data: any };
type EventPage = { items: AitkEvent[]; next_cursor: string | null };
type Link = { url: string; path: string; expires_at: string };
type ArchiveResult = { added: number; skipped: string[] };
type DatasetImport = { added: number; files: string[]; skipped: string[] };
type BundleCheckpoints = "all" | "latest" | "none";
type BundleTask = {
  id: string; kind: "import" | "push"; state: "queued" | "running" | "done" | "failed";
  phase: "" | "downloading" | "reading" | "restoring" | "building" | "uploading"; bytes: number; bytes_done: number;
  job_id: string | null; job_name: string | null; dataset: string | null; source: "url" | "remote" | "upload" | "local"; ref: string | null; remote: string | null; key: string | null;
  url: string | null; upload_id: string | null; skipped: string[]; warnings: string[];
  error: { code: string; message: string } | null; created_at: string; updated_at: string;
};
type BundleUpload = { id: string; filename: string; size: number; received: number; complete: boolean; chunk_size: number; created_at: string; updated_at: string; expires_at: string };
type BundleSummary = { format: number; name: string; step: number; total_steps: number | null; size: number; sha256?: string; created_at: string; images: number; datasets: string[]; base_model?: string; arch?: string; checkpoints: string[]; optimizer: boolean; server_version: string };
type LibraryBundle = { id: string; key: string; size: number; modified: string; summary: BundleSummary | null };
type LifecycleMode = "keep" | "stop" | "destroy";
type Lifecycle = {
  mode: LifecycleMode; on: "completed" | "any"; delay_s: number; dry_run: boolean;
  state: "off" | "waiting" | "countdown" | "verifying" | "acting" | "held" | "cancelled" | "done" | "failed";
  deadline: string | null; reason: string; provider: "runpod" | "vast" | "quickpod" | "command" | "exit";
  job_id: string | null; job_name: string | null;
  cause: "" | "done" | "limit" | "idle" | "now"; action: "" | "stop" | "destroy";
  limit_h: number; limit_action: "stop" | "destroy"; limit_at: string | null;
  idle_min: number; idle_action: "stop" | "destroy"; idle_gpu_pct: number; idle_since: string | null;
  stall_min: number; stall_stop: boolean;
  results: { job_id: string; job_name: string; safe: boolean; via: string; detail: string }[]; updated_at: string;
};
type NotifyKind = "started" | "resumed" | "sample" | "checkpoint" | "completed" | "failed" | "interrupted" | "lease_lost" | "sync_failed" | "lifecycle" | "stalled";
type NotifySink = { id: string; kind: "ntfy" | "discord" | "telegram" | "pushover" | "webhook"; target: string; source: "env" | "api"; created_at: string };
type NotifyConfig = { sinks: NotifySink[]; events: NotifyKind[] | null; kinds: NotifyKind[]; public_url: string; studio_url: string; sample_every_s: number };
type NotifyResult = { sink: string; kind: string; target: string; ok: boolean; detail: string };
type Health = { ok: boolean; version: string; upstream_version: string; started_at: string; mode: "server" | "studio" | "worker" | "studio-api" };
type SystemInfo = { gpus: any[]; cpu: any; disks: { path: string; free: number; total: number }[]; toolkit_root: string };
`
