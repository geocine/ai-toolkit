package codemode

// Photo checks (handlers/v1/photos*.go, docs/headless.md "Photo checks"),
// the face check (checkFaces) among them. The types are PhotoTypesTS
// (photo_types.go); UploadResult there is also the result of
// datasets.uploadFiles.

func init() {
	RegisterTypes(PhotoTypesTS)
	Ops = append(Ops, photoOps...)
}

const photoResolutionTS = "number | number[]"

var photoOps = []Op{
	{Group: "photos", Name: "assess", Method: "POST", Path: "/v1/photos/assess", Result: "PhotoReview",
		Doc: "Judge photo metrics measured elsewhere (the studio measures in the browser before upload) with the same rules as checkPhotos. With dataset, stored photos join the duplicate check and the readiness (usable, grade, grade_line, coverage, findings, hints) is the dataset's once these photos are added; items and counts stay the posted photos'. items: [] returns the formats the server can convert.",
		Params: []Param{p("items", "PhotoMetrics[]", "body", "at most 2000"), opt("kind", "PhotoKind", "body", "default person"),
			opt("resolution", photoResolutionTS, "body", "the run's resolution(s), default 1024"), opt("dataset", "string", "body", "a dataset whose stored photos join the duplicate check"),
			opt("pick", "number", "body", "also pick the best n"), opt("decisions", "Record<string, PhotoDecision>", "body", "by file"),
			opt("captions", "Record<string, string>", "body", "caption text by image file")}},
	{Group: "datasets", Name: "checkPhotos", Method: "GET", Path: "/v1/datasets/{name}/photos/check", Result: "PhotoReview",
		Doc: "Every photo with what is wrong with it for training: duplicate, similar, burst, tiny, small (trains below the run's resolution; the trainer never upscales), blurry, dark, bright, screenshot, format traps (unsupported, gray16, transparent, same_stem), caption mentions; after checkFaces also no_face, others, small_face, not_them, identity_check, watermark. Plus duplicate groups, dataset findings (each may carry a ready-to-send fixPhotos op), an A-F grade, coverage and what to add. pending > 0 means analysis is still running: call again. Use before training; fixPhotos acts on it; aitk_view lets you look at a photo yourself.",
		Params: []Param{p("name", "string", "path", ""), opt("kind", "PhotoKind", "query", "default: the stored kind, then person"),
			opt("resolution", photoResolutionTS, "query", "the run's resolution(s), e.g. [512, 768, 1024]; default 1024"),
			opt("pick", "number", "query", "also pick the best n (pick in the review)"), opt("wait_ms", "number", "query", "wait for analysis up to this long (default 3000, max 20000)")}},
	{Group: "datasets", Name: "fixPhotos", Method: "POST", Path: "/v1/datasets/{name}/photos/fix", Result: "PhotoFix",
		Doc: "Ops run in order: set_aside {files} / restore {files | all} (moved to .set_aside/, never deleted), set_aside_flagged {flags?} (default duplicate, tiny, unreadable), keep_best {n?} (the best n for quality and variety; the rest set aside), bake_orientation, convert (bmp/gif/tiff/heic when supported/gray16/transparent/cmyk/huge to JPEG or PNG; both keep the original in .set_aside/ as a backup listed in review.originals, which restore all leaves and restore {files: [it]} puts back in place of the photo made from it), rename_same_stem, rename {name, order?} (every photo in the dataset, not the left-out ones, becomes <name>_001.<ext>, _002, … ordered by when it was taken (order time, the default; photos without a date last, by name) or by its current name (order name), with its caption and thumbs; a face crop becomes <its photo>__face; decisions, the reference and the face check follow, being kept by content), face_crops {max?}, remove_face_crops, crop {crops: [{file, x, y, w, h, width?, height?}]} (a window in fractions 0..1 of the upright photo, scaled to width x height; one side 0 keeps the aspect, both 0 the cropped size; the original is kept in .set_aside/ like a convert). Preview unless apply: true; 409 while a training or caption job uses the dataset.",
		Params: []Param{p("name", "string", "path", ""), p("ops", "PhotoFixOp[]", "body", ""), opt("files", "string[]", "body", "only these files"),
			opt("apply", "boolean", "body", "write the changes (default false: preview)"), opt("kind", "PhotoKind", "body", "for the review returned"),
			opt("resolution", photoResolutionTS, "body", "the run's resolution(s), for keep_best and the review")}},
	{Group: "datasets", Name: "photoSettings", Method: "PUT", Path: "/v1/datasets/{name}/photos/settings", Result: "PhotoReview",
		Doc: "Subject kind (person, style, object), the reference photo (\"this is them\", by file; null clears) and per-photo decisions by file: keep (keep anyway) or intended (no_face, sunglasses, black and white are on purpose); null clears. Returns the new review.",
		Params: []Param{p("name", "string", "path", ""), opt("kind", "PhotoKind", "body", ""), opt("reference", "string | null", "body", "file of a photo of the subject"),
			opt("decisions", "Record<string, PhotoDecision | null>", "body", "by file")}},
	{Group: "datasets", Name: "forgetPhotos", Method: "DELETE", Path: "/v1/datasets/{name}/photos/analysis", Result: "null",
		Doc:    "Forget this dataset's photo analysis: scores, face results, face-to-face similarities, reference and decisions. Photos are untouched.",
		Params: []Param{p("name", "string", "path", "")}},
	{Group: "datasets", Name: "checkFaces", Method: "POST", Path: "/v1/datasets/{name}/photos/faces", Result: "(Job & { warnings: string[] }) | RemoteTask",
		Doc:    "Find faces, other people and look-alikes: a photo_faces job on the server's CPU queue (runs beside training; about a minute for 30 photos; model download 39 MB once). Only for photos of yourself or of someone who agreed. Poll datasets.get photo_job, then checkPhotos. 409 while one runs. On the studio API (checkPhotos faces.on_gpu) pass machine_id, a ready GPU server: the photos are copied there, checked, and the result kept here; it answers the dataset's remote_task (kind faces), and checkPhotos faces.state follows it.",
		Params: []Param{p("name", "string", "path", ""), opt("text", "boolean", "body", "also look for text and watermarks (downloads 2 MB more once)"),
			opt("machine_id", "string", "body", "a ready GPU server to run the check on (the studio API's only way)")}},
}
