# Council brief: what to build next in the AI Toolkit studio, and how

**This review is read-only.** Do not edit, create or delete any file, do not run builds, tests or package installs, do not commit. Read files only.

## The project (read this first)

- Repo: `D:\PL\ai-toolkit-geocine`, branch `studio`. A fork of ostris/ai-toolkit (LoRA trainer). Our code is all under `ui-go/`: a Go server (`ui-go/internal`, `ui-go/handlers`) and a React studio UI (`ui-go/studio/src`).
- Deployed as a "studio API" at a public domain: a no-GPU server that holds provider keys and rents GPU servers on RunPod, Vast.ai and QuickPod **through their APIs** (`ui-go/internal/provision`), launches the ai-toolkit worker image on them, and relays/tunnels to them. Users train **image LoRAs** (mostly faces/people).
- Every UI capability must also be an MCP code-mode op (`ui-go/internal/codemode/ops*.go`). UI rule: never a one-sided coloured accent border on rounded cards.
- Docs for the HTTP API: `ui-go/docs/headless.md`.
- Already proven by builds/tests (do not re-verify): Go tests pass; studio type-checks and builds; the new GPU monitor page (`ui-go/studio/src/pages/Monitor.tsx`) was checked in a browser against simulated machines.

### Relevant existing code

- GPU renting today is a modal: `ui-go/studio/src/components/CreateGpuServer.tsx` (~1380 lines: provider tabs, key step, recommend picks "Best value/Best speed", offer list with host-fit badges, image row, launch). Client: `ui-go/studio/src/lib/provision.ts`, types `lib/provisionTypes.ts`. Server: `ui-go/internal/provision/` (`provision.go` `LaunchRequest` around line 540; env building and allow-list in `env.go`, see `passthroughKey`, `reservedEnv`, `checkEnvLimits`), recommender `ui-go/internal/gpupick/`, handlers `ui-go/handlers/v1machines/v1machines.go`, `ui-go/handlers/v1recommend/`.
- **Name clash:** `/v1/templates` already exists and means *training config templates* (`ui-go/internal/templates`, `ui-go/handlers/v1templates`). QuickPod launches also need a provider-side `template_id`.
- Secrets today: provider keys stored as fork settings (`internal/provision/keys.go`), storage remotes' secrets in the `remotes` table (`internal/remote/remote.go`); both write-only, with a POST `.../reveal` route added recently to copy them. State DB migrations: `ui-go/internal/state/state.go` (latest is 7).
- Dataset quality today: `ui-go/internal/photocheck/` (dHash duplicates/bursts, blur/noise/exposure metrics, faces + identity check, grading A–F, "set aside", fixes incl. face crops, `pick.go`), UI `studio/src/components/PhotoGrid.tsx`, `Readiness.tsx`, `FaceCheck.tsx`, `CompareDialog.tsx`; caption checks `ui-go/handlers/v1/datasets_captions_check.go`; new-run wizard `studio/src/pages/NewRun.tsx`. Jobs carry `chosen` (picked checkpoint step + strength + note) — see `Job` in `studio/src/lib/api.ts`.
- Reference project the user wants features taken from: `D:\PL\lora-references\loraboard` (Go control plane `control/`, React `web/`, Python worker `worker/`). Its dataset logic: `control/internal/datasets/ingest.go`, `studio.go`; its evaluators are simulated (fake scores).

## The decision sheet (every item is the author's own call, unreviewed)

**A. Rent-a-GPU console page**
- A1. Replace the CreateGpuServer modal with a full page `#/rent`: left filter rail (GPU search, min VRAM, max $/h, region, "only hosts that fit the image", fast hosts only), right a single list merging offers from every provider with a key, sortable by price, speed-per-dollar or speed; Best value / Best speed picks pinned on top; selecting an offer opens the launch panel (name, disk, storage copy, when-done, launch). Built from the existing endpoints (`/v1/providers/{kind}/offers` per provider in parallel, `/v1/recommend`), no new server endpoints. All "Create a GPU server" buttons navigate there; the modal is deleted.
- A2. The page only launches the AI Toolkit worker image; custom image moves behind an "Advanced" disclosure (kept, not removed).
- A3. Offers are fetched once on load and on filter change, not polled; a picked offer is re-quoted at launch (existing behaviour) so stale prices are caught then.

**B. Launch profiles (saved launch settings with env vars)**
- B1. Call them **launch profiles**, not templates, because of the `/v1/templates` clash.
- B2. Stored server-side in a new state table (migration 8): id, name, image, disk_gb, cloud (RunPod), when_done, copy_remote, copy_hf_token, copy_notify, env as `{name: {value, secret}}`, created/updated. Secret env values are write-only like provider keys (never listed; a POST reveal route to copy), stored in SQLite like the other secrets (no extra encryption).
- B3. API: `GET/POST /v1/launch-profiles`, `PATCH/DELETE /v1/launch-profiles/{id}`, `POST /v1/launch-profiles/{id}/reveal`; `POST /v1/machines` accepts `profile_id`; explicit request fields override the profile; env merges with request env winning. Code-mode ops for each.
- B4. A built-in read-only "AI Toolkit" default profile; the user can mark another as default.
- B5. **Widen the env allow-list**: allow any name matching `^[A-Z_][A-Z0-9_]{0,63}$` except the ones the launch sets itself (`reservedEnv`) and a denylist that could break or hijack the container (`PATH`, `HOME`, `LD_*`, `PYTHON*`, `CUDA_*`, `NVIDIA_*`, `PORT`, `HOSTNAME`, `AI_TOOLKIT_AUTH`, `AITK_MODE`). Today only `AITK_*`, `HF_*`, `HUGGING_FACE_HUB_TOKEN`, `TZ` pass.
- B6. The profile picker sits at the top of the rent page's launch panel.

**C. Features from loraboard for image training**
- C1. Do **not** port loraboard's readiness score, sharpness/quality heuristics, aHash dedup or accept/review/reject triage: `photocheck` already covers them more thoroughly (grade, flags, set-aside).
- C2. Port **bulk caption operations** (prefix, suffix, find/replace, inject trigger word) as one server endpoint `POST /v1/datasets/{name}/captions/bulk` with a dry-run preview count, plus a toolbar in the new-run captions step and a code-mode op.
- C3. Port **frozen dataset snapshot per run**, but as a manifest, not a zip: when a run is queued, record each image's path, size, sha256 and caption text with the job, and show "Trained on N images (snapshot)" in the run view with a diff against the dataset's current state.
- C4. Port **run outcome rating** (great / okay / poor + optional note) on a finished run, stored with the job next to `chosen`; no telemetry upload.
- C5. Defer export-time crop (photocheck fixes already crop faces) and edit-pair datasets (no edit-LoRA flow exists yet).

**D. Order**
- D1. A (rent page) → B (launch profiles) → C2 → C4 → C3. Each lands as its own commit with tests, docs (`headless.md`) and code-mode ops.

## What to return

For each item A1–D1: **ACCEPT**, **AMEND** (give the exact change) or **REJECT** (say what to do instead), with your strongest objection, a short verbatim quote + file path when the objection is a conflict with existing code or text, and **VERIFIED** (you read the code) or **INFERRED** (your own knowledge).

Then:
1. Platform questions, each with your confidence: (a) can RunPod, Vast.ai and QuickPod launches carry arbitrary env var names and how many/how long (see `checkEnvLimits`)? (b) is a merged cross-provider offer list sound given each provider's offer shape (RunPod offers are GPU types, not hosts)?
2. Security: is B5's widened env list safe for a public multi-user studio; is anything on the denylist missing?
3. What the sheet leaves unsettled, most important first.
4. Anything from loraboard (`D:\PL\lora-references\loraboard`) worth porting that the sheet missed — only if it clearly helps image LoRA training.

Attack the plan; do not praise it. **Limit: 1,200 words.**
