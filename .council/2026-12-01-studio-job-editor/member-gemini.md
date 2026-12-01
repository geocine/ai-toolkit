### Decision verdicts

- **D1 Scope — AMEND (VERIFIED).**
  - **Objection:** Claims parity with `jobs/new` while silently omitting five real `jobs/new` capabilities: (1) editing/cloning existing jobs (`ui/src/app/jobs/new/page.tsx:29-30`: `runId` / `cloneId`), (2) `ideogram_4_prompt` modals (`openUpsamplePromptsModal` via `/api/scripts` and `openPromptBoxEditor` in `ui/src/app/jobs/new/SimpleJob.tsx:1673-1695, 1782-1788`), (3) structured `sampleTags` audio prompt fields (`SimpleJob.tsx:1704-1745`), (4) `accuracyRecoveryAdapters` grouped qtype options (`SimpleJob.tsx:163-201`), and (5) `gateUrl` license callouts (`SimpleJob.tsx:382-405`). Also, `SampleControlImage` (`ui/src/components/SampleControlImage.tsx:41-42`) uploads to `/api/img/upload` and previews audio via `/api/audio/art/...`, both blocked on `studio-api` (`ui-go/internal/studioapi/studioapi.go:175`: `"if strings.HasPrefix(path, \"/api/\") ... return false"`).
  - **Amendment:** Put `sampleTags`, `accuracyRecoveryAdapters`, `gateUrl`, and job edit/clone in scope; explicitly defer or include `ideogram_4_prompt`; define control/validation media inputs as path-only when no GPU server is active.

- **D2 Arch source — AMEND (VERIFIED).**
  - **Objection:** Keeping untrusted worker JS off the studio origin is right, but raw Vite aliasing (`@/` → `ui/src`) fails both Docker builds and `npm run build` today (see Q2). Also, the `/v1/templates` fallback omits `sampleTags`, `accuracyRecoveryAdapters`, `gateUrl`, and `hasMultiLinePrompts` (`ui-go/internal/templates/driver.js:78-87`).
  - **Amendment:** Compile upstream arch/docs modules via a dedicated pre-bundle step (or isolated Vite plugin excluded from studio's strict `tsc`), copy `ui/src` + `ui/public/imgs/diff_guidance.png` + `extensions_built_in/*/ui.tsx` into both Dockerfiles (and update `.dockerignore`), ship a `process` shim + CSS layer for upstream JSX classes, and add the missing `ModelArch` fields to `GET /v1/templates`.

- **D3 One state — AMEND (VERIFIED).**
  - **Objection:** `Preset` stores both `base` and `defaults` (`ui-go/studio/src/lib/presets.ts:31-32`), synced to `/v1/presets` (`presetSync.ts`), and `NewRun.tsx:79-85` persists `Draft` in `localStorage` as `{ k: Knobs }`. `StepLaunch` also injects `datasets[0].folder_path` and `training_folder` lazily (`NewRun.tsx:1936`). Dropping `buildConfig` without a migration breaks saved drafts, `/v1/presets` consumers, and multi-dataset runs (wizard has one `dataset` string; editor allows `datasets[1+]`).
  - **Amendment:** Store `Draft.config: JobConfig` with a one-time migration from `Draft.k`; continue recomputing `Preset.defaults` from `base` on save for `/v1/presets` compatibility; sync wizard `dataset` only to `datasets[0].folder_path` while preserving `datasets[1+]`; link `linear_alpha` to `linear` only when they were equal before the knob change.

- **D4 Where it lives — AMEND (VERIFIED).**
  - **Objection:** `Presets.tsx:205-215` edits presets *inline inside an accordion card* inside a `1080px` container (`ui-go/DESIGN.md:72`) — unworkable for a two-column editor with sticky footer. `RunView` being read-only drops upstream's edit-before-start and clone flows (`NewRun.tsx:1959` already uses `PATCH /v1/jobs/{id}`). And editing `config.name`, `trigger_word`, or `datasets[0].folder_path` inside Step 4's "All settings" will silently desync Steps 1–3.
  - **Amendment:** Give preset editing its own route (`#/presets/<id>/edit`), add "Clone to new run" and "Edit config" (when queued/stopped/failed) on `RunView`, and either lock or two-way bind wizard-owned fields (`name`, `trigger_word`, `datasets[0].folder_path`) inside Step 4.

- **D5 Layout — AMEND (VERIFIED).**
  - **Objection:** Studio's sidebar is `232px` and max content width is `1080px` (`ui-go/DESIGN.md:62, 72`), leaving ~`848px`; adding a second rail leaves ~`620px` for multi-column sample/dataset grids. One-section-at-a-time hides context when tuning coupled settings (LR/optimizer/rank/batch/grad-accum), and silently hiding arch-disabled fields looks like a missing feature after an arch switch.
  - **Amendment:** Use a **scroll-spy** section rail (not one-section paging), expand the editor canvas (collapsible sidebar or `1280px` route width), and render a quiet collapsed footer line per section listing disabled controls for the active arch.

- **D6 Drift test — AMEND (VERIFIED).**
  - **Objection:** Checking only `config.process[0].*` paths + section unions misses: (1) new optimizer/quantization/job-type options, (2) new `ModelArch` fields, (3) new imports/Tailwind classes/assets in `ui.tsx` and `docs.tsx`, and (4) template-literal paths like `` `config.process[0].sample.samples[${i}].prompt` `` (`SimpleJob.tsx:1719`).
  - **Amendment:** Normalize template-literal `[${...}]` indices to `[*]` in the extractor, and add drift assertions for `quantizationOptions`, optimizer options, `ModelArch` keys, and upstream JSX imports/asset paths.

- **D7 MCP parity — AMEND (VERIFIED).**
  - **Objection:** Conflicts with two existing boundaries: (1) `GET /v1/templates` omits `sampleTags`/`accuracyRecoveryAdapters`/`gateUrl`/`hasMultiLinePrompts` (`driver.js:78-87`); (2) uploading control/validation images uses `/api/img/upload` (`ui-go/handlers/media/files.go:81`), violating studio's `/v1`-only client (`ui-go/studio/src/lib/api.ts:1`: `"Client for one headless ai-toolkit server (/v1, docs/headless.md)"`).
  - **Amendment:** Add the four missing fields to `GET /v1/templates`, and either add a `/v1` upload route (with matching MCP op) or explicitly document `/api/img/upload` as an exception.

- **D8 Validation — AMEND (VERIFIED).**
  - **Objection:** Three conflicts: (1) `Presets.tsx` works with no server, and on `studio-api` (no Python checkout) `templates.Check` hits `toolkit/config_modules.py not found` (`ui-go/internal/templates/fields.go:128`) and **silently returns 0 problems** (`ui-go/internal/templates/check.go:46`: `"if byPath[\"process\"] == nil || len(ref.Sections) < 2 { return res }"`). (2) `StepLaunch` already calls `POST /v1/jobs/preflight` (`NewRun.tsx:1942`), which already runs `templates.Check` (`ui-go/handlers/v1/preflight.go:137`). (3) `validate(k)` (`presets.ts:272`) requires non-empty `trigger_word`, breaking `qwen25_omni`, `qwen38`, and `concept_slider` where `trigger_word` is disabled.
  - **Amendment:** Make `/v1/templates/check` best-effort (skip offline / `studio-api`, show `errors[]` as an "unverified" notice rather than green); add `path` to preflight's check items so Launch doesn't double-call; make `validate(cfg, arch, jobType)` respect `disableSections`.

---

### 1. UX critique & concrete layout

For a power user reusing a preset and occasionally tweaking 2–3 deep fields, **one-section-at-a-time is worse than a scrollable page with a sticky scroll-spy rail**: tuning a run routinely spans Training (LR, optimizer, steps), Network (rank/alpha/LoKr factor), and Save/Sample cadence simultaneously, and clicking 4 tabs to verify them adds friction. Upstream's long page only fails because it has no navigation, no search, and no diff signal.

**Layout to ship:**
- **Top sticky header (above the fold, ~56px):** Arch selector (grouped by modality) + Job type selector + `Form | YAML` segmented toggle + global field search input (`/` shortcut, filters sections/fields live across the whole config) + `Modified (N)` filter toggle (shows *only* fields differing from the preset/arch defaults).
- **Two-column body (`max-width: 1280px`; collapse studio's 232px sidebar on editor routes or overlay at `<1024px`):**
  - **Left sticky scroll-spy rail (196px; select dropdown `<768px`):** Job, Model (includes Quantize + arch notes/custom options), Network (or Slider), Training (includes Regularization + Validation), Save, Datasets, Samples. Each item shows a tabular modified count badge (`· 3`) and a danger dot if it contains a validation problem.
  - **Right scrolling pane:** Compact hairline-bordered cards (`DESIGN.md` tokens). Above the fold on open: Arch/Model banner (with inline `gateUrl` callout, collapsible `modelNotes`, and arch-specific `customModelSelectOptions` surfaced *first* in Model, never buried) + Job/Model basics.
- **Arch-conditional fields:** Render in-place where they belong (e.g. `low_vram` / `layer_offloading` in Model, `ctrl_img` in Samples) with a subtle `Arch` pill; disabled controls are omitted from the form body and listed as one muted collapsed line at the section bottom ("Hidden for Krea 2: Conv rank, Slider").
- **Changed-from-preset indicator:** An `accent` 6px dot beside the label + inline `Reset` ghost icon button on hover/focus (showing the baseline value in its tooltip). Baseline is `preset.base` in NewRun, or `defaultJobConfig` + arch defaults when editing a Preset.
- **Sticky footer:** Left: live validation summary pill (clickable to jump to first problem) + "Import YAML/JSON" ghost button. Right: `Reset all` (when dirty) + primary action (`Save preset` / `Apply to run`).

---

### 2. Is D2 (build-time bundling of upstream TSX) workable?

**Workable, but NOT with a naive Vite alias. Confidence: 90% that naive aliasing fails on first build; 85% workable once the 6 blockers below are handled.**

Concrete verified blockers in the files:
1. **Docker builds don't have `ui/` or `extensions_built_in/`:** `ui-go/docker/studio-api.Dockerfile.dockerignore:3-4` (`*` / `!ui-go`), `ui-go/docker/studio-api.Dockerfile:16` (`COPY ui-go/studio/ ./`), and `ui-go/docker/Dockerfile:36` (`COPY ui-go/studio/ ./`) all isolate `ui-go/studio/`. Both Dockerfiles and `.dockerignore` must change.
2. **Studio has no Tailwind CSS:** `ui-go/studio/package.json` has zero Tailwind/PostCSS deps, yet `extensions_built_in/diffusion_models/ui.tsx:23, 57, 1186`, `audio_models/ui.tsx:115, 149`, `llm_models/ui.tsx:59`, and `ui/src/docs.tsx:222-230, 330` hardcode Tailwind classes (`space-y-2`, `bg-gray-900`, `text-amber-400`, `text-blue-400`, `border-gray-700`). Without a scoped CSS adapter (`.upstream-prose`), notes and docs render unstyled and break light mode.
3. **`tsc --noEmit` will fail on upstream files:** `ui-go/studio/tsconfig.json:8,11` enforces `"strict": true` and `"noUnusedLocals": true`. `ui/src/app/jobs/new/utils.ts:1` imports unused `GroupedSelectOption, SelectOption`, and `diffusion_models/ui.tsx` uses untyped `any`/implicit JSX. Upstream files must be isolated from studio's strict `tsc` (or pre-bundled with esbuild).
4. **Browser crash in `isMac()`:** `jobConfig.ts:2` imports `isMac` from `ui/src/helpers/basic.ts:1`: `"... || process.platform === 'darwin'"`. Vite does not polyfill `process`, so calling `migrateJobConfig()` on Linux/Windows throws `ReferenceError: process is not defined`.
5. **Broken routes and assets inside upstream JSX:** `diffusion_models/ui.tsx:1179, 1460, 1539, 1635, 1858, 1988` render `<Link href="/settings">Models Folder Path</Link>` (studio has hash routes and no Settings page), and `ui/src/docs.tsx:330` renders `<img src="/imgs/diff_guidance.png">` (missing from `ui-go/studio/public`, and root-relative paths break under `/studio/`).
6. **Transitive imports & Vite FS sandbox:** `utils/basic.ts:1` imports `@/utils/readKey`, `docs.tsx:3` imports `react-icons/io5`, and Vite dev server blocks imports outside `ui-go/studio` unless `server.fs.allow` includes repo root.

---

### 3. Unsettled issues (most important first)

1. **Docker & release pipeline impact:** `ui-go/docker/studio-api.Dockerfile` was deliberately kept `ui-go/`-only (`.dockerignore` comment); pulling `ui/` + `extensions_built_in/` into its context changes cache invalidation and build contract.
2. **YAML ↔ Form conflict & lossy round-trips:** What happens when YAML has syntax errors, unknown keys, or multi-process configs (`config.process.length > 1`, upstream's `"Advanced job detected"` fallback in `ui/src/app/jobs/new/page.tsx:312`)? Must block switching back to Form on invalid YAML and preserve unknown keys untouched when editing in Form.
3. **Model arch switching on an existing Preset:** `handleModelArchChange` (`ui/src/app/jobs/new/utils.ts:144-150`) overwrites fields listed in `[selected, unselected]` defaults — including `sample` (wiping custom prompts!). Switching arch on a tuned preset needs a confirmation or diff preview before clobbering prompts/kwargs.
4. **Preset portability of server-local paths:** Control images (`ctrl_img`), validation images (`validation_items[].image_path`), and multi-dataset `folder_path` store absolute paths on one GPU machine — invalid when that preset syncs to another pod via `presetSync.ts`.
5. **`studio-api` vs worker feature matrix:** Explicitly define editor behavior when `active === null` or `mode === 'studio-api'` (no dataset list, no GPU list, no `/v1/templates/check`, no image upload).
6. **Job type switch (`diffusion_trainer` ↔ `concept_slider`):** `ui/src/app/jobs/new/page.tsx:229-247` runs `onDeactivate`/`onActivate` (adding/deleting `process[0].slider`); switching away silently deletes tuned slider prompts unless confirmed.
