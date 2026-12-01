# Council brief: bring ai-toolkit's full job editor to the studio

READ-ONLY REVIEW. Do not create, edit or delete any file. No builds, no commits, no installs.

## The project (5 lines)

- Repo root: this directory. `ui/` is upstream ai-toolkit's Next.js UI (owned by upstream, never edited by this fork). `extensions_built_in/*/ui.tsx` are upstream's per-model "arch cards" (defaults, conditional sections, notes, custom selects) that the job editor loads.
- `ui-go/` is the fork: a Go port of the backend (`ui-go/handlers`, `ui-go/internal`) plus two React frontends: `ui-go/web` (small console) and `ui-go/studio` (the main product: rents GPU servers, runs training on them, datasets, presets). Rules for the fork: `ui-go/README.md` (no upstream file edited; upstream contracts checked by tests in `ui-go/parity`). Design rules: `ui-go/DESIGN.md`.
- The studio today creates runs through a 5-step wizard (`ui-go/studio/src/pages/NewRun.tsx`: Subject, Images, Captions, Settings, Launch). The Settings step exposes only ~12 "knobs" (`ui-go/studio/src/lib/presets.ts`: `Knobs`, `buildConfig`) over a preset's full job config. Presets (`pages/Presets.tsx`) are edited only as raw YAML (`components/ConfigEditor.tsx`).
- Upstream's editor: `ui/src/app/jobs/new/page.tsx` (job type select, Simple/Advanced YAML toggle, import file), `SimpleJob.tsx` (~2000 lines, every section), `options.tsx` (ModelArch type, quantization/job-type options), `utils.ts` (`handleModelArchChange`: what selecting an arch does), `jobConfig.ts` (defaults), `ui/src/docs.tsx` (field help), `ui/src/components/formInputs.tsx`.
- Go side already has `ui-go/internal/templates` (bundles upstream TS with esbuild, evaluates in goja: `GET /v1/templates` arch catalog — data only, no React notes/custom options; `POST /v1/templates/render`, `/check`, `/fields`) and `ui-go/internal/extui` (`GET /api/model_archs`: transpiled ui.tsx modules, evaluated in the browser by upstream's UI). MCP code-mode ops mirror these (`ui-go/internal/codemode/ops.go`).

## What is already proven (don't re-verify)

- The seeded Krea 2 preset passes `templates.Check` with 0 ignored keys; its differences from upstream's krea2 defaults are deliberate.
- Upstream's editor writes ~110 distinct `config.process[0].*` paths (SimpleJob + options/utils + ui.tsx files).
- The studio wizard's optimizer list is stale (lacks automagic4, prodigy, etc).

## The user's ask (verbatim intent)

"Port the same UI on studio. You can explore a different layout, you are an expert UX. As long as it has all the capability of the ai toolkit: it must be on parity with the capabilities."

## Decision sheet (attack each item)

Items marked [MINE] are calls the author made alone, not yet reviewed by anyone.

- **D1 Scope [MINE].** This round delivers parity with upstream's *job editor* (`jobs/new`: job type incl. slider, all Simple sections, per-arch conditional sections, custom arch selects and notes, field docs, YAML view, import YAML/JSON, multiple datasets, sample prompts with per-sample overrides and control images, validation items). Upstream's Generate page (`ui/src/app/generate`, inference) and Settings page are named as remaining gaps for a later round, not silently claimed.
- **D2 Arch source [MINE].** The studio bundles upstream's `options.tsx`, `utils.ts`, `jobConfig.ts`, `docs.tsx`, `helpers/defaultSamples.ts`, `types.ts` and `extensions_built_in/*/ui.tsx` at *build time* (Vite alias `@/` → `ui/src`, with studio-styled shims for `@/components/formInputs`, `next/link`, `react-icons/*`). It does NOT evaluate `/api/model_archs` code fetched from a rented GPU machine, because the studio origin holds provider API keys and every server's token. Gap accepted: user-added `extensions/*/ui.tsx` on a worker are not seen; for archs the worker lists in `GET /v1/templates` but the bundle lacks, the studio falls back to the data-only catalog entry (defaults + sections, no notes/custom selects).
- **D3 One state [MINE].** The editor edits the `JobConfig` itself. Form, YAML tab and the wizard's knobs are views of that one object. `buildConfig` stops re-applying knobs over the base (today it forces `linear_alpha = rank` and rewrites samples on every build, which would overwrite form edits); each knob becomes a get/set on a path.
- **D4 Where it lives [MINE].** (a) Presets page: "Edit" opens the full editor (YAML becomes a tab of it). (b) New run wizard: Settings step keeps the few knobs on top and adds "All settings" that opens the same editor on this run's config; fields that differ from the preset are marked and resettable. (c) A run's config (RunView) opens read-only in the same editor.
- **D5 Layout [MINE].** Not upstream's single long page of cards. Two columns: a left section rail (Job, Model, Quantize, Network, Save, Training, Regularization, Validation, Advanced, Datasets, Samples) with a "changed" count per section; content pane shows one section at a time (or scrolls with rail as scroll-spy — open question); top bar: arch select, job type, Form/YAML tabs, a field search that filters across sections; sticky footer with the primary action. Sections and fields the arch disables are hidden, not greyed. Per-field "differs from preset" dot plus reset. Help (upstream docs.tsx text) on a "?" beside the label, opening a popover. Under 768 px the rail becomes a select.
- **D6 Drift test [MINE].** A `ui-go/parity` test extracts every `config.process[0].*` path written by upstream's SimpleJob/options/utils/ui.tsx (plus the `DisableableSections`/`AdditionalSections` unions) and fails when the studio editor lacks one, with an explicit ignore list. Runs on every rebase.
- **D7 MCP parity [MINE].** The editor adds no server capability: agents already have templates.list/render/check/fields, presets ops and jobs.create. No new routes unless implementation needs one.
- **D8 Validation [MINE].** Before save/launch the editor calls `POST /v1/templates/check` on the chosen server and shows problems inline on their fields, plus the studio's own `validate` rules.

## What to answer

For each D1–D8: **ACCEPT**, **AMEND** (the exact change) or **REJECT** (what to do instead), the strongest objection, a short verbatim quote + file when it conflicts with existing text, and **VERIFIED** (you read it) or **INFERRED**.

Then:
1. UX: is the rail + one-section layout better than upstream's long page for this user (power user who trains character LoRA/LoKr, mostly reuses presets, sometimes tweaks deep settings)? Propose the layout you would ship, concretely (regions, what's above the fold, how arch-conditional fields appear, how "changed from preset" is shown).
2. Is build-time bundling of upstream TSX into the studio (D2) workable given what `ui.tsx` files and `options.tsx` actually import and render? Name concrete blockers you see in the files (confidence %).
3. What does the sheet leave unsettled, most important first.

Attack, don't praise. Limit: 1200 words.
