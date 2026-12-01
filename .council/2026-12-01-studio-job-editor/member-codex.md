**D2 is workable, but D6 and D8 could falsely certify parity.** The sheet needs behavioral coverage and a clearer validation contract.

Independent source review only. No files changed; no builds, installs, or commits.

| Decision | Verdict and strongest objection |
|---|---|
| **D1** | **AMEND — VERIFIED.** Keep the job-editor boundary, but explicitly include prompt upsampling, Ideogram caption/box editing, tagged audio prompts, media uploads, and JSONC import. Otherwise “all capability” becomes “all fields.” Evidence: **“Upsample Prompts”** in [SimpleJob.tsx](D:/PL/ai-toolkit-geocine/ui/src/app/jobs/new/SimpleJob.tsx:1698); JSONC is accepted in [page.tsx](D:/PL/ai-toolkit-geocine/ui/src/app/jobs/new/page.tsx). Generate and Settings remain separately declared gaps. |
| **D2** | **AMEND — VERIFIED.** Keep trusted build-time bundling. Label data-only fallback as incomplete, and detect incompatible worker definitions **even when the arch name matches**. Upstream explicitly allows **“an extension can override a built-in entry”** in [extensions/README.md](D:/PL/ai-toolkit-geocine/ui/src/extensions/README.md). Looking only for missing names misses overrides and revision drift. The catalog also omits `sampleTags`, `hasMultiLinePrompts`, and accuracy-recovery adapter metadata. Limit the parity promise accordingly. |
| **D3** | **AMEND — VERIFIED.** Use one committed config, an independent YAML text buffer, and transactional edit actions. “Each knob becomes a path setter” is insufficient: some controls intentionally change several paths. Upstream rank editing writes both rank and alpha; custom callbacks remove keys. The setter’s contract includes **`delete current[finalKey]`** in [hooks.tsx](D:/PL/ai-toolkit-geocine/ui/src/utils/hooks.tsx). Preserve those semantics without rebuilding from knobs. GPU selection, subject metadata and launch policy remain outside `JobConfig`. |
| **D4** | **AMEND — VERIFIED.** Add explicit edit-existing and clone workflows. Read-only inspection alone leaves an upstream editor capability missing: [page.tsx](D:/PL/ai-toolkit-geocine/ui/src/app/jobs/new/page.tsx) saves with **`id: runId`** and supports `cloneId`. Allow editing when the job lifecycle permits it; otherwise offer “Use as new run.” Read-only viewing must not migrate or normalize the stored config. |
| **D5** | **AMEND — VERIFIED source; INFERRED UX judgment.** Ship the rail with scroll-spy and collapsible sections, plus “Changed only.” Add a conditional **Slider** destination. One-section navigation makes relationships harder to inspect. Preserve rich help, not merely extracted text: **`description: React.ReactNode`** in [types.ts](D:/PL/ai-toolkit-geocine/ui/src/types.ts:372). Long help needs an expandable panel/dialog beyond a small popover. |
| **D6** | **AMEND — VERIFIED.** Keep path coverage as an alarm, then add behavioral parity fixtures. A path extractor misses nested object mutations: **`kwargs.rgba = true`** ultimately writes the whole `model_kwargs` object in [diffusion_models/ui.tsx](D:/PL/ai-toolkit-geocine/extensions_built_in/diffusion_models/ui.tsx:48). Test arch/job-type transitions, custom callbacks, option lists, visibility, collection operations and Form↔YAML preservation. Include non-process paths and actions; require a reason for each exclusion. |
| **D7** | **AMEND — VERIFIED.** Existing config operations cover configuration editing, but they do not establish parity for every editor action. Prompt upsampling calls a script; the backend already registers **`POST /api/scripts`** in [system.go](D:/PL/ai-toolkit-geocine/ui-go/handlers/system/system.go:28), while [ops.go](D:/PL/ai-toolkit-geocine/ui-go/internal/codemode/ops.go) exposes no corresponding script operation. Reuse handlers and audit action-by-action; add missing MCP operations where required. |
| **D8** | **REJECT — VERIFIED.** Replace the proposed gate with syntax/shape checks, job/arch-aware rules, ignored-key linting, and existing launch preflight. [check.go](D:/PL/ai-toolkit-geocine/ui-go/internal/templates/check.go:31) says **“Check reports keys the trainer ignores”**; it does not validate values or runtime feasibility. Existing `validate` also rejects an empty trigger universally, conflicting with slider behavior. Permit offline preset saves marked “unchecked”; require current worker checks before launch, tied to the submitted config revision. |

**The layout I would ship**

The rail improves navigation; mandatory one-section viewing does not suit this preset-heavy workflow.

Keep the wizard’s common knobs, followed by **“All settings · 7 changes.”** Open the editor as a full workspace within the studio shell. Above the fold: preset identity, worker compatibility status, arch/job type, Form/YAML tabs, search, “Changed only,” and the current section’s controls.

Use a compact sticky rail and one scrolling content pane. Initially expand commonly edited sections; retain expansion state. Conditional sections appear in their natural position and in the rail, including Slider. Search shows grouped results across sections and explains matches hidden by the current arch.

Show change counts in the rail, a dot with accessible text beside changed fields, and previous/current values plus reset on demand. Compare against an immutable preset snapshot. Separate run identity/path substitutions from tuning changes. Arch changes need a preview of destructive changes and undo.

Use the studio’s existing tokens and width constraints. On mobile, use the section select; keep errors and the primary action reachable.

**D2’s concrete integration obstacles**

The four current built-in modules have a small import surface: types, default samples, and `next/link`. `options.tsx` supplies data and executable callbacks rather than a complete editor. **Feasibility: 95%, inferred from inspected source; unbuilt.**

- **Docker inputs — 100%:** both studio build stages copy only `ui-go/studio`; their Docker ignore files exclude upstream sources. Change both fork-owned build contexts/stages.
- **Browser platform — 99%:** [helpers/basic.ts](D:/PL/ai-toolkit-geocine/ui/src/helpers/basic.ts:1) reads `process.platform`. Vite aliasing alone does not supply this. Derive platform behavior from the selected worker, not the browser.
- **Type checking — 98%:** studio enables `noUnusedLocals`; imported upstream files contain unused imports, including `GroupedSelectOption`/`SelectOption` in `utils.ts`. Separate upstream transpilation from studio’s strict checking.
- **Routes/assets/styles — 100%:** arch notes link to `/settings`; docs load `/imgs/diff_guidance.png`; notes use Tailwind classes absent from studio. Supply meaningful navigation, copied assets and scoped styling.
- **Callbacks — 100%:** support checkbox **and** select variants, rich docs, multiple writes, deletion, and grouped options. A visual select shim alone cannot implement their behavior.

**Unsettled, most important first**

1. Which worker revisions and extension overrides qualify for the parity claim?
2. How do multiple datasets and audio/video/LLM jobs bypass the mandatory image/caption wizard?
3. What survives arch switches, preset switches, imports and resets—including hidden values and unknown YAML keys?
4. What is the preset baseline after sync or preset edits? How are existing browser drafts migrated?
5. Who owns worker-local control/validation media, and how do those files survive worker replacement?
6. What are the release acceptance scenarios beyond path coverage?