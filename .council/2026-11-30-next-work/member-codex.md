The main blockers are tenant isolation, QuickPod image semantics, and calling a mutable dataset “frozen.” This is an independent review. No files changed; no builds or tests ran.

In the table, **VERIFIED** means I read the supporting code; **INFERRED** marks a design judgment.

| Item | Verdict and strongest objection |
|---|---|
| **A1** | **AMEND — VERIFIED.** Use `/v1/hosts/recommend`; defer region filtering until adapters support placement. Keep provider failures visible and qualify recommendation labels. The registered route is `"GET /v1/hosts/recommend"` ([v1recommend.go](D:/PL/ai-toolkit-geocine/ui-go/handlers/v1recommend/v1recommend.go)). Existing picks ignore GPU search/minimum-VRAM filters and stop at the first qualifying tier. |
| **A2** | **AMEND — VERIFIED.** Say “defaults to the AI Toolkit worker,” retaining custom images under Advanced. QuickPod must select a compatible provider template: `"s.Image is not sent"` ([quickpod.go](D:/PL/ai-toolkit-geocine/ui-go/internal/provision/quickpod/quickpod.go)). Preserve automatic worker-build selection and image checks. |
| **A3** | **AMEND — VERIFIED.** Add manual refresh, fetched-at state, debouncing and stale-response cancellation. Require an uncached launch quote if promising fresh prices: `"Offers and the launch re-quote go through it"` describes the existing **30-second cache** ([quote.go](D:/PL/ai-toolkit-geocine/ui-go/internal/provision/quote.go)). |
| **B1** | **ACCEPT — VERIFIED.** Keep launch profiles separate from training templates and provider templates. `/v1/templates` already serves `"job configs built from upstream's own UI definitions"` ([register.go](D:/PL/ai-toolkit-geocine/ui-go/handlers/v1templates/register.go)). |
| **B2** | **AMEND — VERIFIED.** Add ownership—or explicitly restrict profiles to trusted shared administrators—plus revisioning and provider-specific `template_id`/`self_destroy_key`. Define secret-preserve/delete semantics and return secret-presence metadata. Existing credentials are `"one key per provider on this server"` ([provision.go](D:/PL/ai-toolkit-geocine/ui-go/internal/provision/provision.go)); copying that model provides no tenant isolation. SQLite storage is acceptable within that declared boundary. |
| **B3** | **AMEND — VERIFIED.** Decode field presence explicitly; omitted, `false`, empty and delete must differ. Current `LaunchRequest` uses plain `bool` fields ([provision.go](D:/PL/ai-toolkit-geocine/ui-go/internal/provision/provision.go)). Resolve profiles before defaults/validation; generated env remains protected. Specify env deletion, PATCH concurrency, idempotent replay, and authenticated `no-store` reveal behavior. |
| **B4** | **AMEND — INFERRED.** Store one default-profile reference per ownership scope; define deletion fallback. Make the built-in profile an automatic worker-image policy rather than a permanently fixed tag. Document whether clients omitting `profile_id` inherit the user default; otherwise UI/API launches diverge. |
| **B5** | **REJECT — VERIFIED + INFERRED.** Retain an audited allow-list for ordinary users; allow broader env only to trusted administrators with isolated credentials. The proposed blacklist cannot secure every interpreter, downloader and bootstrap consumer. Existing `AITK_*` access also needs auditing; see security below. |
| **B6** | **AMEND — VERIFIED.** Put profile selection before offer search, with management accessible separately. Image and disk affect compatibility/pricing; current UI explicitly says offers are `"judged against the image the Image row settles on"` ([CreateGpuServer.tsx](D:/PL/ai-toolkit-geocine/ui-go/studio/src/components/CreateGpuServer.tsx)). Recompute offers and picks when relevant settings change. |
| **C1** | **ACCEPT — VERIFIED.** Avoid duplicate scoring and triage systems. The existing package already provides `"an A-F grade"` and `"pick the best N"` ([types.go](D:/PL/ai-toolkit-geocine/ui-go/internal/photocheck/types.go)). This does not establish that its thresholds are calibrated. |
| **C2** | **AMEND — VERIFIED.** Add selected-file scope, before/after previews, actual changed counts, retry protection and concurrency checks against caption jobs/manual edits. Adapt trigger handling: loraboard lowercases both strings; current checks require triggers `"matched exactly"` ([datasets_captions_check.go](D:/PL/ai-toolkit-geocine/ui-go/handlers/v1/datasets_captions_check.go)). Respect `[trigger]`/`[name]`; do not blindly prepend. |
| **C3** | **REJECT — VERIFIED.** A manifest alone is queue-time inventory. Either label it accordingly or train from immutable, content-addressed dataset versions. Loraboard actually calls `"ExportTrainingZip"` when snapshotting ([datasets.go](D:/PL/lora-references/loraboard/control/internal/api/datasets.go)); this repo already has dataset manifests/blobs. Bind versions to runs, preserve captions, exclude set-aside files, and verify on start/resume. |
| **C4** | **AMEND — VERIFIED.** Keep rating separate from `chosen`, allow clearing, timestamp it, and specify what happens after resume or checkpoint reselection. Preserve it through bundles/imports and after GPU deletion. `chosen` is currently stored under `"job.chosen."` ([jobs.go](D:/PL/ai-toolkit-geocine/ui-go/internal/state/jobs.go)); job-local storage alone is insufficient for durable studio history. |
| **C5** | **ACCEPT — INFERRED.** Defer both. General composition cropping differs from face cropping, but neither it nor edit-pair training belongs on this immediate path. |
| **D1** | **AMEND — INFERRED.** Resolve trust boundaries → A → B without B5 → corrected C3 → C2 → C4. Freeze inputs before adding more bulk mutation. Keep separate commits and require HTTP/MCP parity, docs and focused checks; pure navigation needs no invented mutation op. |

**Platform questions**

**(a) Env transport:** all three adapters support custom variable names beyond today’s application allow-list; that does not imply unrestricted names or values.

| Provider | Current application limits | Confidence |
|---|---|---|
| RunPod | 50 variables; 100,000 aggregate bytes; no separate value cap configured. The provider documents [50 variables](https://docs.runpod.io/pods/templates/environment-variables). | High for code/count; medium for aggregate provider guarantee. |
| Vast.ai | 256 bytes/value; 32,768 aggregate; no count cap configured. Its [API accepts env](https://docs.vast.ai/api-reference/instances/create-instance), but the numeric limits were not independently confirmed there. | High for code; medium for provider limits. |
| QuickPod | No numeric caps configured: **undocumented, not unlimited**. Names must match the proposed regex; values use a strict restricted charset because options pass through unquoted `sh -c`. | High for adapter behavior; low for numerical ceilings. |

`checkEnvLimits` counts UTF-8 bytes, including generated variables, using `len(key)+1+len(value)`. It excludes JSON escaping and Docker-option overhead. Add application ceilings and reject NUL values.

**(b) Merged list:** **yes, conditionally; high confidence.** Use `(provider,id)` identities, identical disk assumptions, explicit GPU counts and estimated speed provenance. RunPod rows represent pools; location, reliability and bandwidth can be unknown. Its adapter says `"q.Fast changes nothing"` ([runpod.go](D:/PL/ai-toolkit-geocine/ui-go/internal/provision/runpod/runpod.go)). Label unknowns honestly and show sorting as applying to returned, capped results.

**Security**

B5 is unsafe for mutually untrusted users. Missing families include shell initialization (`BASH_ENV`, `ENV`), Node options, package-install/Git configuration, proxies and trust stores. Existing permitted `AITK_REMOTES`, import/sync settings and widened `AI_TOOLKIT_*` paths also alter worker behavior.

More fundamentally, authentication currently grants shared authority. Custom images or process hijacking can expose copied storage tokens and account-wide self-destroy keys. A larger denylist cannot replace ownership checks and credential isolation.

**Unsettled, highest priority first**

1. Trusted-team console versus isolated tenants; ownership of keys, machines, datasets, profiles and reveal permissions.
2. Durable studio retention of manifests, ratings and results after workers disappear.
3. Snapshot consistency across multiple datasets, caption defaults, caches and resumed attempts.
4. QuickPod template/image mismatch policy; profile edits invalidating quotes.
5. Rent navigation preserving studio owner, model, draft state and return destination.

**Missed loraboard feature**

Port its sample render metadata—prompt, seed, multiplier and guidance—from [SampleGallery.tsx](D:/PL/lora-references/loraboard/web/src/components/SampleGallery.tsx). Use it for reproducible manual checkpoint comparison. Current `Sample` exposes filenames, step and index; loraboard’s simulated evaluator scores should remain excluded.