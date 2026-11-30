### Verdicts (A1–D1)

**A1 — AMEND** (**VERIFIED**). Five concrete conflicts with existing code:
1. `Offer` carries no `speed` or `per_dollar` (`ui-go/internal/provision/provision.go:188-204`); only `gpupick.Pick` does. Sorting by speed/value client-side requires either also fetching `GET /v1/hosts/gpus` (`ui-go/handlers/v1images/v1images.go:50`) and replicating `hostfit.Lookup` normalization, or adding `speed` to `Offer`.
2. The cross-provider route is `GET /v1/hosts/recommend`, not `/v1/recommend` (`ui-go/handlers/v1recommend/v1recommend.go:36`).
3. Deleting `CreateGpuServer.tsx` orphans provider API-key setup (`KeyStep`), QuickPod `template_id` selection (`TemplateStep`), RunPod `cloud`/`gpu_count`, `self_destroy_key`, model arch (`?model=`), and manual setup guides.
4. RunPod always returns `Location: ""` (`ui-go/internal/provision/runpod/runpod.go:344`: `"RunPod picks the data center"`), so a region filter silently wipes RunPod out.
5. Running `/offers` per provider plus `hosts/recommend` (which walks the VRAM ladder) burns Vast's `searchBurst = 10` per minute (`ui-go/internal/provision/vast/limiter.go:35`).
*Change:* Expose `speed` on `Offer` (or fetch `/v1/hosts/gpus`), use `/v1/hosts/recommend`, keep key management + provider-specific launch fields on `#/rent`, treat empty RunPod `location` explicitly in region filtering, and add provider filter chips.

**A2 — AMEND** (**VERIFIED**). QuickPod ignores `req.Image` (`ui-go/internal/provision/quickpod/quickpod.go:628`: `"The image is the template's (createpod has no image field), so s.Image is not sent"`), and `ImageDialog` is the recovery path when a host blocks `latest` (`CreateGpuServer.tsx:612-615`).
*Change:* Hide only *custom* image strings under "Advanced"; keep the worker tag/flavor switcher visible on host-fit warnings/blocks, and show QuickPod's template image read-only.

**A3 — AMEND** (**VERIFIED**). `OfferQuery` has no `region` or `sort` param (`ui-go/handlers/v1machines/v1machines.go:269-297`), so refetching on *every* filter change wastes Vast's 10/min search quota. Also, `Service.Quote` caches for 30 s (`ui-go/internal/provision/quote.go:15`: `const cacheTTL = 30 * time.Second`), so a launch within 30 s does not actually re-quote live.
*Change:* Refetch only on server-side query changes (debounced), apply `region`/`sort` client-side, keep a manual Refresh button, and bypass the quote cache on `Launch`.

**B1 — ACCEPT** (**VERIFIED**). Avoids clashing with `/v1/templates` (training configs) and `/v1/providers/{kind}/templates`.

**B2 — AMEND** (**VERIFIED**). Schema omits `is_default` (required by B4), `self_destroy_key`, `gpu_count`, `template_id`, and `model`. Also, `Launch` only redacts env values with `len(v) >= 8` (`ui-go/internal/provision/service.go:689`), risking short-secret leaks in provider errors, and `PATCH` needs explicit secret-preservation rules so UI edits do not blank write-only secrets.
*Change:* Add those columns, define PATCH env-merge semantics (omitted value preserves existing secret; explicit delete removes key), and redact all `secret: true` values down to `len >= 4` (`provision.Redact`).

**B3 — AMEND** (**VERIFIED**). `LaunchRequest` uses Go value types (`CopyRemote string`, `CopyHFToken bool`, `DiskGB int`, `provision.go:540-568`), and `v1machines.go:386` checks `if _, named := fields["copy_remote"]; !named` to apply `sync_remote_default`. Without key-presence checks, a launch with `profile_id` cannot distinguish omitted fields (inherit profile) from explicit `""`/`false` overrides, and `sync_remote_default` will clobber the profile's `copy_remote`.
*Change:* Resolve precedence by JSON key presence: explicit request key > profile > server default. Enforce `guard(w, r)` and `Cache-Control: no-store` on `/reveal` (matching `v1machines.go:241-253`).

**B4 — ACCEPT** (**VERIFIED**). Ensure `DELETE` on a user default falls back to the built-in profile, and `PATCH`/`DELETE` on the built-in returns 403/409.

**B5 — AMEND** (**VERIFIED**). `CreateGpuServer.tsx:50-55` duplicates `reserved` and already drifted (missing `AITK_MODE`, `AITK_STUDIO_API_URL`), and the proposed denylist misses multiple container-hijack variables (see §2). Also `env.go:151` rejects any `req.Env` key already set by launch flags (e.g., `HF_TOKEN` + `copy_hf_token: true`).
*Change:* Use an expanded allow-list or the hardened denylist in §2, stop duplicating validation rules in React (expose/validate server-side), and document option-vs-env conflicts.

**B6 — AMEND** (**VERIFIED**). Profiles hold `image`, `disk_gb`, and `cloud`, all of which change offer filtering, host-fit badges, and pricing *before* offer selection. Putting the picker only in the post-selection launch panel filters offers against stale defaults.
*Change:* Put the profile picker at the top of the `#/rent` filter rail/header; allow per-launch overrides in the launch panel.

**C1 — ACCEPT** (**VERIFIED**). `ui-go/internal/photocheck/` already covers dHash bursts, metrics, face identity, A–F grades, and set-aside.

**C2 — REJECT** (**VERIFIED**). `POST /v1/datasets/{name}/captions/fix` **already exists** (`ui-go/handlers/v1/datasets_captions_check.go:129-272`: `"ensure_trigger | fix_trigger_case | replace | fill_missing | strip"`, with `files` scoping and `apply: false` dry-run before/after preview), already has MCP op `datasets.fixCaptions` (`ui-go/internal/codemode/ops.go:153`), and is already called in `NewRun.tsx:1166`.
*Instead:* Add `prefix` and `suffix` ops to `/v1/datasets/{name}/captions/fix` (~15 lines), update `ops.go`, and wire the bulk toolbar + preview in `StepCaptions` (replacing the N+1 `for (const item of missing)` loop at `NewRun.tsx:1213`).

**C3 — AMEND** (**VERIFIED**). A manifest recorded at queue time is *not* frozen: dataset edits before start or between stop/resume silently change what trains while the manifest claims the old set. Also, configs take `datasets[]` (multiple folders), studio API mode has no datasets (`studioapi.go:155`), and workers are ephemeral—without syncing into `portable.Manifest` (`internal/portable/manifest.go:57`, which already defines `DatasetManifest`), the snapshot vanishes on terminate.
*Change:* Capture at actual `StartJob` (per attempt) across all `datasets[]`, reuse `state`'s `file_hashes` table (`state.go:105`) to avoid re-hashing, persist into `portable.Manifest`, and label it "Dataset at start", not "frozen snapshot".

**C4 — AMEND** (**VERIFIED**). `state.Chosen` (`ui-go/internal/state/jobs.go:155-161`) already holds `Note`, and neither `chosen` nor `outcome` is synced into `portable.Manifest`—so ratings vanish when the worker terminates. Also allow rating `stopped`/`error` runs (users often stop early when samples peak).
*Change:* Sync both `chosen` and `outcome` into `portable.Manifest` and run bundles, delete in `state.DeleteJobState` (`jobs.go:143`), and clarify `chosen.note` vs `outcome.note`.

**C5 — ACCEPT** (**VERIFIED**). Face crops exist in `photocheck/fix.go`; no edit-LoRA pipeline exists yet.

**D1 — AMEND** (**VERIFIED**). Building A before B forces immediate rework of `#/rent`'s filter rail, launch panel, and env validation.
*Change:* Do **C2 → C4 → B (backend + MCP) → A+B (rent page with profiles) → C3**.

---

### 1. Platform questions

- **(a) Arbitrary env vars & limits** (**VERIFIED**):
  - **RunPod** (*High* on wire shape, *Medium* on undocumented caps): JSON `map[string]string` (`runpod.go:512`); accepts arbitrary names (bar `RUNPOD_*`). Enforced: `EnvCountMax: 50`, `EnvTotalMax: 100000` (`runpod.go:72`). `BuildEnv` consumes ~4–20 slots, leaving ~30–46.
  - **Vast.ai** (*High*): JSON `map[string]string` (`vast.go:507-518`). Enforced: `EnvValueMax: 256`, `EnvTotalMax: 32768`, no count cap (`vast.go:58-59`). The 256-char value cap will reject long tokens or JSON blobs.
  - **QuickPod** (*High*): No `env` map; serialized as `"-e K=V"` in `docker_options` (`quickpod.go:594-618`), which QuickPod's host agent runs through **`sh -c` unquoted** (`env.go:31-35`). Arbitrary `^[A-Z_][A-Z0-9_]{0,63}$` names work, but values are locked to `^[A-Za-z0-9._/:@%+=,-]*$` (`env.go:37` — no spaces/quotes/shell chars; note `CreateGpuServer.tsx:76`'s client regex is looser than the server's and lets `*?[]{}~#` through). No `EnvCountMax`/`EnvTotalMax` is enforced (`quickpod.go:78-89`), though `docker_options` is likely DB-column-bounded (*Medium*, **INFERRED**).
- **(b) Merged cross-provider offer list** (*High*, **VERIFIED**): Only sound with explicit visual differentiation. RunPod returns **one pool row per GPU type** (no location, reliability, or bandwidth; `q.Fast` is a no-op at `runpod.go:360`; `$0/h stopped` because stop wipes disk), whereas Vast/QuickPod return **dozens of physical hosts** per GPU. A flat merge drowns RunPod rows, makes Region/Fast filters behave asymmetrically, and hides QuickPod's template-only image rule. Add provider chips, badge RunPod as "Managed pool", and warn when filters ignore/exclude a provider.

---

### 2. Security (B5)

First (**VERIFIED**): the studio is currently **single-tenant**—all `AITK_GITHUB_USERS` share one DB, all provider keys, and `/reveal` (`session/github.go:224-247`, `httpx.go:135`). If true multi-user isolation is planned, B5 is secondary to tenant separation.

Even for single/trusted operators, B5's denylist misses major container-hijack vectors:
- **SSH backdoor** (**VERIFIED**): `docker/start.sh:13-17` writes `PUBLIC_KEY` to `~/.ssh/authorized_keys` and starts `sshd`.
- **Unescaped bash injection** (**VERIFIED**): `docker/start.sh:56` matches `^RUNPOD_|^PATH=|^_=` and writes unescaped `export K="V"` to `/etc/rp_environment`; `_` passes `^[A-Z_][A-Z0-9_]{0,63}$`!
- **Node/Prisma RCE** (**VERIFIED**): `ui-go/docker/start-go.sh:9` runs `npx prisma db push` before `aitk-server` — missing `NODE_OPTIONS`, `NODE_PATH`, `NPM_CONFIG_*`, `PRISMA_*`, `DATABASE_URL`.
- **Server control vars** (**VERIFIED**): `AI_TOOLKIT_*` (`AI_TOOLKIT_ROOT`, `AI_TOOLKIT_GO_DB`, `AI_TOOLKIT_UI_DIR`, `AI_TOOLKIT_DB_JOURNAL_MODE`), `AITK_PUBLIC_URL`, `AITK_ALLOWED_HOSTS`, `AITK_GITHUB_*`, `AITK_STUDIO_*`, `AITK_BOOTSTRAP`, `AITK_IMPORT_*`, `AITK_REMOTES`, `AITK_S3_*`, `AITK_HF_*`, `AITK_NOTIFY*`, `AITK_SYNC_*`, `AITK_AUTO_*`, `AITK_ORCHESTRATOR_PIN`, `OSTRIS_CLOUD_*`, `OPEN_BUTTON_PORT`.
- **Shell/libc/TLS/proxy** (**INFERRED**): `BASH_ENV`, `ENV`, `SHELL`, `IFS`, `GCONV_PATH`, `LOCPATH`, `HOSTALIASES`, `TMPDIR`, `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `GIT_SSH_COMMAND`.

Prefer an expanded prefix allow-list (`HF_*`, `WANDB_*`, `TORCH_*`, `PYTORCH_*`, `NCCL_*`, `OMP_*`, `DIFFUSERS_*`, `ACCELERATE_*`, `TRITON_*`, `TZ`, safe `AITK_*`) over an open denylist.

---

### 3. Unsettled (most important first)

1. **Tenant model**: Single-operator vs multi-user ownership of profiles, keys, and `/reveal`.
2. **Ephemeral worker persistence**: Where C3 snapshots and C4 outcomes live once a GPU worker terminates (must sync to `portable.Manifest` or wait for orchestrator storage).
3. **Cross-provider profile compatibility**: Handling QuickPod's `template_id`, QuickPod's strict env charset, and Vast's 256-char value cap when launching a saved profile.
4. **Provider key UX**: Where add/test/reveal/remove keys live once `CreateGpuServer` is deleted.
5. **Offer + recommend rate-limit budget**: Coordinating `/offers` and `hosts/recommend` under Vast's 10/min search cap.

---

### 4. Missed in `loraboard` (worth porting for image LoRAs)

1. **Zoom/pan/keyboard sample viewer + prompt-across-steps comparison** (`loraboard/web/src/components/ImageViewer.tsx`, `SampleGallery.tsx` vs `ui-go/studio/src/pages/RunView.tsx:316-331`, **VERIFIED**): `RunView`'s lightbox has no zoom, pan, or arrow-key stepping, and only groups by step—not by prompt across steps, which is how users spot facial overtraining and pick `chosen`.
2. **Aspect-ratio bucket distribution** (`loraboard/control/internal/datasets/ingest.go`, **VERIFIED**): `photocheck` flags extreme ratios (`FlagAspect`) but doesn't summarize portrait/square/landscape counts to catch framing bias before training.
