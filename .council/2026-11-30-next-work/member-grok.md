I'll review the decision sheet against the studio code and loraboard, read-only, and return a verdict on each item.

The brief is a review of the author's own calls. I'll read the rent, env, secrets, and dataset code, then loraboard, before judging each item.

## A1 — AMEND

The page can replace the modal. The panel and the query have to keep what launch already requires.

The described panel drops QuickPod `template_id` (`Caps.TemplateRequired`; headless: "QuickPod needs `template_id`"), RunPod `cloud` and `gpu_count`, `self_destroy_key`, and the key step. `FindMachines.tsx`: "Add one under Create a GPU server".

Region is not an offers parameter. `offerQuery` takes `gpu`, `min_vram_gb`, `max_vram_gb`, `max_price`, `gpu_count`, `cloud`, `disk_gb`, `limit`, `image`, `model`, `show_all`, `fast`. Vast returns the cheapest 50 (`dph_total` ascending; 200 only when `gpu` is set). A client-side region chip filters that page. RunPod `Location` is always `""` ("RunPod picks the data center").

`Offer` has no speed. Speed is `gpupick.SpeedOf` (RTX 4090 = 1). RunPod reports no bandwidth (`ReportsInet: false`; "q.Fast changes nothing").

Keep parallel fetches, with a failed provider as a note. Filter with existing query params only, including `disk_gb` (it is in the 30s cache key and inside `price_per_hour`). Sort by price, or by the GPU-table speed. Pin `/v1/hosts/recommend`. Label RunPod rows as a GPU type. No region filter until a query param exists. **VERIFIED.**

## A2 — AMEND

Custom image stays behind Advanced. `image` is an offers query; `fit` is computed from it. Changing it re-fetches. A list filtered for the default worker image will 422 `image_blocked` on a custom image. **VERIFIED.**

## A3 — ACCEPT

The modal already fetches on `qKey`, not on a timer. `cacheTTL` is 30s (`quote.go`). Launch re-quotes and 409s over `max_price_per_hour`. **VERIFIED.**

## B1 — ACCEPT

`/v1/templates` is training configs. QuickPod templates are `/v1/providers/{kind}/templates`. **VERIFIED.**

## B2 — AMEND

Migration 8 is right (latest is 7, `sessions`). Plain SQLite matches `provision.key.<kind>`.

The column list cannot do B4 or a real launch. Keep the chosen id in `settings`, not an `is_default` column. Also store `template_id`, `gpu_count`, `self_destroy_key`. Do not send `cloud` to Vast or QuickPod. Reveal uses the same `guard()` as `revealKey` (POST, open-server guard, `Cache-Control: no-store`). **VERIFIED.**

## B3 — AMEND

`LaunchRequest` fields are plain values. After decode, an omitted string and `""` are the same, so "explicit fields override" cannot be implemented on that struct.

Decode with presence: absent keeps the profile, `null` or `""` clears. `offer_id`, `provider`, and `max_price_per_hour` stay required on the request. Apply the profile before `BuildEnv`. A name `BuildEnv` already set is still 422 ("env %s is already set by this launch's options"). **VERIFIED.**

## B4 — AMEND

A synthetic read-only row, not a seeded database row. The user's default is the settings key from B2. A launch with no profile keeps today's default image (`ghcr.io/geocine/aitoolkit-worker:latest`). **VERIFIED** for that default. **INFERRED** for the synthetic row.

## B5 — AMEND

Keep `reservedEnv` and `checkEnvLimits` in front of the new name pattern. Add to the denylist: `AITK_BOOTSTRAP`, `AITK_BOOTSTRAP_START`, `AITK_BOOTSTRAP_PREFETCH` (`bundle_bootstrap.go`: "imports each bundle once at boot and continues training"); `BASH_ENV`, `ENV`, `SHELLOPTS`, `BASHOPTS`, `NODE_OPTIONS`, `NODE_PATH`, `GLIBC_TUNABLES`; `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`; `SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `GIT_SSL_CAINFO`, `GIT_SSL_NO_VERIFY`; `PIP_INDEX_URL`, `UV_INDEX_URL`, `UV_EXTRA_INDEX_URL`; `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_ENDPOINT_URL` and `AWS_ENDPOINT_URL_*`.

`AITK_MODE` and `AI_TOOLKIT_AUTH` are already reserved. Leave `PYTORCH_CUDA_ALLOC_CONF` allowed. `HF_ENDPOINT` is already legal under today's `HF_*` rule. **VERIFIED** for bootstrap, reserved names, and `HF_*`. **INFERRED** for the AWS and CA names.

## B6 — ACCEPT

Picker on the launch panel. **VERIFIED** as placement only.

## C1 — ACCEPT

`photocheck` already grades, flags, sets aside, and checks identity. Loraboard's evaluators are simulated. **VERIFIED.**

## C2 — AMEND

Do not add `POST .../captions/bulk`. headless already has `POST /v1/datasets/{name}/captions/fix` with `ensure_trigger`, `fix_trigger_case`, `replace`, `fill_missing`, `strip`, and a preview when `apply` is omitted. Code-mode `datasets.fixCaptions` exists. `NewRun.tsx` already posts the trigger ops.

Add `prefix` and `suffix` on that route. `ensure_trigger` only prefixes when the trigger is absent. Put those controls on the captions step. **VERIFIED.**

## C3 — AMEND

A dataset manifest already exists and is the wrong snapshot. headless: `datasets/<name>/manifest.json` is `{files: [{path, sha256, size}]}`, written when the job starts, and the next sync of that name overwrites it. `portable.Manifest` stores dataset names only. Upstream's schema is never extended.

At start, when `scanDataset` hashes, copy that file list plus caption text onto the run: fork state for the run view, and a field on the job manifest so it survives `when_done=destroy`. Diff that copy against a fresh scan. A second walker will drift from the bytes that were pushed. Queue time is the wrong moment. **VERIFIED.**

## C4 — AMEND

`great|okay|poor` plus a note beside `chosen` (`job.chosen.<id>` in `state/jobs.go`) needs no new table. `DeleteJobState` must delete the rating key too.

That row dies with the worker database. `chosen` is not on `portable.Manifest`. Copy the rating into the job manifest in the C3 commit, or it is gone after destroy. **VERIFIED** that chosen is settings-only.

## C5 — ACCEPT

Face crops are in `photocheck/fix.go`. No edit-pair dataset flow in the studio. **VERIFIED** for crops. **INFERRED** for the missing edit flow.

## D1 — AMEND

Order A, B, C2, C4, C3. A is one commit only if that commit includes the A1 gaps. Deleting `CreateGpuServer.tsx` first drops QuickPod launches and key setup. C2 is an extension of `captions/fix`. Put C4's durable copy in the C3 commit. **VERIFIED.**

## Platform

(a) Arbitrary names, inside limits this server already enforces. Confidence high for the code, medium that the live APIs still match the comments. RunPod: 50 vars, 100000 characters total, no per-value cap (`EnvCountMax`, `EnvTotalMax`; the mock rejects a 51st). Vast: 256 per value, 32768 total, count undocumented. QuickPod: no count cap in `Caps`; names are already `^[A-Z_][A-Z0-9_]{0,63}$` and values `^[A-Za-z0-9._/:@%+=,-]*$` because they go through `sh -c` unquoted. `?` and `&` cannot appear.

(b) A merged price list is sound. A merged host list is not. Confidence high. RunPod `Offers` is "one offer per GPU type with stock", empty location, null reliability, no bandwidth. `gpupick.Rank` already compares them with GPU-table speed. Sorting raw `Offer` rows by bandwidth will not.

## Security

Not safe as written. GitHub allow-list and API keys share one database. Launch can already copy the HF token, S3 keys, and the provider key. The new hole is a profile setting `AITK_BOOTSTRAP` to an http URL on a machine that also holds that provider key. Proxy, CA, shell-startup, pip/uv index, and AWS credential names are the rest. Secret values in SQLite match `provision.key.*`. They still land in the container environment, and QuickPod puts env in `docker_options`.

## Unsettled

1. Rating and snapshot after the worker is destroyed. Worker settings are not enough.
2. Absent versus empty on profile override, and the real column list (`template_id`, `gpu_count`, `self_destroy_key`).
3. List price depends on `disk_gb`, `cloud`, and `gpu_count`. The rail has to own them.
4. A profile must not store an offer id. Vast host ids go away.
5. `captions/fix` `replace` accepts regex. Leave regex off the toolbar.
6. The built-in image profile cannot supply QuickPod `template_id`.
7. `copy_notify` and a profile `AITK_NOTIFY` collide. `BuildEnv` rejects a name it already set.

## Loraboard

Do not port the evaluators or the readiness score. The dataset manifest in `internal/portable` is the piece the sheet treats as new. Extend that. Nothing else in `control/internal/datasets` is ahead of `photocheck` for face LoRAs.
