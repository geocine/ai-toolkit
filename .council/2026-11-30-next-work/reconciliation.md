# Reconciliation — round 1 (2026-11-30)

Weights (user's): Claude 2, Gemini 2, Codex 1, Grok 1 (total 6).

| Item | Claude (2) | Codex (1) | Grok (1) | Gemini (2) | Outcome |
| --- | --- | --- | --- | --- | --- |
| A1 Rent page | amend | amend | amend | amend | Amended (below) |
| A2 Image | amend | amend | amend | amend | Keep auto image row; only custom image behind Advanced; QuickPod shows template image read-only |
| A3 Fetching | accept | amend | accept | amend | Fetched-at + Refresh, debounce, client-side sort; uncached quote at launch |
| B1 Name | accept | accept | accept | accept | "Launch profiles" |
| B2 Storage | amend | amend | amend | amend | Add template_id, gpu_count, self_destroy_key; default id in settings; PATCH keeps omitted secrets; validate env per provider at save |
| B3 Override | amend | amend | amend | amend | Presence-aware decode: request key > profile > server default |
| B4 Default | amend | amend | amend | accept | Synthetic read-only "AI Toolkit defaults" entry (not a DB row) = 5/6 for a built-in; user default id in settings |
| B5 Env names | amend (allow prefix) | **reject** | amend (denylist) | amend (allow prefixes) | Keep an allow-list (5/6). Add WANDB_*, USER_*, PYTORCH_CUDA_ALLOC_CONF. Close holes inside AITK_* (bootstrap, remotes, import, S3/HF, public URL, allowed hosts, GitHub, notify) and HF_ENDPOINT |
| B6 Picker | accept (panel) | amend (before search) | accept (panel) | amend (rail top) | Tie 3–3; broken on the facts all four raised: image/disk/cloud change prices and fit, so the picker sits at the top of the rail |
| C1 Skip doctor | accept | accept | accept | accept | Skip |
| C2 Bulk captions | **reject** | amend | amend | **reject** | Endpoint exists (verified): add prefix/suffix ops to captions/fix + toolbar; no regex on toolbar |
| C3 Snapshot | amend | **reject** | amend | amend | Capture at each attempt start into fork state + portable job manifest; label "Dataset at start". Codex's immutable versions recorded as dissent |
| C4 Rating | amend | amend | amend | amend | Separate from chosen, clearable, timestamped, allowed on stopped/error; durable in portable manifest |
| C5 Defer | accept | accept | accept | accept | Defer |
| D1 Order | amend | amend | amend | amend | C2 → B server → A with profiles → C3+C4 together (4/6 for C2 and B first) |

## A1 as amended
- Use `/v1/hosts/recommend` (verified route), offers per provider in parallel; a failed provider is a note.
- Disk, GPU count, RunPod cloud and the profile live in the rail; changing them refetches (they change prices).
- Add `speed` (GPU-table speed) to the Offer JSON so sorting needs no TS copy of the table.
- RunPod rows labelled as a GPU type, host chosen at launch; no region filter (RunPod location is always empty, region is not a query param).
- Provider chips. Key setup, QuickPod template picker and setup guides stay reachable on the page.
- Keep the modal until the page reaches parity; then route the buttons to the page.

## Verified by the author (re-read)
- captions/fix exists with ops ensure_trigger | fix_trigger_case | replace | fill_missing | strip (datasets_captions_check.go:128).
- Quote cache 30 s (quote.go:15); `/v1/hosts/recommend` (v1recommend.go:36); start.sh writes PUBLIC_KEY to authorized_keys; Vast searchBurst = 10; secret redaction only for len ≥ 8 (service.go:689).

## Calls made alone (unreviewed)
- B5 exact added prefixes (WANDB_*, USER_*, PYTORCH_CUDA_ALLOC_CONF) and the exact AITK_* deny list.
- Tightening AITK_* is a behaviour change for anyone passing those names today.

## Unsettled (for the user)
1. Tenant model: every signed-in user shares keys, profiles and reveal (all four raised it). Built as a trusted-team studio.
2. Sample viewer: zoom/pan/keys and prompt-across-steps compare (Gemini); sample prompt/seed metadata (Codex).
3. Aspect-ratio distribution summary (Gemini); style-run skipping trigger flags (Claude).
4. Vast search budget (10/min) across offers + recommend.

## Applied (commits on studio)
- C2 0eb6849: prefix/suffix ops on captions/fix + bulk editor (preview, then apply; no regex on the toolbar).
- B 9e5391a, 8d10734: launch profiles (server, presence-aware merge, allow-list + steersData denylist inside it, page, picker); QuickPod templates filtered to AI Toolkit ones.
- A 4447a99: Rent a GPU as a full page (same form as the dialog: parity kept; the merged cross-provider list is not built yet).
- C3+C4 25cdd14: datasets_at_start, chosen and outcome in the portable manifest; studio can rate runs on storage.

## Not done from the amendments (open)
- A1: merged cross-provider offer list with provider chips, speed on Offer, "fetched N min ago" refresh; uncached quote at launch.
- B2: env validated per provider at save is a warning, not per-provider blocking; ownership model unchanged (trusted team).
