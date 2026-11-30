# Claude (fresh general-purpose subagent) — round 1

Verdicts: A1 AMEND, A2 AMEND, A3 ACCEPT, B1 ACCEPT, B2 AMEND, B3 AMEND, B4 AMEND, B5 AMEND, B6 ACCEPT, C1 ACCEPT, C2 REJECT (as written), C3 AMEND, C4 AMEND, C5 ACCEPT, D1 AMEND.

- A1: offers aren't uniform. RunPod rows are GPU types with no host (Location "" = provider picks; hostfit DiskGB 0 = chosen at launch). Price includes the queried disk and RunPod cloud, so disk / GPU count / cloud belong in the filter rail and refetch. Mark RunPod rows "host chosen at launch", host-only filters show them as unknown. QuickPod template picker in the rail (offers judged against the template image). Speed sort needs gpupick speed: add `speed` to Offer JSON or use /v1/hosts/recommend; don't copy the speed table to TS. Keep the modal until parity. VERIFIED
- A2: no single image; images.recommend picks per host, QuickPod template sets it. Keep the auto image row; only "Change image…" goes behind Advanced. VERIFIED
- A3: add "fetched N min ago, refresh" and auto-refetch after 5 min idle. INFERRED
- B1 ACCEPT. VERIFIED
- B2: drop `cloud` from profiles (it's an offer filter). Resolve copy_remote at launch with a clear error if deleted. Add quickpod_template_id. Validate env values against every provider's limits at save time (QuickPod charset, Vast 256). VERIFIED
- B3: LaunchRequest bools (CopyHFToken, CopyNotify, SelfDestroyKey) can't distinguish false from absent: use *bool/*int or raw-key merge. Profile applied first, then the when_done default. VERIFIED
- B4: drop the built-in row; "no profile" is the defaults; store default_profile_id as a setting. VERIFIED
- B5 (security): all signed-in users share keys, so denylist is foot-gun protection; new risk is a shared profile as confused deputy (HTTPS_PROXY exfiltrates S3/HF creds). Missing from denylist: HTTP(S)_PROXY, ALL_PROXY, NO_PROXY, SSL_CERT_FILE/DIR, REQUESTS_CA_BUNDLE, CURL_CA_BUNDLE, BASH_ENV, ENV, SHELL, IFS, PROMPT_COMMAND, GLIBC_TUNABLES, GCONV_PATH, MALLOC_*, GODEBUG, AI_TOOLKIT_*, MODELS_PATH, OSTRIS_CLOUD_*, CUDA_HELPER, OPEN_BUTTON_*, JUPYTER_*, PORTAL_CONFIG, PUBLIC_KEY, SSH_*, TMPDIR, NCCL_*, TORCH_*/PYTORCH_*. Existing hole: HF_ENDPOINT can send HF_TOKEN anywhere — deny it when copy_hf_token. Preferred: keep allow-list and add a USER_* (or X_*) prefix.
- C1 ACCEPT; check photocheck flags images below training resolution. INFERRED
- C2 REJECT: POST /v1/datasets/{name}/captions/fix already exists (ensure_trigger, fix_trigger_case, replace, fill_missing, strip; preview unless apply; op fixCaptions; used in NewRun.tsx). Instead add prefix/suffix ops + missing toolbar buttons. VERIFIED
- C3: datasets/jobs live on the worker (studio API refuses /v1/datasets, /v1/jobs writes); destroy-when-done loses the worker DB. Portable sync already writes datasets/<name>/manifest.json {files:[{path,sha256,size}]} per dataset name (overwritten). Write per-run jobs/<job>/manifest.json datasets:[...] at each attempt start (captions .txt sha covers them); diff from that. VERIFIED
- C4: chosen is a worker setting job.chosen.<id>; rated runs are usually on destroyed machines. Put rating (and chosen) in the portable job manifest on the remote, with a studio-side cache. VERIFIED
- C5 ACCEPT.
- D1: C2 delta → B server → A → C3 → C4 (C3/C4 share per-run portable metadata). Don't reserve migration numbers. VERIFIED

Platform: RunPod env JSON map, EnvCountMax 50, total 100000, launch uses ~22 → ~28 left (high). Vast EnvValueMax 256, total 32768 (medium). QuickPod names regex same as B5, value charset strict (high). Merged list sound only with A1 amendments (high).

Unsettled: per-run data location with disposable workers; profile ownership/secret reveal across users + audit; QuickPod in profiles and merged list; rotation/deletion of referenced remote/key; offer count/pagination and RunPod secure/community; when to delete the modal.

loraboard: little; per-LoRA-type rules (missing_trigger only for face) — a "style" run type skipping trigger flags. Low priority.
