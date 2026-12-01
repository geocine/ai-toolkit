# Reconciliation: studio job editor (round 1)

Weighting carried from the user's council instruction: Claude 2, Gemini 2, Codex 1, Grok 1.

| Item | Claude | Codex | Grok | Gemini | Outcome |
| --- | --- | --- | --- | --- | --- |
| D1 Scope | amend | amend | amend | amend | Job editor incl. upsample, prompt box, sampleTags, recovery-adapter qtypes, gateUrl, control-image upload, JSONC import, edit/clone. Generate + Settings deferred (named). Grok wanted upsample/prompt box out: outvoted 5-1. |
| D2 Arch source | amend | amend | amend | amend | Build-time bundle kept (no worker JS in studio origin). Both Docker stages get ui/src + extensions_built_in; process/isMac shim; react dedupe; upstream files outside studio tsc; scoped CSS for notes; Link/img/react-icons shims. Unknown-to-bundle archs: data-only entry converted to ModelArch, flagged; /v1/templates gains gate_url, sample_tags, has_multi_line_prompts, recovery adapters, has_custom_options. |
| D3 One state | amend | amend | amend | amend | One JobConfig; multi-key actions (rank writes alpha only while equal); arch/job-type via upstream functions; drafts migrate k -> config; Preset.defaults recomputed from base on save; wizard binds datasets[0] only; subject swap replaces prompt text only. |
| D4 Where | accept+ | amend | amend | amend | Preset editor on its own route; wizard "All settings" with wizard-owned fields (name, trigger, dataset[0]) two-way bound; RunView: "Use as new run". |
| D5 Layout | amend | amend | amend | amend | Unanimous: scroll-spy rail over one scrolling pane, not one section at a time. Rail = upstream cards (Job, Model, Quantize, Multistage, Target, Slider, Save, Training, Validation, Advanced, Datasets, Sample). Search across fields, "Changed only", per-field dot + reset, hidden-values notice. |
| D6 Drift | amend | amend | amend | amend | Behavioural fixtures (arch x job-type transitions) + normalised path coverage + option-list drift. |
| D7 MCP | reject | amend | accept | amend | Weighted 5-1 for a new op: templates.switch (arch / job type on an existing config, goja, same utils.ts). |
| D8 Validation | amend | reject | amend | amend | Launch gate stays /v1/jobs/preflight. templates.check best-effort, shown as "checked on X" / "not checked". validate() respects disabled sections (slider has no trigger). |

## Calls made alone while reconciling (unreviewed)
- Editor route widens to 1280 px (Gemini) vs stay at 1080 (Grok); Codex/Claude silent. Tie broken toward 1280 on the editor route only.
- Control / validation images: uploaded to the target GPU server (worker path), and a preset holding such paths is marked as tied to that server. Copying them through the studio is left for later.

## Unsettled (for the user)
1. Portable control/validation media (studio-held, copied at launch like datasets).
2. Generate page and Settings page in a later round.
3. Version skew between studio bundle and worker image beyond the "unknown arch" flag.
4. YAML comments are lost on round-trip.
