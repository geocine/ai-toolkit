Claude (fresh general-purpose subagent) answer, copied from its hand-back.

D1 AMEND: name upsample prompts (callScriptStream on the worker), prompt box editor, AddSingleImageModal/SampleControlImage (POST /api/img/upload), GPU-id select; keep/drop and which server for each.
D2 AMEND: copy ui/src + extensions_built_in into both studio Docker stages; shim @/helpers/basic and @/utils/basic; dedupe react; convert data-only fallback to a ModelArch or handleModelArchChange returns early.
D3 AMEND: Preset.defaults beside base is two sources of truth (derive from base, keep subject/promptSets); withSubject must not destroy per-sample overrides; buildConfig binds only datasets[0].
D4 ACCEPT+: preset-page diff baseline = jobConfig.ts + arch.defaults; RunView needs "Duplicate as new run".
D5 AMEND: scroll-spy over one pane, not one section at a time; "N hidden values set" with clear; a declarative field registry is the real port.
D6 AMEND: normalise [${i}]/[x]; check against the registry; snapshot test of handleModelArchChange across arch pairs.
D7 REJECT: arch switch on an existing config and job-type switch are new capabilities; add templates.switch (goja, same utils.ts).
D8 AMEND: studio-api image has no toolkit checkout, so check only runs on a worker; show "checked on X / not checked"; re-check at launch.
UX: sticky top bar (arch, job type, Form|YAML|Diff, search, check chip); "Run" card of knobs plus pinned "Changed from preset (N)"; collapsed sections with one-line summaries; arch-added fields badged; modelNotes callout in Model; sticky footer with problems count.
Blockers: Docker context 95%; process in helpers/basic 90%; react resolution from ui/src 75%; tsc strictness 60%; Tailwind/Link styling 90%; react-icons.
Unsettled: worker-local paths in presets (control images, extra datasets); which server serves check/upload with none online; Preset.defaults fate; version skew; migrateJobConfig on import; MCP switch op; Settings links.
