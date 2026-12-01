I'll review the decision sheet against the repo as written, starting with the council process and the files each decision depends on.

The brief is the review itself, so I will read the editor, studio, and template code it depends on and attack each decision from those files.

## D1 — AMEND

The inventory is shorter than the editor it claims to match. In scope, and missing from the list: `sampleTags` (audio prompts are tagged fields, not plain strings), per-sample control images as bytes, and the import rewrite. Explicitly out of this round: the upsample modal, the prompt-box editor, and the GPU picker.

Dataset rows must bind studio datasets. Upstream's control is a worker folder string; the wizard already sends a studio dataset and sets `folder_path` from that.

```65:65:ui/src/app/jobs/new/page.tsx
parsed.config.process[0].training_folder = settings.TRAINING_FOLDER;
```

Import has to apply the worker training folder the same way. Do not take a Settings page to do it. **VERIFIED**

## D2 — AMEND

Do not mount a data-only catalog entry as a live form. `customModelSelectOptions` write real keys (`model_kwargs.rgba`, guidance loss). A form without them saves a config that looks complete and is wrong. Unsupported arch: YAML only, labeled unsupported.

Build-time bundling is workable. The Go templates engine already bundles this graph and stubs `react` / `next` / `react-icons`.

```182:184:ui-go/internal/templates/templates.go
// bare package imports (react, next/..., @scope/pkg): stubbed
b.OnResolve(api.OnResolveOptions{Filter: `^([^./@]|@[^/])`}, func(a api.OnResolveArgs) (api.OnResolveResult, error) {
```

Studio must render, not stub. Concrete gaps: `migrateJobConfig` calls `isMac()` → `process.platform` (`jobConfig.ts` ~163; Go sets `process` on the VM, Vite will not); `docs.tsx` imports `react-icons/io5`, which studio does not depend on; `diffusion_models/ui.tsx` uses `<Link href="/settings">` and Tailwind classes (`text-blue-400`, `space-y-2`) and studio has no Tailwind and no `/settings`; `docs.tsx` embeds `<img src="/imgs/diff_guidance.png">`. Shim `process`, shim the icon, render notes as HTML with dead settings links turned into text. `server.fs.allow` for `ui/src` and `extensions_built_in` is config, not a blocker. Confidence 85% it bundles once those shims exist; confidence 55% `tsc --noEmit` fails first (`noUnusedLocals`, no `@/` paths, `include` is only `src`). **VERIFIED**

Refusing to eval worker `ui.tsx` in the studio origin is right. The studio page already holds the worker token (`studio/src/lib/api.ts`).

## D3 — AMEND

One `JobConfig` is right, and `buildConfig` cannot keep running after the form exists.

```260:263:ui-go/studio/src/lib/presets.ts
p.network = { ...(p.network ?? {}), linear: k.rank, linear_alpha: k.rank };
if ((p.network.type ?? '').toLowerCase() === 'lokr') p.network.lokr_factor = k.lokrFactor;
p.model = { ...(p.model ?? {}), low_vram: k.lowVram };
p.sample = { ...(p.sample ?? {}), sample_every: k.sampleEvery, samples: k.prompts.filter(s => s.trim()).map(prompt => ({ prompt })) };
```

"Each knob is a get/set on a path" is wrong for rank. The upstream control writes two keys:

```616:619:ui/src/app/jobs/new/SimpleJob.tsx
onChange={value => {
  console.log('onChange', value);
  setJobConfig(value, 'config.process[0].network.linear');
  setJobConfig(value, 'config.process[0].network.linear_alpha');
}}
```

Write both only while they are equal; if YAML set a different alpha, the knob must not clobber it. Arch changes go through `handleModelArchChange`. Job-type changes call `onActivate` / `onDeactivate` (`options.tsx` adds and deletes `slider`). Custom options and those functions all need `setNestedValue`, including delete-on-`undefined` (`hooks.tsx` ~69). Ship this in the same change as D4. **VERIFIED**

## D4 — AMEND

Three hosts, one editor, but three save targets. Preset save writes `base` and strips machine paths (`folder_path`, `training_folder`). The wizard writes the draft. Run view writes nothing.

`presetId` exists only on the wizard draft (`NewRun.tsx`), not on the job. "Differs from preset" is wizard-only, against `preset.base` at draft time. A preset with no server still has to be editable (D8). **VERIFIED**

## D5 — AMEND

Ship a scroll-spy, not one section at a time. This user lives in Network + Training + Samples and needs rank next to learning rate. One section hides that, and it hides the mutual exclusion of diff-output and blank-prompt preservation.

The rail list does not match the cards. Upstream cards are Job, Model, Quantize / Compile, Multistage, Target, Slider, Save, Training, Validation, Advanced, Datasets, Sample (`SimpleJob.tsx`). Regularization is a group inside Training, not a card. Slider and Multistage are cards. Job type hides sections too, not only the arch:

```168:175:ui/src/app/jobs/new/options.tsx
value: 'diffusion_trainer',
label: 'LoRA Trainer',
disableSections: ['slider'],
...
disableSections: ['trigger_word', 'train.diff_output_preservation'],
```

Hidden from the form, not from search. A search hit on a disabled field says "not used by this arch / job type". Changed state is a 6px dot (DESIGN already specifies dots, not a one-sided border). Rail count, reset on the field. Under 768px the rail is a select. Stay inside the 1080px content width (`DESIGN.md` Layout).

Above the fold: name, arch, job type, trigger, then Network and Training. Conditional blocks unmount when the arch or job type drops them; if the scroll target vanishes, land on Model. Sticky footer: Save preset, or Use for this run. **VERIFIED**

## D6 — AMEND

A string scrape will both miss and rubber-stamp. Misses:

```549:549:ui/src/app/jobs/new/SimpleJob.tsx
setJobConfig((defaultCompileOptions as any)[key], `config.process[0].model.${key}`);
```

and `setJobConfig(kwargs, "config.process[0].model.model_kwargs")` in `diffusion_models/ui.tsx`. Importing upstream files makes "studio contains this path" pass without a studio control.

Assert against a fixture: for each arch and both job types, walk `defaults` keys plus every path a headless driver can fire from `customModelSelectOptions` and `handleModelArchChange`, and require a studio binding or an ignore line with a reason. `DisableableSections` are not paths. **VERIFIED**

## D7 — ACCEPT

`templates.check`, `templates.list`, `jobs.preflight`, dataset routes, and file routes already exist (`ops.go`). No new route. Control images go through those. A new route is a new decision, not an implementation escape hatch. **VERIFIED**

## D8 — AMEND

`Check` is the wrong launch gate. It only reports ignored keys, and it skips processes with no train and no model section:

```30:33:ui-go/internal/templates/check.go
// Check reports keys the trainer ignores: at the process level or in a
// section whose class does not read them ...
// Processes without a train or model section (generate, extract, ...) are not checked.
```

Launch already posts `/v1/jobs/preflight` (`NewRun.tsx` ~1942). Keep that as the launch gate. Use `templates.check` on the chosen worker for inline ignored-key marks. Preset save with no worker: run check only if a worker is connected; otherwise say it was not checked.

`validate()` is knob-only and rejects an empty trigger (`presets.ts` ~272). Concept slider disables the trigger. Extending that function unchanged will block a legal job. **VERIFIED**

## UX

Scroll-spy as in D5. One section at a time is worse for a preset-reuse user who dips into deep settings: the dip is "compare three sections", and the rail already provides the jump. The long upstream page is worse only because it has no search and no diff marks.

## Unsettled

1. Where control-image and validation-image bytes live (which dataset, which path the config stores).
2. Version skew: studio bundle newer than the worker, and the reverse, beyond the unsupported-arch rule.
3. Whether `linear_alpha` is shown in the knob row when it diverges.
4. `tsc` against the imported upstream program (not run here).
5. Multi-GPU `gpu_ids` on a rented machine.
6. YAML comment loss on the YAML tab.
