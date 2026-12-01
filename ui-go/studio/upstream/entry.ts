// Upstream ai-toolkit's job-editor definitions, compiled into the studio at
// build time (vite.config.ts resolves `@/` to ui/src and swaps the few
// modules a browser outside Next cannot run for ./shims). Nothing here is
// fetched from a GPU server: the studio page holds provider keys and server
// tokens, so it never evaluates code a rented machine sends.
//
// This folder sits outside src/ on purpose: the studio's strict tsc does not
// check upstream's sources. src/upstream/upstream.d.ts declares what the
// studio uses, and tests/upstream-drift.test.mjs keeps the two honest.
import type { ModelArch } from '@/app/jobs/new/options';

export { quantizationOptions, defaultQtype, jobTypeOptions, groupModelOptions } from '@/app/jobs/new/options';
export { defaultJobConfig, defaultDatasetConfig, defaultSliderConfig, defaultCompileOptions, migrateJobConfig } from '@/app/jobs/new/jobConfig';
export { handleModelArchChange } from '@/app/jobs/new/utils';
export { setNestedValue } from '@/utils/hooks';
export { tagsToObj, objToTags } from '@/utils/basic';
export { getDoc } from '@/docs';
export { getGenerateDefaults } from '@/app/jobs/new/options';
export { defaultInferenceJobConfig } from '@/helpers/inferenceJobConfig';
export { readEngineFrames, payloadToFloat32, latentToImage } from '@/utils/engineStream';

// Each package's ui.tsx (AI_TOOLKIT_UI_MODELS), built-in first, then the
// user's own extensions/: a later module replaces a built-in entry of the
// same name, as upstream's loader does (ui/src/extensions/modelArchs.ts).
const builtIn = import.meta.glob<{ AI_TOOLKIT_UI_MODELS?: ModelArch[] }>('../../../extensions_built_in/*/ui.{tsx,ts,jsx,js}', { eager: true });
const user = import.meta.glob<{ AI_TOOLKIT_UI_MODELS?: ModelArch[] }>('../../../extensions/*/ui.{tsx,ts,jsx,js}', { eager: true });

const byName = new Map<string, ModelArch & { source: string }>();
export const archErrors: string[] = [];
const byFile = (m: Record<string, unknown>) =>
  Object.keys(m)
    .sort()
    .map(f => [f, m[f]] as const);
for (const [file, mod] of [...byFile(builtIn), ...byFile(user)] as [string, { AI_TOOLKIT_UI_MODELS?: ModelArch[] }][]) {
  const source = file.replace(/^(\.\.\/)+/, '').replace(/\/ui\.\w+$/, '');
  const list = mod.AI_TOOLKIT_UI_MODELS;
  if (!Array.isArray(list)) {
    archErrors.push(`${source}: must export an AI_TOOLKIT_UI_MODELS array`);
    continue;
  }
  for (const a of list) {
    if (a && typeof a.name === 'string' && typeof a.label === 'string' && typeof a.group === 'string') byName.set(a.name, { ...a, source });
    else archErrors.push(`${source}: an entry needs string name, label and group`);
  }
}

export const modelArchs = [...byName.values()].sort((a, b) => a.label.localeCompare(b.label, undefined, { sensitivity: 'base' }));
