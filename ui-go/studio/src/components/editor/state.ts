// State for the job editor (JobEditor.tsx): one JobConfig, edited with
// upstream's own path setter so every multi-key action from upstream (arch
// switch, job type, custom model options) behaves exactly as in ai-toolkit.
import { useCallback, useRef, useState } from 'react';
import { defaultJobConfig, handleModelArchChange, jobTypeOptions, migrateJobConfig, modelArchs, setNestedValue, type ModelArch, type SetConfig } from 'virtual:aitk-upstream';
import type { JobConfig } from '../../lib/api';

export const P = 'config.process[0].';
export const clone = <T>(v: T): T => (v === undefined ? v : JSON.parse(JSON.stringify(v)));

/** The value at a dotted path (`config.process[0].train.lr`, `datasets[1].folder_path`). */
export function at(obj: unknown, path: string): any {
  let cur: any = obj;
  const re = /([^[.\]]+)|\[(\d+)\]/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(path)) !== null) {
    if (cur == null) return undefined;
    cur = cur[m[1] !== undefined ? m[1] : Number(m[2])];
  }
  return cur;
}

/** Applies upstream-style writes in order to a copy (what a burst of setJobConfig calls does). */
export function applyWrites(cfg: JobConfig, run: (set: SetConfig) => void): JobConfig {
  let next = cfg;
  run((value, key) => {
    next = setNestedValue(next, value, key);
  });
  return next;
}

/**
 * The config being edited, with upstream's setter. Writes are functional, so a
 * handler that calls set() several times composes them like upstream's
 * useNestedState does. `replace` swaps the whole config (YAML, import).
 */
export function useJobConfig(initial: JobConfig, onChange?: (c: JobConfig) => void) {
  const [cfg, setCfg] = useState<JobConfig>(initial);
  const cb = useRef(onChange);
  cb.current = onChange;
  const set: SetConfig = useCallback((value, key) => {
    setCfg(prev => {
      const next = setNestedValue(prev, value, key);
      cb.current?.(next);
      return next;
    });
  }, []);
  const replace = useCallback((next: JobConfig) => {
    setCfg(next);
    cb.current?.(next);
  }, []);
  return { cfg, set, replace };
}

export const archOf = (cfg: JobConfig, archs: ModelArch[] = modelArchs) => archs.find(a => a.name === cfg.config.process[0]?.model?.arch);
export const jobTypeOf = (cfg: JobConfig) => jobTypeOptions.find(j => j.value === cfg.config.process[0]?.type);

/** Sections the arch and the job type switch off (upstream's disableSections). */
export function disabledFor(arch: ModelArch | undefined, cfg: JobConfig): string[] {
  return [...(arch?.disableSections ?? []), ...(jobTypeOf(cfg)?.disableSections ?? [])];
}

/** Switches arch the way upstream's form does: its defaults, datasets and sections. */
export function switchArch(cfg: JobConfig, to: string, archs: ModelArch[] = modelArchs): JobConfig {
  const from = cfg.config.process[0]?.model?.arch;
  // upstream returns early when the current arch is unknown: start from its default arch then
  const known = archs.some(a => a.name === from);
  const base = known ? cfg : setNestedValue(cfg, defaultJobConfig.config.process[0].model.arch, `${P}model.arch`);
  const fromName = known ? from : defaultJobConfig.config.process[0].model.arch;
  return applyWrites(base, set => handleModelArchChange(archs, fromName, to, base, set));
}

/** Switches job type with upstream's onDeactivate / onActivate (slider config in and out). */
export function switchJobType(cfg: JobConfig, to: string): JobConfig {
  let next = clone(cfg);
  const current = jobTypeOptions.find(o => o.value === next.config.process[0].type);
  if (current?.onDeactivate) next = current.onDeactivate(next);
  const option = jobTypeOptions.find(o => o.value === to);
  if (option?.onActivate) next = option.onActivate(next);
  next.config.process[0].type = to;
  return next;
}

/** Upstream's new-job form after picking `arch`: the baseline for "changed" on a preset. */
export function upstreamDefaults(arch: string | undefined): JobConfig {
  const base = migrateJobConfig(clone(defaultJobConfig));
  if (!arch || arch === base.config.process[0].model.arch) return base;
  return switchArch(base, arch);
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
const same = (a: unknown, b: unknown) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
export const sameValue = same;

/**
 * Leaf paths that differ between two configs (`config.name`, then paths under
 * config.process[0] written without that prefix: `train.lr`). Arrays of
 * objects (datasets, samples) compare per item; other arrays as one value.
 */
export function changedPaths(base: JobConfig | null, cur: JobConfig): string[] {
  if (!base) return [];
  const out: string[] = [];
  if (!same(base.config.name, cur.config.name)) out.push('config.name');
  const walk = (a: unknown, b: unknown, p: string) => {
    if (isObj(a) || isObj(b)) {
      const ao = isObj(a) ? a : {};
      const bo = isObj(b) ? b : {};
      for (const k of new Set([...Object.keys(ao), ...Object.keys(bo)])) walk(ao[k], bo[k], p ? `${p}.${k}` : k);
      return;
    }
    if (Array.isArray(a) && Array.isArray(b) && (a.some(isObj) || b.some(isObj))) {
      if (a.length !== b.length) out.push(p);
      for (let i = 0; i < Math.min(a.length, b.length); i++) walk(a[i], b[i], `${p}[${i}]`);
      return;
    }
    if (!same(a, b)) out.push(p);
  };
  walk(base.config.process[0], cur.config.process[0], '');
  return out;
}

export type SectionId = 'job' | 'model' | 'quantize' | 'multistage' | 'target' | 'slider' | 'save' | 'training' | 'validation' | 'advanced' | 'datasets' | 'sample' | 'other';

export const sectionTitles: Record<SectionId, string> = {
  job: 'Job',
  model: 'Model',
  quantize: 'Quantize and compile',
  multistage: 'Multistage',
  target: 'Target',
  slider: 'Slider',
  save: 'Save',
  training: 'Training',
  validation: 'Validation',
  advanced: 'Advanced',
  datasets: 'Datasets',
  sample: 'Samples',
  other: 'Other keys',
};

/** Where a changed path (from changedPaths) is edited in the form. */
export function sectionOf(path: string): SectionId {
  if (path === 'config.name' || path === 'trigger_word' || path === 'type') return 'job';
  if (/^model\.(quantize|qtype|quantize_te|qtype_te|compile|block_compile)$/.test(path)) return 'quantize';
  if (/^model\.model_kwargs\.train_(high|low)_noise$/.test(path) || path === 'train.switch_boundary_every') return 'multistage';
  if (path.startsWith('model.')) return 'model';
  if (path.startsWith('network.')) return 'target';
  if (path.startsWith('slider')) return 'slider';
  if (path.startsWith('save.')) return 'save';
  if (path.startsWith('train.validation_config')) return 'validation';
  if (/^train\.(do_differential_guidance|differential_guidance_scale|pool_datasets)$/.test(path)) return 'advanced';
  if (/^train\.(skip_first_sample|force_first_sample|disable_sampling)$/.test(path)) return 'sample';
  if (path.startsWith('train.')) return 'training';
  if (path.startsWith('datasets')) return 'datasets';
  if (path.startsWith('sample')) return 'sample';
  return 'other';
}

/** A changed path as the full setter path. */
export const fullPath = (p: string) => (p.startsWith('config.') ? p : P + p);
