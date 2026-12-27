// Generate: inference on a GPU server with upstream's resident inference
// engine (extensions_built_in/inference_engine), at parity with upstream's
// Generate page (ui/src/app/generate/page.tsx): start/stop the engine, any
// model arch with its generate defaults, LoRAs, live latent previews,
// reattach after a reload, cancel, results history. The stream reader and
// the per-arch defaults are upstream's own code, compiled in.
import { Check, ChevronDown, ChevronRight, Cloud, CloudCheck, CloudUpload, Loader2, OctagonX, Play, Plus, Sparkles, Square, Trash2, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  defaultInferenceJobConfig,
  getGenerateDefaults,
  latentToImage,
  modelArchs,
  objToTags,
  payloadToFloat32,
  readEngineFrames,
  tagsToObj,
  type GenerateDefaults,
  type PreviewInfo,
} from 'virtual:aitk-upstream';
import { Select } from '../components/Select';
import { NumberInput } from '../components/NumberInput';
import { ErrorNote, PageHeader, useLoad } from '../components/ui';
import { call, get, mediaUrl, post, url, type Items, type Job, type Server, type SystemInfo } from '../lib/api';
import { addImage, getLora, imgSrc, listLoras, listStacks, loraFileName, useCollectionRemote, type CollectionLora } from '../lib/collection';
import { useStudio } from '../lib/context';
import { fetchInto } from '../lib/copy';
import { bytes } from '../lib/format';
import { href } from '../lib/route';
import { LoraLibrary, type LoraPick } from '../components/LoraLibrary';

interface EngineRow {
  jobId: string;
  jobName: string;
  gpuIds: string;
  status: string;
  ready: boolean;
}
interface EngineStatus {
  running: boolean;
  engine: EngineRow | null;
  engines: EngineRow[];
}
interface Health {
  current?: { request_id: string; arch: string; step?: number; total_steps?: number } | null;
  active?: { arch: string; model?: { name_or_path?: string } } | null;
  vram?: { used: number; total: number } | null;
  /** this GPU has a kreata build (Krea 2 in Rust); worker images before it omit this */
  kreata?: boolean;
  /** worker kreata backend supports Krea 2 Raw (--checkpoint raw) as well as Turbo */
  kreata_raw?: boolean;
}
interface ResultItem {
  request_id: string;
  path: string;
  seconds?: number;
  steps?: number;
  kind: string;
  ext: string;
  seed: number;
  width: number;
  height: number;
  prompt: string;
  arch: string;
  /** where it was backed up (Back up): the gallery */
  backed?: string;
  /** its copy in the gallery on the studio's storage (Back up) */
  stored?: { remote: string; key: string };
  /** deleted from the GPU server after it was kept: shown from storage */
  offServer?: boolean;
  /** the request that made it (model, LoRAs, sample settings) */
  settings?: { model: Record<string, any>; sample: Record<string, any> };
}
/** cid: the collection LoRA it was copied from */
type LoraItem = { path: string; name: string; strength: number; disabled?: boolean; cid?: string };

// upstream's inference qtype choices (the engine defaults to convrot8)
const qtypeOptions = [
  { value: 'convrot8', label: 'ConvRot 8-bit' },
  { value: 'float8', label: 'Float8' },
  { value: 'qfloat8', label: 'Quanto float8' },
  { value: 'nvfp4', label: 'NVFP4' },
];

interface KreataOpts {
  dbcache?: boolean;
  dbcache_threshold?: number;
  dbcache_blocks?: number;
  dbcache_tail_blocks?: number;
  dbcache_warmup?: number;
  dbcache_cooldown?: number;
  dbcache_max_consecutive?: number;
  cfg_phase2?: boolean;
  cfg_phase2_sigma?: number;
  cfg_phase2_scale?: number;
  upscale?: 'auto' | 'off' | 'sega' | 'yarn';
}

const DEFAULT_KREATA_OPTS: Required<KreataOpts> = {
  dbcache: true,
  dbcache_threshold: 0.12,
  dbcache_blocks: 6,
  dbcache_tail_blocks: 0,
  dbcache_warmup: 4,
  dbcache_cooldown: 2,
  dbcache_max_consecutive: 2,
  cfg_phase2: true,
  cfg_phase2_sigma: 0.25,
  cfg_phase2_scale: 1.0,
  upscale: 'auto',
};

const KREATA_SAMPLE_KEYS = [
  'upscale',
  'dbcache_threshold',
  'dbcache_blocks',
  'dbcache_tail_blocks',
  'dbcache_warmup',
  'dbcache_cooldown',
  'dbcache_max_consecutive',
  'cfg_phase2_sigma',
  'cfg_phase2_scale',
] as const;

interface Persisted {
  arch?: string;
  model?: Record<string, any>;
  sample?: Record<string, any>;
  kreata?: KreataOpts;
  gpuId?: string;
  results?: ResultItem[];
  deleted?: string[];
  cards?: Record<string, boolean>;
}
const storeKey = (s: Server) => `aitk.studio.generate.${s.id}`;
const activeKey = (s: Server) => `aitk.studio.generate.active.${s.id}`;
const load = (s: Server): Persisted => {
  try {
    return JSON.parse(localStorage.getItem(storeKey(s)) ?? '{}');
  } catch {
    return {};
  }
};

/** Where a produced file is served: images through /v1/media/img (thumbnails), video and audio through /v1/media/files. */
function fileUrl(s: Server, r: ResultItem): string {
  if (r.kind === 'image') return mediaUrl(s, r.path);
  const idx = Math.max(r.path.lastIndexOf('/'), r.path.lastIndexOf('\\'));
  const folder = idx === 0 ? r.path[0] : r.path.slice(0, idx);
  return url(s, `/v1/media/files/${encodeURIComponent(folder)}/${encodeURIComponent(r.path.slice(idx + 1))}`);
}

const authHeaders = (s: Server): Record<string, string> => (s.token ? { Authorization: `Bearer ${s.token}` } : {});

export type GenerateResult = ResultItem;
/** The Generate results this browser keeps for a GPU server, newest first. */
export const generateResults = (s: Server): ResultItem[] => (load(s).results ?? []).filter(r => !r.offServer);
export const generateResultUrl = fileUrl;
/** Mark results as kept in the gallery in the GPU server's saved Generate state. */
export function markBacked(s: Server, paths: string[]) {
  const p = load(s);
  if (!p.results) return;
  p.results = p.results.map(r => (paths.includes(r.path) ? { ...r, backed: 'gallery' } : r));
  try {
    localStorage.setItem(storeKey(s), JSON.stringify(p));
  } catch {
    /* storage full */
  }
}

/** Copy one Generate result from its GPU server into the gallery with how it
 *  was made; lora: also make it a sample of that collection LoRA. */
export async function keepResult(home: Server, remoteId: string, gpu: Server, r: ResultItem, lora?: string) {
  const res = await fetch(fileUrl(gpu, r), { headers: authHeaders(gpu), credentials: 'include' });
  if (!res.ok) throw new Error(`the GPU server answered ${res.status}`);
  const blob = await res.blob();
  const set = r.settings;
  const used = (set?.model?.loras ?? []) as LoraItem[];
  return addImage(
    home,
    remoteId,
    blob,
    `${r.request_id || 'result'}.${r.ext || 'png'}`,
    {
      from: 'generate',
      prompt: r.prompt,
      negative: set?.sample?.negative_prompt || undefined,
      seed: r.seed,
      width: r.width,
      height: r.height,
      steps: r.steps ?? set?.sample?.num_inference_steps ?? set?.sample?.sample_steps,
      guidance: set?.sample?.guidance_scale,
      model:
        set?.model?.backend === 'kreata'
          ? `${set?.model?.checkpoint === 'raw' || (set?.model?.checkpoint !== 'turbo' && r.arch === 'krea2') ? 'Krea 2 (raw)' : 'Krea 2 Turbo'} · kreata (Comfy-Org/Krea-2)`
          : [r.arch, set?.model?.name_or_path].filter(Boolean).join(' · '),
      loras: used.filter(l => !l.disabled).map(l => ({ id: l.cid, name: l.name, strength: l.strength })),
      settings: set ?? null,
    },
    lora,
    { dedupe: true },
  );
}

/** load: a collection LoRA or stack to copy onto the server and add, once */
type Load = { lora?: string; stack?: string };

export function Generate({ server, gpuServers, onServer, collect }: { server: Server; gpuServers: Server[]; onServer: (id: string) => void; collect?: Load }) {
  return <GenerateOn key={server.id} server={server} gpuServers={gpuServers} onServer={onServer} collect={collect} />;
}

function Card({
  id,
  title,
  subtitle,
  cards,
  setCards,
  children,
}: {
  id: string;
  title: string;
  subtitle?: ReactNode;
  cards: Record<string, boolean>;
  setCards: (f: (c: Record<string, boolean>) => Record<string, boolean>) => void;
  children: ReactNode;
}) {
  const open = cards[id] ?? true;
  return (
    <section className="gen-card">
      <button type="button" className="gen-card-head" aria-expanded={open} onClick={() => setCards(c => ({ ...c, [id]: !open }))}>
        {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        <span className="gen-card-title">{title}</span>
        {subtitle && <span className="muted ellipsis">{subtitle}</span>}
      </button>
      {open && <div className="gen-card-body">{children}</div>}
    </section>
  );
}

function Num({
  label,
  value,
  onChange,
  min,
  max,
  step,
  hint,
}: {
  label: string;
  value: number | string | undefined;
  onChange: (n: number) => void;
  min?: number;
  max?: number;
  step?: number;
  hint?: string;
}) {
  return (
    <label className="field" title={hint}>
      <span>{label}</span>
      <NumberInput value={value} min={min} max={max} step={step} clamp onValue={onChange} />
    </label>
  );
}

// Size presets: a ratio at about this many megapixels, both sides a multiple of 32
const RATIOS: [number, number][] = [
  [1, 1],
  [4, 5],
  [3, 4],
  [2, 3],
  [9, 16],
  [5, 4],
  [4, 3],
  [3, 2],
  [16, 9],
  [21, 9],
];
const SIZES = [0.5, 1, 1.5, 2];
function sizeFor([rw, rh]: [number, number], mp: number): [number, number] {
  const area = mp * 1024 * 1024;
  const w = Math.sqrt((area * rw) / rh);
  const snap = (n: number) => Math.max(256, Math.round(n / 32) * 32);
  return [snap(w), snap(area / w)];
}

function SizePicker({ width, height, onPick }: { width: number; height: number; onPick: (w: number, h: number) => void }) {
  const mp = SIZES.reduce((best, m) => (Math.abs(m - (width * height) / 1048576) < Math.abs(best - (width * height) / 1048576) ? m : best), 1);
  const on = RATIOS.find(r => Math.abs(width / height - r[0] / r[1]) < 0.02);
  return (
    <div className="field">
      <span>Size</span>
      <div className="gen-ratios" role="group" aria-label="Aspect ratio">
        {RATIOS.map(r => {
          const [w, h] = sizeFor(r, mp);
          const active = on === r;
          return (
            <button key={r.join(':')} type="button" className={`gen-ratio${active ? ' is-on' : ''}`} title={`${w} × ${h}`} aria-pressed={active} onClick={() => onPick(w, h)}>
              <span className="gen-ratio-box" style={{ width: r[0] >= r[1] ? 14 : (14 * r[0]) / r[1], height: r[0] >= r[1] ? (14 * r[1]) / r[0] : 14 }} />
              {r[0]}:{r[1]}
            </button>
          );
        })}
      </div>
      <div className="gen-sizes" role="group" aria-label="Megapixels">
        {SIZES.map(m => {
          const [w, h] = sizeFor(on ?? [width, height], m);
          return (
            <button key={m} type="button" className={`gen-ratio${m === mp ? ' is-on' : ''}`} title={`${w} × ${h}`} onClick={() => onPick(w, h)}>
              {m} MP
            </button>
          );
        })}
      </div>
    </div>
  );
}

interface EngineLimits {
  steps: { min: number; max: number; def: number; hint?: string };
  guidance: { min: number; max: number; step: number; def: number; hint?: string };
  size: { min: number; max: number; step: number };
  showMergeMode: boolean;
}

function limitsFor(arch: string, entry: GenerateDefaults | null, useKreata: boolean): EngineLimits {
  if (arch === 'krea2:turbo') {
    return useKreata
      ? {
          steps: { min: 1, max: 20, def: 8, hint: 'Krea 2 Turbo (kreata): 4–12 steps, default 8' },
          guidance: { min: 0, max: 10, step: 0.5, def: 0, hint: '0 or 1 = CFG off (fast single-pass Turbo); >1 runs 2-pass CFG' },
          size: { min: 256, max: 2048, step: 32 },
          showMergeMode: false,
        }
      : {
          steps: { min: 1, max: 20, def: entry?.sample?.num_inference_steps ?? 9, hint: 'Krea 2 Turbo: 4–12 steps, default 9' },
          guidance: { min: 0, max: 10, step: 0.5, def: entry?.sample?.guidance_scale ?? 1, hint: '1 = CFG off (Turbo default)' },
          size: { min: 256, max: 2048, step: 32 },
          showMergeMode: true,
        };
  }
  if (arch === 'krea2') {
    return useKreata
      ? {
          steps: { min: 1, max: 60, def: 28, hint: 'Krea 2 Raw (kreata): 20–52 steps, default 28' },
          guidance: { min: 0, max: 15, step: 0.5, def: 3.5, hint: 'Recommended 3.5 for Krea 2 Raw (0 or 1 disables CFG)' },
          size: { min: 256, max: 2048, step: 32 },
          showMergeMode: false,
        }
      : {
          steps: { min: 1, max: 60, def: entry?.sample?.num_inference_steps ?? 25, hint: 'Krea 2 Raw: 20–52 steps' },
          guidance: { min: 1, max: 15, step: 0.5, def: entry?.sample?.guidance_scale ?? 4 },
          size: { min: 256, max: 2048, step: 32 },
          showMergeMode: true,
        };
  }
  const defSteps = Number(entry?.sample?.num_inference_steps ?? 25);
  const defCfg = Number(entry?.sample?.guidance_scale ?? 4);
  const distilled = defSteps <= 12 || defCfg <= 1;
  return {
    steps: { min: 1, max: distilled ? 30 : 150, def: defSteps },
    guidance: { min: 0, max: distilled ? 15 : 20, step: 0.5, def: defCfg },
    size: { min: 256, max: distilled ? 2048 : 4096, step: 32 },
    showMergeMode: true,
  };
}

function GenerateOn({ server, gpuServers, onServer, collect }: { server: Server; gpuServers: Server[]; onServer: (id: string) => void; collect?: Load }) {
  const persisted = useMemo(() => load(server), [server]);

  // ---- engine lifecycle (upstream: start/stop engine, status poll) ----
  const [status, setStatus] = useState<EngineStatus | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [statusError, setStatusError] = useState<unknown>(null);
  const [gpuId, setGpuId] = useState(persisted.gpuId ?? '0');
  const [starting, setStarting] = useState<string | null>(null);
  const [stopping, setStopping] = useState<{ id: string; since: number } | null>(null);
  const [engineError, setEngineError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [now, setNow] = useState(Date.now());
  const system = useLoad(server, s => get<SystemInfo>(s, '/v1/system'), []);
  // a training run on the GPU: the engine would wait for it (one job per GPU at a time)
  const jobs = useLoad(server, s => get<Items<Job>>(s, '/v1/jobs', AbortSignal.timeout(8000)), [], 5000);
  const gpus = system.data?.gpus?.length ? system.data.gpus : [{ index: 0, name: 'GPU 0' }];

  const engineJob = status?.engine?.jobId ?? null;
  const proxy = useCallback((p: string) => `/v1/inference/${p}${engineJob ? `${p.includes('?') ? '&' : '?'}job=${engineJob}` : ''}`, [engineJob]);

  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try {
        const st = await get<EngineStatus>(server, '/v1/inference/status', AbortSignal.timeout(8000));
        if (!alive) return;
        setStatus(st);
        setStatusError(null);
        if (starting) {
          const mine = st.engines.find(e => e.jobId === starting);
          if (mine?.ready) setStarting(null);
          else if (!mine) {
            const job = await get<Job>(server, `/v1/jobs/${starting}`).catch(() => null);
            if (!job || ['failed', 'stopped', 'completed'].includes(job.state)) {
              setStarting(null);
              setEngineError(new Error(`The engine did not start${job?.info ? `: ${job.info}` : ''}. Its log is on the run's page.`));
            }
          }
        }
        if (stopping && !st.engines.some(e => e.jobId === stopping.id)) setStopping(null);
        if (st.running) {
          const h = await get<Health>(server, `/v1/inference/health${st.engine ? `?job=${st.engine.jobId}` : ''}`, AbortSignal.timeout(8000)).catch(() => null);
          if (alive) setHealth(h);
        } else setHealth(null);
      } catch (e) {
        if (alive) setStatusError(e);
      }
    };
    tick();
    const t = setInterval(() => {
      tick();
      setNow(Date.now());
    }, 2000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [server, starting, stopping]);

  const busyOn = (id: string) => (jobs.data?.items ?? []).find(j => j.type !== 'inference' && ['running', 'stopping'].includes(j.state) && j.gpu_ids === id);
  const training = busyOn(gpuId);
  // where the engine could go instead: a free GPU here, or another GPU server
  const freeGpu = training ? gpus.find(g => !busyOn(String(g.index))) : undefined;
  const otherServers = gpuServers.filter(s => s.id !== server.id);

  const startEngine = async () => {
    setBusy(true);
    setEngineError(null);
    try {
      const name = `inference_engine_gpu${gpuId}`;
      const existing = await get<Items<Job>>(server, '/v1/jobs?type=inference').then(r => r.items);
      const match = existing.find(j => j.name === name);
      const config = { ...defaultInferenceJobConfig, config: { ...defaultInferenceJobConfig.config, name } };
      const job = match
        ? await call<Job>(server, 'PATCH', `/v1/jobs/${match.id}`, { gpu_ids: gpuId, config })
        : await post<Job>(server, '/v1/jobs', { name, gpu_ids: gpuId, config, type: 'inference' });
      await post<Job>(server, `/v1/jobs/${job.id}/start`);
      setStarting(job.id);
    } catch (e) {
      setEngineError(e);
    } finally {
      setBusy(false);
    }
  };

  // graceful stop, then a kill if the process is still there a few seconds later
  const stopEngine = async () => {
    const id = status?.engine?.jobId;
    if (!id) return;
    setBusy(true);
    setStopping({ id, since: Date.now() });
    try {
      await post(server, `/v1/jobs/${id}/stop`).catch(() => undefined);
      const deadline = Date.now() + 4000;
      let alive = true;
      while (Date.now() < deadline) {
        await new Promise(r => setTimeout(r, 750));
        const st = await get<EngineStatus>(server, `/v1/inference/status?job=${id}`).catch(() => null);
        alive = !!st?.engines?.some(e => e.jobId === id && (e.ready || e.status === 'stopping'));
        if (!alive) break;
      }
      if (alive) await post(server, `/v1/jobs/${id}/kill`);
    } catch (e) {
      setEngineError(e);
    } finally {
      setBusy(false);
    }
  };
  const forceStop = async () => {
    const id = stopping?.id ?? status?.engine?.jobId;
    if (id && confirm('Force stop kills the engine process now. Continue?')) await post(server, `/v1/jobs/${id}/kill`).catch(setEngineError);
  };
  const cancelStart = async () => {
    const id = starting ?? status?.engine?.jobId;
    if (!id) return;
    await post(server, `/v1/jobs/${id}/stop`).catch(setEngineError);
    setStarting(null);
  };

  const isStopping = !!stopping || status?.engine?.status === 'stopping';
  const isStarting = !isStopping && (busy || !!starting || (!!status?.engine && !status.running));
  const ready = !!status?.running;

  // ---- model: the archs the training editor uses, with upstream's generate defaults ----
  const archs: GenerateDefaults[] = useMemo(() => modelArchs.filter(a => a.group !== 'llm').map(getGenerateDefaults), []);
  const [arch, setArch] = useState<string>(persisted.arch ?? 'zimage');
  const [model, setModel] = useState<Record<string, any>>(() => {
    const m = persisted.model ?? {};
    if (m.backend === 'kreata' && (!m.name_or_path || m.name_or_path === 'krea/Krea-2-Raw' || m.name_or_path === 'krea/Krea-2-Turbo')) {
      return { ...m, name_or_path: 'Comfy-Org/Krea-2' };
    }
    return m;
  });
  const [sample, setSample] = useState<Record<string, any>>(persisted.sample ?? { prompt: '', negative_prompt: '', seed: -1 });
  const [kreataOpts, setKreataOpts] = useState<Required<KreataOpts>>(() => ({ ...DEFAULT_KREATA_OPTS, ...persisted.kreata }));
  const entry = archs.find(a => a.arch === arch) ?? null;
  const isKrea2 = arch === 'krea2:turbo' || arch === 'krea2';
  const kreataSupportsArch = arch === 'krea2:turbo' || (arch === 'krea2' && !!health?.kreata_raw);
  const useKreata = isKrea2 && model.backend === 'kreata' && (health == null ? true : !!health.kreata && kreataSupportsArch);
  const kreataCheckpoint: 'raw' | 'turbo' = arch === 'krea2' ? 'raw' : 'turbo';
  const resolvedKreataUpscale: 'off' | 'sega' | 'yarn' = useMemo(() => {
    if (kreataOpts.upscale !== 'auto') return kreataOpts.upscale;
    const w = Number(sample.width ?? 1024);
    const h = Number(sample.height ?? 1024);
    return w * h <= 1_200_000 ? 'off' : 'sega';
  }, [kreataOpts.upscale, sample.width, sample.height]);
  const limits = useMemo(() => limitsFor(arch, entry, useKreata), [arch, entry, useKreata]);
  const enginesFor = (a: string) => {
    if (a === 'krea2:turbo' && health?.kreata) return ['kreata', 'Python'];
    if (a === 'krea2' && health?.kreata_raw) return ['kreata', 'Python'];
    return ['Python'];
  };
  // older worker images only run Turbo in kreata; migrate persisted krea2 + kreata to krea2:turbo once health confirms it
  useEffect(() => {
    if (health?.kreata && !health.kreata_raw && arch === 'krea2' && model.backend === 'kreata') {
      const turbo = archs.find(a => a.arch === 'krea2:turbo');
      if (turbo) {
        setArch('krea2:turbo');
        setModel(m => ({ ...m, name_or_path: 'Comfy-Org/Krea-2', checkpoint: 'turbo' }));
        setSample(s => (s.num_inference_steps === 25 && s.guidance_scale === 4 ? { ...s, num_inference_steps: 8, guidance_scale: 0 } : s));
      }
    }
  }, [health?.kreata, health?.kreata_raw, arch, model.backend]); // eslint-disable-line react-hooks/exhaustive-deps
  const applyArch = (name: string) => {
    setArch(name);
    const e = archs.find(a => a.arch === name) ?? null;
    if (!e) return;
    const keepKreata = model.backend === 'kreata' && (name === 'krea2:turbo' || (name === 'krea2' && !!health?.kreata_raw));
    const lim = limitsFor(name, e, keepKreata);
    setModel(m => ({
      ...e.model,
      loras: m.loras,
      lora_mode: m.lora_mode,
      ...(keepKreata ? { backend: 'kreata', name_or_path: 'Comfy-Org/Krea-2', checkpoint: name === 'krea2' ? 'raw' : 'turbo' } : {}),
    }));
    setSample(s => ({
      ...s,
      ...e.sample,
      num_inference_steps: lim.steps.def,
      guidance_scale: lim.guidance.def,
      prompt: s.prompt,
      negative_prompt: s.negative_prompt,
      seed: s.seed ?? -1,
      ctrl_img: undefined,
    }));
  };
  const setKreata = (on: boolean) => {
    if (on) {
      const targetArch = arch === 'krea2' && !health?.kreata_raw ? 'krea2:turbo' : arch;
      const targetEntry = archs.find(a => a.arch === targetArch) ?? entry;
      const lim = limitsFor(targetArch, targetEntry, true);
      if (targetArch !== arch && targetEntry) {
        setArch(targetArch);
        setModel(m => ({ ...targetEntry.model, loras: m.loras, lora_mode: m.lora_mode, backend: 'kreata', name_or_path: 'Comfy-Org/Krea-2', checkpoint: 'turbo' }));
      } else {
        setModel(m => ({ ...m, backend: 'kreata', name_or_path: 'Comfy-Org/Krea-2', checkpoint: targetArch === 'krea2' ? 'raw' : 'turbo' }));
      }
      setSample(s => ({ ...s, num_inference_steps: lim.steps.def, guidance_scale: lim.guidance.def }));
    } else {
      const cur = archs.find(a => a.arch === arch) ?? null;
      const lim = limitsFor(arch, cur, false);
      setModel(m => ({
        ...m,
        backend: undefined,
        checkpoint: undefined,
        name_or_path: m.name_or_path === 'Comfy-Org/Krea-2' ? (cur?.model?.name_or_path ?? (arch === 'krea2' ? 'krea/Krea-2-Raw' : 'krea/Krea-2-Turbo')) : m.name_or_path,
      }));
      setSample(s => ({
        ...s,
        num_inference_steps: Math.min(lim.steps.max, Math.max(lim.steps.min, s.num_inference_steps === 8 || s.num_inference_steps === 28 ? lim.steps.def : (s.num_inference_steps ?? lim.steps.def))),
        guidance_scale: s.guidance_scale === 0 || s.guidance_scale === 3.5 ? lim.guidance.def : Math.min(lim.guidance.max, Math.max(lim.guidance.min, s.guidance_scale ?? lim.guidance.def)),
      }));
    }
  };
  useEffect(() => {
    if (archs.length && !Object.keys(model).filter(k => k !== 'loras' && k !== 'lora_mode').length) applyArch(archs.some(a => a.arch === arch) ? arch : archs[0].arch);
    // once, with the stored arch
  }, []);
  const archOptions = useMemo(() => {
    const groups: Record<string, GenerateDefaults[]> = {};
    for (const a of archs) (groups[a.group] ||= []).push(a);
    return Object.entries(groups);
  }, [archs]);
  const loras: LoraItem[] = model.loras ?? [];
  const setLoras = (next: LoraItem[]) => setModel(m => ({ ...m, loras: next }));
  const activeLoras = loras.filter(l => !l.disabled);
  const [pickLora, setPickLora] = useState(false);
  const addLora = (p: LoraPick) => {
    if (!loras.some(l => l.path === p.path)) setLoras([...loras, { path: p.path, name: p.name, strength: p.strength ?? 1.0, cid: p.cid }]);
  };

  // ---- generation ----
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{ step: number; total: number | null; elapsed: number } | null>(null);
  const [statusLine, setStatusLine] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<ResultItem[]>(persisted.results ?? []);
  const [deleted, setDeleted] = useState<string[]>(persisted.deleted ?? []);
  const deletedRef = useRef<Set<string>>(new Set(persisted.deleted ?? []));
  const [selected, setSelected] = useState<ResultItem | null>(persisted.results?.[0] ?? null);
  const [showPreview, setShowPreview] = useState(!persisted.results?.length);
  const [cards, setCards] = useState<Record<string, boolean>>(persisted.cards ?? {});
  const [frameIdx, setFrameIdx] = useState(0);
  const [frameCount, setFrameCount] = useState(1);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const thumbRef = useRef<HTMLCanvasElement | null>(null);
  const scratchRef = useRef<HTMLCanvasElement | null>(null);
  const framesRef = useRef<ImageData[]>([]);
  const abortRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef<string | null>(null);
  const sizeRef = useRef<{ width: number; height: number } | null>(null);
  const clipRef = useRef<{ num_frames: number; fps: number } | null>(null);
  // the last request sent, kept with its results (a reattach has none)
  const requestRef = useRef<ResultItem['settings'] | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(storeKey(server), JSON.stringify({ arch, model, sample, kreata: kreataOpts, gpuId, results: results.slice(0, 60), deleted: deleted.slice(-300), cards } satisfies Persisted));
    } catch {
      /* storage full */
    }
  }, [server, arch, model, sample, kreataOpts, gpuId, results, deleted, cards]);

  const drawFrame = (idx: number) => {
    const canvas = canvasRef.current;
    const frames = framesRef.current;
    if (!canvas || !frames.length) return;
    const img = frames[Math.min(idx, frames.length - 1)];
    const w = sizeRef.current?.width || img.width;
    const h = sizeRef.current?.height || img.height;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const scratch = (scratchRef.current ??= document.createElement('canvas'));
    if (scratch.width !== img.width || scratch.height !== img.height) {
      scratch.width = img.width;
      scratch.height = img.height;
    }
    scratch.getContext('2d')?.putImageData(img, 0, 0);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(scratch, 0, 0, w, h);
    const thumb = thumbRef.current;
    if (thumb) {
      const k = Math.min(64 / w, 64 / h);
      thumb.width = Math.max(1, Math.round(w * k));
      thumb.height = Math.max(1, Math.round(h * k));
      thumb.getContext('2d')?.drawImage(scratch, 0, 0, thumb.width, thumb.height);
    }
  };
  useEffect(() => drawFrame(frameIdx), [frameIdx]);
  // video latents loop over the clip's length
  useEffect(() => {
    if (frameCount <= 1 || !showPreview) return;
    const clip = clipRef.current;
    const seconds = clip && clip.num_frames > 1 && clip.fps > 0 ? clip.num_frames / clip.fps : frameCount / 4;
    const t = setInterval(() => setFrameIdx(i => (i + 1) % frameCount), Math.max(30, (seconds * 1000) / frameCount));
    return () => clearInterval(t);
  }, [frameCount, showPreview]);

  const consume = async (res: Response, abort: AbortController) => {
    let preview: PreviewInfo | null = null;
    let info = { arch, prompt: String(sample.prompt ?? '') };
    let shown = false;
    await readEngineFrames(
      res,
      ({ header, payload }) => {
        requestIdRef.current = header.request_id;
        switch (header.type) {
          case 'start':
            preview = header.preview;
            info = { arch: header.model?.arch || arch, prompt: header.sample?.prompt ?? '' };
            if (header.sample?.width && header.sample?.height) sizeRef.current = { width: header.sample.width, height: header.sample.height };
            clipRef.current = { num_frames: header.sample?.num_frames ?? 1, fps: header.sample?.fps ?? 16 };
            setStatusLine(`Generating with ${info.arch}`);
            break;
          case 'status':
            setStatusLine(header.message);
            break;
          case 'progress':
            setProgress({ step: header.step, total: header.total, elapsed: header.elapsed });
            break;
          case 'latent':
            try {
              if (header.preview) preview = header.preview;
              const img = latentToImage(header, payloadToFloat32(header, payload), preview);
              if (img) {
                framesRef.current = img.frameData.map(px => new ImageData(new Uint8ClampedArray(px), img.width, img.height));
                setFrameCount(img.frames);
                drawFrame(0);
                if (!shown) {
                  shown = true;
                  setShowPreview(true);
                }
              }
            } catch {
              /* a preview that cannot be drawn is skipped */
            }
            break;
          case 'result': {
            const item: ResultItem = {
              request_id: header.request_id,
              path: header.path,
              kind: header.kind,
              ext: header.ext,
              seed: header.seed,
              width: header.width,
              height: header.height,
              seconds: header.seconds,
              steps: header.steps,
              prompt: info.prompt,
              arch: info.arch,
              settings: (s => (s ? { model: s.model, sample: { ...s.sample, seed: header.seed } } : undefined))(recalled(header.request_id) ?? requestRef.current),
            };
            if (deletedRef.current.has(item.path)) break;
            setResults(r => (r.some(x => x.path === item.path) ? r : [item, ...r]));
            setSelected(item);
            setShowPreview(false);
            break;
          }
          case 'error':
            setError(header.cancelled ? 'Cancelled' : header.message);
            break;
          case 'end':
            setStatusLine(header.status === 'done' ? 'Done' : header.status);
            break;
        }
      },
      abort.signal,
    );
  };

  const begin = () => {
    setRunning(true);
    setError(null);
    setProgress(null);
    framesRef.current = [];
    setFrameCount(1);
    setFrameIdx(0);
    const cv = canvasRef.current;
    cv?.getContext('2d')?.clearRect(0, 0, cv.width, cv.height);
    const abort = new AbortController();
    abortRef.current = abort;
    return abort;
  };
  const end = () => {
    setRunning(false);
    abortRef.current = null;
    requestIdRef.current = null;
    try {
      localStorage.removeItem(activeKey(server));
    } catch {
      /* unavailable */
    }
  };

  // ---- queue: the engine on the GPU server keeps it, so it carries on when this
  // page closes. Each click submits its own settings; Batch submits several at
  // once (a fixed seed counts up). Settings are kept here per request id, so a
  // result that finishes while the page is away still has them when it comes back.
  type Request = NonNullable<ResultItem['settings']>;
  const [batch, setBatch] = useState(1);
  const [submitting, setSubmitting] = useState(false);
  const refreshHealth = useCallback(async () => {
    const h = await get<Health>(server, proxy('health'), AbortSignal.timeout(8000)).catch(() => null);
    if (h) setHealth(h);
  }, [server, proxy]);

  // Queue one generation without hanging when the GPU worker buffers POST /generate
  // response headers until the queued job starts running.
  const enqueueOne = async (request: Request, knownIds: Set<string>): Promise<string | null> => {
    const ac = new AbortController();
    let settled = false;
    let fetchErr: unknown = null;
    const fetchPromise = fetch(url(server, proxy('generate')), {
      method: 'POST',
      headers: { ...authHeaders(server), 'Content-Type': 'application/json' },
      // raw latents too, so attaching to it later streams its preview
      body: JSON.stringify({ ...request, stream: { latents: 'raw', every_n_steps: 1, max_frames: 0 } }),
      signal: ac.signal,
    }).then(
      async res => {
        if (!res.ok) throw new Error((await res.text()) || `HTTP ${res.status}`);
        const id = res.headers.get('x-request-id');
        // the engine keeps going without a reader; this tab attaches when it starts
        res.body?.cancel().catch(() => undefined);
        return id;
      },
      err => {
        if ((err as Error)?.name === 'AbortError' && settled) return null;
        fetchErr = err;
        throw err;
      },
    );

    const pollPromise = (async (): Promise<string | null> => {
      const deadline = Date.now() + 15000;
      await new Promise(r => setTimeout(r, 150));
      while (!settled && !fetchErr && Date.now() < deadline) {
        const q = await get<{ queued: { request_id: string }[] }>(server, proxy('queue')).catch(() => null);
        const added = q?.queued?.find(j => !knownIds.has(j.request_id));
        if (added) return added.request_id;
        await new Promise(r => setTimeout(r, 150));
      }
      return null;
    })();

    try {
      const id = await Promise.race([fetchPromise, pollPromise.then(id => (id ? id : fetchPromise))]);
      settled = true;
      ac.abort();
      if (id) {
        knownIds.add(id);
        remember(id, request);
      }
      return id;
    } finally {
      settled = true;
    }
  };

  const generate = async () => {
    if (!ready || !model.name_or_path || submitting) return;
    const seed = sample.seed === '' || sample.seed == null ? -1 : Number(sample.seed);
    const n = Math.max(1, Math.min(32, batch || 1));
    setSubmitting(true);
    setError(null);
    try {
      const knownIds = new Set<string>();
      let knownLoaded = false;
      const ensureKnown = async () => {
        if (knownLoaded) return knownIds;
        const q = await get<{ queued: { request_id: string }[] }>(server, proxy('queue')).catch(() => null);
        for (const j of q?.queued ?? []) knownIds.add(j.request_id);
        if (requestIdRef.current) knownIds.add(requestIdRef.current);
        knownLoaded = true;
        return knownIds;
      };
      const baseSample: Record<string, any> = { ...sample };
      for (const k of KREATA_SAMPLE_KEYS) delete baseSample[k];
      if (useKreata) {
        baseSample.upscale = resolvedKreataUpscale;
        if (kreataCheckpoint === 'raw') {
          if (kreataOpts.dbcache && kreataOpts.dbcache_threshold > 0) {
            baseSample.dbcache_threshold = kreataOpts.dbcache_threshold;
            baseSample.dbcache_blocks = kreataOpts.dbcache_blocks;
            baseSample.dbcache_tail_blocks = kreataOpts.dbcache_tail_blocks;
            baseSample.dbcache_warmup = kreataOpts.dbcache_warmup;
            baseSample.dbcache_cooldown = kreataOpts.dbcache_cooldown;
            baseSample.dbcache_max_consecutive = kreataOpts.dbcache_max_consecutive;
          }
          const effCfg = Number(sample.guidance_scale ?? limits.guidance.def);
          if (kreataOpts.cfg_phase2 && kreataOpts.cfg_phase2_sigma > 0 && effCfg > 1) {
            baseSample.cfg_phase2_sigma = kreataOpts.cfg_phase2_sigma;
            baseSample.cfg_phase2_scale = kreataOpts.cfg_phase2_scale;
          }
        }
      }
      for (let i = 0; i < n; i++) {
        const request: Request = {
          model: {
            ...model,
            arch,
            backend: useKreata ? 'kreata' : undefined,
            checkpoint: useKreata ? kreataCheckpoint : undefined,
            loras: activeLoras,
          },
          sample: { ...baseSample, seed: seed >= 0 ? seed + i : -1 },
        };
        if (!running && !abortRef.current) {
          // nothing shown yet: watch this one live
          runRequest(request);
          // wait for its id before the next goes in, so order holds
          await new Promise<void>(res => {
            const t = setInterval(() => {
              if (requestIdRef.current || !abortRef.current) {
                clearInterval(t);
                res();
              }
            }, 50);
          });
          if (requestIdRef.current) knownIds.add(requestIdRef.current);
          continue;
        }
        const ids = await ensureKnown();
        await enqueueOne(request, ids);
      }
      refreshHealth();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  };
  const runRequest = async (request: Request) => {
    const abort = begin();
    setStatusLine('Submitting');
    const sm = request.sample;
    sizeRef.current = sm.width && sm.height ? { width: sm.width, height: sm.height } : null;
    requestRef.current = request;
    try {
      const res = await fetch(url(server, proxy('generate')), {
        method: 'POST',
        headers: { ...authHeaders(server), 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...request, stream: { latents: 'raw', every_n_steps: 1, max_frames: 0 } }),
        signal: abort.signal,
      });
      if (!res.ok) throw new Error((await res.text()) || `HTTP ${res.status}`);
      const id = res.headers.get('x-request-id');
      if (id) {
        requestIdRef.current = id;
        remember(id, request);
        attached.current.add(id);
        localStorage.setItem(activeKey(server), id);
      }
      await consume(res, abort);
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') setError(e instanceof Error ? e.message : String(e));
    } finally {
      end();
      collectFinished();
      refreshHealth();
    }
  };

  // the settings each request was sent with, by request id (newest 200)
  const reqKey = `aitk.studio.generate.requests.${server.id}`;
  const remember = (id: string, request: Request) => {
    try {
      const all: Record<string, Request & { at: number }> = JSON.parse(localStorage.getItem(reqKey) || '{}');
      all[id] = { ...request, at: Date.now() };
      const keep = Object.entries(all)
        .sort((a, b) => b[1].at - a[1].at)
        .slice(0, 200);
      localStorage.setItem(reqKey, JSON.stringify(Object.fromEntries(keep)));
    } catch {
      /* storage full */
    }
  };
  const recalled = (id: string): Request | undefined => {
    try {
      const r = JSON.parse(localStorage.getItem(reqKey) || '{}')[id];
      return r ? { model: r.model, sample: r.sample } : undefined;
    } catch {
      return undefined;
    }
  };
  // results of this browser's requests that finished while the page was away
  type Recent = { request_id: string; status: string; arch: string; prompt: string; results: Omit<ResultItem, 'request_id' | 'prompt' | 'arch'>[] };
  const collectFinished = async () => {
    const q = await get<{ queued: { request_id: string }[]; recent: Recent[] }>(server, proxy('queue')).catch(() => null);
    if (!q) return;
    const found: ResultItem[] = [];
    for (const j of q.recent ?? []) {
      const settings = recalled(j.request_id);
      if (j.status !== 'done' || !settings) continue;
      for (const r of j.results ?? []) {
        if (deletedRef.current.has(r.path)) continue;
        found.push({ ...r, request_id: j.request_id, prompt: j.prompt, arch: j.arch, settings: { ...settings, sample: { ...settings.sample, seed: r.seed } } });
      }
    }
    if (found.length) setResults(prev => [...found.filter(f => !deletedRef.current.has(f.path) && !prev.some(p => p.path === f.path)).reverse(), ...prev]);
  };
  useEffect(() => {
    if (ready) collectFinished();
  }, [ready]); // eslint-disable-line react-hooks/exhaustive-deps
  const queued = (health as { queue?: number } | null)?.queue ?? 0;
  const clearQueue = async () => {
    const q = await get<{ queued: { request_id: string }[] }>(server, proxy('queue')).catch(() => null);
    for (const j of q?.queued ?? []) await post(server, proxy(`cancel/${j.request_id}`)).catch(() => undefined);
  };

  // reattach to a run already going on the engine (a reload, another tab)
  const attached = useRef(new Set<string>());
  const attach = async (id: string) => {
    if (running || attached.current.has(id)) return;
    attached.current.add(id);
    const abort = begin();
    requestIdRef.current = id;
    setStatusLine('Reattaching…');
    try {
      const res = await fetch(url(server, proxy(`stream/${id}`)), { headers: authHeaders(server), signal: abort.signal });
      if (!res.ok) throw new Error(res.status === 404 ? 'That generation is gone.' : `HTTP ${res.status}`);
      await consume(res, abort);
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') setError(e instanceof Error ? e.message : String(e));
    } finally {
      end();
      collectFinished();
      refreshHealth();
    }
  };
  const attachRef = useRef(attach);
  attachRef.current = attach;
  useEffect(() => {
    if (!ready || running) return;
    const id = localStorage.getItem(activeKey(server));
    if (id) attachRef.current(id);
  }, [ready]);
  const busyRequest = health?.current?.request_id ?? null;
  useEffect(() => {
    if (ready && !running && busyRequest) attachRef.current(busyRequest);
  }, [ready, running, busyRequest]);

  const cancel = async () => {
    const id = requestIdRef.current;
    if (id) await post(server, proxy(`cancel/${id}`)).catch(() => undefined);
    abortRef.current?.abort();
  };
  const cancelBusy = async () => {
    if (busyRequest) await post(server, proxy(`cancel/${busyRequest}`)).catch(e => setError(String(e)));
  };

  // Ctrl/Cmd+Enter generates from anywhere on the page
  const generateRef = useRef(generate);
  generateRef.current = generate;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && !e.repeat) {
        e.preventDefault();
        generateRef.current();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  // a result kept on storage and freed from the GPU server shows its stored copy
  const srcOf = (r: ResultItem, thumb = false) =>
    r.offServer && r.stored && home ? imgSrc(home, r.stored.remote, r.stored) : thumb && r.kind === 'image' ? mediaUrl(server, r.path, true) : fileUrl(server, r);
  const deleteResults = async (items: ResultItem[]) => {
    const paths = items.map(i => i.path);
    const onServer = items.filter(i => !i.offServer).map(i => i.path);
    try {
      if (onServer.length) await post(server, '/v1/inference/outputs/delete', { paths: onServer });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return;
    }
    for (const p of paths) deletedRef.current.add(p);
    setDeleted(prev => [...new Set([...prev, ...paths])].slice(-300));
    setResults(prev => {
      const next = prev.filter(r => !paths.includes(r.path));
      if (selected && paths.includes(selected.path)) {
        setSelected(next[0] ?? null);
        if (!next.length) setShowPreview(true);
      }
      return next;
    });
  };

  // ---- Back up: tick results, keep them in the gallery on the studio's storage with how they
  // were made (the browser hands each file over); optionally as samples of a collection LoRA ----
  const { home } = useStudio();
  const collectionRemote = useCollectionRemote(home);
  const collectionLoras = useLoad(collectionRemote.data && home ? home : null, h => listLoras(h, collectionRemote.data!.id), [collectionRemote.data?.id]);
  const [picking, setPicking] = useState(false);
  const [picked, setPicked] = useState<string[]>([]);
  const [sampleOf, setSampleOf] = useState('');
  const [backing, setBacking] = useState<Record<string, number>>({}); // path -> 0 while uploading
  const togglePick = (path: string) => setPicked(p => (p.includes(path) ? p.filter(x => x !== path) : [...p, path]));
  const backUp = async (free = false) => {
    const rem = collectionRemote.data;
    if (!rem || !home) return;
    const items = results.filter(r => picked.includes(r.path) && !r.offServer);
    const kept: string[] = [];
    const lora = sampleOf || undefined;
    setPicking(false);
    setPicked([]);
    setError(null);
    const failed: string[] = [];
    for (const r of items) {
      setBacking(b => ({ ...b, [r.path]: 0 }));
      try {
        // kept already (and no LoRA to add it to): just free it
        const g = r.stored && !lora ? null : await keepResult(home, rem.id, server, r, lora);
        const stored = g ? { remote: rem.id, key: g.key } : r.stored;
        setResults(prev => prev.map(x => (x.path === r.path ? { ...x, backed: 'gallery', stored } : x)));
        if (stored) kept.push(r.path);
      } catch (e) {
        failed.push(`${r.path.split(/[\\/]/).pop()}: ${e instanceof Error ? e.message : e}`);
      } finally {
        setBacking(b => {
          const n = { ...b };
          delete n[r.path];
          return n;
        });
      }
    }
    if (free && kept.length) {
      try {
        await post(server, '/v1/inference/outputs/delete', { paths: kept });
        setResults(prev => prev.map(x => (kept.includes(x.path) ? { ...x, offServer: true } : x)));
      } catch (e) {
        failed.push(`freeing the GPU server: ${e instanceof Error ? e.message : e}`);
      }
    }
    if (failed.length) setError(`Keeping in the gallery failed for ${failed.join('; ')}`);
  };

  // ---- load LoRAs (or a stack) from the collection: copy each onto this server, then add it ----
  const [loading, setLoading] = useState<string | null>(null);
  const loadedRef = useRef(false);
  useEffect(() => {
    const rem = collectionRemote.data;
    if (loadedRef.current || !home || !rem || (!collect?.lora && !collect?.stack)) return;
    loadedRef.current = true;
    history.replaceState(null, '', '#/generate');
    (async () => {
      try {
        let picks: { card: CollectionLora; strength: number }[];
        if (collect.stack) {
          const st = (await listStacks(home, rem.id)).find(x => x.id === collect.stack);
          if (!st) throw new Error('That stack is gone.');
          const cards = await listLoras(home, rem.id);
          picks = st.items.map(it => {
            const card = cards.find(c => c.id === it.id);
            if (!card) throw new Error(`A LoRA of ${st.name} is no longer in the collection.`);
            return { card, strength: it.strength };
          });
        } else {
          const card = await getLora(home, rem.id, collect.lora!);
          picks = [{ card, strength: card.strength || 1 }];
        }
        const added: LoraItem[] = [];
        for (const { card, strength } of picks) {
          if (!card.file.url) throw new Error(`${rem.name} hands out no download links, so a GPU server cannot pull ${card.name}.`);
          setLoading(`Copying ${card.name} to ${server.name}…`);
          const t = await fetchInto(server, card.file.url, `loras/${loraFileName(card.name)}`, card.file.sha256, card.file.size, t =>
            setLoading(`Copying ${card.name} to ${server.name}… ${t.total ? Math.round((t.bytes / t.total) * 100) + '%' : bytes(t.bytes)}`),
          );
          if (t.state !== 'done') throw new Error(t.error || `copying ${card.name} failed`);
          added.push({ path: t.abs_path, name: card.name, strength, cid: card.id });
        }
        setModel(m => {
          const cur: LoraItem[] = m.loras ?? [];
          return { ...m, loras: [...cur.filter(l => !added.some(a => a.path === l.path)), ...added] };
        });
        const triggers = picks.flatMap(p => p.card.trigger_words);
        if (triggers.length) setSample(s => (String(s.prompt ?? '').trim() ? s : { ...s, prompt: triggers.join(', ') + ', ' }));
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(null);
      }
    })();
  }, [home, collectionRemote.data]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- Enhance: a small model on the GPU server rewrites the prompt (ui_scripts/enhance_prompt.py) ----
  const [enhancing, setEnhancing] = useState(false);
  const [enhanceStyle, setEnhanceStyle] = useState<'detailed' | 'faithful'>('detailed');
  const [beforeEnhance, setBeforeEnhance] = useState<string | null>(null);
  const [enhanceError, setEnhanceError] = useState<string | null>(null);
  const enhance = async () => {
    const prompt = String(sample.prompt ?? '').trim();
    if (!prompt) return;
    setEnhancing(true);
    setEnhanceError(null);
    try {
      const r = await post<{ ok: boolean; result: { prompt?: string } | null; stderr: string; error?: string; timedOut: boolean }>(server, '/v1/scripts', {
        script: 'enhance_prompt.py',
        args: { prompt, style: enhanceStyle, hint: entry?.label ?? arch },
      });
      const next = r.result?.prompt;
      if (!r.ok || !next) {
        const tail = (r.stderr || '').trim().split('\n').slice(-2).join(' ');
        throw new Error(r.error || tail || 'the enhancer returned nothing');
      }
      setBeforeEnhance(prompt);
      setSample(s => ({ ...s, prompt: next }));
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      setEnhanceError(/unknown script/i.test(msg) ? 'This GPU server is older than the Enhance button: rent a new one, or update its image, to use it.' : msg);
    } finally {
      setEnhancing(false);
    }
  };

  const modality = entry?.modality ?? 'image';
  const vram = health?.vram ? `${bytes(health.vram.used)} / ${bytes(health.vram.total)}` : null;
  const engineLine = ready
    ? health?.current
      ? `Generating ${health.current.arch}`
      : health?.active?.arch
        ? `Idle · ${health.active.arch} loaded`
        : 'Idle · no model loaded'
    : status?.engine
      ? `Engine ${status.engine.status}`
      : 'Engine off';

  return (
    <div className="gen">
      <PageHeader
        title="Generate"
        description="Images, video and audio with any model, and the LoRAs you trained, on a GPU server."
        actions={
          <div className="gen-head-actions">
            {gpuServers.length > 1 && (
              <label className="field-inline">
                <span>On</span>
                <Select value={server.id} onChange={e => onServer(e.target.value)} aria-label="GPU server">
                  {gpuServers.map(s => (
                    <option key={s.id} value={s.id}>
                      {s.name}
                    </option>
                  ))}
                </Select>
              </label>
            )}
            {isStopping ? (
              <>
                <button className="btn" disabled>
                  <Loader2 className="spin" /> Stopping…
                </button>
                {stopping && now - stopping.since > 8000 && (
                  <button className="btn btn-danger" onClick={forceStop}>
                    <OctagonX /> Force stop
                  </button>
                )}
              </>
            ) : ready ? (
              <button className="btn" onClick={stopEngine} disabled={busy}>
                <Square /> Stop engine
              </button>
            ) : null}
          </div>
        }
      />
      <ErrorNote error={engineError ?? statusError} />

      <div className={`gen-body${ready ? '' : ' is-off'}`}>
        <div className="gen-stage-col">
          <div className="gen-stage">
            <div className="gen-stage-bar">
              {running && <Loader2 size={14} className="spin" />}
              <span className="ellipsis">
                {running
                  ? statusLine
                  : selected
                    ? `${selected.arch} · seed ${selected.seed}${selected.seconds ? ` · ${selected.seconds.toFixed(1)}s${selected.steps ? ` / ${selected.steps} steps` : ''}` : ''}`
                    : engineLine}
              </span>
              {progress && (
                <span className="muted num">
                  step {progress.step}
                  {progress.total ? `/${progress.total}` : ''} · {progress.elapsed.toFixed(1)}s
                </span>
              )}
              <span className="gen-spacer" />
              {vram && <span className="muted num">VRAM {vram}</span>}
              {running && (
                <button className="btn btn-sm" onClick={cancel}>
                  Cancel
                </button>
              )}
              {!running && busyRequest && (
                <>
                  <span className="tone-warn">Engine busy: {health?.current?.arch}</span>
                  <button className="btn btn-sm" onClick={cancelBusy}>
                    Cancel
                  </button>
                </>
              )}
            </div>
            {progress?.total ? (
              <div className="gen-progress">
                <span style={{ width: `${Math.min(100, (progress.step / progress.total) * 100)}%` }} />
              </div>
            ) : null}
            <div className={`gen-canvas${showPreview ? '' : ' is-hidden'}`}>
              <canvas ref={canvasRef} />
              {ready && !running && framesRef.current.length === 0 && <span className="muted">Your generation appears here.</span>}
            </div>
            {!ready && (
              <div className="gen-start-wrap">
                <div className="gen-start">
                  <Sparkles className="gen-start-icon" aria-hidden />
                  <h2>Start the engine to generate</h2>
                  <p className="muted">
                    {isStarting
                      ? status?.engine?.status === 'queued'
                        ? training
                          ? `Waiting for ${training.name} to finish on this GPU: running both at once would run it out of memory. Cancel to keep the GPU for the run.`
                          : 'Waiting for the GPU to be free (a run may be training on it).'
                        : 'Starting. The first model load downloads its weights, which can take a while.'
                      : 'It keeps models loaded between generations and runs until you stop it.'}
                  </p>
                  {isStarting ? (
                    <div className="gen-start-row">
                      <button className="btn btn-primary" disabled>
                        <Loader2 className="spin" /> {status?.engine ? `Engine ${status.engine.status}…` : 'Starting…'}
                      </button>
                      <button className="btn" onClick={cancelStart}>
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <div className="gen-start-row">
                      {training && (
                        <p className="callout callout-warn gen-busy">
                          <span>
                            {training.type === 'caption' ? 'Captioning' : 'The run'} <strong>{training.name}</strong> is using {gpus.length > 1 ? `GPU ${gpuId}` : 'this GPU'}. The engine would only
                            start after it ends; running both at once would run the GPU out of memory.
                            {freeGpu || otherServers.length ? ' Use another GPU instead:' : ' To generate now, use another GPU server.'}
                            <span className="gen-busy-alts">
                              {freeGpu && (
                                <button className="btn btn-sm" onClick={() => setGpuId(String(freeGpu.index))}>
                                  GPU {freeGpu.index} · {freeGpu.name} (free)
                                </button>
                              )}
                              {otherServers.map(o => (
                                <button key={o.id} className="btn btn-sm" onClick={() => onServer(o.id)}>
                                  {o.name}
                                </button>
                              ))}
                              <a className="btn btn-sm btn-ghost" href={href({ page: 'monitor' })}>
                                Rent another GPU server
                              </a>
                            </span>
                          </span>
                        </p>
                      )}
                      {gpus.length > 1 && (
                        <Select value={gpuId} onChange={e => setGpuId(e.target.value)} aria-label="GPU">
                          {gpus.map(g => (
                            <option key={g.index} value={String(g.index)}>
                              GPU {g.index} · {g.name}
                            </option>
                          ))}
                        </Select>
                      )}
                      <button className="btn btn-primary" onClick={startEngine} disabled={busy}>
                        <Play /> Start engine{gpus.length === 1 ? ` on ${gpus[0].name}` : ''}
                      </button>
                    </div>
                  )}
                </div>
              </div>
            )}
            {!showPreview && selected && (
              <div className="gen-result">
                {selected.kind === 'video' ? (
                  <video key={selected.path} src={srcOf(selected)} controls autoPlay loop />
                ) : selected.kind === 'audio' ? (
                  <div className="gen-audio">
                    <p className="ellipsis" title={selected.prompt}>
                      {selected.prompt}
                    </p>
                    <audio key={selected.path} src={srcOf(selected)} controls autoPlay />
                  </div>
                ) : (
                  <a href={srcOf(selected)} target="_blank" rel="noreferrer">
                    <img key={selected.path} src={srcOf(selected)} alt={selected.prompt} />
                  </a>
                )}
              </div>
            )}
            {error && <div className="gen-error">{error}</div>}
          </div>
          <div className="gen-history">
            {running && (
              <button type="button" className={`gen-thumb${showPreview ? ' is-on' : ''}`} onClick={() => setShowPreview(true)} title="Back to the live preview">
                <canvas ref={thumbRef} />
                <Loader2 size={12} className="spin gen-thumb-badge" />
              </button>
            )}
            {!results.length && !running && <span className="muted">History</span>}
            {results.map(r => {
              const isPicked = picked.includes(r.path);
              const pct = backing[r.path];
              return (
                <span key={`${r.request_id}-${r.path}`} className="gen-thumb-wrap">
                  <button
                    type="button"
                    className={`gen-thumb${selected?.path === r.path && !showPreview && !picking ? ' is-on' : ''}${isPicked ? ' is-picked' : ''}`}
                    title={
                      picking
                        ? isPicked
                          ? 'Untick'
                          : 'Tick to keep'
                        : `${r.arch} · seed ${r.seed} · ${r.prompt}${r.offServer ? ' · only on storage (deleted from the GPU server)' : r.backed ? ' · kept in the gallery' : ''}`
                    }
                    aria-pressed={picking ? isPicked : undefined}
                    onClick={() => {
                      if (picking) return togglePick(r.path);
                      setSelected(r);
                      setShowPreview(false);
                    }}
                  >
                    {r.kind === 'video' ? <video src={srcOf(r)} muted /> : r.kind === 'audio' ? <span className="muted">audio</span> : <img src={srcOf(r, true)} alt="" />}
                    {picking && <span className="gen-thumb-tick">{isPicked && <Check size={12} />}</span>}
                    {pct !== undefined ? (
                      <span className="gen-thumb-cloud" title="Backing up">
                        <Loader2 size={12} className="spin" />
                      </span>
                    ) : (
                      r.backed &&
                      !picking &&
                      (r.offServer ? (
                        <span className="gen-thumb-cloud is-off" title="Only on storage: deleted from the GPU server">
                          <Cloud size={12} />
                        </span>
                      ) : (
                        <span className="gen-thumb-cloud" title="Kept in the gallery">
                          <CloudCheck size={12} />
                        </span>
                      ))
                    )}
                  </button>
                  {!picking && (
                    <button
                      type="button"
                      className="gen-thumb-x"
                      aria-label="Delete"
                      title={r.offServer ? 'Take off this list (it stays in the gallery)' : 'Delete'}
                      onClick={() => deleteResults([r])}
                    >
                      <X size={12} />
                    </button>
                  )}
                </span>
              );
            })}
            {results.length > 0 && !picking && (
              <button
                type="button"
                className="btn btn-icon btn-ghost gen-clear"
                title={collectionRemote.data ? 'Keep results in the gallery, with how they were made' : 'Add storage (S3) on the Storage page to keep results'}
                aria-label="Keep results in the gallery"
                disabled={!collectionRemote.data}
                onClick={() => {
                  setPicking(true);
                  setPicked([]);
                }}
              >
                <CloudUpload />
              </button>
            )}
            {results.length > 0 && !picking && (
              <button
                type="button"
                className="btn btn-icon btn-ghost gen-clear"
                title="Delete all results"
                aria-label="Delete all results"
                onClick={() => confirm(`Delete all ${results.length} results? Files on the GPU server are deleted for good; copies kept in the gallery stay there.`) && deleteResults(results)}
              >
                <Trash2 />
              </button>
            )}
          </div>
          {picking && (
            <div className="gen-backup-bar">
              <span className="num">{picked.length ? `${picked.length} ticked` : 'Tick the results to keep'}</span>
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => setPicked(picked.length === results.length ? [] : results.map(r => r.path))}>
                {picked.length === results.length ? 'Untick all' : 'Tick all'}
              </button>
              <span className="gen-backup-spacer" />
              {(collectionLoras.data?.length ?? 0) > 0 && (
                <Select value={sampleOf} onChange={e => setSampleOf(e.target.value)} aria-label="As samples of">
                  <option value="">Just the gallery</option>
                  {collectionLoras.data!.map(l => (
                    <option key={l.id} value={l.id}>
                      As samples of {l.name}
                    </option>
                  ))}
                </Select>
              )}
              <button type="button" className="btn btn-sm btn-primary" disabled={!picked.length || !collectionRemote.data} onClick={() => backUp()}>
                <CloudUpload /> Keep{picked.length ? ` ${picked.length}` : ''} in the gallery
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!picked.length || !collectionRemote.data}
                title="Keep them in the gallery, then delete them from the GPU server. They stay on this list, shown from storage."
                onClick={() => backUp(true)}
              >
                <Cloud /> Keep and free the server
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setPicking(false);
                  setPicked([]);
                }}
              >
                Cancel
              </button>
            </div>
          )}
        </div>

        <aside className="gen-side">
          <div className="gen-side-scroll">
            <Card id="model" title="Model" subtitle={useKreata ? `${kreataCheckpoint === 'raw' ? 'Krea 2 (raw)' : 'Krea 2 Turbo'} · kreata` : (entry?.label ?? arch)} cards={cards} setCards={setCards}>
              <label className="field">
                <span>Architecture</span>
                <Select value={arch} onChange={e => applyArch(e.target.value)}>
                  {archOptions.map(([group, list]) => (
                    <optgroup key={group} label={group.charAt(0).toUpperCase() + group.slice(1)}>
                      {list.map(a => {
                        const engs = enginesFor(a.arch);
                        return (
                          <option key={a.arch} value={a.arch}>
                            {a.label}
                            {engs.length > 1 ? ` · ${engs.join(' / ')}` : ''}
                          </option>
                        );
                      })}
                    </optgroup>
                  ))}
                </Select>
              </label>
              <label className="field">
                <span>Engine</span>
                {isKrea2 && health?.kreata ? (
                  <Select value={useKreata ? 'kreata' : ''} onChange={e => setKreata(e.target.value === 'kreata')}>
                    <option value="kreata">{arch === 'krea2' && !health.kreata_raw ? 'kreata (Rust, fast — switches to Krea 2 Turbo)' : 'kreata (Rust, fast)'}</option>
                    <option value="">ai-toolkit (Python)</option>
                  </Select>
                ) : (
                  <Select value="" disabled onChange={() => undefined}>
                    <option value="">ai-toolkit (Python)</option>
                  </Select>
                )}
                {useKreata ? (
                  <span className="quiet-note">
                    Uses <code>Comfy-Org/Krea-2</code> ({kreataCheckpoint === 'raw' ? 'Krea 2 Raw int8' : 'Krea 2 Turbo int8'} + Qwen3-VL 4B fp8, downloaded once) with your Krea 2 LoRAs.
                  </span>
                ) : (
                  <span className="quiet-note">
                    Supported engines for {entry?.label ?? arch}: {enginesFor(arch).join(', ')}.
                  </span>
                )}
              </label>
              {useKreata && (
                <>
                  <label className="field">
                    <span>High-res upscale</span>
                    <Select
                      value={kreataOpts.upscale}
                      onChange={e => setKreataOpts(k => ({ ...k, upscale: e.target.value as Required<KreataOpts>['upscale'] }))}
                    >
                      <option value="auto">Auto (off ≤ 1.2 MP, SEGA &gt; 1.2 MP)</option>
                      <option value="off">Off (fastest on ~1 MP canvases)</option>
                      <option value="sega">SEGA (recommended for &gt; 1.5 MP)</option>
                      <option value="yarn">YaRN (high-res RoPE extension)</option>
                    </Select>
                    <span className="quiet-note">
                      {sample.width ?? 1024}×{sample.height ?? 1024} ({(((sample.width ?? 1024) * (sample.height ?? 1024)) / 1048576).toFixed(1)} MP) → <code>--upscale {resolvedKreataUpscale}</code>
                    </span>
                  </label>
                  {kreataCheckpoint === 'raw' && (
                    <>
                      <div className="checks">
                        <label
                          className="check"
                          title="Dual Block Cache: skips redundant middle DiT blocks (0.12 cuts ~27% of blocks with PSNR 31.8 dB)."
                        >
                          <input
                            type="checkbox"
                            checked={kreataOpts.dbcache}
                            onChange={e => setKreataOpts(k => ({ ...k, dbcache: e.target.checked }))}
                          />
                          <span>DBCache</span>
                        </label>
                        <label
                          className="check"
                          title="Phase 2 CFG: skips the uncond pass on late steps when sigma <= threshold (default 0.25)."
                        >
                          <input
                            type="checkbox"
                            checked={kreataOpts.cfg_phase2}
                            onChange={e => setKreataOpts(k => ({ ...k, cfg_phase2: e.target.checked }))}
                          />
                          <span>Late-step CFG skip</span>
                        </label>
                      </div>
                      {kreataOpts.dbcache && (
                        <div className="gen-three">
                          <Num
                            label="Threshold"
                            hint="Residual L1 threshold (0.12 recommended; higher skips more blocks)"
                            value={kreataOpts.dbcache_threshold}
                            min={0.01}
                            max={1}
                            step={0.01}
                            onChange={v => setKreataOpts(k => ({ ...k, dbcache_threshold: v }))}
                          />
                          <Num
                            label="Blocks"
                            hint="Early compute blocks before cache check (default 6)"
                            value={kreataOpts.dbcache_blocks}
                            min={1}
                            max={40}
                            step={1}
                            onChange={v => setKreataOpts(k => ({ ...k, dbcache_blocks: Math.round(v) }))}
                          />
                          <Num
                            label="Tail"
                            hint="Final blocks always computed (default 0)"
                            value={kreataOpts.dbcache_tail_blocks}
                            min={0}
                            max={40}
                            step={1}
                            onChange={v => setKreataOpts(k => ({ ...k, dbcache_tail_blocks: Math.round(v) }))}
                          />
                          <Num
                            label="Warmup"
                            hint="Initial steps computed without caching (default 4)"
                            value={kreataOpts.dbcache_warmup}
                            min={0}
                            max={30}
                            step={1}
                            onChange={v => setKreataOpts(k => ({ ...k, dbcache_warmup: Math.round(v) }))}
                          />
                          <Num
                            label="Cooldown"
                            hint="Final steps always computed (default 2)"
                            value={kreataOpts.dbcache_cooldown}
                            min={0}
                            max={20}
                            step={1}
                            onChange={v => setKreataOpts(k => ({ ...k, dbcache_cooldown: Math.round(v) }))}
                          />
                          <Num
                            label="Max streak"
                            hint="Max consecutive cached steps (default 2)"
                            value={kreataOpts.dbcache_max_consecutive}
                            min={1}
                            max={20}
                            step={1}
                            onChange={v => setKreataOpts(k => ({ ...k, dbcache_max_consecutive: Math.round(v) }))}
                          />
                        </div>
                      )}
                      {kreataOpts.cfg_phase2 && (sample.guidance_scale ?? limits.guidance.def) > 1 && (
                        <div className="gen-two">
                          <Num
                            label="Phase 2 sigma"
                            hint="Switch to Phase 2 CFG once sigma <= this value (default 0.25)"
                            value={kreataOpts.cfg_phase2_sigma}
                            min={0.01}
                            max={1}
                            step={0.05}
                            onChange={v => setKreataOpts(k => ({ ...k, cfg_phase2_sigma: v }))}
                          />
                          <Num
                            label="Phase 2 scale"
                            hint="Guidance scale in Phase 2 (1.0 skips the uncond pass)"
                            value={kreataOpts.cfg_phase2_scale}
                            min={0}
                            max={15}
                            step={0.5}
                            onChange={v => setKreataOpts(k => ({ ...k, cfg_phase2_scale: v }))}
                          />
                        </div>
                      )}
                      <span className="quiet-note">
                        Fast Raw preset: DBCache + late-step CFG skip cut 28-step Raw time significantly. Uncheck either for exact reference sampling.
                      </span>
                    </>
                  )}
                </>
              )}
              {!useKreata && (
                <>
                  <label className="field">
                    <span>Name or path</span>
                    <input list="gen-nop" value={model.name_or_path ?? ''} placeholder="hub repo, local folder, or .safetensors" onChange={e => setModel(m => ({ ...m, name_or_path: e.target.value }))} />
                    <datalist id="gen-nop">{entry?.model?.name_or_path && <option value={entry.model.name_or_path} />}</datalist>
                  </label>
                  {'extras_name_or_path' in (entry?.model ?? {}) && (
                    <label className="field">
                      <span>Extras name or path</span>
                      <input value={model.extras_name_or_path ?? ''} onChange={e => setModel(m => ({ ...m, extras_name_or_path: e.target.value }))} />
                    </label>
                  )}
                  <div className="gen-two">
                    <label className="field">
                      <span>Quantize transformer</span>
                      <Select value={model.quantize ? model.qtype || 'convrot8' : ''} onChange={e => setModel(m => ({ ...m, quantize: !!e.target.value, qtype: e.target.value || undefined }))}>
                        <option value="">None (bf16)</option>
                        {qtypeOptions.map(o => (
                          <option key={o.value} value={o.value}>
                            {o.label}
                          </option>
                        ))}
                      </Select>
                    </label>
                    <label className="field">
                      <span>Quantize text encoder</span>
                      <Select value={model.quantize_te ? model.qtype_te || 'convrot8' : ''} onChange={e => setModel(m => ({ ...m, quantize_te: !!e.target.value, qtype_te: e.target.value || undefined }))}>
                        <option value="">None (bf16)</option>
                        {qtypeOptions.map(o => (
                          <option key={o.value} value={o.value}>
                            {o.label}
                          </option>
                        ))}
                      </Select>
                    </label>
                  </div>
                  <div className="checks">
                    <label className="check">
                      <input type="checkbox" checked={!!model.low_vram} onChange={e => setModel(m => ({ ...m, low_vram: e.target.checked }))} />
                      <span>Low VRAM</span>
                    </label>
                    <label className="check">
                      <input type="checkbox" checked={!!model.layer_offloading} onChange={e => setModel(m => ({ ...m, layer_offloading: e.target.checked }))} />
                      <span>Layer offloading</span>
                    </label>
                  </div>
                  {model.layer_offloading && (
                    <>
                      <label className="field">
                        <span>Transformer offload {Math.round((model.layer_offloading_transformer_percent ?? 1) * 100)}%</span>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          value={Math.round((model.layer_offloading_transformer_percent ?? 1) * 100)}
                          onChange={e => setModel(m => ({ ...m, layer_offloading_transformer_percent: Number(e.target.value) * 0.01 }))}
                        />
                      </label>
                      <label className="field">
                        <span>Text encoder offload {Math.round((model.layer_offloading_text_encoder_percent ?? 1) * 100)}%</span>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          value={Math.round((model.layer_offloading_text_encoder_percent ?? 1) * 100)}
                          onChange={e => setModel(m => ({ ...m, layer_offloading_text_encoder_percent: Number(e.target.value) * 0.01 }))}
                        />
                      </label>
                    </>
                  )}
                </>
              )}
            </Card>

            <Card id="loras" title="LoRAs" subtitle={loras.length ? `${activeLoras.length}/${loras.length} active` : 'none'} cards={cards} setCards={setCards}>
              {loras.map((l, i) => (
                <div key={l.path} className={`gen-lora${l.disabled ? ' is-off' : ''}`}>
                  <input
                    type="checkbox"
                    checked={!l.disabled}
                    aria-label={l.disabled ? 'Use this LoRA' : 'Bypass this LoRA'}
                    onChange={() => setLoras(loras.map((x, j) => (j === i ? { ...x, disabled: !x.disabled } : x)))}
                  />
                  <span className="ellipsis" title={l.path}>
                    {l.name}
                  </span>
                  <NumberInput
                    step={0.05}
                    min={-2}
                    max={3}
                    value={l.strength}
                    fallback={1}
                    aria-label="Strength"
                    onValue={n => setLoras(loras.map((x, j) => (j === i ? { ...x, strength: n } : x)))}
                  />
                  <button type="button" className="btn btn-icon btn-ghost" aria-label="Remove" onClick={() => setLoras(loras.filter(x => x.path !== l.path))}>
                    <X size={14} />
                  </button>
                </div>
              ))}
              {loading && (
                <p className="muted gen-lora-loading">
                  <Loader2 size={14} className="spin" /> {loading}
                </p>
              )}
              <button type="button" className="btn btn-sm" onClick={() => setPickLora(true)}>
                <Plus size={14} /> Add LoRA
              </button>
              {limits.showMergeMode ? (
                <label
                  className="check"
                  title="Off: each LoRA is applied as an extra term, so strength changes and adding or removing a LoRA never reload the model. On: the deltas are merged into the weights (slightly faster per step; changing the set reloads)."
                >
                  <input type="checkbox" checked={model.lora_mode === 'merge'} onChange={e => setModel(m => ({ ...m, lora_mode: e.target.checked ? 'merge' : 'hook' }))} />
                  <span>Merge into weights</span>
                </label>
              ) : (
                activeLoras.length > 0 && <span className="quiet-note">kreata bakes LoRAs into its INT8 weights once and keeps them warm in VRAM until the checkpoint or LoRAs change.</span>
              )}
            </Card>

            <Card id="prompt" title="Prompt" cards={cards} setCards={setCards}>
              {entry?.sampleTags ? (
                Object.entries(entry.sampleTags).map(([k, tag]) => {
                  const tags = tagsToObj(sample.prompt || '');
                  const setTag = (v: unknown) => setSample(s => ({ ...s, prompt: objToTags({ ...tagsToObj(s.prompt || ''), [k]: v }) }));
                  return (
                    <label key={k} className="field">
                      <span>{tag.title}</span>
                      {tag.type === 'multiline' ? (
                        <textarea rows={3} value={tags[k] ?? ''} onChange={e => setTag(e.target.value)} />
                      ) : (
                        <input type={tag.type === 'number' ? 'number' : 'text'} value={tags[k] ?? ''} onChange={e => setTag(tag.type === 'number' ? Number(e.target.value) : e.target.value)} />
                      )}
                    </label>
                  );
                })
              ) : (
                <div className="field">
                  <span>Prompt</span>
                  <textarea
                    aria-label="Prompt"
                    rows={5}
                    value={sample.prompt ?? ''}
                    placeholder={modality === 'audio' ? 'song description, lyrics, bpm…' : 'describe what to generate'}
                    onChange={e => setSample(s => ({ ...s, prompt: e.target.value }))}
                  />
                  {modality !== 'audio' && (
                    <span className="gen-enhance">
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={enhancing || !String(sample.prompt ?? '').trim()}
                        onClick={enhance}
                        title="Rewrite the prompt with a small model on this GPU server. The first time downloads it (about 3.5 GB)."
                      >
                        {enhancing ? <Loader2 className="spin" /> : <Sparkles />}
                        {enhancing ? 'Enhancing…' : 'Enhance'}
                      </button>
                      <Select value={enhanceStyle} onChange={e => setEnhanceStyle(e.target.value as 'detailed' | 'faithful')} aria-label="Enhance style">
                        <option value="detailed">Add detail</option>
                        <option value="faithful">Keep it close</option>
                      </Select>
                      {beforeEnhance !== null && !enhancing && (
                        <button
                          type="button"
                          className="btn btn-sm btn-ghost"
                          onClick={() => {
                            setSample(s => ({ ...s, prompt: beforeEnhance }));
                            setBeforeEnhance(null);
                          }}
                        >
                          Undo
                        </button>
                      )}
                    </span>
                  )}
                  {enhanceError && <span className="gen-enhance-error">{enhanceError}</span>}
                </div>
              )}
              {(sample.guidance_scale ?? 4) > 1 && modality !== 'audio' && (
                <label className="field">
                  <span>Negative prompt</span>
                  <textarea rows={2} value={sample.negative_prompt ?? ''} onChange={e => setSample(s => ({ ...s, negative_prompt: e.target.value }))} />
                </label>
              )}
              {modality !== 'audio' && !entry?.sizeLocked && <SizePicker width={sample.width ?? 1024} height={sample.height ?? 1024} onPick={(w, h) => setSample(s => ({ ...s, width: w, height: h }))} />}
              <div className="gen-three">
                {modality !== 'audio' && (
                  <>
                    <Num label="Width" value={sample.width ?? 1024} min={limits.size.min} max={limits.size.max} step={limits.size.step} onChange={v => setSample(s => ({ ...s, width: v }))} />
                    <Num label="Height" value={sample.height ?? 1024} min={limits.size.min} max={limits.size.max} step={limits.size.step} onChange={v => setSample(s => ({ ...s, height: v }))} />
                  </>
                )}
                <Num
                  label="Steps"
                  hint={limits.steps.hint ?? `${limits.steps.min}–${limits.steps.max}`}
                  value={sample.num_inference_steps ?? limits.steps.def}
                  min={limits.steps.min}
                  max={limits.steps.max}
                  onChange={v => setSample(s => ({ ...s, num_inference_steps: v }))}
                />
                <Num
                  label="Guidance"
                  hint={limits.guidance.hint ?? `${limits.guidance.min}–${limits.guidance.max}`}
                  value={sample.guidance_scale ?? limits.guidance.def}
                  min={limits.guidance.min}
                  max={limits.guidance.max}
                  step={limits.guidance.step}
                  onChange={v => setSample(s => ({ ...s, guidance_scale: v }))}
                />
                <Num label="Seed" hint="-1 picks a random seed" value={sample.seed ?? -1} min={-1} onChange={v => setSample(s => ({ ...s, seed: v }))} />
                {modality === 'audio' && sample.duration !== undefined && (
                  <Num label="Duration (s)" value={sample.duration} min={1} max={600} onChange={v => setSample(s => ({ ...s, duration: v }))} />
                )}
                {modality === 'video' && (
                  <>
                    <Num label="Frames" value={sample.num_frames ?? 33} min={1} max={1000} onChange={v => setSample(s => ({ ...s, num_frames: v }))} />
                    <Num label="FPS" value={sample.fps ?? 16} min={1} max={60} onChange={v => setSample(s => ({ ...s, fps: v }))} />
                  </>
                )}
              </div>
            </Card>
          </div>
          <div className="gen-action">
            <label className="gen-batch" title="How many images one click makes. A fixed seed counts up (42, 43, …); -1 picks a new seed each time.">
              <span>Batch</span>
              <NumberInput min={1} max={32} integer clamp fallback={1} value={batch} onValue={setBatch} aria-label="Batch" />
            </label>
            <button className="btn btn-primary" onClick={generate} disabled={!ready || !model.name_or_path || submitting} title={running ? 'Adds to the queue (Ctrl/Cmd + Enter)' : 'Ctrl/Cmd + Enter'}>
              {running ? <Loader2 className="spin" /> : <Sparkles />} {running ? 'Queue' : 'Generate'}
              {batch > 1 ? ` ${batch}` : ''}
            </button>
            {running && (
              <button className="btn" onClick={cancel} title="Stop this image; the queue carries on">
                Cancel
              </button>
            )}
          </div>
          {queued > 0 && (
            <div className="gen-queue">
              <span className="num">
                {queued} queued on {server.name}
                {running ? ' after this one' : ''}
              </span>
              <button type="button" className="btn btn-sm btn-ghost" onClick={clearQueue}>
                Clear queue
              </button>
            </div>
          )}
        </aside>
      </div>
      <EngineLog server={server} jobId={engineJob ?? starting} line={running ? statusLine || 'Generating' : error || engineLine} />
      {pickLora && <LoraLibrary server={server} onClose={() => setPickLora(false)} onPick={addLora} />}
    </div>
  );
}

/** Upstream's GenerateFooter: the engine's state, and its job log on demand. */
function EngineLog({ server, jobId, line }: { server: Server; jobId: string | null; line: string }) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState('');
  const pre = useRef<HTMLPreElement>(null);
  useEffect(() => {
    if (!open || !jobId) return;
    let alive = true;
    const load = () =>
      get<{ text: string }>(server, `/v1/jobs/${jobId}/log?offset=-12000`)
        .then(r => alive && setText(r.text))
        .catch(() => undefined);
    load();
    const t = setInterval(load, 3000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [open, jobId, server]);
  useEffect(() => {
    if (pre.current) pre.current.scrollTop = pre.current.scrollHeight;
  }, [text]);
  return (
    <div className="gen-log">
      <button type="button" className="gen-log-head" aria-expanded={open} onClick={() => setOpen(o => !o)} disabled={!jobId}>
        {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        <span className="ellipsis">{line}</span>
        <span className="muted">{jobId ? 'Engine log' : ''}</span>
      </button>
      {open && jobId && (
        <pre ref={pre} className="code-block gen-log-body">
          {text || 'No output yet.'}
        </pre>
      )}
    </div>
  );
}
