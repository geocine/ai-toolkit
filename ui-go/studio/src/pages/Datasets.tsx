// Datasets kept on the studio's own server (the studio API keeps datasets
// too, so they outlive the GPU servers): add photos, crop them like a bulk
// crop tool, caption them with a model that runs on a GPU server (the photos
// are copied there and the captions come back here), and send the dataset to
// a GPU server to train on it.
import { ArrowLeft, Crop, Download, FileArchive, Images, Send, Sparkles, Upload } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from 'react';
import { Select } from '../components/Select';
import { Callout, Empty, ErrorNote, PageHeader, Progress, Section, useLoad } from '../components/ui';
import { ApiError, call, get, mediaUrl, post, signedDownload, upload, url, type CaptionCatalog, type Dataset, type DatasetDetail, type DatasetItem, type Items, type Server } from '../lib/api';
import { isHome } from '../lib/auth';
import { useStudio } from '../lib/context';
import { machines } from '../lib/provision';
import type { Machine } from '../lib/provisionTypes';
import { go, href } from '../lib/route';

export interface RemoteTask {
  kind: 'send' | 'caption';
  machine_id: string;
  machine: string;
  remote: string;
  state: 'copying' | 'captioning' | 'done' | 'failed';
  done: number;
  total: number;
  captioned: number;
  kept: number;
  detail: string;
  error: string;
  started_at: string;
  updated_at: string;
  captioner?: string;
}
type Detail = DatasetDetail & { remote_task?: RemoteTask | null };

const enc = encodeURIComponent;
const isActiveTask = (t?: RemoteTask | null) => !!t && (t.state === 'copying' || t.state === 'captioning');

/** The server the datasets are kept on: the one serving this studio, else the one in use. */
function useOwner(): Server | null {
  const { servers, active } = useStudio();
  return servers.find(s => !s.machine && isHome(s)) ?? (active && !active.machine ? active : null) ?? active ?? null;
}

/** A GPU server's API, reached through the server that created it. */
function relayed(owner: Server, m: Machine): Server {
  return { id: `${owner.id}:${m.id}`, name: m.name, base: owner.base.replace(/\/$/, '') + m.relay_path, token: owner.token };
}

export function DatasetsPage({ name }: { name?: string }) {
  const owner = useOwner();
  if (!owner) return <PageHeader title="Datasets" description="Add a server first: datasets are kept on a server." />;
  return name ? <DatasetView server={owner} name={name} /> : <DatasetList server={owner} />;
}

interface ArchiveResult {
  added: number;
  skipped: string[];
}

/**
 * Sends a zip of photos and captions into a dataset (POST
 * /v1/datasets/{name}/archive, the raw zip as the body) with upload progress.
 * The server unpacks it safely: captions stay beside their photos, one folder
 * the zip wraps everything in is dropped, hidden and macOS files are skipped.
 */
function uploadZip(s: Server, name: string, file: File, onProgress: (done: number) => void): Promise<ArchiveResult> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url(s, `/v1/datasets/${enc(name)}/archive`));
    if (s.token) xhr.setRequestHeader('Authorization', `Bearer ${s.token}`);
    xhr.setRequestHeader('Content-Type', 'application/zip');
    xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded);
    xhr.onerror = () => reject(new ApiError(0, 'network', 'upload failed: network error'));
    xhr.onload = () => {
      let body: any = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* empty */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as ArchiveResult);
      else reject(new ApiError(xhr.status, body?.error?.code ?? 'http_' + xhr.status, body?.error?.message ?? xhr.statusText));
    };
    xhr.send(file);
  });
}

const safeName = (raw: string) =>
  raw
    .trim()
    .replace(/\.zip$/i, '')
    .replace(/[^A-Za-z0-9._-]+/g, '_')
    .replace(/^[._-]+/, '');

/** A zip picker that sends the file into a dataset, with progress. */
function ZipButton({ label, onFile, busy }: { label: string; onFile: (f: File) => void; busy: string | null }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <input
        ref={input}
        type="file"
        accept=".zip,application/zip"
        hidden
        onChange={e => {
          const f = e.target.files?.[0];
          e.target.value = '';
          if (f) onFile(f);
        }}
      />
      <button type="button" className="btn" disabled={!!busy} onClick={() => input.current?.click()}>
        <FileArchive />
        {busy ?? label}
      </button>
    </>
  );
}

const pct = (done: number, total: number) => `Uploading ${Math.round((done / Math.max(1, total)) * 100)}%`;

function DatasetList({ server }: { server: Server }) {
  const list = useLoad(server, s => get<Items<Dataset>>(s, '/v1/datasets'), []);
  const [name, setName] = useState('');
  const [error, setError] = useState<unknown>(null);
  const create = async () => {
    const n = name
      .trim()
      .replace(/[^A-Za-z0-9._-]+/g, '_')
      .replace(/^[._-]+/, '');
    if (!n) return;
    setError(null);
    try {
      await post(server, '/v1/datasets', { name: n });
      go({ page: 'datasets', name: n });
    } catch (e) {
      setError(e);
    }
  };
  const items = list.data?.items ?? [];
  const [zipBusy, setZipBusy] = useState<string | null>(null);
  // a zip becomes a new dataset named after the file (made unique)
  const importZip = async (f: File) => {
    setError(null);
    const base = safeName(name || f.name) || 'dataset';
    const taken = new Set(items.map(d => d.name));
    let n = base;
    for (let i = 2; taken.has(n); i++) n = `${base}_${i}`;
    try {
      setZipBusy('Creating…');
      await post(server, '/v1/datasets', { name: n });
      await uploadZip(server, n, f, done => setZipBusy(pct(done, f.size)));
      go({ page: 'datasets', name: n });
    } catch (e) {
      setError(e);
    } finally {
      setZipBusy(null);
    }
  };
  return (
    <>
      <PageHeader
        title="Datasets"
        description="Photos and captions kept on this server, so they stay when a GPU server is deleted. Crop them, caption them with a model on a GPU server, then send them to one to train."
      />
      <Section title="New dataset">
        <form
          className="card row dataset-new"
          onSubmit={e => {
            e.preventDefault();
            create();
          }}
        >
          <input value={name} onChange={e => setName(e.target.value)} placeholder="e.g. jihan-faces" aria-label="Dataset name" maxLength={128} />
          <button className="btn btn-primary" type="submit" disabled={!name.trim() || !!zipBusy}>
            Create
          </button>
          <ZipButton label="Import a zip" busy={zipBusy} onFile={importZip} />
        </form>
        <p className="muted dataset-zip-note">A zip of photos with their captions (a .txt of the same name beside each photo) imports as it is, ready to train.</p>
        <ErrorNote error={error} />
      </Section>
      <Section title="On this server">
        <ErrorNote error={list.error} />
        {list.data && !items.length ? (
          <Empty icon={<Images />}>No datasets yet.</Empty>
        ) : (
          <ul className="dataset-list">
            {items.map(d => (
              <li key={d.name}>
                <a className="card dataset-row" href={href({ page: 'datasets', name: d.name })}>
                  <span className="dataset-row-name">{d.name}</span>
                  <span className="muted num">
                    {d.images} photo{d.images === 1 ? '' : 's'} · {d.captions} captioned
                  </span>
                </a>
              </li>
            ))}
          </ul>
        )}
      </Section>
    </>
  );
}

function DatasetView({ server, name }: { server: Server; name: string }) {
  const ds = useLoad(server, s => get<Detail>(s, `/v1/datasets/${enc(name)}?limit=5000`), [name]);
  const d = ds.data;
  const task = d?.remote_task;
  // follow a running copy or caption
  useEffect(() => {
    if (!isActiveTask(task)) return;
    const t = setInterval(() => document.visibilityState === 'visible' && ds.reload(), 2500);
    return () => clearInterval(t);
  }, [task?.state, task?.started_at]); // eslint-disable-line react-hooks/exhaustive-deps
  const [tab, setTab] = useState<'photos' | 'crop' | 'captions' | 'send'>('photos');
  const ready = useLoad(server, s => machines(s, true).then(list => list.filter(m => m.status === 'ready')), []);
  const [zipBusy, setZipBusy] = useState<string | null>(null);
  const [zipNote, setZipNote] = useState<string | null>(null);
  const [zipError, setZipError] = useState<unknown>(null);
  const addZip = async (f: File) => {
    setZipError(null);
    setZipNote(null);
    try {
      const r = await uploadZip(server, name, f, done => setZipBusy(pct(done, f.size)));
      setZipNote(`${r.added} file${r.added === 1 ? '' : 's'} added from ${f.name}${r.skipped.length ? `; ${r.skipped.length} skipped (hidden or system files)` : ''}.`);
      ds.reload();
    } catch (e) {
      setZipError(e);
    } finally {
      setZipBusy(null);
    }
  };
  const exportZip = async () => {
    setZipError(null);
    try {
      await signedDownload(server, `/v1/datasets/${enc(name)}/archive`);
    } catch (e) {
      setZipError(e);
    }
  };

  return (
    <>
      <PageHeader
        title={name}
        description={d ? `${d.images} photo${d.images === 1 ? '' : 's'} · ${d.captions} captioned` : undefined}
        actions={
          <>
            <ZipButton label="Add a zip" busy={zipBusy} onFile={addZip} />
            <button type="button" className="btn" onClick={exportZip} disabled={!d?.images} title="Photos, captions and control images; caches are left out">
              <Download />
              Export as zip
            </button>
            <a className="btn btn-ghost" href={href({ page: 'datasets' })}>
              <ArrowLeft />
              All datasets
            </a>
          </>
        }
      />
      <ErrorNote error={ds.error ?? zipError} />
      {zipNote && <Callout kind="ok">{zipNote}</Callout>}
      {task && <TaskLine task={task} />}
      <div className="tabs" role="tablist" aria-label="Dataset">
        {(
          [
            ['photos', 'Photos'],
            ['crop', 'Crop'],
            ['captions', 'Captions'],
            ['send', 'Send to a GPU server'],
          ] as const
        ).map(([k, l]) => (
          <button key={k} type="button" role="tab" aria-selected={tab === k} className={tab === k ? 'tab is-active' : 'tab'} onClick={() => setTab(k)}>
            {l}
          </button>
        ))}
      </div>
      {d && tab === 'photos' && <PhotosTab server={server} d={d} onChange={ds.reload} />}
      {d && tab === 'crop' && <CropTab server={server} d={d} onDone={() => (ds.reload(), setTab('photos'))} />}
      {d && tab === 'captions' && <CaptionsTab server={server} d={d} gpus={ready.data ?? []} busy={isActiveTask(task)} onChange={ds.reload} />}
      {d && tab === 'send' && <SendTab server={server} d={d} gpus={ready.data ?? []} busy={isActiveTask(task)} onChange={ds.reload} />}
    </>
  );
}

function TaskLine({ task }: { task: RemoteTask }) {
  const what = task.kind === 'send' ? `Sending to ${task.machine}` : `Captioning on ${task.machine}`;
  if (task.state === 'failed') return <Callout kind="warn">{`${what} failed: ${task.error}`}</Callout>;
  if (task.state === 'done') {
    const extra = task.kind === 'caption' ? ` ${task.captioned} caption${task.captioned === 1 ? '' : 's'} written${task.kept ? `, ${task.kept} you edited here kept` : ''}.` : '';
    return <Callout kind="ok">{`${task.detail || what + ': done'}.${extra}`}</Callout>;
  }
  const copying = task.state === 'copying';
  return (
    <div className="card dataset-task">
      <p>
        {task.detail || what}
        {copying && task.total > 0 && (
          <span className="muted num">
            {' '}
            · {task.done} / {task.total} files
          </span>
        )}
        {task.kind === 'caption' && task.captioned > 0 && <span className="muted num"> · {task.captioned} captions back</span>}
      </p>
      <Progress value={copying ? task.done : 0} max={copying ? task.total : null} indeterminate={!copying} />
      <small className="muted">This server runs it: you can close the page.</small>
    </div>
  );
}

function photoPath(d: Detail, it: DatasetItem) {
  return `${d.path.replace(/[\\/]$/, '')}/${it.file}`;
}

function PhotosTab({ server, d, onChange }: { server: Server; d: Detail; onChange: () => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [progress, setProgress] = useState<[number, number] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const add = async (files: FileList | null) => {
    if (!files?.length) return;
    setError(null);
    setProgress([0, 1]);
    try {
      await upload(server, `/v1/datasets/${enc(d.name)}/files?on_conflict=rename`, [...files], (a, b) => setProgress([a, b]));
      onChange();
    } catch (e) {
      setError(e);
    } finally {
      setProgress(null);
    }
  };
  return (
    <Section
      title="Photos"
      description="Photos with a .txt of the same name keep it as their caption."
      actions={
        <button className="btn" onClick={() => input.current?.click()} disabled={!!progress}>
          <Upload />
          Add photos
        </button>
      }
    >
      <input ref={input} type="file" multiple accept="image/*,.txt" hidden onChange={e => (add(e.target.files), (e.target.value = ''))} />
      {progress && <Progress value={progress[0]} max={progress[1]} />}
      <ErrorNote error={error} />
      {!d.items.length ? (
        <Empty icon={<Images />}>No photos yet.</Empty>
      ) : (
        <ul className="photo-grid">
          {d.items.map(it => (
            <li key={it.file} className="photo-tile">
              <img src={mediaUrl(server, photoPath(d, it), true)} alt="" loading="lazy" />
              <span className="photo-name" title={it.file}>
                {it.file}
              </span>
              <span className="muted num photo-size">{it.width && it.height ? `${it.width} × ${it.height}` : ''}</span>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

// ---- crop ----

const SIZES: { label: string; w: number; h: number }[] = [
  { label: '1024 × 1024 (square)', w: 1024, h: 1024 },
  { label: '832 × 1216 (portrait, SDXL/Flux)', w: 832, h: 1216 },
  { label: '1216 × 832 (landscape, SDXL/Flux)', w: 1216, h: 832 },
  { label: '896 × 1152 (portrait)', w: 896, h: 1152 },
  { label: '1152 × 896 (landscape)', w: 1152, h: 896 },
  { label: '768 × 1024 (3:4)', w: 768, h: 1024 },
  { label: '1024 × 768 (4:3)', w: 1024, h: 768 },
  { label: '512 × 512 (SD 1.5)', w: 512, h: 512 },
];

type Win = { cx: number; cy: number; s: number; skip: boolean };

/** The largest window of aspect a (w/h) inside a photo of aspect pa, as fractions. */
function fitWindow(pa: number, a: number): [number, number] {
  return pa > a ? [a / pa, 1] : [1, pa / a];
}

function windowRect(pa: number, a: number, w: Win) {
  const [fw, fh] = fitWindow(pa, a);
  const ww = fw * w.s;
  const wh = fh * w.s;
  const x = Math.min(Math.max(w.cx - ww / 2, 0), 1 - ww);
  const y = Math.min(Math.max(w.cy - wh / 2, 0), 1 - wh);
  return { x, y, w: ww, h: wh };
}

function CropTab({ server, d, onDone }: { server: Server; d: Detail; onDone: () => void }) {
  const [size, setSize] = useState('0');
  const [cw, setCw] = useState(1024);
  const [ch, setCh] = useState(1024);
  const [scale, setScale] = useState(true);
  const preset = size === 'custom' ? null : SIZES[Number(size)];
  const W = preset ? preset.w : cw;
  const H = preset ? preset.h : ch;
  const aspect = W / Math.max(1, H);
  const photos = useMemo(() => d.items.filter(it => it.width && it.height), [d.items]);
  const [wins, setWins] = useState<Record<string, Win>>({});
  const win = (f: string): Win => wins[f] ?? { cx: 0.5, cy: 0.5, s: 1, skip: false };
  const setWin = (f: string, p: Partial<Win>) => setWins(v => ({ ...v, [f]: { ...win(f), ...p } }));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const todo = photos.filter(it => !win(it.file).skip);

  const apply = async () => {
    setBusy(true);
    setError(null);
    try {
      const crops = todo.map(it => {
        const r = windowRect(it.width! / it.height!, aspect, win(it.file));
        return { file: it.file, x: r.x, y: r.y, w: r.w, h: r.h, ...(scale ? { width: W, height: H } : {}) };
      });
      await post(server, `/v1/datasets/${enc(d.name)}/photos/fix`, { ops: [{ op: 'crop', crops }], apply: true });
      setWins({});
      onDone();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Section title="Crop" description="Drag a photo to move its frame; scroll on it to zoom. Each original is kept aside, so a crop can be undone from the photo checks.">
      <div className="card crop-controls">
        <label className="field">
          <span>Size</span>
          <Select value={size} onChange={e => setSize(e.target.value)}>
            {SIZES.map((s, i) => (
              <option key={s.label} value={String(i)}>
                {s.label}
              </option>
            ))}
            <option value="custom">Custom</option>
          </Select>
        </label>
        {size === 'custom' && (
          <div className="field crop-custom">
            <span>Width × height</span>
            <div className="row">
              <input className="num" type="number" min={64} max={8192} value={cw} onChange={e => setCw(Math.max(1, Number(e.target.value) || 1))} aria-label="Width" />
              <span>×</span>
              <input className="num" type="number" min={64} max={8192} value={ch} onChange={e => setCh(Math.max(1, Number(e.target.value) || 1))} aria-label="Height" />
            </div>
          </div>
        )}
        <label className="check">
          <input type="checkbox" checked={scale} onChange={e => setScale(e.target.checked)} />
          Scale to {W} × {H} (off: keep the cropped pixels)
        </label>
        <div className="row crop-apply">
          <span className="muted num">
            {todo.length} of {photos.length} photos
          </span>
          <button className="btn btn-primary" disabled={busy || !todo.length} onClick={apply}>
            <Crop />
            {busy ? 'Cropping…' : `Crop ${todo.length}`}
          </button>
        </div>
        <ErrorNote error={error} />
      </div>
      <ul className="crop-grid">
        {photos.map(it => (
          <CropTile key={it.file} src={mediaUrl(server, photoPath(d, it), true)} item={it} aspect={aspect} win={win(it.file)} onChange={p => setWin(it.file, p)} />
        ))}
      </ul>
    </Section>
  );
}

function CropTile({ src, item, aspect, win, onChange }: { src: string; item: DatasetItem; aspect: number; win: Win; onChange: (p: Partial<Win>) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; cx: number; cy: number } | null>(null);
  const pa = item.width! / item.height!;
  const r = windowRect(pa, aspect, win);
  const down = (e: RPointerEvent) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    // start from where the frame is drawn (it may be clamped)
    drag.current = { x: e.clientX, y: e.clientY, cx: r.x + r.w / 2, cy: r.y + r.h / 2 };
  };
  const move = (e: RPointerEvent) => {
    const s = drag.current;
    const b = box.current?.getBoundingClientRect();
    if (!s || !b) return;
    const cx = Math.min(Math.max(s.cx + (e.clientX - s.x) / b.width, r.w / 2), 1 - r.w / 2);
    const cy = Math.min(Math.max(s.cy + (e.clientY - s.y) / b.height, r.h / 2), 1 - r.h / 2);
    onChange({ cx, cy });
  };
  // the wheel zooms the frame, so the page must not scroll under it: React's
  // wheel listener is passive, a native one can prevent the scroll
  const zoom = useRef((e: WheelEvent) => void e);
  zoom.current = (e: WheelEvent) => {
    e.preventDefault();
    onChange({ s: Math.min(1, Math.max(0.3, win.s * (e.deltaY > 0 ? 1.06 : 1 / 1.06))) });
  };
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const on = (e: WheelEvent) => zoom.current(e);
    el.addEventListener('wheel', on, { passive: false });
    return () => el.removeEventListener('wheel', on);
  }, []);
  return (
    <li className={win.skip ? 'crop-tile is-skipped' : 'crop-tile'}>
      <div ref={box} className="crop-box" style={{ aspectRatio: `${item.width} / ${item.height}` }} onPointerDown={down} onPointerMove={move} onPointerUp={() => (drag.current = null)}>
        <img src={src} alt="" draggable={false} loading="lazy" />
        {!win.skip && <div className="crop-window" style={{ left: `${r.x * 100}%`, top: `${r.y * 100}%`, width: `${r.w * 100}%`, height: `${r.h * 100}%` }} />}
      </div>
      <label className="check crop-tile-foot">
        <input type="checkbox" checked={!win.skip} onChange={e => onChange({ skip: !e.target.checked })} />
        <span className="ellipsis" title={item.file}>
          {item.file}
        </span>
      </label>
    </li>
  );
}

// ---- captions ----

function GpuPick({ gpus, value, onChange }: { gpus: Machine[]; value: string; onChange: (id: string) => void }) {
  if (!gpus.length)
    return (
      <p className="quiet-note">
        No GPU server is ready. <a href={href({ page: 'rent' })}>Rent one</a>, or start one from GPU servers: it lends its GPU and goes back to work after.
      </p>
    );
  return (
    <label className="field">
      <span>GPU server</span>
      <Select value={value} onChange={e => onChange(e.target.value)}>
        {gpus.map(m => (
          <option key={m.id} value={m.id}>
            {m.name}
          </option>
        ))}
      </Select>
    </label>
  );
}

const CAPTION = 'config.process[0].caption.';

function CaptionsTab({ server, d, gpus, busy, onChange }: { server: Server; d: Detail; gpus: Machine[]; busy: boolean; onChange: () => void }) {
  const [gpu, setGpu] = useState('');
  const pick = gpus.find(m => m.id === gpu) ?? gpus[0] ?? null;
  // the captioners come from the GPU server: it runs them
  const cat = useLoad(server, s => (pick ? get<CaptionCatalog>(relayed(s, pick), '/v1/templates/captioners') : Promise.resolve(null)), [pick?.id]);
  const [name, setName] = useState('');
  const [model, setModel] = useState('');
  const [prompt, setPrompt] = useState('');
  const [recaption, setRecaption] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [starting, setStarting] = useState(false);
  const list = cat.data?.captioners ?? [];
  const c = list.find(x => x.name === name);
  useEffect(() => {
    const first = list.find(x => x.name === 'Qwen3VLCaptioner') ?? list[0];
    if (first && !list.some(x => x.name === name)) {
      setName(first.name);
      setModel(String(first.defaults[CAPTION + 'model_name_or_path'] ?? first.model_options[0]?.value ?? ''));
      setPrompt(String(first.defaults[CAPTION + 'caption_prompt'] ?? ''));
    }
  }, [cat.data]); // eslint-disable-line react-hooks/exhaustive-deps

  const start = async () => {
    if (!c || !pick) return;
    setStarting(true);
    setError(null);
    try {
      await post(server, `/v1/datasets/${enc(d.name)}/caption`, {
        machine_id: pick.id,
        captioner: c.name,
        model,
        prompt: c.additional_sections.includes('caption.caption_prompt') ? prompt : undefined,
        recaption,
        overrides: c.additional_sections.includes('caption.max_new_tokens') && Number(c.defaults[CAPTION + 'max_new_tokens'] ?? 0) < 384 ? { 'caption.max_new_tokens': 384 } : undefined,
      });
      onChange();
    } catch (e) {
      setError(e);
    } finally {
      setStarting(false);
    }
  };

  return (
    <>
      <Section
        title="Caption with a model"
        description="The photos are copied to the GPU server, captioned there, and each caption comes back here as it is written. A caption you edit here meanwhile is kept."
      >
        <div className="card auto-caption">
          <div className="auto-caption-head">
            <Sparkles aria-hidden />
            <p>Runs on a GPU server</p>
          </div>
          <div className="form-grid">
            <GpuPick gpus={gpus} value={pick?.id ?? ''} onChange={setGpu} />
            {pick && (
              <label className="field">
                <span>Captioner</span>
                <Select
                  value={name}
                  onChange={e => {
                    const next = list.find(x => x.name === e.target.value);
                    if (!next) return;
                    setName(next.name);
                    setModel(String(next.defaults[CAPTION + 'model_name_or_path'] ?? next.model_options[0]?.value ?? ''));
                    setPrompt(String(next.defaults[CAPTION + 'caption_prompt'] ?? ''));
                  }}
                  disabled={!list.length}
                >
                  {list.map(x => (
                    <option key={x.name} value={x.name}>
                      {x.label}
                    </option>
                  ))}
                </Select>
              </label>
            )}
            {c && c.model_options.length > 0 && (
              <label className="field">
                <span>Model</span>
                <Select value={model} onChange={e => setModel(e.target.value)}>
                  {c.model_options.map(o => (
                    <option key={String(o.value)} value={String(o.value)}>
                      {o.label}
                    </option>
                  ))}
                </Select>
              </label>
            )}
            {c?.additional_sections.includes('caption.caption_prompt') && (
              <label className="field field-wide">
                <span>Prompt</span>
                <textarea rows={3} value={prompt} onChange={e => setPrompt(e.target.value)} />
              </label>
            )}
          </div>
          <ErrorNote error={cat.error} />
          <div className="row">
            <label className="check">
              <input type="checkbox" checked={recaption} onChange={e => setRecaption(e.target.checked)} />
              Replace existing captions
            </label>
            <button className="btn btn-primary" disabled={!c || !pick || busy || starting} onClick={start}>
              {busy ? 'Working…' : starting ? 'Starting…' : 'Caption'}
            </button>
          </div>
          <ErrorNote error={error} />
        </div>
      </Section>
      <Section title="Captions" description="Edit a caption and click away to save it.">
        <ul className="caption-list">
          {d.items.map(it => (
            <CaptionRow key={it.file} server={server} d={d} item={it} />
          ))}
        </ul>
      </Section>
    </>
  );
}

function CaptionRow({ server, d, item }: { server: Server; d: Detail; item: DatasetItem }) {
  const [text, setText] = useState(item.caption ?? '');
  const [saved, setSaved] = useState(item.caption ?? '');
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    // a caption that came back from the GPU server, unless one is being typed
    if (text === saved) {
      setText(item.caption ?? '');
      setSaved(item.caption ?? '');
    }
  }, [item.caption]); // eslint-disable-line react-hooks/exhaustive-deps
  const save = async () => {
    if (text === saved) return;
    setError(null);
    try {
      await call(server, 'PUT', `/v1/datasets/${enc(d.name)}/captions/${item.file.split('/').map(enc).join('/')}`, { caption: text });
      setSaved(text);
    } catch (e) {
      setError(e);
    }
  };
  return (
    <li className="caption-row">
      <img src={mediaUrl(server, photoPath(d, item), true)} alt="" loading="lazy" />
      <div className="caption-row-body">
        <span className="muted caption-row-file">{item.file}</span>
        <textarea rows={3} value={text} onChange={e => setText(e.target.value)} onBlur={save} placeholder="No caption yet" aria-label={`Caption of ${item.file}`} />
        {text !== saved && <small className="muted">Not saved yet</small>}
        <ErrorNote error={error} />
      </div>
    </li>
  );
}

// ---- send ----

function SendTab({ server, d, gpus, busy, onChange }: { server: Server; d: Detail; gpus: Machine[]; busy: boolean; onChange: () => void }) {
  const [gpu, setGpu] = useState('');
  const pick = gpus.find(m => m.id === gpu) ?? gpus[0] ?? null;
  const [as, setAs] = useState(d.name);
  const [replace, setReplace] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const send = async () => {
    if (!pick) return;
    setError(null);
    try {
      await post(server, `/v1/datasets/${enc(d.name)}/send`, { machine_id: pick.id, as: as.trim() || d.name, replace });
      onChange();
    } catch (e) {
      setError(e instanceof ApiError && e.status === 409 ? new Error('A copy or caption is already running for this dataset.') : e);
    }
  };
  return (
    <Section title="Send to a GPU server" description="Copies the photos and captions there, to start a run with them. The dataset stays here too.">
      <div className="card form-grid">
        <GpuPick gpus={gpus} value={pick?.id ?? ''} onChange={setGpu} />
        {pick && (
          <>
            <label className="field">
              <span>Name there</span>
              <input value={as} onChange={e => setAs(e.target.value)} maxLength={128} />
            </label>
            <label className="check field-wide">
              <input type="checkbox" checked={replace} onChange={e => setReplace(e.target.checked)} />
              Replace a dataset of that name there
            </label>
            <div className="field-wide row">
              <button className="btn btn-primary" disabled={busy} onClick={send}>
                <Send />
                {busy ? 'Working…' : `Send to ${pick.name}`}
              </button>
            </div>
          </>
        )}
        <ErrorNote error={error} />
      </div>
    </Section>
  );
}
