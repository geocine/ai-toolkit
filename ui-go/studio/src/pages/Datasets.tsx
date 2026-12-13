// Datasets kept on the studio's own server (the studio API keeps datasets
// too, so they outlive the GPU servers). One place per dataset: the photos
// with the server's review (the same judge as New run's Images step), the
// captions beside them, and the tools as actions on it: add photos or a zip
// (drop them anywhere), crop, caption with a model on a GPU server, train on
// a GPU server, export as a zip.
import { ArrowRight, Crop, Download, FileArchive, FolderPlus, Images, Plus, Rocket, Sparkles, TextCursorInput, Trash2, Upload } from 'lucide-react';
import { createContext, useContext, useEffect, useMemo, useRef, useState, type DragEvent, type ReactNode } from 'react';
import { BulkCaptions } from '../components/BulkCaptions';
import { DatasetPhotos, joinServerPath } from '../components/DatasetPhotos';
import { Confirm, Dialog } from '../components/Dialog';
import { fromDrop } from '../components/Dropzone';
import { Menu } from '../components/Menu';
import { CaptionViewer } from '../components/CaptionViewer';
import { CropStudio } from '../components/CropStudio';
import { NextStep } from '../components/NextStep';
import { CardRuns, DatasetRuns, trainingOn } from '../components/DatasetRuns';
import type { PhotoFilter } from '../components/PhotoGrid';
import { Select } from '../components/Select';
import { Callout, ErrorNote, PageHeader, Progress, useLoad } from '../components/ui';
import {
  ApiError,
  call,
  get,
  mediaUrl,
  post,
  signedDownload,
  upload,
  url,
  type CaptionCatalog,
  type CaptionCheck,
  type CaptionFlag,
  type Dataset,
  type DatasetDetail,
  type DatasetItem,
  type Items,
  type Job,
  type Server,
} from '../lib/api';
import { useStudio } from '../lib/context';
import { ago, bytes } from '../lib/format';
import { isTransitional, linkVia, stateLabel } from '../lib/machines';
import { CreateGpuServer } from '../components/CreateGpuServer';
import { link, machines } from '../lib/provision';
import type { Machine } from '../lib/provisionTypes';
import { go, href } from '../lib/route';
import { load, save, uid, useStored } from '../lib/store';
import { checkFaces, fixPhotos } from '../lib/photos';
import type { PhotoFixOp, PhotoReview } from '../lib/photoTypes';

export interface RemoteTask {
  kind: 'send' | 'caption' | 'faces';
  machine_id: string;
  machine: string;
  remote: string;
  state: 'copying' | 'captioning' | 'checking' | 'done' | 'failed';
  done: number;
  total: number;
  captioned: number;
  kept: number;
  detail: string;
  error: string;
  started_at: string;
  updated_at: string;
  captioner?: string;
  /** the job on the GPU server and the last lines of its log */
  job_id?: string;
  log?: string[];
}
type Detail = DatasetDetail & { remote_task?: RemoteTask | null };

const enc = encodeURIComponent;
const isActiveTask = (t?: RemoteTask | null) => !!t && (t.state === 'copying' || t.state === 'captioning');
const plural = (n: number, one: string, many = one + 's') => `${n} ${n === 1 ? one : many}`;

/** The server the datasets are kept on: the one serving this studio. */
function useOwner(): Server | null {
  return useStudio().home;
}

/** A GPU server's API, reached through the server that created it. */
function relayed(owner: Server, m: Machine): Server {
  return { id: `${owner.id}:${m.id}`, name: m.name, base: owner.base.replace(/\/$/, '') + m.relay_path, token: owner.token };
}

export function DatasetsPage({ name }: { name?: string }) {
  const owner = useOwner();
  if (!owner) return <PageHeader title="Datasets" description="Add a server first: datasets are kept on a server." />;
  return name ? <DatasetView key={name} server={owner} name={name} /> : <DatasetList server={owner} />;
}

// ---- adding files: photos, captions, zips ----

const isZip = (f: File) => /\.zip$/i.test(f.name);
const isCaption = (f: File) => /\.txt$/i.test(f.name);
const isPhoto = (f: File) => /\.(jpe?g|png|webp|bmp|gif|avif|heic|heif|tiff?)$/i.test(f.name);
const usable = (fs: File[]) => fs.filter(f => isZip(f) || isCaption(f) || isPhoto(f));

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

/** Up to 40 files or 64 MB per request. */
function batches(files: File[]): File[][] {
  const out: File[][] = [];
  let cur: File[] = [];
  let size = 0;
  for (const f of files) {
    if (cur.length && (cur.length >= 40 || size + f.size > 64 << 20)) {
      out.push(cur);
      cur = [];
      size = 0;
    }
    cur.push(f);
    size += f.size;
  }
  if (cur.length) out.push(cur);
  return out;
}

/**
 * Puts files into a dataset: each zip unpacked by the server, photos and
 * captions uploaded in batches (a photo whose name is taken is renamed).
 * onProgress gets bytes sent of the total.
 */
async function addFiles(s: Server, name: string, files: File[], onProgress: (done: number, total: number) => void): Promise<{ added: number; skipped: number }> {
  const zips = files.filter(isZip);
  const loose = files.filter(f => isPhoto(f) || isCaption(f));
  const total = files.reduce((n, f) => n + (isZip(f) || isPhoto(f) || isCaption(f) ? f.size : 0), 0) || 1;
  let sent = 0;
  let added = 0;
  let skipped = 0;
  for (const z of zips) {
    const r = await uploadZip(s, name, z, d => onProgress(sent + d, total));
    sent += z.size;
    added += r.added;
    skipped += r.skipped.length;
  }
  for (const b of batches(loose)) {
    const size = b.reduce((n, f) => n + f.size, 0);
    const r = await upload<{ items?: string[]; skipped?: string[] }>(s, `/v1/datasets/${enc(name)}/files?on_conflict=rename`, b, d => onProgress(sent + Math.min(d, size), total));
    sent += size;
    added += r?.items?.length ?? b.length;
    skipped += r?.skipped?.length ?? 0;
  }
  onProgress(total, total);
  return { added, skipped };
}

const safeName = (raw: string) =>
  raw
    .trim()
    .replace(/\.zip$/i, '')
    .replace(/[^A-Za-z0-9._-]+/g, '_')
    .replace(/^[._-]+/, '')
    .slice(0, 128);

/** Takes dropped files (or folders), and offers a picker for photos, captions and zips. */
/**
 * Files dropped (or picked) for onFiles. whole: anywhere in the window (the
 * sidebar, the margins, over the gallery or a dialog), so a drop is never
 * missed and the browser never opens the file in the tab instead; else on
 * the element the props go on.
 */
function useDrop(onFiles: (f: File[]) => void, whole = false) {
  const [over, setOver] = useState(false);
  const depth = useRef(0);
  const input = useRef<HTMLInputElement>(null);
  const take = useRef(onFiles);
  take.current = onFiles;
  useEffect(() => {
    if (!whole) return;
    const has = (e: globalThis.DragEvent) => !!e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files');
    const enter = (e: globalThis.DragEvent) => {
      if (!has(e)) return;
      e.preventDefault();
      depth.current++;
      setOver(true);
    };
    const overIt = (e: globalThis.DragEvent) => {
      if (!has(e)) return;
      e.preventDefault();
      e.dataTransfer!.dropEffect = 'copy';
    };
    const leave = (e: globalThis.DragEvent) => {
      if (!has(e)) return;
      if (--depth.current <= 0) {
        depth.current = 0;
        setOver(false);
      }
    };
    const dropIt = async (e: globalThis.DragEvent) => {
      if (!has(e)) return;
      e.preventDefault();
      depth.current = 0;
      setOver(false);
      const fs = usable(await fromDrop(e.dataTransfer!));
      if (fs.length) take.current(fs);
    };
    window.addEventListener('dragenter', enter);
    window.addEventListener('dragover', overIt);
    window.addEventListener('dragleave', leave);
    window.addEventListener('drop', dropIt);
    return () => {
      window.removeEventListener('dragenter', enter);
      window.removeEventListener('dragover', overIt);
      window.removeEventListener('dragleave', leave);
      window.removeEventListener('drop', dropIt);
    };
  }, [whole]);
  const has = (e: DragEvent) => Array.from(e.dataTransfer.types).includes('Files');
  const props = whole
    ? {}
    : {
        onDragEnter: (e: DragEvent) => {
          if (!has(e)) return;
          e.preventDefault();
          depth.current++;
          setOver(true);
        },
        onDragOver: (e: DragEvent) => has(e) && e.preventDefault(),
        onDragLeave: (e: DragEvent) => {
          if (!has(e)) return;
          if (--depth.current <= 0) {
            depth.current = 0;
            setOver(false);
          }
        },
        onDrop: async (e: DragEvent) => {
          if (!has(e)) return;
          e.preventDefault();
          depth.current = 0;
          setOver(false);
          const fs = usable(await fromDrop(e.dataTransfer));
          if (fs.length) onFiles(fs);
        },
      };
  const picker = (
    <input
      ref={input}
      type="file"
      multiple
      hidden
      accept="image/*,.heic,.heif,.txt,.zip,application/zip"
      onChange={e => {
        const fs = usable(Array.from(e.target.files ?? []));
        e.target.value = '';
        if (fs.length) onFiles(fs);
      }}
    />
  );
  return { over, props, picker, choose: () => input.current?.click() };
}

/** What a set of files holds, in words. */
function describe(files: File[]): string {
  const z = files.filter(isZip);
  const p = files.filter(isPhoto).length;
  const c = files.filter(isCaption).length;
  const parts = [];
  if (p) parts.push(plural(p, 'photo'));
  if (c) parts.push(plural(c, 'caption'));
  if (z.length === 1) parts.push(`${z[0].name} (${bytes(z[0].size)})`);
  else if (z.length) parts.push(`${z.length} zips`);
  return parts.join(', ');
}

// ---- the list ----

function DatasetList({ server }: { server: Server }) {
  const list = useLoad(server, s => get<Items<Dataset>>(s, '/v1/datasets'), []);
  const items = list.data?.items ?? [];
  // the GPU servers' last reports: a card shows the run training on its dataset
  const fleet = useLoad(server, s => machines(s, true), [], 10_000);
  const [pending, setPending] = useState<File[] | null>(null);
  const drop = useDrop(setPending);
  const empty = !!list.data && !items.length;
  return (
    <div className={drop.over ? 'ds-page is-over' : 'ds-page'} {...drop.props}>
      {drop.picker}
      <PageHeader
        title="Datasets"
        description="Photos and captions kept on this server, so they stay when a GPU server is deleted."
        actions={
          <button className="btn btn-primary" onClick={() => setPending([])}>
            <Plus />
            New dataset
          </button>
        }
      />
      <ErrorNote error={list.error} />
      <button type="button" className={empty ? 'ds-drop is-big' : 'ds-drop'} onClick={drop.choose}>
        <span className="ds-drop-icon">
          <FolderPlus aria-hidden />
        </span>
        <span className="ds-drop-text">
          <strong>Drop photos, a folder or a zip to start a dataset</strong>
          <span className="muted">A .txt beside a photo, with the same name, is its caption. A zip exported from here comes back as it was.</span>
        </span>
      </button>
      {items.length > 0 && (
        <ul className="ds-cards">
          {items.map(d => (
            <DatasetCard key={d.name} server={server} d={d} runs={trainingOn(d.name, fleet.data ?? undefined)} />
          ))}
        </ul>
      )}
      {drop.over && <DropVeil>Drop to start a new dataset</DropVeil>}
      {pending && <NewDataset server={server} files={pending} taken={items.map(d => d.name)} onClose={() => setPending(null)} />}
    </div>
  );
}

function DropVeil({ children }: { children: ReactNode }) {
  return (
    <div className="ds-veil" aria-hidden>
      <span>
        <Upload />
        {children}
      </span>
    </div>
  );
}

function DatasetCard({ server, d, runs }: { server: Server; d: Dataset; runs: ReturnType<typeof trainingOn> }) {
  const peek = useLoad(server, s => get<DatasetDetail>(s, `/v1/datasets/${enc(d.name)}?limit=4`), [d.name, d.modified]);
  const thumbs = (peek.data?.items ?? []).slice(0, 4);
  const share = d.images ? Math.min(1, d.captions / d.images) : 0;
  return (
    <li className="card ds-card">
      <a className="ds-card-link" href={href({ page: 'datasets', name: d.name })}>
        <span className={`ds-cover n${thumbs.length}`}>
          {thumbs.length ? thumbs.map(it => <img key={it.file} src={mediaUrl(server, joinServerPath(peek.data!.path, it.file), true)} alt="" loading="lazy" />) : <Images aria-hidden />}
        </span>
        <span className="ds-card-body">
          <span className="ds-card-name ellipsis" title={d.name}>
            {d.name}
          </span>
          <span className="muted num ds-card-meta">
            {plural(d.images, 'photo')} · {bytes(d.size)} · {ago(d.modified)}
          </span>
          <span className="ds-meter" aria-hidden>
            <span style={{ width: `${share * 100}%` }} />
          </span>
          <span className="muted num ds-card-meta">{!d.images ? 'Empty' : d.captions >= d.images ? 'All captioned' : `${d.captions} of ${d.images} captioned`}</span>
        </span>
      </a>
      <CardRuns runs={runs} />
    </li>
  );
}

/** Names the new dataset (from a zip's name, else today's date) and fills it. */
function NewDataset({ server, files: first, taken, onClose }: { server: Server; files: File[]; taken: string[]; onClose: () => void }) {
  const [files, setFiles] = useState(first);
  const unique = (base: string) => {
    let n = base;
    for (let i = 2; taken.includes(n); i++) n = `${base}_${i}`;
    return n;
  };
  const suggest = (fs: File[]) => unique(safeName(fs.find(isZip)?.name ?? '') || `dataset_${new Date().toISOString().slice(0, 10).replace(/-/g, '')}`);
  const [name, setName] = useState(() => suggest(first));
  const [named, setNamed] = useState(false);
  const [progress, setProgress] = useState<[number, number] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const drop = useDrop(fs => {
    const all = [...files, ...fs];
    setFiles(all);
    if (!named) setName(suggest(all));
  });
  const clean = safeName(name);
  const clash = taken.includes(clean);
  const create = async () => {
    setError(null);
    setProgress([0, 1]);
    try {
      await post(server, '/v1/datasets', { name: clean });
      if (files.length) await addFiles(server, clean, files, (a, b) => setProgress([a, b]));
      go({ page: 'datasets', name: clean });
    } catch (e) {
      setError(e);
      setProgress(null);
    }
  };
  return (
    <Dialog
      title="New dataset"
      onClose={progress ? () => undefined : onClose}
      footer={
        <>
          <button className="btn btn-ghost" onClick={onClose} disabled={!!progress}>
            Cancel
          </button>
          <button className="btn btn-primary" disabled={!clean || clash || !!progress} onClick={create}>
            {progress ? `Uploading ${Math.round((progress[0] / Math.max(1, progress[1])) * 100)}%` : files.length ? 'Create and upload' : 'Create'}
          </button>
        </>
      }
    >
      <div className="ds-new" {...drop.props}>
        {drop.picker}
        <label className="field">
          <span>Name</span>
          <input
            value={name}
            autoFocus
            maxLength={128}
            onChange={e => {
              setName(e.target.value);
              setNamed(true);
            }}
            onKeyDown={e => e.key === 'Enter' && clean && !clash && !progress && create()}
          />
          {clash ? <small className="tone-warn">A dataset of that name exists.</small> : clean !== name.trim() && clean && <small className="muted">Saved as {clean}</small>}
        </label>
        <button type="button" className={drop.over ? 'ds-drop is-over' : 'ds-drop'} onClick={drop.choose} disabled={!!progress}>
          <span className="ds-drop-icon">{files.length ? <Images aria-hidden /> : <Upload aria-hidden />}</span>
          <span className="ds-drop-text">
            <strong>{files.length ? describe(files) : 'Add photos, captions or a zip'}</strong>
            <span className="muted">{files.length ? 'Drop or choose more to add them too.' : 'Drop them here or choose them. You can also add them later.'}</span>
          </span>
        </button>
        {progress && <Progress value={progress[0]} max={progress[1]} />}
        <ErrorNote error={error} />
      </div>
    </Dialog>
  );
}

// ---- one dataset ----

type View = 'photos' | 'captions';
type Tool = 'crop' | 'caption' | 'train' | 'rename' | 'delete' | null;

function DatasetView({ server, name }: { server: Server; name: string }) {
  const ds = useLoad(server, s => get<Detail>(s, `/v1/datasets/${enc(name)}?limit=5000`), [name]);
  const d = ds.data;
  const task = d?.remote_task;
  const busy = isActiveTask(task);
  // follow a running copy or caption; the review once it ends
  const [rev, setRev] = useState(0);
  const [show, setShow] = useState<{ filter: PhotoFilter; at: number } | undefined>(undefined);
  useEffect(() => {
    if (!busy) return;
    const t = setInterval(() => document.visibilityState === 'visible' && ds.reload(), 2500);
    return () => {
      clearInterval(t);
      setRev(r => r + 1);
    };
  }, [busy, task?.started_at]); // eslint-disable-line react-hooks/exhaustive-deps
  const changed = () => {
    ds.reload();
    setRev(r => r + 1);
    setShow(undefined);
  };
  const [view, setView] = useState<View>('photos');
  const [capStart, setCapStart] = useState<{ only: 'all' | 'missing'; at: number }>({ only: 'all', at: 0 });
  const [tool, setTool] = useState<Tool>(null);
  // the photos ticked in Captions for "Recaption these" (null: the whole dataset)
  const [capFiles, setCapFiles] = useState<string[] | null>(null);
  // a photo the gallery asked to crop (the crop editor opens on it alone)
  const [cropOnly, setCropOnly] = useState<string | null>(null);
  const [review, setReview] = useState<PhotoReview | null>(null);
  const [skipped, setSkipped] = useStored<string[]>(`aitk.studio.skip.${name}`, []);
  // the GPU servers that are up, and the ones on their way (checked often while one starts)
  const fleet = useLoad(server, s => machines(s, true), [], 15_000);
  const ready = { data: fleet.data?.filter(m => m.status === 'ready') };
  const starting = fleet.data?.filter(isTransitional).filter(m => !['stopping', 'terminating'].includes(m.status)) ?? [];
  const [creatingGpu, setCreatingGpu] = useState(false);
  // a GPU server rented from Train on it: once it is ready, the copy and New
  // run follow by themselves, even after the dialog was closed meanwhile
  const [trainIntent, setTrainIntent] = useStored<boolean>(`aitk.studio.trainOn.${name}`, false);
  useEffect(() => {
    if (!trainIntent || !fleet.data) return;
    if (ready.data?.length) {
      if (tool !== 'train') setTool('train');
    } else if (!starting.length) setTrainIntent(false); // the server went away
  }, [trainIntent, fleet.data, tool]); // eslint-disable-line react-hooks/exhaustive-deps
  const mode = useLoad(server, s => get<{ mode?: string }>(s, '/v1/health').then(h => h.mode ?? 'server'), []).data;

  const [adding, setAdding] = useState<[number, number] | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  // files dropped while an upload runs wait their turn instead of being dropped
  const uploading = useRef(false);
  const queued = useRef<File[][]>([]);
  const [waiting, setWaiting] = useState(0);
  const add = async (files: File[]) => {
    if (uploading.current) {
      queued.current.push(files);
      setWaiting(queued.current.reduce((n, f) => n + f.length, 0));
      return;
    }
    uploading.current = true;
    setError(null);
    setNote(null);
    setAdding([0, 1]);
    try {
      const r = await addFiles(server, name, files, (a, b) => setAdding([a, b]));
      setNote(`Added ${describe(files)}.${r.skipped ? ` ${plural(r.skipped, 'file')} skipped (hidden or system files).` : ''}`);
      changed();
    } catch (e) {
      setError(e);
    } finally {
      uploading.current = false;
      setAdding(null);
      const next = queued.current.shift();
      setWaiting(queued.current.reduce((n, f) => n + f.length, 0));
      if (next) add(next);
    }
  };
  const drop = useDrop(add, true);
  const exportZip = async () => {
    setError(null);
    try {
      await signedDownload(server, `/v1/datasets/${enc(name)}/archive`);
    } catch (e) {
      setError(e);
    }
  };

  const images = d?.images ?? 0;
  const captioned = d?.captions ?? 0;
  const applyFix = async (op: PhotoFixOp, done: string) => {
    setError(null);
    setNote(null);
    try {
      const r = await fixPhotos(server, name, { ops: [op], apply: true });
      setReview(r.review);
      setNote(done);
      changed();
    } catch (e) {
      setError(e);
    }
  };
  // here, or on the first ready GPU server when this is the studio API (the photos panel offers a choice)
  const startFaces = async () => {
    setError(null);
    try {
      const gpu = review?.faces.on_gpu ? ready.data?.[0] : undefined;
      await checkFaces(server, name, gpu ? { machine_id: gpu.id } : undefined);
      setView('photos');
      changed();
    } catch (e) {
      setError(e);
    }
  };
  const openCaptions = () => {
    setCapStart(c => ({ only: images > captioned ? 'missing' : 'all', at: c.at + 1 }));
    setView('captions');
  };
  return (
    <div className={drop.over ? 'ds-page is-over' : 'ds-page'} {...drop.props}>
      {drop.picker}
      <PageHeader
        title={name}
        description={d ? `${plural(images, 'photo')} · ${captioned >= images && images ? 'all captioned' : `${captioned} captioned`} · ${bytes(d.size)}` : undefined}
        actions={
          <>
            <Menu label={`More for ${name}`}>
              {/* the next-step card offers it once the photos are ready; here it is there any time */}
              <button role="menuitem" onClick={() => setTool('train')} disabled={!images}>
                <Rocket />
                Train on it…
              </button>
              <button role="menuitem" onClick={drop.choose}>
                <FileArchive />
                Add a zip or photos
              </button>
              <button role="menuitem" onClick={() => setTool('rename')} disabled={!images || busy}>
                <TextCursorInput />
                Rename photos…
              </button>
              <button role="menuitem" onClick={exportZip} disabled={!images}>
                <Download />
                Export as zip
              </button>
              <button role="menuitem" className="is-danger" onClick={() => setTool('delete')}>
                <Trash2 />
                Delete dataset
              </button>
            </Menu>
          </>
        }
      />
      <ErrorNote error={ds.error ?? error} />
      {note && <Callout kind="ok">{note}</Callout>}
      {/* a face check's progress shows in the photos panel */}
      {task && task.kind !== 'faces' && <TaskLine task={task} />}
      <DatasetRuns name={name} fleet={fleet.data ?? undefined} />
      {d && (
        <NextStep
          review={review}
          images={images}
          captioned={captioned}
          gpus={ready.data?.length ?? 0}
          gpuName={ready.data?.[0]?.name}
          renting={starting[0] && `${starting[0].name} is ${stateLabel(starting[0].status).toLowerCase()}`}
          rentingForTrain={trainIntent}
          studioApi={mode === 'studio-api'}
          busy={busy || !!adding}
          skipped={skipped}
          onSkip={id => setSkipped(s => [...s.filter(x => x !== id), id])}
          onUnskip={() => setSkipped([])}
          onFix={applyFix}
          onShow={filter => {
            setView('photos');
            setShow(s => ({ filter, at: (s?.at ?? 0) + 1 }));
          }}
          onAdd={drop.choose}
          onCaption={() => setTool('caption')}
          onCaptions={openCaptions}
          onCheckFaces={startFaces}
          onTrain={() => setTool('train')}
        />
      )}

      <div className="ds-bar">
        <div className="seg" role="tablist" aria-label="Show">
          <button role="tab" aria-selected={view === 'photos'} className={view === 'photos' ? 'is-on' : undefined} onClick={() => setView('photos')}>
            Photos <span className="seg-badge">{images}</span>
          </button>
          <button role="tab" aria-selected={view === 'captions'} className={view === 'captions' ? 'is-on' : undefined} onClick={() => setView('captions')}>
            Captions <span className="seg-badge">{images ? `${captioned}/${images}` : 0}</span>
          </button>
        </div>
        <div className="ds-tools">
          {/* more can be added during an upload: they wait their turn */}
          <button className="btn" onClick={drop.choose}>
            <Upload />
            {adding ? `Uploading ${Math.round((adding[0] / Math.max(1, adding[1])) * 100)}%${waiting ? ` · ${waiting} waiting` : ''}` : 'Add photos'}
          </button>
          <button className="btn" onClick={() => setTool('crop')} disabled={!images || busy}>
            <Crop />
            Crop
          </button>
          {/* on Photos, the next step offers captioning */}
          {view === 'captions' && (
            <button className="btn" onClick={() => setTool('caption')} disabled={!images || busy}>
              <Sparkles />
              Caption with a model
            </button>
          )}
        </div>
      </div>
      {adding && <Progress value={adding[0]} max={adding[1]} />}

      {d && !images ? (
        <button type="button" className="ds-drop is-big" onClick={drop.choose}>
          <span className="ds-drop-icon">
            <Upload aria-hidden />
          </span>
          <span className="ds-drop-text">
            <strong>Drop photos, a folder or a zip here</strong>
            <span className="muted">or click to choose. A .txt beside a photo, with the same name, is its caption.</span>
          </span>
        </button>
      ) : d && view === 'photos' ? (
        <DatasetPhotos key={rev} server={server} name={name} kindPicker onReview={setReview} show={show} onCrop={setCropOnly} />
      ) : d ? (
        <CaptionsView
          key={capStart.at}
          server={server}
          d={d}
          busy={busy}
          start={capStart.only}
          onChange={changed}
          onRecaption={files => {
            setCapFiles(files);
            setTool('caption');
          }}
        />
      ) : null}

      {drop.over && <DropVeil>{adding ? `Drop to add to ${name} after this upload` : `Drop to add to ${name}`}</DropVeil>}
      {(tool === 'crop' || cropOnly) && d && (
        <CropStudio
          server={server}
          dataset={d.name}
          items={d.items}
          pathOf={it => photoPath(d, it)}
          only={cropOnly ?? undefined}
          onClose={() => {
            setTool(null);
            setCropOnly(null);
          }}
          onDone={changed}
        />
      )}
      <GpuFleet.Provider
        value={{
          starting,
          create: () => {
            if (tool === 'train') setTrainIntent(true);
            setCreatingGpu(true);
          },
        }}
      >
        {tool === 'caption' && d && (
          <CaptionDialog
            server={server}
            d={d}
            files={capFiles}
            gpus={ready.data ?? []}
            onClose={() => {
              setTool(null);
              setCapFiles(null);
            }}
            onStarted={ds.reload}
          />
        )}
        {tool === 'train' && d && (
          <TrainDialog
            server={server}
            d={d}
            gpus={ready.data ?? []}
            trainsHere={!!mode && mode !== 'studio-api'}
            auto={trainIntent}
            onAutoDone={() => setTrainIntent(false)}
            onClose={() => setTool(null)}
            onChange={ds.reload}
          />
        )}
        {creatingGpu && (
          <CreateGpuServer
            owner={server}
            onClose={() => setCreatingGpu(false)}
            onCreated={() => {
              setCreatingGpu(false);
              fleet.reload();
            }}
            onAddServer={() => go({ page: 'monitor' })}
          />
        )}
      </GpuFleet.Provider>
      {tool === 'rename' && (
        <RenamePhotos
          server={server}
          name={name}
          onClose={() => setTool(null)}
          onDone={n => {
            setNote(`Renamed ${plural(n, 'photo')}. Captions and your choices moved with them.`);
            changed();
          }}
        />
      )}
      {tool === 'delete' && <DeleteDataset server={server} name={name} images={images} onClose={() => setTool(null)} onExport={exportZip} />}
    </div>
  );
}

/** The end of the GPU server's log for a task, folded. */
function TaskLog({ lines, open }: { lines?: string[]; open?: boolean }) {
  if (!lines?.length) return null;
  return (
    <details className="task-log" open={open}>
      <summary>Log on the GPU server</summary>
      <pre className="log">{lines.join('\n')}</pre>
    </details>
  );
}

function TaskLine({ task }: { task: RemoteTask }) {
  const what = task.kind === 'send' ? `Sending to ${task.machine}` : task.kind === 'faces' ? `Checking faces on ${task.machine}` : `Captioning on ${task.machine}`;
  if (task.state === 'failed')
    return (
      <Callout kind="warn">
        {`${what} failed: ${task.error}`}
        <TaskLog lines={task.log} />
      </Callout>
    );
  if (task.state === 'done') {
    const extra = task.kind === 'caption' ? ` ${plural(task.captioned, 'caption')} written${task.kept ? `, ${task.kept} you edited here kept` : ''}.` : '';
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
      <TaskLog lines={task.log} />
    </div>
  );
}

/**
 * Renames every photo in the dataset to <name>_001, _002, … (photos.fix
 * rename): the server's preview first, then one click. Photos sharing a
 * name are split first (rename_same_stem), since they share one caption.
 */
function RenamePhotos({ server, name, onClose, onDone }: { server: Server; name: string; onClose: () => void; onDone: (n: number) => void }) {
  const [base, setBase] = useState(
    () =>
      name
        .replace(/[^\p{L}\p{N} _.-]+/gu, '_')
        .replace(/^[^\p{L}\p{N}]+/u, '')
        .slice(0, 80) || 'photo',
  );
  const [order, setOrder] = useState<'time' | 'name'>('time');
  const [changes, setChanges] = useState<{ file: string; op: string; to?: string }[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const clean = base.trim();
  const ops = (): PhotoFixOp[] => [{ op: 'rename_same_stem' }, { op: 'rename', name: clean, order }];
  // the server's preview, a moment after the last keystroke
  useEffect(() => {
    setChanges(null);
    setError(null);
    if (!clean) return;
    let live = true;
    const t = setTimeout(() => {
      fixPhotos(server, name, { ops: ops(), apply: false }).then(
        r => live && setChanges(r.changes),
        e => live && setError(e),
      );
    }, 300);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [clean, order]); // eslint-disable-line react-hooks/exhaustive-deps
  const renames = changes?.filter(c => c.op === 'rename') ?? [];
  const split = changes?.filter(c => c.op === 'rename_same_stem').length ?? 0;
  const apply = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await fixPhotos(server, name, { ops: ops(), apply: true });
      onDone(r.changes.filter(c => c.op === 'rename').length);
      onClose();
    } catch (e) {
      setError(e instanceof ApiError && e.status === 409 ? new Error('A training run or a caption job is using this dataset. Rename when it ends.') : e);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Dialog
      title="Rename photos"
      description="Every photo gets the same name and a number. Its caption goes with it, and so does anything you decided about it. Left-out photos keep their names."
      onClose={busy ? () => undefined : onClose}
      footer={
        <>
          <button className="btn btn-ghost" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button className="btn btn-primary" disabled={busy || !changes || !renames.length} onClick={apply}>
            {busy ? 'Renaming…' : changes && !renames.length ? 'Already named so' : `Rename ${plural(renames.length, 'photo')}`}
          </button>
        </>
      }
    >
      <div className="form-grid">
        <label className="field">
          <span>Name</span>
          <input value={base} autoFocus maxLength={80} onChange={e => setBase(e.target.value)} onKeyDown={e => e.key === 'Enter' && changes && renames.length && !busy && apply()} />
          <small className="muted">
            {clean || 'name'}_001, {clean || 'name'}_002, …
          </small>
        </label>
        <label className="field">
          <span>Order</span>
          <Select value={order} onChange={e => setOrder(e.target.value as 'time' | 'name')}>
            <option value="time">When taken (photos without a date last)</option>
            <option value="name">Current name</option>
          </Select>
        </label>
      </div>
      <ErrorNote error={error} />
      {renames.length > 0 && (
        <ul className="rename-list">
          {renames.slice(0, 8).map(c => (
            <li key={c.file}>
              <span className="mono muted">{c.file}</span>
              <ArrowRight aria-hidden />
              <span className="mono">{c.to}</span>
            </li>
          ))}
          {renames.length > 8 && <li className="muted">and {renames.length - 8} more</li>}
        </ul>
      )}
      {split > 0 && <p className="quiet-note">{plural(split, 'photo')} sharing a name with another get their own name first, each with a copy of the caption.</p>}
      {!error && clean && !changes && <p className="quiet-note">Working out the new names…</p>}
    </Dialog>
  );
}

function DeleteDataset({ server, name, images, onClose, onExport }: { server: Server; name: string; images: number; onClose: () => void; onExport: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  return (
    <Confirm
      title={`Delete ${name}?`}
      confirm="Delete for good"
      busy={busy}
      onClose={onClose}
      onConfirm={async () => {
        setBusy(true);
        setError(null);
        try {
          await call(server, 'DELETE', `/v1/datasets/${enc(name)}`);
          go({ page: 'datasets' });
        } catch (e) {
          setError(e);
          setBusy(false);
        }
      }}
    >
      <p>Its {plural(images, 'photo')} and their captions are deleted from this server; this cannot be undone. Copies already sent to a GPU server stay there.</p>
      {images > 0 && (
        <p>
          <button type="button" className="link-button" onClick={onExport}>
            Export it as a zip first
          </button>
        </p>
      )}
      <ErrorNote error={error} />
    </Confirm>
  );
}

// ---- captions ----

/** what a captioner can do better on a second try (a missing trigger or its case is a text fix: Fix captions) */
const RECAPTION_FLAGS: CaptionFlag[] = ['missing', 'truncated', 'hedging', 'preamble', 'duplicate'];

function CaptionsView({
  server,
  d,
  busy,
  start,
  onChange,
  onRecaption,
}: {
  server: Server;
  d: Detail;
  busy: boolean;
  start: 'all' | 'missing';
  onChange: () => void;
  onRecaption: (files: string[]) => void;
}) {
  const [only, setOnly] = useState<'all' | 'missing'>(start);
  // photos ticked to recaption, in the dataset's order
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const pick = (file: string, on: boolean) =>
    setPicked(p => {
      const next = new Set(p);
      if (on) next.add(file);
      else next.delete(file);
      return next;
    });
  const chosen = d.items.filter(it => picked.has(it.file)).map(it => it.file);
  const [flagging, setFlagging] = useState(false);
  const [flagNote, setFlagNote] = useState('');
  const pickFlagged = async () => {
    setFlagging(true);
    setFlagNote('');
    try {
      const c = await get<CaptionCheck>(server, `/v1/datasets/${enc(d.name)}/captions/check`);
      const files = c.items.filter(it => it.flags.some(f => RECAPTION_FLAGS.includes(f))).map(it => it.file);
      setPicked(new Set(files));
      setFlagNote(files.length ? '' : 'No caption is flagged as cut off, hedging, a preamble or a duplicate.');
    } catch {
      setFlagNote("Couldn't check the captions.");
    } finally {
      setFlagging(false);
    }
  };
  const [q, setQ] = useState('');
  const shown = useMemo(() => {
    const t = q.trim().toLowerCase();
    return d.items.filter(it => (only === 'all' || !it.caption?.trim()) && (!t || it.file.toLowerCase().includes(t) || (it.caption ?? '').toLowerCase().includes(t)));
  }, [d.items, only, q]);
  const missing = d.items.filter(it => !it.caption?.trim()).length;
  const filtered = only !== 'all' || !!q.trim();
  // the full-screen viewer: the photos shown when it opened (a caption saved
  // there must not drop its photo from "Not captioned" under it), and the one open
  const [viewing, setViewing] = useState<{ files: string[]; file: string } | null>(null);
  const viewItems = useMemo(() => (viewing ? d.items.filter(it => viewing.files.includes(it.file)) : []), [d.items, viewing?.files]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <>
      <div className="ds-cap-bar">
        <div className="seg" role="group" aria-label="Captions to show">
          <button className={only === 'all' ? 'is-on' : undefined} onClick={() => setOnly('all')}>
            All
          </button>
          <button className={only === 'missing' ? 'is-on' : undefined} onClick={() => setOnly('missing')} disabled={!missing && only === 'all'}>
            Not captioned <span className="seg-badge">{missing}</span>
          </button>
        </div>
        <input type="search" className="ds-cap-search" placeholder="Find in captions" value={q} onChange={e => setQ(e.target.value)} aria-label="Find in captions" />
      </div>
      <div className="cap-pick-bar">
        {chosen.length ? (
          <>
            <strong className="num">{plural(chosen.length, 'photo')} ticked</strong>
            <button type="button" className="btn btn-sm btn-primary" disabled={busy} onClick={() => onRecaption(chosen)}>
              <Sparkles />
              Recaption {chosen.length === 1 ? 'it' : 'these'}
            </button>
            <button type="button" className="btn btn-sm btn-ghost" onClick={() => setPicked(new Set())}>
              Clear
            </button>
          </>
        ) : (
          <span className="muted">Tick photos to recaption only those, or</span>
        )}
        <button type="button" className="btn btn-sm btn-ghost" disabled={flagging} onClick={pickFlagged}>
          {flagging ? 'Checking…' : 'Tick the flagged ones'}
        </button>
        {shown.length > 0 && shown.some(it => !picked.has(it.file)) && (
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => setPicked(p => new Set([...p, ...shown.map(it => it.file)]))}>
            Tick {filtered ? 'the ones shown' : 'all'}
          </button>
        )}
        {flagNote && <small className="muted">{flagNote}</small>}
      </div>
      <BulkCaptions server={server} dataset={d.name} trigger="" files={filtered ? shown.map(it => it.file) : null} locked={busy} onApplied={onChange} />
      {shown.length ? (
        <ul className="caption-list">
          {shown.map(it => (
            <CaptionRow
              key={it.file}
              server={server}
              d={d}
              item={it}
              picked={picked.has(it.file)}
              onPick={on => pick(it.file, on)}
              onOpen={() => setViewing({ files: shown.map(x => x.file), file: it.file })}
            />
          ))}
        </ul>
      ) : (
        <p className="quiet-note">{only === 'missing' ? 'Every photo has a caption.' : 'None match.'}</p>
      )}
      {viewing && viewItems.length > 0 && (
        <CaptionViewer
          server={server}
          dataset={d.name}
          items={viewItems}
          pathOf={it => photoPath(d, it)}
          file={viewing.file}
          onFile={file => setViewing(v => v && { ...v, file })}
          onSaved={() => {}}
          onClose={() => {
            setViewing(null);
            onChange();
          }}
        />
      )}
    </>
  );
}

function photoPath(d: Detail, it: DatasetItem) {
  return joinServerPath(d.path, it.file);
}

function CaptionRow({ server, d, item, picked, onPick, onOpen }: { server: Server; d: Detail; item: DatasetItem; picked: boolean; onPick(on: boolean): void; onOpen(): void }) {
  const [text, setText] = useState(item.caption ?? '');
  const [saved, setSaved] = useState(item.caption ?? '');
  const [state, setState] = useState<'idle' | 'saving' | 'saved'>('idle');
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
    setState('saving');
    try {
      await call(server, 'PUT', `/v1/datasets/${enc(d.name)}/captions/${item.file.split('/').map(enc).join('/')}`, { caption: text });
      setSaved(text);
      setState('saved');
    } catch (e) {
      setError(e);
      setState('idle');
    }
  };
  return (
    <li className={`caption-row${picked ? ' is-picked' : ''}`}>
      <label className="caption-row-pick" title="Recaption this one">
        <input type="checkbox" checked={picked} onChange={e => onPick(e.target.checked)} aria-label={`Tick ${item.file} to recaption`} />
      </label>
      <button type="button" className="caption-row-img" onClick={onOpen} aria-label={`Open ${item.file} full screen`} title="Open full screen">
        <img src={mediaUrl(server, photoPath(d, item), true)} alt="" loading="lazy" />
      </button>
      <div className="caption-row-body">
        <span className="caption-row-head">
          <span className="muted caption-row-file">{item.file}</span>
          <small className="muted num">
            {text !== saved ? 'Not saved' : state === 'saving' ? 'Saving…' : state === 'saved' ? 'Saved' : `${text.trim() ? text.trim().split(/\s+/).length : 0} words`}
          </small>
        </span>
        <textarea
          rows={3}
          value={text}
          onChange={e => {
            setText(e.target.value);
            setState('idle');
          }}
          onBlur={save}
          onKeyDown={e => (e.key === 'Enter' && (e.ctrlKey || e.metaKey) ? (e.preventDefault(), save()) : undefined)}
          placeholder="No caption yet"
          aria-label={`Caption of ${item.file}`}
        />
        <ErrorNote error={error} />
      </div>
    </li>
  );
}

// ---- GPU server tools ----

/** GPU servers on their way, and a way to create one, for the dialogs' GPU server field */
const GpuFleet = createContext<{ starting: Machine[]; create: () => void }>({ starting: [], create: () => {} });

function GpuPick({ gpus, value, onChange }: { gpus: Machine[]; value: string; onChange: (id: string) => void }) {
  const { starting, create } = useContext(GpuFleet);
  if (!gpus.length && starting.length)
    return (
      <div className="gpu-wait field-wide">
        <Progress value={0} max={null} indeterminate />
        <p>
          <strong>{starting[0].name}</strong> is {stateLabel(starting[0].status).toLowerCase()}. As soon as it&apos;s ready the photos are copied there and New run opens; you can close this, the dataset page carries on.
        </p>
      </div>
    );
  if (!gpus.length)
    return (
      <div className="gpu-wait field-wide">
        <p>No GPU server is running. Create one here: it&apos;s picked as soon as it&apos;s ready (a few minutes), and this stays open.</p>
        <p>
          <button type="button" className="btn btn-primary btn-sm" onClick={create}>
            <Plus />
            Create a GPU server
          </button>{' '}
          <a href={href({ page: 'monitor' })} className="muted">
            or start a stopped one
          </a>
        </p>
      </div>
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

function CaptionDialog({
  server,
  d,
  files,
  gpus,
  onClose,
  onStarted,
}: {
  server: Server;
  d: Detail;
  /** only these photos, their captions replaced */
  files: string[] | null;
  gpus: Machine[];
  onClose: () => void;
  onStarted: () => void;
}) {
  const [gpu, setGpu] = useState('');
  const pick = gpus.find(m => m.id === gpu) ?? gpus[0] ?? null;
  // the captioners come from the GPU server: it runs them
  const cat = useLoad(server, s => (pick ? get<CaptionCatalog>(relayed(s, pick), '/v1/templates/captioners') : Promise.resolve(null)), [pick?.id]);
  // what already uses that GPU: captioning waits its turn (one job per GPU at a time)
  const onGpu = useLoad(server, s => (pick ? get<Items<Job>>(relayed(s, pick), '/v1/jobs', AbortSignal.timeout(8000)) : Promise.resolve(null)), [pick?.id], 5000);
  const busyWith = (onGpu.data?.items ?? []).find(j => j.type !== 'caption' && ['running', 'stopping'].includes(j.state) && j.gpu_ids === '0');
  const [name, setName] = useState('');
  const [model, setModel] = useState('');
  const [prompt, setPrompt] = useState('');
  const missing = d.items.filter(it => !it.caption?.trim()).length;
  const [recaption, setRecaption] = useState(missing === 0);
  const [error, setError] = useState<unknown>(null);
  const [starting, setStarting] = useState(false);
  const list = cat.data?.captioners ?? [];
  const c = list.find(x => x.name === name);
  const choose = (next: (typeof list)[number]) => {
    setName(next.name);
    setModel(String(next.defaults[CAPTION + 'model_name_or_path'] ?? next.model_options[0]?.value ?? ''));
    setPrompt(String(next.defaults[CAPTION + 'caption_prompt'] ?? ''));
  };
  useEffect(() => {
    const first = list.find(x => x.name === 'Qwen3VLCaptioner') ?? list[0];
    if (first && !list.some(x => x.name === name)) choose(first);
  }, [cat.data]); // eslint-disable-line react-hooks/exhaustive-deps
  const count = files ? files.length : recaption ? d.items.length : missing;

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
        ...(files ? { files } : { recaption }),
        overrides: c.additional_sections.includes('caption.max_new_tokens') && Number(c.defaults[CAPTION + 'max_new_tokens'] ?? 0) < 384 ? { 'caption.max_new_tokens': 384 } : undefined,
      });
      onStarted();
      onClose();
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) {
        // one is already running (an earlier click): show it instead
        onStarted();
        onClose();
      } else setError(e);
    } finally {
      setStarting(false);
    }
  };

  return (
    <Dialog
      title={files ? `Recaption ${plural(files.length, 'photo')}` : 'Caption with a model'}
      description={
        files
          ? 'Only the photos you ticked are copied to the GPU server; their captions are replaced as the new ones come back, and the others stay as they are. A caption you edit here meanwhile is kept.'
          : 'The photos are copied to the GPU server and captioned there; each caption comes back here as it is written. A caption you edit here meanwhile is kept.'
      }
      onClose={onClose}
      footer={
        <>
          <button className="btn btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button className="btn btn-primary" disabled={!c || !pick || starting || !count} onClick={start}>
            <Sparkles />
            {starting ? 'Starting…' : count ? `${files ? 'Recaption' : 'Caption'} ${plural(count, 'photo')}` : 'Nothing to caption'}
          </button>
        </>
      }
    >
      <div className="form-grid">
        <GpuPick gpus={gpus} value={pick?.id ?? ''} onChange={setGpu} />
        {pick && busyWith && (
          <Callout kind="warn">
            {busyWith.type === 'inference' ? 'The Generate engine' : (
              <>
                The run <strong>{busyWith.name}</strong>
              </>
            )}{' '}
            is using {pick.name}'s GPU. Captioning waits until it ends, because running both at once would run the GPU out of memory.
            {busyWith.type === 'inference' ? ' Stop the engine on Generate to caption now.' : ' Pick another GPU server to caption now.'}
          </Callout>
        )}
        {pick && (
          <label className="field">
            <span>Captioner</span>
            <Select
              value={name}
              onChange={e => {
                const next = list.find(x => x.name === e.target.value);
                if (next) choose(next);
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
          <PromptField server={server} prompt={prompt} setPrompt={setPrompt} fallback={String(c.defaults[CAPTION + 'caption_prompt'] ?? '')} />
        )}
        {pick && !files && (
          <label className="check field-wide">
            <input type="checkbox" checked={recaption} onChange={e => setRecaption(e.target.checked)} />
            Replace existing captions too ({d.items.length - missing} captioned now)
          </label>
        )}
      </div>
      <ErrorNote error={cat.error} />
      <ErrorNote error={error} />
    </Dialog>
  );
}

type CaptionPrompt = { id: string; name: string; text: string; built_in: boolean };

/** A slug for a new caption prompt template's id. */
const promptId = (name: string) =>
  (
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '')
      .slice(0, 40) || 'prompt'
  ).replace(/^-/, '');

/**
 * The caption prompt, with templates kept on the studio's server: pick one
 * to fill the prompt, save the prompt as a new one, or delete one of yours.
 */
function PromptField({ server, prompt, setPrompt, fallback }: { server: Server; prompt: string; setPrompt: (p: string) => void; fallback: string }) {
  const list = useLoad(server, s => get<Items<CaptionPrompt>>(s, '/v1/caption-prompts'), []);
  const items = list.data?.items ?? [];
  const chosen = items.find(p => p.text === prompt.trim());
  const [naming, setNaming] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const save = async (name: string) => {
    setError(null);
    try {
      let id = promptId(name);
      while (items.some(p => p.id === id && (p.built_in || p.name !== name))) id = `${id.slice(0, 44)}-${Math.floor(Math.random() * 1000)}`;
      await call(server, 'PUT', `/v1/caption-prompts/${enc(id)}`, { name, text: prompt.trim() });
      setNaming(null);
      await list.reload();
    } catch (e) {
      setError(e);
    }
  };
  const remove = async (p: CaptionPrompt) => {
    setError(null);
    try {
      await call(server, 'DELETE', `/v1/caption-prompts/${enc(p.id)}`);
      await list.reload();
    } catch (e) {
      setError(e);
    }
  };
  return (
    <div className="field field-wide">
      <span>Prompt</span>
      <div className="prompt-pick">
        <Select
          value={chosen?.id ?? (prompt.trim() === fallback.trim() ? '' : '*')}
          onChange={e => {
            const p = items.find(x => x.id === e.target.value);
            setPrompt(p ? p.text : fallback);
          }}
          aria-label="Prompt template"
        >
          <option value="">The captioner's own prompt</option>
          {!chosen && prompt.trim() !== fallback.trim() && <option value="*">Edited here</option>}
          {items.map(p => (
            <option key={p.id} value={p.id}>
              {p.name}
              {p.built_in ? '' : ' (yours)'}
            </option>
          ))}
        </Select>
        {chosen && !chosen.built_in ? (
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => remove(chosen)}>
            Delete
          </button>
        ) : (
          !chosen &&
          prompt.trim() &&
          prompt.trim() !== fallback.trim() &&
          naming === null && (
            <button type="button" className="btn btn-sm" onClick={() => setNaming('')}>
              Save as template
            </button>
          )
        )}
      </div>
      {naming !== null && (
        <div className="prompt-pick">
          <input
            autoFocus
            value={naming}
            onChange={e => setNaming(e.target.value)}
            placeholder="Template name"
            maxLength={80}
            onKeyDown={e => e.key === 'Enter' && naming.trim() && (e.preventDefault(), save(naming.trim()))}
          />
          <button type="button" className="btn btn-sm btn-primary" disabled={!naming.trim()} onClick={() => save(naming.trim())}>
            Save
          </button>
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => setNaming(null)}>
            Cancel
          </button>
        </div>
      )}
      <textarea rows={5} value={prompt} onChange={e => setPrompt(e.target.value)} />
      <small>Keep [trigger] as written: the trainer puts your trigger word there.</small>
      <ErrorNote error={error} />
    </div>
  );
}

const DRAFT_KEY = 'aitk.studio.draft';

/**
 * Starts New run with this dataset. On the studio API it is copied to a GPU
 * server first (the server runs the copy; this follows it) and that server
 * is the one New run trains on; a server that trains itself uses it in place.
 */
function TrainDialog({
  server,
  d,
  gpus,
  trainsHere,
  auto,
  onAutoDone,
  onClose,
  onChange,
}: {
  server: Server;
  d: Detail;
  gpus: Machine[];
  trainsHere: boolean;
  /** a GPU server was rented for this: copy and open New run once it is picked */
  auto?: boolean;
  onAutoDone?: () => void;
  onClose: () => void;
  onChange: () => void;
}) {
  const { servers, setServers } = useStudio();
  const [where, setWhere] = useState<'here' | 'gpu'>(trainsHere && !gpus.length ? 'here' : 'gpu');
  const [gpu, setGpu] = useState('');
  const pick = gpus.find(m => m.id === gpu) ?? gpus[0] ?? null;
  const [as, setAs] = useState(d.name);
  const [replace, setReplace] = useState(false);
  // a dataset of that name already on the GPU server (null: none; undefined: not known)
  const there = useLoad(
    server,
    s =>
      pick && as.trim()
        ? get<DatasetDetail>(relayed(s, pick), `/v1/datasets/${enc(as.trim())}?limit=1`).catch(e => {
            if (e instanceof ApiError && e.status === 404) return null;
            throw e;
          })
        : Promise.resolve(null),
    [pick?.id, as.trim()],
  );
  const [sending, setSending] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState<unknown>(null);
  const alive = useRef(true);
  useEffect(
    () => () => {
      alive.current = false;
    },
    [],
  );

  /** New run's draft, pointed at this dataset (the rest of the draft is kept). */
  const openNewRun = (serverId: string, dataset: string) => {
    const draft = load<Record<string, unknown> | null>(DRAFT_KEY, null);
    // no draft yet: New run fills in the rest from the first preset
    save(DRAFT_KEY, { ...(draft ?? {}), dataset, server: serverId, step: 0 });
    go({ page: 'new' });
  };

  /** The studio's entry for that GPU server, linked now if it is not yet. */
  const serverFor = async (m: Machine): Promise<Server> => {
    const known = servers.find(s => s.machine?.id === m.id);
    if (known) return known;
    const l = await link(server, m.id);
    const { base, token, via } = linkVia(server, l);
    const s: Server = { id: uid(), name: l.name || m.name, base, token, machine: { id: m.id, control: server.id, provider: m.provider, via } };
    setServers(p => [...p, s]);
    return s;
  };

  const send = async (thenTrain: boolean) => {
    if (!pick) return;
    const target = as.trim() || d.name;
    setError(null);
    setSending({ done: 0, total: 0 });
    try {
      await post(server, `/v1/datasets/${enc(d.name)}/send`, { machine_id: pick.id, as: target, replace });
      onChange();
      for (;;) {
        await new Promise(r => setTimeout(r, 1500));
        if (!alive.current) return; // closed: the server finishes the copy, the page shows it
        const t = (await get<Detail>(server, `/v1/datasets/${enc(d.name)}?limit=1`)).remote_task;
        if (!t || t.kind !== 'send') continue;
        if (t.state === 'copying') {
          setSending({ done: t.done, total: t.total });
          continue;
        }
        onChange();
        if (t.state === 'failed') throw new Error(t.error.includes('already has a dataset') ? `${pick.name} already has a dataset named ${target}: tick Replace, or pick another name.` : t.error);
        if (thenTrain) openNewRun((await serverFor(pick)).id, target);
        else onClose();
        return;
      }
    } catch (e) {
      setError(e instanceof ApiError && e.status === 409 ? new Error('A copy or caption is already running for this dataset.') : e);
    } finally {
      if (alive.current) setSending(null);
    }
  };

  // rented for this run: carry on as soon as the server is picked
  useEffect(() => {
    if (!auto || !pick || sending || where !== 'gpu' || there.data === undefined) return;
    onAutoDone?.();
    if (there.data) setError(new Error(`${pick.name} already has a dataset named ${there.data.name}: tick Replace, or pick another name, then Copy and start a run.`));
    else send(true);
  }, [auto, pick?.id, there.data]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <Dialog
      title="Train on it"
      description={`${plural(d.images, 'photo')}, ${d.captions} captioned. New run opens with this dataset picked.`}
      onClose={onClose}
      footer={
        where === 'here' ? (
          <>
            <button className="btn btn-ghost" onClick={onClose}>
              Cancel
            </button>
            <button className="btn btn-primary" onClick={() => openNewRun(server.id, d.name)}>
              <Rocket />
              Start a run here
            </button>
          </>
        ) : (
          <>
            <button className="btn btn-ghost" onClick={onClose}>
              {sending ? 'Close' : 'Cancel'}
            </button>
            <button className="btn" disabled={!pick || !!sending} onClick={() => send(false)}>
              Only copy it there
            </button>
            <button className="btn btn-primary" disabled={!pick || !!sending} onClick={() => send(true)}>
              <Rocket />
              {sending ? (sending.total ? `Copying ${sending.done} / ${sending.total}` : 'Copying…') : 'Copy and start a run'}
            </button>
          </>
        )
      }
    >
      {trainsHere && (
        <div className="seg ds-where" role="group" aria-label="Where to train">
          <button className={where === 'here' ? 'is-on' : undefined} onClick={() => setWhere('here')}>
            On {server.name}
          </button>
          <button className={where === 'gpu' ? 'is-on' : undefined} onClick={() => setWhere('gpu')}>
            On a GPU server
          </button>
        </div>
      )}
      {where === 'here' ? (
        <p className="dialog-text">This server trains too, so the dataset is used where it is: nothing is copied.</p>
      ) : (
        <div className="form-grid">
          <GpuPick gpus={gpus} value={pick?.id ?? ''} onChange={setGpu} />
          {pick && (
            <>
              <label className="field">
                <span>Name there</span>
                <input value={as} onChange={e => setAs(e.target.value)} maxLength={128} />
              </label>
              {there.data ? (
                <label className="check field-wide">
                  <input type="checkbox" checked={replace} onChange={e => setReplace(e.target.checked)} />
                  {pick.name} already has a dataset named {there.data.name} ({plural(there.data.images, 'photo')}, {there.data.captions} captioned). Replace it with this one
                </label>
              ) : (
                there.error != null && (
                  <label className="check field-wide">
                    <input type="checkbox" checked={replace} onChange={e => setReplace(e.target.checked)} />
                    If {pick.name} already has a dataset of that name, replace it
                  </label>
                )
              )}
              <p className="quiet-note field-wide">The photos and captions are copied there; the dataset stays here too.</p>
            </>
          )}
          {sending && (
            <div className="field-wide">
              <Progress value={sending.done} max={sending.total || null} indeterminate={!sending.total} />
            </div>
          )}
        </div>
      )}
      <ErrorNote error={error} />
    </Dialog>
  );
}
