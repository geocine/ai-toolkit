// LoRAs: the collection kept on the studio's storage, apart from the runs
// that made them. Add one from a saved run (with its samples) or upload one,
// then name it, describe how to use it and pick its samples on its own page.
// Stacks save LoRAs that are used together, with their strengths.
import { Combine, Layers, Library, Loader2, Pencil, Plus, Trash2, Upload } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Dialog } from '../components/Dialog';
import { ImageGrid } from '../components/ImageGrid';
import { NumberInput } from '../components/NumberInput';
import { Select } from '../components/Select';
import { Callout, Empty, ErrorNote, NeedServer, PageHeader, Progress, Section, useLoad } from '../components/ui';
import { get, post, url, type Items, type PortableFiles, type PortableJob, type Remote, type Server } from '../lib/api';
import {
  deleteStack,
  focalPosition,
  imgSrc,
  listCopyTasks,
  listLoras,
  loraFileName,
  listStacks,
  saveStack,
  startAddFromRun,
  thumbSrc,
  uploadLora,
  useCollectionRemote,
  type CollectionLora,
  type CopyTask,
  type GalleryItem,
  type RunSampleIn,
  type Stack,
} from '../lib/collection';
import { useStudio } from '../lib/context';
import { fetchInto } from '../lib/copy';
import { ago, bytes } from '../lib/format';
import { go, href } from '../lib/route';

export function Loras() {
  const { home } = useStudio();
  const remote = useCollectionRemote(home);
  if (!home) return <NeedServer title="LoRAs" />;
  if (remote.data === null && !remote.error)
    return (
      <>
        <PageHeader title="LoRAs" />
        <p className="muted">Loading…</p>
      </>
    );
  if (!remote.data)
    return (
      <>
        <PageHeader title="LoRAs" description="Your LoRA collection, kept on your storage." />
        <ErrorNote error={remote.error} />
        <Callout>
          The collection lives on your storage. <a href={href({ page: 'storage' })}>Add an S3 bucket on Storage</a> first.
        </Callout>
      </>
    );
  return <LorasOn server={home} remote={remote.data} />;
}

function copyTaskStatus(t: CopyTask): string {
  if (t.state === 'done') return 'Copied to collection';
  if (t.state === 'failed') return `Failed: ${t.error || 'unknown error'}`;
  if (t.phase === 'samples') {
    return `Copying samples · ${t.samples_done} / ${t.samples_total} (${t.percent}%)`;
  }
  const verb = t.phase === 'uploading' ? 'Saving to collection' : 'Downloading LoRA';
  const sz = t.bytes_total > 0 ? ` (${bytes(t.bytes_done)} / ${bytes(t.bytes_total)})` : '';
  return `${verb} · ${t.percent}%${sz}`;
}

function LorasOn({ server, remote }: { server: Server; remote: Remote }) {
  const rid = remote.id;
  const loras = useLoad(server, s => listLoras(s, rid), [rid]);
  const stacks = useLoad(server, s => listStacks(s, rid), [rid]);
  const [copyPollMs, setCopyPollMs] = useState(0);
  const copies = useLoad(server, s => listCopyTasks(s, rid).catch(() => [] as CopyTask[]), [rid], copyPollMs);
  const [dismissedCopies, setDismissedCopies] = useState<string[]>([]);
  const shownCopies = (copies.data ?? []).filter(t => !dismissedCopies.includes(t.id) && (t.state === 'copying' || t.state === 'failed'));
  const prevCopying = useRef<Set<string>>(new Set());
  useEffect(() => {
    const cur = copies.data ?? [];
    const nowCopying = new Set(cur.filter(t => t.state === 'copying').map(t => t.id));
    setCopyPollMs(nowCopying.size > 0 ? 1000 : 0);
    // reload LoRAs as soon as any background copy finishes
    for (const id of prevCopying.current) {
      if (!nowCopying.has(id)) {
        loras.reload();
        break;
      }
    }
    prevCopying.current = nowCopying;
  }, [copies.data]); // eslint-disable-line react-hooks/exhaustive-deps
  const [adding, setAdding] = useState<'upload' | 'run' | null>(null);
  const [stackEdit, setStackEdit] = useState<Stack | 'new' | null>(null);
  const [merging, setMerging] = useState<Stack | null>(null);
  const [error, setError] = useState<unknown>(null);
  const byId = useMemo(() => Object.fromEntries((loras.data ?? []).map(l => [l.id, l])), [loras.data]);
  const list = loras.data ?? [];

  return (
    <>
      <PageHeader
        title="LoRAs"
        description={`Your LoRA collection on ${remote.name}: each with how to use it and sample images. Generate can use any of them on a GPU server.`}
        actions={
          <>
            <button className="btn" onClick={() => setAdding('upload')}>
              <Upload /> Upload a LoRA
            </button>
            <button
              className="btn btn-primary"
              onClick={() => {
                copies.reload();
                setAdding('run');
              }}
            >
              <Plus /> Add from a run
            </button>
          </>
        }
      />
      <ErrorNote error={error || loras.error} />
      {shownCopies.map(t =>
        t.state === 'failed' ? (
          <Callout key={t.id} kind="warn">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
              <span>
                Copying <strong>{t.name}</strong> failed: {t.error || 'unknown error'}
              </span>
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => setDismissedCopies(d => [...d, t.id])}>
                Dismiss
              </button>
            </div>
          </Callout>
        ) : (
          <div key={t.id} className="card dataset-task" style={{ marginBottom: 16 }}>
            <p>
              Copying <strong>{t.name}</strong> <span className="muted num">· {copyTaskStatus(t)}</span>
            </p>
            <Progress value={t.percent} max={100} />
            <small className="muted">Runs on the server: you can leave this page.</small>
          </div>
        ),
      )}
      {loras.data == null ? (
        <p className="muted">Loading…</p>
      ) : !list.length ? (
        <Empty icon={<Library />}>No LoRAs yet. Add one from a run you trained, or upload a .safetensors file.</Empty>
      ) : (
        <ul className="lora-cards">
          {list.map(l => (
            <li key={l.id}>
              <a className="lora-card" href={href({ page: 'lora', id: l.id })}>
                <span className="lora-cover">
                  {l.samples[0] ? (
                    l.samples[0].kind === 'video' ? (
                      <video src={imgSrc(server, rid, l.samples[0])} muted />
                    ) : (
                      <img
                        src={thumbSrc(server, rid, l.samples[0])}
                        style={focalPosition(l.samples[0]) ? { objectPosition: focalPosition(l.samples[0]) } : undefined}
                        alt=""
                        loading="lazy"
                      />
                    )
                  ) : (
                    <Library />
                  )}
                </span>
                <span className="lora-card-body">
                  <strong className="ellipsis">{l.name}</strong>
                  <span className="muted ellipsis">{l.base_model || (l.source.run ? `from ${l.source.run}` : l.source.kind === 'upload' ? 'uploaded' : '')}</span>
                  <span className="lora-card-meta muted num">
                    {l.trigger_words.length > 0 && <span className="lora-trigger mono">{l.trigger_words[0]}</span>}
                    {l.samples.length} sample{l.samples.length === 1 ? '' : 's'} · {bytes(l.file.size)}
                  </span>
                </span>
              </a>
            </li>
          ))}
        </ul>
      )}

      <Section
        title="Stacks"
        description="LoRAs you use together, with their strengths. Generate loads a stack in one click; a GPU server can also merge one into a single LoRA."
        actions={
          <button className="btn btn-sm" disabled={!list.length} onClick={() => setStackEdit('new')}>
            <Layers /> New stack
          </button>
        }
      >
        <ErrorNote error={stacks.error} />
        {stacks.data && !stacks.data.length && <p className="quiet-note">No stacks yet.</p>}
        <ul className="stack-list">
          {(stacks.data ?? []).map(st => (
            <li key={st.id} className="stack-row">
              <span className="stack-main">
                <strong>{st.name}</strong>
                <span className="muted">
                  {st.items.map((it, i) => (
                    <span key={it.id}>
                      {i > 0 && ' + '}
                      {byId[it.id]?.name ?? <s title="deleted from the collection">missing</s>} <span className="num">{it.strength}</span>
                    </span>
                  ))}
                </span>
                {st.description && <span className="muted">{st.description}</span>}
              </span>
              <button className="btn btn-sm" onClick={() => go({ page: 'generate', stack: st.id })} disabled={st.items.some(it => !byId[it.id])}>
                Use in Generate
              </button>
              <button className="btn btn-sm" title="Merge into one LoRA file on a GPU server" onClick={() => setMerging(st)} disabled={st.items.length < 2 || st.items.some(it => !byId[it.id])}>
                <Combine /> Merge
              </button>
              <button className="btn btn-sm btn-icon btn-ghost" aria-label="Edit" title="Edit" onClick={() => setStackEdit(st)}>
                <Pencil />
              </button>
              <button
                className="btn btn-sm btn-icon btn-ghost"
                aria-label="Delete"
                title="Delete the stack (its LoRAs stay)"
                onClick={async () => {
                  if (!confirm(`Delete the stack ${st.name}? Its LoRAs stay in the collection.`)) return;
                  try {
                    await deleteStack(server, rid, st.id);
                    stacks.reload();
                  } catch (e) {
                    setError(e);
                  }
                }}
              >
                <Trash2 />
              </button>
            </li>
          ))}
        </ul>
      </Section>

      {adding === 'upload' && <UploadDialog server={server} remote={remote} onClose={() => setAdding(null)} onDone={l => go({ page: 'lora', id: l.id })} />}
      {adding === 'run' && (
        <FromRunDialog
          server={server}
          remote={remote}
          activeTasks={copies.data ?? []}
          onStarted={() => {
            setCopyPollMs(1000);
            copies.reload();
          }}
          onClose={() => setAdding(null)}
          onDone={loraId => {
            loras.reload();
            go({ page: 'lora', id: loraId });
          }}
        />
      )}
      {merging && (
        <MergeDialog
          home={server}
          remote={remote}
          stack={merging}
          cards={merging.items.map(it => byId[it.id]).filter(Boolean)}
          onClose={() => setMerging(null)}
          onDone={l => go({ page: 'lora', id: l.id })}
        />
      )}
      {stackEdit && (
        <StackDialog
          server={server}
          remote={remote}
          loras={list}
          stack={stackEdit === 'new' ? null : stackEdit}
          onClose={() => setStackEdit(null)}
          onDone={() => {
            setStackEdit(null);
            stacks.reload();
          }}
        />
      )}
    </>
  );
}

function CardFields({ v, set }: { v: CardInput; set(v: CardInput): void }) {
  return (
    <>
      <label className="field">
        <span>Name</span>
        <input value={v.name} onChange={e => set({ ...v, name: e.target.value })} />
      </label>
      <div className="two-col">
        <label className="field">
          <span>Trigger words</span>
          <input value={v.triggers} placeholder="comma separated" onChange={e => set({ ...v, triggers: e.target.value })} />
        </label>
        <label className="field">
          <span>Base model</span>
          <input value={v.base_model} placeholder="e.g. Z-Image, FLUX.1-dev" onChange={e => set({ ...v, base_model: e.target.value })} />
        </label>
      </div>
      <label className="field">
        <span>Description</span>
        <textarea rows={2} value={v.description} onChange={e => set({ ...v, description: e.target.value })} />
      </label>
    </>
  );
}

interface CardInput {
  name: string;
  triggers: string;
  base_model: string;
  description: string;
}
const splitTriggers = (s: string) =>
  s
    .split(',')
    .map(x => x.trim())
    .filter(Boolean);

function UploadDialog({ server, remote, onClose, onDone }: { server: Server; remote: Remote; onClose(): void; onDone(l: CollectionLora): void }) {
  const [f, setF] = useState<File | null>(null);
  const [v, setV] = useState<CardInput>({ name: '', triggers: '', base_model: '', description: '' });
  const [done, setDone] = useState<number | null>(null);
  const [error, setError] = useState<unknown>(null);
  const abort = useRef<AbortController | null>(null);
  useEffect(() => () => abort.current?.abort(), []);
  const start = async () => {
    if (!f) return;
    setError(null);
    setDone(0);
    abort.current = new AbortController();
    try {
      const l = await uploadLora(server, remote.id, f, { name: v.name, trigger_words: splitTriggers(v.triggers), base_model: v.base_model, description: v.description }, setDone, abort.current.signal);
      onDone(l);
    } catch (e) {
      if (!(e instanceof DOMException && e.name === 'AbortError')) setError(e);
      setDone(null);
    }
  };
  return (
    <Dialog
      title="Upload a LoRA"
      description={`A .safetensors file from this computer goes into your collection on ${remote.name}.`}
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose}>
            Cancel
          </button>
          <button className="btn btn-primary" disabled={!f || done !== null} onClick={start}>
            <Upload /> {done !== null && f ? `Uploading ${Math.round((done / f.size) * 100)}%` : 'Upload'}
          </button>
        </>
      }
    >
      <label className="field">
        <span>File</span>
        <input
          type="file"
          accept=".safetensors"
          onChange={e => {
            const file = e.target.files?.[0] ?? null;
            setF(file);
            if (file && !v.name) setV({ ...v, name: file.name.replace(/\.safetensors$/i, '') });
          }}
        />
      </label>
      {f && <p className="muted num">{bytes(f.size)}</p>}
      <CardFields v={v} set={setV} />
      <ErrorNote error={error} />
    </Dialog>
  );
}

interface StoredView {
  config: Record<string, any>;
  samples: { key: string; name: string; step: number | null; index: number | null; url?: string }[];
}

/** A run sample's prompt and settings, from the run's config. */
export function runSampleMeta(config: Record<string, any> | undefined, s: { key: string; index: number | null; step: number | null }): RunSampleIn {
  const p = (config?.config?.process?.[0] ?? {}) as Record<string, any>;
  const sc = (p.sample ?? {}) as Record<string, any>;
  const one = (s.index != null && Array.isArray(sc.samples) ? sc.samples[s.index] : null) ?? {};
  const trig = p.trigger_word ?? '';
  const prompt = String(one.prompt ?? '').replaceAll('[trigger]', trig);
  const neg = one.neg ?? sc.neg;
  const { samples: _all, ...rest } = sc;
  return {
    key: s.key,
    prompt,
    negative: neg ? String(neg) : undefined,
    seed: typeof (one.seed ?? sc.seed) === 'number' ? (one.seed ?? sc.seed) : undefined,
    width: one.width ?? sc.width,
    height: one.height ?? sc.height,
    settings: { model: p.model, sample: { ...rest, ...one, prompt }, trigger_word: trig || undefined, step: s.step },
  };
}

function FromRunDialog({
  server,
  remote,
  activeTasks,
  onStarted,
  onClose,
  onDone,
}: {
  server: Server;
  remote: Remote;
  activeTasks: CopyTask[];
  onStarted(): void;
  onClose(): void;
  onDone(loraId: string): void;
}) {
  const rid = remote.id;
  const ongoingCopies = activeTasks.filter(t => t.state === 'copying');
  const initialOngoing = ongoingCopies[0] ?? null;
  const jobs = useLoad(server, s => get<Items<PortableJob>>(s, `/v1/portable/jobs?remote=${encodeURIComponent(rid)}`).then(r => r.items), [rid]);
  const [run, setRun] = useState(() => initialOngoing?.run ?? '');
  const q = `remote=${encodeURIComponent(rid)}`;
  const base = run ? `/v1/portable/jobs/${encodeURIComponent(run)}` : '';
  const files = useLoad(run ? server : null, s => get<PortableFiles>(s, `${base}/files?${q}`), [run]);
  const view = useLoad(run ? server : null, s => get<StoredView>(s, `${base}/view?${q}`), [run]);
  const models = (files.data?.files ?? []).filter(f => f.kind === 'lora' || f.kind === 'checkpoint');
  const [key, setKey] = useState(() => initialOngoing?.key ?? '');
  const [v, setV] = useState<CardInput>(() => ({ name: initialOngoing?.name ?? '', triggers: '', base_model: '', description: '' }));
  const [picked, setPicked] = useState<string[]>([]);
  const [starting, setStarting] = useState(false);
  const [taskId, setTaskId] = useState<string | null>(() => initialOngoing?.id ?? null);
  const [initialTask, setInitialTask] = useState<CopyTask | null>(() => initialOngoing);
  const [error, setError] = useState<unknown>(null);

  // if activeTasks finishes loading right after reopening the popup, attach to an ongoing copy
  useEffect(() => {
    if (!taskId && !run && ongoingCopies.length > 0) {
      const t = ongoingCopies[0];
      setTaskId(t.id);
      setInitialTask(t);
      setRun(t.run ?? '');
      setKey(t.key ?? '');
      setV(x => ({ ...x, name: x.name || t.name }));
    }
  }, [ongoingCopies.length]); // eslint-disable-line react-hooks/exhaustive-deps

  const trackedTask = taskId ? (activeTasks.find(t => t.id === taskId) ?? initialTask) : null;
  const matchedCopy = trackedTask?.state === 'copying' ? trackedTask : ongoingCopies.find(t => t.run === run && t.key === key) ?? null;
  const bannerCopies = trackedTask?.state === 'copying' && !ongoingCopies.some(t => t.id === trackedTask.id) ? [trackedTask, ...ongoingCopies] : ongoingCopies;
  const sameCopying = starting || !!matchedCopy;

  // navigate to the new LoRA if the popup is still open when the tracked copy finishes
  useEffect(() => {
    if (!trackedTask) return;
    if (trackedTask.state === 'done' && trackedTask.lora_id) {
      onDone(trackedTask.lora_id);
    } else if (trackedTask.state === 'failed') {
      setError(new Error(trackedTask.error || 'Copying failed'));
      setTaskId(null);
      setInitialTask(null);
    }
  }, [trackedTask?.state, trackedTask?.lora_id, trackedTask?.error]); // eslint-disable-line react-hooks/exhaustive-deps

  // defaults from the run: its finished LoRA, trigger word and model
  useEffect(() => {
    if (models.length && (!key || !models.some(m => m.key === key))) setKey(models[0].key);
  }, [models.length, run]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const p = view.data?.config?.config?.process?.[0];
    if (!p) return;
    setV(x => ({ ...x, triggers: x.triggers || String(p.trigger_word ?? ''), base_model: x.base_model || String(p.model?.arch ?? p.model?.name_or_path ?? '') }));
  }, [view.data]);

  const samples = view.data?.samples ?? [];
  const items: GalleryItem[] = samples.map(s => ({
    id: s.key,
    key: s.key,
    size: 0,
    kind: /\.(mp4|webm)$/i.test(s.key) ? 'video' : 'image',
    prompt: runSampleMeta(view.data?.config, s).prompt,
    from: 'run',
    lora_ids: [],
    created_at: '',
    url: s.url,
  }));
  const src = (it: GalleryItem) => it.url || url(server, `/v1/portable/jobs/${encodeURIComponent(run)}/files/raw?${q}&key=${encodeURIComponent(it.key)}`);

  const add = async () => {
    setStarting(true);
    setError(null);
    try {
      const t = await startAddFromRun(server, {
        remote: rid,
        run,
        key,
        name: v.name,
        description: v.description,
        trigger_words: splitTriggers(v.triggers),
        base_model: v.base_model,
        samples: samples.filter(s => picked.includes(s.key)).map(s => runSampleMeta(view.data?.config, s)),
      });
      setTaskId(t.id);
      setInitialTask(t);
      onStarted();
    } catch (e) {
      setError(e);
    } finally {
      setStarting(false);
    }
  };

  return (
    <Dialog
      title="Add a LoRA from a run"
      description={`Copies a run's LoRA (or a checkpoint) on ${remote.name} into the collection, so it stays when you delete the run. Tick its samples to keep them with it.`}
      wide
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose}>
            {bannerCopies.length > 0 ? 'Close (runs in background)' : 'Cancel'}
          </button>
          <button className="btn btn-primary" disabled={!run || !key || sameCopying} onClick={add}>
            {matchedCopy ? `Copying ${matchedCopy.percent}%…` : starting ? 'Starting…' : `Add${picked.length ? ` with ${picked.length} sample${picked.length === 1 ? '' : 's'}` : ''}`}
          </button>
        </>
      }
    >
      {bannerCopies.map(t => (
        <div key={t.id} className="card dataset-task" style={{ marginBottom: 12 }}>
          <p className="num">
            Copying <strong>{t.name}</strong> · {copyTaskStatus(t)}
          </p>
          <Progress value={t.percent} max={100} />
          <small className="muted">You can close this window; copying continues on the server and stays visible here if you reopen it.</small>
        </div>
      ))}
      <ErrorNote error={jobs.error} />
      <div className="two-col">
        <label className="field">
          <span>Run</span>
          <Select
            value={run}
            disabled={starting}
            onChange={e => {
              const next = e.target.value;
              setRun(next);
              setKey('');
              setPicked([]);
              setV({ name: next, triggers: '', base_model: '', description: '' });
              if (trackedTask && trackedTask.run !== next) {
                setTaskId(null);
                setInitialTask(null);
              }
            }}
          >
            <option value="">{jobs.data ? (jobs.data.length ? 'Pick a run' : 'No runs kept on storage') : 'Loading…'}</option>
            {(jobs.data ?? []).map(j => (
              <option key={j.name} value={j.name}>
                {j.name} · step {j.step.toLocaleString()} · {ago(j.updated_at)}
              </option>
            ))}
          </Select>
        </label>
        <label className="field">
          <span>File</span>
          <Select value={key} onChange={e => setKey(e.target.value)} disabled={!models.length || starting}>
            {!models.length && <option value="">{run ? (files.data ? 'No LoRA or checkpoint' : 'Loading…') : '—'}</option>}
            {models.map(f => (
              <option key={f.key} value={f.key}>
                {f.kind === 'lora' ? 'Finished LoRA' : `Checkpoint ${f.step?.toLocaleString() ?? ''}`} · {bytes(f.size)}
              </option>
            ))}
          </Select>
        </label>
      </div>
      <ErrorNote error={files.error || view.error} />
      {run && <CardFields v={v} set={setV} />}
      {samples.length > 0 && (
        <div className="field">
          <span>
            Samples to keep with it <span className="muted">({picked.length} ticked, with their prompts and settings)</span>
          </span>
          <ImageGrid items={items} src={src} picking picked={picked} onToggle={id => !sameCopying && setPicked(p => (p.includes(id) ? p.filter(x => x !== id) : [...p, id]))} />
        </div>
      )}
      <ErrorNote error={error} />
    </Dialog>
  );
}

function StackDialog({ server, remote, loras, stack, onClose, onDone }: { server: Server; remote: Remote; loras: CollectionLora[]; stack: Stack | null; onClose(): void; onDone(): void }) {
  const [name, setName] = useState(stack?.name ?? '');
  const [description, setDescription] = useState(stack?.description ?? '');
  const [items, setItems] = useState<Stack['items']>(stack?.items ?? []);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const has = (id: string) => items.find(i => i.id === id);
  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      await saveStack(server, remote.id, { name, description, items }, stack?.id);
      onDone();
    } catch (e) {
      setError(e);
      setBusy(false);
    }
  };
  return (
    <Dialog
      title={stack ? `Edit ${stack.name}` : 'New stack'}
      description="Tick the LoRAs to use together and set each one's strength."
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose}>
            Cancel
          </button>
          <button className="btn btn-primary" disabled={!name.trim() || !items.length || busy} onClick={save}>
            {busy ? 'Saving…' : 'Save'}
          </button>
        </>
      }
    >
      <div className="stack-form">
        <label className="field">
          <span>Name</span>
          <input value={name} onChange={e => setName(e.target.value)} placeholder="e.g. Hyewon in film style" autoFocus />
        </label>
        <label className="field">
          <span>Description</span>
          <textarea rows={2} value={description} onChange={e => setDescription(e.target.value)} placeholder="What this combination is for (optional)" />
        </label>
        <div className="field">
          <div className="stack-pick-head">
            <span>LoRAs</span>
            <span className="muted">{items.length ? `${items.length} picked` : 'Tick at least one'}</span>
          </div>
          <ul className="stack-pick">
            {loras.map(l => {
              const it = has(l.id);
              return (
                <li key={l.id} className={it ? 'is-on' : undefined}>
                  <label className="stack-pick-name">
                    <input type="checkbox" checked={!!it} onChange={e => setItems(e.target.checked ? [...items, { id: l.id, strength: l.strength || 1 }] : items.filter(i => i.id !== l.id))} />
                    <span className="ellipsis" title={l.name}>
                      {l.name}
                    </span>
                    {l.base_model && <span className="stack-pick-base">{l.base_model}</span>}
                  </label>
                  {it && (
                    <label className="stack-strength">
                      <span>Strength</span>
                      <NumberInput
                        step={0.05}
                        min={-4}
                        max={4}
                        fallback={1}
                        value={it.strength}
                        aria-label={`${l.name} strength`}
                        onValue={n => setItems(items.map(i => (i.id === l.id ? { ...i, strength: n } : i)))}
                      />
                    </label>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
        <ErrorNote error={error} />
      </div>
    </Dialog>
  );
}

/**
 * Merge a stack into one LoRA: a GPU server pulls each LoRA from the bucket,
 * merges them with their strengths (ui_scripts/merge_loras.py), and the browser
 * hands the merged file to the collection.
 */
const authHeaders = (s: Server): Record<string, string> => (s.token ? { Authorization: `Bearer ${s.token}` } : {});

function MergeDialog({ home, remote, stack, cards, onClose, onDone }: { home: Server; remote: Remote; stack: Stack; cards: CollectionLora[]; onClose(): void; onDone(l: CollectionLora): void }) {
  const { gpuServers } = useStudio();
  const [gpuId, setGpuId] = useState(gpuServers[0]?.id ?? '');
  const gpu = gpuServers.find(g => g.id === gpuId) ?? gpuServers[0];
  const [name, setName] = useState(`${stack.name} merged`);
  const [step, setStep] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const strength = (id: string) => stack.items.find(i => i.id === id)?.strength ?? 1;

  const run = async () => {
    if (!gpu) return;
    setError(null);
    try {
      const parts: { path: string; strength: number }[] = [];
      for (const c of cards) {
        if (!c.file.url) throw new Error(`${remote.name} hands out no download links, so ${gpu.name} cannot pull ${c.name}.`);
        setStep(`Copying ${c.name} to ${gpu.name}…`);
        const t = await fetchInto(gpu, c.file.url, `loras/${loraFileName(c.name)}`, c.file.sha256, c.file.size, t =>
          setStep(`Copying ${c.name} to ${gpu.name}… ${t.total ? Math.round((t.bytes / t.total) * 100) + '%' : bytes(t.bytes)}`),
        );
        if (t.state !== 'done') throw new Error(t.error || `copying ${c.name} failed`);
        parts.push({ path: t.abs_path, strength: strength(c.id) });
      }
      setStep('Merging…');
      const settings = await get<{ training_folder: string }>(gpu, '/v1/settings');
      const file = loraFileName(name);
      const output = `${settings.training_folder.replace(/[\\/]+$/, '')}/${file}`;
      const r = await post<{ ok: boolean; result: { output?: string } | null; stderr: string; error?: string }>(gpu, '/v1/scripts', {
        script: 'merge_loras.py',
        args: { loras: JSON.stringify(parts), output, device: 'cuda' },
      });
      if (!r.ok || !r.result?.output) {
        const tail = (r.stderr || '').trim().split('\n').slice(-2).join(' ');
        throw new Error(r.error || tail || 'the merge returned nothing');
      }
      setStep('Saving to the collection…');
      const res = await fetch(url(gpu, `/v1/media/files/${encodeURIComponent(settings.training_folder.replace(/[\\/]+$/, ''))}/${encodeURIComponent(file)}`), {
        headers: authHeaders(gpu),
        credentials: 'include',
      });
      if (!res.ok) throw new Error(`${gpu.name} answered ${res.status} for the merged file`);
      const blob = await res.blob();
      const l = await uploadLora(
        home,
        remote.id,
        new File([blob], file),
        {
          name: name.trim() || stack.name,
          description: stack.description || `Merged from ${cards.map(c => `${c.name} (${strength(c.id)})`).join(', ')}.`,
          trigger_words: [...new Set(cards.flatMap(c => c.trigger_words))],
          base_model: cards[0]?.base_model,
          merged_from: cards.map(c => c.id),
        },
        done => setStep(`Saving to the collection… ${Math.round((done / blob.size) * 100)}%`),
      );
      onDone(l);
    } catch (e) {
      setError(e);
      setStep(null);
    }
  };

  return (
    <Dialog
      title={`Merge ${stack.name}`}
      description="A GPU server merges these LoRAs, each at its strength, into one LoRA file and saves it in the collection. The stack stays as it is."
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose}>
            Cancel
          </button>
          <button className="btn btn-primary" disabled={!gpu || !!step} onClick={run}>
            {step ? <Loader2 className="spin" /> : <Combine />} {step ? 'Merging…' : 'Merge'}
          </button>
        </>
      }
    >
      <ul className="stack-list">
        {cards.map(c => (
          <li key={c.id} className="stack-row">
            <span className="stack-main">
              <strong>{c.name}</strong>
              <span className="muted">{bytes(c.file.size)}</span>
            </span>
            <span className="num">{strength(c.id)}</span>
          </li>
        ))}
      </ul>
      <label className="field">
        <span>Name of the merged LoRA</span>
        <input value={name} onChange={e => setName(e.target.value)} />
      </label>
      {gpuServers.length ? (
        <label className="field">
          <span>Merge on</span>
          <Select value={gpu?.id ?? ''} onChange={e => setGpuId(e.target.value)}>
            {gpuServers.map(g => (
              <option key={g.id} value={g.id}>
                {g.name}
              </option>
            ))}
          </Select>
        </label>
      ) : (
        <Callout>
          Merging runs on a GPU server. <a href={href({ page: 'monitor' })}>Rent one</a>, then come back.
        </Callout>
      )}
      {cards.some(c => c.base_model && c.base_model !== cards[0].base_model) && <Callout>These LoRAs name different base models. A merge only makes sense for LoRAs of the same model.</Callout>}
      {step && <p className="muted num">{step}</p>}
      <ErrorNote error={error} />
    </Dialog>
  );
}
