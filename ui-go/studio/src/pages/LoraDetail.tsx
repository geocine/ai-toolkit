// One LoRA of the collection: its card (name, how to use it, trigger words,
// strength, base model), its samples with how each was made, and adding more
// samples: tick gallery images, upload images, or take its run's samples.
import { Download, Images, Plus, Sparkles, WandSparkles, Star, Trash2, Upload, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Dialog } from '../components/Dialog';
import { GalleryUploadDialog, isGalleryMedia } from '../components/GalleryUploadDialog';
import { GalleryViewer } from '../components/GalleryViewer';
import { ImageGrid } from '../components/ImageGrid';
import { Callout, ErrorNote, NeedServer, PageHeader, Section, useLoad } from '../components/ui';
import { get, url, type Remote, type Server } from '../lib/api';
import {
  addRunSamples,
  addSamples,
  coverSample,
  deleteLora,
  getLora,
  imgSrc,
  listGallery,
  removeSample,
  thumbSrc,
  updateImage,
  updateLora,
  useCollectionRemote,
  type CollectionLora,
  type GalleryItem,
} from '../lib/collection';
import { useStudio } from '../lib/context';
import { ago, bytes } from '../lib/format';
import { go, href } from '../lib/route';
import { PromptEdit } from './Gallery';
import { runSampleMeta } from './Loras';
import { generateResults, generateResultUrl, keepResult, markBacked, type GenerateResult } from './Generate';

export function LoraDetail({ id }: { id: string }) {
  const { home, gpuServers } = useStudio();
  const remote = useCollectionRemote(home);
  if (!home) return <NeedServer title="LoRA" />;
  if (!remote.data)
    return (
      <>
        <PageHeader title="LoRA" />
        {remote.error ? <ErrorNote error={remote.error} /> : <p className="muted">Loading…</p>}
      </>
    );
  return <LoraOn server={home} remote={remote.data} id={id} gpuServers={gpuServers} />;
}

function LoraOn({ server, remote, id, gpuServers }: { server: Server; remote: Remote; id: string; gpuServers: Server[] }) {
  const rid = remote.id;
  const lora = useLoad(server, s => getLora(s, rid, id), [rid, id]);
  const [card, setCard] = useState<CollectionLora | null>(null);
  useEffect(() => setCard(lora.data), [lora.data]);
  const [form, setForm] = useState({ name: '', description: '', usage: '', triggers: '', strength: '1', base_model: '' });
  const formInit = useRef<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [view, setView] = useState<GalleryItem | null>(null);
  const [adding, setAdding] = useState<'gallery' | 'run' | 'generate' | null>(null);
  const [uploadFiles, setUploadFiles] = useState<File[] | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const file = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!lora.data) return;
    const l = lora.data;
    // only reset the About form when opening a different LoRA (not on sample reloads)
    if (formInit.current === l.id) return;
    formInit.current = l.id;
    setForm({ name: l.name, description: l.description, usage: l.usage, triggers: l.trigger_words.join(', '), strength: String(l.strength), base_model: l.base_model });
  }, [lora.data]);

  if (lora.error) return <ErrorNote error={lora.error} />;
  if (!card) return <p className="muted">Loading…</p>;
  const src = (it: GalleryItem) => imgSrc(server, rid, it);
  const thumb = (it: GalleryItem) => thumbSrc(server, rid, it);
  const dirty =
    form.name !== card.name ||
    form.description !== card.description ||
    form.usage !== card.usage ||
    form.triggers !== card.trigger_words.join(', ') ||
    form.strength !== String(card.strength) ||
    form.base_model !== card.base_model;

  const save = async () => {
    setSaving(true);
    setError(null);
    try {
      const parsedStrength = form.strength.trim() !== '' && Number.isFinite(Number(form.strength)) ? Number(form.strength) : 1;
      const n = await updateLora(server, rid, id, {
        name: form.name,
        description: form.description,
        usage: form.usage,
        trigger_words: form.triggers
          .split(',')
          .map(x => x.trim())
          .filter(Boolean),
        strength: parsedStrength,
        base_model: form.base_model,
      });
      setCard(n);
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } catch (e) {
      setError(e);
    } finally {
      setSaving(false);
    }
  };

  const openUpload = (files: File[]) => {
    const valid = files.filter(isGalleryMedia);
    if (valid.length) setUploadFiles(valid);
  };

  const act = async (fn: () => Promise<CollectionLora>): Promise<boolean> => {
    setError(null);
    try {
      setCard(await fn());
      return true;
    } catch (e) {
      setError(e);
      return false;
    }
  };

  return (
    <>
      <PageHeader
        title={card.name}
        description={
          <>
            {card.source.kind === 'run' ? (
              <>
                From the run <a href={href({ page: 'saved', remote: rid, name: card.source.run! })}>{card.source.run}</a>
                {card.source.step != null ? `, step ${card.source.step.toLocaleString()}` : ''}
              </>
            ) : card.source.kind === 'upload' ? (
              'Uploaded'
            ) : card.source.kind === 'merge' ? (
              'Merged from a stack'
            ) : (
              'Added from storage'
            )}{' '}
            · {bytes(card.file.size)} · added {ago(card.created_at)}
          </>
        }
        actions={
          <>
            <button className="btn btn-primary" onClick={() => go({ page: 'generate', lora: id })}>
              <Sparkles /> Use in Generate
            </button>
            {card.file.url && (
              <a className="btn" href={card.file.url} download>
                <Download /> Download
              </a>
            )}
            <button
              className="btn btn-icon btn-ghost"
              aria-label="Delete"
              title="Delete this LoRA"
              onClick={async () => {
                if (!confirm(`Delete ${card.name} from the collection? Its file goes; its samples stay in the gallery. This cannot be undone.`)) return;
                try {
                  await deleteLora(server, rid, id);
                  go({ page: 'loras' });
                } catch (e) {
                  setError(e);
                }
              }}
            >
              <Trash2 />
            </button>
          </>
        }
      />
      <ErrorNote error={error} />

      <Section title="About">
        <div className="lora-form">
          <label className="field">
            <span>Name</span>
            <input value={form.name} onChange={e => setForm({ ...form, name: e.target.value })} />
          </label>
          <div className="three-col">
            <label className="field">
              <span>Trigger words</span>
              <input value={form.triggers} placeholder="comma separated" onChange={e => setForm({ ...form, triggers: e.target.value })} />
            </label>
            <label className="field">
              <span>Strength</span>
              <input type="number" step={0.05} value={form.strength} onChange={e => setForm({ ...form, strength: e.target.value })} />
            </label>
            <label className="field">
              <span>Base model</span>
              <input value={form.base_model} placeholder="e.g. Z-Image" onChange={e => setForm({ ...form, base_model: e.target.value })} />
            </label>
          </div>
          <label className="field">
            <span>Description</span>
            <textarea rows={3} value={form.description} onChange={e => setForm({ ...form, description: e.target.value })} />
          </label>
          <label className="field">
            <span>How to use it</span>
            <textarea rows={4} value={form.usage} placeholder="Prompts that work, strength ranges, what to avoid…" onChange={e => setForm({ ...form, usage: e.target.value })} />
          </label>
          <div className="lora-form-actions">
            <button className="btn btn-primary" disabled={!dirty || saving} onClick={save}>
              {saving ? 'Saving…' : saved ? 'Saved' : 'Save'}
            </button>
          </div>
        </div>
      </Section>

      <div
        className={dragOver ? 'gal-drop-zone is-over' : 'gal-drop-zone'}
        onDragOver={e => {
          if (Array.from(e.dataTransfer.types).includes('Files')) {
            e.preventDefault();
            setDragOver(true);
          }
        }}
        onDragLeave={e => {
          if (e.currentTarget === e.target) setDragOver(false);
        }}
        onDrop={e => {
          e.preventDefault();
          setDragOver(false);
          openUpload([...(e.dataTransfer.files ?? [])]);
        }}
      >
        <Section
          title="Samples"
          description="Images made with this LoRA and how each was made. Drop ComfyUI / A1111 images here to keep their prompts and parameters automatically. The first one is its cover."
          actions={
            <>
              <input
                ref={file}
                type="file"
                accept="image/png,image/jpeg,image/webp,image/gif,video/mp4,video/webm"
                multiple
                hidden
                onChange={e => {
                  const fs = [...(e.target.files ?? [])];
                  e.target.value = '';
                  if (fs.length) openUpload(fs);
                }}
              />
              <button className="btn btn-sm" onClick={() => setAdding('gallery')}>
                <Images /> From the gallery
              </button>
              <button className="btn btn-sm" onClick={() => setAdding('generate')}>
                <WandSparkles /> From Generate
              </button>
              {card.source.run && (
                <button className="btn btn-sm" onClick={() => setAdding('run')}>
                  <Plus /> From its run
                </button>
              )}
              <button className="btn btn-sm" onClick={() => file.current?.click()}>
                <Upload /> Upload
              </button>
            </>
          }
        >
          {!card.samples.length ? (
            <p className="quiet-note">No samples yet. Drop ComfyUI / A1111 images here, back up results in Generate with this LoRA picked, or pick from the gallery.</p>
          ) : (
            <ImageGrid items={card.samples} src={thumb} onOpen={setView} badge={it => (it.id === card.samples[0].id ? 'cover' : null)} />
          )}
        </Section>
      </div>

      {view && (
        <GalleryViewer
          title={`${card.name} samples`}
          items={card.samples}
          current={view}
          onPick={setView}
          onClose={() => setView(null)}
          src={src}
          thumb={thumb}
          actions={it => (
            <>
              <PromptEdit
                key={it.id}
                item={it}
                onSave={async patch => {
                  const n = await updateImage(server, rid, it.id, patch);
                  lora.reload();
                  setView(n);
                }}
              />
              {it.id !== card.samples[0]?.id && (
                <button type="button" className="btn btn-sm" onClick={() => act(() => coverSample(server, rid, id, it.id))}>
                  <Star /> Make cover
                </button>
              )}
              <button
                type="button"
                className="btn btn-sm"
                title="Take it off this LoRA; it stays in the gallery"
                onClick={async () => {
                  if (await act(() => removeSample(server, rid, id, it.id))) setView(null);
                }}
              >
                <X /> Remove
              </button>
            </>
          )}
        />
      )}
      {uploadFiles && (
        <GalleryUploadDialog
          server={server}
          remoteId={rid}
          initialFiles={uploadFiles}
          existing={card.samples}
          fixedLora={card}
          onDone={lora.reload}
          onClose={() => setUploadFiles(null)}
        />
      )}
      {adding === 'gallery' && (
        <GalleryPick
          server={server}
          remote={remote}
          exclude={card.samples.map(s => s.id)}
          onClose={() => setAdding(null)}
          onPick={async ids => {
            if (await act(() => addSamples(server, rid, id, ids))) setAdding(null);
          }}
        />
      )}
      {adding === 'generate' && (
        <GeneratePick
          gpuServers={gpuServers}
          onClose={() => setAdding(null)}
          onPick={async (gpu, items) => {
            setError(null);
            const done: string[] = [];
            try {
              for (const r of items) {
                await keepResult(server, rid, gpu, r, id);
                done.push(r.path);
              }
              setAdding(null);
            } catch (e) {
              setError(e);
            } finally {
              markBacked(gpu, done);
              lora.reload();
            }
          }}
        />
      )}
      {adding === 'run' && card.source.run && (
        <RunSamplesPick
          server={server}
          remote={remote}
          run={card.source.run}
          onClose={() => setAdding(null)}
          onPick={async keys => {
            setError(null);
            try {
              await addRunSamples(server, rid, card.source.run!, keys, id);
              lora.reload();
              setAdding(null);
            } catch (e) {
              setError(e);
            }
          }}
        />
      )}
    </>
  );
}

function GalleryPick({ server, remote, exclude, onPick, onClose }: { server: Server; remote: Remote; exclude: string[]; onPick(ids: string[]): Promise<void>; onClose(): void }) {
  const items = useLoad(server, s => listGallery(s, remote.id), [remote.id]);
  const list = useMemo(() => (items.data ?? []).filter(i => !exclude.includes(i.id)), [items.data, exclude]);
  const [picked, setPicked] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  return (
    <Dialog
      title="Add samples from the gallery"
      description="Tick the images to show on this LoRA. They keep how they were made."
      xl
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose}>
            Cancel
          </button>
          <button
            className="btn btn-primary"
            disabled={!picked.length || busy}
            onClick={async () => {
              setBusy(true);
              await onPick(picked);
              setBusy(false);
            }}
          >
            {busy ? 'Adding…' : `Add ${picked.length || ''}`}
          </button>
        </>
      }
    >
      <ErrorNote error={items.error} />
      {items.data == null ? (
        <p className="muted">Loading…</p>
      ) : !list.length ? (
        <Callout>
          The gallery has no other images. Back up results from <a href={href({ page: 'generate' })}>Generate</a>, or upload some on the <a href={href({ page: 'gallery' })}>Gallery</a>.
        </Callout>
      ) : (
        <ImageGrid items={list} src={it => thumbSrc(server, remote.id, it)} picking picked={picked} onToggle={id => setPicked(p => (p.includes(id) ? p.filter(x => x !== id) : [...p, id]))} />
      )}
    </Dialog>
  );
}

/** Images made in Generate on a GPU server (the results this browser keeps for
 *  it). Ticked ones are copied into the gallery with how they were made, as
 *  samples of this LoRA. */
function GeneratePick({ gpuServers, onPick, onClose }: { gpuServers: Server[]; onPick(gpu: Server, items: GenerateResult[]): Promise<void>; onClose(): void }) {
  const withResults = gpuServers.filter(s => generateResults(s).some(r => r.kind === 'image'));
  const [sid, setSid] = useState(withResults[0]?.id ?? gpuServers[0]?.id ?? '');
  const gpu = gpuServers.find(s => s.id === sid);
  const results = useMemo(() => (gpu ? generateResults(gpu).filter(r => r.kind === 'image') : []), [gpu]);
  const items = useMemo(() => results.map(r => ({ id: r.path, kind: 'image', prompt: r.prompt }) as unknown as GalleryItem), [results]);
  const [picked, setPicked] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  return (
    <Dialog
      title="Add samples from Generate"
      description="Tick images you made in Generate. Each is kept in the gallery with its prompt, seed, size and LoRAs, and shown on this LoRA."
      xl
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose}>
            Cancel
          </button>
          <button
            className="btn btn-primary"
            disabled={!picked.length || busy || !gpu}
            onClick={async () => {
              if (!gpu) return;
              setBusy(true);
              await onPick(
                gpu,
                results.filter(r => picked.includes(r.path)),
              );
              setBusy(false);
            }}
          >
            {busy ? 'Adding…' : `Add ${picked.length || ''}`}
          </button>
        </>
      }
    >
      {gpuServers.length > 1 && (
        <label className="field">
          <span>GPU server</span>
          <select
            value={sid}
            onChange={e => {
              setSid(e.target.value);
              setPicked([]);
            }}
          >
            {gpuServers.map(s => (
              <option key={s.id} value={s.id}>
                {s.name} ({generateResults(s).filter(r => r.kind === 'image').length} images)
              </option>
            ))}
          </select>
        </label>
      )}
      {!gpu ? (
        <Callout>No GPU server is online. Generate runs on one.</Callout>
      ) : !items.length ? (
        <Callout>
          No Generate results on {gpu.name} yet. Make some in <a href={href({ page: 'generate' })}>Generate</a>.
        </Callout>
      ) : (
        <ImageGrid
          items={items}
          src={it =>
            generateResultUrl(
              gpu,
              results.find(r => r.path === it.id)!,
            )
          }
          picking
          picked={picked}
          onToggle={id => setPicked(p => (p.includes(id) ? p.filter(x => x !== id) : [...p, id]))}
        />
      )}
    </Dialog>
  );
}

interface StoredView {
  config: Record<string, any>;
  samples: { key: string; name: string; step: number | null; index: number | null; url?: string }[];
}

function RunSamplesPick({ server, remote, run, onPick, onClose }: { server: Server; remote: Remote; run: string; onPick(s: ReturnType<typeof runSampleMeta>[]): Promise<void>; onClose(): void }) {
  const q = `remote=${encodeURIComponent(remote.id)}`;
  const view = useLoad(server, s => get<StoredView>(s, `/v1/portable/jobs/${encodeURIComponent(run)}/view?${q}`), [run]);
  const [picked, setPicked] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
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
  return (
    <Dialog
      title={`Samples of ${run}`}
      description="Tick the run's samples to keep with this LoRA, with their prompts and settings."
      xl
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose}>
            Cancel
          </button>
          <button
            className="btn btn-primary"
            disabled={!picked.length || busy}
            onClick={async () => {
              setBusy(true);
              await onPick(samples.filter(s => picked.includes(s.key)).map(s => runSampleMeta(view.data?.config, s)));
              setBusy(false);
            }}
          >
            {busy ? 'Copying…' : `Add ${picked.length || ''}`}
          </button>
        </>
      }
    >
      <ErrorNote error={view.error} />
      {view.data == null ? (
        <p className="muted">Loading…</p>
      ) : !samples.length ? (
        <p className="muted">This run kept no samples.</p>
      ) : (
        <ImageGrid
          items={items}
          src={it => it.url || url(server, `/v1/portable/jobs/${encodeURIComponent(run)}/files/raw?${q}&key=${encodeURIComponent(it.key)}`)}
          picking
          picked={picked}
          onToggle={id => setPicked(p => (p.includes(id) ? p.filter(x => x !== id) : [...p, id]))}
        />
      )}
    </Dialog>
  );
}
