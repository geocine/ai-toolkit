// Gallery: every image kept on the studio's storage with how it was made:
// Generate results (Back up), run samples and uploads. Tick some to make them
// samples of a LoRA in the collection, or to delete them.
import { Images, Plus, Trash2, Upload, WandSparkles, X } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { GalleryUploadDialog, isGalleryMedia } from '../components/GalleryUploadDialog';
import { GalleryViewer } from '../components/GalleryViewer';
import { GeneratePickDialog } from '../components/GeneratePickDialog';
import { ImageGrid } from '../components/ImageGrid';
import { NumberInput } from '../components/NumberInput';
import { Select } from '../components/Select';
import { Callout, Empty, ErrorNote, NeedServer, PageHeader, useLoad } from '../components/ui';
import type { Remote, Server } from '../lib/api';
import { addSamples, deleteImage, imgSrc, listGallery, listLoras, removeSample, thumbSrc, updateImage, useCollectionRemote, type CollectionLora, type GalleryItem, type GalleryItemPatch, type UsedLora } from '../lib/collection';
import { useStudio } from '../lib/context';
import { href } from '../lib/route';

export function Gallery() {
  const { home, gpuServers } = useStudio();
  const remote = useCollectionRemote(home);
  if (!home) return <NeedServer title="Gallery" />;
  if (remote.data === null && !remote.error)
    return (
      <>
        <PageHeader title="Gallery" />
        <p className="muted">Loading…</p>
      </>
    );
  if (!remote.data)
    return (
      <>
        <PageHeader title="Gallery" description="Every image you keep, with how it was made." />
        <ErrorNote error={remote.error} />
        <Callout>
          The gallery lives on your storage. <a href={href({ page: 'storage' })}>Add an S3 bucket on Storage</a> first.
        </Callout>
      </>
    );
  return <GalleryOn server={home} remote={remote.data} gpuServers={gpuServers} />;
}

function GalleryOn({ server, remote, gpuServers }: { server: Server; remote: Remote; gpuServers: Server[] }) {
  const rid = remote.id;
  const [filter, setFilter] = useState('');
  const items = useLoad(server, s => listGallery(s, rid, filter || undefined), [rid, filter]);
  const loras = useLoad(server, s => listLoras(s, rid), [rid]);
  const names = useMemo(() => Object.fromEntries((loras.data ?? []).map(l => [l.id, l.name])), [loras.data]);
  const [view, setView] = useState<GalleryItem | null>(null);
  const [picking, setPicking] = useState(false);
  const [picked, setPicked] = useState<string[]>([]);
  const [target, setTarget] = useState('');
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [uploadFiles, setUploadFiles] = useState<File[] | null>(null);
  const [fromGenerate, setFromGenerate] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  const list = items.data ?? [];
  const src = (it: GalleryItem) => imgSrc(server, rid, it);
  const thumb = (it: GalleryItem) => thumbSrc(server, rid, it);
  // exact duplicates already in the gallery (same sha256; keeps the copy with most LoRA links / oldest)
  const dupIds = useMemo(() => {
    const groups = new Map<string, GalleryItem[]>();
    for (const it of list) {
      if (!it.sha256) continue;
      const g = groups.get(it.sha256) ?? [];
      g.push(it);
      groups.set(it.sha256, g);
    }
    const extra: string[] = [];
    for (const g of groups.values()) {
      if (g.length < 2) continue;
      const sorted = [...g].sort((a, b) => b.lora_ids.length - a.lora_ids.length || a.created_at.localeCompare(b.created_at));
      for (const x of sorted.slice(1)) extra.push(x.id);
    }
    return extra;
  }, [list]);

  const openUpload = (files: File[]) => {
    const valid = files.filter(isGalleryMedia);
    if (valid.length) setUploadFiles(valid);
  };

  const addToLora = async () => {
    const lora = target || loras.data?.[0]?.id;
    const ids = picked.filter(id => list.some(x => x.id === id));
    if (!lora || !ids.length) return;
    setBusy('add');
    setError(null);
    try {
      await addSamples(server, rid, lora, ids);
      setPicking(false);
      setPicked([]);
      items.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  };

  const removeFromFilterLora = async () => {
    const ids = picked.filter(id => list.some(x => x.id === id));
    if (!filter || !ids.length) return;
    setBusy('unlink');
    setError(null);
    try {
      for (const id of ids) await removeSample(server, rid, filter, id);
      setPicking(false);
      setPicked([]);
      items.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  };

  const remove = async () => {
    const ids = picked.filter(id => list.some(x => x.id === id));
    if (!ids.length || !confirm(`Delete ${ids.length} image${ids.length === 1 ? '' : 's'} from the gallery and from the LoRAs showing them? This cannot be undone.`)) return;
    setBusy('delete');
    setError(null);
    try {
      for (const id of ids) await deleteImage(server, rid, id);
      setPicking(false);
      setPicked([]);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
      items.reload();
    }
  };

  return (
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
      <PageHeader
        title="Gallery"
        description={`Every image you keep on ${remote.name}, with how it was made. Drop or upload ComfyUI / A1111 images to keep their prompts and parameters automatically.`}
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
            <button className="btn" onClick={() => setFromGenerate(true)}>
              <WandSparkles /> From Generate
            </button>
            <button className="btn" onClick={() => file.current?.click()}>
              <Upload /> Upload images
            </button>
            {list.length > 0 && (
              <button
                className={`btn${picking ? ' btn-primary' : ''}`}
                onClick={() => {
                  setPicking(!picking);
                  setPicked([]);
                }}
              >
                {picking ? 'Done' : 'Select'}
              </button>
            )}
          </>
        }
      />
      <div className="gal-toolbar">
        <label className="field-inline">
          <span>Show</span>
          <Select
            value={filter}
            onChange={e => {
              setFilter(e.target.value);
              setPicked([]);
            }}
            aria-label="Show"
          >
            <option value="">All images</option>
            {(loras.data ?? []).map(l => (
              <option key={l.id} value={l.id}>
                Samples of {l.name}
              </option>
            ))}
          </Select>
        </label>
        <span className="muted num">{items.data ? `${list.length} image${list.length === 1 ? '' : 's'}` : ''}</span>
        {dupIds.length > 0 && (
          <button
            type="button"
            className="badge tone-warn"
            style={{ cursor: 'pointer', border: 0 }}
            onClick={() => {
              setPicking(true);
              setPicked(dupIds);
            }}
            title="Select extra duplicate copies so you can delete them"
          >
            {dupIds.length} duplicate{dupIds.length === 1 ? '' : 's'} · Select extras
          </button>
        )}
      </div>
      <ErrorNote error={error || items.error} />
      {picking && (
        <div className="gal-bar">
          <span className="num">{picked.length ? `${picked.length} ticked` : 'Tick images'}</span>
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => setPicked(picked.length === list.length ? [] : list.map(i => i.id))}>
            {picked.length === list.length ? 'Untick all' : 'Tick all'}
          </button>
          <span className="gal-bar-spacer" />
          {(loras.data?.length ?? 0) > 0 ? (
            <>
              <Select value={target || loras.data![0].id} onChange={e => setTarget(e.target.value)} aria-label="LoRA">
                {loras.data!.map(l => (
                  <option key={l.id} value={l.id}>
                    {l.name}
                  </option>
                ))}
              </Select>
              <button type="button" className="btn btn-sm btn-primary" disabled={!picked.length || !!busy} onClick={addToLora}>
                {busy === 'add' ? 'Adding…' : 'Add as samples'}
              </button>
            </>
          ) : (
            <a className="btn btn-sm" href={href({ page: 'loras' })}>
              Add a LoRA first
            </a>
          )}
          {filter && (
            <button
              type="button"
              className="btn btn-sm"
              disabled={!picked.length || !!busy}
              title={`Take off ${names[filter] ?? 'this LoRA'}; images stay in the gallery`}
              onClick={removeFromFilterLora}
            >
              <X /> {busy === 'unlink' ? 'Removing…' : `Remove from ${names[filter] ?? 'LoRA'}`}
            </button>
          )}
          <button type="button" className="btn btn-sm btn-danger" disabled={!picked.length || !!busy} onClick={remove}>
            <Trash2 /> {busy === 'delete' ? 'Deleting…' : 'Delete'}
          </button>
        </div>
      )}
      {items.data && !list.length ? (
        <Empty icon={<Images />}>{filter ? 'No samples on this LoRA yet.' : 'No images yet. Back up results from Generate, add a run’s samples to a LoRA, or upload some.'}</Empty>
      ) : (
        <ImageGrid
          items={list}
          src={thumb}
          picking={picking}
          picked={picked}
          onToggle={id => setPicked(p => (p.includes(id) ? p.filter(x => x !== id) : [...p, id]))}
          onOpen={setView}
          badge={it => (it.lora_ids.length ? `${it.lora_ids.length} LoRA${it.lora_ids.length === 1 ? '' : 's'}` : null)}
        />
      )}
      {view && (
        <GalleryViewer
          items={list}
          current={view}
          onPick={setView}
          onClose={() => setView(null)}
          src={src}
          thumb={thumb}
          loraNames={names}
          actions={it => (
            <>
              <PromptEdit
                key={it.id}
                item={it}
                onSave={async patch => {
                  const n = await updateImage(server, rid, it.id, patch);
                  items.reload();
                  setView(n);
                }}
              />
              {(loras.data?.length ?? 0) > 0 && (
                <LoraSampleControl
                  key={`lora-${it.id}`}
                  item={it}
                  loras={loras.data!}
                  onAdd={async loraId => {
                    await addSamples(server, rid, loraId, [it.id]);
                    items.reload();
                    setView(cur => (cur && cur.id === it.id && !cur.lora_ids.includes(loraId) ? { ...cur, lora_ids: [...cur.lora_ids, loraId] } : cur));
                  }}
                  onRemove={async loraId => {
                    await removeSample(server, rid, loraId, it.id);
                    items.reload();
                    setView(cur => (cur && cur.id === it.id ? { ...cur, lora_ids: cur.lora_ids.filter(x => x !== loraId) } : cur));
                  }}
                />
              )}
            </>
          )}
        />
      )}
      {fromGenerate && (
        <GeneratePickDialog
          home={server}
          remoteId={rid}
          gpuServers={gpuServers}
          loras={loras.data ?? []}
          defaultLoraId={filter}
          onDone={() => {
            items.reload();
            loras.reload();
          }}
          onClose={() => setFromGenerate(false)}
        />
      )}
      {uploadFiles && (
        <GalleryUploadDialog
          server={server}
          remoteId={rid}
          initialFiles={uploadFiles}
          loras={loras.data ?? []}
          existing={list}
          defaultLoraId={filter}
          onDone={items.reload}
          onClose={() => setUploadFiles(null)}
        />
      )}
    </div>
  );
}

/** Link or unlink a gallery image as a sample of collection LoRAs right inside the viewer. */
function LoraSampleControl({
  item,
  loras,
  onAdd,
  onRemove,
}: {
  item: GalleryItem;
  loras: CollectionLora[];
  onAdd(loraId: string): Promise<void>;
  onRemove(loraId: string): Promise<void>;
}) {
  const available = loras.filter(l => !item.lora_ids.includes(l.id));
  const [pick, setPick] = useState(available[0]?.id ?? '');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const selected = available.some(l => l.id === pick) ? pick : (available[0]?.id ?? '');
  const byId = useMemo(() => Object.fromEntries(loras.map(l => [l.id, l.name])), [loras]);

  const run = async (fn: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ width: '100%', display: 'flex', flexDirection: 'column', gap: 6, marginTop: 4 }}>
      {item.lora_ids.length > 0 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {item.lora_ids.map(lid => (
            <button
              key={lid}
              type="button"
              className="btn btn-sm"
              disabled={busy}
              title={`Remove from ${byId[lid] ?? lid} samples (stays in gallery)`}
              onClick={() => run(() => onRemove(lid))}
            >
              {byId[lid] ?? lid} <X size={12} />
            </button>
          ))}
        </div>
      )}
      {available.length > 0 && (
        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
          <Select value={selected} disabled={busy} onChange={e => setPick(e.target.value)} aria-label="Add as sample of LoRA">
            {available.map(l => (
              <option key={l.id} value={l.id}>
                {l.name}
              </option>
            ))}
          </Select>
          <button type="button" className="btn btn-sm" disabled={!selected || busy} onClick={() => selected && run(() => onAdd(selected))}>
            <Plus size={12} /> Sample
          </button>
        </div>
      )}
      <ErrorNote error={error} />
    </div>
  );
}

/** Edit an image's prompt and generation parameters. */
export function PromptEdit({ item, onSave }: { item: GalleryItem; onSave(patch: GalleryItemPatch): Promise<void> }) {
  const [open, setOpen] = useState(false);
  const [prompt, setPrompt] = useState(item.prompt);
  const [negative, setNegative] = useState(item.negative ?? '');
  const [model, setModel] = useState(item.model ?? '');
  const [seed, setSeed] = useState(item.seed !== undefined ? String(item.seed) : '');
  const [steps, setSteps] = useState(item.steps ? String(item.steps) : '');
  const [guidance, setGuidance] = useState(item.guidance !== undefined ? String(item.guidance) : '');
  const [loras, setLoras] = useState<UsedLora[]>(() => (item.loras ?? []).map(l => ({ ...l })));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  if (!open)
    return (
      <button type="button" className="btn btn-sm" onClick={() => setOpen(true)}>
        {item.prompt || item.model || item.seed !== undefined ? 'Edit details' : 'Add prompt & params'}
      </button>
    );
  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      const seedN = seed.trim() !== '' && Number.isFinite(Number(seed)) ? Math.round(Number(seed)) : undefined;
      const stepsN = steps.trim() !== '' && Number.isFinite(Number(steps)) ? Math.max(0, Math.round(Number(steps))) : 0;
      const guidN = guidance.trim() !== '' && Number.isFinite(Number(guidance)) ? Number(guidance) : undefined;
      const cleanLoras = loras.map(l => ({ ...l, name: l.name.trim(), strength: Number.isFinite(l.strength) ? l.strength : 1 })).filter(l => l.name);
      await onSave({
        prompt,
        negative,
        model: model.trim(),
        seed: seedN,
        clear_seed: seedN === undefined,
        steps: stepsN,
        guidance: guidN,
        clear_guidance: guidN === undefined,
        loras: cleanLoras,
      });
      setOpen(false);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="gv-edit">
      <textarea rows={3} value={prompt} onChange={e => setPrompt(e.target.value)} placeholder="Prompt" aria-label="Prompt" autoFocus />
      <input value={negative} onChange={e => setNegative(e.target.value)} placeholder="Negative prompt (optional)" aria-label="Negative prompt" />
      <input value={model} onChange={e => setModel(e.target.value)} placeholder="Base model (optional)" aria-label="Base model" />
      <div className="gv-edit-row">
        <input value={seed} inputMode="numeric" onChange={e => setSeed(e.target.value)} placeholder="Seed" aria-label="Seed" />
        <input value={steps} inputMode="numeric" onChange={e => setSteps(e.target.value)} placeholder="Steps" aria-label="Steps" />
        <input value={guidance} inputMode="decimal" onChange={e => setGuidance(e.target.value)} placeholder="CFG" aria-label="Guidance" />
      </div>
      <div className="gu-loras">
        {loras.map((l, i) => (
          <div key={i} className="gu-lora-row">
            <input value={l.name} placeholder="LoRA name" onChange={e => setLoras(ls => ls.map((r, j) => (j === i ? { ...r, name: e.target.value } : r)))} />
            <NumberInput
              step={0.05}
              fallback={1}
              value={l.strength}
              className="gu-lora-str"
              aria-label="Strength"
              onValue={n => setLoras(ls => ls.map((r, j) => (j === i ? { ...r, strength: n } : r)))}
            />
            <button type="button" className="btn btn-sm btn-ghost btn-icon" aria-label="Remove LoRA" onClick={() => setLoras(ls => ls.filter((_, j) => j !== i))}>
              <X size={14} />
            </button>
          </div>
        ))}
        <button type="button" className="btn btn-sm btn-ghost" onClick={() => setLoras(ls => [...ls, { name: '', strength: 1 }])}>
          <Plus size={14} /> Add LoRA
        </button>
      </div>
      <ErrorNote error={error} />
      <div className="gv-actions">
        <button type="button" className="btn btn-sm btn-primary" disabled={busy} onClick={save}>
          {busy ? 'Saving…' : 'Save'}
        </button>
        <button type="button" className="btn btn-sm" onClick={() => setOpen(false)}>
          Cancel
        </button>
      </div>
    </div>
  );
}
