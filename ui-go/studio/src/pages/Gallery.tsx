// Gallery: every image kept on the studio's storage with how it was made:
// Generate results (Back up), run samples and uploads. Tick some to make them
// samples of a LoRA in the collection, or to delete them.
import { Images, Trash2, Upload } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { GalleryViewer } from '../components/GalleryViewer';
import { ImageGrid } from '../components/ImageGrid';
import { Select } from '../components/Select';
import { Callout, Empty, ErrorNote, NeedServer, PageHeader, useLoad } from '../components/ui';
import type { Remote, Server } from '../lib/api';
import { addImage, addSamples, deleteImage, imgSrc, listGallery, listLoras, updateImage, useCollectionRemote, type GalleryItem } from '../lib/collection';
import { useStudio } from '../lib/context';
import { href } from '../lib/route';

export function Gallery() {
  const { home } = useStudio();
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
  return <GalleryOn server={home} remote={remote.data} />;
}

function GalleryOn({ server, remote }: { server: Server; remote: Remote }) {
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
  const [uploading, setUploading] = useState<{ done: number; total: number } | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const list = items.data ?? [];
  const src = (it: GalleryItem) => imgSrc(server, rid, it);

  const upload = async (files: File[]) => {
    setError(null);
    setUploading({ done: 0, total: files.length });
    try {
      for (let i = 0; i < files.length; i++) {
        await addImage(server, rid, files[i], files[i].name, { from: 'upload', prompt: '' }, filter || undefined);
        setUploading({ done: i + 1, total: files.length });
      }
    } catch (e) {
      setError(e);
    } finally {
      setUploading(null);
      items.reload();
    }
  };

  const addToLora = async () => {
    const lora = target || loras.data?.[0]?.id;
    if (!lora || !picked.length) return;
    setBusy('add');
    setError(null);
    try {
      await addSamples(server, rid, lora, picked);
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
    if (!picked.length || !confirm(`Delete ${picked.length} image${picked.length === 1 ? '' : 's'} from the gallery and from the LoRAs showing them? This cannot be undone.`)) return;
    setBusy('delete');
    setError(null);
    try {
      for (const id of picked) await deleteImage(server, rid, id);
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
    <>
      <PageHeader
        title="Gallery"
        description={`Every image you keep on ${remote.name}, with how it was made. Tick images to make them a LoRA's samples.`}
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
                if (fs.length) upload(fs);
              }}
            />
            <button className="btn" disabled={!!uploading} onClick={() => file.current?.click()}>
              <Upload /> {uploading ? `Uploading ${uploading.done} / ${uploading.total}` : 'Upload images'}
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
          <Select value={filter} onChange={e => setFilter(e.target.value)} aria-label="Show">
            <option value="">All images</option>
            {(loras.data ?? []).map(l => (
              <option key={l.id} value={l.id}>
                Samples of {l.name}
              </option>
            ))}
          </Select>
        </label>
        <span className="muted num">{items.data ? `${list.length} image${list.length === 1 ? '' : 's'}` : ''}</span>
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
          src={src}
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
          loraNames={names}
          actions={it => (
            <PromptEdit
              key={it.id}
              item={it}
              onSave={async prompt => {
                const n = await updateImage(server, rid, it.id, { prompt });
                items.reload();
                setView(n);
              }}
            />
          )}
        />
      )}
    </>
  );
}

/** Edit an image's prompt (uploads come without one). */
export function PromptEdit({ item, onSave }: { item: GalleryItem; onSave(prompt: string): Promise<void> }) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState(item.prompt);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  if (!open)
    return (
      <button type="button" className="btn btn-sm" onClick={() => setOpen(true)}>
        {item.prompt ? 'Edit prompt' : 'Add prompt'}
      </button>
    );
  return (
    <div className="gv-edit">
      <textarea rows={4} value={text} onChange={e => setText(e.target.value)} aria-label="Prompt" autoFocus />
      <ErrorNote error={error} />
      <div className="gv-actions">
        <button
          type="button"
          className="btn btn-sm btn-primary"
          disabled={busy}
          onClick={async () => {
            setBusy(true);
            try {
              await onSave(text);
              setOpen(false);
            } catch (e) {
              setError(e);
            } finally {
              setBusy(false);
            }
          }}
        >
          {busy ? 'Saving…' : 'Save'}
        </button>
        <button type="button" className="btn btn-sm" onClick={() => setOpen(false)}>
          Cancel
        </button>
      </div>
    </div>
  );
}
