import { useMemo, useState } from 'react';
import { mediaUrl, type Server } from '../lib/api';
import type { CollectionLora, GalleryItem } from '../lib/collection';
import { href } from '../lib/route';
import { generateResults, generateResultUrl, keepResult, markBacked, type GenerateResult } from '../pages/Generate';
import { Dialog } from './Dialog';
import { ImageGrid } from './ImageGrid';
import { Select } from './Select';
import { Callout, ErrorNote } from './ui';

/**
 * Pick images/videos made in Generate on any connected GPU server and import
 * them directly into the Gallery (and optionally as samples of a LoRA).
 */
export function GeneratePickDialog({
  home,
  remoteId,
  gpuServers,
  loras,
  fixedLora,
  defaultLoraId,
  onDone,
  onClose,
}: {
  home: Server;
  remoteId: string;
  gpuServers: Server[];
  loras?: CollectionLora[];
  fixedLora?: CollectionLora;
  defaultLoraId?: string;
  onDone(): void;
  onClose(): void;
}) {
  const mediaOf = (s: Server) => generateResults(s).filter(r => r.kind === 'image' || r.kind === 'video');
  const withResults = gpuServers.filter(s => mediaOf(s).length > 0);
  const [sid, setSid] = useState(withResults[0]?.id ?? gpuServers[0]?.id ?? '');
  const gpu = gpuServers.find(s => s.id === sid);
  const results = useMemo(() => (gpu ? mediaOf(gpu) : []), [gpu]); // eslint-disable-line react-hooks/exhaustive-deps
  const byPath = useMemo(() => new Map<string, GenerateResult>(results.map(r => [r.path, r])), [results]);
  const items = useMemo(
    () =>
      results.map(
        r =>
          ({
            id: r.path,
            kind: r.kind,
            prompt: r.prompt,
            width: r.width,
            height: r.height,
          }) as unknown as GalleryItem,
      ),
    [results],
  );
  const [picked, setPicked] = useState<string[]>([]);
  const [loraId, setLoraId] = useState(fixedLora?.id ?? defaultLoraId ?? '');
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState<unknown>(null);

  const unkept = useMemo(() => results.filter(r => !r.backed).map(r => r.path), [results]);
  const targetLora = fixedLora?.id ?? (loraId || undefined);
  const busy = progress !== null;

  const importPicked = async () => {
    if (!gpu || !picked.length) return;
    const chosen = results.filter(r => picked.includes(r.path));
    setError(null);
    setProgress({ done: 0, total: chosen.length });
    const done: string[] = [];
    try {
      for (let i = 0; i < chosen.length; i++) {
        setProgress({ done: i, total: chosen.length });
        await keepResult(home, remoteId, gpu, chosen[i], targetLora);
        done.push(chosen[i].path);
      }
      markBacked(gpu, done);
      onDone();
      onClose();
    } catch (e) {
      if (done.length) {
        markBacked(gpu, done);
        onDone();
      }
      setError(e);
    } finally {
      setProgress(null);
    }
  };

  return (
    <Dialog
      title={fixedLora ? `Add samples to ${fixedLora.name} from Generate` : 'Import from Generate'}
      description={
        fixedLora
          ? `Tick generations to keep in the gallery and show as samples of ${fixedLora.name}, with their prompts, seeds and settings.`
          : 'Tick generations to keep in the gallery with their prompts, seeds and settings, and optionally attach them as samples of a LoRA.'
      }
      xl
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button className="btn btn-primary" disabled={!picked.length || busy || !gpu} onClick={importPicked}>
            {progress ? `Importing ${progress.done + 1} / ${progress.total}…` : `Import${picked.length ? ` ${picked.length}` : ''}`}
          </button>
        </>
      }
    >
      <div className="two-col" style={{ marginBottom: 12 }}>
        {gpuServers.length > 1 && (
          <label className="field">
            <span>GPU server</span>
            <Select
              value={sid}
              disabled={busy}
              onChange={e => {
                setSid(e.target.value);
                setPicked([]);
              }}
            >
              {gpuServers.map(s => (
                <option key={s.id} value={s.id}>
                  {s.name} ({mediaOf(s).length})
                </option>
              ))}
            </Select>
          </label>
        )}
        {!fixedLora && (loras?.length ?? 0) > 0 && (
          <label className="field">
            <span>Also add as samples of</span>
            <Select value={loraId} disabled={busy} onChange={e => setLoraId(e.target.value)}>
              <option value="">Just the gallery</option>
              {loras!.map(l => (
                <option key={l.id} value={l.id}>
                  {l.name}
                </option>
              ))}
            </Select>
          </label>
        )}
      </div>

      {results.length > 0 && (
        <div className="gal-bar" style={{ marginBottom: 12 }}>
          <span className="num">{picked.length ? `${picked.length} ticked` : `${results.length} generation${results.length === 1 ? '' : 's'}`}</span>
          <span className="gal-bar-spacer" />
          {unkept.length > 0 && unkept.length < results.length && (
            <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => setPicked(unkept)}>
              Tick new ({unkept.length})
            </button>
          )}
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            disabled={busy}
            onClick={() => setPicked(picked.length === results.length ? [] : results.map(r => r.path))}
          >
            {picked.length === results.length ? 'Untick all' : 'Tick all'}
          </button>
        </div>
      )}

      <ErrorNote error={error} />

      {!gpu ? (
        <Callout>No GPU server is online. Generate runs on one.</Callout>
      ) : !items.length ? (
        <Callout>
          No Generate results on {gpu.name} yet. Make some in <a href={href({ page: 'generate' })}>Generate</a>.
        </Callout>
      ) : (
        <ImageGrid
          items={items}
          src={it => {
            const r = byPath.get(it.id)!;
            return r.kind === 'image' ? mediaUrl(gpu, r.path, true) : generateResultUrl(gpu, r);
          }}
          badge={it => (byPath.get(it.id)?.backed ? 'kept' : null)}
          picking
          picked={picked}
          onToggle={id => !busy && setPicked(p => (p.includes(id) ? p.filter(x => x !== id) : [...p, id]))}
        />
      )}
    </Dialog>
  );
}
