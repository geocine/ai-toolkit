import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError, get, mediaUrl, type DatasetDetail, type Server } from '../lib/api';
import { checkPhotos, fixPhotos, photoSettings } from '../lib/photos';
import type { PhotoKind, PhotoFix, PhotoFixOp, PhotoPick, PhotoReview, PhotoSettingsPatch } from '../lib/photoTypes';
import { CompareDialog } from './CompareDialog';
import { FaceCheck } from './FaceCheck';
import { DecidePairs, PhotoGrid, PhotoSummary, PhotoThumb, partnerOf, suggested, type GridPhoto, type PhotoAction, type PhotoFilter } from './PhotoGrid';
import { FaceCropOffer, Readiness } from './Readiness';
import { Select } from './Select';
import { Callout, ErrorNote, useLoad } from './ui';

export const joinServerPath = (folder: string, rel: string) => {
  const sep = folder.includes('\\') && !folder.includes('/') ? '\\' : '/';
  return folder.replace(/[\\/]+$/, '') + sep + rel.replace(/\//g, sep);
};

/**
 * The photos already on the server (after upload, or a reused dataset):
 * the server's review, polled while photos are still being analysed. Every
 * change here is real: leaving out moves a photo into .set_aside/ (restore
 * puts it back), and decisions are stored with the dataset. The originals a
 * convert or a turn upright kept are listed apart: they are backups, which
 * Restore all leaves, and putting one back replaces the photo made from it.
 */
const kindLabels: Record<PhotoKind, string> = { person: 'A person', style: 'A style', object: 'An object or a product' };

/**
 * kindPicker: show "What it teaches" beside the tally, for a dataset judged on
 * its own (the Datasets page); New run's subject step sets the kind instead.
 */
export function DatasetPhotos({
  server,
  name,
  resolution,
  kindPicker,
  onReview,
  onChange,
  show,
  onCrop,
}: {
  server: Server;
  name: string;
  resolution?: number[];
  kindPicker?: boolean;
  /** Each review as it lands (the Datasets page's next step reads it). */
  onReview?: (r: PhotoReview) => void;
  /** Called whenever a fix changes files on disk (leave out, restore, convert, crops), so the parent reloads counts. */
  onChange?: () => void;
  /** A filter asked for from outside: applied, then the grid is scrolled to. */
  show?: { filter: PhotoFilter; at: number };
  /** Crop one photo (the gallery's Crop): the page opens its crop editor on it. */
  onCrop?: (file: string) => void;
}) {
  const resKey = (resolution ?? []).join(',');
  const detail = useLoad(server, s => get<DatasetDetail>(s, `/v1/datasets/${encodeURIComponent(name)}?limit=1`), [name]);
  const [review, setReview] = useState<PhotoReview | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [filter, setFilter] = useState<PhotoFilter>(null);
  const [pick, setPick] = useState<PhotoPick | null>(null);
  const [undo, setUndo] = useState<string[] | null>(null); // .set_aside/ paths the last bulk action made
  const [restoreNote, setRestoreNote] = useState<string | null>(null);
  const [fixRev, setFixRev] = useState(0);
  const [compare, setCompare] = useState<[string, string] | null>(null);
  const seq = useRef(0);
  useEffect(() => {
    if (review) onReview?.(review);
  }, [review]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!show) return;
    setFilter(show.filter);
    requestAnimationFrame(() => document.querySelector('.photo-grid')?.scrollIntoView({ behavior: 'smooth', block: 'start' }));
  }, [show?.at]); // eslint-disable-line react-hooks/exhaustive-deps

  // only the newest answer lands (a poll must not undo a fix)
  const load = useCallback(
    async (wait?: number) => {
      const n = ++seq.current;
      try {
        const r = await checkPhotos(server, name, { resolution: resolution, wait_ms: wait });
        if (n === seq.current) {
          setReview(r);
          setError(null);
        }
      } catch (e) {
        if (n === seq.current) setError(e);
      }
    },
    [server, name, resKey], // eslint-disable-line react-hooks/exhaustive-deps
  );
  useEffect(() => {
    setPick(null);
    load(3000);
  }, [load]);
  // photos still being analysed: ask again every 2 s
  useEffect(() => {
    if (!review || review.pending === 0) return;
    const t = setTimeout(() => load(0), 2000);
    return () => clearTimeout(t);
  }, [review, load]);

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
  const fix = async (ops: PhotoFixOp[]): Promise<PhotoFix> => {
    const r = await fixPhotos(server, name, { ops, apply: true, resolution: resolution });
    ++seq.current;
    setReview(r.review);
    setPick(null);
    setFixRev(n => n + 1);
    onChange?.();
    return r;
  };
  const asideOf = (r: PhotoFix) => r.changes.filter(c => c.op === 'set_aside' && c.to).map(c => c.to!);
  const settings = async (patch: PhotoSettingsPatch) => {
    const r = await photoSettings(server, name, resolution?.length ? { ...patch, resolution } : patch);
    ++seq.current;
    setReview(r);
    setPick(null);
  };

  if (!review) {
    return (
      <>
        {!error && <p className="quiet-note photo-note">Checking the photos on the server…</p>}
        {error instanceof ApiError && error.status === 404 ? null : <ErrorNote error={error} />}
      </>
    );
  }

  const path = detail.data?.path ?? '';
  const src = (rel: string, thumb: boolean, ver?: string | number) => (path ? mediaUrl(server, joinServerPath(path, rel), thumb, ver) : '');
  const rank = new Map(pick?.kept.map((f, i) => [f, i + 1]) ?? []);
  const why = new Map(pick?.left_out.map(l => [l.file, l.reason]) ?? []);
  const photos: GridPhoto[] = review.items.map(it => {
    const ver = it.sha256 ? it.sha256.slice(0, 12) : it.bytes || undefined;
    return {
      key: it.file,
      file: it.file,
      src: src(it.file, true, ver),
      full: src(it.file, false, ver),
      item: it,
      leftOut: false,
      rank: rank.get(it.file),
      reason: why.get(it.file),
      stored: true,
    };
  });
  // a photo left out from the compare dialog is in .set_aside/ now
  const photoFor = (file: string): GridPhoto | undefined => {
    const p = photos.find(x => x.file === file);
    if (p) return p;
    const s = review.set_aside.find(x => x.from === file);
    return s && { key: s.file, file, src: src(s.file, true), full: src(s.file, false), leftOut: true, stored: true };
  };
  const restore = (file: string) => {
    const s = review.set_aside.find(x => x.from === file || x.file === file);
    return run(async () => {
      const r = await fix([{ op: 'restore', files: [s?.file ?? file] }]);
      const restored = r.changes.filter(c => c.op === 'restore');
      if (restored.length === 1) {
        const c = restored[0];
        const orig = s?.from ?? c.file.replace(/^\.set_aside\//, '');
        setRestoreNote(c.to && c.to !== orig ? `Restored ${orig} as ${c.to} (${orig} was already taken).` : `Restored ${c.to ?? orig}.`);
      } else if (restored.length > 1) {
        setRestoreNote(`Restored ${restored.length} photos.`);
      }
      if (filter) setFilter(null);
    });
  };
  const leaveOut = (files: string[]) =>
    run(async () => {
      await fix([{ op: 'set_aside', files }]);
      setUndo(null);
      setRestoreNote(null);
    });
  const onAction = (a: PhotoAction, file: string) => {
    if (a === 'leave_out') leaveOut([file]);
    else if (a === 'restore') restore(file);
    else if (a === 'keep' || a === 'intended') run(() => settings({ decisions: { [file]: a } }));
    else if (a === 'unkeep' || a === 'unintend') run(() => settings({ decisions: { [file]: null } }));
    else if (a === 'reference') run(() => settings({ reference: file }));
    else if (a === 'unreference') run(() => settings({ reference: null }));
    else if (a === 'crop') onCrop?.(file);
    else if (a === 'compare') {
      const other = partnerOf(
        review.items.find(i => i.file === file),
        review.groups,
      );
      if (other) setCompare([file, other]);
    }
  };
  const bulk = (ops: PhotoFixOp[]) =>
    run(async () => {
      const r = await fix(ops);
      const moved = asideOf(r);
      setUndo(moved.length ? moved : null);
    });
  const onSuggested = () => {
    const s = suggested(photos);
    if (s.flags.length) bulk([{ op: 'set_aside_flagged', flags: s.flags }]);
  };
  const onPick = (n: number) =>
    run(async () => {
      const r = await checkPhotos(server, name, { resolution: resolution, pick: n, wait_ms: 0 });
      ++seq.current;
      setReview(r);
      setPick(r.pick ?? null);
    });
  const keepPick = () => pick && bulk([{ op: 'keep_best', n: pick.n }]);
  const onUndo = () =>
    undo &&
    run(async () => {
      await fix([{ op: 'restore', files: undo }]);
      setUndo(null);
    });

  const person = review.kind === 'person';
  const originals = review.originals ?? []; // an older server lists them under set_aside
  const a = compare && photoFor(compare[0]);
  const b = compare && photoFor(compare[1]);
  return (
    <>
      <div className="tally">
        {kindPicker && (
          <label className="tally-kind">
            <span className="muted">Teaches</span>
            <Select value={review.kind} disabled={busy} onChange={e => run(() => settings({ kind: e.target.value as PhotoKind }))} aria-label="What the dataset teaches">
              {(Object.keys(kindLabels) as PhotoKind[]).map(k => (
                <option key={k} value={k}>
                  {kindLabels[k]}
                </option>
              ))}
            </Select>
          </label>
        )}
        <p>
          <strong className="num">{review.total}</strong> photos on the server
          {review.pending > 0 && <span className="muted num"> · {review.pending} still being checked</span>}
          {review.flagged > 0 && (
            <>
              {' · '}
              <button type="button" className="link" onClick={() => setFilter(f => (f === 'flagged' ? null : 'flagged'))}>
                {review.flagged} to look at
              </button>
            </>
          )}
        </p>
      </div>
      <FaceCheck server={server} dataset={name} review={review} onChange={() => load(0)} />
      <PhotoSummary
        review={review}
        photos={photos}
        filter={filter}
        setFilter={setFilter}
        onSuggested={onSuggested}
        onPick={onPick}
        undo={undo ? onUndo : undefined}
        busy={busy}
        pick={pick}
        onKeepPick={keepPick}
        onCancelPick={() => setPick(null)}
      />
      <p className="quiet-note photo-note">Sunglasses, group photos, outfits and places are checked after captions or the face check.</p>
      <Readiness review={review} onOp={op => (op.op === 'keep_best' ? onPick(op.n ?? 25) : bulk([op]))} busy={busy} />
      {person && (
        <FaceCropOffer
          review={review}
          onPreview={() => fixPhotos(server, name, { ops: [{ op: 'face_crops' }], resolution: resolution })}
          onApply={async () => {
            await fix([{ op: 'face_crops' }]);
          }}
          onRemove={async () => {
            await fix([{ op: 'remove_face_crops' }]);
          }}
        />
      )}
      <ErrorNote error={error} />
      {restoreNote && <Callout kind="ok">{restoreNote}</Callout>}
      {photos.length > 0 && (
        <PhotoGrid photos={photos} filter={filter} onToggle={f => leaveOut([f])} onAction={onAction} person={person} busy={busy} error={error} groups={review.groups} picking={!!pick} canCrop={!!onCrop} />
      )}
      <DecidePairs review={review} photos={photos} onToggle={f => leaveOut([f])} onCompare={(x, y) => setCompare([x, y])} busy={busy} />
      {review.set_aside.length > 0 && (
        <details className="photo-aside">
          <summary>Left out ({review.set_aside.length})</summary>
          <p className="quiet-note">In the dataset's .set_aside folder: the trainer and the captioner skip it, and nothing is deleted.</p>
          <ul className="photo-aside-list">
            {review.set_aside.map(s => (
              <li key={s.file}>
                <PhotoThumb photo={{ key: `${s.file}:${fixRev}`, file: s.from, src: src(s.file, true, fixRev), leftOut: true, stored: true }} />
                <span className="mono photo-aside-name" title={s.file}>
                  {s.from}
                </span>
                <button type="button" className="btn btn-sm" disabled={busy} onClick={() => restore(s.file)}>
                  Restore
                </button>
              </li>
            ))}
          </ul>
          {review.set_aside.length > 1 && (
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              disabled={busy}
              onClick={() =>
                run(async () => {
                  const r = await fix([{ op: 'restore', all: true }]);
                  const n = r.changes.filter(c => c.op === 'restore').length;
                  const renamed = r.changes.filter(c => c.op === 'restore' && c.to && c.to !== c.file.replace(/^\.set_aside\//, '')).length;
                  setRestoreNote(`Restored ${n} photo${n === 1 ? '' : 's'}${renamed ? ` (${renamed} renamed to avoid overwriting existing files)` : ''}.`);
                  if (filter) setFilter(null);
                })
              }
            >
              Restore all
            </button>
          )}
        </details>
      )}
      {originals.length > 0 && (
        <details className="photo-aside">
          <summary>Originals kept ({originals.length})</summary>
          <p className="quiet-note">
            The files a convert or a turn upright replaced, kept in the .set_aside folder as a backup. They are not left out, so Restore all leaves them. Put back swaps one in for the photo made from
            it.
          </p>
          <ul className="photo-aside-list">
            {originals.map(o => (
              <li key={o.file}>
                <PhotoThumb photo={{ key: `${o.file}:${fixRev}`, file: o.from, src: src(o.file, true, fixRev), leftOut: true, stored: true }} />
                <span className="photo-aside-name" title={o.file}>
                  <span className="mono">{o.from}</span>
                  <span className="muted"> · original of {o.of}</span>
                </span>
                <button type="button" className="btn btn-sm" disabled={busy} onClick={() => restore(o.file)}>
                  Put back
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}
      {a && b && <CompareDialog a={a} b={b} onClose={() => setCompare(null)} onLeaveOut={f => leaveOut([f])} onKeep={restore} />}
    </>
  );
}
