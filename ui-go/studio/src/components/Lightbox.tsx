import { ChevronLeft, ChevronRight, Info, X, ZoomIn, ZoomOut } from 'lucide-react';
import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent as RPointerEvent } from 'react';
import { createPortal } from 'react-dom';
import type { PhotoGroup } from '../lib/photoTypes';
import { flagLabel, flagWarns, intendable, partnerOf, PhotoThumb, trainerUnreadable, type GridPhoto, type PhotoAction } from './PhotoGrid';

// The photo gallery: one photo as large as the screen allows, a filmstrip of
// the photos the grid shows, and a panel with what the check found and what
// to do about it. ← → step, Z zooms, X leaves out (or puts back), K keeps
// anyway, I shows the panel, Esc closes. Leaving a photo out moves on to the
// next, so a set is reviewed in one pass.

export type LightboxProps = {
  shown: GridPhoto[];
  file: string;
  onFile(file: string | null): void;
  onToggle(file: string): void;
  onAction(a: PhotoAction, file: string): void;
  person?: boolean;
  busy?: boolean;
  groups?: PhotoGroup[];
  canCompare?(file: string): boolean;
};

/** The full-size image: the thumbnail first, the full file over it once loaded; a local photo through its object URL. */
function Big({ photo, zoom, onZoom }: { photo: GridPhoto; zoom: boolean; onZoom(): void }) {
  const [blobUrl, setBlobUrl] = useState('');
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {
    setLoaded(false);
    if (!photo.blob) return setBlobUrl('');
    const u = URL.createObjectURL(photo.blob);
    setBlobUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [photo.key, photo.blob]);
  const full = blobUrl || photo.full || photo.src;
  const thumb = photo.blob ? '' : photo.src;
  return (
    <div className={zoom ? 'lb-img is-zoom' : 'lb-img'}>
      {thumb && !loaded && thumb !== full && <img className="lb-low" src={thumb} alt="" aria-hidden />}
      {full && <img key={full} className={loaded ? 'lb-full is-in' : 'lb-full'} src={full} alt={photo.file} onLoad={() => setLoaded(true)} onClick={onZoom} draggable={false} />}
    </div>
  );
}

export function PhotoLightbox(p: LightboxProps) {
  const { shown, file, onFile, busy } = p;
  const at = Math.max(
    0,
    shown.findIndex(x => x.file === file),
  );
  const photo = shown[at];
  const [zoom, setZoom] = useState(false);
  const [info, setInfo] = useState(() => window.innerWidth > 900);
  const stage = useRef<HTMLDivElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const root = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; sl: number; st: number; moved: boolean } | null>(null);
  const dragged = useRef(false);

  const go = (d: number) => {
    const next = shown[at + d];
    if (next) onFile(next.file);
  };
  const it = photo?.item;
  const leftOut = !!photo?.leftOut;
  const other = it && it.flags.some(f => f === 'duplicate' || f === 'similar' || f === 'burst') ? partnerOf(it, p.groups ?? []) : undefined;
  const partner = other && (!p.canCompare || p.canCompare(other)) ? other : undefined;
  const hasWarn = !!it?.flags.some(f => flagWarns(f) && !trainerUnreadable.includes(f));
  const canIntend = !!it && (it.flags.some(f => intendable.includes(f)) || it.decision === 'intended');

  // a stored photo leaves the list when left out: move on first
  const leaveOut = () => {
    if (!photo || busy) return;
    const next = shown[at + 1] ?? shown[at - 1];
    p.onToggle(photo.file);
    if (photo.stored) onFile(next && next.file !== photo.file ? next.file : null);
  };
  const putBack = () => photo && !busy && p.onToggle(photo.file);
  const act = (a: PhotoAction) => {
    if (!photo || busy) return;
    p.onAction(a, photo.file);
    if (a === 'compare') onFile(null);
  };

  useEffect(() => setZoom(false), [file]);
  // open a zoom on the middle of the photo
  useLayoutEffect(() => {
    const s = stage.current;
    if (!zoom || !s) return;
    const img = s.querySelector<HTMLImageElement>('.lb-full');
    const center = () => {
      s.scrollLeft = (s.scrollWidth - s.clientWidth) / 2;
      s.scrollTop = (s.scrollHeight - s.clientHeight) / 2;
    };
    if (img && !img.complete) img.addEventListener('load', center, { once: true });
    center();
  }, [zoom]);
  useEffect(() => {
    const prev = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    root.current?.focus();
    return () => {
      document.body.style.overflow = prev;
    };
  }, []);
  // keep the current photo in view in the filmstrip
  useLayoutEffect(() => {
    strip.current?.querySelector('.is-current')?.scrollIntoView({ block: 'nearest', inline: 'center', behavior: 'smooth' });
  }, [file]);
  // fetch the neighbours ahead
  useEffect(() => {
    for (const n of [shown[at + 1], shown[at - 1]]) if (n && !n.blob && n.full) new Image().src = n.full;
  }, [at, shown]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if ((e.target as HTMLElement)?.closest?.('input, textarea, select')) return;
      const k = e.key.toLowerCase();
      if (k === 'escape') onFile(null);
      else if (k === 'arrowright') go(1);
      else if (k === 'arrowleft') go(-1);
      else if (k === 'home') shown[0] && onFile(shown[0].file);
      else if (k === 'end') shown.length && onFile(shown[shown.length - 1].file);
      else if (k === 'z') setZoom(z => !z);
      else if (k === 'i') setInfo(v => !v);
      else if (k === 'x' || k === 'delete') leftOut ? putBack() : leaveOut();
      else if (k === 'k' && hasWarn && !leftOut) act(it?.decision === 'keep' ? 'unkeep' : 'keep');
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  // drag pans a zoomed photo; a swipe steps on a touch screen
  const down = (e: RPointerEvent) => {
    const s = stage.current;
    if (!s || e.button !== 0) return;
    drag.current = { x: e.clientX, y: e.clientY, sl: s.scrollLeft, st: s.scrollTop, moved: false };
  };
  const move = (e: RPointerEvent) => {
    const d = drag.current;
    const s = stage.current;
    if (!d || !s) return;
    if (Math.abs(e.clientX - d.x) + Math.abs(e.clientY - d.y) > 6) d.moved = true;
    if (zoom) {
      s.scrollLeft = d.sl - (e.clientX - d.x);
      s.scrollTop = d.st - (e.clientY - d.y);
    }
  };
  const up = (e: RPointerEvent) => {
    const d = drag.current;
    drag.current = null;
    dragged.current = !!d?.moved;
    if (!d || zoom || e.pointerType === 'mouse') return;
    const dx = e.clientX - d.x;
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(e.clientY - d.y)) go(dx < 0 ? 1 : -1);
  };
  const toggleZoom = () => {
    if (dragged.current) return;
    setZoom(z => !z);
  };

  if (!photo) return null;
  const size = it && (it.width ?? 0) > 0 ? `${it.width} × ${it.height}` : '';
  return createPortal(
    <div className="lb" role="dialog" aria-modal="true" aria-label={`Photo ${at + 1} of ${shown.length}: ${photo.file}`} tabIndex={-1} ref={root}>
      <header className="lb-top">
        <p className="lb-title">
          <span className="num lb-count">
            {at + 1} / {shown.length}
          </span>
          <span className="mono lb-file" title={photo.file}>
            {photo.file}
          </span>
          {leftOut && <span className="badge tone-quiet">left out</span>}
          {it?.reference && <span className="badge tone-accent">Them</span>}
        </p>
        <div className="lb-tools">
          <button type="button" className="lb-btn" onClick={() => setZoom(z => !z)} aria-label={zoom ? 'Fit to screen (Z)' : 'Actual size (Z)'} title={zoom ? 'Fit to screen (Z)' : 'Actual size (Z)'}>
            {zoom ? <ZoomOut /> : <ZoomIn />}
          </button>
          <button type="button" className={info ? 'lb-btn is-on' : 'lb-btn'} onClick={() => setInfo(v => !v)} aria-pressed={info} aria-label="Details (I)" title="Details (I)">
            <Info />
          </button>
          <button type="button" className="lb-btn" onClick={() => onFile(null)} aria-label="Close (Esc)" title="Close (Esc)">
            <X />
          </button>
        </div>
      </header>

      <div className={info ? 'lb-main has-info' : 'lb-main'}>
        <div className={zoom ? 'lb-stage is-zoom' : 'lb-stage'} ref={stage} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={() => (drag.current = null)}>
          <Big photo={photo} zoom={zoom} onZoom={toggleZoom} />
        </div>
        <button type="button" className="lb-nav is-prev" onClick={() => go(-1)} disabled={at === 0} aria-label="Previous photo (←)">
          <ChevronLeft />
        </button>
        <button type="button" className="lb-nav is-next" onClick={() => go(1)} disabled={at >= shown.length - 1} aria-label="Next photo (→)">
          <ChevronRight />
        </button>

        {info && (
          <aside className="lb-info" aria-label="About this photo">
            {(size || it?.px) && (
              <p className="lb-meta muted num">
                {size}
                {it?.px ? `${size ? ' · ' : ''}trains at about ${it.px} px` : ''}
              </p>
            )}
            {photo.reason && <p className="lb-note">{photo.reason}</p>}
            {leftOut ? (
              <p className="lb-note muted">Left out: the trainer and the captioner skip it. Nothing is deleted.</p>
            ) : it && it.flags.length > 0 ? (
              <ul className="lb-flags">
                {it.flags.map(f => (
                  <li key={f}>
                    <span className={`badge ${flagWarns(f) ? 'tone-warn' : 'tone-quiet'}`}>{flagLabel(f)}</span>
                    {it.notes[f] && <span>{it.notes[f]}</span>}
                  </li>
                ))}
              </ul>
            ) : it?.pending ? (
              <p className="lb-note muted">Still being checked…</p>
            ) : it ? (
              <p className="lb-note lb-good">Nothing wrong found.</p>
            ) : null}
            {it?.waived && it.waived.length > 0 && <p className="lb-note muted">Kept anyway: {it.waived.map(flagLabel).join(', ')}.</p>}

            <div className="lb-acts">
              {leftOut ? (
                <button type="button" className="btn btn-primary" disabled={busy} onClick={putBack}>
                  Put it back <kbd>X</kbd>
                </button>
              ) : (
                <button type="button" className="btn btn-danger" disabled={busy} onClick={leaveOut}>
                  Leave out <kbd>X</kbd>
                </button>
              )}
              {!leftOut && hasWarn && (
                <button type="button" className="btn" disabled={busy} onClick={() => act(it?.decision === 'keep' ? 'unkeep' : 'keep')}>
                  {it?.decision === 'keep' ? 'Undo keep anyway' : 'Keep anyway'} <kbd>K</kbd>
                </button>
              )}
              {!leftOut && canIntend && (
                <button type="button" className="btn" disabled={busy} onClick={() => act(it?.decision === 'intended' ? 'unintend' : 'intended')}>
                  {it?.decision === 'intended' ? 'Not intended' : 'This is intended'}
                </button>
              )}
              {photo.stored && p.person && !it?.reference && !leftOut && (
                <button type="button" className="btn" disabled={busy} onClick={() => act('reference')}>
                  This is them
                </button>
              )}
              {partner && (
                <button type="button" className="btn" disabled={busy} onClick={() => act('compare')}>
                  Compare with {partner}
                </button>
              )}
            </div>
            <p className="lb-keys muted">
              <kbd>←</kbd> <kbd>→</kbd> step · <kbd>Z</kbd> zoom · <kbd>I</kbd> details · <kbd>Esc</kbd> close
            </p>
          </aside>
        )}
      </div>

      <div className="lb-strip" ref={strip} aria-label="Photos">
        {shown.map((x, i) => (
          <button
            key={x.key}
            type="button"
            className={`lb-thumb${i === at ? ' is-current' : ''}${x.leftOut ? ' is-out' : ''}`}
            onClick={() => onFile(x.file)}
            aria-label={x.file}
            aria-current={i === at}
            title={x.file}
          >
            <PhotoThumb photo={x} />
            {x.item && x.item.flags.length > 0 && <span className={`photo-dot ${x.item.flags.some(flagWarns) ? 'tone-warn' : 'tone-quiet'}`} aria-hidden />}
          </button>
        ))}
      </div>
    </div>,
    document.body,
  );
}
