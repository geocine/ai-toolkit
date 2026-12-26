import { ChevronLeft, ChevronRight, Crop, Info, Maximize, X, ZoomIn, ZoomOut } from 'lucide-react';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { PhotoGroup } from '../lib/photoTypes';
import { ZoomStage, type ZoomHandle } from './ZoomStage';
import { flagLabel, flagWarns, intendable, partnerOf, PhotoThumb, trainerUnreadable, type GridPhoto, type PhotoAction } from './PhotoGrid';
import { ErrorNote } from './ui';

// The photo gallery: one photo as large as the screen allows, a filmstrip of
// the photos the grid shows, and a panel with what the check found and what
// to do about it. ← → step; the wheel, pinch, + − and double-click zoom, a
// drag pans, 0 fits and 1 shows actual size; X leaves out (or puts back), K
// keeps anyway, I shows the panel, Esc closes. Leaving a photo out moves on to the
// next, so a set is reviewed in one pass.

export type LightboxProps = {
  shown: GridPhoto[];
  file: string;
  onFile(file: string | null): void;
  onToggle(file: string): void;
  onAction(a: PhotoAction, file: string): void;
  person?: boolean;
  busy?: boolean;
  error?: unknown;
  groups?: PhotoGroup[];
  canCompare?(file: string): boolean;
  /** Offer Crop (stored photos): onAction('crop') opens the crop editor on it. */
  canCrop?: boolean;
};

export function PhotoLightbox(p: LightboxProps) {
  const { shown, file, onFile, busy } = p;
  const at = Math.max(
    0,
    shown.findIndex(x => x.file === file),
  );
  const photo = shown[at];
  const [zoom, setZoom] = useState<{ z: number; fitted: boolean }>({ z: 1, fitted: true });
  const [info, setInfo] = useState(() => window.innerWidth > 900);
  const stage = useRef<ZoomHandle>(null);
  const strip = useRef<HTMLDivElement>(null);
  const root = useRef<HTMLDivElement>(null);

  const go = (d: number) => {
    const next = shown[at + d];
    if (next) onFile(next.file);
  };
  const it = photo?.item;
  const leftOut = !!photo?.leftOut;
  const other = it && it.flags.some(f => f === 'duplicate' || f === 'similar' || f === 'burst') ? partnerOf(it, p.groups ?? []) : undefined;
  const partner = other && (!p.canCompare || p.canCompare(other)) ? other : undefined;
  const hasWarn = !!it?.flags.some(f => flagWarns(f) && !trainerUnreadable.includes(f));
  const canKeep = !!it && (it.decision === 'keep' || hasWarn);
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
    if (a === 'compare' || a === 'crop') onFile(null);
  };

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
      else if (k === 'z') stage.current?.toggle();
      else if (k === '+' || k === '=') stage.current?.zoomIn();
      else if (k === '-' || k === '_') stage.current?.zoomOut();
      else if (k === '0') stage.current?.fit();
      else if (k === '1') stage.current?.actual();
      else if (k === 'i') setInfo(v => !v);
      else if (k === 'c' && p.canCrop && photo?.stored && !leftOut) act('crop');
      else if (k === 'x' || k === 'delete') leftOut ? putBack() : leaveOut();
      else if (k === 'k' && canKeep && !leftOut) act(it?.decision === 'keep' ? 'unkeep' : 'keep');
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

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
          <div className="lb-zoom" role="group" aria-label="Zoom">
            <button type="button" className="lb-btn" onClick={() => stage.current?.zoomOut()} disabled={zoom.fitted} aria-label="Zoom out (−)" title="Zoom out (−)">
              <ZoomOut />
            </button>
            <button
              type="button"
              className="lb-btn lb-pct num"
              onClick={() => (zoom.fitted ? stage.current?.actual() : stage.current?.fit())}
              title={zoom.fitted ? 'Actual size (1)' : 'Fit to screen (0)'}
            >
              {Math.round(zoom.z * 100)}%
            </button>
            <button type="button" className="lb-btn" onClick={() => stage.current?.zoomIn()} disabled={zoom.z >= 7.99} aria-label="Zoom in (+)" title="Zoom in (+)">
              <ZoomIn />
            </button>
            <button type="button" className="lb-btn" onClick={() => stage.current?.fit()} disabled={zoom.fitted} aria-label="Fit to screen (0)" title="Fit to screen (0)">
              <Maximize />
            </button>
          </div>
          {p.canCrop && photo.stored && !leftOut && (
            <button type="button" className="lb-btn" onClick={() => act('crop')} disabled={busy} aria-label="Crop (C)" title="Crop (C)">
              <Crop />
            </button>
          )}
          <button type="button" className={info ? 'lb-btn is-on' : 'lb-btn'} onClick={() => setInfo(v => !v)} aria-pressed={info} aria-label="Details (I)" title="Details (I)">
            <Info />
          </button>
          <button type="button" className="lb-btn" onClick={() => onFile(null)} aria-label="Close (Esc)" title="Close (Esc)">
            <X />
          </button>
        </div>
      </header>

      <div className={info ? 'lb-main has-info' : 'lb-main'}>
        <div className="lb-stage">
          <ZoomStage key={photo.key} ref={stage} photo={photo} onZoom={(z, fitted) => setZoom({ z, fitted })} onSwipe={go} />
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
            {it?.reference && !it.face?.count && <p className="lb-note muted">Marked as reference. Run Check faces to compare other photos against it.</p>}
            <ErrorNote error={p.error} />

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
              {!leftOut && canKeep && (
                <button type="button" className="btn" disabled={busy} onClick={() => act(it?.decision === 'keep' ? 'unkeep' : 'keep')}>
                  {it?.decision === 'keep' ? 'Undo keep anyway' : 'Keep anyway'} <kbd>K</kbd>
                </button>
              )}
              {!leftOut && canIntend && (
                <button type="button" className="btn" disabled={busy} onClick={() => act(it?.decision === 'intended' ? 'unintend' : 'intended')}>
                  {it?.decision === 'intended' ? 'Not intended' : 'This is intended'}
                </button>
              )}
              {photo.stored && p.person && !leftOut && (
                it?.reference ? (
                  <button type="button" className="btn" disabled={busy} onClick={() => act('unreference')}>
                    Clear reference
                  </button>
                ) : (
                  <button type="button" className="btn" disabled={busy} onClick={() => act('reference')}>
                    This is them
                  </button>
                )
              )}
              {partner && (
                <button type="button" className="btn" disabled={busy} onClick={() => act('compare')}>
                  Compare with {partner}
                </button>
              )}
            </div>
            <p className="lb-keys muted">
              <kbd>←</kbd> <kbd>→</kbd> step · wheel or <kbd>+</kbd> <kbd>−</kbd> zoom, drag to pan · <kbd>0</kbd> fit · <kbd>1</kbd> actual size · <kbd>I</kbd> details
              {p.canCrop ? (
                <>
                  {' '}
                  · <kbd>C</kbd> crop
                </>
              ) : null}{' '}
              · <kbd>Esc</kbd> close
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
