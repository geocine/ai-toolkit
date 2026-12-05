import { Check, ChevronLeft, ChevronRight, Crop, X } from 'lucide-react';
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from 'react';
import { createPortal } from 'react-dom';
import { mediaUrl, post, type DatasetItem, type Server } from '../lib/api';
import { Select } from './Select';
import { ErrorNote } from './ui';

// Crop, full screen like the photo gallery: one photo as large as the screen
// allows, shown at its own shape (the full image, never the square thumb), with
// the frame to drag and scroll; a strip of every photo below (dimmed: skipped);
// the size and Crop on top. ← → step, Space takes a photo in or out, Esc
// closes. Opened on one photo (from the gallery) only that photo is taken.

export const CROP_SIZES: { label: string; w: number; h: number }[] = [
  { label: '1024 × 1024 (square)', w: 1024, h: 1024 },
  { label: '832 × 1216 (portrait, SDXL/Flux)', w: 832, h: 1216 },
  { label: '1216 × 832 (landscape, SDXL/Flux)', w: 1216, h: 832 },
  { label: '896 × 1152 (portrait)', w: 896, h: 1152 },
  { label: '1152 × 896 (landscape)', w: 1152, h: 896 },
  { label: '768 × 1024 (3:4)', w: 768, h: 1024 },
  { label: '1024 × 768 (4:3)', w: 1024, h: 768 },
  { label: '512 × 512 (SD 1.5)', w: 512, h: 512 },
];

/** A photo's frame: its centre and size (1: the largest that fits) as fractions of the photo, and whether it is skipped. */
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

export function CropStudio(p: {
  server: Server;
  dataset: string;
  items: DatasetItem[];
  /** a photo's absolute path on the server */
  pathOf(it: DatasetItem): string;
  /** open on this photo, and take only it */
  only?: string;
  onClose(): void;
  onDone(): void;
}) {
  const { server, onClose } = p;
  const photos = useMemo(() => p.items.filter(it => it.width && it.height), [p.items]);
  const [size, setSize] = useState('0');
  const [cw, setCw] = useState(1024);
  const [ch, setCh] = useState(1024);
  const [scale, setScale] = useState(true);
  const preset = size === 'custom' ? null : CROP_SIZES[Number(size)];
  const W = preset ? preset.w : cw;
  const H = preset ? preset.h : ch;
  const aspect = W / Math.max(1, H);
  const fresh = (f: string): Win => ({ cx: 0.5, cy: 0.5, s: 1, skip: !!p.only && f !== p.only });
  const [wins, setWins] = useState<Record<string, Win>>({});
  const win = (f: string): Win => wins[f] ?? fresh(f);
  const setWin = (f: string, w: Partial<Win>) => setWins(v => ({ ...v, [f]: { ...(v[f] ?? fresh(f)), ...w } }));
  const setAll = (skip: boolean) => setWins(v => Object.fromEntries(photos.map(it => [it.file, { ...(v[it.file] ?? fresh(it.file)), skip }])));
  const todo = photos.filter(it => !win(it.file).skip);
  const [at, setAt] = useState(() =>
    Math.max(
      0,
      photos.findIndex(it => it.file === p.only),
    ),
  );
  const photo = photos[at];
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const root = useRef<HTMLDivElement>(null);
  const strip = useRef<HTMLDivElement>(null);

  const go = (d: number) => setAt(i => Math.min(photos.length - 1, Math.max(0, i + d)));
  const apply = async () => {
    setBusy(true);
    setError(null);
    try {
      const crops = todo.map(it => {
        const r = windowRect(it.width! / it.height!, aspect, win(it.file));
        return { file: it.file, x: r.x, y: r.y, w: r.w, h: r.h, ...(scale ? { width: W, height: H } : {}) };
      });
      await post(server, `/v1/datasets/${encodeURIComponent(p.dataset)}/photos/fix`, { ops: [{ op: 'crop', crops }], apply: true });
      p.onDone();
      onClose();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    const prev = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    root.current?.focus();
    return () => {
      document.body.style.overflow = prev;
    };
  }, []);
  useLayoutEffect(() => {
    strip.current?.querySelector('.is-current')?.scrollIntoView({ block: 'nearest', inline: 'center', behavior: 'smooth' });
  }, [at]);
  // the neighbours' full images ahead
  useEffect(() => {
    for (const n of [photos[at + 1], photos[at - 1]]) if (n) new Image().src = mediaUrl(server, p.pathOf(n));
  }, [at, photos]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if ((e.target as HTMLElement)?.closest?.('input, textarea, select, .select, [role=listbox]')) return;
      const k = e.key;
      if (k === 'Escape') onClose();
      else if (k === 'ArrowRight') go(1);
      else if (k === 'ArrowLeft') go(-1);
      else if (k === ' ' && photo) setWin(photo.file, { skip: !win(photo.file).skip });
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  return createPortal(
    <div className="lb crop-studio" role="dialog" aria-modal="true" aria-label="Crop" tabIndex={-1} ref={root}>
      <header className="lb-top cs-top">
        <p className="lb-title">
          <Crop aria-hidden className="cs-icon" />
          <strong>Crop</strong>
          {photo && (
            <>
              <span className="num lb-count">
                {at + 1} / {photos.length}
              </span>
              <span className="mono lb-file" title={photo.file}>
                {photo.file}
              </span>
            </>
          )}
        </p>
        <div className="cs-controls">
          <Select value={size} onChange={e => setSize(e.target.value)} aria-label="Size">
            {CROP_SIZES.map((s, i) => (
              <option key={s.label} value={String(i)}>
                {s.label}
              </option>
            ))}
            <option value="custom">Custom</option>
          </Select>
          {size === 'custom' && (
            <span className="cs-custom">
              <input className="num" type="number" min={64} max={8192} value={cw} onChange={e => setCw(Math.max(1, Number(e.target.value) || 1))} aria-label="Width" />
              ×
              <input className="num" type="number" min={64} max={8192} value={ch} onChange={e => setCh(Math.max(1, Number(e.target.value) || 1))} aria-label="Height" />
            </span>
          )}
          <label className="cs-check" title="Off: keep the cropped pixels as they are">
            <input type="checkbox" checked={scale} onChange={e => setScale(e.target.checked)} />
            Scale to {W} × {H}
          </label>
          <button type="button" className="btn btn-primary" disabled={busy || !todo.length} onClick={apply}>
            <Crop />
            {busy ? 'Cropping…' : todo.length === 1 ? 'Crop 1 photo' : `Crop ${todo.length} photos`}
          </button>
          <button type="button" className="lb-btn" onClick={onClose} aria-label="Close (Esc)" title="Close (Esc)">
            <X />
          </button>
        </div>
      </header>

      <div className="lb-main">
        <div className="lb-stage cs-stage">
          {photo ? (
            <CropStage key={photo.file} src={mediaUrl(server, p.pathOf(photo))} item={photo} aspect={aspect} win={win(photo.file)} onChange={w => setWin(photo.file, w)} />
          ) : (
            <p className="muted cs-none">No photo here can be cropped.</p>
          )}
        </div>
        <button type="button" className="lb-nav is-prev" onClick={() => go(-1)} disabled={at === 0} aria-label="Previous photo (←)">
          <ChevronLeft />
        </button>
        <button type="button" className="lb-nav is-next" onClick={() => go(1)} disabled={at >= photos.length - 1} aria-label="Next photo (→)">
          <ChevronRight />
        </button>
      </div>

      <div className="cs-bar">
        {photo && (
          <label className="cs-check">
            <input type="checkbox" checked={!win(photo.file).skip} onChange={e => setWin(photo.file, { skip: !e.target.checked })} />
            Crop this photo <kbd>Space</kbd>
          </label>
        )}
        <span className="muted num">
          {todo.length} of {photos.length} taken
        </span>
        <button type="button" className="btn btn-sm btn-ghost" onClick={() => setAll(false)}>
          Take all
        </button>
        <button type="button" className="btn btn-sm btn-ghost" onClick={() => setAll(true)}>
          Take none
        </button>
        <span className="muted cs-hint">Drag the frame to move it, scroll to resize it. Each original is kept aside, so a crop can be put back from the photo checks.</span>
        <ErrorNote error={error} />
      </div>

      <div className="lb-strip" ref={strip} aria-label="Photos">
        {photos.map((it, i) => {
          const skip = win(it.file).skip;
          return (
            <button
              key={it.file}
              type="button"
              className={`lb-thumb cs-thumb${i === at ? ' is-current' : ''}${skip ? ' is-out' : ''}`}
              onClick={() => setAt(i)}
              aria-label={`${it.file}${skip ? ' (skipped)' : ''}`}
              aria-current={i === at}
              title={it.file}
            >
              <img className="photo-img" src={mediaUrl(server, p.pathOf(it), true)} alt="" loading="lazy" draggable={false} />
              {!skip && (
                <span className="cs-taken" aria-hidden>
                  <Check />
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>,
    document.body,
  );
}

/** The photo fitted to the stage at its own shape, the frame on top: drag moves it, the wheel resizes it. */
function CropStage({ src, item, aspect, win, onChange }: { src: string; item: DatasetItem; aspect: number; win: Win; onChange(w: Partial<Win>): void }) {
  const box = useRef<HTMLDivElement>(null);
  const [room, setRoom] = useState({ w: 0, h: 0 });
  const [loaded, setLoaded] = useState(false);
  const pa = item.width! / item.height!;
  const r = windowRect(pa, aspect, win);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setRoom({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    setRoom({ w: el.clientWidth, h: el.clientHeight });
    return () => ro.disconnect();
  }, []);
  // as large as the stage allows at the photo's own shape
  const fw = Math.min(room.w, room.h * pa);
  const fh = fw / pa;

  const drag = useRef<{ x: number; y: number; cx: number; cy: number } | null>(null);
  const down = (e: RPointerEvent) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    // from where the frame is drawn (it may be clamped)
    drag.current = { x: e.clientX, y: e.clientY, cx: r.x + r.w / 2, cy: r.y + r.h / 2 };
  };
  const move = (e: RPointerEvent) => {
    const s = drag.current;
    if (!s || !fw) return;
    const cx = Math.min(Math.max(s.cx + (e.clientX - s.x) / fw, r.w / 2), 1 - r.w / 2);
    const cy = Math.min(Math.max(s.cy + (e.clientY - s.y) / fh, r.h / 2), 1 - r.h / 2);
    onChange({ cx, cy });
  };
  // the wheel resizes the frame; the page must not scroll under it
  const wheel = useRef((e: WheelEvent) => void e);
  wheel.current = (e: WheelEvent) => {
    e.preventDefault();
    onChange({ s: Math.min(1, Math.max(0.15, win.s * Math.pow(1.0015, e.deltaY))) });
  };
  // on the whole stage (always there; the photo renders once the stage is measured)
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const on = (e: WheelEvent) => wheel.current(e);
    el.addEventListener('wheel', on, { passive: false });
    return () => el.removeEventListener('wheel', on);
  }, []);

  return (
    <div ref={box} className="cs-room">
      {fw > 0 && (
        <div
          className={win.skip ? 'cs-pic is-skipped' : 'cs-pic'}
          style={{ width: fw, height: fh }}
          onPointerDown={down}
          onPointerMove={move}
          onPointerUp={() => (drag.current = null)}
          onPointerCancel={() => (drag.current = null)}
        >
          <img className={loaded ? 'cs-img is-in' : 'cs-img'} src={src} alt={item.file} draggable={false} onLoad={() => setLoaded(true)} />
          {!win.skip && (
            <div className="cs-frame" style={{ left: `${r.x * 100}%`, top: `${r.y * 100}%`, width: `${r.w * 100}%`, height: `${r.h * 100}%` }}>
              <span className="cs-third is-v1" />
              <span className="cs-third is-v2" />
              <span className="cs-third is-h1" />
              <span className="cs-third is-h2" />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
