import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useRef,
  useState,
  type MouseEvent as RMouseEvent,
  type PointerEvent as RPointerEvent,
  type WheelEvent as RWheelEvent,
} from 'react';
import type { GridPhoto } from './PhotoGrid';

// One photo in a box it never leaves: fitted by default (never enlarged past
// its own pixels), zoomed by wheel, pinch, double-click or the parent's
// buttons, and panned by dragging once it is larger than the box. Zoom is
// relative to the photo's own pixels: 1 is actual size.

export type ZoomHandle = { zoomIn(): void; zoomOut(): void; fit(): void; actual(): void; toggle(): void };

const MAX = 8;
const STEP = 1.25;

type View = { z: number; x: number; y: number }; // zoom, and the photo centre's offset from the box centre

export const ZoomStage = forwardRef<
  ZoomHandle,
  {
    photo: GridPhoto;
    /** The current zoom as a share of actual size, and whether the photo is fitted. */
    onZoom?(z: number, fitted: boolean): void;
    /** A horizontal swipe while fitted (touch): -1 previous, 1 next. */
    onSwipe?(dir: -1 | 1): void;
  }
>(function ZoomStage({ photo, onZoom, onSwipe }, ref) {
  const box = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [nat, setNat] = useState<{ w: number; h: number } | null>(() => (photo.item?.width && photo.item?.height ? { w: photo.item.width, h: photo.item.height } : null));
  const [view, setView] = useState<View | null>(null);
  const [blobUrl, setBlobUrl] = useState('');
  const [loaded, setLoaded] = useState(false);

  // the box's size, as it changes (the details panel opening, a resize)
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    setSize({ w: el.clientWidth, h: el.clientHeight });
    return () => ro.disconnect();
  }, []);

  // local blob URL lifecycle
  useEffect(() => {
    if (!photo.blob) return setBlobUrl('');
    const u = URL.createObjectURL(photo.blob);
    setBlobUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [photo.key, photo.blob]);

  const full = blobUrl || photo.full || photo.src;
  const thumb = photo.blob ? '' : photo.src;

  // a new photo: fit it and mark already-cached images loaded immediately so
  // cached gallery/lightbox photos never get stuck invisible (opacity: 0)
  useLayoutEffect(() => {
    setView(null);
    const im = imgRef.current;
    if (im && full && im.complete && im.naturalWidth > 0) {
      setNat({ w: im.naturalWidth, h: im.naturalHeight });
      setLoaded(true);
    } else {
      setLoaded(false);
      setNat(photo.item?.width && photo.item?.height ? { w: photo.item.width, h: photo.item.height } : null);
    }
  }, [photo.key, full]); // eslint-disable-line react-hooks/exhaustive-deps

  const fitZ = nat && size.w && size.h ? Math.min(size.w / nat.w, size.h / nat.h, 1) : 1;
  const v: View = view ?? { z: fitZ, x: 0, y: 0 };
  const fitted = !view || view.z <= fitZ * 1.001;

  // keep the photo over the box: centred on an axis where it is smaller, edges never inside where it is larger
  const clamp = useCallback(
    (n: View): View => {
      if (!nat) return n;
      const z = Math.min(Math.max(n.z, fitZ), MAX);
      const mx = Math.max(0, (nat.w * z - size.w) / 2);
      const my = Math.max(0, (nat.h * z - size.h) / 2);
      return { z, x: Math.min(mx, Math.max(-mx, n.x)), y: Math.min(my, Math.max(-my, n.y)) };
    },
    [nat, fitZ, size.w, size.h],
  );
  // zoom to to(current zoom) keeping the photo point under (cx, cy) (box coordinates from its centre) still
  const zoomTo = useCallback(
    (to: (z: number) => number, cx = 0, cy = 0) =>
      setView(prev => {
        const cur = prev ?? { z: fitZ, x: 0, y: 0 };
        const nz = Math.min(Math.max(to(cur.z), fitZ), MAX);
        const k = nz / cur.z;
        const next = clamp({ z: nz, x: cx - (cx - cur.x) * k, y: cy - (cy - cur.y) * k });
        return next.z <= fitZ * 1.001 ? null : next;
      }),
    [clamp, fitZ],
  );
  const zoomAt = useCallback((z: number, cx = 0, cy = 0) => zoomTo(() => z, cx, cy), [zoomTo]);

  useImperativeHandle(
    ref,
    () => ({
      zoomIn: () => zoomTo(z => z * STEP),
      zoomOut: () => zoomTo(z => z / STEP),
      fit: () => setView(null),
      actual: () => zoomAt(1),
      toggle: () => (fitted ? zoomAt(Math.max(1, fitZ * 2)) : setView(null)),
    }),
    [zoomTo, zoomAt, fitted, fitZ],
  );
  useEffect(() => onZoom?.(v.z, fitted), [v.z, fitted]); // eslint-disable-line react-hooks/exhaustive-deps
  // the box resized: keep the view inside it
  useEffect(() => setView(prev => (prev ? clamp(prev) : prev)), [clamp]);

  const local = (e: { clientX: number; clientY: number }) => {
    const r = box.current!.getBoundingClientRect();
    return { cx: e.clientX - r.left - r.width / 2, cy: e.clientY - r.top - r.height / 2 };
  };
  const onWheel = (e: RWheelEvent) => {
    const { cx, cy } = local(e);
    const k = Math.pow(1.0015, -e.deltaY * (e.deltaMode === 1 ? 33 : 1));
    zoomTo(z => z * k, cx, cy);
  };
  // the page itself must not scroll under the wheel
  useEffect(() => {
    const el = box.current;
    const stop = (e: WheelEvent) => e.preventDefault();
    el?.addEventListener('wheel', stop, { passive: false });
    return () => el?.removeEventListener('wheel', stop);
  }, []);

  // pointers: one drags (or swipes while fitted), two pinch
  const pts = useRef(new Map<number, { x: number; y: number }>());
  const start = useRef<{ x: number; y: number; view: View; dist: number; moved: boolean } | null>(null);
  const begin = () => {
    const list = [...pts.current.values()];
    const c = list.length === 2 ? { x: (list[0].x + list[1].x) / 2, y: (list[0].y + list[1].y) / 2 } : list[0];
    const dist = list.length === 2 ? Math.hypot(list[0].x - list[1].x, list[0].y - list[1].y) : 0;
    start.current = { x: c.x, y: c.y, view: v, dist, moved: false };
  };
  const down = (e: RPointerEvent) => {
    if (e.button !== 0) return;
    box.current?.setPointerCapture(e.pointerId);
    pts.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    begin();
  };
  const move = (e: RPointerEvent) => {
    if (!pts.current.has(e.pointerId) || !start.current) return;
    pts.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const s = start.current;
    const list = [...pts.current.values()];
    if (list.length === 2 && s.dist) {
      const c = { x: (list[0].x + list[1].x) / 2, y: (list[0].y + list[1].y) / 2 };
      const k = Math.hypot(list[0].x - list[1].x, list[0].y - list[1].y) / s.dist;
      const { cx, cy } = local({ clientX: c.x, clientY: c.y });
      const nz = Math.min(Math.max(s.view.z * k, fitZ), MAX);
      const kk = nz / s.view.z;
      s.moved = true;
      const next = clamp({ z: nz, x: cx - (cx - s.view.x) * kk, y: cy - (cy - s.view.y) * kk });
      setView(next.z <= fitZ * 1.001 ? null : next);
      return;
    }
    const dx = e.clientX - s.x;
    const dy = e.clientY - s.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) s.moved = true;
    if (view) setView(clamp({ ...s.view, x: s.view.x + dx, y: s.view.y + dy }));
  };
  const up = (e: RPointerEvent) => {
    const s = start.current;
    pts.current.delete(e.pointerId);
    if (pts.current.size) return begin();
    start.current = null;
    if (!s || view || e.pointerType === 'mouse') return;
    const dx = e.clientX - s.x;
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(e.clientY - s.y)) onSwipe?.(dx < 0 ? 1 : -1);
  };
  const dbl = (e: RMouseEvent) => {
    const { cx, cy } = local(e);
    if (fitted) zoomAt(Math.max(1, fitZ * 2.5), cx, cy);
    else setView(null);
  };

  const style = nat ? { width: nat.w * v.z, height: nat.h * v.z, left: `calc(50% + ${v.x - (nat.w * v.z) / 2}px)`, top: `calc(50% + ${v.y - (nat.h * v.z) / 2}px)` } : undefined;
  return (
    <div ref={box} className={fitted ? 'zs' : 'zs is-zoomed'} onWheel={onWheel} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up} onDoubleClick={dbl}>
      {thumb && !loaded && thumb !== full && <img className={style ? 'zs-img zs-low' : 'zs-img zs-low is-auto'} style={style} src={thumb} alt="" aria-hidden draggable={false} />}
      {full && (
        <img
          ref={imgRef}
          key={full}
          className={`zs-img${loaded ? ' is-in' : ''}${style ? '' : ' is-auto'}`}
          style={style}
          src={full}
          alt={photo.file}
          draggable={false}
          onLoad={e => {
            const im = e.currentTarget;
            setNat({ w: im.naturalWidth, h: im.naturalHeight });
            setLoaded(true);
          }}
        />
      )}
    </div>
  );
});
