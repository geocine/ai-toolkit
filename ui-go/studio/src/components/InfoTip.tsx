// A small (i) beside a label: the longer explanation opens on click, so the
// form shows only what matters at a glance. Closes on Escape or a click
// outside.
import { Info } from 'lucide-react';
import { useEffect, useId, useRef, useState, type ReactNode } from 'react';

export function InfoTip({ label, children }: { label: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  // opens toward the side with room: rightward unless that runs off the window
  const [toLeft, setToLeft] = useState(false);
  const box = useRef<HTMLSpanElement>(null);
  const id = useId();
  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => !box.current?.contains(e.target as Node) && setOpen(false);
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && (e.stopPropagation(), setOpen(false));
    document.addEventListener('mousedown', away);
    document.addEventListener('keydown', esc, true);
    return () => {
      document.removeEventListener('mousedown', away);
      document.removeEventListener('keydown', esc, true);
    };
  }, [open]);
  return (
    <span className="info-tip" ref={box}>
      <button
        type="button"
        className="info-tip-btn"
        aria-label={label}
        aria-expanded={open}
        aria-controls={id}
        onClick={() => {
          const r = box.current?.getBoundingClientRect();
          setToLeft(!!r && r.left + 330 > window.innerWidth - 16);
          setOpen(o => !o);
        }}
      >
        <Info aria-hidden />
      </button>
      {open && (
        <span id={id} role="note" className={`info-tip-pop${toLeft ? ' to-left' : ''}`}>
          {children}
        </span>
      )}
    </span>
  );
}
