import { Check, ChevronLeft, ChevronRight, Copy, Download, Images, X } from 'lucide-react';
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import type { GalleryItem } from '../lib/collection';
import { ago } from '../lib/format';
import type { GridPhoto } from './PhotoGrid';
import { ZoomStage } from './ZoomStage';

// Gallery images full screen, like the run samples: one as large as the
// screen allows (zoom and pan), how it was made beside it (prompt, model,
// LoRAs, seed, size, the full settings), and a strip of the rest below.
// ← → step through them; Esc closes.

export function GalleryViewer(p: {
  title?: string;
  items: GalleryItem[];
  current: GalleryItem;
  onPick(it: GalleryItem): void;
  onClose(): void;
  src(it: GalleryItem): string;
  /** optional fast thumbnail URL for filmstrip & loading placeholder */
  thumb?(it: GalleryItem): string;
  /** names of collection LoRAs, by id */
  loraNames?: Record<string, string>;
  /** extra actions for the shown image */
  actions?(it: GalleryItem): ReactNode;
}) {
  const { items, current, onPick, onClose, src, thumb } = p;
  const thumbOf = (x: GalleryItem) => (thumb ? thumb(x) : src(x));
  const at = Math.max(
    0,
    items.findIndex(x => x.id === current.id),
  );
  const it = items[at];
  const root = useRef<HTMLDivElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const [copied, setCopied] = useState(false);
  const go = (d: number) => {
    const n = items[at + d];
    if (n) onPick(n);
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
    setCopied(false);
  }, [at]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || (e.target as HTMLElement)?.closest?.('input, textarea')) return;
      if (e.key === 'Escape') onClose();
      else if (e.key === 'ArrowRight') go(1);
      else if (e.key === 'ArrowLeft') go(-1);
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const photo: GridPhoto | null = useMemo(
    () => (it ? { key: it.id, file: it.id, src: thumbOf(it), full: src(it), leftOut: false, stored: true } : null),
    [it?.id, it?.url, it?.thumb_url, it?.key], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const facts: [string, unknown][] = it
    ? [
        ['Model', it.model],
        ['Seed', it.seed],
        ['Size', it.width && it.height ? `${it.width} × ${it.height}` : null],
        ['Steps', it.steps],
        ['Guidance', it.guidance],
        ['From', it.from === 'run' ? `run ${it.run ?? ''}${it.step != null ? ` · step ${it.step.toLocaleString()}` : ''}` : it.from === 'generate' ? 'Generate' : 'uploaded'],
      ]
    : [];
  const copy = async () => {
    if (!it?.settings) return;
    await navigator.clipboard.writeText(JSON.stringify(it.settings, null, 2)).catch(() => undefined);
    setCopied(true);
  };

  return createPortal(
    <div className="lb sample-viewer" role="dialog" aria-modal="true" aria-label={p.title ?? 'Gallery'} tabIndex={-1} ref={root}>
      <header className="lb-top">
        <p className="lb-title">
          <Images aria-hidden className="cs-icon" />
          <span>{p.title ?? 'Gallery'}</span>
          <span className="num lb-count">
            {at + 1} / {items.length}
          </span>
        </p>
        <div className="lb-tools">
          {it && (
            <a className="lb-btn" href={src(it)} download aria-label="Download" title="Download">
              <Download />
            </a>
          )}
          <button type="button" className="lb-btn" onClick={onClose} aria-label="Close (Esc)" title="Close (Esc)">
            <X />
          </button>
        </div>
      </header>

      <div className="lb-main has-info">
        <div className="lb-stage">
          {it?.kind === 'video' ? <video key={it.id} className="gv-video" src={src(it)} controls autoPlay loop /> : photo && <ZoomStage key={photo.key} photo={photo} />}
        </div>
        <button type="button" className="lb-nav is-prev" onClick={() => go(-1)} disabled={at === 0} aria-label="Previous (←)">
          <ChevronLeft />
        </button>
        <button type="button" className="lb-nav is-next" onClick={() => go(1)} disabled={at >= items.length - 1} aria-label="Next (→)">
          <ChevronRight />
        </button>
        {it && (
          <aside className="lb-info sv-panel" aria-label="How it was made">
            {it.prompt ? <p className="sv-prompt">{it.prompt}</p> : <p className="muted">No prompt recorded.</p>}
            {it.negative && (
              <p className="gv-neg">
                <span className="muted">Negative:</span> {it.negative}
              </p>
            )}
            <dl className="sv-facts">
              {facts
                .filter(([, v]) => v !== undefined && v !== null && v !== '')
                .map(([k, v]) => (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd className={k === 'Model' || k === 'From' ? undefined : 'num'}>{String(v)}</dd>
                  </div>
                ))}
              {!!it.loras?.length && (
                <div>
                  <dt>LoRAs</dt>
                  <dd>
                    {it.loras.map(l => (
                      <span key={l.name} className="gv-lora">
                        {l.name} <span className="num muted">{l.strength}</span>
                      </span>
                    ))}
                  </dd>
                </div>
              )}
              {!!it.lora_ids.length && p.loraNames && (
                <div>
                  <dt>Sample of</dt>
                  <dd>{it.lora_ids.map(id => p.loraNames![id] ?? id).join(', ')}</dd>
                </div>
              )}
              <div>
                <dt>Kept</dt>
                <dd>{ago(it.created_at)}</dd>
              </div>
            </dl>
            {it.settings && (
              <details className="gv-settings">
                <summary>All settings</summary>
                <pre className="mono">{JSON.stringify(it.settings, null, 2)}</pre>
              </details>
            )}
            <div className="gv-actions">
              {it.settings && (
                <button type="button" className="btn btn-sm" onClick={copy}>
                  {copied ? <Check /> : <Copy />} {copied ? 'Copied' : 'Copy settings'}
                </button>
              )}
              {p.actions?.(it)}
            </div>
            <p className="cv-keys">
              <kbd>←</kbd> <kbd>→</kbd> step through them. Scroll or pinch to zoom, drag to pan.
            </p>
          </aside>
        )}
      </div>

      <div className="lb-strip" ref={strip} aria-label="Images">
        {items.map((x, i) => (
          <button
            key={x.id}
            type="button"
            className={`lb-thumb lb-thumb-media${i === at ? ' is-current' : ''}`}
            style={x.width && x.height ? { aspectRatio: `${x.width} / ${x.height}` } : undefined}
            onClick={() => onPick(x)}
            aria-current={i === at}
            title={x.prompt}
          >
            {x.kind === 'video' ? <video src={src(x)} muted /> : <img src={thumbOf(x)} alt="" loading="lazy" draggable={false} />}
          </button>
        ))}
      </div>
    </div>,
    document.body,
  );
}
