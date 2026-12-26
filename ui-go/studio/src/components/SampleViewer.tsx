import { ChevronLeft, ChevronRight, Download, Images, X } from 'lucide-react';
import { useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import { createPortal } from 'react-dom';
import { mediaUrl, type Sample, type Server } from '../lib/api';
import { ago } from '../lib/format';
import type { GridPhoto } from './PhotoGrid';
import { ZoomStage } from './ZoomStage';

// A run's samples, full screen like the dataset's photos: one as large as the
// screen allows (zoom and pan), what made it beside it (step, prompt, seed,
// size), and a strip of every sample below. ← → step through them in the
// order the page shows (newest step first); ↑ ↓ show the same prompt at the
// next newer or older step, to watch it change as the run trains. Esc closes.

type Cfg = Record<string, unknown>;

export function SampleViewer(p: {
  server: Server;
  /** every sample, in the order the page shows them */
  items: Sample[];
  current: Sample;
  onPick(s: Sample): void;
  onClose(): void;
  /** the run's sample section (prompts, seed, size, ...) */
  config: Cfg | undefined;
  trigger: string | undefined;
  /** where an image loads from (default: the GPU server's media route) */
  src?: (s: Sample, thumb: boolean) => string;
}) {
  const { server, items, current, onPick, onClose } = p;
  const img = (x: Sample, thumb = false) => (p.src ? p.src(x, thumb) : mediaUrl(server, x.path, thumb));
  const at = Math.max(
    0,
    items.findIndex(s => s.name === current.name),
  );
  const s = items[at];
  const root = useRef<HTMLDivElement>(null);
  const strip = useRef<HTMLDivElement>(null);

  const prompts = (Array.isArray(p.config?.samples) ? p.config.samples : []) as Cfg[];
  const one: Cfg = (s?.index != null ? prompts[s.index] : undefined) ?? {};
  const text = String(one.prompt ?? '').replaceAll('[trigger]', p.trigger ?? '[trigger]');
  const val = (k: string) => one[k] ?? p.config?.[k];

  // the same prompt at the next newer (-1) or older (+1) step
  const samePrompt = (dir: 1 | -1) => {
    if (s?.index == null || s.step == null) return null;
    const others = items.filter(x => x.index === s.index && x.step != null && (dir > 0 ? x.step < s.step! : x.step > s.step!));
    others.sort((a, b) => (dir > 0 ? b.step! - a.step! : a.step! - b.step!));
    return others[0] ?? null;
  };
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
  }, [at]);
  useEffect(() => {
    for (const n of [items[at + 1], items[at - 1]]) if (n) new Image().src = img(n);
  }, [at, items, server]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === 'Escape') onClose();
      else if (e.key === 'ArrowRight') go(1);
      else if (e.key === 'ArrowLeft') go(-1);
      else if (e.key === 'ArrowUp') {
        const n = samePrompt(-1);
        if (n) onPick(n);
      } else if (e.key === 'ArrowDown') {
        const n = samePrompt(1);
        if (n) onPick(n);
      } else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const photo: GridPhoto | null = useMemo(
    () => (s ? { key: s.name, file: s.name, src: img(s, true), full: img(s), leftOut: false, stored: true } : null),
    [s?.name], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const newer = samePrompt(-1);
  const older = samePrompt(1);
  const size = val('width') && val('height') ? `${val('width')} × ${val('height')}` : null;
  const facts: [string, unknown][] = [
    ['Seed', val('seed')],
    ['Size', size],
    ['Steps', val('sample_steps')],
    ['Guidance', val('guidance_scale')],
    ['Sampler', val('sampler')],
    ['Negative prompt', val('neg')],
  ];

  return createPortal(
    <div className="lb sample-viewer" role="dialog" aria-modal="true" aria-label="Samples" tabIndex={-1} ref={root}>
      <header className="lb-top">
        <p className="lb-title">
          <Images aria-hidden className="cs-icon" />
          <span>Samples</span>
          <span className="num lb-count">
            {at + 1} / {items.length}
          </span>
          {s && (
            <span className="mono lb-file" title={s.name}>
              {s.name}
            </span>
          )}
        </p>
        <div className="lb-tools">
          {s && (
            <a className="lb-btn" href={img(s)} download={s.name} aria-label="Download" title="Download">
              <Download />
            </a>
          )}
          <button type="button" className="lb-btn" onClick={onClose} aria-label="Close (Esc)" title="Close (Esc)">
            <X />
          </button>
        </div>
      </header>

      <div className="lb-main has-info">
        <div className="lb-stage">{photo && <ZoomStage key={photo.key} photo={photo} />}</div>
        <button type="button" className="lb-nav is-prev" onClick={() => go(-1)} disabled={at === 0} aria-label="Previous sample (←)">
          <ChevronLeft />
        </button>
        <button type="button" className="lb-nav is-next" onClick={() => go(1)} disabled={at >= items.length - 1} aria-label="Next sample (→)">
          <ChevronRight />
        </button>
        {s && (
          <aside className="lb-info sv-panel" aria-label="About this sample">
            <p className="sv-step">
              Step {s.step?.toLocaleString() ?? '?'}
              {s.index != null && (
                <span className="muted">
                  {' '}
                  · prompt {s.index + 1}
                  {prompts.length ? ` of ${prompts.length}` : ''}
                </span>
              )}
            </p>
            {text && <p className="sv-prompt">{text}</p>}
            <dl className="sv-facts">
              {facts
                .filter(([, v]) => v !== undefined && v !== null && v !== '')
                .map(([k, v]) => (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd className={k === 'Negative prompt' ? undefined : 'num'}>{String(v)}</dd>
                  </div>
                ))}
              <div>
                <dt>Saved</dt>
                <dd>{ago(s.modified)}</dd>
              </div>
            </dl>
            {s.index != null && (
              <div className="sv-same">
                <span>Same prompt</span>
                <button type="button" className="btn btn-sm" disabled={!older} onClick={() => older && onPick(older)}>
                  ↓ {older ? `step ${older.step!.toLocaleString()}` : 'Earlier'}
                </button>
                <button type="button" className="btn btn-sm" disabled={!newer} onClick={() => newer && onPick(newer)}>
                  ↑ {newer ? `step ${newer.step!.toLocaleString()}` : 'Later'}
                </button>
              </div>
            )}
            <p className="cv-keys">
              <kbd>←</kbd> <kbd>→</kbd> every sample, <kbd>↑</kbd> <kbd>↓</kbd> this prompt at a later or earlier step. Scroll or pinch to zoom, drag to pan.
            </p>
          </aside>
        )}
      </div>

      <div className="lb-strip" ref={strip} aria-label="Samples">
        {items.map((x, i) => (
          <button
            key={x.name}
            type="button"
            className={`lb-thumb lb-thumb-media${i === at ? ' is-current' : ''}${i > 0 && items[i - 1].step !== x.step ? ' sv-new-step' : ''}`}
            onClick={() => onPick(x)}
            aria-label={`Step ${x.step ?? '?'}, prompt ${x.index != null ? x.index + 1 : '?'}`}
            aria-current={i === at}
            title={`Step ${x.step?.toLocaleString() ?? '?'} · prompt ${x.index != null ? x.index + 1 : '?'}`}
          >
            <img src={img(x, true)} alt="" loading="lazy" draggable={false} />
          </button>
        ))}
      </div>
    </div>,
    document.body,
  );
}
