import { ChevronLeft, ChevronRight, TextCursorInput, X } from 'lucide-react';
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { call, mediaUrl, type DatasetItem, type Server } from '../lib/api';
import type { GridPhoto } from './PhotoGrid';
import { ErrorNote } from './ui';
import { ZoomStage } from './ZoomStage';

// Captions, full screen like the photo gallery: one photo as large as the
// screen allows (zoom and pan as there), its caption beside it to read and
// edit, and a strip of every photo below (dimmed: no caption yet). An edit is
// saved on leaving the photo, on leaving the field, and with Ctrl+Enter (which
// also moves on). ← → step when not typing; Esc closes.

const words = (t: string) => (t.trim() ? t.trim().split(/\s+/).length : 0);

export function CaptionViewer(p: {
  server: Server;
  dataset: string;
  items: DatasetItem[];
  /** a photo's absolute path on the server */
  pathOf(it: DatasetItem): string;
  file: string;
  onFile(file: string): void;
  /** a caption was saved */
  onSaved(file: string, caption: string): void;
  onClose(): void;
}) {
  const { server, items, file, onFile, onClose } = p;
  const at = Math.max(
    0,
    items.findIndex(it => it.file === file),
  );
  const item = items[at];
  // the captions as saved, and the one being edited
  const [saved, setSaved] = useState<Record<string, string>>(() => Object.fromEntries(items.map(it => [it.file, it.caption ?? ''])));
  const editedHere = useRef(new Set<string>());
  const [text, setText] = useState(saved[item?.file] ?? '');
  const [state, setState] = useState<'idle' | 'saving' | 'saved'>('idle');
  const [error, setError] = useState<unknown>(null);
  const root = useRef<HTMLDivElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const area = useRef<HTMLTextAreaElement>(null);

  // a caption that came back meanwhile (a GPU server writing them), unless edited here
  useEffect(() => {
    setSaved(s => {
      const next = { ...s };
      for (const it of items) {
        if (editedHere.current.has(it.file)) continue;
        if (!(it.file in next) || (it.file !== item?.file && next[it.file] !== (it.caption ?? ''))) next[it.file] = it.caption ?? '';
      }
      return next;
    });
  }, [items]); // eslint-disable-line react-hooks/exhaustive-deps

  const save = async (f = item?.file, t = text) => {
    if (!f || t === (saved[f] ?? '')) return true;
    setError(null);
    setState('saving');
    try {
      await call(server, 'PUT', `/v1/datasets/${encodeURIComponent(p.dataset)}/captions/${f.split('/').map(encodeURIComponent).join('/')}`, { caption: t });
      editedHere.current.add(f);
      setSaved(s => ({ ...s, [f]: t }));
      setState('saved');
      p.onSaved(f, t);
      return true;
    } catch (e) {
      setError(e);
      setState('idle');
      return false;
    }
  };
  const go = async (d: number, saveEvenAtEnd = false) => {
    const next = items[at + d];
    if (!next) {
      if (saveEvenAtEnd) await save();
      return;
    }
    if (!(await save())) return;
    onFile(next.file);
  };
  // a new photo: its caption in the field
  useEffect(() => {
    setText(saved[item?.file] ?? '');
    setState('idle');
    setError(null);
  }, [item?.file]); // eslint-disable-line react-hooks/exhaustive-deps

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
    for (const n of [items[at + 1], items[at - 1]]) if (n) new Image().src = mediaUrl(server, p.pathOf(n), false, n.size);
  }, [at, items]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = !!(e.target as HTMLElement)?.closest?.('input, textarea, select');
      if (e.key === 'Escape') {
        if (typing) (e.target as HTMLElement).blur();
        else save().then(ok => ok && onClose());
      } else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) go(1, true);
      else if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
      else if (e.key === 'ArrowRight') go(1);
      else if (e.key === 'ArrowLeft') go(-1);
      else if (e.key === 'Enter') area.current?.focus();
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const photo: GridPhoto | null = useMemo(
    () => (item ? { key: item.file, file: item.file, src: mediaUrl(server, p.pathOf(item), true, item.size), full: mediaUrl(server, p.pathOf(item), false, item.size), leftOut: false, stored: true } : null),
    [item?.file, item?.size], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const done = items.filter(it => (saved[it.file] ?? '').trim()).length;

  return createPortal(
    <div className="lb caption-viewer" role="dialog" aria-modal="true" aria-label="Captions" tabIndex={-1} ref={root}>
      <header className="lb-top">
        <p className="lb-title">
          <TextCursorInput aria-hidden className="cs-icon" />
          <span>Captions</span>
          {item && (
            <>
              <span className="num lb-count">
                {at + 1} / {items.length}
              </span>
              <span className="mono lb-file" title={item.file}>
                {item.file}
              </span>
            </>
          )}
        </p>
        <div className="lb-tools">
          <span className="muted num" style={{ alignSelf: 'center', marginRight: 8 }}>
            {done} of {items.length} captioned
          </span>
          <button type="button" className="lb-btn" onClick={() => save().then(ok => ok && onClose())} aria-label="Close (Esc)" title="Close (Esc)">
            <X />
          </button>
        </div>
      </header>

      <div className="lb-main has-info cv-main">
        <div className="lb-stage">{photo && <ZoomStage key={photo.key} photo={photo} />}</div>
        <button type="button" className="lb-nav is-prev" onClick={() => go(-1)} disabled={at === 0} aria-label="Previous photo (←)">
          <ChevronLeft />
        </button>
        <button type="button" className="lb-nav is-next" onClick={() => go(1)} disabled={at >= items.length - 1} aria-label="Next photo (→)">
          <ChevronRight />
        </button>
        <aside className="lb-info cv-panel" aria-label="Caption">
          <div className="cv-head">
            <span>Caption</span>
            <small className="num">{text !== (saved[item?.file] ?? '') ? 'Not saved' : state === 'saving' ? 'Saving…' : state === 'saved' ? 'Saved' : `${words(text)} words`}</small>
          </div>
          <textarea
            ref={area}
            className="cv-text"
            value={text}
            onChange={e => {
              setText(e.target.value);
              setState('idle');
            }}
            onBlur={() => save()}
            placeholder="No caption yet"
            aria-label={item ? `Caption of ${item.file}` : 'Caption'}
          />
          <ErrorNote error={error} />
          <p className="cv-keys">
            <kbd>Ctrl</kbd>+<kbd>Enter</kbd> saves and goes to the next photo. <kbd>Enter</kbd> edits, <kbd>Esc</kbd> stops editing, <kbd>←</kbd> <kbd>→</kbd> step.
          </p>
        </aside>
      </div>

      <div className="lb-strip" ref={strip} aria-label="Photos">
        {items.map((it, i) => {
          const none = !(saved[it.file] ?? '').trim();
          return (
            <button
              key={it.file}
              type="button"
              className={`lb-thumb cs-thumb${i === at ? ' is-current' : ''}${none ? ' is-out' : ''}`}
              onClick={() => save().then(ok => ok && onFile(it.file))}
              aria-label={`${it.file}${none ? ' (no caption)' : ''}`}
              aria-current={i === at}
              title={none ? `${it.file}: no caption yet` : it.file}
            >
              <img className="photo-img" src={mediaUrl(server, p.pathOf(it), true, it.size)} alt="" loading="lazy" draggable={false} />
            </button>
          );
        })}
      </div>
    </div>,
    document.body,
  );
}
