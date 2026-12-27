// Ideogram 4 prompt tools from upstream's new-job form:
// - Upsample prompts (UpsamplePromptsModal.tsx): runs ai-toolkit's
//   upsample_ideogram4_caption.py on the GPU server through POST /v1/scripts
//   (streamed NDJSON) and writes each structured caption back as it lands.
// - Edit caption and boxes (PromptBoxEditorModal.tsx): the structured
//   caption's elements as boxes on a layout preview, drawn, moved and resized
//   with the pointer, 0-1000 coordinates in [y1, x1, y2, x2] order.
import { AlertTriangle, Check, Loader2, Plus, SquareDashed, Trash2, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from 'react';
import { url } from '../../lib/api';
import { Dialog } from '../Dialog';
import { NumberInput } from '../NumberInput';
import { useEditor } from './fields';
import { P } from './state';

/** Upstream's toAspectRatio: a clean W:H (denominator up to 16), or 'auto'. */
export function toAspectRatio(width?: number, height?: number): string {
  if (!width || !height || width <= 0 || height <= 0) return 'auto';
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
  const g = gcd(width, height);
  const rw = width / g;
  const rh = height / g;
  if (rw <= 16 && rh <= 16) return `${rw}:${rh}`;
  const target = width / height;
  let best = { err: Infinity, p: 1, q: 1 };
  for (let q = 1; q <= 16; q++) {
    const p = Math.max(1, Math.round(target * q));
    const err = Math.abs(p / q - target);
    if (err < best.err) best = { err, p, q };
  }
  return `${best.p}:${best.q}`;
}

type RowStatus = 'queued' | 'running' | 'done' | 'failed';

export function UpsampleDialog({ onClose }: { onClose: () => void }) {
  const e = useEditor();
  const s = e.cfg.config.process[0].sample ?? {};
  const items = useMemo(
    () =>
      ((s.samples ?? []) as Record<string, any>[])
        .map((x, index) => ({ index, prompt: String(x.prompt ?? ''), aspectRatio: toAspectRatio(x.width || s.width, x.height || s.height) }))
        .filter(x => x.prompt.trim() !== ''),
    // the list is fixed while the dialog is open
    [],
  );
  const [selected, setSelected] = useState<Record<number, boolean>>({});
  const [creative, setCreative] = useState(false);
  const [instructions, setInstructions] = useState('');
  const [status, setStatus] = useState<Record<number, RowStatus>>({});
  const [running, setRunning] = useState(false);
  const [done, setDone] = useState(false);
  const [failed, setFailed] = useState(false);
  const [log, setLog] = useState('');
  const logRef = useRef<HTMLPreElement>(null);
  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [log]);
  const count = items.filter(i => selected[i.index]).length;

  const run = async () => {
    if (!e.server || running) return;
    const submitted = items.filter(i => selected[i.index]);
    if (!submitted.length) return;
    const order = submitted.map(i => i.index);
    setRunning(true);
    setDone(false);
    setFailed(false);
    setLog('');
    setStatus(Object.fromEntries(order.map((idx, k) => [idx, k === 0 ? 'running' : 'queued'])));
    const append = (t: string) => setLog(l => l + t);
    let out = '';
    const onStdout = (chunk: string) => {
      out += chunk;
      let nl: number;
      while ((nl = out.indexOf('\n')) >= 0) {
        const line = out.slice(0, nl).trim();
        out = out.slice(nl + 1);
        if (!line) continue;
        try {
          const evt = JSON.parse(line);
          if (typeof evt.index !== 'number') continue;
          const orig = order[evt.index];
          if (orig === undefined) continue;
          if (evt.caption) {
            e.set(JSON.stringify(evt.caption, null, 2), `${P}sample.samples[${orig}].prompt`);
            setStatus(st => ({ ...st, [orig]: 'done' }));
          } else setStatus(st => ({ ...st, [orig]: 'failed' }));
          const next = order[evt.index + 1];
          if (next !== undefined) setStatus(st => (st[next] === 'queued' ? { ...st, [next]: 'running' } : st));
        } catch {
          /* a partial or non-JSON line */
        }
      }
    };
    let final: any = null;
    try {
      const res = await fetch(url(e.server, '/v1/scripts'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...(e.server.token ? { Authorization: `Bearer ${e.server.token}` } : {}) },
        body: JSON.stringify({
          script: 'upsample_ideogram4_caption.py',
          stream: true,
          args: {
            prompts: JSON.stringify(submitted.map(i => ({ prompt: i.prompt, aspect_ratio: i.aspectRatio }))),
            stream: true,
            temperature: 0.7,
            quantize: true,
            ...(creative ? { creative: true } : {}),
            ...(instructions.trim() ? { instructions: instructions.trim() } : {}),
          },
        }),
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status} ${await res.text().catch(() => '')}`);
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      for (;;) {
        const { value, done: end } = await reader.read();
        if (end) break;
        buf += dec.decode(value, { stream: true });
        let nl: number;
        while ((nl = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          try {
            const ev = JSON.parse(line);
            if (ev.type === 'stdout' && ev.data) onStdout(ev.data);
            if (ev.type === 'stderr' && ev.data) append(ev.data);
            if (ev.type === 'exit' || ev.type === 'error') final = ev;
          } catch {
            /* keep streaming */
          }
        }
      }
      if (!(final?.type === 'exit' && final.ok === true)) {
        setFailed(true);
        if (final?.type === 'error' && final.message) append(`\n${final.message}\n`);
        else if (final?.timedOut) append('\nScript timed out.\n');
        else if (final?.type === 'exit') append(`\nScript exited with code ${final.exitCode}.\n`);
      }
    } catch (err) {
      setFailed(true);
      append(`\n${err instanceof Error ? err.message : String(err)}\n`);
    } finally {
      setStatus(st => Object.fromEntries(Object.entries(st).map(([k, v]) => [k, v === 'running' || v === 'queued' ? 'failed' : v])));
      setRunning(false);
      setDone(true);
    }
  };

  const icon = (st?: RowStatus) =>
    st === 'done' ? (
      <Check size={14} className="tone-ok" />
    ) : st === 'failed' ? (
      <X size={14} className="tone-danger" />
    ) : st ? (
      <Loader2 size={14} className={st === 'running' ? 'spin' : 'muted'} />
    ) : null;

  return (
    <Dialog
      title="Upsample prompts"
      wide
      onClose={() => !running && onClose()}
      footer={
        <>
          <button className="btn" disabled={running} onClick={onClose}>
            {done ? 'Close' : 'Cancel'}
          </button>
          <button className="btn btn-primary" disabled={running || !count || !e.server} onClick={run}>
            {running ? 'Upsampling…' : `Upsample ${count || ''}`.trim()}
          </button>
        </>
      }
    >
      <div className="ed-tool">
        <div className="callout callout-warn">
          <AlertTriangle size={16} />
          <p>This loads a model on the GPU server and needs about 13 GB of free VRAM: run it while nothing is training there.</p>
        </div>
        {!e.server && <p className="muted">Needs a GPU server: pick the server this run trains on first.</p>}
        <p className="muted">
          {running
            ? 'Upsampling… keep this open.'
            : done
              ? failed
                ? 'Finished with errors: see the log.'
                : 'Done. Each caption replaced its prompt.'
              : `Turn prompts into structured Ideogram captions. ${count}/${items.length} selected.`}
        </p>
        <div className="row">
          <button className="btn btn-sm" disabled={running} onClick={() => setSelected(Object.fromEntries(items.map(i => [i.index, true])))}>
            Select all
          </button>
          <button className="btn btn-sm" disabled={running} onClick={() => setSelected({})}>
            Select none
          </button>
        </div>
        <ul className="ed-tool-list">
          {items.map(i => (
            <li key={i.index}>
              <label className="check">
                <input type="checkbox" disabled={running} checked={!!selected[i.index]} onChange={() => setSelected(x => ({ ...x, [i.index]: !x[i.index] }))} />
                <span className="ellipsis">
                  #{i.index + 1} · {i.aspectRatio} · {i.prompt}
                </span>
              </label>
              {icon(status[i.index])}
            </li>
          ))}
        </ul>
        <label className="check">
          <input type="checkbox" disabled={running} checked={creative} onChange={ev => setCreative(ev.target.checked)} />
          <span>Creative (adds more of its own detail)</span>
        </label>
        <label className="field">
          <span>Extra instructions</span>
          <textarea rows={2} disabled={running} value={instructions} onChange={ev => setInstructions(ev.target.value)} placeholder="Optional, for every prompt" />
        </label>
        {log && (
          <pre ref={logRef} className="code-block ed-tool-log">
            {log}
          </pre>
        )}
      </div>
    </Dialog>
  );
}

// ---- caption and boxes ----

type Box = [number, number, number, number]; // y1, x1, y2, x2 in 0..1000

function parse(text: string): any {
  try {
    const d = JSON.parse(text.trim());
    return d && typeof d === 'object' && typeof d.compositional_deconstruction === 'object' ? d : null;
  } catch {
    return null;
  }
}

const seed = (high: string) => ({
  high_level_description: high.trim(),
  style_description: { aesthetics: '', lighting: '', photo: '', medium: '' },
  compositional_deconstruction: { background: '', elements: [] as any[] },
});

const hue = (i: number) => (i * 137.508) % 360;
const clampBox = (b: number[]): Box => {
  const c = (n: number) => Math.max(0, Math.min(1000, Math.round(n)));
  const [y1, x1, y2, x2] = b.map(c);
  return [Math.min(y1, y2), Math.min(x1, x2), Math.max(y1, y2), Math.max(x1, x2)];
};

export function BoxEditorDialog({ index, onClose }: { index: number; onClose: () => void }) {
  const e = useEditor();
  const s = e.cfg.config.process[0].sample ?? {};
  const sample = (s.samples ?? [])[index] ?? {};
  const aspect = toAspectRatio(sample.width || s.width, sample.height || s.height);
  const [text, setText] = useState<string>(String(sample.prompt ?? ''));
  const [sel, setSel] = useState<number | null>(null);
  const [drawing, setDrawing] = useState(false);
  const [raw, setRaw] = useState(false);
  const data = useMemo(() => parse(text), [text]);
  const elements: any[] = data?.compositional_deconstruction?.elements ?? [];
  const area = useRef<HTMLDivElement>(null);
  const drag = useRef<{ mode: 'move' | 'resize' | 'draw'; i: number; start: [number, number]; box: Box } | null>(null);
  const [draft, setDraft] = useState<Box | null>(null);

  const write = (fn: (d: any) => void) => {
    const d = parse(text);
    if (!d) return;
    fn(d);
    setText(JSON.stringify(d, null, 2));
  };
  const save = () => {
    e.set(text, `${P}sample.samples[${index}].prompt`);
    onClose();
  };
  const point = (ev: RPointerEvent): [number, number] => {
    const r = area.current!.getBoundingClientRect();
    return [((ev.clientY - r.top) / r.height) * 1000, ((ev.clientX - r.left) / r.width) * 1000];
  };
  const down = (ev: RPointerEvent, mode: 'move' | 'resize' | 'draw', i = -1) => {
    ev.stopPropagation();
    (ev.target as Element).setPointerCapture?.(ev.pointerId);
    const p = point(ev);
    const box: Box = i >= 0 ? (elements[i].bbox as Box) : [p[0], p[1], p[0], p[1]];
    drag.current = { mode, i, start: p, box };
    if (i >= 0) setSel(i);
  };
  const move = (ev: RPointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const p = point(ev);
    const dy = p[0] - d.start[0];
    const dx = p[1] - d.start[1];
    if (d.mode === 'draw') return setDraft(clampBox([d.start[0], d.start[1], p[0], p[1]]));
    const [y1, x1, y2, x2] = d.box;
    let next: number[];
    if (d.mode === 'move') {
      const h = y2 - y1;
      const w = x2 - x1;
      const ny = Math.max(0, Math.min(1000 - h, y1 + dy));
      const nx = Math.max(0, Math.min(1000 - w, x1 + dx));
      next = [ny, nx, ny + h, nx + w];
    } else next = [y1, x1, y2 + dy, x2 + dx];
    write(dd => {
      dd.compositional_deconstruction.elements[d.i].bbox = clampBox(next);
    });
  };
  const up = () => {
    const d = drag.current;
    drag.current = null;
    if (d?.mode === 'draw' && draft && draft[2] - draft[0] > 8 && draft[3] - draft[1] > 8) {
      write(dd => {
        dd.compositional_deconstruction.elements.push({ type: 'obj', bbox: draft, desc: '' });
      });
      setSel(elements.length);
      setDrawing(false);
    }
    setDraft(null);
  };
  const [aw, ah] = aspect === 'auto' ? [1, 1] : aspect.split(':').map(Number);

  return (
    <Dialog
      title={`Prompt ${index + 1}: caption and boxes`}
      wide
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose}>
            Cancel
          </button>
          <button className="btn btn-primary" onClick={save}>
            Apply
          </button>
        </>
      }
    >
      <div className="ed-boxes">
        <div className="ed-boxes-stage">
          <div
            ref={area}
            className={`ed-boxes-area${drawing ? ' is-drawing' : ''}`}
            style={{ aspectRatio: `${aw} / ${ah}` }}
            onPointerDown={ev => drawing && data && down(ev, 'draw')}
            onPointerMove={move}
            onPointerUp={up}
          >
            {!data && <span className="muted ed-boxes-empty">A layout preview. Make the prompt a structured caption to place boxes.</span>}
            {elements.map((el, i) => {
              const b = el?.bbox;
              if (!Array.isArray(b) || b.length !== 4) return null;
              const [y1, x1, y2, x2] = b;
              return (
                <div
                  key={i}
                  className={`ed-box${sel === i ? ' is-selected' : ''}`}
                  style={{ top: `${y1 / 10}%`, left: `${x1 / 10}%`, height: `${(y2 - y1) / 10}%`, width: `${(x2 - x1) / 10}%`, borderColor: `hsl(${hue(i)} 80% 60%)` }}
                  onPointerDown={ev => down(ev, 'move', i)}
                >
                  <span className="ed-box-tag" style={{ background: `hsl(${hue(i)} 80% 60%)` }}>
                    {i + 1}
                  </span>
                  <span className="ed-box-handle" onPointerDown={ev => down(ev, 'resize', i)} />
                </div>
              );
            })}
            {draft && (
              <div className="ed-box is-draft" style={{ top: `${draft[0] / 10}%`, left: `${draft[1] / 10}%`, height: `${(draft[2] - draft[0]) / 10}%`, width: `${(draft[3] - draft[1]) / 10}%` }} />
            )}
          </div>
          <p className="muted">
            {aspect} · drag a box to move it, its corner to resize{drawing ? ' · drag on the preview to draw' : ''}
          </p>
        </div>
        <div className="ed-boxes-side">
          {!data ? (
            <>
              <label className="field">
                <span>Prompt</span>
                <textarea rows={8} value={text} onChange={ev => setText(ev.target.value)} />
              </label>
              <button className="btn btn-sm" onClick={() => setText(JSON.stringify(seed(text), null, 2))}>
                <SquareDashed size={14} /> Make it a structured caption
              </button>
            </>
          ) : raw ? (
            <label className="field">
              <span>Caption JSON</span>
              <textarea rows={18} className="mono" value={text} onChange={ev => setText(ev.target.value)} />
            </label>
          ) : (
            <CaptionFields data={data} write={write} sel={sel} setSel={setSel} drawing={drawing} setDrawing={setDrawing} />
          )}
          {data && (
            <button className="btn btn-sm btn-ghost" onClick={() => setRaw(r => !r)}>
              {raw ? 'Back to fields' : 'Edit the JSON'}
            </button>
          )}
        </div>
      </div>
    </Dialog>
  );
}

// ---- the structured caption's fields (upstream's IdeogramCaptionSidebar.tsx) ----

/** Official medium tokens; `photograph` uses the `photo` style key, every other one `art_style`. */
const MEDIUMS = ['photograph', 'illustration', '3d_render', 'painting', 'graphic_design'];

function canonMedium(m: string): string {
  const key = (m || '').trim().replace(/\.+$/, '').trim().toLowerCase();
  const aliases: Record<string, string> = {
    photograph: 'photograph',
    photo: 'photograph',
    illustration: 'illustration',
    '3d render': '3d_render',
    '3d_render': '3d_render',
    '3d-render': '3d_render',
    '3drender': '3d_render',
    render: '3d_render',
    '3d': '3d_render',
    painting: 'painting',
    'graphic design': 'graphic_design',
    graphic_design: 'graphic_design',
    'graphic-design': 'graphic_design',
    graphic: 'graphic_design',
  };
  return aliases[key] ?? (m || '').trim();
}

/** An unknown (empty or custom) medium counts as a photo, as upstream does. */
const isPhotoMedium = (m: string) => {
  const c = canonMedium(m);
  return c === 'photograph' || !MEDIUMS.includes(c);
};

function toHex6(c: string): string {
  const v = (c || '').trim();
  if (/^#[0-9a-fA-F]{6}$/.test(v)) return '#' + v.slice(1).toUpperCase();
  if (/^#[0-9a-fA-F]{3}$/.test(v))
    return (
      '#' +
      v
        .slice(1)
        .split('')
        .map(ch => ch + ch)
        .join('')
        .toUpperCase()
    );
  return '#000000';
}

const clamp1000 = (n: number) => Math.max(0, Math.min(1000, Math.round(Number.isNaN(n) ? 0 : n)));

function Palette({ colors, max, onChange }: { colors: string[]; max: number; onChange: (c: string[]) => void }) {
  return (
    <div className="ed-palette">
      {colors.map((c, i) => (
        <span key={i} className="ed-swatch">
          <input type="color" value={toHex6(c)} aria-label={`Colour ${i + 1}`} onChange={e => onChange(colors.map((x, j) => (j === i ? toHex6(e.target.value) : x)))} />
          <input className="mono" value={c} aria-label={`Colour ${i + 1} value`} spellCheck={false} onChange={e => onChange(colors.map((x, j) => (j === i ? e.target.value : x)))} />
          <button type="button" className="btn btn-icon btn-ghost" aria-label="Remove colour" onClick={() => onChange(colors.filter((_, j) => j !== i))}>
            <X size={12} />
          </button>
        </span>
      ))}
      {colors.length < max && (
        <button type="button" className="btn btn-sm" onClick={() => onChange([...colors, '#808080'])}>
          <Plus size={12} /> Colour
        </button>
      )}
    </div>
  );
}

function MediumPick({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const canon = canonMedium(value);
  const known = MEDIUMS.includes(canon);
  const [custom, setCustom] = useState(!known && value.trim() !== '');
  const showCustom = custom || (!known && value.trim() !== '');
  return (
    <label className="field">
      <span>Medium</span>
      <select
        value={showCustom ? '__custom__' : canon}
        onChange={e => {
          if (e.target.value === '__custom__') setCustom(true);
          else {
            setCustom(false);
            onChange(e.target.value);
          }
        }}
      >
        {MEDIUMS.map(m => (
          <option key={m} value={m}>
            {m}
          </option>
        ))}
        <option value="__custom__">Custom…</option>
      </select>
      {showCustom && <input value={value} placeholder="custom medium" spellCheck={false} onChange={e => onChange(e.target.value)} />}
    </label>
  );
}

function CaptionFields({
  data,
  write,
  sel,
  setSel,
  drawing,
  setDrawing,
}: {
  data: any;
  write: (fn: (d: any) => void) => void;
  sel: number | null;
  setSel: (i: number | null) => void;
  drawing: boolean;
  setDrawing: (f: (x: boolean) => boolean) => void;
}) {
  const style = data.style_description || {};
  const elements: any[] = data.compositional_deconstruction?.elements ?? [];
  const setStyle = (fn: (sd: any) => void) =>
    write(d => {
      const sd = { ...(d.style_description || {}) };
      fn(sd);
      d.style_description = sd;
    });
  const photo = isPhotoMedium(style.medium ?? '');
  const render = (photo ? style.photo : style.art_style) ?? style.photo ?? style.art_style ?? '';
  const setEl = (i: number, fn: (el: any) => void) =>
    write(d => {
      const el = d.compositional_deconstruction?.elements?.[i];
      if (el) fn(el);
    });
  return (
    <>
      <label className="field">
        <span>High-level description</span>
        <textarea rows={3} value={data.high_level_description ?? ''} placeholder="One sentence about the whole image" onChange={ev => write(d => (d.high_level_description = ev.target.value))} />
      </label>
      <fieldset className="ed-cap-group">
        <legend>Style</legend>
        <label className="field">
          <span>Aesthetics</span>
          <input value={style.aesthetics ?? ''} onChange={e => setStyle(sd => (sd.aesthetics = e.target.value))} />
        </label>
        <label className="field">
          <span>Lighting</span>
          <input value={style.lighting ?? ''} onChange={e => setStyle(sd => (sd.lighting = e.target.value))} />
        </label>
        <MediumPick
          value={style.medium ?? ''}
          onChange={v =>
            setStyle(sd => {
              // a medium on the other branch moves the render text between photo and art_style
              const was = isPhotoMedium(sd.medium ?? '');
              const now = isPhotoMedium(v);
              sd.medium = v;
              if (was !== now) {
                const val = sd.photo ?? sd.art_style ?? '';
                delete sd.photo;
                delete sd.art_style;
                sd[now ? 'photo' : 'art_style'] = val;
              }
            })
          }
        />
        <label className="field">
          <span>{photo ? 'Photo (camera, film)' : 'Art style (rendering technique)'}</span>
          <input
            value={render}
            placeholder={photo ? '35mm film still, shallow depth of field' : 'flat vector, clean edges'}
            onChange={e =>
              setStyle(sd => {
                if (isPhotoMedium(sd.medium ?? '')) {
                  sd.photo = e.target.value;
                  delete sd.art_style;
                } else {
                  sd.art_style = e.target.value;
                  delete sd.photo;
                }
              })
            }
          />
        </label>
        <div className="field">
          <span>Colour palette (up to 16)</span>
          <Palette
            colors={Array.isArray(style.color_palette) ? style.color_palette : []}
            max={16}
            onChange={cols =>
              setStyle(sd => {
                if (cols.length) sd.color_palette = cols;
                else delete sd.color_palette;
              })
            }
          />
        </div>
      </fieldset>
      <label className="field">
        <span>Background</span>
        <textarea
          rows={2}
          value={data.compositional_deconstruction?.background ?? ''}
          onChange={ev =>
            write(d => {
              d.compositional_deconstruction = { ...(d.compositional_deconstruction || {}), background: ev.target.value };
            })
          }
        />
      </label>
      <div className="ed-items-head">
        <span className="ed-items-label">Elements ({elements.length})</span>
        <span className="row">
          <button
            className="btn btn-sm"
            onClick={() => {
              write(d => {
                d.compositional_deconstruction = d.compositional_deconstruction || {};
                d.compositional_deconstruction.elements = [...(d.compositional_deconstruction.elements || []), { type: 'obj', desc: '' }];
              });
              setSel(elements.length);
            }}
          >
            <Plus size={14} /> Element
          </button>
          <button className={`btn btn-sm${drawing ? ' btn-primary' : ''}`} onClick={() => setDrawing(x => !x)}>
            <SquareDashed size={14} /> {drawing ? 'Drawing…' : 'Draw a box'}
          </button>
        </span>
      </div>
      <ul className="ed-elements">
        {elements.map((el, i) => {
          const isText = el.type === 'text';
          const bbox: number[] | null = Array.isArray(el.bbox) && el.bbox.length === 4 ? el.bbox : null;
          return (
            <li key={i} className={sel === i ? 'is-selected' : ''} onClick={() => setSel(i)}>
              <div className="ed-element-head">
                <span className="ed-box-tag" style={{ background: `hsl(${hue(i)} 80% 60%)` }}>
                  {i + 1}
                </span>
                <select value={isText ? 'text' : 'obj'} aria-label="Element type" onChange={ev => setEl(i, e => (e.type = ev.target.value))}>
                  <option value="obj">Object</option>
                  <option value="text">Text</option>
                </select>
                <button
                  className="btn btn-icon btn-ghost"
                  aria-label={`Remove element ${i + 1}`}
                  onClick={ev => {
                    ev.stopPropagation();
                    write(d => {
                      d.compositional_deconstruction.elements.splice(i, 1);
                    });
                    setSel(null);
                  }}
                >
                  <Trash2 size={14} />
                </button>
              </div>
              {isText && (
                <label className="field">
                  <span>Text (rendered in the image)</span>
                  <textarea rows={2} value={el.text ?? ''} onChange={ev => setEl(i, e => (e.text = ev.target.value))} />
                </label>
              )}
              <label className="field">
                <span>Description</span>
                <textarea rows={2} value={el.desc ?? ''} onChange={ev => setEl(i, e => (e.desc = ev.target.value))} />
              </label>
              <div className="field">
                <span className="ed-element-row">
                  Box{bbox ? '' : ' (none)'}
                  {bbox ? (
                    <button type="button" className="link-button" onClick={() => setEl(i, e => delete e.bbox)}>
                      remove
                    </button>
                  ) : (
                    <button type="button" className="link-button" onClick={() => setEl(i, e => (e.bbox = [250, 250, 750, 750]))}>
                      add a box
                    </button>
                  )}
                </span>
                {bbox && (
                  <div className="ed-bbox">
                    {['y1', 'x1', 'y2', 'x2'].map((lbl, k) => (
                      <label key={lbl}>
                        <span className="muted">{lbl}</span>
                        <NumberInput
                          min={0}
                          max={1000}
                          integer
                          clamp
                          fallback={0}
                          value={bbox[k]}
                          onValue={v =>
                            setEl(i, e => {
                              const bb = [...e.bbox];
                              bb[k] = clamp1000(v);
                              e.bbox = bb;
                            })
                          }
                        />
                      </label>
                    ))}
                  </div>
                )}
              </div>
              <div className="field">
                <span>Colours (up to 5)</span>
                <Palette
                  colors={Array.isArray(el.color_palette) ? el.color_palette : []}
                  max={5}
                  onChange={cols =>
                    setEl(i, e => {
                      if (cols.length) e.color_palette = cols;
                      else delete e.color_palette;
                    })
                  }
                />
              </div>
            </li>
          );
        })}
      </ul>
    </>
  );
}
