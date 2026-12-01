// Inputs for the job editor. Each field knows the config paths it writes, so
// it can show "changed from the baseline" with a reset, hide itself for the
// search and the "changed only" filter, and open upstream's help text.
import { CircleHelp, RotateCcw } from 'lucide-react';
import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { getDoc, type ConfigDoc, type GroupedSelectOption, type SelectOption, type SetConfig } from 'virtual:aitk-upstream';
import type { JobConfig, Server } from '../../lib/api';
import { Dialog } from '../Dialog';
import { Select } from '../Select';
import { at, clone, sameValue, type SectionId } from './state';

export interface EditorCtx {
  cfg: JobConfig;
  set: SetConfig;
  baseline: JobConfig | null;
  baselineLabel: string;
  query: string;
  changedOnly: boolean;
  readOnly: boolean;
  /** why a path is not editable here (the wizard owns it), or null */
  locked: (path: string) => string | null;
  /** the GPU server uploads and datasets come from, when there is one */
  server: Server | null;
  datasets: { value: string; label: string }[];
  /** a required field reports whether it is empty (upstream's form blocks saving on any) */
  report: (key: string, missing: boolean) => void;
}

export const Ctx = createContext<EditorCtx>(null as unknown as EditorCtx);
export const useEditor = () => useContext(Ctx);

/** Set by EditorSection: whether its own title matches the search (then every field shows). */
export const SectionMatch = createContext<{ id: SectionId; titleMatches: boolean }>({ id: 'other', titleMatches: false });

const textOf = (n: ReactNode): string => (typeof n === 'string' || typeof n === 'number' ? String(n) : Array.isArray(n) ? n.map(textOf).join('') : '');

export function useFieldState(paths: string[], label: ReactNode, extra = '') {
  const e = useEditor();
  const sec = useContext(SectionMatch);
  const changed = !!e.baseline && paths.some(p => !sameValue(at(e.baseline, p), at(e.cfg, p)));
  const q = e.query.trim().toLowerCase();
  const matches = !q || sec.titleMatches || `${textOf(label)} ${extra} ${paths.join(' ')}`.toLowerCase().includes(q);
  const visible = matches && (!e.changedOnly || changed);
  const reset = () => {
    for (const p of paths) e.set(clone(at(e.baseline, p)), p);
  };
  const lockedWhy = paths.map(e.locked).find(Boolean) ?? null;
  return { changed, visible, reset, lockedWhy, disabled: e.readOnly || !!lockedWhy };
}

/** Upstream marks these inputs `required`: an empty one is reported to the editor and shown on the field. */
function useRequired(key: string, missing: boolean) {
  const { report } = useEditor();
  useEffect(() => {
    report(key, missing);
    return () => report(key, false);
  }, [key, missing, report]);
}

const isEmpty = (v: unknown) => v == null || (typeof v === 'string' && v.trim() === '') || (typeof v === 'number' && Number.isNaN(v));

export function DocButton({ docKey, doc }: { docKey?: string; doc?: ConfigDoc }) {
  const d = doc ?? (docKey ? getDoc(docKey) : null);
  const [open, setOpen] = useState(false);
  if (!d) return null;
  return (
    <>
      <button type="button" className="ed-help" aria-label="About this setting" title="About this setting" onClick={() => setOpen(true)}>
        <CircleHelp size={14} />
      </button>
      {open && (
        <Dialog title={d.title} onClose={() => setOpen(false)}>
          <div className="up-prose">{d.description}</div>
        </Dialog>
      )}
    </>
  );
}

/** Label row + control + changed dot / reset. `paths` are the setter paths it writes. */
export function Field({
  label,
  paths,
  docKey,
  doc,
  hint,
  wide,
  children,
  search = '',
  missing = false,
}: {
  label: ReactNode;
  paths: string[];
  docKey?: string;
  doc?: ConfigDoc;
  hint?: ReactNode;
  wide?: boolean;
  children: ReactNode;
  search?: string;
  missing?: boolean;
}) {
  const e = useEditor();
  const f = useFieldState(paths, label, search);
  if (!f.visible) return null;
  return (
    <div className={`ed-field${wide ? ' ed-wide' : ''}${f.changed ? ' is-changed' : ''}${missing ? ' is-missing' : ''}`} data-missing={missing || undefined}>
      <div className="ed-label">
        {f.changed && <span className="ed-dot" aria-label={`Changed from ${e.baselineLabel}`} title={`Changed from ${e.baselineLabel}`} />}
        <span>{label}</span>
        <DocButton docKey={docKey} doc={doc} />
        {f.changed && !f.disabled && (
          <button type="button" className="ed-reset" onClick={f.reset} title={`Back to ${e.baselineLabel}: ${fmt(paths.map(p => at(e.baseline, p)))}`}>
            <RotateCcw size={12} />
            <span>Reset</span>
          </button>
        )}
      </div>
      {children}
      {missing ? <small className="field-error">Required.</small> : f.lockedWhy ? <small className="muted">{f.lockedWhy}</small> : hint ? <small className="muted">{hint}</small> : null}
    </div>
  );
}

const fmt = (vals: unknown[]) =>
  vals
    .map(v => (v === undefined ? 'not set' : typeof v === 'string' ? v || '(empty)' : JSON.stringify(v)))
    .join(', ')
    .slice(0, 120);

// ---- controls (each one a Field) ----

type Common = { label: ReactNode; path: string; docKey?: string; doc?: ConfigDoc; hint?: ReactNode; wide?: boolean; paths?: string[]; required?: boolean };

const pathsOf = (p: Common) => p.paths ?? [p.path];

export function TextField(p: Common & { placeholder?: string; onChange?: (v: string) => void; emptyAs?: null | undefined | ''; value?: string }) {
  const e = useEditor();
  const f = useFieldState(pathsOf(p), p.label);
  const v = p.value ?? at(e.cfg, p.path) ?? '';
  const missing = !!p.required && !f.lockedWhy && !e.readOnly && isEmpty(v);
  useRequired(p.path, missing);
  return (
    <Field {...p} paths={pathsOf(p)} missing={missing}>
      <input
        value={v}
        placeholder={p.placeholder}
        disabled={f.disabled}
        onChange={ev => {
          const val = ev.target.value;
          if (p.onChange) return p.onChange(val);
          e.set(val.trim() === '' && p.emptyAs !== '' ? p.emptyAs : val, p.path);
        }}
      />
    </Field>
  );
}

export function AreaField(p: Common & { placeholder?: string; rows?: number; onChange?: (v: string) => void; value?: string }) {
  const e = useEditor();
  const f = useFieldState(pathsOf(p), p.label);
  const v = p.value ?? at(e.cfg, p.path) ?? '';
  const missing = !!p.required && !f.lockedWhy && !e.readOnly && isEmpty(v);
  useRequired(p.path, missing);
  return (
    <Field {...p} paths={pathsOf(p)} missing={missing}>
      <textarea
        rows={p.rows ?? 3}
        value={p.value ?? at(e.cfg, p.path) ?? ''}
        placeholder={p.placeholder}
        disabled={f.disabled}
        onChange={ev => (p.onChange ? p.onChange(ev.target.value) : e.set(ev.target.value, p.path))}
      />
    </Field>
  );
}

/**
 * A number. Keeps what is typed while it is not a number yet ("0.", "1e-")
 * and writes on every valid value; empty writes `undefined` when allowEmpty.
 */
export function NumberField(
  p: Common & { placeholder?: string; min?: number; max?: number; step?: number | 'any'; allowEmpty?: boolean; onChange?: (v: number | null) => void; value?: number | null },
) {
  const e = useEditor();
  const f = useFieldState(pathsOf(p), p.label);
  const value: number | null | undefined = p.value !== undefined ? p.value : at(e.cfg, p.path);
  const [text, setText] = useState(value == null ? '' : String(value));
  useEffect(() => {
    if (value == null ? text !== '' : Number(text) !== value) setText(value == null ? '' : String(value));
    // only follow outside changes
  }, [value]);
  const write = (n: number | null) => (p.onChange ? p.onChange(n) : e.set(n ?? undefined, p.path));
  const missing = !!p.required && !f.lockedWhy && !e.readOnly && isEmpty(value);
  useRequired(p.path, missing);
  return (
    <Field {...p} paths={pathsOf(p)} missing={missing}>
      <input
        inputMode="decimal"
        value={text}
        placeholder={p.placeholder}
        disabled={f.disabled}
        onChange={ev => {
          const t = ev.target.value;
          setText(t);
          if (t.trim() === '') {
            if (p.allowEmpty) write(null);
            return;
          }
          const n = Number(t);
          if (Number.isFinite(n)) write(n);
        }}
        onBlur={() => {
          if (text.trim() === '' && !p.allowEmpty) setText(value == null ? '' : String(value));
        }}
      />
    </Field>
  );
}

export type Options = readonly (SelectOption | GroupedSelectOption)[];

function renderOptions(options: Options, current: string) {
  const flat = options.flatMap(o => ('options' in o ? o.options : [o]));
  const known = flat.some(o => o.value === current);
  return (
    <>
      {!known && current !== '' && <option value={current}>{current} (not in the list)</option>}
      {options.map(o =>
        'options' in o ? (
          <optgroup key={o.label} label={o.label}>
            {o.options.map(x => (
              <option key={x.value} value={x.value}>
                {x.label}
              </option>
            ))}
          </optgroup>
        ) : (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ),
      )}
    </>
  );
}

export function SelectField(p: Common & { options: Options; value?: string; onChange?: (v: string) => void }) {
  const e = useEditor();
  const f = useFieldState(pathsOf(p), p.label);
  const value = p.value ?? String(at(e.cfg, p.path) ?? '');
  return (
    <Field {...p} paths={pathsOf(p)} search={p.options.map(o => ('options' in o ? '' : o.label)).join(' ')}>
      <Select value={value} disabled={f.disabled} onChange={ev => (p.onChange ? p.onChange(ev.target.value) : e.set(ev.target.value, p.path))}>
        {renderOptions(p.options, value)}
      </Select>
    </Field>
  );
}

/** A select that also takes any typed value (upstream's CreatableSelectInput). */
export function CreatableField(p: Common & { options: SelectOption[] }) {
  const e = useEditor();
  const f = useFieldState(pathsOf(p), p.label);
  const value = String(at(e.cfg, p.path) ?? '');
  const id = `dl-${p.path.replace(/\W/g, '_')}`;
  return (
    <Field {...p} paths={pathsOf(p)}>
      <input list={id} value={value} disabled={f.disabled} onChange={ev => e.set(ev.target.value, p.path)} />
      <datalist id={id}>
        {p.options.map(o => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </datalist>
    </Field>
  );
}

export function CheckField(p: Common & { checked?: boolean; onChange?: (v: boolean) => void }) {
  const e = useEditor();
  const f = useFieldState(pathsOf(p), p.label);
  if (!f.visible) return null;
  const checked = p.checked ?? !!at(e.cfg, p.path);
  return (
    <div className={`ed-check${f.changed ? ' is-changed' : ''}`}>
      <label className="check">
        <input type="checkbox" checked={checked} disabled={f.disabled} onChange={ev => (p.onChange ? p.onChange(ev.target.checked) : e.set(ev.target.checked, p.path))} />
        <span>{p.label}</span>
      </label>
      <DocButton docKey={p.docKey} doc={p.doc} />
      {f.changed && <span className="ed-dot" title={`Changed from ${e.baselineLabel}`} aria-label={`Changed from ${e.baselineLabel}`} />}
      {f.changed && !f.disabled && (
        <button type="button" className="ed-reset" onClick={f.reset} title={`Back to ${e.baselineLabel}`}>
          <RotateCcw size={12} />
        </button>
      )}
      {f.lockedWhy && <small className="muted">{f.lockedWhy}</small>}
    </div>
  );
}

export function RangeField(p: Common & { min: number; max: number; step?: number; value: number; onChange: (v: number) => void; unit?: string }) {
  const f = useFieldState(pathsOf(p), p.label);
  return (
    <Field {...p} paths={pathsOf(p)}>
      <div className="ed-range">
        <input type="range" min={p.min} max={p.max} step={p.step ?? 1} value={p.value} disabled={f.disabled} onChange={ev => p.onChange(Number(ev.target.value))} />
        <span className="num">
          {p.value}
          {p.unit}
        </span>
      </div>
    </Field>
  );
}

/** A labelled cluster of checkboxes (upstream's FormGroup). Hidden when all of its children are. */
export function Group({ label, docKey, children }: { label: ReactNode; docKey?: string; children: ReactNode }) {
  return (
    <div className="ed-group">
      <div className="ed-group-label">
        <span>{label}</span>
        <DocButton docKey={docKey} />
      </div>
      <div className="ed-group-body">{children}</div>
    </div>
  );
}
