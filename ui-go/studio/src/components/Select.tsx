// A dropdown in the studio's own style, in place of <select> (whose open list
// is the browser's and looks like it). It takes the same children (<option>,
// <optgroup>) and calls onChange with { target: { value } }, so a <select>
// becomes a <Select> with nothing else changed. The list opens in a portal,
// so dialogs and scrolling panels never clip it.
import { Check, ChevronDown, Search } from 'lucide-react';
import { Children, isValidElement, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactElement, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

/** Lists longer than this get a filter box at the top. */
const FILTER_FROM = 10;

type Opt = { value: string; label: ReactNode; text: string; disabled: boolean; group?: string };
type OptionProps = { value?: string | number; children?: ReactNode; disabled?: boolean };

/** The text of a node, for type-ahead and the closed button's title. */
function textOf(n: ReactNode): string {
  if (n == null || typeof n === 'boolean') return '';
  if (typeof n === 'string' || typeof n === 'number') return String(n);
  if (Array.isArray(n)) return n.map(textOf).join('');
  if (isValidElement(n)) return textOf((n.props as { children?: ReactNode }).children);
  return '';
}

function collect(children: ReactNode, group: string | undefined, out: Opt[]) {
  Children.forEach(children, c => {
    if (!isValidElement(c)) return;
    const el = c as ReactElement<OptionProps & { label?: string }>;
    if (el.type === 'optgroup') return collect(el.props.children, el.props.label, out);
    if (el.type === 'option') {
      const value = el.props.value != null ? String(el.props.value) : textOf(el.props.children);
      out.push({ value, label: el.props.children, text: textOf(el.props.children), disabled: !!el.props.disabled, group });
      return;
    }
    // fragments and arrays of options
    collect((el.props as { children?: ReactNode }).children, group, out);
  });
}

export function Select({
  value,
  onChange,
  children,
  disabled,
  id,
  className,
  title,
  'aria-label': ariaLabel,
}: {
  value: string | number;
  onChange: (e: { target: { value: string } }) => void;
  children: ReactNode;
  disabled?: boolean;
  id?: string;
  className?: string;
  title?: string;
  'aria-label'?: string;
}) {
  const opts = useMemo(() => {
    const out: Opt[] = [];
    collect(children, undefined, out);
    return out;
  }, [children]);
  const current = String(value);
  const sel = opts.find(o => o.value === current);
  const [open, setOpen] = useState(false);
  const [hi, setHi] = useState(-1);
  const [pos, setPos] = useState<{ left: number; top: number; width: number; maxHeight: number; up: boolean } | null>(null);
  const btn = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const typed = useRef({ s: '', t: 0 });
  const listId = useId();
  // a long list gets a box to type in: only the options containing it show
  const filterable = opts.length > FILTER_FROM;
  const [q, setQ] = useState('');
  const filter = useRef<HTMLInputElement>(null);
  const shown = useMemo(() => {
    const t = q.trim().toLowerCase();
    return opts.map((o, i) => (!t || o.text.toLowerCase().includes(t) || (o.group ?? '').toLowerCase().includes(t) ? i : -1)).filter(i => i >= 0);
  }, [opts, q]);

  const place = () => {
    const r = btn.current?.getBoundingClientRect();
    if (!r) return;
    const below = window.innerHeight - r.bottom - 8;
    const above = r.top - 8;
    const up = below < 200 && above > below;
    setPos({ left: r.left, top: up ? r.top - 4 : r.bottom + 4, width: r.width, maxHeight: Math.max(120, Math.min(320, up ? above : below)), up });
  };
  useLayoutEffect(() => {
    if (open) place();
    else setQ('');
  }, [open]);
  useEffect(() => {
    if (open && filterable) filter.current?.focus();
  }, [open, filterable]);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node;
      if (!btn.current?.contains(t) && !list.current?.contains(t)) setOpen(false);
    };
    const onMove = () => place();
    window.addEventListener('mousedown', onDown);
    window.addEventListener('resize', onMove);
    window.addEventListener('scroll', onMove, true);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('resize', onMove);
      window.removeEventListener('scroll', onMove, true);
    };
  }, [open]);
  // the highlighted row stays in view
  useEffect(() => {
    if (open && hi >= 0) list.current?.querySelector<HTMLElement>(`[data-i="${hi}"]`)?.scrollIntoView({ block: 'nearest' });
  }, [open, hi]);

  const show = () => {
    if (disabled) return;
    setHi(
      Math.max(
        0,
        opts.findIndex(o => o.value === current),
      ),
    );
    setOpen(true);
  };
  const pick = (i: number) => {
    const o = opts[i];
    if (!o || o.disabled) return;
    setOpen(false);
    btn.current?.focus();
    if (o.value !== current) onChange({ target: { value: o.value } });
  };
  // the next enabled option among those shown
  const step = (from: number, d: number) => {
    const at = shown.indexOf(from);
    for (let j = (at < 0 ? (d > 0 ? -1 : shown.length) : at) + d; j >= 0 && j < shown.length; j += d) if (!opts[shown[j]].disabled) return shown[j];
    return from;
  };
  const onFilter = (text: string) => {
    setQ(text);
    const t = text.trim().toLowerCase();
    const first = opts.findIndex(o => !o.disabled && (!t || o.text.toLowerCase().includes(t) || (o.group ?? '').toLowerCase().includes(t)));
    setHi(first);
  };
  const onFilterKey = (e: React.KeyboardEvent) => {
    const k = e.key;
    if (k === 'Escape') {
      e.preventDefault();
      setOpen(false);
      btn.current?.focus();
    } else if (k === 'Tab') {
      setOpen(false);
    } else if (k === 'ArrowDown' || k === 'ArrowUp') {
      e.preventDefault();
      setHi(h => step(h, k === 'ArrowDown' ? 1 : -1));
    } else if (k === 'Enter') {
      e.preventDefault();
      if (shown.includes(hi)) pick(hi);
    }
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (disabled) return;
    const k = e.key;
    if (!open) {
      if (k === 'ArrowDown' || k === 'ArrowUp' || k === 'Enter' || k === ' ') {
        e.preventDefault();
        show();
      }
      return;
    }
    if (k === 'Escape' || k === 'Tab') {
      if (k === 'Escape') e.preventDefault();
      setOpen(false);
    } else if (k === 'ArrowDown') {
      e.preventDefault();
      setHi(h => step(h, 1));
    } else if (k === 'ArrowUp') {
      e.preventDefault();
      setHi(h => step(h, -1));
    } else if (k === 'Home' || k === 'End') {
      e.preventDefault();
      setHi(k === 'Home' ? step(-1, 1) : step(opts.length, -1));
    } else if (k === 'Enter' || k === ' ') {
      e.preventDefault();
      pick(hi);
    } else if (k.length === 1) {
      // type-ahead: the next option starting with what was typed
      const now = Date.now();
      typed.current = { s: (now - typed.current.t < 700 ? typed.current.s : '') + k.toLowerCase(), t: now };
      const s = typed.current.s;
      const at = opts.findIndex((o, i) => i > (s.length > 1 ? hi - 1 : hi) && !o.disabled && o.text.toLowerCase().startsWith(s));
      const i = at >= 0 ? at : opts.findIndex(o => !o.disabled && o.text.toLowerCase().startsWith(s));
      if (i >= 0) setHi(i);
    }
  };

  let lastGroup: string | undefined;
  return (
    <>
      <button
        ref={btn}
        type="button"
        id={id}
        className={className ? `select ${className}` : 'select'}
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        aria-label={ariaLabel}
        title={title ?? sel?.text}
        disabled={disabled}
        onClick={() => (open ? setOpen(false) : show())}
        onKeyDown={onKey}
      >
        <span className="select-value">{sel ? sel.label : <span className="select-placeholder">Choose…</span>}</span>
        <ChevronDown className="select-chevron" aria-hidden />
      </button>
      {open &&
        pos &&
        createPortal(
          <ul
            ref={list}
            id={listId}
            role="listbox"
            className={pos.up ? 'select-pop is-up' : 'select-pop'}
            style={{ left: pos.left, top: pos.top, minWidth: pos.width, maxHeight: pos.maxHeight }}
            onMouseDown={e => e.target !== filter.current && e.preventDefault()}
          >
            {filterable && (
              <li role="presentation" className="select-filter">
                <Search aria-hidden />
                <input
                  ref={filter}
                  value={q}
                  onChange={e => onFilter(e.target.value)}
                  onKeyDown={onFilterKey}
                  placeholder="Type to filter"
                  aria-label="Filter the options"
                  aria-controls={listId}
                  spellCheck={false}
                  autoComplete="off"
                />
              </li>
            )}
            {filterable && !shown.length && (
              <li role="presentation" className="select-none">
                No match for “{q.trim()}”
              </li>
            )}
            {shown.map(i => {
              const o = opts[i];
              const head = o.group && o.group !== lastGroup ? o.group : null;
              lastGroup = o.group;
              return (
                <li key={`${o.group ?? ''}:${o.value}:${i}`} role="presentation">
                  {head && <p className="select-group">{head}</p>}
                  <div
                    role="option"
                    data-i={i}
                    aria-selected={o.value === current}
                    aria-disabled={o.disabled || undefined}
                    className={['select-opt', i === hi && 'is-hi', o.value === current && 'is-on', o.disabled && 'is-off'].filter(Boolean).join(' ')}
                    onMouseEnter={() => !o.disabled && setHi(i)}
                    onClick={() => pick(i)}
                  >
                    <span>{o.label}</span>
                    {o.value === current && <Check aria-hidden />}
                  </div>
                </li>
              );
            })}
          </ul>,
          document.body,
        )}
    </>
  );
}
