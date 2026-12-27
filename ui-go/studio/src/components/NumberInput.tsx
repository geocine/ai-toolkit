import { useEffect, useRef, useState, type InputHTMLAttributes } from 'react';

export interface NumberInputProps extends Omit<InputHTMLAttributes<HTMLInputElement>, 'type' | 'value' | 'onChange' | 'defaultValue' | 'min' | 'max' | 'step'> {
  value: number | string | undefined;
  onValue: (n: number) => void;
  min?: number;
  max?: number;
  step?: number;
  /** Committed on blur if the field is left empty or invalid. Defaults to current numeric value, else min, else 0. */
  fallback?: number;
  /** Clamp committed value to [min, max] (default: false). */
  clamp?: boolean;
  /** Round committed value to an integer (default: false). */
  integer?: boolean;
}

function decimalsOf(step: number): number {
  const s = String(step);
  const dot = s.indexOf('.');
  return dot >= 0 ? s.length - dot - 1 : 0;
}

/**
 * Controlled numeric text input that lets the user clear the field or type
 * intermediate values ("", "-", "3.") without snapping back to 0 mid-keystroke.
 * Commits valid numbers as you type and normalizes/clamps on blur; supports
 * ArrowUp/ArrowDown stepping without accidental scroll-wheel changes.
 */
export function NumberInput({ value, onValue, min, max, step, fallback, clamp = false, integer = false, onBlur, onKeyDown, ...rest }: NumberInputProps) {
  const toStr = (v: number | string | undefined) => (v === undefined || v === null ? '' : String(v));
  const [text, setText] = useState<string>(() => toStr(value));
  const lastEmitted = useRef<number | undefined>(value === '' || value === undefined || value === null ? undefined : Number(value));

  useEffect(() => {
    const num = value === '' || value === undefined || value === null ? undefined : Number(value);
    if (num !== lastEmitted.current && !(Number.isNaN(num) && Number.isNaN(lastEmitted.current))) {
      lastEmitted.current = num;
      setText(toStr(value));
    }
  }, [value]);

  const normalize = (n: number): number => {
    let v = integer ? Math.round(n) : n;
    if (clamp) {
      if (min !== undefined && v < min) v = min;
      if (max !== undefined && v > max) v = max;
    }
    return Object.is(v, -0) ? 0 : v;
  };

  const commitText = (raw: string) => {
    const trimmed = raw.trim();
    const parsed = trimmed === '' ? NaN : Number(trimmed);
    const base = Number.isFinite(parsed)
      ? parsed
      : fallback !== undefined
        ? fallback
        : typeof value === 'number' && Number.isFinite(value)
          ? value
          : min !== undefined
            ? min
            : 0;
    const final = normalize(base);
    lastEmitted.current = final;
    setText(String(final));
    onValue(final);
  };

  return (
    <input
      {...rest}
      type="text"
      data-num="1"
      inputMode={integer ? 'numeric' : 'decimal'}
      value={text}
      onChange={e => {
        const raw = e.target.value;
        setText(raw);
        const trimmed = raw.trim();
        if (trimmed === '' || trimmed === '-' || trimmed === '+' || trimmed === '.' || trimmed === '-.') return;
        const n = Number(trimmed);
        if (!Number.isFinite(n)) return;
        const v = integer ? Math.round(n) : n;
        if (clamp && ((min !== undefined && v < min) || (max !== undefined && v > max))) return;
        const clean = Object.is(v, -0) ? 0 : v;
        lastEmitted.current = clean;
        onValue(clean);
      }}
      onBlur={e => {
        commitText(e.target.value);
        onBlur?.(e);
      }}
      onKeyDown={e => {
        if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
          e.preventDefault();
          const delta = (step ?? 1) * (e.key === 'ArrowUp' ? 1 : -1);
          const cur = Number(text.trim());
          const base = Number.isFinite(cur) ? cur : typeof value === 'number' && Number.isFinite(value) ? value : (min ?? 0);
          const prec = decimalsOf(step ?? 1);
          const rawNext = Number((base + delta).toFixed(prec));
          let next = integer ? Math.round(rawNext) : rawNext;
          if (min !== undefined && next < min) next = min;
          if (max !== undefined && next > max) next = max;
          if (Object.is(next, -0)) next = 0;
          lastEmitted.current = next;
          setText(String(next));
          onValue(next);
        }
        onKeyDown?.(e);
      }}
    />
  );
}
