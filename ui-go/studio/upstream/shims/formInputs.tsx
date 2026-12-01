// Shim for ui/src/components/formInputs.tsx, the inputs an extension's ui.tsx
// may import (ui/src/extensions/README.md). Same props as upstream's, drawn
// with the studio's classes. None of the built-in packages use them today.
import type { ReactNode } from 'react';

type Base = { label?: ReactNode; className?: string; disabled?: boolean; placeholder?: string; required?: boolean; docKey?: string | null; doc?: unknown };
type Opt = { value: string; label: ReactNode };

const Wrap = ({ label, className, children }: { label?: ReactNode; className?: string; children: ReactNode }) => (
  <label className={`field ${className ?? ''}`}>
    {label != null && <span>{label}</span>}
    {children}
  </label>
);

export const TextInput = ({ value, onChange, ...p }: Base & { value: string; onChange: (v: string) => void; type?: string }) => (
  <Wrap {...p}>
    <input value={value ?? ''} disabled={p.disabled} placeholder={p.placeholder} type={p.type ?? 'text'} onChange={e => onChange(e.target.value)} />
  </Wrap>
);

export const TextAreaInput = ({ value, onChange, rows, ...p }: Base & { value: string; onChange: (v: string) => void; rows?: number }) => (
  <Wrap {...p}>
    <textarea value={value ?? ''} rows={rows ?? 3} disabled={p.disabled} placeholder={p.placeholder} onChange={e => onChange(e.target.value)} />
  </Wrap>
);

export const NumberInput = ({ value, onChange, min, max, ...p }: Base & { value: number | null; onChange: (v: number) => void; min?: number; max?: number }) => (
  <Wrap {...p}>
    <input type="number" value={value ?? ''} min={min} max={max} disabled={p.disabled} placeholder={p.placeholder} onChange={e => onChange(Number(e.target.value))} />
  </Wrap>
);

const flat = (options: (Opt | { label: string; options: Opt[] })[]): Opt[] => options.flatMap(o => ('options' in o ? o.options : [o]));

export const SelectInput = ({ value, onChange, options, ...p }: Base & { value: string; onChange: (v: string) => void; options: (Opt | { label: string; options: Opt[] })[] }) => (
  <Wrap {...p}>
    <select value={value} disabled={p.disabled} onChange={e => onChange(e.target.value)}>
      {flat(options).map(o => (
        <option key={o.value} value={o.value}>
          {typeof o.label === 'string' ? o.label : o.value}
        </option>
      ))}
    </select>
  </Wrap>
);

export const CreatableSelectInput = SelectInput;

export const Checkbox = ({ label, checked, onChange, className, disabled }: Base & { checked: boolean; onChange: (v: boolean) => void }) => (
  <label className={`check ${className ?? ''}`}>
    <input type="checkbox" checked={!!checked} disabled={disabled} onChange={e => onChange(e.target.checked)} />
    <span>{label}</span>
  </label>
);

export const FormGroup = ({ label, className, children }: { label?: ReactNode; className?: string; children?: ReactNode; docKey?: string; doc?: unknown }) => (
  <div className={`field-group ${className ?? ''}`}>
    {label != null && <span className="field-group-label">{label}</span>}
    {children}
  </div>
);

export const SliderInput = ({ value, onChange, min = 0, max = 100, step = 1, ...p }: Base & { value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number }) => (
  <Wrap {...p}>
    <input type="range" value={value} min={min} max={max} step={step} onChange={e => onChange(Number(e.target.value))} />
  </Wrap>
);
