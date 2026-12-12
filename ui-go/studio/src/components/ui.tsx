import { Cpu, CircleAlert, CircleCheck, Info, Server as ServerIcon, TriangleAlert } from 'lucide-react';
import { Select } from './Select';
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import type { JobState, Server } from '../lib/api';
import { href } from '../lib/route';

/** Status colour per job or upload state (DESIGN.md, Status). */
export function tone(state: string): string {
  switch (state) {
    case 'running':
    case 'starting':
      return 'accent';
    case 'completed':
    case 'done':
      return 'ok';
    case 'failed':
      return 'danger';
    case 'interrupted':
      return 'warn';
    case 'stopped':
    case 'stopping':
      return 'muted';
    default:
      return 'quiet';
  }
}

const sentence = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

export function StatePill({ state, label, busy }: { state: JobState | string; label?: string; busy?: boolean }) {
  return (
    <span className={`badge tone-${tone(state)}${state === 'running' || busy ? ' is-running' : ''}`}>
      <span className="dot" aria-hidden />
      {label ?? sentence(state)}
    </span>
  );
}

export function Empty({ icon, children, action }: { icon: ReactNode; children: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty">
      <span className="empty-icon">{icon}</span>
      <p>{children}</p>
      {action}
    </div>
  );
}

/** A page that runs on a GPU server, with none yet: rent one (or add one, GPU servers page). */
export function NeedGpu({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <>
      <PageHeader title={title} />
      <Empty
        icon={<Cpu />}
        action={
          <a className="btn btn-primary" href={href({ page: 'monitor' })}>
            Rent a GPU server
          </a>
        }
      >
        {children ?? 'Training runs on a GPU server. Rent one, then come back here.'}
      </Empty>
    </>
  );
}

/** Which server this page works on; nothing to choose with one. */
export function ServerPicker({ label, servers, value, onChange, hint }: { label: string; servers: Server[]; value: Server; onChange: (id: string) => void; hint?: string }) {
  return (
    <label className="server-picker" title={hint}>
      <span>{label}</span>
      {servers.length > 1 ? (
        <Select value={value.id} onChange={e => onChange(e.target.value)} aria-label={label}>
          {servers.map(s => (
            <option key={s.id} value={s.id}>
              {s.name}
            </option>
          ))}
        </Select>
      ) : (
        <strong>{value.name}</strong>
      )}
    </label>
  );
}

export function NeedServer({ title }: { title?: string }) {
  return (
    <>
      {title && <PageHeader title={title} />}
      <Empty
        icon={<ServerIcon />}
        action={
          <a className="btn btn-primary" href={href({ page: 'servers' })}>
            Add a server
          </a>
        }
      >
        Add the training server you want to work with: a RunPod pod, a box under your desk, or the dev proxy.
      </Empty>
    </>
  );
}

export function Callout({ kind = 'info', children }: { kind?: 'info' | 'warn' | 'danger' | 'ok'; children: ReactNode }) {
  const Icon = kind === 'danger' ? CircleAlert : kind === 'warn' ? TriangleAlert : kind === 'ok' ? CircleCheck : Info;
  return (
    <div className={`callout callout-${kind}`} role={kind === 'danger' ? 'alert' : undefined}>
      <Icon className="callout-icon" aria-hidden />
      <div className="callout-body">{children}</div>
    </div>
  );
}

export function ErrorNote({ error }: { error: unknown }) {
  if (!error) return null;
  const msg = error instanceof Error ? error.message : String(error);
  return <Callout kind="danger">{msg}</Callout>;
}

export function PageHeader({ title, description, actions, children }: { title: ReactNode; description?: ReactNode; actions?: ReactNode; children?: ReactNode }) {
  return (
    <header className="page-head">
      <div className="page-head-main">
        <h1>{title}</h1>
        {description && <p className="page-desc">{description}</p>}
        {children}
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </header>
  );
}

export function Section({ title, description, children, actions }: { title: ReactNode; description?: ReactNode; children: ReactNode; actions?: ReactNode }) {
  return (
    <section className="section">
      <header className="section-head">
        <div>
          <h2>{title}</h2>
          {description && <p className="section-desc">{description}</p>}
        </div>
        {actions && <div className="section-actions">{actions}</div>}
      </header>
      {children}
    </section>
  );
}

/** Loads data for one server, refreshing on demand or on an interval. */
export function useLoad<T>(server: Server | null, fn: (s: Server) => Promise<T>, deps: unknown[], everyMs = 0) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const fnRef = useRef(fn);
  fnRef.current = fn;
  // only the newest request may land: a slow answer from the previous server
  // (or for the previous deps) must not overwrite the current one
  const seq = useRef(0);
  const reload = useCallback(async () => {
    if (!server) return;
    const n = ++seq.current;
    setLoading(true);
    try {
      const v = await fnRef.current(server);
      if (n !== seq.current) return;
      setData(v);
      setError(null);
    } catch (e) {
      if (n === seq.current) setError(e);
    } finally {
      if (n === seq.current) setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [server, ...deps]);
  // another server's data is not shown while this one's loads
  const serverId = server?.id;
  useEffect(() => {
    setData(null);
    setError(null);
  }, [serverId]);
  useEffect(() => {
    reload();
    if (!everyMs) return;
    const t = setInterval(reload, everyMs);
    return () => clearInterval(t);
  }, [reload, everyMs]);
  return { data, error, loading, reload, setData };
}

export function Progress({ value, max, indeterminate }: { value: number; max: number | null; indeterminate?: boolean }) {
  const pct = max ? Math.min(100, (value / max) * 100) : 0;
  return (
    <div className={indeterminate ? 'progress is-indeterminate' : 'progress'} role="progressbar" aria-valuenow={indeterminate ? undefined : value} aria-valuemax={max ?? undefined}>
      <div className="progress-fill" style={indeterminate ? undefined : { width: `${pct}%` }} />
    </div>
  );
}

/** A small spinner in the text colour, for a button whose action is running. */
export const Spinner = () => <span className="btn-spin" aria-hidden />;

/**
 * Actions on list rows that run after their confirm dialog closed: the row
 * shows the spinner and the error, the dialog does not wait, and the page
 * can be left meanwhile (the request still finishes; the list reloads when
 * it is opened again).
 */
export function useRowActions<K extends string = string>() {
  const [busy, setBusy] = useState<Record<string, true>>({});
  const [errors, setErrors] = useState<Record<string, unknown>>({});
  const alive = useRef(true);
  useEffect(
    () => () => {
      alive.current = false;
    },
    [],
  );
  const run = async (key: K, fn: () => Promise<unknown>): Promise<boolean> => {
    setBusy(b => ({ ...b, [key]: true }));
    setErrors(({ [key]: _, ...rest }) => rest);
    try {
      await fn();
      return true;
    } catch (e) {
      if (alive.current) setErrors(x => ({ ...x, [key]: e }));
      return false;
    } finally {
      if (alive.current) setBusy(({ [key]: _, ...rest }) => rest);
    }
  };
  return { run, busy: (key: K) => !!busy[key], error: (key: K) => errors[key] ?? null, clear: (key: K) => setErrors(({ [key]: _, ...rest }) => rest) };
}
