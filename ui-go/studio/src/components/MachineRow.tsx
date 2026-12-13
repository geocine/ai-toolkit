import { ExternalLink, KeyRound, Link2, Play, ScrollText, Square, Trash2 } from 'lucide-react';
import { Menu } from './Menu';
import { useEffect, useRef, useState } from 'react';
import type { Server } from '../lib/api';
import { copyText, perHour, pillState, providerNames, stateLabel, type Tracked } from '../lib/machines';
import { forget, keptLog, keptLogs, link, logs, patchMachine, start, stop, terminate } from '../lib/provision';
import type { KeptLog, Machine } from '../lib/provisionTypes';
import { Confirm, Dialog } from './Dialog';
import { Callout, ErrorNote, Spinner, StatePill } from './ui';

/** "RTX 4090 · 24 GB · $0.47/h", or what a stopped machine still costs. */
function meta(t: Tracked): string {
  const m = t.machine;
  const gpu = [m.gpu ? `${m.gpu}${m.gpu_count > 1 ? ` × ${m.gpu_count}` : ''}` : '', m.vram_gb ? `${m.vram_gb} GB` : ''].filter(Boolean);
  if (m.status === 'stopped') {
    if (m.stopped_price_per_hour) return `Stopped · still ${perHour(m.stopped_price_per_hour)} for disk`;
    const wipes = t.provider ? !t.provider.capabilities.stop_keeps_disk : m.provider === 'runpod';
    return wipes ? 'Stopped · nothing bills (disk was wiped)' : 'Stopped';
  }
  if (m.price_per_hour != null && !['terminated', 'failed'].includes(m.status)) gpu.push(perHour(m.price_per_hour));
  return gpu.join(' · ');
}

/** One GPU server tracked by the server that holds its provider key: state, problems and actions (PLAN §11). */
export function MachineRow({
  t,
  linked,
  onChanged,
  onTerminated,
  onForgotten,
  onLink,
}: {
  t: Tracked;
  linked: Server | null;
  onChanged: (m: Machine) => void;
  onTerminated: (m: Machine) => void;
  onForgotten: () => void;
  /** Adds this ready machine to the saved servers again, after its server was removed by hand. */
  onLink: () => void;
}) {
  const m = t.machine;
  const s = t.owner;
  const label = t.provider?.label ?? providerNames[m.provider];
  const consoleUrl = t.provider?.console_url ?? '';
  // the action running on this card: its button spins, the confirm dialog doesn't wait
  const [doing, setDoing] = useState<'stop' | 'start' | 'terminate' | 'forget' | 'token' | null>(null);
  const busy = doing !== null;
  const [error, setError] = useState<unknown>(null);
  const [ask, setAsk] = useState<'terminate' | 'forget' | null>(null);
  const [showLogs, setShowLogs] = useState(false);
  const [token, setToken] = useState('');
  const [copied, setCopied] = useState<string | null>(null);

  const act = async (what: NonNullable<typeof doing>, fn: () => Promise<Machine | void>, after?: (m: Machine) => void) => {
    setDoing(what);
    setError(null);
    try {
      const r = await fn();
      if (r) (after ?? onChanged)(r);
      return true;
    } catch (e) {
      setError(e);
      return false;
    } finally {
      setDoing(null);
    }
  };

  const copyToken = async () => {
    setError(null);
    try {
      const l = await link(s, m.id);
      if (await copyText(l.token)) setCopied('Token copied');
      else window.prompt('Token for this server', l.token);
    } catch (e) {
      setError(e);
    }
  };
  useEffect(() => {
    if (!copied) return;
    const t = setTimeout(() => setCopied(null), 2000);
    return () => clearTimeout(t);
  }, [copied]);

  const can = (a: Machine['actions'][number]) => m.actions.includes(a);
  // the server's forget rule: refused unless ended, or refused before anything was rented
  // (a never_listed create may have been made, so it needs force)
  const live = !m.ended_at && !(m.provider_id === '' && m.status === 'failed' && m.problem !== 'never_listed');
  // a tunnel's base_url is http://<hex id>.tunnel.aitk, but the link is TLS to the owner
  const plainHttp = !m.simulated && !m.tunnel && !!m.base_url && m.base_url.startsWith('http:');
  const terminateBtn = can('terminate') && (
    <button className="btn btn-sm btn-danger" onClick={() => setAsk('terminate')} disabled={busy}>
      {doing === 'terminate' && <Spinner />}
      {doing === 'terminate' ? 'Terminating…' : m.status === 'terminating' ? 'Terminate again' : 'Terminate'}
    </button>
  );
  const consoleBtn = consoleUrl && (
    <a className="btn btn-sm" href={consoleUrl} target="_blank" rel="noreferrer">
      <ExternalLink />
      Open provider console
    </a>
  );

  let problem = null;
  switch (m.problem) {
    case null:
    case 'not_refreshed':
      break;
    case 'open_server':
      problem = (
        <Callout kind="danger">
          <p>This server answers without a token. Terminate it or fix the template.</p>
          {terminateBtn && <div className="machine-callout-actions">{terminateBtn}</div>}
        </Callout>
      );
      break;
    case 'token_mismatch':
      problem = (
        <Callout kind="warn">
          <p>{m.detail || 'The template set its own AI_TOOLKIT_AUTH. Paste that token to link it.'}</p>
          <form
            className="machine-token"
            onSubmit={async e => {
              e.preventDefault();
              if (token.trim() && (await act('token', () => patchMachine(s, m.id, { token: token.trim() })))) setToken('');
            }}
          >
            <label className="field">
              <span>Token from your template</span>
              <input type="password" autoComplete="off" value={token} onChange={e => setToken(e.target.value)} />
            </label>
            <button className="btn btn-sm" type="submit" disabled={busy || !token.trim()}>
              <KeyRound />
              Save token
            </button>
          </form>
        </Callout>
      );
      break;
    case 'no_port':
    case 'not_ready_timeout':
    case 'never_listed':
      problem = (
        <Callout kind="warn">
          <p>{m.detail}</p>
          <div className="machine-callout-actions">
            {terminateBtn}
            {consoleBtn}
          </div>
        </Callout>
      );
      break;
    case 'provider_error':
      problem = <Callout kind="danger">{m.detail}</Callout>;
      break;
    default:
      problem = m.detail ? <Callout kind="warn">{m.detail}</Callout> : null;
  }

  return (
    <li className="card server machine" id={`machine-${m.id}`}>
      <div className="server-main">
        <p className="server-name">
          <span className="machine-name">{m.name}</span>
          <span className="badge tone-quiet">{label}</span>
          {t.provider?.stage === 'beta' && <span className="badge tone-quiet">Beta</span>}
          {m.simulated && <span className="badge tone-quiet">Simulated</span>}
        </p>
        <p className="machine-state">
          <StatePill state={pillState(m.status)} label={stateLabel(m.status)} />
          {m.status === 'failed' && m.detail && !m.problem && <span className="muted">{m.detail}</span>}
        </p>
        {meta(t) && <p className="machine-meta">{meta(t)}</p>}
        {m.tunnel && <p className="quiet-note machine-via">Encrypted tunnel to {s.name}</p>}
        {m.base_url && !m.tunnel && (
          <p className="server-base">
            <span className="mono">{m.base_url}</span> <span className="quiet-note">via {s.name}</span>
          </p>
        )}
        {!m.base_url && <p className="quiet-note machine-via">Via {s.name}</p>}
        {plainHttp && <p className="quiet-note machine-via">Plain http: the token is not encrypted on the way.</p>}
        {m.warnings.map(w => (
          <p key={w} className="quiet-note machine-via">
            {w}
          </p>
        ))}
        {problem}
        <ErrorNote error={error} />
      </div>
      <div className="server-actions">
        {copied && (
          <span className="quiet-note machine-copied" role="status">
            {copied}
          </span>
        )}
        {can('stop') && (
          <button className="btn btn-sm" onClick={() => act('stop', () => stop(s, m.id))} disabled={busy}>
            {doing === 'stop' ? <Spinner /> : <Square />}
            {doing === 'stop' ? 'Stopping…' : 'Stop'}
          </button>
        )}
        {can('start') && (
          <button className="btn btn-sm" onClick={() => act('start', () => start(s, m.id))} disabled={busy}>
            {doing === 'start' ? <Spinner /> : <Play />}
            {doing === 'start' ? 'Starting…' : 'Start'}
          </button>
        )}
        {m.problem !== 'open_server' && !['no_port', 'not_ready_timeout', 'never_listed'].includes(m.problem ?? '') && terminateBtn}
        <Menu label={`More for ${m.name}`}>
          {!linked && m.status === 'ready' && m.problem !== 'open_server' && (
            <button role="menuitem" onClick={onLink}>
              <Link2 />
              Add to your servers
            </button>
          )}
          {m.status === 'ready' && m.problem !== 'open_server' && (
            <button role="menuitem" onClick={copyToken}>
              <KeyRound />
              Copy token
            </button>
          )}
          <button role="menuitem" onClick={() => setShowLogs(true)}>
            <ScrollText />
            Logs
          </button>
          {consoleUrl && (
            <a role="menuitem" href={consoleUrl} target="_blank" rel="noreferrer">
              <ExternalLink />
              Open provider console
            </a>
          )}
          {can('forget') && (
            <button role="menuitem" className="is-danger" onClick={() => setAsk('forget')}>
              <Trash2 />
              Forget
            </button>
          )}
        </Menu>
      </div>

      {ask === 'terminate' && (
        <Confirm
          title="Terminate GPU server"
          confirm="Terminate"
          onClose={() => setAsk(null)}
          onConfirm={() => {
            setAsk(null);
            act('terminate', () => terminate(s, m.id, m.self), onTerminated);
          }}
        >
          <p>
            Terminate <strong>{m.name}</strong>? The machine and its disk are deleted at {label}. Results not synced to a remote are lost.
          </p>
          {m.self && <p className="machine-self">This is the server you are using right now.</p>}
        </Confirm>
      )}
      {ask === 'forget' && (
        <Confirm
          title={live ? 'Forget a live GPU server' : 'Forget GPU server'}
          confirm={live ? 'Forget anyway' : 'Forget'}
          onClose={() => setAsk(null)}
          onConfirm={async () => {
            setAsk(null);
            if (await act('forget', () => forget(s, m.id, live))) onForgotten();
          }}
        >
          {live && m.problem === 'never_listed' ? (
            <p>
              <strong>{m.name}</strong> is removed from this list. If {label} made it after all, it keeps running and billing there and this server stops watching for it. Check the provider console
              first.
            </p>
          ) : live ? (
            <p>
              <strong>{m.name}</strong> is removed from this list, but it keeps running and billing at {label}. Terminate it first unless you will manage it in the provider console.
            </p>
          ) : (
            <p>
              Remove <strong>{m.name}</strong> from this list?
            </p>
          )}
        </Confirm>
      )}
      {showLogs && <LogsDialog server={s} machine={m} onClose={() => setShowLogs(false)} />}
    </li>
  );
}

// terminal colour codes, which a log shows as text
const ANSI = /\x1b\[[0-9;?]*[A-Za-z]/g; // eslint-disable-line no-control-regex

export function LogsDialog({ server, machine, onClose }: { server: Server; machine: Machine; onClose: () => void }) {
  // what the studio kept from the server while it ran, beside the provider's live tail
  const [kept, setKept] = useState<KeptLog[]>([]);
  const [src, setSrc] = useState<string | null>(null);
  const [data, setData] = useState<{ text: string; note: string } | null>(null);
  const [error, setError] = useState<unknown>(null);
  const live = machine.status === 'ready' || machine.status === 'running' || machine.status === 'starting' || machine.status === 'creating';
  const pick = src ?? (live || !kept.length ? 'live' : (kept.find(k => k.id === 'server') ?? kept[0]).id);
  const provider = providerNames[machine.provider as keyof typeof providerNames] ?? machine.provider;
  const load = (which: string) =>
    which === 'live'
      ? logs(server, machine.id, 500).then(l => ({
          text: l.text,
          note: `Live from ${providerNames[l.source as keyof typeof providerNames] ?? l.source}${l.truncated ? ', the last part only' : ''}`,
        }))
      : keptLog(server, machine.id, which).then(c => ({ text: c.text, note: `Kept by the studio${c.offset > 0 ? ', the last 256 KB' : ''}` }));
  const read = () => {
    setError(null);
    load(pick).then(setData, setError);
  };
  // follow the end, like a terminal, unless scrolled up to read
  const box = useRef<HTMLPreElement>(null);
  const atEnd = useRef(true);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const onScroll = () => (atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24);
    el.addEventListener('scroll', onScroll);
    return () => el.removeEventListener('scroll', onScroll);
  }, [!!data]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (atEnd.current && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [data?.text]);
  useEffect(() => {
    const list = () =>
      keptLogs(server, machine.id).then(
        l => setKept(l.items),
        () => {},
      );
    list();
    const t = setInterval(() => document.visibilityState === 'visible' && list(), 15000);
    return () => clearInterval(t);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    setData(null);
    atEnd.current = true;
    read();
    // QuickPod's host uploads a fresh tail every 15 s after each request; the
    // others answer at once, and kept logs grow every 10 s: refresh them all
    const t = setInterval(() => document.visibilityState === 'visible' && load(pick).then(setData, () => {}), 5000);
    return () => clearInterval(t);
  }, [pick]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Dialog terminal title={`Logs of ${machine.name}`} description={data ? `${data.note} · refreshes every 5 s` : undefined} onClose={onClose}>
      {kept.length > 0 && (
        <div className="term-tabs" role="tablist" aria-label="Which log">
          {[
            { id: 'live', name: `Live (${provider})`, state: undefined as string | undefined },
            ...kept.map(k => ({ id: k.id, name: k.id === 'server' ? 'Server (kept)' : `Run: ${k.name}`, state: k.state })),
          ].map(t => (
            <button key={t.id} type="button" role="tab" aria-selected={pick === t.id} className={pick === t.id ? 'term-tab is-on' : 'term-tab'} onClick={() => setSrc(t.id)}>
              {t.name}
              {t.state && <span className="term-tab-state">{t.state}</span>}
            </button>
          ))}
        </div>
      )}
      {!!error && (
        <div className="term-error">
          <ErrorNote error={error} />
          <button className="btn btn-sm" onClick={read}>
            Try again
          </button>
        </div>
      )}
      {!error && (
        <pre className="log term-log" ref={box}>
          {data ? data.text.replace(ANSI, '') || 'Nothing logged yet.' : 'Loading…'}
        </pre>
      )}
    </Dialog>
  );
}
