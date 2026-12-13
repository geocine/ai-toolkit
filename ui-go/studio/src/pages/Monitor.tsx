// Monitor: every GPU server on one page, across providers and addresses. A
// card per machine the saved servers track (GET /v1/machines on each), and a
// card per saved server added by hand. A card whose server the studio can
// reach polls it every 5 s while the page is visible: GPU use, VRAM,
// temperature and power (GET /v1/system) and the run it is on (GET /v1/jobs).
import { ReportRuns, whyEnded } from '../components/OfflineReport';
import { Activity, Cpu, ExternalLink, Link2, Play, ScrollText, Square, Timer, Trash2 } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { CreateGpuServer } from '../components/CreateGpuServer';
import { Confirm } from '../components/Dialog';
import { UntrackedServers } from '../components/FindMachines';
import { LogsDialog } from '../components/MachineRow';
import { UsagePanel, type UntrackedBill } from '../components/UsagePanel';
import { Empty, ErrorNote, PageHeader, Progress, Spinner, StatePill } from '../components/ui';
import { get, type Health, type Items, type Job, type Server } from '../lib/api';
import { serverKey, useStudio } from '../lib/context';
import { autoLink, canAutoLink, clearLinked, isTransitional, pendingNote, perHour, pillState, providerNames, relinked, stateLabel, useMachines, type Tracked } from '../lib/machines';
import { providers, start, stop, terminate } from '../lib/provision';
import type { Machine } from '../lib/provisionTypes';
import { go } from '../lib/route';

/** One GPU as /v1/system reports it (nvidia-smi; memory in MiB; null when unknown). */
interface Gpu {
  index: number;
  name?: string;
  temperature: number | null;
  utilization: { gpu: number | null; memory: number | null };
  memory: { total: number | null; used: number | null };
  power: { draw: number | null; limit: number | null };
}
interface Live {
  at: number;
  health: Health | null;
  gpus: Gpu[];
  hasSmi: boolean;
  run: Job | null;
  error: unknown;
}

const POLL = 5_000;
const TIMEOUT = 6_000;

/** Polls one server while the page is visible; null server polls nothing. */
function useLive(server: Server | null): Live | null {
  const [live, setLive] = useState<Live | null>(null);
  const key = server ? `${server.id}|${server.base}|${server.token}` : '';
  useEffect(() => {
    if (!server) {
      setLive(null);
      return;
    }
    let stopped = false;
    let t: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      if (document.visibilityState === 'visible') {
        const signal = AbortSignal.timeout(TIMEOUT);
        try {
          const [health, sys, jobs] = await Promise.all([
            get<Health>(server, '/v1/health', signal).catch(() => null),
            get<{ gpus: Gpu[]; has_nvidia_smi: boolean }>(server, '/v1/system', signal),
            get<Items<Job>>(server, '/v1/jobs?state=running', signal).catch(() => ({ items: [] as Job[] })),
          ]);
          if (!stopped) setLive({ at: Date.now(), health, gpus: sys.gpus ?? [], hasSmi: sys.has_nvidia_smi, run: jobs.items.find(j => j.type !== 'caption') ?? jobs.items[0] ?? null, error: null });
        } catch (error) {
          if (!stopped) setLive(l => ({ at: Date.now(), health: l?.health ?? null, gpus: l?.gpus ?? [], hasSmi: l?.hasSmi ?? false, run: l?.run ?? null, error }));
        }
      }
      if (!stopped) t = setTimeout(tick, POLL);
    };
    tick();
    const onVis = () => {
      if (document.visibilityState !== 'visible') return;
      clearTimeout(t);
      tick();
    };
    document.addEventListener('visibilitychange', onVis);
    return () => {
      stopped = true;
      clearTimeout(t);
      document.removeEventListener('visibilitychange', onVis);
    };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  return live;
}

/** "2h 13m", "45m", "3d 4h". */
function span(ms: number): string {
  const m = Math.max(0, Math.floor(ms / 60_000));
  if (m < 60) return `${m}m`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h ${m % 60}m`;
  return `${Math.floor(h / 24)}d ${h % 24}h`;
}

const billing = (m: Machine) => !['terminated', 'failed', 'stopped'].includes(m.status);

/** Time since it was rented, and what that cost at its hourly price (an estimate: the provider's bill is the truth). */
function uptime(m: Machine, now: number): { up: string; spent: number | null } | null {
  const from = Date.parse(m.created_at);
  if (!from) return null;
  const to = m.ended_at ? Date.parse(m.ended_at) : now;
  const up = to - from;
  return { up: span(up), spent: m.price_per_hour != null && billing(m) ? (m.price_per_hour * up) / 3_600_000 : null };
}

const pct = (v: number | null | undefined) => (v == null || Number.isNaN(v) ? null : Math.max(0, Math.min(100, v)));
const gib = (mib: number | null | undefined) => (mib == null ? '?' : (mib / 1024).toFixed(mib >= 10240 ? 0 : 1));

function Meter({ label, value, text, hot }: { label: string; value: number | null; text: string; hot?: boolean }) {
  return (
    <div className="meter-row">
      <span className="meter-label">{label}</span>
      <span className={hot ? 'meter is-hot' : 'meter'} role="meter" aria-label={label} aria-valuenow={value ?? undefined} aria-valuemin={0} aria-valuemax={100}>
        <span style={{ width: `${value ?? 0}%` }} />
      </span>
      <span className="meter-value num">{text}</span>
    </div>
  );
}

function GpuMeters({ g }: { g: Gpu }) {
  const util = pct(g.utilization?.gpu);
  const memPct = g.memory?.total ? pct(((g.memory.used ?? 0) / g.memory.total) * 100) : null;
  const temp = g.temperature;
  const power = g.power?.draw;
  return (
    <div className="gpu-meters">
      <p className="gpu-meters-head">
        <span>{g.name ?? `GPU ${g.index}`}</span>
        <span className="num muted">
          {temp != null && !Number.isNaN(temp) ? `${Math.round(temp)}°C` : ''}
          {power != null && !Number.isNaN(power) ? ` · ${Math.round(power)} W` : ''}
        </span>
      </p>
      <Meter label="GPU" value={util} text={util == null ? '?' : `${Math.round(util)}%`} />
      <Meter label="VRAM" value={memPct} text={`${gib(g.memory?.used)} / ${gib(g.memory?.total)} GB`} hot={(memPct ?? 0) > 95} />
    </div>
  );
}

/** A card: a tracked machine (with its linked server when the studio has one), or a server added by hand. */
function MonitorCard({
  t,
  server,
  onChanged,
  onTerminated,
  onLink,
}: {
  t: Tracked | null;
  server: Server | null;
  onChanged: (m: Machine) => void;
  onTerminated: (m: Machine) => void;
  onLink: () => void;
}) {
  const m = t?.machine ?? null;
  // a machine that is not ready yet has nothing to ask
  const live = useLive(server && (!m || m.status === 'ready') ? server : null);
  // the action running on this card: its button spins, the confirm dialog doesn't wait
  const [doing, setDoing] = useState<'stop' | 'start' | 'terminate' | null>(null);
  const busy = doing !== null;
  const [error, setError] = useState<unknown>(null);
  const [ask, setAsk] = useState(false);
  const [logs, setLogs] = useState(false);
  const now = live?.at ?? Date.now();
  // the studio API itself rents GPU servers but has none
  const studioApi = !m && live?.health?.mode === 'studio-api';

  const act = async (what: NonNullable<typeof doing>, fn: () => Promise<Machine>, after = onChanged) => {
    setDoing(what);
    setError(null);
    try {
      after(await fn());
      return true;
    } catch (e) {
      setError(e);
      return false;
    } finally {
      setDoing(null);
    }
  };
  const open = (runId?: string) => {
    if (!server) return;
    go(runId ? { page: 'run', id: runId, on: serverKey(server) } : { page: 'runs' });
  };

  const name = m?.name ?? server?.name ?? '';
  const provider = m ? (t?.provider?.label ?? providerNames[m.provider] ?? m.provider) : server?.machine ? providerNames[server.machine.provider] : null;
  const up = m ? uptime(m, now) : null;
  const facts = m
    ? [
        m.gpu ? `${m.gpu}${m.gpu_count > 1 ? ` × ${m.gpu_count}` : ''}` : '',
        m.vram_gb ? `${m.vram_gb} GB` : '',
        m.location,
        m.price_per_hour != null && billing(m) ? perHour(m.price_per_hour) : '',
      ].filter(Boolean)
    : [server?.base ?? ''];
  const run = live?.run ?? null;
  const reachable = live && !live.error;
  const can = (a: Machine['actions'][number]) => !!m?.actions.includes(a);

  if (studioApi) return null;
  return (
    <li className="card monitor-card">
      <div className="monitor-head">
        <p className="server-name">
          <span className="machine-name">{name}</span>
          {provider && <span className="badge tone-quiet">{provider}</span>}
          {m?.simulated && <span className="badge tone-quiet">Simulated</span>}
        </p>
        {m ? (
          <StatePill state={pillState(m.status)} label={stateLabel(m.status)} busy={isTransitional(m)} />
        ) : live ? (
          <span className={reachable ? 'conn conn-up' : 'conn conn-down'}>
            <span className="dot" aria-hidden />
            {reachable ? 'Reachable' : 'Not answering'}
          </span>
        ) : (
          <span className="conn conn-checking">
            <span className="dot" aria-hidden />
            Checking
          </span>
        )}
      </div>
      <p className="machine-meta">
        {facts.join(' · ')}
        {m?.label && (
          <span className="machine-label mono" title={`Its name in the ${provider ?? 'provider'} console`}>
            {m.label}
          </span>
        )}
      </p>
      {up && (
        <p className="monitor-up num">
          {m?.status === 'stopped' ? `Stopped · rented ${up.up} ago` : `Up ${up.up}`}
          {up.spent != null && <span title="Estimated from the hourly price; the provider's bill is what counts"> · about ${up.spent.toFixed(2)} so far</span>}
        </p>
      )}

      {m && isTransitional(m) && (
        <div className="monitor-pending">
          <Progress value={0} max={null} indeterminate />
          <p className="quiet-note">{pendingNote(m, provider ?? m.provider)}</p>
        </div>
      )}
      {m && m.status !== 'ready' && (whyEnded(m) || m.detail) && <p className="quiet-note">{whyEnded(m) ?? m.detail}</p>}
      {m && m.status !== 'ready' && m.status !== 'terminated' && m.last_report && m.last_report.runs.length > 0 && (
        <div className="report-block">
          <p className="report-head">Its runs when last heard from{m.status === 'stopped' ? ': Start it to open them and their files' : ''}</p>
          <ReportRuns m={m} />
        </div>
      )}
      {m && m.status === 'ready' && !server && m.problem !== 'open_server' && (
        <p className="quiet-note">
          Removed from your servers in this browser, so its GPUs can't be read here.{' '}
          <button type="button" className="link link-inline" onClick={onLink}>
            <Link2 />
            Add it back
          </button>
        </p>
      )}

      {live && live.gpus.length > 0 && (
        <div className="monitor-gpus">
          {live.gpus.map(g => (
            <GpuMeters key={g.index} g={g} />
          ))}
        </div>
      )}
      {live && !live.error && !live.gpus.length && live.health?.mode !== 'studio-api' && <p className="quiet-note">No GPU reported{live.hasSmi ? '' : ' (nvidia-smi is missing)'}.</p>}
      {live?.error != null && <ErrorNote error={live.error} />}

      {reachable && (
        <div className="monitor-run">
          {run ? (
            <>
              <p className="monitor-run-head">
                <button type="button" className="link ellipsis" onClick={() => open(run.id)} title={`Open ${run.name}`}>
                  {run.name}
                </button>
                <span className="num muted">
                  {run.total_steps ? `${run.step} / ${run.total_steps}` : `step ${run.step}`}
                  {run.speed ? ` · ${run.speed}` : ''}
                </span>
              </p>
              <Progress value={run.step} max={run.total_steps} indeterminate={!run.total_steps} />
            </>
          ) : (
            <p className="quiet-note">Idle: no run is training.</p>
          )}
        </div>
      )}

      <ErrorNote error={error} />
      <div className="monitor-actions">
        {/* everyday actions; what changes the server (stop, start, delete) apart, on the right */}
        <div className="monitor-actions-main">
          {server && (!m || m.status === 'ready') && (
            <button className="btn btn-sm" onClick={() => open()}>
              Open
            </button>
          )}
          {server && reachable && live?.health?.mode !== 'studio-api' && (
            <button
              className="btn btn-sm btn-ghost"
              title="What this server does when its runs finish: upload, then stop or delete itself"
              onClick={() => go({ page: 'lifecycle', on: serverKey(server) })}
            >
              <Timer />
              When done
            </button>
          )}
          {m && t && (
            <button className="btn btn-sm btn-ghost" onClick={() => setLogs(true)}>
              <ScrollText />
              Logs
            </button>
          )}
          {t?.provider?.console_url && (
            <a className="btn btn-sm btn-ghost" href={t.provider.console_url} target="_blank" rel="noreferrer">
              <ExternalLink />
              Console
            </a>
          )}
        </div>
        <div className="monitor-actions-power">
          {m && t && can('stop') && (
            <button className="btn btn-sm btn-ghost" disabled={busy} onClick={() => act('stop', () => stop(t.owner, m.id))}>
              {doing === 'stop' ? <Spinner /> : <Square />}
              {doing === 'stop' ? 'Stopping…' : 'Stop'}
            </button>
          )}
          {m && t && can('start') && (
            <button className="btn btn-sm btn-ghost" disabled={busy} onClick={() => act('start', () => start(t.owner, m.id))}>
              {doing === 'start' ? <Spinner /> : <Play />}
              {doing === 'start' ? 'Starting…' : 'Start'}
            </button>
          )}
          {m && t && can('terminate') && (
            <button className="btn btn-sm btn-ghost btn-danger" disabled={busy} onClick={() => setAsk(true)}>
              {doing === 'terminate' ? <Spinner /> : <Trash2 />}
              {doing === 'terminate' ? 'Terminating…' : m.status === 'terminating' ? 'Terminate again' : 'Terminate'}
            </button>
          )}
        </div>
      </div>

      {ask && m && t && (
        <Confirm
          title="Terminate GPU server"
          confirm="Terminate"
          onClose={() => setAsk(false)}
          onConfirm={() => {
            setAsk(false);
            act('terminate', () => terminate(t.owner, m.id, m.self), onTerminated);
          }}
        >
          <p>
            Terminate <strong>{m.name}</strong>? The machine and its disk are deleted at {provider}. Results not synced to storage are lost.
          </p>
          {run && <p className="machine-self">It is training {run.name} right now.</p>}
          {m.self && <p className="machine-self">This is the server you are using right now.</p>}
        </Confirm>
      )}
      {logs && m && t && <LogsDialog server={t.owner} machine={m} onClose={() => setLogs(false)} />}
    </li>
  );
}

export function Monitor({ create, find }: { create?: boolean; find?: boolean } = {}) {
  const { servers, setServers, home: owner } = useStudio();
  const tracked = useMachines(servers);
  // the server that rents: the one serving this studio
  const [creating, setCreating] = useState(false);
  useEffect(() => {
    // #/monitor?find=1 (from Templates): untracked servers show on their own; drop the flag
    if (find) window.history.replaceState(null, '', '#/monitor');
  }, [find]);
  const [canFind, setCanFind] = useState(false);
  const [untracked, setUntracked] = useState<UntrackedBill[]>([]);
  useEffect(() => {
    let live = true;
    setCanFind(false);
    if (owner)
      providers(owner).then(
        list => live && setCanFind(list.some(p => p.configured)),
        () => {},
      );
    return () => {
      live = false;
    };
  }, [owner?.id, owner?.base, owner?.token]); // eslint-disable-line react-hooks/exhaustive-deps
  // ?create=1 opens the dialog once; drop it so a reload does not reopen it
  useEffect(() => {
    if (create) window.location.replace('#/rent');
  }, [create]);

  // like the Servers page: a ready machine becomes an ordinary server once per
  // browser (so its GPUs can be read), and a linked one that came back at a new
  // address follows it
  const addLinked = ({ machine, owner }: Tracked) => autoLink(owner, machine).then(s => s && setServers(list => (list.some(x => x.machine?.id === machine.id) ? list : [...list, s])));
  useEffect(() => {
    for (const t of tracked.items) {
      const cur = servers.find(x => x.machine?.id === t.machine.id);
      if (!cur) {
        if (canAutoLink(t.machine)) addLinked(t);
        continue;
      }
      const next = relinked(cur, t.machine, t.owner);
      if (next) setServers(list => list.map(x => (x.id === next.id ? next : x)));
    }
  }, [tracked.items]); // eslint-disable-line react-hooks/exhaustive-deps
  // servers that are themselves the studio API create machines but never train
  const [modes] = useState<Record<string, string>>(() => {
    try {
      return JSON.parse(localStorage.getItem('aitk.studio.serverModes') ?? '{}');
    } catch {
      return {};
    }
  });

  const cards = useMemo(() => {
    const out: { key: string; t: Tracked | null; server: Server | null }[] = [];
    for (const t of tracked.items) {
      if (['terminated'].includes(t.machine.status)) continue;
      out.push({ key: t.machine.id, t, server: servers.find(s => s.machine?.id === t.machine.id) ?? null });
    }
    const shown = new Set(out.map(c => c.server?.id).filter(Boolean));
    for (const s of servers) {
      if (shown.has(s.id) || modes[s.id] === 'studio-api') continue;
      // a linked machine its owner no longer lists (ended, or the owner is gone)
      if (s.machine && tracked.items.some(t => t.machine.id === s.machine?.id)) continue;
      out.push({ key: s.id, t: null, server: s });
    }
    return out;
  }, [tracked.items, servers, modes]);

  return (
    <>
      <PageHeader
        title="GPU servers"
        description="Every GPU server you rented or added, live: what each GPU is doing, the run it is on, and what it costs. Updates every 5 seconds."
        actions={
          <>
            <button className="btn btn-primary" onClick={() => go({ page: 'rent' })}>
              <Cpu />
              Create a GPU server
            </button>
          </>
        }
      />
      {owner && canFind && <UntrackedServers key={owner.id} owner={owner} onAdopted={(m, o) => tracked.put(o.id, m)} onFound={setUntracked} />}
      <UsagePanel owner={owner} machines={tracked.items.map(t => t.machine)} untracked={untracked} />
      {!cards.length ? (
        <Empty icon={<Activity />}>No GPU servers yet. Create one; servers you already run on your provider account show up here on their own.</Empty>
      ) : (
        <ul className="monitor-grid">
          {cards.map(c => (
            <MonitorCard
              key={c.key}
              t={c.t}
              server={c.server}
              onChanged={m => c.t && tracked.put(c.t.owner.id, m)}
              onLink={() => {
                if (!c.t) return;
                clearLinked(c.t.machine.id);
                addLinked(c.t);
              }}
              onTerminated={m => {
                if (c.t) tracked.put(c.t.owner.id, m);
                setServers(list => list.filter(x => x.machine?.id !== m.id));
              }}
            />
          ))}
        </ul>
      )}
      {creating && (
        <CreateGpuServer
          owner={owner}
          onClose={() => setCreating(false)}
          onCreated={(m, o) => tracked.put(o.id, m)}
          onAddServer={() => {
            setCreating(false);
            // with a provider key, a server started from a template shows above as untracked
            if (!canFind) go({ page: 'servers' });
          }}
        />
      )}
    </>
  );
}
