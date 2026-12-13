import { Activity, Plus } from 'lucide-react';
import { useRef, useState } from 'react';
import { ContinueDialog, type Left } from '../components/LeftOnStorage';
import { ReportRuns } from '../components/OfflineReport';
import { DataPresets } from './DataPresets';
import { Callout, Empty, NeedGpu, PageHeader, Progress, ServerPicker, StatePill, useLoad } from '../components/ui';
import { get, type Items, type Job, type Server } from '../lib/api';
import { serverKey, usePick, useStudio } from '../lib/context';
import { ago } from '../lib/format';
import type { Machine } from '../lib/provisionTypes';
import { href } from '../lib/route';

export const totalSteps = (j: Job): number | null => j.total_steps ?? j.config?.config?.process?.[0]?.train?.steps ?? null;

/** One GPU server's runs, or why they could not be read. */
type Fleet = { server: Server; jobs: Job[] | null; error: unknown }[];

export function Runs() {
  const { gpuServers, fleetReady, home } = useStudio();
  const keys = gpuServers.map(s => `${s.id} ${s.base} ${s.token}`).join('|');
  // every GPU server at once; one that does not answer only loses its own rows
  const fleet = useLoad(
    gpuServers.length ? gpuServers[0] : null,
    () =>
      Promise.all(
        gpuServers.map(server =>
          get<Items<Job>>(server, '/v1/jobs', AbortSignal.timeout(15000)).then(
            r => ({ server, jobs: r.items.filter(j => j.type === 'train' || !j.type), error: null as unknown }),
            error => ({ server, jobs: null, error }),
          ),
        ),
      ) as Promise<Fleet>,
    [keys],
    5000,
  );
  // what the rented servers last said: an offline one's runs are listed from it
  const machines = useLoad(home, s => get<Items<Machine>>(s, '/v1/machines', AbortSignal.timeout(15000)), [], 15000);
  const reportOf = (s: Server) => {
    const m = s.machine && machines.data?.items.find(x => x.id === s.machine!.id);
    return m && m.status !== 'ready' && m.last_report?.runs.length ? m : null;
  };
  // a server that failed this time keeps the runs it showed before
  const last = useRef(new Map<string, Job[]>());
  for (const f of fleet.data ?? []) if (f.jobs) last.current.set(f.server.id, f.jobs);
  if (!gpuServers.length) {
    if (!fleetReady) return <PageHeader title="Runs" />;
    // runs kept on storage outlive every GPU server: still listed (and deletable) with none
    return (
      <>
        <NeedGpu title="Runs">Training runs on a GPU server. Rent one, then start a run on it.</NeedGpu>
        <SavedRuns ready={[]} known={new Set()} />
      </>
    );
  }
  const many = gpuServers.length > 1;
  const items = (fleet.data ?? [])
    .flatMap(f => (f.jobs ?? last.current.get(f.server.id) ?? []).map(j => ({ j, server: f.server })))
    .sort((a, b) => (b.j.updated_at ?? '').localeCompare(a.j.updated_at ?? ''));
  const down = (fleet.data ?? []).filter(f => f.error);
  // GPU servers that answered now: where a run left on storage can continue
  const ready = (fleet.data ?? []).filter(f => f.jobs).map(f => f.server);
  const known = new Set(items.map(x => x.j.name));
  return (
    <>
      <PageHeader
        title="Runs"
        description={many ? <>Training runs on your {gpuServers.length} GPU servers.</> : <>Training runs on {gpuServers[0].name}.</>}
        actions={
          <a className="btn btn-primary" href={href({ page: 'new' })}>
            <Plus />
            New run
          </a>
        }
      />
      {down.map(f => {
        const m = reportOf(f.server);
        if (m)
          return (
            <section key={f.server.id} className="report-block" aria-label={`Runs on ${m.name}`}>
              <p className="report-head">
                {m.name} is {m.status === 'stopped' ? 'stopped' : 'offline'}. Its runs when last heard from ({ago(m.last_report!.at)})
                {m.status === 'stopped' ? ': start it from GPU servers to open them and their files.' : ':'}
              </p>
              <ReportRuns m={m} />
            </section>
          );
        return (
          <Callout key={f.server.id} kind="warn">
            {f.server.name} did not answer{items.some(x => x.server.id === f.server.id) ? ': its runs are shown as they were' : ''}. {f.error instanceof Error ? f.error.message : ''}
          </Callout>
        );
      })}
      {fleet.data && !items.length && (
        <Empty
          icon={<Activity />}
          action={
            <a className="btn btn-primary" href={href({ page: 'new' })}>
              Start the first run
            </a>
          }
        >
          {many ? 'Nothing has been trained on your GPU servers yet.' : 'Nothing has been trained on this server yet.'}
        </Empty>
      )}
      {items.length > 0 && (
        <div className={many ? 'runs has-server' : 'runs'} role="table" aria-label="Runs">
          <div className="runs-row runs-head" role="row">
            <span role="columnheader">Name</span>
            {many && <span role="columnheader">GPU server</span>}
            <span role="columnheader">Trigger</span>
            <span role="columnheader">Model</span>
            <span role="columnheader">Status</span>
            <span role="columnheader">Progress</span>
            <span role="columnheader" className="num">
              Updated
            </span>
          </div>
          {items.map(({ j, server }) => {
            const total = totalSteps(j);
            const p = j.config?.config?.process?.[0] ?? {};
            return (
              <a key={`${server.id}/${j.id}`} className="runs-row" role="row" href={href({ page: 'run', id: j.id, on: serverKey(server) })}>
                <span role="cell" className="runs-name">
                  {j.name}
                  {/* a queued run the worker holds back says why (e.g. a saved run on storage has its name) */}
                  {j.state === 'queued' && j.info?.startsWith('Waiting:') && <span className="runs-held">{j.info.replace(/^Waiting:\s*/, '')}</span>}
                </span>
                {many && (
                  <span role="cell" className="runs-server ellipsis">
                    {server.name}
                  </span>
                )}
                <span role="cell" className="runs-trigger">
                  {p.trigger_word ?? '–'}
                </span>
                <span role="cell" className="runs-model">
                  {p.model?.arch ?? '–'} · {p.network?.type ?? 'lora'}
                </span>
                <span role="cell" className="runs-state">
                  <StatePill state={j.state} />
                </span>
                <span role="cell" className="runs-progress">
                  <Progress value={j.step} max={total} />
                  <span className="num">
                    {j.step.toLocaleString()}
                    <span className="of"> / {total?.toLocaleString() ?? '?'}</span>
                  </span>
                </span>
                <span role="cell" className="runs-updated num">
                  {ago(j.updated_at)}
                </span>
              </a>
            );
          })}
        </div>
      )}
      {fleet.data && <SavedRuns ready={ready} known={known} />}
    </>
  );
}

/**
 * Runs kept on storage and run zips: what outlives a GPU server. Read from
 * the studio's own server (on the studio API, only what's on storage) or a
 * GPU server picked here, to load a zip onto it.
 */
function SavedRuns({ ready, known }: { ready: Server[]; known: Set<string> }) {
  const { home, gpuServers, health } = useStudio();
  const among = [...(home ? [home] : []), ...gpuServers.filter(s => s.id !== home?.id)];
  const { server, setPick } = usePick('runs.saved', among, home);
  const [cont, setCont] = useState<Left | null>(null);
  if (!server) return null;
  const h = health[server.id];
  const runsOnly = !!h && h !== 'down' && h.mode === 'studio-api';
  return (
    <section className="saved-runs" aria-label="Saved runs">
      <div className="saved-runs-head">
        <h2>Saved runs</h2>
        {among.length > 1 && <ServerPicker label="On" servers={among} value={server} onChange={setPick} hint="Your storage as the studio sees it, or a GPU server to load a run zip onto" />}
      </div>
      <DataPresets key={server.id} server={server} runsOnly={runsOnly} known={known} onContinue={(job, remote) => setCont({ job, remote })} />
      {cont && <ContinueDialog left={cont} ready={ready} onClose={() => setCont(null)} />}
    </section>
  );
}
