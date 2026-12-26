import { Activity, ArrowDown, ArrowUp, Plus } from 'lucide-react';
import { useRef, useState } from 'react';
import { ContinueDialog, type Left } from '../components/LeftOnStorage';
import { ReportRuns } from '../components/OfflineReport';
import { DataPresets } from './DataPresets';
import { Callout, Empty, ErrorNote, NeedGpu, PageHeader, Progress, ServerPicker, StatePill, useLoad } from '../components/ui';
import { ApiError, get, post, type Items, type Job, type Server } from '../lib/api';
import { serverKey, usePick, useStudio } from '../lib/context';
import { ago } from '../lib/format';
import type { Machine } from '../lib/provisionTypes';
import { href } from '../lib/route';

export const totalSteps = (j: Job): number | null => j.total_steps ?? j.config?.config?.process?.[0]?.train?.steps ?? null;

/** One GPU server's runs, or why they could not be read. */
type Fleet = { server: Server; jobs: Job[] | null; allJobs: Job[] | null; error: unknown }[];

const stateRank = (s: Job['state']) => (s === 'running' || s === 'starting' || s === 'stopping' ? 0 : s === 'queued' ? 1 : 2);
const queueOrder = (a: Job, b: Job) => (a.queue_position ?? 0) - (b.queue_position ?? 0) || (a.created_at ?? '').localeCompare(b.created_at ?? '') || a.id.localeCompare(b.id);

export function Runs() {
  const { gpuServers, fleetReady, home } = useStudio();
  const keys = gpuServers.map(s => `${s.id} ${s.base} ${s.token}`).join('|');
  const [reordering, setReordering] = useState(false);
  const [reorderErr, setReorderErr] = useState<unknown>(null);
  // every GPU server at once; one that does not answer only loses its own rows
  const fleet = useLoad(
    gpuServers.length ? gpuServers[0] : null,
    () =>
      Promise.all(
        gpuServers.map(server =>
          get<Items<Job>>(server, '/v1/jobs', AbortSignal.timeout(15000)).then(
            r => ({ server, jobs: r.items.filter(j => j.type === 'train' || !j.type), allJobs: r.items, error: null as unknown }),
            error => ({ server, jobs: null, allJobs: null, error }),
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
  const last = useRef(new Map<string, { jobs: Job[]; allJobs: Job[] }>());
  for (const f of fleet.data ?? []) if (f.jobs && f.allJobs) last.current.set(f.server.id, { jobs: f.jobs, allJobs: f.allJobs });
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
  const rawItems = (fleet.data ?? []).flatMap(f => (f.jobs ?? last.current.get(f.server.id)?.jobs ?? []).map(j => ({ j, server: f.server })));
  // full queued order per (server, gpu_ids) across ALL job types (so caption/other jobs keep their relative slots)
  const fullQueues = new Map<string, Job[]>();
  for (const f of fleet.data ?? []) {
    const all = f.allJobs ?? last.current.get(f.server.id)?.allJobs ?? [];
    for (const j of all) {
      if (j.state !== 'queued') continue;
      const k = `${f.server.id}\0${j.gpu_ids}`;
      const list = fullQueues.get(k) ?? [];
      list.push(j);
      fullQueues.set(k, list);
    }
  }
  const queuePos = new Map<string, { pos: number; trainIndex: number; trainTotal: number; trainList: Job[]; fullList: Job[] }>();
  for (const [k, fullList] of fullQueues) {
    fullList.sort(queueOrder);
    const trainList = fullList.filter(j => j.type === 'train' || !j.type);
    const fullIdx = new Map(fullList.map((j, i) => [j.id, i]));
    trainList.forEach((j, ti) => queuePos.set(`${k}\0${j.id}`, { pos: fullIdx.get(j.id) ?? ti, trainIndex: ti, trainTotal: trainList.length, trainList, fullList }));
  }
  // strictly transitive ordering: active first, then queued grouped by server+gpu in queue order, then finished newest first
  const items = [...rawItems].sort((a, b) => {
    const ra = stateRank(a.j.state);
    const rb = stateRank(b.j.state);
    if (ra !== rb) return ra - rb;
    if (ra === 1) {
      const sCmp = a.server.name.localeCompare(b.server.name) || a.server.id.localeCompare(b.server.id);
      if (sCmp !== 0) return sCmp;
      const gCmp = a.j.gpu_ids.localeCompare(b.j.gpu_ids);
      if (gCmp !== 0) return gCmp;
      return queueOrder(a.j, b.j);
    }
    return (b.j.updated_at ?? '').localeCompare(a.j.updated_at ?? '') || a.j.id.localeCompare(b.j.id);
  });
  const moveQueued = async (server: Server, gpuIds: string, fullList: Job[], trainList: Job[], fromTrain: number, toTrain: number) => {
    if (reordering || toTrain < 0 || toTrain >= trainList.length) return;
    const idA = trainList[fromTrain].id;
    const idB = trainList[toTrain].id;
    const next = fullList.map(x => x.id);
    const idxA = next.indexOf(idA);
    const idxB = next.indexOf(idB);
    if (idxA < 0 || idxB < 0) return;
    [next[idxA], next[idxB]] = [next[idxB], next[idxA]];
    setReordering(true);
    setReorderErr(null);
    try {
      await post(server, `/v1/queues/${encodeURIComponent(gpuIds)}/reorder`, { job_ids: next });
      await fleet.reload();
    } catch (e) {
      if (e instanceof ApiError && (e.status === 404 || e.status === 405)) {
        setReorderErr(new Error(`Reordering queued runs is not supported on ${server.name} yet (update the GPU worker image).`));
      } else {
        setReorderErr(e);
      }
    } finally {
      setReordering(false);
    }
  };
  const down = (fleet.data ?? []).filter(f => f.error);
  // GPU servers that answered now: where a run left on storage can continue
  const ready = (fleet.data ?? []).filter(f => f.jobs).map(f => f.server);
  const known = new Set(items.map(x => x.j.name));
  // runs currently training or queued on a connected GPU server (by name)
  const activeRuns = new Map<string, { server: Server; job: Job }>();
  for (const { j, server } of items) {
    if (j.state !== 'running' && j.state !== 'starting' && j.state !== 'stopping' && j.state !== 'queued') continue;
    if (!activeRuns.has(j.name) || j.state !== 'queued') activeRuns.set(j.name, { server, job: j });
  }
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
      <ErrorNote error={reorderErr} />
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
            const q = j.state === 'queued' ? queuePos.get(`${server.id}\0${j.gpu_ids}\0${j.id}`) : undefined;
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
                  <StatePill state={j.state} label={q ? `Queued #${q.pos + 1}` : undefined} />
                  {q && q.trainTotal > 1 && (
                    <span className="runs-queue-btns">
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost btn-icon"
                        disabled={reordering || q.trainIndex === 0}
                        aria-label={`Move ${j.name} earlier in queue`}
                        title="Move up in queue"
                        onClick={e => {
                          e.preventDefault();
                          e.stopPropagation();
                          moveQueued(server, j.gpu_ids, q.fullList, q.trainList, q.trainIndex, q.trainIndex - 1);
                        }}
                      >
                        <ArrowUp size={13} />
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost btn-icon"
                        disabled={reordering || q.trainIndex === q.trainTotal - 1}
                        aria-label={`Move ${j.name} later in queue`}
                        title="Move down in queue"
                        onClick={e => {
                          e.preventDefault();
                          e.stopPropagation();
                          moveQueued(server, j.gpu_ids, q.fullList, q.trainList, q.trainIndex, q.trainIndex + 1);
                        }}
                      >
                        <ArrowDown size={13} />
                      </button>
                    </span>
                  )}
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
      {fleet.data && <SavedRuns ready={ready} known={known} activeRuns={activeRuns} />}
    </>
  );
}

/**
 * Runs kept on storage and run zips: what outlives a GPU server. Read from
 * the studio's own server (on the studio API, only what's on storage) or a
 * GPU server picked here, to load a zip onto it.
 */
function SavedRuns({ ready, known, activeRuns }: { ready: Server[]; known: Set<string>; activeRuns?: Map<string, { server: Server; job: Job }> }) {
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
      <DataPresets key={server.id} server={server} runsOnly={runsOnly} known={known} activeRuns={activeRuns} onContinue={(job, remote) => setCont({ job, remote })} />
      {cont && <ContinueDialog left={cont} ready={ready} onClose={() => setCont(null)} />}
    </section>
  );
}
