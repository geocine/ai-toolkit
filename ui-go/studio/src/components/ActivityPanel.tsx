// What is running and costing money right now, on every page (the sidebar
// foot): GPU servers that bill (running, starting, or stopped with a disk), and
// the work on them: training runs, Generate engines, captioning. Each line opens
// the page that manages it. Polled every 20 s; quiet when nothing runs.
import { useEffect, useState } from 'react';
import { get, type Items, type Job, type Server } from '../lib/api';
import { useStudio } from '../lib/context';
import type { Machine } from '../lib/provisionTypes';
import { href } from '../lib/route';

const costs = (m: Machine) => (['terminated', 'failed'].includes(m.status) ? 0 : m.status === 'stopped' ? (m.stopped_price_per_hour ?? 0) : (m.price_per_hour ?? 0));
const usd = (n: number) => `$${n < 10 ? n.toFixed(2) : n.toFixed(0)}/h`;

interface Activity {
  up: Machine[];
  stopped: Machine[];
  burn: number;
  training: string[];
  engines: number;
  captions: number;
  queued: number;
}

export function ActivityPanel() {
  const { home, gpuServers } = useStudio();
  const [a, setA] = useState<Activity | null>(null);
  const key = gpuServers.map(s => s.id).join('|') + (home?.id ?? '');
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      const machines = home
        ? await get<Items<Machine>>(home, '/v1/machines', AbortSignal.timeout(15000)).then(
            r => r.items,
            () => [] as Machine[],
          )
        : [];
      const jobs = (
        await Promise.all(
          gpuServers.map((s: Server) =>
            get<Items<Job>>(s, '/v1/jobs', AbortSignal.timeout(15000)).then(
              r => r.items,
              () => [] as Job[],
            ),
          ),
        )
      ).flat();
      if (!alive) return;
      const billing = machines.filter(m => costs(m) > 0);
      const active = jobs.filter(j => ['running', 'stopping'].includes(j.state));
      const isTrain = (j: Job) => !j.type || j.type === 'train';
      setA({
        up: billing.filter(m => m.status !== 'stopped'),
        stopped: billing.filter(m => m.status === 'stopped'),
        burn: billing.reduce((n, m) => n + costs(m), 0),
        training: active.filter(isTrain).map(j => j.name),
        engines: active.filter(j => j.type === 'inference').length,
        captions: active.filter(j => j.type === 'caption').length,
        queued: jobs.filter(j => j.state === 'queued' && j.type !== 'inference').length,
      });
    };
    tick();
    const t = setInterval(tick, 20_000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!a) return null;
  const busy = a.up.length + a.training.length + a.engines + a.captions > 0;
  const idleEngine = a.engines > 0 && !a.training.length;
  return (
    <div className={`activity${busy ? ' is-busy' : ''}`} role="status" aria-live="polite">
      <div className="activity-head">
        <span className="activity-dot" aria-hidden />
        <span>{busy ? 'Running now' : a.stopped.length ? 'Nothing running' : 'Nothing running or billing'}</span>
        {a.burn > 0 && <span className="activity-burn num">{usd(a.burn)}</span>}
      </div>
      {a.up.length > 0 && (
        <a href={href({ page: 'monitor' })} title={a.up.map(m => `${m.name} (${m.status}${m.price_per_hour ? `, ${usd(m.price_per_hour)}` : ''})`).join('\n')}>
          {a.up.length === 1 ? `1 GPU server ${a.up[0].status === 'ready' ? 'up' : a.up[0].status}` : `${a.up.length} GPU servers up`}
        </a>
      )}
      {a.stopped.length > 0 && (
        <a href={href({ page: 'monitor' })} title="Stopped servers still bill for their disk">
          {a.stopped.length === 1 ? '1 stopped server (disk)' : `${a.stopped.length} stopped servers (disk)`}
        </a>
      )}
      {a.training.length > 0 && (
        <a href={href({ page: 'runs' })} title={a.training.join('\n')}>
          {a.training.length === 1 ? `Training ${a.training[0]}` : `${a.training.length} runs training`}
          {a.queued > 0 ? `, ${a.queued} queued` : ''}
        </a>
      )}
      {a.engines > 0 && (
        <a href={href({ page: 'generate' })} title={idleEngine ? 'A loaded engine keeps the GPU server busy; stop it on Generate when done' : undefined}>
          {a.engines === 1 ? 'Generate engine on' : `${a.engines} Generate engines on`}
        </a>
      )}
      {a.captions > 0 && <a href={href({ page: 'datasets' })}>{a.captions === 1 ? 'Captioning a dataset' : `Captioning ${a.captions} datasets`}</a>}
    </div>
  );
}
