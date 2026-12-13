import { serverKey, useStudio } from '../lib/context';
import { ago } from '../lib/format';
import type { Machine, MachineReportRun } from '../lib/provisionTypes';
import { href } from '../lib/route';
import { Progress, StatePill } from './ui';

// The runs that train on a dataset, on any GPU server this studio rented:
// read from each server's last report (Machine.last_report, every 10 s while
// it is up, kept after it stops), so a stopped server's runs still show.

const active = (r: MachineReportRun) => r.state === 'running' || r.state === 'queued' || r.state === 'stopping';

export function DatasetRuns({ name, fleet }: { name: string; fleet: Machine[] | undefined }) {
  const { gpuServers } = useStudio();
  const runs = (fleet ?? [])
    .filter(m => m.status !== 'terminated' && m.last_report)
    .flatMap(m => m.last_report!.runs.filter(r => (r.type === 'train' || !r.type) && (r.datasets ?? []).includes(name)).map(r => ({ r, m })))
    .sort((a, b) => Number(active(b.r)) - Number(active(a.r)) || (b.r.updated_at ?? '').localeCompare(a.r.updated_at ?? ''))
    .slice(0, 5);
  if (!runs.length) return null;
  const training = runs.filter(x => active(x.r)).length;
  return (
    <section className="ds-runs" aria-label="Runs on this dataset">
      <p className="ds-runs-head">{training ? `Training on this dataset now` : 'Runs on this dataset'}</p>
      <ul className="ds-runs-list">
        {runs.map(({ r, m }) => {
          const s = m.status === 'ready' ? gpuServers.find(g => g.machine?.id === m.id) : undefined;
          const body = (
            <>
              <span className="ds-run-name">{r.name}</span>
              <span className="muted">{m.name}</span>
              <StatePill state={r.state} />
              <span className="ds-run-progress">
                <Progress value={r.step} max={r.total_steps} />
                <span className="num muted">
                  {r.step.toLocaleString()}
                  {r.total_steps ? ` / ${r.total_steps.toLocaleString()}` : ''}
                </span>
              </span>
              <span className="muted num">{m.status === 'ready' ? ago(r.updated_at) : `server ${m.status}`}</span>
            </>
          );
          return (
            <li key={`${m.id}/${r.id}`}>
              {s ? (
                <a className="ds-run" href={href({ page: 'run', id: r.id, on: serverKey(s) })}>
                  {body}
                </a>
              ) : (
                <span className="ds-run">{body}</span>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
