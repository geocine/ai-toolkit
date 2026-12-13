import { useState } from 'react';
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

/** The runs training on a dataset now, newest first (the dataset list's cards). */
export function trainingOn(name: string, fleet: Machine[] | undefined) {
  return (fleet ?? [])
    .filter(m => m.status === 'ready' && m.last_report)
    .flatMap(m => m.last_report!.runs.filter(r => (r.type === 'train' || !r.type) && active(r) && (r.datasets ?? []).includes(name)).map(r => ({ r, m })))
    .sort((a, b) => Number(b.r.state === 'running') - Number(a.r.state === 'running') || (b.r.updated_at ?? '').localeCompare(a.r.updated_at ?? ''));
}

/**
 * The run training on a dataset, on its card in the dataset list, as the GPU
 * server card shows it: name, step and speed, a progress bar. With more than
 * one, the latest shows and the others open below it.
 */
export function CardRuns({ runs }: { runs: ReturnType<typeof trainingOn> }) {
  const { gpuServers } = useStudio();
  const [open, setOpen] = useState(false);
  if (!runs.length) return null;
  const shown = open ? runs : runs.slice(0, 1);
  return (
    <div className="ds-card-runs">
      {shown.map(({ r, m }) => {
        const s = gpuServers.find(g => g.machine?.id === m.id);
        return (
          <div key={`${m.id}/${r.id}`} className="ds-card-run">
            <p className="monitor-run-head">
              {s ? (
                <a className="link ellipsis" href={href({ page: 'run', id: r.id, on: serverKey(s) })} title={`Open ${r.name} on ${m.name}`}>
                  {r.name}
                </a>
              ) : (
                <span className="ellipsis">{r.name}</span>
              )}
              <span className="num muted">
                {r.state === 'queued' ? 'queued' : r.total_steps ? `${r.step} / ${r.total_steps}` : `step ${r.step}`}
                {r.state === 'running' && r.speed ? ` · ${r.speed}` : ''}
              </span>
            </p>
            <Progress value={r.step} max={r.total_steps} indeterminate={r.state === 'running' && !r.total_steps} />
            {open && <small className="muted">on {m.name}</small>}
          </div>
        );
      })}
      {runs.length > 1 && (
        <button type="button" className="link ds-card-more" onClick={() => setOpen(o => !o)} aria-expanded={open}>
          {open ? 'Show less' : `${runs.length - 1} more training`}
        </button>
      )}
    </div>
  );
}
