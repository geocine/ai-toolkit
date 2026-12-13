import type { Machine, MachineReport, MachineReportRun } from '../lib/provisionTypes';
import { ago } from '../lib/format';
import { StatePill } from './ui';

// What a GPU server last told the studio (Machine.last_report), shown once it
// is offline: why it ended, which runs it had and where their results are.
// The studio reads it every 10 s while the server's tunnel is up.

const causeLabel: Record<string, string> = {
  done: 'when done',
  limit: 'time limit',
  idle: 'when idle',
  now: 'asked from the studio',
};

/** the server was ending itself when it was last heard from */
const ending = (r: MachineReport) => !!r.lifecycle && ['countdown', 'verifying', 'acting', 'done'].includes(r.lifecycle.state) && !!r.lifecycle.cause;

/** Why an offline server stopped, from its last report; null when nothing better than the server's detail is known. */
export function whyEnded(m: Machine): string | null {
  const r = m.last_report;
  if (!r || m.status === 'ready' || m.status === 'terminated') return null;
  if (ending(r)) {
    const l = r.lifecycle!;
    return `It stopped itself (${causeLabel[l.cause] ?? l.cause}): ${l.reason}`;
  }
  // stopped from the studio: its detail says so already
  if (m.status === 'stopped' && !m.detail.startsWith('Stopped by itself')) return null;
  if (m.status === 'stopped' || m.status === 'failed' || m.problem === 'unreachable') {
    return `It wasn't stopping itself when last heard from (${ago(r.at)}), so it likely crashed or ran out of memory. Open Logs to see its last lines.`;
  }
  return null;
}

/** where a run's results are, as far as the server said */
function whereResults(run: MachineReportRun, r: MachineReport): string {
  const checked = r.lifecycle?.results.find(x => x.job_name === run.name);
  if (checked?.safe && checked.via !== 'none') return `Saved: ${checked.detail || checked.via}`;
  if (checked && !checked.safe) return checked.detail;
  if (run.sync_remote) return `Kept on ${run.sync_remote}`;
  if (run.checkpoint) return `${run.checkpoint} is on this server`;
  return 'No saved files';
}

const steps = (run: MachineReportRun) => (run.total_steps ? `step ${run.step.toLocaleString()} of ${run.total_steps.toLocaleString()}` : `step ${run.step.toLocaleString()}`);

/** The runs an offline server had when it was last heard from. */
export function ReportRuns({ m, showServer }: { m: Machine; showServer?: boolean }) {
  const r = m.last_report;
  const runs = (r?.runs ?? []).filter(x => x.type === 'train' || !x.type);
  if (!r || !runs.length) return null;
  return (
    <ul className="report-runs" aria-label={`Runs on ${m.name}`}>
      {runs.map(run => (
        <li key={run.id} className="report-run">
          <span className="report-run-name">{run.name}</span>
          {showServer && <span className="muted">{m.name}</span>}
          <StatePill state={run.state} />
          <span className="muted num">{steps(run)}</span>
          <span className="report-run-where">{whereResults(run, r)}</span>
          {run.info && run.state === 'failed' && <span className="report-run-info">{run.info}</span>}
        </li>
      ))}
    </ul>
  );
}
