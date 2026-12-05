import { Play } from 'lucide-react';
import { useState } from 'react';
import { ApiError, get, post, type Items, type Job, type PortableJob, type Remote, type Server } from '../lib/api';
import { serverKey } from '../lib/context';
import { ago } from '../lib/format';
import { go, href } from '../lib/route';
import { Dialog } from './Dialog';
import { Select } from './Select';
import { Callout, ErrorNote, Section, StatePill, useLoad } from './ui';

// Runs kept on storage that no GPU server here has: their server was stopped
// or deleted, or never synced back. Each can continue on a GPU server you
// pick, from its newest checkpoint (POST /v1/portable/import there).

type Left = { remote: string; job: PortableJob };

/** a lease still held: the server that had the run may come back and keep training it */
const held = (j: PortableJob) => !!j.lease && new Date(j.lease.expires_at).getTime() > Date.now();

export function LeftOnStorage({ home, ready, known }: { home: Server | null; ready: Server[]; known: Set<string> }) {
  // every storage the studio's server knows, and the runs kept there
  const kept = useLoad(
    home,
    async s => {
      const remotes = (await get<Items<Remote>>(s, '/v1/remotes')).items;
      const lists = await Promise.all(
        remotes.map(r =>
          get<Items<PortableJob>>(s, `/v1/portable/jobs?remote=${encodeURIComponent(r.name)}`).then(
            l => l.items.map(job => ({ remote: r.name, job })),
            () => [] as Left[],
          ),
        ),
      );
      return lists.flat();
    },
    [],
    60_000,
  );
  const [pick, setPick] = useState<Left | null>(null);
  const left = (kept.data ?? []).filter(x => x.job.state !== 'completed' && !known.has(x.job.name)).sort((a, b) => b.job.updated_at.localeCompare(a.job.updated_at));
  if (!left.length) return null;
  return (
    <Section
      title="Left on storage"
      description="Runs kept on storage that none of your GPU servers has now: their server was stopped or deleted. Continue one on a GPU server, from its newest checkpoint."
    >
      <ul className="card left-runs">
        {left.map(x => (
          <li key={`${x.remote}/${x.job.name}`} className="left-run">
            <span className="runs-name">{x.job.name}</span>
            <StatePill state={x.job.state} />
            <span className="muted num">
              step {x.job.step.toLocaleString()} · {x.remote} · {ago(x.job.updated_at)}
            </span>
            <button type="button" className="btn btn-sm" onClick={() => setPick(x)}>
              <Play />
              Continue on…
            </button>
          </li>
        ))}
      </ul>
      {pick && <ContinueDialog left={pick} ready={ready} onClose={() => setPick(null)} />}
    </Section>
  );
}

function ContinueDialog({ left, ready, onClose }: { left: Left; ready: Server[]; onClose: () => void }) {
  const { job, remote } = left;
  const [id, setId] = useState(ready[0]?.id ?? '');
  const server = ready.find(s => s.id === id) ?? null;
  const [start, setStart] = useState(true);
  const lease = held(job);
  const [takeOver, setTakeOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const run = async () => {
    if (!server) return;
    setBusy(true);
    setError(null);
    try {
      const j = await post<Job>(server, '/v1/portable/import', { remote, name: job.name, start, force: lease && takeOver });
      go({ page: 'run', id: j.id, on: serverKey(server) });
    } catch (e) {
      if (e instanceof ApiError && e.status === 404 && /remote/i.test(e.message))
        setError(new Error(`${server.name} has no storage named ${remote}, so it can't read the run. Create a GPU server that copies this storage (New GPU server → Storage), then continue there.`));
      else setError(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      title={`Continue ${job.name}`}
      description={`From step ${job.step.toLocaleString()}, its newest checkpoint on ${remote}. The run and its dataset are copied to the GPU server you pick.`}
      onClose={onClose}
      footer={
        <>
          <button className="btn btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button className="btn btn-primary" disabled={!server || busy || (lease && !takeOver)} onClick={run}>
            <Play />
            {busy ? 'Copying…' : start ? 'Continue training' : 'Copy it there'}
          </button>
        </>
      }
    >
      {ready.length ? (
        <div className="form-grid">
          <label className="field field-wide">
            <span>GPU server</span>
            <Select value={id} onChange={e => setId(e.target.value)}>
              {ready.map(s => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </Select>
          </label>
          <label className="check field-wide">
            <input type="checkbox" checked={start} onChange={e => setStart(e.target.checked)} />
            Start training right away
          </label>
          {lease && (
            <label className="check field-wide">
              <input type="checkbox" checked={takeOver} onChange={e => setTakeOver(e.target.checked)} />
              {job.lease!.node_label} still holds this run until {new Date(job.lease!.expires_at).toLocaleTimeString()}. Take it over: if that server comes back, it stops training this run.
            </label>
          )}
        </div>
      ) : (
        <Callout>
          No GPU server is answering. <a href={href({ page: 'rent' })}>Rent one</a> with this storage copied, then continue here.
        </Callout>
      )}
      <ErrorNote error={error} />
    </Dialog>
  );
}
