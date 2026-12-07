import { Play } from 'lucide-react';
import { useState } from 'react';
import { ApiError, post, type Job, type PortableJob, type Server } from '../lib/api';
import { serverKey } from '../lib/context';
import { go, href } from '../lib/route';
import { Dialog } from './Dialog';
import { Select } from './Select';
import { Callout, ErrorNote } from './ui';

// Continue a run kept on storage on a GPU server you pick, from its newest
// checkpoint (POST /v1/portable/import there). Runs → Saved runs opens it.

export type Left = { remote: string; job: PortableJob };

/** a lease still held: the server that had the run may come back and keep training it */
const held = (j: PortableJob) => !!j.lease && new Date(j.lease.expires_at).getTime() > Date.now();

export function ContinueDialog({ left, ready, onClose }: { left: Left; ready: Server[]; onClose: () => void }) {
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
