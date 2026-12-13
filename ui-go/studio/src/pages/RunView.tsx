import { ArrowLeft, Camera, Check, CopyPlus, Download, FileArchive, OctagonX, Pencil, Play, Save, Sparkles, Square, Trash2, Upload as UploadIcon, X } from 'lucide-react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { Confirm } from '../components/Dialog';
import { ExportDialog } from '../components/ExportDialog';
import { LossChart } from '../components/LossChart';
import { Callout, ErrorNote, NeedServer, Progress, Section, StatePill, useLoad } from '../components/ui';
import {
  call,
  del,
  get,
  mediaUrl,
  post,
  signedDownload,
  streamEvents,
  trainingFilePath,
  type Checkpoint,
  type DatasetSnapshot,
  type Items,
  type Job,
  type JobConfig,
  type JobState,
  type LossSeries,
  type Remote,
  type Sample,
  type Server,
  type SyncStatus,
  type Upload,
} from '../lib/api';
import { useServer, useStudio } from '../lib/context';
import { JobEditor } from '../components/editor/JobEditor';
import { serverArchs } from '../lib/archs';
import { save as saveStored } from '../lib/store';
import { ago, bytes, duration, stepsPerSecond } from '../lib/format';
import { go, href } from '../lib/route';
import { totalSteps } from './Runs';
import { Select } from '../components/Select';
import { Rating } from '../components/Rating';

const ACTIVE = ['queued', 'starting', 'running', 'stopping'];

export function RunView({ id }: { id: string }) {
  const server = useServer();
  const job = useLoad(server, s => get<Job>(s, `/v1/jobs/${id}`), [id], 15000);
  const samples = useLoad(server, s => get<Items<Sample>>(s, `/v1/jobs/${id}/samples`), [id]);
  const checkpoints = useLoad(server, s => get<Items<Checkpoint>>(s, `/v1/jobs/${id}/checkpoints`), [id]);
  const loss = useLoad(server, s => get<LossSeries>(s, `/v1/jobs/${id}/loss?limit=20000`), [id]);
  const sync = useLoad(server, s => get<SyncStatus>(s, `/v1/jobs/${id}/sync`).catch(() => null), [id], 30000);
  const uploads = useLoad(server, s => get<Items<Upload>>(s, `/v1/uploads?job_id=${id}`), [id]);
  const remotes = useLoad(server, s => get<Items<Remote>>(s, '/v1/remotes').catch(() => ({ items: [] as Remote[] })), []);
  const [live, setLive] = useState<boolean | null>(null);
  const [log, setLog] = useState('');
  const [error, setError] = useState<unknown>(null);
  const [view, setView] = useState<Sample | null>(null);
  const [exporting, setExporting] = useState(false);

  // live updates: progress and state into the job, files and loss as they land
  useEffect(() => {
    if (!server) return;
    return streamEvents(
      server,
      `job_id=${encodeURIComponent(id)}`,
      e => {
        switch (e.type) {
          case 'job.progress':
            job.setData(j => (j ? { ...j, step: e.data.step, total_steps: e.data.total_steps ?? j.total_steps, speed: e.data.speed, info: e.data.info } : j));
            break;
          case 'job.state':
          case 'job.attempt':
            job.reload();
            break;
          case 'job.checkpoint':
            checkpoints.reload();
            break;
          case 'job.sample':
            samples.reload();
            break;
          case 'job.loss':
            loss.setData(l => {
              const pts = e.data.points as { step: number; key: string; value: number }[];
              // a run with no loss yet has no key: take it from the first points
              const keys = l?.keys?.length ? l.keys : [...new Set(pts.map(p => p.key))];
              const key = l?.key || (keys.includes('loss/loss') ? 'loss/loss' : (keys.find(k => k.startsWith('loss')) ?? keys[0]));
              const add = pts.filter(p => p.key === key);
              return add.length ? { keys, key, points: [...(l?.points ?? []), ...add] } : l;
            });
            break;
          case 'job.sync':
            sync.reload();
            break;
          case 'upload.state':
            uploads.reload();
            break;
          case 'job.log':
            setLog(prev => (prev + e.data.text).slice(-20000));
            break;
        }
      },
      on => {
        // the stream starts at "now": catch up on whatever landed before it
        // connected (or while it was down)
        if (on) {
          job.reload();
          samples.reload();
          checkpoints.reload();
          loss.reload();
        }
        setLive(on);
      },
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [server, id]);

  useEffect(() => {
    if (!view) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setView(null);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [view]);

  // seed the log tail once
  useEffect(() => {
    if (!server) return;
    get<{ text: string }>(server, `/v1/jobs/${id}/log?offset=-8000`).then(
      r => setLog(r.text),
      () => undefined,
    );
  }, [server, id]);

  // deleting the run: a queued or running one is stopped first (the server refuses to delete a busy run)
  const [askDelete, setAskDelete] = useState(false);
  const [withFiles, setWithFiles] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const remove = async () => {
    if (!server) return;
    setDeleting(true);
    setError(null);
    try {
      let cur = job.data;
      if (cur && (cur.state === 'queued' || cur.state === 'running')) cur = await post<Job>(server, `/v1/jobs/${id}/stop`);
      for (let i = 0; i < 60 && cur && ['queued', 'running', 'stopping'].includes(cur.state); i++) {
        await new Promise(r => setTimeout(r, 1000));
        cur = await get<Job>(server, `/v1/jobs/${id}`);
      }
      await del(server, `/v1/jobs/${id}${withFiles ? '?files=true' : ''}`);
      go({ page: 'runs' });
    } catch (e) {
      setError(e);
      setDeleting(false);
      setAskDelete(false);
    }
  };

  const act = useCallback(
    async (action: 'start' | 'stop' | 'kill' | 'sample_now' | 'save_now') => {
      if (!server) return;
      setError(null);
      try {
        job.setData(await post<Job>(server, `/v1/jobs/${id}/${action}`));
      } catch (e) {
        setError(e);
      }
    },
    [server, id, job],
  );

  const byStep = useMemo(() => {
    const m = new Map<number, Sample[]>();
    for (const s of samples.data?.items ?? []) {
      const k = s.step ?? -1;
      m.set(k, [...(m.get(k) ?? []), s]);
    }
    return [...m.entries()].sort((a, b) => b[0] - a[0]);
  }, [samples.data]);

  if (!server) return <NeedServer title="Run" />;
  const j = job.data;
  if (!j) return <ErrorNote error={job.error} />;

  const total = totalSteps(j);
  const sps = stepsPerSecond(j.speed);
  const eta = sps && total && j.state === 'running' ? (total - j.step) / sps : null;
  const p = j.config?.config?.process?.[0] ?? {};
  const ckpts = checkpoints.data?.items ?? [];

  const facts: { label: string; value: ReactNode; mono?: boolean; wide?: boolean }[] = [
    { label: 'GPU server', value: server.name },
    { label: 'Trigger', value: p.trigger_word ?? '–' },
    { label: 'Model', value: p.model?.name_or_path ?? '–', mono: true, wide: true },
    {
      label: 'Network',
      value: (
        <>
          {p.network?.type ?? '–'} {p.network?.linear}
          {p.network?.lokr_factor !== undefined && ` / f${p.network.lokr_factor}`}
        </>
      ),
    },
    { label: 'Optimizer', value: p.train?.optimizer ?? '–', mono: true },
    { label: 'GPU', value: j.gpu_ids || '–' },
    { label: 'Attempts', value: j.attempts },
  ];
  if (sync.data?.remote)
    facts.push({
      label: 'Portable on',
      wide: true,
      value: (
        <>
          {sync.data.remote}
          {sync.data.last_sync_at && (
            <span className="fact-note">
              {' '}
              · synced {ago(sync.data.last_sync_at)}
              {sync.data.step != null ? ` at step ${sync.data.step}` : ''}
            </span>
          )}
          {sync.data.last_error && <span className="warn"> · sync error: {sync.data.last_error}</span>}
        </>
      ),
    });

  const liveLabel = live === null ? 'Connecting' : live ? 'Live' : 'Reconnecting';
  const prompt = view ? String(p.sample?.samples?.[view.index ?? -1]?.prompt ?? '').replaceAll('[trigger]', p.trigger_word ?? '[trigger]') : '';

  return (
    <>
      <a className="back" href={href({ page: 'runs' })}>
        <ArrowLeft aria-hidden />
        Runs
      </a>
      {askDelete && (
        <Confirm title={`Delete ${j.name}?`} confirm="Delete run" busy={deleting} busyText="Deleting…" onConfirm={remove} onClose={() => !deleting && setAskDelete(false)}>
          <p>It leaves this server's run list{j.state === 'queued' ? ' (it is stopped first, so it never starts)' : ''}. A copy saved on storage stays under Runs, Saved runs.</p>
          <label className="check">
            <input type="checkbox" checked={withFiles} onChange={e => setWithFiles(e.target.checked)} />
            Also delete its files on this server (checkpoints, samples, log)
          </label>
        </Confirm>
      )}
      <header className="run-head">
        <div className="run-title">
          <h1>{j.name}</h1>
          <StatePill state={j.state} />
          <span className={`live live-${live === null ? 'wait' : live ? 'on' : 'off'}`} title={live ? 'Live updates' : 'Waiting for the event stream'}>
            <span className="dot" aria-hidden />
            {liveLabel}
          </span>
          <div className="run-actions">
            <button className="btn" onClick={() => setExporting(true)}>
              <FileArchive />
              Export
            </button>
            <UseAsNewRun config={j.config} name={j.name} />
            {j.latest_checkpoint && <TryIt server={server} checkpoint={j.latest_checkpoint} arch={j.config?.config?.process?.[0]?.model?.arch} />}
            {ACTIVE.includes(j.state) ? (
              <>
                {j.state === 'running' && (
                  <>
                    <button className="btn" onClick={() => act('sample_now')}>
                      <Camera />
                      Sample now
                    </button>
                    <button className="btn" onClick={() => act('save_now')}>
                      <Save />
                      Save now
                    </button>
                  </>
                )}
                {j.state === 'stopping' ? (
                  <button className="btn btn-danger" onClick={() => confirm('Force-kill the trainer? Unsaved steps are lost.') && act('kill')}>
                    <OctagonX />
                    Force stop
                  </button>
                ) : (
                  <button className="btn btn-danger" onClick={() => act('stop')}>
                    <Square />
                    Stop
                  </button>
                )}
              </>
            ) : (
              j.state !== 'completed' && (
                <button className="btn btn-primary" onClick={() => act('start')}>
                  <Play />
                  {j.step > 0 ? `Resume from ${j.latest_checkpoint?.step ?? 'last checkpoint'}` : 'Start'}
                </button>
              )
            )}
            {j.state !== 'running' && j.state !== 'stopping' && (
              <button className="btn btn-ghost btn-danger" disabled={deleting} onClick={() => setAskDelete(true)}>
                <Trash2 />
                {deleting ? 'Deleting…' : 'Delete'}
              </button>
            )}
          </div>
        </div>
        <div className="run-progress">
          <Progress value={j.step} max={total} />
          <dl className="run-stats">
            <div>
              <dt className="visually-hidden">Step</dt>
              <dd>
                {j.step.toLocaleString()}
                <span className="of"> / {total?.toLocaleString() ?? '?'}</span>
              </dd>
            </div>
            <div>
              <dt className="visually-hidden">Speed</dt>
              <dd>{sps ? `${sps.toFixed(2)} it/s` : j.speed || '– it/s'}</dd>
            </div>
            <div>
              <dt>ETA</dt>
              <dd>{eta !== null ? duration(eta) : '–'}</dd>
            </div>
          </dl>
        </div>
        {j.info && <p className="run-info">{j.info}</p>}
        {j.info && /gated repo|401 Client Error|Repo model .* is gated|huggingface\.co.*(restricted|authenticated)/i.test(j.info) && (
          <GatedModel
            server={server}
            denied={/\b403\b|not in the authorized list|awaiting a review/i.test(j.info)}
            onStart={j.state === 'queued' || j.state === 'running' ? undefined : () => act('start')}
          />
        )}
        <ErrorNote error={error} />
        <dl className="card facts run-facts">
          {facts.map(f => (
            <div key={f.label} className={f.wide ? 'fact-wide' : undefined}>
              <dt>{f.label}</dt>
              <dd className={f.mono ? 'mono' : undefined} title={typeof f.value === 'string' ? f.value : undefined}>
                {f.value}
              </dd>
            </div>
          ))}
        </dl>
      </header>

      <RunSettings job={j} server={server} onSaved={job.setData} />

      <Section title="Samples" description={byStep.length ? 'Grouped by step, newest first.' : undefined}>
        {!byStep.length && <p className="quiet-note">Samples appear here as the trainer writes them.</p>}
        {byStep.map(([step, list]) => (
          <div key={step} className="sample-set">
            <p className="sample-step">{step >= 0 ? `Step ${step.toLocaleString()}` : 'Other'}</p>
            <div className="sample-grid">
              {list.map(s => (
                <button key={s.name} className="sample" onClick={() => setView(s)} title={s.index !== null ? `Prompt ${s.index + 1}` : s.name} aria-label={`Open ${s.name}`}>
                  <img src={mediaUrl(server, s.path, true)} alt={s.name} loading="lazy" />
                </button>
              ))}
            </div>
          </div>
        ))}
      </Section>

      <Section title="Loss" actions={loss.data?.key && <span className="mono chart-key">{loss.data.key}</span>}>
        <div className="card chart-card">
          <LossChart points={loss.data?.points ?? []} checkpoints={ckpts.map(c => c.step).filter((s): s is number => s !== null)} totalSteps={total} />
        </div>
      </Section>

      {(['completed', 'stopped', 'failed', 'interrupted'] as JobState[]).includes(j.state) && (
        <Section title="How did it turn out?" description="Your rating stays with the run, on its storage too, to learn which settings work.">
          <Rating
            outcome={j.outcome}
            onRate={async o => job.setData(o ? await call<Job>(server, 'PUT', `/v1/jobs/${j.id}/outcome`, o) : await call<Job>(server, 'DELETE', `/v1/jobs/${j.id}/outcome`))}
          />
          <TrainedOn server={server} jobId={j.id} />
        </Section>
      )}

      <Section title="Checkpoints">
        <Checkpoints job={j} items={ckpts} remotes={remotes.data?.items ?? []} uploads={uploads.data?.items ?? []} synced={sync.data} onUpload={uploads.reload} onJob={job.setData} />
      </Section>

      <Section title="Log">
        <LogTail text={log} />
      </Section>

      {exporting && <ExportDialog server={server} job={j} onClose={() => setExporting(false)} />}

      {/* portalled so it sits above the shell's stacking contexts */}
      {view &&
        createPortal(
          <div className="lightbox" onClick={() => setView(null)} role="dialog" aria-modal="true" aria-label={view.name}>
            <figure className="lightbox-panel">
              <img src={mediaUrl(server, view.path)} alt={view.name} />
              <figcaption>
                <div>
                  <p className="lightbox-title">
                    Step {view.step?.toLocaleString() ?? '?'} · prompt {view.index !== null ? view.index + 1 : '?'}
                  </p>
                  {prompt && <p className="lightbox-prompt">{prompt}</p>}
                </div>
                <button className="btn btn-ghost btn-icon" onClick={() => setView(null)} aria-label="Close">
                  <X />
                </button>
              </figcaption>
            </figure>
          </div>,
          document.body,
        )}
    </>
  );
}

/** What the run's latest attempt started from, against the dataset now. */
function TrainedOn({ server, jobId }: { server: Server; jobId: string }) {
  const snap = useLoad(server, s => get<DatasetSnapshot>(s, `/v1/jobs/${jobId}/dataset-snapshot`).catch(() => null), [jobId]);
  const d = snap.data;
  if (!d?.recorded) return null;
  return (
    <ul className="trained-on">
      {d.datasets.map(x => {
        const n = x.added.length + x.removed.length + x.changed.length;
        const parts = [x.changed.length ? `${x.changed.length} changed` : '', x.added.length ? `${x.added.length} added` : '', x.removed.length ? `${x.removed.length} removed` : ''].filter(Boolean);
        return (
          <li key={x.name} className="quiet-note" title={[...x.changed, ...x.added, ...x.removed].slice(0, 20).join('\n') || undefined}>
            Trained on <strong>{x.name}</strong>: {x.images} images, {x.files} files with captions.{' '}
            {x.missing ? 'The dataset is no longer on this server.' : n ? `Since then: ${parts.join(', ')}.` : 'Unchanged since.'}
          </li>
        );
      })}
    </ul>
  );
}

function Checkpoints({
  job,
  items,
  remotes,
  uploads,
  synced,
  onUpload,
  onJob,
}: {
  job: Job;
  items: Checkpoint[];
  remotes: Remote[];
  uploads: Upload[];
  /** the run's portable sync: checkpoints up to its step are already on that remote */
  synced: SyncStatus | null | undefined;
  onUpload: () => void;
  onJob: (j: Job) => void;
}) {
  const server = useServer()!;
  const [remote, setRemote] = useState('');
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState('');
  if (!items.length) return <p className="quiet-note">Checkpoints appear every {job.config?.config?.process?.[0]?.save?.save_every ?? '…'} steps.</p>;
  // already on the sync remote: its sync keeps the newest step checkpoint (older ones are pruned) and the final file
  const onSyncRemote = (c: Checkpoint) =>
    !!synced?.remote &&
    synced.step != null &&
    (c.step != null ? c.step === synced.step : job.state === 'completed' && !!synced.last_sync_at && Date.parse(synced.last_sync_at) >= Date.parse(String(c.modified)));
  const uploadFor = (c: Checkpoint) => uploads.find(u => u.path.replace(/\\/g, '/').endsWith('/' + c.name));
  const dl = async (c: Checkpoint) => {
    setBusy(c.name);
    setError(null);
    try {
      // a signed link: the browser streams the file to disk, nothing in memory
      await signedDownload(server, trainingFilePath(job.name + '/' + c.name));
    } catch (e) {
      setError(e);
    } finally {
      setBusy('');
    }
  };
  // the checkpoint picked as the run's result (agents read it as job.chosen)
  const choose = async (c: Checkpoint | null) => {
    setError(null);
    try {
      onJob(c ? await call<Job>(server, 'PUT', `/v1/jobs/${job.id}/chosen`, { file: c.name }) : await call<Job>(server, 'DELETE', `/v1/jobs/${job.id}/chosen`));
    } catch (e) {
      setError(e);
    }
  };
  const push = async (c: Checkpoint) => {
    if (!remote) return;
    setError(null);
    try {
      await post(server, '/v1/uploads', { remote, job_id: job.id, checkpoint: c.name });
      onUpload();
    } catch (e) {
      setError(e);
    }
  };
  return (
    <>
      {remotes.length > 0 && (
        <div className="ckpt-toolbar">
          <label className="field field-inline">
            <span>Push to</span>
            <Select value={remote} onChange={e => setRemote(e.target.value)}>
              <option value="">Choose a remote</option>
              {remotes.map(r => (
                <option key={r.id} value={r.name}>
                  {r.name} ({r.kind})
                </option>
              ))}
            </Select>
          </label>
        </div>
      )}
      <ErrorNote error={error} />
      <div className="table-wrap">
        <table className="table ckpts">
          <thead>
            <tr>
              <th className="num">Step</th>
              <th>File</th>
              <th className="num">Size</th>
              <th>Saved</th>
              <th>
                <span className="visually-hidden">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {[...items].reverse().map(c => {
              const u = uploadFor(c);
              return (
                <tr key={c.name}>
                  <td className="num step-cell">{c.step?.toLocaleString() ?? 'Final'}</td>
                  <td className="mono file-cell" title={c.name}>
                    {c.name}
                    {job.chosen?.file === c.name && <span className="badge tone-ok chosen-badge">Chosen</span>}
                  </td>
                  <td className="num">{bytes(c.size)}</td>
                  <td className="muted-cell">{ago(c.modified)}</td>
                  <td>
                    <div className="ckpt-actions">
                      {u && (
                        <StatePill
                          state={u.state}
                          label={(u.state === 'running' && u.bytes ? `${Math.round((u.bytes_done / u.bytes) * 100)}%` : u.state[0].toUpperCase() + u.state.slice(1)) + (u.error ? ` · ${u.error}` : '')}
                        />
                      )}
                      <button
                        className="btn btn-sm"
                        onClick={() => choose(job.chosen?.file === c.name ? null : c)}
                        title={job.chosen?.file === c.name ? 'Clear the choice' : "Mark this checkpoint as the run's result"}
                      >
                        {job.chosen?.file === c.name ? 'Unchoose' : 'Choose'}
                      </button>
                      <button className="btn btn-sm" disabled={busy === c.name} onClick={() => dl(c)}>
                        <Download />
                        {busy === c.name ? 'Preparing…' : 'Download'}
                      </button>
                      {remotes.length > 0 &&
                        (onSyncRemote(c) && (!remote || remote === synced?.remote) ? (
                          <button className="btn btn-sm" disabled title={`The run's sync already copied it to ${synced?.remote} (synced at step ${synced?.step})`}>
                            <Check />
                            On {synced?.remote}
                          </button>
                        ) : (
                          <button className="btn btn-sm" disabled={!remote} onClick={() => push(c)}>
                            <UploadIcon />
                            Push
                          </button>
                        ))}
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </>
  );
}

// LogTail follows the end of the log unless the reader has scrolled up.
function LogTail({ text }: { text: string }) {
  const ref = useRef<HTMLPreElement>(null);
  const stick = useRef(true);
  useLayoutEffect(() => {
    const el = ref.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [text]);
  return (
    <pre
      ref={ref}
      className="log"
      onScroll={e => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
      }}
    >
      {text ? collapseCR(text) : 'No output yet.'}
    </pre>
  );
}

// collapseCR keeps what a terminal would show: a progress bar rewrites its
// line with \r (and ANSI cursor moves), so only the text after the last \r of
// each line remains.
function collapseCR(text: string): string {
  return text
    .replace(/\x1b\[[0-9;?]*[A-Za-z]/g, '')
    .split('\n')
    .map(line => {
      const parts = line.split('\r').filter(Boolean);
      return parts.length ? parts[parts.length - 1] : '';
    })
    .join('\n');
}

/** Starts New run from this run's whole config (a fresh draft; the dataset is picked again). */
function UseAsNewRun({ config, name }: { config: JobConfig | null; name: string }) {
  const { presets } = useStudio();
  if (!config) return null;
  return (
    <button
      className="btn"
      title="Start a new run with every setting of this one"
      onClick={() => {
        const next: JobConfig = JSON.parse(JSON.stringify(config));
        next.config.name = `${name}_2`;
        saveStored('aitk.studio.draft', { step: 0, presetId: presets[0].id, config: next, subject: presets[0].defaults.subject, dataset: '' });
        go({ page: 'new' });
      }}
    >
      <CopyPlus />
      Use as new run
    </button>
  );
}

/** States in which the trainer is not reading the config, so it can still change. */
const EDITABLE = ['draft', 'queued', 'stopped', 'failed', 'interrupted'];

/**
 * The run's job config in the full editor: read-only, or editable while the
 * run is not training (PATCH /v1/jobs/{id}); a resume reads the new config.
 */
function RunSettings({ job, server, onSaved }: { job: Job; server: Server; onSaved: (j: Job) => void }) {
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<JobConfig | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [missing, setMissing] = useState(0);
  const extra = useLoad(open ? server : null, s => serverArchs(s).catch(() => []), []);
  if (!job.config) return null;
  const canEdit = EDITABLE.includes(job.state);
  const saveConfig = async () => {
    if (!draft) return;
    setBusy(true);
    setError(null);
    try {
      onSaved(await call<Job>(server, 'PATCH', `/v1/jobs/${job.id}`, { config: draft }));
      setEditing(false);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Section
      title="Settings"
      description="This run's whole ai-toolkit job config."
      actions={
        <>
          {open && canEdit && !editing && (
            <button className="btn btn-sm" onClick={() => setEditing(true)}>
              <Pencil />
              Edit
            </button>
          )}
          <button className="btn btn-sm" onClick={() => (setOpen(o => !o), setEditing(false))}>
            {open ? 'Hide' : 'Show'}
          </button>
        </>
      }
    >
      {open && (
        <JobEditor
          key={editing ? 'edit' : 'view'}
          initial={job.config}
          onChange={setDraft}
          baseline={editing ? job.config : null}
          baselineLabel="the run's saved config"
          server={server}
          readOnly={!editing}
          serverArchs={extra.data ?? []}
          problems={<ErrorNote error={error} />}
          onMissing={setMissing}
          footer={
            editing ? (
              <>
                <button className="btn" onClick={() => setEditing(false)}>
                  Cancel
                </button>
                <button className="btn btn-primary" disabled={busy || !draft || missing > 0} onClick={saveConfig}>
                  {busy ? 'Saving…' : 'Save settings'}
                </button>
              </>
            ) : !canEdit ? (
              <span className="muted">Stop the run to change its settings; a resume trains with the new ones.</span>
            ) : undefined
          }
        />
      )}
    </Section>
  );
}

/**
 * Opens Generate on this run's server with its newest checkpoint as a LoRA
 * (and the run's model arch): try the LoRA without copying anything.
 */
function TryIt({ server, checkpoint, arch }: { server: Server; checkpoint: Checkpoint; arch?: string }) {
  const { setPick } = useStudio();
  return (
    <button
      className="btn"
      title="Generate with this run's newest checkpoint"
      onClick={() => {
        const key = `aitk.studio.generate.${server.id}`;
        let st: { arch?: string; model?: Record<string, any> } = {};
        try {
          st = JSON.parse(localStorage.getItem(key) ?? '{}');
        } catch {
          /* start fresh */
        }
        const loras: { path: string; name: string; strength: number }[] = (st.model?.loras ?? []).filter((l: { path: string }) => l.path !== checkpoint.path);
        // the run's own arch, unless the page is already on it
        const next = arch && st.arch !== arch ? { arch, model: { loras } } : { ...st, model: { ...(st.model ?? {}), loras } };
        next.model!.loras = [...loras, { path: checkpoint.path, name: checkpoint.name, strength: 1 }];
        localStorage.setItem(key, JSON.stringify(next));
        setPick('generate', server.id);
        go({ page: 'generate' });
      }}
    >
      <Sparkles />
      Try it
    </button>
  );
}

/**
 * A run that could not download its gated base model. A rented GPU server
 * gets the Hugging Face token only when it is created, so one made before the
 * token was saved (or without "Give it this server's token") has none: give
 * it the token here and start again. A 403 is the license instead: the token
 * reached Hugging Face, but the account has not accepted the model's terms.
 */
function GatedModel({ server, denied, onStart }: { server: Server; denied: boolean; onStart?: () => void }) {
  const { home } = useStudio();
  const machine = server.machine;
  const owner = machine && home && home.id !== server.id ? home : null;
  const hf = useLoad(owner, s => get<{ hf_token_set: boolean }>(s, '/v1/settings'), []);
  const [busy, setBusy] = useState(false);
  const [sent, setSent] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const has = !!hf.data?.hf_token_set;

  const send = async () => {
    if (!owner || !machine) return;
    setBusy(true);
    setError(null);
    try {
      await call(owner, 'POST', `/v1/machines/${encodeURIComponent(machine.id)}/hf-token`);
      setSent(true);
      onStart?.();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  if (denied)
    return (
      <Callout kind="warn">
        Hugging Face refused the token: its account hasn&apos;t been granted this model. Open the model&apos;s page on Hugging Face while signed in, accept its license (some need approval), then start
        again.
      </Callout>
    );
  if (sent)
    return (
      <Callout kind="ok">
        {server.name} has your Hugging Face token now{onStart ? ', and the run is starting again' : ''}. If it still fails, accept the model&apos;s license on its Hugging Face page with the same
        account.
      </Callout>
    );
  return (
    <Callout kind="warn">
      <p>
        The base model is gated on Hugging Face, and {server.name} has no token that may download it
        {machine ? ' (a GPU server gets your token only when it is created, so one made before you saved it has none)' : ''}. Accept the model&apos;s license on its Hugging Face page too.
      </p>
      {owner && has ? (
        <p>
          <button type="button" className="btn btn-sm btn-primary" disabled={busy} onClick={send}>
            {busy ? 'Sending…' : onStart ? `Give ${server.name} your token and start again` : `Give ${server.name} your token`}
          </button>
        </p>
      ) : owner && hf.data ? (
        <p>
          Save your token under <a href={href({ page: 'secrets' })}>Secrets</a> first, then come back here to give it to {server.name}.
        </p>
      ) : !machine ? (
        <p>
          Save your token under <a href={href({ page: 'secrets' })}>Secrets</a> on this server, then start again.
        </p>
      ) : null}
      <ErrorNote error={error} />
    </Callout>
  );
}
