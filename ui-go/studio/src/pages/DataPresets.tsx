import { ArrowRight, Archive, ChevronDown, ChevronRight, Download, FileArchive, Pause, Play, Trash2, Upload, X } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { Confirm } from '../components/Dialog';
import { LoadDialog, TaskProgress, type LoadSource } from '../components/LoadDialog';
import { Empty, ErrorNote, Progress, Section, Spinner, StatePill, useLoad, useRowActions } from '../components/ui';
import {
  call,
  del,
  get,
  signedDownload,
  type BundleTask,
  type BundleUpload,
  type Items,
  type LibraryBundle,
  type PortableDeleted,
  type PortableFile,
  type PortableFileLink,
  type PortableFiles,
  type PortableJob,
  type Remote,
  type Server,
} from '../lib/api';
import { serverKey } from '../lib/context';
import {
  dropTransfer,
  infoFromSummary,
  isActive,
  pauseUpload,
  resumability,
  resumableHint,
  resumableLabel,
  startUpload,
  unknownInfo,
  transferKey,
  useTasks,
  useTransfers,
  type Transfer,
} from '../lib/bundles';
import { ago, bytes, duration } from '../lib/format';
import { href } from '../lib/route';
import { useStored } from '../lib/store';
import { Select } from '../components/Select';
import { Rating, RatingBadge } from '../components/Rating';

const RECENT_MS = 3600 * 1000;

/**
 * Data presets: run bundles kept in a remote's library (bundles/), loaded
 * onto this server to continue training; plus uploads from this computer.
 * runsOnly (the studio API, which trains nothing): only the runs GPU servers
 * synced to the remote, to download or delete.
 */
export function DataPresets({
  server,
  runsOnly = false,
  known,
  onContinue,
}: {
  server: Server;
  runsOnly?: boolean;
  /** the runs a GPU server has now (by name): the others are only on storage */
  known?: Set<string>;
  /** continue a run kept on storage on a GPU server */
  onContinue?: (job: PortableJob, remote: string) => void;
}) {
  const remotes = useLoad(server, s => get<Items<Remote>>(s, '/v1/remotes'), []);
  const [picked, setPicked] = useStored<string>(`aitk.studio.library.${server.id}`, '');
  const list = remotes.data?.items ?? [];
  const remote = list.find(r => r.name === picked)?.name ?? list[0]?.name ?? '';
  const library = useLoad(server, s => (remote && !runsOnly ? get<Items<LibraryBundle>>(s, `/v1/bundles?remote=${encodeURIComponent(remote)}`) : Promise.resolve({ items: [] })), [remote]);
  const sessions = useLoad(server, s => (runsOnly ? Promise.resolve({ items: [] }) : get<Items<BundleUpload>>(s, '/v1/bundles/uploads')), []);
  const runs = useLoad(server, s => (remote ? get<Items<PortableJob>>(s, `/v1/portable/jobs?remote=${encodeURIComponent(remote)}`) : Promise.resolve({ items: [] })), [remote]);
  const [dropRun, setDropRun] = useState<PortableJob | null>(null);
  const [openRun, setOpenRun] = useState<string | null>(null);
  const [dropped, setDropped] = useState<PortableDeleted | null>(null);
  const tasks = useTasks(server, 'import');
  const transfers = useTransfers(server.id);
  const [load, setLoad] = useState<LoadSource | null>(null);
  const [remove, setRemove] = useState<LibraryBundle | null>(null);
  const [downloadError, setDownloadError] = useState<unknown>(null);
  // deletes run on the row after the confirm closes
  const rows = useRowActions();
  const [error, setError] = useState<unknown>(null);
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const openLoadForTransfer = (t: Transfer) => {
    if (!t.upload) return;
    setLoad({ uploadId: t.upload.id, label: t.file.name, size: t.file.size, info: t.info ?? unknownInfo() });
  };

  const take = (files: FileList | File[] | null) => {
    setError(null);
    const f = Array.from(files ?? []).find(x => /\.zip$/i.test(x.name));
    if (!f) {
      if (files && Array.from(files).length) setError(new Error('Choose a run bundle: a .zip file.'));
      return;
    }
    startUpload(server, f, t => {
      sessions.reload();
      openLoadForTransfer(t);
    }).finally(() => sessions.reload());
    if (input.current) input.current.value = '';
  };

  // server-side sessions this tab is not uploading: paused by a reload, or complete and waiting
  const localIds = new Set(transfers.map(t => t.upload?.id).filter(Boolean));
  const localKeys = new Set(transfers.map(t => t.key));
  const orphans = (sessions.data?.items ?? []).filter(u => !localIds.has(u.id) && !localKeys.has(transferKey(server, { name: u.filename, size: u.size })));

  const staged = (t: BundleTask) => !!t.upload_id && (sessions.data?.items ?? []).some(u => u.id === t.upload_id);
  // running tasks and failures that can still be retried go on top; finished ones below the library
  const activeTasks = (tasks.tasks ?? []).filter(t => isActive(t) || (t.state === 'failed' && staged(t)));
  const recentTasks = useMemo(
    () => (tasks.tasks ?? []).filter(t => !isActive(t) && !(t.state === 'failed' && staged(t)) && Date.now() - new Date(t.updated_at).getTime() < RECENT_MS).slice(0, 3),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [tasks.tasks, sessions.data],
  );

  const discard = async (u: BundleUpload) => {
    try {
      await del(server, `/v1/bundles/uploads/${encodeURIComponent(u.id)}`);
      for (const t of transfers) if (t.upload?.id === u.id) dropTransfer(t.key);
      sessions.reload();
    } catch (e) {
      setError(e);
    }
  };

  const doRemove = () => {
    if (!remove) return;
    const b = remove;
    setRemove(null);
    rows.run(`bundle:${b.id}`, async () => {
      await del(server, `/v1/bundles/${encodeURIComponent(b.id)}?remote=${encodeURIComponent(remote)}`);
      library.reload();
    });
  };

  const live = (j: PortableJob) => !!j.lease && new Date(j.lease.expires_at).getTime() > Date.now();
  const doDropRun = () => {
    if (!dropRun) return;
    const j = dropRun;
    setDropRun(null);
    rows.run(`run:${j.name}`, async () => {
      const force = live(j) ? '&force=1' : '';
      setDropped(await del<PortableDeleted>(server, `/v1/portable/jobs/${encodeURIComponent(j.name)}?remote=${encodeURIComponent(remote)}${force}`));
      runs.reload();
    });
  };

  const retryTask = (t: BundleTask) =>
    t.upload_id &&
    setLoad({
      uploadId: t.upload_id,
      label: t.key?.split('/').pop() ?? 'the staged zip',
      info: { ...unknownInfo(t.job_name ?? ''), name: t.job_name ?? '', datasets: t.dataset ? [t.dataset] : [] },
    });

  const busyCount = transfers.length + orphans.length + activeTasks.length;
  const items = library.data?.items ?? [];

  const picker = list.length > 1 && (
    <label className="field field-inline">
      <span>Remote</span>
      <Select value={remote} onChange={e => setPicked(e.target.value)}>
        {list.map(r => (
          <option key={r.id} value={r.name}>
            {r.name} ({r.kind})
          </option>
        ))}
      </Select>
    </label>
  );

  return (
    <>
      {runsOnly && <ErrorNote error={remotes.error} />}
      {runsOnly && remotes.data && !list.length && (
        <Empty icon={<Archive />}>
          No storage yet. <a href={href({ page: 'storage' })}>Add storage</a> (Cloudflare R2, MEGA S4 or a Hugging Face bucket): runs your GPU servers sync there show up here.
        </Empty>
      )}
      {runsOnly && <ErrorNote error={error} />}
      {!runsOnly && (
        <>
          <div
            className={over ? 'dropzone dropzone-row is-over' : 'dropzone dropzone-row'}
            onDragOver={e => {
              e.preventDefault();
              setOver(true);
            }}
            onDragLeave={() => setOver(false)}
            onDrop={e => {
              e.preventDefault();
              setOver(false);
              take(e.dataTransfer.files);
            }}
            onClick={() => input.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={e => (e.key === 'Enter' || e.key === ' ') && input.current?.click()}
          >
            <input
              ref={input}
              type="file"
              accept=".zip,application/zip"
              className="visually-hidden"
              aria-label="Choose a run bundle zip"
              onClick={e => e.stopPropagation()}
              onChange={e => take(e.target.files)}
            />
            <span className="dropzone-icon">
              <Upload aria-hidden />
            </span>
            <div className="dropzone-text">
              <p className="dropzone-title">Upload from computer</p>
              <p className="dropzone-hint">Drop a run bundle (.zip) here or click to choose. Big files go up in pieces and pick up where they stopped after a reload.</p>
            </div>
          </div>
          <ErrorNote error={error} />

          {busyCount > 0 && (
            <Section title="In progress">
              <ul className="task-list">
                {transfers.map(t => (
                  <TransferRow key={t.key} t={t} server={server} onLoad={() => openLoadForTransfer(t)} onDiscard={() => (t.upload ? discard(t.upload) : dropTransfer(t.key))} />
                ))}
                {orphans.map(u => (
                  <li key={u.id} className="card task">
                    <div className="task-main">
                      <p className="task-title">
                        <FileArchive aria-hidden />
                        <span className="ellipsis">{u.filename}</span>
                      </p>
                      {u.complete ? (
                        <p className="task-meta">Uploaded {bytes(u.size)} · ready to load</p>
                      ) : (
                        <>
                          <Progress value={u.received} max={u.size} />
                          <p className="task-meta num">
                            Paused at {bytes(u.received)} of {bytes(u.size)}. Choose the same file again to continue.
                          </p>
                        </>
                      )}
                    </div>
                    <div className="task-actions">
                      {u.complete ? (
                        <button className="btn btn-sm btn-primary" onClick={() => setLoad({ uploadId: u.id, label: u.filename, size: u.size, info: unknownInfo() })}>
                          Load onto server
                        </button>
                      ) : (
                        <button className="btn btn-sm" onClick={() => input.current?.click()}>
                          <Play />
                          Resume
                        </button>
                      )}
                      <button className="btn btn-sm btn-ghost btn-danger" onClick={() => discard(u)}>
                        Discard
                      </button>
                    </div>
                  </li>
                ))}
                {activeTasks.map(t => (
                  <ImportRow key={t.id} t={t} on={serverKey(server)} staged={staged(t)} onRetry={() => retryTask(t)} />
                ))}
              </ul>
            </Section>
          )}

          <Section
            title="Run zips"
            description={remote ? <>Whole runs packed in one zip, in the bundles folder of {remote}. Save one from a run&apos;s Export menu; load one onto a server to continue it.</> : undefined}
            actions={
              list.length > 1 && (
                <label className="field field-inline">
                  <span>Remote</span>
                  <Select value={remote} onChange={e => setPicked(e.target.value)}>
                    {list.map(r => (
                      <option key={r.id} value={r.name}>
                        {r.name} ({r.kind})
                      </option>
                    ))}
                  </Select>
                </label>
              )
            }
          >
            <ErrorNote error={remotes.error || library.error} />
            {remotes.data && !list.length && (
              <Empty icon={<Archive />}>
                Run zips are kept on storage: an S3 bucket, a Hugging Face repo or a shared folder. <a href={href({ page: 'storage' })}>Add storage</a>, then save a run to it from the run&apos;s
                Export menu.
              </Empty>
            )}
            {remote && library.data && !items.length && <Empty icon={<Archive />}>Nothing in {remote} yet. Open a run, choose Export, then Save to library.</Empty>}
            <ErrorNote error={downloadError} />
            {items.length > 0 && (
              <ul className="bundle-grid">
                {items.map(b => (
                  <BundleCard
                    key={b.id}
                    b={b}
                    onLoad={() => setLoad({ remote, key: b.key, label: remote, size: b.size, info: infoFromSummary(b.summary, b.id) })}
                    onDelete={() => setRemove(b)}
                    deleting={rows.busy(`bundle:${b.id}`)}
                    error={rows.error(`bundle:${b.id}`)}
                    onDownload={() => signedDownload(server, `/v1/bundles/content?remote=${encodeURIComponent(remote)}&id=${encodeURIComponent(b.id)}`).catch(setDownloadError)}
                  />
                ))}
              </ul>
            )}
          </Section>
        </>
      )}

      {remote && (
        <Section
          title={`Kept on ${remote}`}
          description={<>Runs your GPU servers synced to {remote}, kept after the servers are gone. Continue one on a GPU server, download the LoRA or a checkpoint, or delete it to free the space.</>}
          actions={runsOnly ? picker : undefined}
        >
          <ErrorNote error={runs.error} />
          {dropped && (
            <p className="quiet-note">
              Deleted {dropped.name}: {bytes(dropped.bytes)} freed
              {dropped.datasets.length > 0 && <>, with dataset {dropped.datasets.join(', ')} that no other run used</>}.
            </p>
          )}
          {runs.data && !(runs.data.items ?? []).length && <Empty icon={<Archive />}>No runs on {remote} yet. A GPU server launched with this remote syncs each run here.</Empty>}
          {(runs.data?.items ?? []).length > 0 && (
            <ul className="task-list">
              {(runs.data?.items ?? []).map(j => (
                <li key={j.name} className={openRun === j.name ? 'card task task-open' : 'card task'}>
                  <div className="task-main">
                    <p className="task-title">
                      <span className="ellipsis">{j.name}</span>
                      <RatingBadge outcome={j.outcome} />
                    </p>
                    <p className="task-meta num">
                      Step {j.step.toLocaleString()} · {j.state} · synced {ago(j.updated_at)}
                      {j.chosen?.file && <> · chosen {j.chosen.file}</>}
                      {(j.dataset_files ?? 0) > 0 && <> · trained on {j.dataset_files} files</>}
                      {live(j) && <> · training on {j.lease?.node_label}</>}
                      {!live(j) && known && !known.has(j.name) && j.state !== 'completed' && <> · on no GPU server now</>}
                      {j.datasets.length > 0 && <> · dataset {j.datasets.join(', ')}</>}
                    </p>
                  </div>
                  <div className="task-actions">
                    {onContinue && !live(j) && j.state !== 'completed' && (
                      <button className="btn btn-sm" onClick={() => onContinue(j, remote)}>
                        <Play />
                        Continue on…
                      </button>
                    )}
                    <button className="btn btn-sm btn-ghost" aria-expanded={openRun === j.name} onClick={() => setOpenRun(o => (o === j.name ? null : j.name))}>
                      {openRun === j.name ? <ChevronDown /> : <ChevronRight />}
                      Files
                    </button>
                    <button className="btn btn-sm btn-ghost btn-danger" onClick={() => setDropRun(j)} disabled={rows.busy(`run:${j.name}`)}>
                      {rows.busy(`run:${j.name}`) ? <Spinner /> : <Trash2 />}
                      {rows.busy(`run:${j.name}`) ? 'Deleting…' : 'Delete'}
                    </button>
                  </div>
                  <ErrorNote error={rows.error(`run:${j.name}`)} />
                  {openRun === j.name && (
                    <>
                      {!live(j) && (
                        <Rating
                          outcome={j.outcome}
                          onRate={async o => {
                            const path = `/v1/portable/jobs/${encodeURIComponent(j.name)}/outcome?remote=${encodeURIComponent(remote)}`;
                            if (o) await call(server, 'PUT', path, o);
                            else await del(server, path);
                            runs.reload();
                          }}
                        />
                      )}
                      <RunFilesList server={server} remote={remote} name={j.name} />
                    </>
                  )}
                </li>
              ))}
            </ul>
          )}
        </Section>
      )}

      {!runsOnly && recentTasks.length > 0 && (
        <Section title="Recent loads">
          <ul className="task-list">
            {recentTasks.map(t => (
              <ImportRow key={t.id} t={t} on={serverKey(server)} staged={staged(t)} onRetry={() => retryTask(t)} />
            ))}
          </ul>
        </Section>
      )}

      {!runsOnly && load && <LoadDialog server={server} source={load} tasks={tasks} onClose={() => setLoad(null)} onLoaded={() => sessions.reload()} />}
      {dropRun && (
        <Confirm title="Delete this run from the remote" confirm="Delete" onConfirm={doDropRun} onClose={() => setDropRun(null)}>
          Delete <strong>{dropRun.name}</strong> from {remote}? Its checkpoints, optimizer state and logs go, and its dataset too if no other run there uses it. It can't be undone.
          {live(dropRun) && <> It is training on {dropRun.lease?.node_label} right now: that server loses its backup.</>} Runs on a server keep their own files.
        </Confirm>
      )}
      {remove && (
        <Confirm title="Delete from the library" confirm="Delete" onConfirm={doRemove} onClose={() => setRemove(null)}>
          Delete <strong>{remove.summary?.name ?? remove.id}</strong> ({bytes(remove.size)}) from {remote}? Runs already loaded on a server are not affected.
        </Confirm>
      )}
    </>
  );
}

const kindLabel = (f: PortableFile) => {
  const at = f.step != null ? ` · step ${f.step.toLocaleString()}` : '';
  switch (f.kind) {
    case 'lora':
      return 'Finished LoRA';
    case 'checkpoint':
      return `Checkpoint${at}`;
    case 'sample':
      return `Sample${at}`;
    case 'optimizer':
      return 'Optimizer state';
    case 'log':
      return 'Log';
    case 'config':
      return 'Config';
    default:
      return 'File';
  }
};

const fileName = (n: string) => n.split('/').pop() ?? n;
const extra = (f: PortableFile) => f.kind === 'optimizer' || f.kind === 'log' || f.kind === 'config';

/** A run's files on the remote, each downloaded straight from the bucket (a 15-minute link). */
function RunFilesList({ server, remote, name }: { server: Server; remote: string; name: string }) {
  const base = `/v1/portable/jobs/${encodeURIComponent(name)}/files`;
  const q = `remote=${encodeURIComponent(remote)}`;
  const files = useLoad(server, s => get<PortableFiles>(s, `${base}?${q}`), [remote, name]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [allSamples, setAllSamples] = useState(false);

  const download = async (f: PortableFile) => {
    setBusy(f.key);
    setError(null);
    try {
      const l = await get<PortableFileLink>(server, `${base}/link?${q}&key=${encodeURIComponent(f.key)}`);
      // the bucket answers with Content-Disposition: attachment, so this downloads
      const a = document.createElement('a');
      a.href = l.url;
      a.rel = 'noopener';
      document.body.appendChild(a);
      a.click();
      a.remove();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(null);
    }
  };

  const list = files.data?.files ?? [];
  const samples = list.filter(f => f.kind === 'sample');
  const shownSamples = allSamples ? samples : samples.slice(-4);
  const shown = [...list.filter(f => f.kind !== 'sample' && !extra(f)), ...shownSamples, ...list.filter(extra)];
  return (
    <div className="run-files">
      <ErrorNote error={files.error} />
      <ErrorNote error={error} />
      {files.data && !files.data.links && (
        <p className="quiet-note">{remote} can't hand out download links. Use a Cloudflare R2, Hugging Face storage bucket or S3 remote, or get the files from its own console.</p>
      )}
      {files.data && !list.length && <p className="quiet-note">No files synced yet.</p>}
      {shown.length > 0 && (
        <ul className="run-file-list">
          {shown.map(f => (
            <li key={f.key} className={f.kind === 'lora' ? 'run-file is-final' : 'run-file'}>
              <div className="run-file-main">
                <span className="run-file-name ellipsis" title={f.name}>
                  {fileName(f.name)}
                </span>
                <span className="run-file-meta num">
                  {kindLabel(f)} · {bytes(f.size)}
                </span>
              </div>
              <button className={f.kind === 'lora' ? 'btn btn-sm btn-primary' : 'btn btn-sm'} disabled={!files.data?.links || busy === f.key} onClick={() => download(f)}>
                <Download />
                {busy === f.key ? 'Getting link…' : 'Download'}
              </button>
            </li>
          ))}
        </ul>
      )}
      {samples.length > shownSamples.length && (
        <button type="button" className="link run-files-more" onClick={() => setAllSamples(true)}>
          Show all {samples.length} samples
        </button>
      )}
    </div>
  );
}

function BundleCard({ b, onLoad, onDelete, onDownload, deleting, error }: { b: LibraryBundle; onLoad: () => void; onDelete: () => void; onDownload: () => void; deleting?: boolean; error?: unknown }) {
  const s = b.summary;
  const kind = resumability(s);
  return (
    <li className="card bundle">
      <div className="bundle-head">
        <div className="bundle-titles">
          <p className="bundle-name">{s?.name ?? b.id}</p>
          <p className="bundle-id mono" title={b.key}>
            {b.id}
          </p>
        </div>
        {kind && (
          <span className={kind === 'resumable' ? 'badge tone-ok' : 'badge tone-quiet'} title={resumableHint[kind]}>
            {resumableLabel[kind]}
          </span>
        )}
      </div>
      <dl className="bundle-facts">
        <div>
          <dt>Step</dt>
          <dd className="num">
            {s ? s.step.toLocaleString() : '–'}
            {s?.total_steps ? <span className="of"> / {s.total_steps.toLocaleString()}</span> : null}
          </dd>
        </div>
        <div>
          <dt>Images</dt>
          <dd className="num">{s ? s.images.toLocaleString() : '–'}</dd>
        </div>
        <div>
          <dt>Size</dt>
          <dd className="num">{bytes(b.size)}</dd>
        </div>
        <div>
          <dt>Saved</dt>
          <dd title={new Date(s?.created_at ?? b.modified).toLocaleString()}>{ago(s?.created_at ?? b.modified)}</dd>
        </div>
        <div className="fact-wide">
          <dt>Base model</dt>
          <dd className="mono" title={s?.base_model}>
            {s?.base_model || '–'}
          </dd>
        </div>
      </dl>
      {!s && <p className="quiet-note">No summary next to this zip; its details show once it is loaded.</p>}
      <div className="bundle-actions">
        <button className="btn btn-primary btn-sm" onClick={onLoad}>
          Load onto server
        </button>
        <button className="btn btn-ghost btn-sm" onClick={onDownload} aria-label={`Download ${s?.name ?? b.id}`}>
          <Download />
          Download
        </button>
        <button className="btn btn-ghost btn-sm btn-danger" onClick={onDelete} disabled={deleting} aria-label={`Delete ${s?.name ?? b.id}`}>
          {deleting ? <Spinner /> : <Trash2 />}
          {deleting ? 'Deleting…' : 'Delete'}
        </button>
      </div>
      <ErrorNote error={error} />
    </li>
  );
}

function TransferRow({ t, server, onLoad, onDiscard }: { t: Transfer; server: Server; onLoad: () => void; onDiscard: () => void }) {
  const left = t.rate > 0 ? (t.file.size - t.sent) / t.rate : NaN;
  const pct = t.file.size ? Math.floor((t.sent / t.file.size) * 100) : 0;
  return (
    <li className="card task">
      <div className="task-main">
        <p className="task-title">
          <FileArchive aria-hidden />
          <span className="ellipsis">{t.file.name}</span>
          {t.state === 'paused' && <span className="badge tone-quiet">Paused</span>}
          {t.state === 'failed' && <span className="badge tone-danger">Failed</span>}
        </p>
        {t.state === 'complete' ? (
          <p className="task-meta">Uploaded {bytes(t.file.size)} · ready to load</p>
        ) : (
          <>
            <Progress value={t.sent} max={t.file.size} />
            <p className="task-meta num">
              {bytes(t.sent)} of {bytes(t.file.size)} · {pct}%
              {t.state === 'uploading' && t.rate > 0 && (
                <>
                  {' '}
                  · {bytes(t.rate)}/s · {duration(left)} left
                </>
              )}
              {t.state === 'starting' && ' · starting'}
            </p>
          </>
        )}
        {t.error && <p className="task-error">{t.error}</p>}
      </div>
      <div className="task-actions">
        {t.state === 'complete' && (
          <button className="btn btn-sm btn-primary" onClick={onLoad}>
            Load onto server
          </button>
        )}
        {(t.state === 'uploading' || t.state === 'starting') && (
          <button className="btn btn-sm" onClick={() => pauseUpload(t.key)}>
            <Pause />
            Pause
          </button>
        )}
        {(t.state === 'paused' || t.state === 'failed') && (
          <button className="btn btn-sm" onClick={() => startUpload(server, t.file, () => onLoad())}>
            <Play />
            Resume
          </button>
        )}
        <button className="btn btn-sm btn-ghost btn-icon" onClick={onDiscard} aria-label={`Discard ${t.file.name}`} title="Discard">
          <X />
        </button>
      </div>
    </li>
  );
}

function ImportRow({ t, on, staged, onRetry }: { t: BundleTask; on: string; staged: boolean; onRetry: () => void }) {
  const title = t.job_name ?? t.key?.split('/').pop() ?? (t.source === 'upload' ? 'Uploaded bundle' : (t.url ?? 'Bundle'));
  const from = t.source === 'remote' ? `from ${t.remote}` : t.source === 'url' ? 'from a link' : t.source === 'upload' ? 'from an upload' : 'at boot';
  return (
    <li className="card task">
      <div className="task-main">
        <p className="task-title">
          <span className="ellipsis">{title}</span>
          <StatePill state={t.state === 'done' ? 'completed' : t.state} label={t.state === 'done' ? 'Loaded' : t.state === 'failed' ? 'Failed' : t.state === 'queued' ? 'Queued' : 'Loading'} />
        </p>
        {isActive(t) ? (
          <TaskProgress task={t} />
        ) : (
          <p className="task-meta">
            {from} · {ago(t.updated_at)}
            {t.state === 'done' && t.dataset ? ` · dataset ${t.dataset}` : ''}
          </p>
        )}
        {t.error && <p className="task-error">{t.error.message}</p>}
      </div>
      <div className="task-actions">
        {t.state === 'done' && t.job_id && (
          <a className="btn btn-sm" href={href({ page: 'run', id: t.job_id, on })}>
            Open run
            <ArrowRight />
          </a>
        )}
        {t.state === 'failed' && staged && (
          <button className="btn btn-sm" onClick={onRetry}>
            {t.error?.code === 'conflict' || t.error?.code === 'dataset_exists' ? 'Pick another name' : 'Try again'}
          </button>
        )}
      </div>
    </li>
  );
}
