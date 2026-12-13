import { ChevronDown, ChevronRight, Download, Folder, Trash2 } from 'lucide-react';
import { useState } from 'react';
import { get, post, type PortableFile, type PortableFileLink, type PortableFiles, type Server } from '../lib/api';
import { bytes } from '../lib/format';
import { Confirm } from './Dialog';
import { ErrorNote, Spinner, useLoad } from './ui';

// A stored run's files on a remote, as folders: the LoRA and checkpoints,
// samples (by step), optimizer state, logs, config. Tick files or whole
// folders to delete them and free the space; each downloads straight from the
// bucket. A run that is training can't lose files: its server's next sync
// would upload them again.

type Group = { id: string; label: string; files: PortableFile[]; open: boolean };

const fileName = (n: string) => n.split('/').pop() ?? n;
const plural = (n: number, one: string) => `${n} ${n === 1 ? one : one + 's'}`;
const sum = (fs: PortableFile[]) => fs.reduce((n, f) => n + f.size, 0);

function groups(list: PortableFile[]): Omit<Group, 'open'>[] {
  const of = (...kinds: PortableFile['kind'][]) => list.filter(f => kinds.includes(f.kind));
  const samples = of('sample').sort((a, b) => (b.step ?? -1) - (a.step ?? -1) || a.name.localeCompare(b.name));
  return [
    { id: 'models', label: 'LoRA and checkpoints', files: of('lora', 'checkpoint') },
    { id: 'samples', label: 'Samples', files: samples },
    { id: 'optimizer', label: 'Optimizer state', files: of('optimizer') },
    { id: 'logs', label: 'Logs', files: of('log') },
    { id: 'config', label: 'Config and other', files: of('config', 'other') },
  ].filter(g => g.files.length);
}

const meta = (f: PortableFile) => {
  const at = f.step != null ? `step ${f.step.toLocaleString()} · ` : '';
  return f.kind === 'lora' ? `Finished LoRA · ${bytes(f.size)}` : `${at}${f.older ? 'older checkpoint · ' : ''}${bytes(f.size)}`;
};

export function RunFileExplorer({ server, remote, name, training, onChanged }: { server: Server; remote: string; name: string; training: boolean; onChanged?: () => void }) {
  const base = `/v1/portable/jobs/${encodeURIComponent(name)}/files`;
  const q = `remote=${encodeURIComponent(remote)}`;
  const files = useLoad(server, s => get<PortableFiles>(s, `${base}?${q}`), [remote, name]);
  const [open, setOpen] = useState<Record<string, boolean>>({ models: true });
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState<string | null>(null);
  const [asking, setAsking] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [done, setDone] = useState('');
  const [error, setError] = useState<unknown>(null);

  const list = files.data?.files ?? [];
  const gs = groups(list);
  const chosen = list.filter(f => picked.has(f.key));
  const toggle = (keys: string[], on: boolean) =>
    setPicked(p => {
      const next = new Set(p);
      for (const k of keys) {
        if (on) next.add(k);
        else next.delete(k);
      }
      return next;
    });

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

  const remove = async () => {
    setDeleting(true);
    setError(null);
    setDone('');
    try {
      const r = await post<{ deleted: string[]; bytes: number; resume: boolean }>(server, `${base}/delete?${q}`, { keys: chosen.map(f => f.key) });
      setDone(`Deleted ${plural(r.deleted.length, 'file')} (${bytes(r.bytes)}).${r.resume ? '' : ' No checkpoint or LoRA is left, so it can no longer be continued.'}`);
      setPicked(new Set());
      files.reload();
      onChanged?.();
    } catch (e) {
      setError(e);
    } finally {
      setDeleting(false);
      setAsking(false);
    }
  };

  // what deleting the ticked files costs a later Continue
  // what continuing the run downloads: the LoRA and the newest checkpoint (older ones are only for download)
  const models = list.filter(f => (f.kind === 'lora' || f.kind === 'checkpoint') && !f.older);
  const noModelLeft = models.length > 0 && models.every(f => picked.has(f.key));
  const optimizerGone = chosen.some(f => f.kind === 'optimizer');

  return (
    <div className="run-files fx">
      <ErrorNote error={files.error} />
      <ErrorNote error={error} />
      {done && <p className="quiet-note">{done}</p>}
      {files.data && !files.data.links && (
        <p className="quiet-note">{remote} can't hand out download links. Use a Cloudflare R2, Hugging Face storage bucket or S3 remote, or get the files from its own console.</p>
      )}
      {files.data && !list.length && <p className="quiet-note">No files synced yet.</p>}
      {list.length > 0 && (
        <div className="fx-bar">
          <span className="muted num">
            {plural(list.length, 'file')} · {bytes(sum(list))}
            {chosen.length > 0 && (
              <>
                {' '}
                · <strong>{chosen.length} ticked</strong> ({bytes(sum(chosen))})
              </>
            )}
          </span>
          {chosen.length > 0 && (
            <button type="button" className="btn btn-sm btn-ghost" onClick={() => setPicked(new Set())}>
              Clear
            </button>
          )}
          <button
            type="button"
            className="btn btn-sm btn-ghost btn-danger"
            disabled={!chosen.length || training || deleting}
            title={training ? 'It is training: stop it first, or its next sync uploads them again' : undefined}
            onClick={() => setAsking(true)}
          >
            {deleting ? <Spinner /> : <Trash2 />}
            {deleting ? 'Deleting…' : chosen.length ? `Delete ${plural(chosen.length, 'file')}` : 'Delete'}
          </button>
        </div>
      )}
      {training && list.length > 0 && <p className="quiet-note">It is training, so its files can't be deleted until it stops: its server's next sync would upload them again.</p>}
      <ul className="fx-tree">
        {gs.map(g => {
          const isOpen = open[g.id] ?? false;
          const keys = g.files.map(f => f.key);
          const all = keys.every(k => picked.has(k));
          const some = !all && keys.some(k => picked.has(k));
          return (
            <li key={g.id} className="fx-folder">
              <div className="fx-folder-head">
                <input
                  type="checkbox"
                  checked={all}
                  ref={el => {
                    if (el) el.indeterminate = some;
                  }}
                  onChange={e => toggle(keys, e.target.checked)}
                  disabled={training}
                  aria-label={`Tick every file in ${g.label}`}
                />
                <button type="button" className="fx-folder-toggle" aria-expanded={isOpen} onClick={() => setOpen(o => ({ ...o, [g.id]: !isOpen }))}>
                  {isOpen ? <ChevronDown /> : <ChevronRight />}
                  <Folder className="fx-folder-icon" aria-hidden />
                  <span className="fx-folder-name">{g.label}</span>
                  <span className="muted num">
                    {plural(g.files.length, 'file')} · {bytes(sum(g.files))}
                  </span>
                </button>
              </div>
              {isOpen && (
                <ul className="fx-files">
                  {g.files.map((f, i) => (
                    <li key={f.key} className={`fx-file${f.kind === 'lora' ? ' is-final' : ''}${g.id === 'samples' && i > 0 && g.files[i - 1].step !== f.step ? ' fx-new-step' : ''}`}>
                      <input type="checkbox" checked={picked.has(f.key)} onChange={e => toggle([f.key], e.target.checked)} disabled={training} aria-label={`Tick ${fileName(f.name)}`} />
                      <span className="fx-file-main">
                        <span className="run-file-name ellipsis" title={f.name}>
                          {fileName(f.name)}
                        </span>
                        <span className="run-file-meta num">{meta(f)}</span>
                      </span>
                      <button type="button" className="btn btn-sm btn-ghost" disabled={!files.data?.links || busy === f.key} onClick={() => download(f)} aria-label={`Download ${fileName(f.name)}`}>
                        {busy === f.key ? <Spinner /> : <Download />}
                        {busy === f.key ? 'Getting link…' : 'Download'}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </li>
          );
        })}
      </ul>
      {asking && (
        <Confirm
          title={`Delete ${plural(chosen.length, 'file')} from ${remote}`}
          confirm="Delete"
          busy={deleting}
          busyText="Deleting…"
          onConfirm={remove}
          onClose={() => !deleting && setAsking(false)}
        >
          <p>
            {chosen.length === 1 ? <strong>{fileName(chosen[0].name)}</strong> : plural(chosen.length, 'file')} ({bytes(sum(chosen))}) of <strong>{name}</strong> will be deleted from {remote}. It
            can&apos;t be undone.
          </p>
          {noModelLeft && <p>That is the newest checkpoint and the LoRA: the run can no longer be continued, and only older checkpoints (if any) are left to download.</p>}
          {!noModelLeft && optimizerGone && <p>Without the optimizer state, continuing the run starts its optimizer over (the weights carry on).</p>}
        </Confirm>
      )}
    </div>
  );
}
