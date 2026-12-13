// Picks a LoRA for inference on one GPU server from every server you have:
// the ones already there, the ones on your other GPU servers (copied over
// server to server, lib/copy.ts), or a file from this computer (upstream's
// chunked /v1/loras/upload). Upstream's LoraBrowserModal covers one server;
// this is the multi-server version of it.
import { Download, Loader2, Search, Upload } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { get, url, type Items, type Server } from '../lib/api';
import { useStudio } from '../lib/context';
import { listLoras, loraFileName, useCollectionRemote, type CollectionLora } from '../lib/collection';
import { copyLora, copyStoredLora, fetchInto, storedLoras, type FetchTask, type Lora, type StoredLora } from '../lib/copy';
import { bytes } from '../lib/format';
import { Dialog } from './Dialog';
import { ErrorNote, useLoad } from './ui';

export interface LoraPick {
  path: string;
  name: string;
  /** from the collection: its id and suggested strength */
  cid?: string;
  strength?: number;
}

interface Source {
  server: Server;
  loras: Lora[] | null;
  error: unknown;
}

const CHUNK = 8 * 1024 * 1024;

async function uploadLora(s: Server, f: File, onProgress: (done: number) => void): Promise<LoraPick> {
  const auth: Record<string, string> = s.token ? { Authorization: `Bearer ${s.token}` } : {};
  const call = async (q: string, body?: Blob) => {
    const res = await fetch(url(s, `/v1/loras/upload?${q}`), { method: 'POST', headers: auth, body });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data?.error || `HTTP ${res.status}`);
    return data;
  };
  const name = encodeURIComponent(f.name);
  const { uploadId } = await call(`action=start&fileName=${name}&size=${f.size}`);
  try {
    for (let off = 0; off < f.size; off += CHUNK) {
      await call(`action=chunk&uploadId=${uploadId}&offset=${off}`, f.slice(off, off + CHUNK));
      onProgress(Math.min(f.size, off + CHUNK));
    }
    const done = await call(`action=finish&uploadId=${uploadId}&fileName=${name}&size=${f.size}`);
    return { path: done.path, name: done.name ?? f.name };
  } catch (e) {
    call(`action=cancel&uploadId=${uploadId}`).catch(() => undefined);
    throw e;
  }
}

export function LoraLibrary({ server, onPick, onClose }: { server: Server; onPick: (p: LoraPick) => void; onClose: () => void }) {
  const { servers, home } = useStudio();
  const [q, setQ] = useState('');
  const [copying, setCopying] = useState<Record<string, FetchTask | 'starting'>>({});
  const [error, setError] = useState<unknown>(null);
  const [uploading, setUploading] = useState<{ name: string; done: number; total: number } | null>(null);
  const file = useRef<HTMLInputElement>(null);
  // every GPU server's LoRAs, this one first; the studio API (no training folder) has none
  const others = servers.filter(s => s.id !== server.id);
  const here = useLoad(server, s => get<Items<Lora>>(s, '/v1/loras').then(r => r.items), []);
  const there = useLoad(server, async () => {
    const out: Source[] = await Promise.all(
      others.map(s =>
        get<Items<Lora>>(s, '/v1/loras', AbortSignal.timeout(10000))
          .then(r => ({ server: s, loras: r.items, error: null }))
          .catch(error => ({ server: s, loras: null, error })),
      ),
    );
    return out.filter(x => x.loras?.length);
  }, [others.map(s => s.id).join()]);
  // the LoRA collection: the server pulls a LoRA from the bucket with its signed link
  const collRemote = useCollectionRemote(home);
  const coll = useLoad(collRemote.data && home ? home : null, h => listLoras(h, collRemote.data!.id), [collRemote.data?.id]);
  const pullColl = async (c: CollectionLora) => {
    const key = `coll|${c.id}`;
    setError(null);
    setCopying(x => ({ ...x, [key]: 'starting' }));
    try {
      if (!c.file.url) throw new Error('This storage hands out no download links, so a GPU server cannot pull it.');
      const t = await fetchInto(server, c.file.url, `loras/${loraFileName(c.name)}`, c.file.sha256, c.file.size, t => setCopying(x => ({ ...x, [key]: t })));
      if (t.state !== 'done') throw new Error(t.error || 'the copy failed');
      onPick({ path: t.abs_path, name: c.name, cid: c.id, strength: c.strength });
      onClose();
    } catch (e) {
      setError(e);
    } finally {
      setCopying(x => {
        const n = { ...x };
        delete n[key];
        return n;
      });
    }
  };
  const collList = (coll.data ?? []).filter(c => !q.trim() || `${c.name} ${c.trigger_words.join(' ')}`.toLowerCase().includes(q.trim().toLowerCase()));
  // LoRAs and newest checkpoints of runs kept on storage: the server pulls them from the bucket
  const stored = useLoad(home, h => storedLoras(h, AbortSignal.timeout(20000)), []);
  const match = (l: Lora) => !q.trim() || `${l.name} ${l.run}`.toLowerCase().includes(q.trim().toLowerCase());
  const hereList = useMemo(() => (here.data ?? []).filter(match), [here.data, q]);

  const copy = async (src: Server, l: Lora) => {
    const key = `${src.id}|${l.root}|${l.path}`;
    setError(null);
    setCopying(c => ({ ...c, [key]: 'starting' }));
    try {
      const t = await copyLora(src, l, server, servers, t => setCopying(c => ({ ...c, [key]: t })));
      onPick({ path: t.abs_path, name: l.name });
      here.reload();
      onClose();
    } catch (e) {
      setError(e);
    } finally {
      setCopying(c => {
        const n = { ...c };
        delete n[key];
        return n;
      });
    }
  };

  const pull = async (s: StoredLora) => {
    const key = `stored|${s.remote.id}|${s.file.key}`;
    setError(null);
    setCopying(c => ({ ...c, [key]: 'starting' }));
    try {
      const t = await copyStoredLora(home!, s, server, t => setCopying(c => ({ ...c, [key]: t })));
      onPick({ path: t.abs_path, name: s.file.name });
      here.reload();
      onClose();
    } catch (e) {
      setError(e);
    } finally {
      setCopying(c => {
        const n = { ...c };
        delete n[key];
        return n;
      });
    }
  };
  const storedList = (stored.data ?? []).filter(s => !q.trim() || `${s.file.name} ${s.run}`.toLowerCase().includes(q.trim().toLowerCase()));
  // a stored file already on this server (same name and size) is offered as Use above
  const storedNew = storedList.filter(s => !(here.data ?? []).some(l => l.name === s.file.name && l.size === s.file.size));

  const upload = async (f: File) => {
    setError(null);
    setUploading({ name: f.name, done: 0, total: f.size });
    try {
      const p = await uploadLora(server, f, done => setUploading({ name: f.name, done, total: f.size }));
      onPick(p);
      onClose();
    } catch (e) {
      setError(e);
    } finally {
      setUploading(null);
    }
  };

  const row = (l: Lora, action: React.ReactNode) => (
    <li key={`${l.root}|${l.path}`} className="lib-row">
      <span className="lib-name">
        <span className="ellipsis" title={l.abs_path}>
          {l.name}
        </span>
        <span className="muted lib-meta">
          {l.run ? `${l.run} · ` : 'models folder · '}
          {bytes(l.size)}
        </span>
      </span>
      {action}
    </li>
  );

  return (
    <Dialog
      title="Add a LoRA"
      description={`For inference on ${server.name}. LoRAs kept on your storage or on your other servers are copied here first.`}
      wide
      onClose={onClose}
      footer={
        <>
          <input
            ref={file}
            type="file"
            accept=".safetensors"
            hidden
            onChange={e => {
              const f = e.target.files?.[0];
              e.target.value = '';
              if (f) upload(f);
            }}
          />
          <button className="btn" disabled={!!uploading} onClick={() => file.current?.click()}>
            <Upload />
            {uploading ? `Uploading ${Math.round((uploading.done / uploading.total) * 100)}%` : 'Upload from this computer'}
          </button>
          <button className="btn" onClick={onClose}>
            Close
          </button>
        </>
      }
    >
      <label className="ed-search lib-search">
        <Search size={14} />
        <input type="search" placeholder="Find a LoRA" value={q} onChange={e => setQ(e.target.value)} autoFocus />
      </label>
      <ErrorNote error={error} />
      <section className="lib-group">
        <h3>On {server.name}</h3>
        <ErrorNote error={here.error} />
        {here.data == null ? (
          <p className="muted">Loading…</p>
        ) : hereList.length ? (
          <ul className="lib-list">
            {hereList.map(l =>
              row(
                l,
                <button
                  className="btn btn-sm btn-primary"
                  onClick={() => {
                    onPick({ path: l.abs_path, name: l.name });
                    onClose();
                  }}
                >
                  Use
                </button>,
              ),
            )}
          </ul>
        ) : (
          <p className="muted">{q ? 'None match.' : 'No LoRA files here yet.'}</p>
        )}
      </section>
      {home && collRemote.data && (coll.data == null || collList.length > 0) && (
        <section className="lib-group">
          <h3>Your collection</h3>
          <ErrorNote error={coll.error} />
          {coll.data == null && !coll.error ? (
            <p className="muted">
              <Loader2 size={14} className="spin" /> Loading your collection…
            </p>
          ) : (
            <ul className="lib-list">
              {collList.map(c => {
                const key = `coll|${c.id}`;
                const t = copying[key];
                return (
                  <li key={key} className="lib-row">
                    <span className="lib-name">
                      <span className="ellipsis" title={c.description || c.name}>
                        {c.name}
                      </span>
                      <span className="muted lib-meta">
                        {[c.base_model, c.trigger_words.join(', '), `strength ${c.strength}`, bytes(c.file.size)].filter(Boolean).join(' · ')}
                      </span>
                    </span>
                    {t ? (
                      <span className="muted num lib-progress">
                        <Loader2 size={14} className="spin" />
                        {t === 'starting' ? 'Starting…' : t.total ? `${Math.round((t.bytes / t.total) * 100)}%` : bytes(t.bytes)}
                      </span>
                    ) : (
                      <button className="btn btn-sm btn-primary" onClick={() => pullColl(c)} title={`Copy it to ${server.name}, then use it`}>
                        <Download />
                        Use
                      </button>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      )}
      {home && (stored.data == null || storedNew.length > 0 || !!stored.error) && (
        <section className="lib-group">
          <h3>Kept on storage</h3>
          <ErrorNote error={stored.error} />
          {stored.data == null && !stored.error ? (
            <p className="muted">
              <Loader2 size={14} className="spin" /> Looking on your storage…
            </p>
          ) : (
            <ul className="lib-list">
              {storedNew.map(s => {
                const key = `stored|${s.remote.id}|${s.file.key}`;
                const t = copying[key];
                return (
                  <li key={key} className="lib-row">
                    <span className="lib-name">
                      <span className="ellipsis" title={s.file.name}>
                        {s.file.name}
                      </span>
                      <span className="muted lib-meta">
                        {s.run} · {s.file.kind === 'lora' ? 'finished LoRA' : `checkpoint ${s.file.step ?? ''}`} · {s.remote.name} · {bytes(s.file.size)}
                      </span>
                    </span>
                    {t ? (
                      <span className="muted num lib-progress">
                        <Loader2 size={14} className="spin" />
                        {t === 'starting' ? 'Starting…' : t.total ? `${Math.round((t.bytes / t.total) * 100)}%` : bytes(t.bytes)}
                      </span>
                    ) : (
                      <button className="btn btn-sm" onClick={() => pull(s)} title={`Download it from ${s.remote.name} to ${server.name}, then use it`}>
                        <Download />
                        Copy here
                      </button>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      )}
      {there.data == null && others.length > 0 && (
        <p className="muted">
          <Loader2 size={14} className="spin" /> Looking on your other servers…
        </p>
      )}
      {(there.data ?? []).map(src => {
        const list = (src.loras ?? []).filter(match);
        if (!list.length) return null;
        return (
          <section key={src.server.id} className="lib-group">
            <h3>On {src.server.name}</h3>
            <ul className="lib-list">
              {list.map(l => {
                const t = copying[`${src.server.id}|${l.root}|${l.path}`];
                return row(
                  l,
                  t ? (
                    <span className="muted num lib-progress">
                      <Loader2 size={14} className="spin" />
                      {t === 'starting' ? 'Starting…' : t.total ? `${Math.round((t.bytes / t.total) * 100)}%` : bytes(t.bytes)}
                    </span>
                  ) : (
                    <button className="btn btn-sm" onClick={() => copy(src.server, l)} title={`Copy it from ${src.server.name} to ${server.name}, then use it`}>
                      <Download />
                      Copy here
                    </button>
                  ),
                );
              })}
            </ul>
          </section>
        );
      })}
    </Dialog>
  );
}
