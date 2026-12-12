// Storage: the buckets GPU servers keep runs in (/v1/remotes). The keys stay
// on the server; the list never shows them. Show keys reads them back on
// request (POST .../credentials/reveal), to copy to another setup.
import { Check, Database, KeyRound, Plus, Star, Trash2 } from 'lucide-react';
import { useState, type ReactNode } from 'react';
import { CopySecret } from '../components/CopySecret';
import { Confirm } from '../components/Dialog';
import { Callout, Empty, ErrorNote, PageHeader, Section, Spinner, useLoad, useRowActions } from '../components/ui';
import { call, del, get, post, type Items, type Remote, type Server } from '../lib/api';
import { Select } from '../components/Select';

type Provider = 'r2' | 'mega' | 'hf' | 's3';

const providers: { value: Provider; label: string; name: string }[] = [
  { value: 'r2', label: 'Cloudflare R2', name: 'r2' },
  { value: 'mega', label: 'MEGA S4', name: 'mega' },
  { value: 'hf', label: 'Hugging Face bucket', name: 'hfbucket' },
  { value: 's3', label: 'Other S3', name: 's3' },
];

// help.mega.io/megas4/setup-guides/mega-s4-endpoint-urls
const megaRegions = [
  ['eu-amsterdam-1', 'Amsterdam 1'],
  ['eu-amsterdam-2', 'Amsterdam 2'],
  ['eu-luxembourg-1', 'Luxembourg 1'],
  ['eu-luxembourg-2', 'Luxembourg 2'],
  ['eu-paris-1', 'Paris 1'],
  ['eu-paris-2', 'Paris 2'],
  ['eu-barcelona-1', 'Barcelona 1'],
  ['eu-barcelona-2', 'Barcelona 2'],
  ['ca-montreal-1', 'Montreal 1'],
  ['ca-montreal-2', 'Montreal 2'],
  ['ca-vancouver-1', 'Vancouver 1'],
  ['ca-vancouver-2', 'Vancouver 2'],
  ['ap-tokyo-1', 'Tokyo 1'],
  ['ap-tokyo-2', 'Tokyo 2'],
];

const keyLabels: Record<string, string> = { access_key_id: 'Access key ID', secret_access_key: 'Secret access key', token: 'Token' };

/** The last 4 characters, so the key can be recognized without showing it. */
const masked = (v: string) => (v.length > 8 ? `••••${v.slice(-4)}` : '••••');

/** What kind of store an s3 remote's endpoint is, for the list. */
function storeLabel(r: Remote): string {
  if (r.kind === 'hf') return 'Hugging Face repo';
  if (r.kind === 'fs') return 'Shared folder';
  const ep = String(r.config?.endpoint ?? '').toLowerCase();
  if (ep.includes('.r2.cloudflarestorage.com')) return 'Cloudflare R2';
  if (ep.includes('.megas4.com')) return 'MEGA S4';
  if (ep.includes('s3.hf.co')) return 'Hugging Face bucket';
  if (ep.includes('amazonaws.com')) return 'AWS S3';
  return 'S3';
}

function where(r: Remote): string {
  const c = r.config ?? {};
  if (r.kind === 's3') return [String(c.endpoint ?? '').replace(/^https?:\/\//, ''), c.bucket, c.prefix].filter(Boolean).join(' / ');
  if (r.kind === 'hf') return [c.repo_id, c.path_in_repo].filter(Boolean).join(' / ');
  return String(c.path ?? '');
}

interface Form {
  provider: Provider;
  name: string;
  account: string; // R2 account id
  region: string; // MEGA region
  namespace: string; // Hugging Face user or org
  endpoint: string; // other S3
  s3Region: string;
  pathStyle: boolean;
  bucket: string;
  prefix: string;
  keyId: string;
  secret: string;
  makeDefault: boolean;
}

const blank = (makeDefault: boolean): Form => ({
  provider: 'r2',
  name: 'r2',
  account: '',
  region: 'eu-amsterdam-1',
  namespace: '',
  endpoint: '',
  s3Region: '',
  pathStyle: false,
  bucket: '',
  prefix: '',
  keyId: '',
  secret: '',
  makeDefault,
});

function endpointOf(f: Form): string {
  switch (f.provider) {
    case 'r2':
      return f.account.trim() ? `https://${f.account.trim()}.r2.cloudflarestorage.com` : '';
    case 'mega':
      return `https://s3.${f.region}.megas4.com`;
    case 'hf':
      return f.namespace.trim() ? `https://${f.namespace.trim()}.s3.hf.co` : '';
    default:
      return f.endpoint.trim();
  }
}

export function Storage({ server, picker }: { server: Server; picker?: ReactNode }) {
  const remotes = useLoad(server, s => get<Items<Remote>>(s, '/v1/remotes'), []);
  const settings = useLoad(server, s => get<{ sync_remote_default: string | null }>(s, '/v1/settings'), []);
  const list = (remotes.data?.items ?? []).filter(r => r.kind === 's3' || r.kind === 'hf' || r.kind === 'fs');
  const dflt = settings.data?.sync_remote_default ?? null;
  const [form, setForm] = useState<Form | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [tests, setTests] = useState<Record<string, { ok: boolean; detail: string } | 'pending'>>({});
  const [drop, setDrop] = useState<Remote | null>(null);
  // removals run on the row after the confirm closes
  const rows = useRowActions();
  const [saved, setSaved] = useState<string | null>(null);
  const [keys, setKeys] = useState<Record<string, Record<string, string> | 'pending' | { error: string }>>({});

  const set = (p: Partial<Form>) => setForm(f => (f ? { ...f, ...p } : f));
  const reload = () => {
    remotes.reload();
    settings.reload();
  };

  const test = async (r: Remote) => {
    setTests(t => ({ ...t, [r.id]: 'pending' }));
    try {
      const res = await post<{ ok: boolean; detail: string }>(server, `/v1/remotes/${encodeURIComponent(r.id)}/test`);
      setTests(t => ({ ...t, [r.id]: res }));
    } catch (e) {
      setTests(t => ({ ...t, [r.id]: { ok: false, detail: e instanceof Error ? e.message : String(e) } }));
    }
  };

  const toggleKeys = async (r: Remote) => {
    if (keys[r.id] && keys[r.id] !== 'pending') {
      setKeys(({ [r.id]: _, ...rest }) => rest);
      return;
    }
    setKeys(k => ({ ...k, [r.id]: 'pending' }));
    try {
      const res = await post<{ credentials: Record<string, unknown> }>(server, `/v1/remotes/${encodeURIComponent(r.id)}/credentials/reveal`);
      const flat: Record<string, string> = {};
      for (const [k, v] of Object.entries(res.credentials ?? {})) if (typeof v === 'string' && v) flat[k] = v;
      setKeys(k => ({ ...k, [r.id]: flat }));
    } catch (e) {
      setKeys(k => ({ ...k, [r.id]: { error: e instanceof Error ? e.message : String(e) } }));
    }
  };

  const makeDefault = async (name: string | null) => {
    setError(null);
    try {
      await call(server, 'PATCH', '/v1/settings', { sync_remote_default: name });
      settings.reload();
    } catch (e) {
      setError(e);
    }
  };

  // create, test, and keep it only when the bucket answers
  const save = async (f: Form) => {
    setBusy(true);
    setError(null);
    setSaved(null);
    const config: Record<string, unknown> = { endpoint: endpointOf(f), bucket: f.bucket.trim() };
    if (f.prefix.trim()) config.prefix = f.prefix.trim().replace(/^\/+|\/+$/g, '');
    if (f.provider === 's3') {
      if (f.s3Region.trim()) config.region = f.s3Region.trim();
      if (f.pathStyle) config.path_style = true;
    }
    try {
      const r = await post<Remote>(server, '/v1/remotes', {
        name: f.name.trim(),
        kind: 's3',
        config,
        credentials: { access_key_id: f.keyId.trim(), secret_access_key: f.secret.trim() },
      });
      let res: { ok: boolean; detail: string };
      try {
        res = await post<{ ok: boolean; detail: string }>(server, `/v1/remotes/${encodeURIComponent(r.id)}/test`);
      } catch (e) {
        res = { ok: false, detail: e instanceof Error ? e.message : String(e) };
      }
      if (!res.ok) {
        await del(server, `/v1/remotes/${encodeURIComponent(r.id)}`).catch(() => {});
        throw new Error(`The bucket didn't answer: ${res.detail} Nothing was saved.`);
      }
      if (f.makeDefault) await call(server, 'PATCH', '/v1/settings', { sync_remote_default: r.name });
      setTests(t => ({ ...t, [r.id]: res }));
      setSaved(r.name);
      setForm(null);
      reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  const doDrop = () => {
    if (!drop) return;
    const r = drop;
    setDrop(null);
    rows.run(r.id, async () => {
      await del(server, `/v1/remotes/${encodeURIComponent(r.id)}`);
      if (dflt === r.name) await call(server, 'PATCH', '/v1/settings', { sync_remote_default: null }).catch(() => {});
      reload();
    });
  };

  const endpoint = form ? endpointOf(form) : '';
  const canSave = !!form && !!form.name.trim() && !!endpoint && !!form.bucket.trim() && !!form.keyId.trim() && !!form.secret.trim();

  return (
    <>
      <PageHeader
        title="Storage"
        description="The bucket GPU servers keep their runs in: the dataset, the newest checkpoint, samples and the finished LoRA. It outlives the servers, so you can download, resume or delete runs later. Keys stay on this server."
        actions={
          <>
            {picker}
            {!form && (
              <button className="btn btn-primary" onClick={() => setForm(blank(!dflt))}>
                <Plus />
                Add storage
              </button>
            )}
          </>
        }
      />
      <ErrorNote error={remotes.error} />
      {!form && <ErrorNote error={error} />}
      {saved && <Callout kind="ok">Saved {saved}: the bucket answered. GPU servers you create from now on can sync there.</Callout>}

      {form && (
        <Section title="Add storage">
          <form
            className="card form-grid"
            onSubmit={e => {
              e.preventDefault();
              if (canSave) save(form);
            }}
          >
            <div className="field field-wide">
              <span>Store</span>
              <div className="seg" role="radiogroup" aria-label="Store">
                {providers.map(p => (
                  <button
                    key={p.value}
                    type="button"
                    role="radio"
                    aria-checked={form.provider === p.value}
                    className={form.provider === p.value ? 'is-on' : ''}
                    onClick={() => set({ provider: p.value, name: list.some(r => r.name === p.name) ? form.name : p.name })}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            {form.provider === 'r2' && (
              <label className="field field-wide">
                <span>Account ID</span>
                <input className="mono" value={form.account} onChange={e => set({ account: e.target.value })} placeholder="32 hex characters" autoComplete="off" spellCheck={false} />
                <small>Cloudflare dashboard → R2 → the Account ID on the overview page. Create keys under R2 → Manage API tokens, with Object Read &amp; Write.</small>
              </label>
            )}
            {form.provider === 'mega' && (
              <label className="field field-wide">
                <span>Endpoint</span>
                <Select value={form.region} onChange={e => set({ region: e.target.value })}>
                  {megaRegions.map(([v, l]) => (
                    <option key={v} value={v}>
                      {l} (s3.{v}.megas4.com)
                    </option>
                  ))}
                </Select>
                <small>Any endpoint reaches any bucket: pick the one closest to your GPU servers. Keys: MEGA → Object storage → Keys → Create key.</small>
              </label>
            )}
            {form.provider === 'hf' && (
              <label className="field field-wide">
                <span>Namespace</span>
                <input value={form.namespace} onChange={e => set({ namespace: e.target.value })} placeholder="your Hugging Face user or organization" autoComplete="off" spellCheck={false} />
                <small>The bucket's owner. Its S3 keys (HFAK…) are generated from a Hugging Face token in the bucket's settings.</small>
              </label>
            )}
            {form.provider === 's3' && (
              <>
                <label className="field field-wide">
                  <span>Endpoint</span>
                  <input
                    className="mono"
                    value={form.endpoint}
                    onChange={e => set({ endpoint: e.target.value })}
                    placeholder="https://s3.<region>.amazonaws.com"
                    autoComplete="off"
                    spellCheck={false}
                  />
                </label>
                <label className="field">
                  <span>Region</span>
                  <input value={form.s3Region} onChange={e => set({ s3Region: e.target.value })} placeholder="optional" autoComplete="off" spellCheck={false} />
                </label>
                <label className="check">
                  <input type="checkbox" checked={form.pathStyle} onChange={e => set({ pathStyle: e.target.checked })} />
                  Path-style addressing (MinIO and most self-hosted stores)
                </label>
              </>
            )}

            <label className="field">
              <span>Bucket</span>
              <input value={form.bucket} onChange={e => set({ bucket: e.target.value })} autoComplete="off" spellCheck={false} />
            </label>
            <label className="field">
              <span>Folder in the bucket</span>
              <input value={form.prefix} onChange={e => set({ prefix: e.target.value })} placeholder="optional, e.g. aitk" autoComplete="off" spellCheck={false} />
            </label>
            <label className="field">
              <span>Access key ID</span>
              <input className="mono" value={form.keyId} onChange={e => set({ keyId: e.target.value })} autoComplete="off" spellCheck={false} />
            </label>
            <label className="field">
              <span>Secret access key</span>
              <input className="mono" type="password" value={form.secret} onChange={e => set({ secret: e.target.value })} autoComplete="new-password" spellCheck={false} />
            </label>
            <label className="field">
              <span>Name</span>
              <input value={form.name} onChange={e => set({ name: e.target.value })} autoComplete="off" spellCheck={false} />
              <small>How runs and agents refer to it.</small>
            </label>
            <label className="check field-wide">
              <input type="checkbox" checked={form.makeDefault} onChange={e => set({ makeDefault: e.target.checked })} />
              Use it for every new GPU server (the default)
            </label>

            {endpoint && (
              <p className="field-wide quiet-note">
                Endpoint <code>{endpoint}</code>. Saving checks that the bucket answers with these keys; nothing is kept if it doesn't.
              </p>
            )}
            <div className="field-wide">
              <ErrorNote error={error} />
            </div>
            <div className="form-actions">
              <button
                className="btn btn-ghost"
                type="button"
                onClick={() => {
                  setForm(null);
                  setError(null);
                }}
              >
                Cancel
              </button>
              <button className="btn btn-primary" type="submit" disabled={!canSave || busy}>
                {busy ? 'Checking the bucket…' : 'Save and check'}
              </button>
            </div>
          </form>
        </Section>
      )}

      <Section title="Your storage">
        {remotes.data && !list.length && <Empty icon={<Database />}>No storage yet. Without it, everything on a GPU server is gone when the server is deleted.</Empty>}
        {list.length > 0 && (
          <ul className="task-list">
            {list.map(r => {
              const t = tests[r.id];
              return (
                <li key={r.id} className="card task storage-row">
                  <div className="task-main">
                    <p className="task-title">
                      <span className="ellipsis">{r.name}</span>
                      <span className="badge tone-quiet">{storeLabel(r)}</span>
                      {dflt === r.name && (
                        <span className="badge tone-accent">
                          <Star />
                          Default
                        </span>
                      )}
                      {r.from_env && (
                        <span className="badge tone-quiet" title="Set in the server's environment; every start writes it again">
                          From environment
                        </span>
                      )}
                    </p>
                    <p className="task-meta mono ellipsis" title={where(r)}>
                      {where(r)}
                    </p>
                    {t && t !== 'pending' && (
                      <p className={t.ok ? 'task-meta storage-ok' : 'task-error'}>
                        {t.ok && <Check />}
                        {t.ok ? 'The bucket answers.' : t.detail}
                      </p>
                    )}
                  </div>
                  <div className="task-actions">
                    <button className="btn btn-sm btn-ghost" onClick={() => test(r)} disabled={t === 'pending'}>
                      {t === 'pending' ? 'Checking…' : 'Check'}
                    </button>
                    {r.kind !== 'fs' && (
                      <button className="btn btn-sm btn-ghost" onClick={() => toggleKeys(r)} disabled={keys[r.id] === 'pending'} aria-expanded={!!keys[r.id] && keys[r.id] !== 'pending'}>
                        <KeyRound />
                        {/* every label takes the same room, so the buttons beside it don't shift */}
                        <span className="same-width">
                          {['Show keys', 'Hide keys', 'Reading…'].map(l => (
                            <span key={l} aria-hidden={l !== (keys[r.id] === 'pending' ? 'Reading…' : keys[r.id] ? 'Hide keys' : 'Show keys')}>
                              {l}
                            </span>
                          ))}
                        </span>
                      </button>
                    )}
                    {dflt !== r.name ? (
                      <button className="btn btn-sm btn-ghost" onClick={() => makeDefault(r.name)}>
                        Make default
                      </button>
                    ) : (
                      <button className="btn btn-sm btn-ghost" onClick={() => makeDefault(null)}>
                        Unset default
                      </button>
                    )}
                    <button className="btn btn-sm btn-ghost btn-danger" onClick={() => setDrop(r)} disabled={rows.busy(r.id)}>
                      {rows.busy(r.id) ? <Spinner /> : <Trash2 />}
                      {rows.busy(r.id) ? 'Removing…' : 'Remove'}
                    </button>
                  </div>
                  <ErrorNote error={rows.error(r.id)} />
                  {(() => {
                    const k = keys[r.id];
                    if (!k || k === 'pending') return null;
                    if ('error' in k && typeof k.error === 'string' && Object.keys(k).length === 1) return <p className="task-error">{k.error}</p>;
                    const entries = Object.entries(k as Record<string, string>);
                    if (!entries.length) return <p className="task-meta">No keys are stored for this one.</p>;
                    return (
                      <dl className="storage-keys">
                        {entries.map(([name, v]) => (
                          <div key={name}>
                            <dt>{keyLabels[name] ?? name}</dt>
                            <dd className="mono">
                              {name === 'access_key_id' ? v : masked(v)} <CopySecret value={v} />
                            </dd>
                          </div>
                        ))}
                      </dl>
                    );
                  })()}
                </li>
              );
            })}
          </ul>
        )}
      </Section>

      {drop && (
        <Confirm title="Remove this storage" confirm="Remove" onConfirm={doDrop} onClose={() => setDrop(null)}>
          Remove <strong>{drop.name}</strong> from this server? The bucket and the runs in it are not touched; this server just stops using it, and GPU servers created after this don't sync there.
          {drop.from_env && (
            <>
              {' '}
              It is set in this server's environment, so it comes back on the next start: remove the <code>AITK_S3_*</code> lines in Dokploy to remove it for good.
            </>
          )}
        </Confirm>
      )}
    </>
  );
}
