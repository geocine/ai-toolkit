// Secrets: the keys and tokens the studio's own server keeps and hands to the
// GPU servers it creates, encrypted on disk by its vault (internal/vault):
// what is kept, where the vault's key comes from, the Hugging Face token
// (write-only), and a rotation of the data key.
import { KeyRound, Plus, RefreshCw, Send, Trash2 } from 'lucide-react';
import { useMemo, useState } from 'react';
import { CopySecret } from '../components/CopySecret';
import { Confirm } from '../components/Dialog';
import { Select } from '../components/Select';
import { Callout, ErrorNote, PageHeader, Section, useLoad } from '../components/ui';
import { call, get, type Items, type Server } from '../lib/api';
import { useStudio } from '../lib/context';
import { href } from '../lib/route';

type Vault = {
  state: 'open' | 'sealed' | 'off';
  key_source?: 'env' | 'file';
  key_file?: string;
  active_term?: number;
  terms?: number;
  rotated_at?: string;
  problem?: string;
  encrypted: { kind: string; label: string; n: number }[];
  unencrypted: number;
};

/** 32 random bytes in base64, for AITK_VAULT_KEY (made here, never sent). */
function newKey() {
  const b = new Uint8Array(32);
  crypto.getRandomValues(b);
  return btoa(String.fromCharCode(...b));
}

export function Secrets() {
  const { home } = useStudio();
  return (
    <>
      <PageHeader
        title="Secrets"
        description="Keys and tokens this server keeps for you and hands to the GPU servers it creates. They're encrypted on its disk, and once saved they're never shown again."
      />
      {home ? <SecretsOn key={home.id} server={home} /> : <p className="quiet-note">Add a server first.</p>}
    </>
  );
}

function SecretsOn({ server }: { server: Server }) {
  const vault = useLoad(server, s => get<Vault>(s, '/v1/vault'), []);
  const settings = useLoad(server, s => get<{ hf_token_set: boolean }>(s, '/v1/settings'), []);
  const [token, setToken] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [done, setDone] = useState('');
  const [ask, setAsk] = useState<'rotate' | 'remove' | null>(null);
  const [suggested, setSuggested] = useState(newKey);
  const v = vault.data;
  const hfSet = !!settings.data?.hf_token_set;
  const locked = v?.state === 'sealed';
  const total = useMemo(() => v?.encrypted.reduce((n, c) => n + c.n, 0) ?? 0, [v]);

  const act = async (fn: () => Promise<unknown>, msg: string) => {
    setBusy(true);
    setError(null);
    setDone('');
    try {
      await fn();
      setDone(msg);
      await Promise.all([vault.reload(), settings.reload()]);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };
  const saveToken = () =>
    act(async () => {
      await call(server, 'PATCH', '/v1/settings', { hf_token: token.trim() });
      setToken('');
    }, 'Saved the Hugging Face token.');

  return (
    <>
      <ErrorNote error={vault.error ?? settings.error} />
      <ErrorNote error={error} />
      {done && <Callout kind="ok">{done}</Callout>}

      <Section title="Encryption" description="Every secret is encrypted with AES-256-GCM and bound to where it's stored, so it can't be read from a copy of the database or moved to another entry.">
        {v?.state === 'off' && <Callout>This is a GPU server: it keeps no secrets of its own. It gets them from the studio each time it starts.</Callout>}
        {locked && (
          <Callout kind="danger">
            <strong>Locked.</strong> {v.problem} Until then, nothing that needs a secret works: syncing to storage, creating GPU servers, sending notifications.
          </Callout>
        )}
        {v?.state === 'open' && v.key_source === 'env' && (
          <Callout kind="ok">
            The key comes from <code>AITK_VAULT_KEY</code> in the server's environment, not from its data volume, so a copy or backup of the volume can't be read without it. Keep a copy of that key
            somewhere safe: without it, these secrets can't be read.
          </Callout>
        )}
        {v?.state === 'open' && v.key_source === 'file' && (
          <Callout kind="warn">
            <p>
              The key is in <code className="mono">{v.key_file}</code>, on the same volume as the data. That keeps secrets out of a copy of the database alone, but anyone with the whole volume or its
              backup can read them.
            </p>
            <p>
              To move the key off the volume, set <code>AITK_VAULT_KEY</code> in the server's environment (Dokploy: the app → Environment) and redeploy. Any 32 random bytes in base64 will do: the one
              below is made in your browser, a new one each visit, so copy it once and keep that copy. The server moves your secrets onto it and deletes the file; nothing needs entering again. Still
              shown after a redeploy? The variable isn&apos;t reaching the container.
            </p>
            <div className="secret-key">
              <code className="mono">{suggested}</code>
              <CopySecret value={suggested} />
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => setSuggested(newKey())}>
                <RefreshCw />
                New key
              </button>
            </div>
          </Callout>
        )}
        {v && v.state !== 'off' && (
          <div className="card">
            <dl className="facts">
              {v.encrypted.map(c => (
                <div key={c.kind}>
                  <dt>{c.label}</dt>
                  <dd>{c.n}</dd>
                </div>
              ))}
              {v.state === 'open' && (
                <div>
                  <dt>Data key</dt>
                  <dd>
                    {v.active_term}
                    {v.rotated_at ? `, since ${new Date(v.rotated_at).toLocaleDateString()}` : ''}
                  </dd>
                </div>
              )}
            </dl>
            {v.unencrypted > 0 && <p className="quiet-note">{v.unencrypted} stored before encryption; they're encrypted the next time the server starts.</p>}
            {v.state === 'open' && (
              <div className="secret-actions">
                <button type="button" className="btn btn-sm" disabled={busy} onClick={() => setAsk('rotate')}>
                  <RefreshCw />
                  Rotate data key
                </button>
                <small>A new data key, and all {total} secrets re-encrypted with it.</small>
              </div>
            )}
          </div>
        )}
      </Section>

      <Section
        title="Hugging Face token"
        description="For gated base models such as FLUX.1-dev. A GPU server gets it when you tick “Give it this server's Hugging Face token” or use a launch profile that does."
      >
        <form
          className="card form-grid"
          onSubmit={e => {
            e.preventDefault();
            if (token.trim()) saveToken();
          }}
        >
          <label className="field field-wide">
            <span>
              {hfSet ? (
                <>
                  <KeyRound className="inline-icon" /> Saved. Paste a new token to replace it.
                </>
              ) : (
                'Not set'
              )}
            </span>
            <input
              type="password"
              className="mono"
              value={token}
              onChange={e => setToken(e.target.value)}
              placeholder={hfSet ? 'saved: paste a new token to replace it' : 'hf_…'}
              autoComplete="off"
              spellCheck={false}
              disabled={locked}
            />
            <small>Create one at huggingface.co → Settings → Access Tokens (Read is enough), and accept the model's license on its page.</small>
          </label>
          <div className="field field-wide secret-actions">
            <button className="btn btn-primary" type="submit" disabled={busy || locked || !token.trim()}>
              {hfSet ? 'Replace' : 'Save'}
            </button>
            {hfSet && (
              <button type="button" className="btn btn-ghost" disabled={busy || locked} onClick={() => setAsk('remove')}>
                Remove
              </button>
            )}
          </div>
        </form>
      </Section>

      <YourSecrets server={server} locked={locked} hfSet={hfSet} onChanged={() => vault.reload()} />

      <Section title="Kept on other pages" description="Also encrypted here, and set where they're used.">
        <ul className="card secret-links">
          <li>
            <a href={href({ page: 'storage' })}>Storage</a>: the bucket's access and secret keys.
          </li>
          <li>
            <a href={href({ page: 'profiles' })}>Launch profiles</a>: variables for GPU servers made from a profile; tick “secret” on each one.
          </li>
          <li>
            <a href={href({ page: 'monitor' })}>GPU servers</a>: your RunPod, Vast.ai and QuickPod API keys, and each server's access token.
          </li>
          <li>
            <a href={href({ page: 'notify' })}>Notifications</a>: the addresses messages go to, which carry their own tokens.
          </li>
        </ul>
      </Section>

      {ask === 'rotate' && (
        <Confirm
          title="Rotate the data key"
          confirm="Rotate"
          busy={busy}
          onClose={() => setAsk(null)}
          onConfirm={() => act(() => call(server, 'POST', '/v1/vault/rotate'), 'Rotated: every secret is encrypted with the new data key.').then(() => setAsk(null))}
        >
          A new data key encrypts all {total} secrets. Nothing changes for you or your GPU servers, and the key in the server's environment stays the same.
        </Confirm>
      )}
      {ask === 'remove' && (
        <Confirm
          title="Remove the Hugging Face token"
          confirm="Remove"
          busy={busy}
          onClose={() => setAsk(null)}
          onConfirm={() => act(() => call(server, 'PATCH', '/v1/settings', { hf_token: '' }), 'Removed the Hugging Face token.').then(() => setAsk(null))}
        >
          GPU servers created from now on won't get it. Ones already running keep theirs.
        </Confirm>
      )}
    </>
  );
}

/** a name the server takes: capitals, digits and _ (it says why it refuses one) */
const NAME = /^[A-Z_][A-Z0-9_]{0,63}$/;

/**
 * Your own secret environment variables (GET/PUT/DELETE /v1/secrets), handed
 * to every training and caption job. A GPU server gets them when it's created
 * (each one ticked), or now, through "Give to a GPU server".
 */
function YourSecrets({ server, locked, hfSet, onChanged }: { server: Server; locked: boolean; hfSet: boolean; onChanged: () => void }) {
  const list = useLoad(server, s => get<Items<{ name: string }>>(s, '/v1/secrets').then(r => r.items.map(i => i.name)), []);
  const { gpuServers } = useStudio();
  const rented = gpuServers.filter(s => s.machine && s.machine.control === server.id);
  const [name, setName] = useState('');
  const [value, setValue] = useState('');
  const [replacing, setReplacing] = useState<string | null>(null);
  const [removing, setRemoving] = useState<string | null>(null);
  const [to, setTo] = useState('');
  const target = rented.find(s => s.id === to) ?? rented[0] ?? null;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [done, setDone] = useState('');
  const names = list.data ?? [];

  const run = async (fn: () => Promise<unknown>, msg: string) => {
    setBusy(true);
    setError(null);
    setDone('');
    try {
      await fn();
      setDone(msg);
      list.reload();
      onChanged();
      return true;
    } catch (e) {
      setError(e);
      return false;
    } finally {
      setBusy(false);
    }
  };
  const save = (n: string) =>
    run(() => call(server, 'PUT', `/v1/secrets/${encodeURIComponent(n)}`, { value }), `Saved ${n}.`).then(ok => {
      if (!ok) return;
      setName('');
      setValue('');
      setReplacing(null);
    });
  const give = () =>
    target?.machine &&
    run(async () => {
      const id = encodeURIComponent(target.machine!.id);
      if (names.length) await call(server, 'POST', `/v1/machines/${id}/secrets`);
      if (hfSet) await call(server, 'POST', `/v1/machines/${id}/hf-token`);
    }, `${target.name} has them now: its next runs and captions get them.`);

  const newName = name.trim().toUpperCase();
  const nameBad = newName !== '' && !NAME.test(newName);
  return (
    <Section
      title="Your secrets"
      description="Keys your training scripts read from the environment, such as WANDB_API_KEY. Every run and caption job gets them; a GPU server gets the ones you tick when it's created, or all of them now from here."
    >
      <ErrorNote error={list.error ?? error} />
      {done && <Callout kind="ok">{done}</Callout>}
      <div className="card env-secrets">
        {names.length > 0 && (
          <ul className="env-secret-list">
            {names.map(n => (
              <li key={n} className="env-secret">
                <KeyRound className="inline-icon" aria-hidden />
                <code className="mono">{n}</code>
                {replacing === n ? (
                  <form
                    className="env-secret-edit"
                    onSubmit={e => {
                      e.preventDefault();
                      if (value) save(n);
                    }}
                  >
                    <input type="password" className="mono" value={value} onChange={e => setValue(e.target.value)} placeholder="new value" autoComplete="off" spellCheck={false} autoFocus />
                    <button className="btn btn-sm btn-primary" type="submit" disabled={busy || !value}>
                      Save
                    </button>
                    <button type="button" className="btn btn-sm btn-ghost" onClick={() => (setReplacing(null), setValue(''))}>
                      Cancel
                    </button>
                  </form>
                ) : (
                  <span className="env-secret-actions">
                    <button type="button" className="btn btn-sm btn-ghost" disabled={busy || locked} onClick={() => (setReplacing(n), setValue(''))}>
                      Replace
                    </button>
                    <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => setRemoving(n)} aria-label={`Remove ${n}`}>
                      <Trash2 />
                    </button>
                  </span>
                )}
              </li>
            ))}
          </ul>
        )}
        <form
          className="env-secret-add"
          onSubmit={e => {
            e.preventDefault();
            if (newName && !nameBad && value && !replacing) save(newName);
          }}
        >
          <label className="field">
            <span>Name</span>
            <input className="mono" value={name} onChange={e => setName(e.target.value.toUpperCase())} placeholder="WANDB_API_KEY" autoComplete="off" spellCheck={false} disabled={locked} />
          </label>
          <label className="field">
            <span>Value</span>
            <input
              type="password"
              className="mono"
              value={replacing ? '' : value}
              onChange={e => setValue(e.target.value)}
              placeholder="never shown again"
              autoComplete="off"
              spellCheck={false}
              disabled={locked || !!replacing}
            />
          </label>
          <button className="btn btn-primary" type="submit" disabled={busy || locked || !!replacing || !newName || nameBad || !value}>
            <Plus />
            {names.includes(newName) ? 'Replace' : 'Add'}
          </button>
          {nameBad && <small className="field-error">Capitals, digits and _ only, not starting with a digit.</small>}
        </form>
        {(names.length > 0 || hfSet) && rented.length > 0 && (
          <div className="secret-actions env-secret-give">
            <span>Give to a GPU server</span>
            {rented.length > 1 && (
              <Select value={target?.id ?? ''} onChange={e => setTo(e.target.value)}>
                {rented.map(s => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))}
              </Select>
            )}
            <button type="button" className="btn btn-sm" disabled={busy || !target} onClick={give}>
              <Send />
              {rented.length > 1 ? 'Give' : `Give ${target?.name}`}{' '}
              {names.length ? `${names.length === 1 ? 'it' : `all ${names.length}`}${hfSet ? ' and the Hugging Face token' : ''}` : 'the Hugging Face token'}
            </button>
          </div>
        )}
      </div>
      {removing && (
        <Confirm
          title={`Remove ${removing}`}
          confirm="Remove"
          busy={busy}
          onClose={() => setRemoving(null)}
          onConfirm={() => run(() => call(server, 'DELETE', `/v1/secrets/${encodeURIComponent(removing)}`), `Removed ${removing}.`).then(() => setRemoving(null))}
        >
          GPU servers created from now on won&apos;t get it. Ones it was given keep theirs until they&apos;re deleted.
        </Confirm>
      )}
    </Section>
  );
}
