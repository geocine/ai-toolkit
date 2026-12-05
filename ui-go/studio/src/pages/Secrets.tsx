// Secrets: the keys and tokens the studio's own server keeps and hands to the
// GPU servers it creates, encrypted on disk by its vault (internal/vault):
// what is kept, where the vault's key comes from, the Hugging Face token
// (write-only), and a rotation of the data key.
import { KeyRound, RefreshCw } from 'lucide-react';
import { useMemo, useState } from 'react';
import { CopySecret } from '../components/CopySecret';
import { Confirm } from '../components/Dialog';
import { Callout, ErrorNote, PageHeader, Section, useLoad } from '../components/ui';
import { call, get, type Server } from '../lib/api';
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

      <Section title="Other secrets" description="Also encrypted here, and set where they're used.">
        <ul className="card secret-links">
          <li>
            <a href={href({ page: 'storage' })}>Storage</a>: the bucket's access and secret keys.
          </li>
          <li>
            <a href={href({ page: 'profiles' })}>Launch profiles</a>: variables for GPU servers, such as <code>WANDB_API_KEY</code>; tick “secret” on each one.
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
