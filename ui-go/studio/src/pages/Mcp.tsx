// MCP: connect Claude Code, Claude Desktop, Cursor or Codex to this server's
// /mcp (Streamable HTTP, code mode: aitk_api + aitk_run). The token is a new
// API key (named, revocable) or the server's own AI_TOOLKIT_AUTH.
import { KeyRound, Plug, Trash2 } from 'lucide-react';
import { useState } from 'react';
import { CopySecret } from '../components/CopySecret';
import { Confirm } from '../components/Dialog';
import { Callout, ErrorNote, PageHeader, Section, useLoad } from '../components/ui';
import { del, get, post, type Items, type Server } from '../lib/api';
import { useStudio } from '../lib/context';
import { Code, type CodeLang } from '../components/Code';

interface McpInfo {
  url: string;
  transport: string;
  open: boolean;
  token_set: boolean;
  keys: number;
  /** AITK_ALLOWED_IPS (empty: any address) */
  allowed_ips?: string[];
  /** this browser's address as the server sees it */
  your_ip?: string;
}
interface ApiKey {
  id: string;
  name: string;
  prefix: string;
  created_at: string;
  last_used_at?: string | null;
}

const PLACEHOLDER = 'YOUR_TOKEN';

type Client = { id: string; label: string; where: string; text: (url: string, token: string | null) => string };

const json = (v: unknown) => JSON.stringify(v, null, 2);
// how a client's snippet is coloured
const langOf = (t: string): CodeLang => (t.startsWith('{') ? 'json' : t.startsWith('[') ? 'toml' : 'text');
const auth = (t: string | null) => (t ? { Authorization: `Bearer ${t}` } : undefined);

const clients: Client[] = [
  {
    id: 'claude-code',
    label: 'Claude Code',
    where: 'Run in a terminal. Add --scope user to have it in every project.',
    text: (url, t) => `claude mcp add --transport http aitk ${url}` + (t ? ` --header "Authorization: Bearer ${t}"` : ''),
  },
  {
    id: 'mcp-json',
    label: '.mcp.json',
    where: 'A project’s .mcp.json (shared), or the mcpServers of ~/.claude.json.',
    text: (url, t) => json({ mcpServers: { aitk: { type: 'http', url, ...(t ? { headers: auth(t) } : {}) } } }),
  },
  {
    id: 'desktop',
    label: 'Claude Desktop',
    where: 'Settings → Developer → Edit Config (claude_desktop_config.json). Needs Node.js for npx.',
    text: (url, t) =>
      json({
        mcpServers: {
          aitk: t
            ? { command: 'npx', args: ['-y', 'mcp-remote', url, '--header', 'Authorization:${AITK_AUTH}'], env: { AITK_AUTH: `Bearer ${t}` } }
            : { command: 'npx', args: ['-y', 'mcp-remote', url] },
        },
      }),
  },
  {
    id: 'cursor',
    label: 'Cursor',
    where: '~/.cursor/mcp.json, or .cursor/mcp.json in a project.',
    text: (url, t) => json({ mcpServers: { aitk: { url, ...(t ? { headers: auth(t) } : {}) } } }),
  },
  {
    id: 'codex',
    label: 'Codex',
    where: '~/.codex/config.toml',
    text: (url, t) => `[mcp_servers.aitk]\nurl = "${url}"` + (t ? `\nhttp_headers = { "Authorization" = "Bearer ${t}" }` : ''),
  },
];

/** What to paste into Claude Code so it sets itself up. */
const setupPrompt = (url: string, t: string | null) =>
  `Connect me to my AI Toolkit studio as an MCP server named "aitk".\n` +
  `Run: claude mcp add --transport http --scope user aitk ${url}` +
  (t ? ` --header "Authorization: Bearer ${t}"` : '') +
  `\nThen check it works: call the aitk_api tool to read the client, and use aitk_run to list my runs and GPU servers.`;

export function McpPage() {
  const { home } = useStudio();
  if (!home) return <PageHeader title="MCP" description="Add a server first." />;
  return <McpFor key={home.id} server={home} />;
}

function McpFor({ server }: { server: Server }) {
  const info = useLoad(server, s => get<McpInfo>(s, '/v1/mcp/info'), []);
  const keys = useLoad(server, s => get<Items<ApiKey>>(s, '/v1/keys').then(r => r.items), []);
  const [client, setClient] = useState(clients[0]);
  const [name, setName] = useState('Claude Code');
  const [created, setCreated] = useState<{ name: string; key: string } | null>(null);
  const [useServerToken, setUseServerToken] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [revoke, setRevoke] = useState<ApiKey | null>(null);
  const i = info.data;
  const token = i?.open ? null : (created?.key ?? useServerToken ?? PLACEHOLDER);

  const createKey = async () => {
    setBusy(true);
    setError(null);
    try {
      const k = await post<{ key: string; name: string }>(server, '/v1/keys', { name: name.trim() || 'MCP' });
      setCreated({ name: k.name, key: k.key });
      setUseServerToken(null);
      keys.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader
        title="MCP"
        description="Let Claude (or another AI agent) run this studio for you: create GPU servers, start runs, read samples, pick checkpoints. It connects to this server's MCP endpoint with a token."
      />
      <ErrorNote error={info.error || error} />
      {i && (
        <>
          <Section title="1. The address">
            <div className="card mcp-card">
              <p className="mcp-url">
                <span className="mono">{i.url}</span> <CopySecret value={i.url} />
              </p>
              <p className="quiet-note">Streamable HTTP. Two tools: aitk_api (the client's TypeScript declaration) and aitk_run (runs code against it).</p>
              {(i.allowed_ips ?? []).length > 0 ? (
                <p className="quiet-note">
                  Only answers <span className="mono">{i.allowed_ips!.join(', ')}</span> (AITK_ALLOWED_IPS), for the whole studio, MCP included.
                  {i.your_ip && (
                    <>
                      {' '}
                      This browser comes from <span className="mono">{i.your_ip}</span>.
                    </>
                  )}
                </p>
              ) : (
                <p className="quiet-note">
                  Any address can connect with a token.
                  {i.your_ip && (
                    <>
                      {' '}
                      This browser comes from <span className="mono">{i.your_ip}</span>.
                    </>
                  )}{' '}
                  To accept only yours, set AITK_ALLOWED_IPS on the server (addresses or ranges, comma separated) and redeploy.
                </p>
              )}
            </div>
          </Section>

          <Section title="2. A token">
            <div className="card mcp-card">
              {i.open ? (
                <Callout kind="warn">This server needs no token, so anyone who can reach it can use MCP. Set AI_TOOLKIT_AUTH before putting it on the internet.</Callout>
              ) : (
                <>
                  <p>Best: a key just for this client, so you can revoke it without touching anything else.</p>
                  <form
                    className="mcp-key-form"
                    onSubmit={e => {
                      e.preventDefault();
                      createKey();
                    }}
                  >
                    <input value={name} onChange={e => setName(e.target.value)} placeholder="Key name, e.g. Claude Code laptop" aria-label="Key name" maxLength={100} />
                    <button className="btn btn-primary" type="submit" disabled={busy}>
                      <KeyRound />
                      {busy ? 'Creating…' : 'Create a key'}
                    </button>
                  </form>
                  {created && (
                    <Callout kind="ok">
                      <p>
                        <strong>{created.name}</strong>: <span className="mono mcp-secret">{created.key}</span> <CopySecret value={created.key} />
                      </p>
                      <p>Shown once. The configurations below already include it.</p>
                    </Callout>
                  )}
                  {i.token_set && (
                    <p className="quiet-note">
                      Or use the server token (AI_TOOLKIT_AUTH):{' '}
                      <CopySecret
                        label={useServerToken ? 'Copy it again' : 'Copy and use it below'}
                        reveal={async () => {
                          const t = (await post<{ token: string }>(server, '/v1/mcp/token')).token;
                          setUseServerToken(t);
                          setCreated(null);
                          return t;
                        }}
                      />
                    </p>
                  )}
                </>
              )}
            </div>
          </Section>

          <Section title="3. Your client">
            <div className="card mcp-card">
              <div className="tabs" role="tablist" aria-label="MCP client">
                {clients.map(c => (
                  <button key={c.id} type="button" role="tab" aria-selected={client.id === c.id} className={client.id === c.id ? 'tab is-active' : 'tab'} onClick={() => setClient(c)}>
                    {c.label}
                  </button>
                ))}
              </div>
              <p className="quiet-note">{client.where}</p>
              <div className="mcp-code">
                <Code text={client.text(i.url, token)} lang={langOf(client.text(i.url, token))} />
                <CopySecret value={client.text(i.url, token)} />
              </div>
              {token === PLACEHOLDER && <p className="quiet-note">Replace {PLACEHOLDER} with a key from step 2 (or create one: it fills in here).</p>}
            </div>
          </Section>

          <Section title="Or let Claude Code set it up" description="Paste this into Claude Code; it adds the server and checks the connection.">
            <div className="card mcp-card">
              <div className="mcp-code">
                <pre className="code-block">{setupPrompt(i.url, token)}</pre>
                <CopySecret label="Copy prompt" value={setupPrompt(i.url, token)} />
              </div>
            </div>
          </Section>
        </>
      )}

      {(keys.data?.length ?? 0) > 0 && (
        <Section title="API keys" description="Every key that can reach this server's API and MCP.">
          <ul className="task-list">
            {keys.data!.map(k => (
              <li key={k.id} className="card task">
                <div className="task-main">
                  <p className="task-title">
                    <Plug />
                    <span className="ellipsis">{k.name}</span>
                  </p>
                  <p className="task-meta mono">
                    {k.prefix}… · created {new Date(k.created_at).toLocaleDateString()}
                    {k.last_used_at ? ` · last used ${new Date(k.last_used_at).toLocaleDateString()}` : ''}
                  </p>
                </div>
                <div className="task-actions">
                  <button className="btn btn-sm btn-ghost btn-danger" onClick={() => setRevoke(k)}>
                    <Trash2 />
                    Revoke
                  </button>
                </div>
              </li>
            ))}
          </ul>
        </Section>
      )}
      {revoke && (
        <Confirm
          title="Revoke this key"
          confirm="Revoke"
          onClose={() => setRevoke(null)}
          onConfirm={async () => {
            try {
              await del(server, `/v1/keys/${encodeURIComponent(revoke.id)}`);
              keys.reload();
            } catch (e) {
              setError(e);
            }
            setRevoke(null);
          }}
        >
          Revoke <strong>{revoke.name}</strong>? Anything using it (an MCP client, a script) stops working at once.
        </Confirm>
      )}
    </>
  );
}
