// Launch profiles: saved settings a new GPU server starts from (image, disk,
// storage, when done, environment variables). Kept on the studio's own
// server; secret values are write-only and only read back to copy them.
import { Plus, SlidersHorizontal, Star, Trash2, X } from 'lucide-react';
import { useState } from 'react';
import { CopySecret } from '../components/CopySecret';
import { Confirm } from '../components/Dialog';
import { Select } from '../components/Select';
import { noTriggers, triggersFrom, Triggers, type TriggerValue } from '../components/Triggers';
import { Callout, Empty, ErrorNote, PageHeader, Section, useLoad } from '../components/ui';
import { get, type Items, type Remote, type Server } from '../lib/api';
import { isHome } from '../lib/auth';
import { useStudio } from '../lib/context';
import { createProfile, deleteProfile, launchProfiles, providers, revealProfile, setDefaultProfile, templates, updateProfile, type ProfileInput } from '../lib/provision';
import type { LaunchProfile, WhenDone } from '../lib/provisionTypes';

type EnvRow = { name: string; value: string; secret: boolean; stored: boolean };
type Form = {
  id: string | null;
  name: string;
  image: string;
  disk: string;
  whenDone: '' | WhenDone;
  remote: string; // '*' = the server's default storage
  hf: '' | 'yes' | 'no';
  notify: '' | 'yes' | 'no';
  cloud: '' | 'secure' | 'community';
  template: string; // QuickPod template id ('' = pick when creating)
  triggers: TriggerValue;
  env: EnvRow[];
};

const blank: Form = { id: null, name: '', image: '', disk: '', whenDone: '', remote: '*', hf: '', notify: '', cloud: '', template: '', triggers: noTriggers, env: [] };
const whenLabel: Record<WhenDone, string> = { keep: 'Keep running', stop: 'Stop it', destroy: 'Delete it' };
const tri = (v: boolean | undefined): '' | 'yes' | 'no' => (v === undefined ? '' : v ? 'yes' : 'no');

function toForm(p: LaunchProfile): Form {
  return {
    id: p.id,
    name: p.name,
    image: p.image ?? '',
    disk: p.disk_gb ? String(p.disk_gb) : '',
    whenDone: p.when_done ?? '',
    remote: p.copy_remote === undefined ? '*' : p.copy_remote,
    hf: tri(p.copy_hf_token),
    notify: tri(p.copy_notify),
    cloud: p.cloud ?? '',
    template: p.template_id ?? '',
    triggers: triggersFrom(p),
    env: p.env.map(e => ({ name: e.name, value: e.value ?? '', secret: e.secret, stored: e.secret })),
  };
}

function toInput(f: Form): ProfileInput {
  const b = (v: '' | 'yes' | 'no') => (v === '' ? undefined : v === 'yes');
  return {
    name: f.name.trim(),
    image: f.image.trim() || undefined,
    disk_gb: f.disk.trim() ? Number(f.disk) : undefined,
    when_done: f.whenDone || undefined,
    copy_remote: f.remote === '*' ? undefined : f.remote,
    copy_hf_token: b(f.hf),
    copy_notify: b(f.notify),
    cloud: f.cloud || undefined,
    template_id: f.template || undefined,
    // a trigger left off is not part of the profile
    limit_h: f.triggers.limitH || undefined,
    limit_action: f.triggers.limitH ? f.triggers.limitAction : undefined,
    idle_min: f.triggers.idleMin || undefined,
    idle_action: f.triggers.idleMin ? f.triggers.idleAction : undefined,
    stall_min: f.triggers.stallMin || undefined,
    stall_stop: f.triggers.stallMin ? f.triggers.stallStop : undefined,
    // a stored secret left blank keeps its value (no value sent)
    env: f.env
      .filter(e => e.name.trim())
      .map(e => (e.secret && e.stored && !e.value ? { name: e.name.trim(), secret: true } : { name: e.name.trim(), value: e.value, secret: e.secret })),
  };
}

/** One line: what the profile sets. */
function summary(p: LaunchProfile): string {
  const parts = [
    p.image ? p.image.replace(/^ghcr\.io\//, '') : 'default image',
    p.disk_gb ? `${p.disk_gb} GB disk` : '',
    p.when_done ? `when done: ${whenLabel[p.when_done].toLowerCase()}` : '',
    p.limit_h ? `${p.limit_action === 'destroy' ? 'delete' : 'stop'} after ${p.limit_h} h` : '',
    p.idle_min ? `${p.idle_action === 'destroy' ? 'delete' : 'stop'} when idle ${p.idle_min} min` : '',
    p.stall_min ? `stalled run: ${p.stall_min} min` : '',
    p.copy_remote === '' ? 'no storage' : p.copy_remote ? `storage ${p.copy_remote}` : '',
    p.env.length ? `${p.env.length} variable${p.env.length === 1 ? '' : 's'}` : '',
  ];
  return parts.filter(Boolean).join(' · ');
}

export function Profiles() {
  const { servers, active } = useStudio();
  const home = servers.find(s => !s.machine && isHome(s)) ?? active ?? null;
  if (!home) return <PageHeader title="Launch profiles" description="Add a server first." />;
  return <ProfilesFor key={home.id} server={home} />;
}

function ProfilesFor({ server }: { server: Server }) {
  const list = useLoad(server, launchProfiles, []);
  const remotes = useLoad(server, s => get<Items<Remote>>(s, '/v1/remotes').then(r => r.items.filter(x => x.kind !== 'fs')), []);
  // QuickPod templates that run the AI Toolkit worker, when a QuickPod key is set
  const qpTemplates = useLoad(
    server,
    async s => ((await providers(s)).some(p => p.kind === 'quickpod' && p.configured) ? (await templates(s, 'quickpod')).filter(t => t.ours) : null),
    [],
  );
  const [form, setForm] = useState<Form | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [drop, setDrop] = useState<LaunchProfile | null>(null);
  const items = list.data?.items ?? [];
  const set = (p: Partial<Form>) => setForm(f => (f ? { ...f, ...p } : f));
  const setEnv = (i: number, p: Partial<EnvRow>) => setForm(f => (f ? { ...f, env: f.env.map((e, j) => (j === i ? { ...e, ...p } : e)) } : f));

  const save = async () => {
    if (!form) return;
    setBusy(true);
    setError(null);
    try {
      if (form.id) await updateProfile(server, form.id, toInput(form));
      else await createProfile(server, toInput(form));
      setForm(null);
      list.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };
  const act = async (fn: () => Promise<unknown>) => {
    setError(null);
    try {
      await fn();
      list.reload();
    } catch (e) {
      setError(e);
    }
  };

  return (
    <>
      <PageHeader
        title="Launch profiles"
        description="Saved settings for new GPU servers: image, disk, storage, what happens when the runs are done, and environment variables such as API keys. Pick one when you create a server. Secret values stay on this server."
        actions={
          !form && (
            <button className="btn btn-primary" onClick={() => setForm({ ...blank, env: [] })}>
              <Plus />
              New profile
            </button>
          )
        }
      />
      <ErrorNote error={list.error || (!form && error)} />

      {form && (
        <Section title={form.id ? `Edit ${form.name}` : 'New profile'}>
          <form
            className="card form-grid profile-form"
            onSubmit={e => {
              e.preventDefault();
              save();
            }}
          >
            <label className="field">
              <span>Name</span>
              <input value={form.name} onChange={e => set({ name: e.target.value })} placeholder="Faces, 24 GB" required maxLength={64} />
            </label>
            <label className="field">
              <span>Disk (GB)</span>
              <input type="number" min={20} max={2000} value={form.disk} onChange={e => set({ disk: e.target.value })} placeholder="what the model needs" />
            </label>
            <label className="field field-wide">
              <span>Image</span>
              <input className="mono" value={form.image} onChange={e => set({ image: e.target.value })} placeholder="the AI Toolkit worker picked for each host" spellCheck={false} />
            </label>
            <label className="field">
              <span>Keep results on</span>
              <Select value={form.remote} onChange={e => set({ remote: e.target.value })}>
                <option value="*">This server's default storage</option>
                <option value="">Nowhere (lost when the server is deleted)</option>
                {(remotes.data ?? []).map(r => (
                  <option key={r.id} value={r.name}>
                    {r.name}
                  </option>
                ))}
              </Select>
            </label>
            <label className="field">
              <span>When the runs are done</span>
              <Select value={form.whenDone} onChange={e => set({ whenDone: e.target.value as Form['whenDone'] })}>
                <option value="">Decide when creating</option>
                <option value="keep">Keep running</option>
                <option value="stop">Stop it (disk kept)</option>
                <option value="destroy">Delete it</option>
              </Select>
            </label>
            <div className="field field-wide">
              <span>Also end it</span>
              <Triggers value={form.triggers} onChange={t => set({ triggers: t })} />
            </div>
            <label className="field">
              <span>Hugging Face token</span>
              <Select value={form.hf} onChange={e => set({ hf: e.target.value as Form['hf'] })}>
                <option value="">Decide when creating</option>
                <option value="yes">Give it this server's token</option>
                <option value="no">Don't</option>
              </Select>
            </label>
            <label className="field">
              <span>Notifications</span>
              <Select value={form.notify} onChange={e => set({ notify: e.target.value as Form['notify'] })}>
                <option value="">Decide when creating</option>
                <option value="yes">Send where this server sends</option>
                <option value="no">Don't</option>
              </Select>
            </label>
            <div className="field field-wide profile-group">
              <span>Provider-specific</span>
              <small>Everything above applies on RunPod, Vast.ai and QuickPod. These only matter on one of them.</small>
            </div>
            <label className="field">
              <span>RunPod cloud</span>
              <Select value={form.cloud} onChange={e => set({ cloud: e.target.value as Form['cloud'] })}>
                <option value="">Decide when creating</option>
                <option value="secure">Secure (data centers)</option>
                <option value="community">Community (cheaper, individual hosts)</option>
              </Select>
            </label>
            <label className="field">
              <span>QuickPod template</span>
              <Select value={form.template} onChange={e => set({ template: e.target.value })} disabled={!qpTemplates.data?.length && !form.template}>
                <option value="">{qpTemplates.data === null ? 'No QuickPod key on this server' : 'Decide when creating'}</option>
                {form.template && !qpTemplates.data?.some(t => t.id === form.template) && <option value={form.template}>{form.template}</option>}
                {(qpTemplates.data ?? []).map(t => (
                  <option key={t.id} value={t.id}>
                    {t.name}
                  </option>
                ))}
              </Select>
            </label>

            <div className="field field-wide">
              <span>Environment variables</span>
              {form.env.length > 0 && (
                <div className="env-rows">
                  {form.env.map((e, i) => (
                    <div key={i} className="env-row">
                      <input
                        className="mono"
                        value={e.name}
                        onChange={x => setEnv(i, { name: x.target.value.toUpperCase() })}
                        placeholder="WANDB_API_KEY"
                        aria-label="Name"
                        spellCheck={false}
                      />
                      <input
                        className="mono"
                        type={e.secret ? 'password' : 'text'}
                        autoComplete="new-password"
                        value={e.value}
                        onChange={x => setEnv(i, { value: x.target.value })}
                        placeholder={e.secret && e.stored ? 'saved: leave blank to keep' : 'value'}
                        aria-label="Value"
                        spellCheck={false}
                      />
                      <label className="check">
                        <input type="checkbox" checked={e.secret} onChange={x => setEnv(i, { secret: x.target.checked })} />
                        Secret
                      </label>
                      <button type="button" className="btn btn-sm btn-ghost btn-icon" aria-label={`Remove ${e.name || 'variable'}`} onClick={() => set({ env: form.env.filter((_, j) => j !== i) })}>
                        <X />
                      </button>
                    </div>
                  ))}
                </div>
              )}
              <div>
                <button type="button" className="btn btn-sm" onClick={() => set({ env: [...form.env, { name: '', value: '', secret: false, stored: false }] })}>
                  <Plus />
                  Add variable
                </button>
              </div>
              <small>Names: AITK_…, HF_…, WANDB_…, USER_…, TZ, PYTORCH_CUDA_ALLOC_CONF. Storage and Hugging Face keys come from the options above, not from here.</small>
            </div>

            <ErrorNote error={error} />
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
              <button className="btn btn-primary" type="submit" disabled={busy || !form.name.trim()}>
                {busy ? 'Saving…' : 'Save profile'}
              </button>
            </div>
          </form>
        </Section>
      )}

      {list.data && !items.length && !form && (
        <Empty icon={<SlidersHorizontal />}>No profiles yet. Save the settings you use most, and pick them when you create a GPU server.</Empty>
      )}
      {items.length > 0 && (
        <ul className="task-list">
          {items.map(p => (
            <li key={p.id} className="card task">
              <div className="task-main">
                <p className="task-title">
                  <span className="ellipsis">{p.name}</span>
                  {p.default && (
                    <span className="badge tone-accent">
                      <Star />
                      Default
                    </span>
                  )}
                </p>
                <p className="task-meta ellipsis">{summary(p)}</p>
                {p.env.length > 0 && (
                  <p className="task-meta mono profile-env">
                    {p.env.map(e => (e.secret ? `${e.name}=••••` : `${e.name}=${e.value}`)).join('  ')}
                  </p>
                )}
                {p.warnings.length > 0 && <Callout kind="warn">{p.warnings.join(' ')}</Callout>}
              </div>
              <div className="task-actions">
                {p.env.some(e => e.secret) && (
                  <CopySecret
                    label="Copy variables"
                    reveal={async () =>
                      Object.entries((await revealProfile(server, p.id)).env)
                        .map(([k, v]) => `${k}=${v}`)
                        .join('\n')
                    }
                  />
                )}
                <button className="btn btn-sm btn-ghost" onClick={() => act(() => setDefaultProfile(server, p.default ? null : p.id))}>
                  {p.default ? 'Unset default' : 'Make default'}
                </button>
                <button className="btn btn-sm btn-ghost" onClick={() => setForm(toForm(p))}>
                  Edit
                </button>
                <button className="btn btn-sm btn-ghost btn-danger" onClick={() => setDrop(p)}>
                  <Trash2 />
                  Delete
                </button>
              </div>
            </li>
          ))}
        </ul>
      )}
      {drop && (
        <Confirm
          title="Delete this profile"
          confirm="Delete"
          onClose={() => setDrop(null)}
          onConfirm={async () => {
            await act(() => deleteProfile(server, drop.id));
            setDrop(null);
          }}
        >
          Delete <strong>{drop.name}</strong>? GPU servers already created from it keep their settings.
        </Confirm>
      )}
    </>
  );
}
