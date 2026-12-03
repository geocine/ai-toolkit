import { ArrowLeft, ChevronDown, Copy, Download, FileUp, Lightbulb, Pencil, RotateCcw, X } from 'lucide-react';
import { lazy, Suspense, useId, useMemo, useRef, useState } from 'react';
import { JobEditor } from '../components/editor/JobEditor';
import { upstreamDefaults } from '../components/editor/state';
import { Callout, useLoad } from '../components/ui';
import { get, type Dataset, type Items, type JobConfig, type Server } from '../lib/api';
import { serverArchs } from '../lib/archs';
import { ErrorNote, NeedServer, PageHeader, ServerPicker } from '../components/ui';
import { usePick, useStudio } from '../lib/context';
import { duplicatePreset, editPreset, editPresetConfig, presetConfigYAML, presetFromText, presetToYAML, type Preset } from '../lib/presets';
import { go, href } from '../lib/route';
import { DataPresets } from './DataPresets';

const ConfigEditor = lazy(() => import('../components/ConfigEditor'));

function saveText(name: string, text: string) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/yaml' }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}

/** What an import or save changed in the config; each one can be dismissed. */
export function PresetNotes({ preset }: { preset: Preset }) {
  const { savePreset } = useStudio();
  if (!preset.notes.length) return null;
  return (
    <div className="callout callout-info notes">
      <Lightbulb className="callout-icon" aria-hidden />
      <ul className="callout-body">
        {preset.notes.map(n => (
          <li key={n.title}>
            <span>
              <strong>{n.title}.</strong> <span dangerouslySetInnerHTML={{ __html: md(n.body) }} />
            </span>
            <button
              className="btn btn-ghost btn-icon note-dismiss"
              aria-label={`Dismiss: ${n.title}`}
              title="Dismiss"
              onClick={() => savePreset({ ...preset, notes: preset.notes.filter(x => x.title !== n.title) })}
            >
              <X />
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

// `code` only; notes are our own text
const md = (s: string) => s.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]!).replace(/`([^`]+)`/g, '<code>$1</code>');

function PresetEditor({ preset, onSave, onCancel }: { preset: Preset; onSave: (p: Preset) => void; onCancel: () => void }) {
  const [name, setName] = useState(preset.name);
  const text = useRef(presetConfigYAML(preset));
  const [error, setError] = useState<string | null>(null);
  const configLabel = useId();
  const save = () => {
    try {
      onSave(editPreset(preset, name, text.current));
    } catch (e) {
      // yaml's messages carry a code frame after the first line
      setError((e instanceof Error ? e.message : String(e)).split('\n')[0].replace(/:$/, ''));
    }
  };
  return (
    <div className="preset-editor">
      <label className="field">
        <span>Name</span>
        <input value={name} onChange={e => setName(e.target.value)} />
      </label>
      <div className="field">
        <span id={configLabel}>Config</span>
        <Suspense fallback={<div className="config-editor config-editor-loading">Loading editor…</div>}>
          <ConfigEditor
            value={text.current}
            labelledBy={configLabel}
            onChange={t => {
              text.current = t;
              setError(null);
            }}
            onSave={save}
          />
        </Suspense>
        {error ? (
          <small className="field-error">{error}</small>
        ) : (
          <small>
            The full ai-toolkit job config. Steps, rank, prompts and the other run settings become New run's defaults; New run fills in the name, trigger and dataset. Everything else trains as
            written. Tab indents, Ctrl+S saves, Ctrl+F searches.
          </small>
        )}
      </div>
      <div className="row">
        <button className="btn btn-primary" onClick={save}>
          Save
        </button>
        <button className="btn" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </div>
  );
}

function PresetTabs({ tab }: { tab: 'settings' | 'data' }) {
  return (
    <nav className="tabs" aria-label="Preset kinds">
      <a className={tab === 'settings' ? 'tab is-active' : 'tab'} href={href({ page: 'presets' })} aria-current={tab === 'settings' ? 'page' : undefined}>
        Settings
      </a>
      <a className={tab === 'data' ? 'tab is-active' : 'tab'} href={href({ page: 'presets', tab: 'data' })} aria-current={tab === 'data' ? 'page' : undefined}>
        Data
      </a>
    </nav>
  );
}

/**
 * The data tab works on one server: the studio's own (on the studio API, only
 * the runs kept on a remote) or a GPU server to load data presets onto.
 */
export function Presets({ tab = 'settings' }: { tab?: 'settings' | 'data' }) {
  const { home, gpuServers, health } = useStudio();
  const among = [...(home ? [home] : []), ...gpuServers.filter(s => s.id !== home?.id)];
  const { server: active, setPick } = usePick('presets.data', among, home);
  const h = active ? health[active.id] : undefined;
  const runsOnly = !!h && h !== 'down' && h.mode === 'studio-api';
  if (tab === 'data') {
    if (!active) return <NeedServer title="Presets" />;
    return (
      <>
        <PageHeader
          title="Presets"
          actions={<ServerPicker label="On" servers={among} value={active} onChange={setPick} hint="Your storage as the studio sees it, or a GPU server to load a data preset onto" />}
          description={
            runsOnly
              ? 'Runs your GPU servers synced to your storage: the finished LoRA, the newest checkpoint and samples, kept after the servers are gone.'
              : 'A data preset is a whole run in one zip: the dataset with its caches, checkpoints, optimizer state and samples. Load one onto any server and training continues where it stopped.'
          }
        />
        <PresetTabs tab="data" />
        <DataPresets key={active.id} server={active} runsOnly={runsOnly} />
      </>
    );
  }
  return <SettingsPresets />;
}

function SettingsPresets() {
  const { presets, addPreset, savePreset, resetPreset, deletePreset } = useStudio();
  const [error, setError] = useState<unknown>(null);
  const file = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState<string | null>(presets[0]?.id ?? null);
  const [editing, setEditing] = useState<string | null>(null);

  const copy = (p: Preset) => {
    const c = duplicatePreset(p);
    addPreset(c);
    setOpen(c.id);
  };

  const onFiles = async (files: FileList | null) => {
    setError(null);
    for (const f of Array.from(files ?? [])) {
      try {
        const p = presetFromText(await f.text(), f.name);
        addPreset(p);
        setOpen(p.id);
      } catch (e) {
        setError(new Error(`${f.name}: ${e instanceof Error ? e.message : e}`));
      }
    }
    if (file.current) file.current.value = '';
  };

  return (
    <>
      <PageHeader
        title="Presets"
        description="A preset is a full ai-toolkit job config plus the handful of knobs you change per run. Import any ai-toolkit YAML or JSON, or edit one here. Every import and save fixes two settings the trainer would ignore: loss settings outside train, and EMA outside train.ema_config."
        actions={
          <>
            <input ref={file} type="file" accept=".yml,.yaml,.json" multiple className="visually-hidden" aria-label="Import ai-toolkit config files" onChange={e => onFiles(e.target.files)} />
            <button className="btn btn-primary" onClick={() => file.current?.click()}>
              <FileUp />
              Import config
            </button>
          </>
        }
      />
      <PresetTabs tab="settings" />
      <ErrorNote error={error} />
      <div className="preset-list">
        {presets.map(p => {
          const proc = p.base.config.process[0] ?? {};
          const isOpen = open === p.id;
          return (
            <article key={p.id} className={isOpen ? 'card preset is-open' : 'card preset'}>
              <button className="preset-head" aria-expanded={isOpen} onClick={() => setOpen(isOpen ? null : p.id)}>
                <span className="preset-title">
                  <span className="preset-name">{p.name}</span>
                  <span className={p.builtIn ? 'badge tone-quiet' : 'badge tone-accent'}>{p.builtIn ? (p.edited ? 'Built-in · edited' : 'Built-in') : 'Custom'}</span>
                </span>
                <span className="preset-desc">{p.description}</span>
                <ChevronDown className="preset-chevron" aria-hidden />
              </button>
              {isOpen && editing === p.id && (
                <div className="preset-body">
                  <PresetEditor
                    preset={p}
                    onSave={next => {
                      savePreset(next);
                      setEditing(null);
                    }}
                    onCancel={() => setEditing(null)}
                  />
                </div>
              )}
              {isOpen && editing !== p.id && (
                <div className="preset-body">
                  <dl className="facts">
                    <div className="fact-wide">
                      <dt>Model</dt>
                      <dd className="mono">{proc.model?.name_or_path ?? '–'}</dd>
                    </div>
                    <div>
                      <dt>Arch</dt>
                      <dd className="mono">{proc.model?.arch ?? '–'}</dd>
                    </div>
                    <div>
                      <dt>Network</dt>
                      <dd>
                        {proc.network?.type ?? 'lora'} · rank {p.defaults.rank}
                        {proc.network?.type === 'lokr' ? ` · factor ${p.defaults.lokrFactor}` : ''}
                      </dd>
                    </div>
                    <div>
                      <dt>Steps</dt>
                      <dd className="num">
                        {p.defaults.steps.toLocaleString()} · save every {p.defaults.saveEvery}
                      </dd>
                    </div>
                    <div>
                      <dt>Optimizer</dt>
                      <dd className="mono">{p.defaults.optimizer}</dd>
                    </div>
                    <div>
                      <dt>Resolution</dt>
                      <dd className="num">{p.defaults.resolution.join(' + ')}</dd>
                    </div>
                  </dl>
                  <PresetNotes preset={p} />
                  <div className="row">
                    <a className="btn btn-primary" href={href({ page: 'presets', edit: p.id })}>
                      <Pencil />
                      Edit settings
                    </a>
                    <button className="btn" onClick={() => setEditing(p.id)}>
                      Edit YAML
                    </button>
                    <button className="btn" onClick={() => copy(p)}>
                      <Copy />
                      Duplicate
                    </button>
                    <button className="btn" onClick={() => saveText(`${p.name.replace(/[^\w.-]+/g, '_')}.yml`, presetToYAML(p))}>
                      <Download />
                      Export YAML
                    </button>
                    {p.edited && (
                      <button
                        className="btn"
                        onClick={() => {
                          if (confirm(`Put ${p.name} back to the shipped config? Your edits are dropped.`)) resetPreset(p.id);
                        }}
                      >
                        <RotateCcw />
                        Reset to original
                      </button>
                    )}
                    {!p.builtIn && (
                      <button
                        className="btn btn-danger"
                        onClick={() => {
                          if (confirm(`Delete preset ${p.name}?`)) deletePreset(p.id);
                        }}
                      >
                        Delete
                      </button>
                    )}
                  </div>
                </div>
              )}
            </article>
          );
        })}
      </div>
    </>
  );
}

/**
 * A preset in the full job editor (every ai-toolkit setting). "Changed" is
 * against the preset as saved, or against ai-toolkit's own defaults for the
 * model, to see what the preset tunes. Uploads and the dataset list need a
 * GPU server; on the studio API the paths can still be typed.
 */
export function PresetEdit({ id, server }: { id: string; server: Server | null }) {
  const { presets, savePreset } = useStudio();
  const preset = presets.find(p => p.id === id);
  const [name, setName] = useState(preset?.name ?? '');
  const [cfg, setCfg] = useState<JobConfig | null>(preset?.base ?? null);
  const [against, setAgainst] = useState<'saved' | 'upstream'>('saved');
  const [error, setError] = useState<string | null>(null);
  const [missing, setMissing] = useState(0);
  const datasets = useLoad(server, s => get<Items<Dataset>>(s, '/v1/datasets').then(r => r.items.map(d => ({ value: d.path, label: d.name }))), []);
  const extra = useLoad(server, s => serverArchs(s).catch(() => []), []);
  const arch = cfg?.config.process[0]?.model?.arch as string | undefined;
  const upstream = useMemo(() => upstreamDefaults(arch), [arch]);
  if (!preset || !cfg) {
    return (
      <>
        <PageHeader title="Preset" />
        <Callout kind="warn">This preset is gone: it was deleted, or lives in another browser.</Callout>
      </>
    );
  }
  const save = () => {
    try {
      savePreset(editPresetConfig(preset, name, cfg));
      go({ page: 'presets' });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  return (
    <div className="preset-edit">
      <PageHeader
        title={
          <span className="row">
            <a className="btn btn-ghost btn-icon" href={href({ page: 'presets' })} aria-label="Back to presets" title="Back to presets">
              <ArrowLeft />
            </a>
            {preset.name}
          </span>
        }
        description="Every ai-toolkit setting of this preset. New run starts from it and fills in the name, trigger and dataset."
      />
      <div className="preset-edit-head">
        <label className="field">
          <span>Preset name</span>
          <input value={name} onChange={e => setName(e.target.value)} />
        </label>
        <div className="field">
          <span>Mark changes from</span>
          <div className="seg">
            <button type="button" className={against === 'saved' ? 'is-on' : ''} onClick={() => setAgainst('saved')}>
              The saved preset
            </button>
            <button type="button" className={against === 'upstream' ? 'is-on' : ''} onClick={() => setAgainst('upstream')}>
              ai-toolkit defaults
            </button>
          </div>
        </div>
      </div>
      {!server && <p className="muted">No GPU server is active: control images can't be uploaded and datasets are typed as paths.</p>}
      <JobEditor
        initial={preset.base}
        onChange={setCfg}
        baseline={against === 'saved' ? preset.base : upstream}
        baselineLabel={against === 'saved' ? 'the saved preset' : "ai-toolkit's defaults"}
        server={server}
        datasets={datasets.data ?? []}
        serverArchs={extra.data ?? []}
        problems={error ? <Callout kind="danger">{error}</Callout> : undefined}
        onMissing={setMissing}
        footer={
          <>
            <a className="btn" href={href({ page: 'presets' })}>
              Cancel
            </a>
            <button className="btn btn-primary" disabled={missing > 0} onClick={save}>
              Save preset
            </button>
          </>
        }
      />
    </div>
  );
}
