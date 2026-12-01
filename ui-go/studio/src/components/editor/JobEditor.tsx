// The full ai-toolkit job editor in the studio: every setting of upstream's
// new-job form (ui/src/app/jobs/new), laid out as one scrolling page with a
// section rail, a search across every field, a "changed only" filter against
// a baseline (the preset, or upstream's defaults for the arch), and a YAML
// view of the same config. Hosts: the Presets page, New run, a run's config.
import { CircleAlert, FileUp, Search, Undo2 } from 'lucide-react';
import { Component, lazy, Suspense, useCallback, useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react';
import YAML from 'yaml';
import { groupModelOptions, jobTypeOptions, migrateJobConfig, modelArchs, type ModelArch } from 'virtual:aitk-upstream';
import type { JobConfig, Server } from '../../lib/api';
import { Callout } from '../ui';
import { Select } from '../Select';
import { Ctx, type EditorCtx } from './fields';
import { BoxEditorDialog, UpsampleDialog } from './PromptTools';
import {
  AdvancedSection,
  archView,
  DatasetsSection,
  JobSection,
  ModelSection,
  MultistageSection,
  OtherSection,
  QuantizeSection,
  SampleSection,
  SaveSection,
  SliderSection,
  TargetSection,
  TrainingSection,
  ValidationSection,
} from './sections';
import { Sections } from './Section';
import { archOf, changedPaths, disabledFor, sectionOf, sectionTitles, switchArch, switchJobType, useJobConfig, type SectionId } from './state';

const ConfigEditor = lazy(() => import('../ConfigEditor'));

export interface JobEditorProps {
  /** the config to start from (the editor owns it after; remount with a new key to replace it) */
  initial: JobConfig;
  onChange: (c: JobConfig) => void;
  /** what "changed" compares against, and its name ("the preset", "upstream's defaults") */
  baseline: JobConfig | null;
  baselineLabel: string;
  /** the GPU server uploads go to and datasets are listed from */
  server?: Server | null;
  datasets?: { value: string; label: string }[];
  readOnly?: boolean;
  /** why a path is not editable here (another step owns it), or null */
  locked?: (path: string) => string | null;
  firstDatasetLocked?: string;
  /** archs a GPU server knows that this build does not (data only, from GET /v1/templates) */
  serverArchs?: ModelArch[];
  /** applied to an imported file (paths that belong to the target server) */
  onImport?: (c: JobConfig) => JobConfig;
  /** problems to show above the form, e.g. from templates.check */
  problems?: ReactNode;
  footer?: ReactNode;
  /** how many required settings are empty (upstream's form will not save then) */
  onMissing?: (count: number) => void;
}

const groupLabel = (g: string) => g.charAt(0).toUpperCase() + g.slice(1);

class FormBoundary extends Component<{ children: ReactNode; onYaml: () => void }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <Callout kind="warn">
        <p>This config has a shape the form cannot show ({this.state.error.message}). Edit it as YAML.</p>
        <button className="btn btn-sm" onClick={this.props.onYaml}>
          Open YAML
        </button>
      </Callout>
    );
  }
}

export function parseConfigText(text: string, filename = '.yaml'): JobConfig {
  const parsed = /\.jsonc?$/i.test(filename) ? JSON.parse(text.replace(/\/\/.*$/gm, '').replace(/\/\*[\s\S]*?\*\//g, '')) : YAML.parse(text);
  const cfg = parsed?.config?.process ? parsed : parsed?.job_config?.config?.process ? parsed.job_config : null;
  if (!cfg || !Array.isArray(cfg.config.process) || !cfg.config.process[0]) throw new Error('Not an ai-toolkit job config: expected config.process[0].');
  return migrateJobConfig(cfg);
}

export function JobEditor(props: JobEditorProps) {
  const { cfg, set, replace } = useJobConfig(props.initial, props.onChange);
  const [tab, setTab] = useState<'form' | 'yaml'>('form');
  const [yamlText, setYamlText] = useState('');
  const [yamlError, setYamlError] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [changedOnly, setChangedOnly] = useState(false);
  const [collapsed, setCollapsed] = useState<Set<SectionId>>(new Set());
  const [undo, setUndo] = useState<{ label: string; prev: JobConfig } | null>(null);
  const [active, setActive] = useState<SectionId>('job');
  const [upsample, setUpsample] = useState(false);
  const [boxes, setBoxes] = useState<number | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const yamlLabel = useId();

  const archs = useMemo(() => {
    const extra = (props.serverArchs ?? []).filter(a => !modelArchs.some(b => b.name === a.name));
    return [...modelArchs, ...extra];
  }, [props.serverArchs]);
  const arch = archOf(cfg, archs);
  const disabled = disabledFor(arch, cfg);
  const v = archView(arch, disabled);
  const archName: string = cfg.config.process[0]?.model?.arch ?? '';
  const notInBundle = !arch
    ? `${archName || 'This arch'} is not one this studio knows: its own options are not shown, and the rest of the form uses ai-toolkit's general settings. Edit anything else in YAML.`
    : arch.source === 'server'
      ? `${arch.label} comes from the GPU server's ai-toolkit, newer than this studio: its notes and custom options are not shown here.`
      : null;
  const archOptions = useMemo(() => {
    const groups = groupModelOptions(archs).map(g => ({ label: groupLabel(g.label), options: g.options }));
    return groups;
  }, [archs]);

  const visible: SectionId[] = useMemo(() => {
    const out: SectionId[] = ['job', 'model'];
    if (!disabled.includes('model.quantize')) out.push('quantize');
    if (v.has('model.multistage')) out.push('multistage');
    out.push('target');
    if (!disabled.includes('slider')) out.push('slider');
    out.push('save', 'training');
    if (!v.isLlm) out.push('validation', 'advanced');
    out.push('datasets', 'sample');
    return out;
  }, [disabled.join(','), arch]);

  const changed = useMemo(() => changedPaths(props.baseline, cfg), [props.baseline, cfg]);
  const counts = useMemo(() => {
    const c: Partial<Record<SectionId, number>> = {};
    for (const p of changed) {
      const s = sectionOf(p);
      const id = visible.includes(s) ? s : 'other';
      c[id] = (c[id] ?? 0) + 1;
    }
    return c;
  }, [changed, visible]);
  const otherPaths = changed.filter(p => !visible.includes(sectionOf(p)));
  const rail: SectionId[] = otherPaths.length ? [...visible, 'other'] : visible;

  const onArch = useCallback(
    (to: string) => {
      if (to === archName) return;
      const label = archs.find(a => a.name === to)?.label ?? to;
      setUndo({ label: `Switched to ${label}: its defaults replaced the matching settings.`, prev: cfg });
      replace(switchArch(cfg, to, archs));
    },
    [cfg, archName, archs, replace],
  );
  const onJobType = (to: string) => {
    if (to === cfg.config.process[0].type) return;
    setUndo({ label: `Job type is now ${jobTypeOptions.find(o => o.value === to)?.label ?? to}.`, prev: cfg });
    replace(switchJobType(cfg, to));
  };

  const toYaml = () => {
    setYamlText(YAML.stringify(cfg, { lineWidth: 0 }));
    setYamlError(null);
    setTab('yaml');
  };
  const toForm = () => {
    try {
      replace(parseConfigText(yamlText));
      setTab('form');
    } catch (e) {
      setYamlError((e instanceof Error ? e.message : String(e)).split('\n')[0].replace(/:$/, ''));
    }
  };

  // "/" focuses the search, as in most tools
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.key === '/' && !/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) && !t.isContentEditable && tab === 'form') {
        e.preventDefault();
        searchRef.current?.focus();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [tab]);

  // scroll-spy: the section nearest the top is the active rail item
  useEffect(() => {
    if (tab !== 'form') return;
    const els = rail.map(id => document.getElementById(`ed-${id}`)).filter(Boolean) as HTMLElement[];
    const io = new IntersectionObserver(
      entries => {
        const top = entries.filter(en => en.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
        if (top) setActive(top.target.id.slice(3) as SectionId);
      },
      { rootMargin: '-80px 0px -60% 0px' },
    );
    els.forEach(el => io.observe(el));
    return () => io.disconnect();
  }, [rail.join(','), tab]);

  // required settings left empty, as the fields report them
  const missingRef = useRef(new Set<string>());
  const [missing, setMissing] = useState(0);
  const report = useCallback((key: string, isMissing: boolean) => {
    const set = missingRef.current;
    if (isMissing === set.has(key)) return;
    if (isMissing) set.add(key);
    else set.delete(key);
    setMissing(set.size);
  }, []);
  const onMissing = useRef(props.onMissing);
  onMissing.current = props.onMissing;
  useEffect(() => onMissing.current?.(missing), [missing]);
  const firstMissing = () => {
    setQuery('');
    setChangedOnly(false);
    setCollapsed(new Set());
    requestAnimationFrame(() => {
      const el = document.querySelector<HTMLElement>('.ed [data-missing]');
      el?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      el?.querySelector<HTMLElement>('input, textarea')?.focus({ preventScroll: true });
    });
  };

  const ctx: EditorCtx = {
    cfg,
    set,
    baseline: props.baseline,
    baselineLabel: props.baselineLabel,
    query,
    changedOnly,
    readOnly: !!props.readOnly,
    locked: props.locked ?? (() => null),
    server: props.server ?? null,
    datasets: props.datasets ?? [],
    report,
  };

  const importFile = async (f: File) => {
    setImportError(null);
    try {
      let next = parseConfigText(await f.text(), f.name);
      if (props.onImport) next = props.onImport(next);
      setUndo({ label: `Imported ${f.name}.`, prev: cfg });
      replace(next);
      if (tab === 'yaml') setYamlText(YAML.stringify(next, { lineWidth: 0 }));
    } catch (e) {
      setImportError(`${f.name}: ${(e instanceof Error ? e.message : String(e)).split('\n')[0]}`);
    }
  };

  const jump = (id: SectionId) => {
    setCollapsed(c => {
      const n = new Set(c);
      n.delete(id);
      return n;
    });
    requestAnimationFrame(() => document.getElementById(`ed-${id}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' }));
  };

  return (
    <Ctx.Provider value={ctx}>
      <div className="ed">
        <div className="ed-bar">
          <div className="seg" role="tablist" aria-label="View">
            <button role="tab" aria-selected={tab === 'form'} className={tab === 'form' ? 'is-on' : ''} onClick={() => (tab === 'yaml' ? toForm() : undefined)}>
              Form
            </button>
            <button role="tab" aria-selected={tab === 'yaml'} className={tab === 'yaml' ? 'is-on' : ''} onClick={() => (tab === 'form' ? toYaml() : undefined)}>
              YAML
            </button>
          </div>
          <label className="ed-jobtype">
            <span className="muted">Job type</span>
            <Select value={cfg.config.process[0].type ?? 'diffusion_trainer'} disabled={props.readOnly || tab === 'yaml'} onChange={ev => onJobType(ev.target.value)} aria-label="Job type">
              {jobTypeOptions.map(o => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </Select>
          </label>
          {tab === 'form' && (
            <>
              <label className="ed-search">
                <Search size={14} />
                <input ref={searchRef} type="search" placeholder="Find a setting  /" value={query} onChange={e => setQuery(e.target.value)} aria-label="Find a setting" />
              </label>
              {props.baseline && (
                <label className="check ed-changed-only">
                  <input type="checkbox" checked={changedOnly} onChange={e => setChangedOnly(e.target.checked)} />
                  <span>
                    Changed only <span className="muted num">({changed.length})</span>
                  </span>
                </label>
              )}
            </>
          )}
          {!props.readOnly && (
            <>
              <button type="button" className="btn btn-sm ed-import" onClick={() => fileRef.current?.click()}>
                <FileUp size={14} /> Import
              </button>
              <input
                ref={fileRef}
                type="file"
                hidden
                accept=".yaml,.yml,.json,.jsonc"
                onChange={e => {
                  const f = e.target.files?.[0];
                  e.target.value = '';
                  if (f) importFile(f);
                }}
              />
            </>
          )}
        </div>

        {undo && (
          <div className="ed-undo">
            <span>{undo.label}</span>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => {
                replace(undo.prev);
                setUndo(null);
              }}
            >
              <Undo2 size={14} /> Undo
            </button>
            <button type="button" className="btn btn-sm btn-ghost" onClick={() => setUndo(null)}>
              Dismiss
            </button>
          </div>
        )}
        {importError && <Callout kind="danger">{importError}</Callout>}
        {props.problems}

        {tab === 'yaml' ? (
          <div className="ed-yaml">
            <span id={yamlLabel} className="sr-only">
              Job config YAML
            </span>
            <Suspense fallback={<div className="config-editor config-editor-loading">Loading editor…</div>}>
              <ConfigEditor
                value={yamlText}
                labelledBy={yamlLabel}
                onChange={t => {
                  setYamlText(t);
                  setYamlError(null);
                }}
                onSave={toForm}
              />
            </Suspense>
            {yamlError ? (
              <small className="field-error">{yamlError}</small>
            ) : (
              <small className="muted">The whole job config. Switching back to Form (or Ctrl+S) applies it; keys the form has no field for are kept.</small>
            )}
          </div>
        ) : (
          <div className="ed-body">
            <nav className="ed-rail" aria-label="Sections">
              <select className="ed-rail-select" value={active} onChange={e => jump(e.target.value as SectionId)} aria-label="Go to section">
                {rail.map(id => (
                  <option key={id} value={id}>
                    {sectionTitles[id]}
                    {counts[id] ? ` (${counts[id]})` : ''}
                  </option>
                ))}
              </select>
              <ul>
                {rail.map(id => (
                  <li key={id}>
                    <button type="button" className={active === id ? 'is-active' : ''} onClick={() => jump(id)}>
                      <span>{sectionTitles[id]}</span>
                      {!!counts[id] && <span className="ed-rail-count num">{counts[id]}</span>}
                    </button>
                  </li>
                ))}
              </ul>
            </nav>
            <div className="ed-sections">
              <FormBoundary onYaml={toYaml}>
                <Sections.Provider
                  value={{
                    counts,
                    collapsed,
                    toggle: id =>
                      setCollapsed(c => {
                        const n = new Set(c);
                        if (n.has(id)) n.delete(id);
                        else n.add(id);
                        return n;
                      }),
                  }}
                >
                  <JobSection v={v} />
                  <ModelSection v={v} archOptions={archOptions} onArch={onArch} notInBundle={notInBundle} />
                  {visible.includes('quantize') && <QuantizeSection v={v} />}
                  {visible.includes('multistage') && <MultistageSection />}
                  <TargetSection v={v} />
                  {visible.includes('slider') && <SliderSection />}
                  <SaveSection />
                  <TrainingSection v={v} />
                  {visible.includes('validation') && <ValidationSection />}
                  {visible.includes('advanced') && <AdvancedSection />}
                  <DatasetsSection v={v} firstLocked={props.firstDatasetLocked} />
                  <SampleSection v={v} onUpsample={() => setUpsample(true)} onBoxes={setBoxes} />
                  <OtherSection paths={otherPaths} onYaml={toYaml} />
                </Sections.Provider>
              </FormBoundary>
              {(query || changedOnly) && (
                <p className="muted ed-filter-note">Showing settings that match{changedOnly ? ' and differ from ' + props.baselineLabel : ''}. Clear the filter to see every setting.</p>
              )}
            </div>
          </div>
        )}
        {(props.footer || missing > 0) && (
          <div className="ed-footer">
            {missing > 0 && (
              <button type="button" className="btn btn-ghost btn-sm ed-missing" onClick={firstMissing}>
                <CircleAlert size={14} />
                {missing === 1 ? '1 required setting is empty' : `${missing} required settings are empty`}
              </button>
            )}
            {props.footer}
          </div>
        )}
      </div>
      {upsample && <UpsampleDialog onClose={() => setUpsample(false)} />}
      {boxes != null && <BoxEditorDialog index={boxes} onClose={() => setBoxes(null)} />}
    </Ctx.Provider>
  );
}
