import { useEffect, useMemo, useRef, useState } from 'react';
import { LossChart } from '../components/LossChart';
import { Rating } from '../components/Rating';
import { RunFileExplorer } from '../components/RunFileExplorer';
import { SampleViewer } from '../components/SampleViewer';
import { ErrorNote, NeedServer, PageHeader, Progress, Section, StatePill, useLoad } from '../components/ui';
import { call, del, get, url, type JobConfig, type LossSeries, type Outcome, type PortableFiles, type Sample, type Server } from '../lib/api';
import { useStudio } from '../lib/context';
import { ago } from '../lib/format';
import { LogTail } from './RunView';

// A run kept on storage, read-only, once its GPU server is gone: what its
// own page showed (samples, loss, log, settings) read back from the remote it
// synced to, plus its files.

interface RunSample {
  key: string;
  name: string;
  size: number;
  step: number | null;
  index: number | null;
  /** straight from the bucket, for a few hours */
  url?: string;
}

interface StoredRun {
  name: string;
  state: string;
  step: number;
  total_steps: number | null;
  config: JobConfig | null;
  datasets: string[];
  updated_at: string;
  training: boolean;
  training_on: string;
  samples: RunSample[];
  outcome: Outcome | null;
  links: boolean;
  has_loss: boolean;
  has_log: boolean;
}

export function SavedRun({ remote, name }: { remote: string; name: string }) {
  const { home, gpuServers } = useStudio();
  const server = home ?? gpuServers[0] ?? null;
  if (!server) return <NeedServer title={name} />;
  return <SavedRunOn server={server} remote={remote} name={name} />;
}

function SavedRunOn({ server, remote, name }: { server: Server; remote: string; name: string }) {
  const base = `/v1/portable/jobs/${encodeURIComponent(name)}`;
  const q = `remote=${encodeURIComponent(remote)}`;
  // a run still training somewhere keeps syncing: look again now and then
  const [training, setTraining] = useState(false);
  const run = useLoad(server, s => get<StoredRun>(s, `${base}/view?${q}`), [remote, name], training ? 60_000 : undefined);
  const v = run.data;
  useEffect(() => setTraining(!!v?.training), [v?.training]);
  const loss = useLoad(v?.has_loss ? server : null, s => get<LossSeries>(s, `${base}/loss?${q}&limit=20000`), [remote, name, v?.updated_at]);
  const files = useLoad(server, s => get<PortableFiles>(s, `${base}/files?${q}`), [remote, name, v?.updated_at]);
  const [log, setLog] = useState('');
  useEffect(() => {
    if (!v?.has_log) return;
    get<{ text: string }>(server, `${base}/log?${q}&offset=-40000`).then(
      r => setLog(r.text),
      () => undefined,
    );
  }, [server, base, q, v?.has_log, v?.updated_at]);

  // samples as the run page shows them: by step, newest first
  // the first signed link per sample stays (good for hours): a re-poll while training must not reload every thumbnail
  const firstLinks = useRef(new Map<string, string>());
  const links = useMemo(() => {
    for (const x of v?.samples ?? []) if (x.url && !firstLinks.current.has(x.key)) firstLinks.current.set(x.key, x.url);
    return firstLinks.current;
  }, [v]);
  const raw = (s: Sample) => links.get(s.path) || url(server, `${base}/files/raw?${q}&key=${encodeURIComponent(s.path)}`);
  const byStep = useMemo(() => {
    const m = new Map<number, Sample[]>();
    for (const x of v?.samples ?? []) {
      const s: Sample = { name: x.name, path: x.key, step: x.step, index: x.index, modified: v!.updated_at };
      m.set(s.step ?? -1, [...(m.get(s.step ?? -1) ?? []), s]);
    }
    for (const list of m.values()) list.sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
    return [...m.entries()].sort((a, b) => b[0] - a[0]);
  }, [v]);
  const [view, setView] = useState<Sample | null>(null);

  if (!v) {
    return (
      <>
        <PageHeader title={name} />
        <ErrorNote error={run.error} />
      </>
    );
  }
  const p = (v.config?.config?.process?.[0] ?? {}) as Record<string, any>;
  const total = v.total_steps ?? (typeof p.train?.steps === 'number' ? p.train.steps : null);
  const checkpointSteps = (files.data?.files ?? []).filter(f => f.kind === 'checkpoint' && f.step != null).map(f => f.step as number);
  const facts: { label: string; value: string }[] = [
    { label: 'Kept on', value: remote },
    { label: 'Dataset', value: v.datasets.join(', ') || '?' },
    { label: 'Model', value: String(p.model?.arch ?? p.model?.name_or_path ?? '?') },
    { label: 'Trigger word', value: String(p.trigger_word ?? 'none') },
    { label: 'Last synced', value: ago(v.updated_at) },
  ];
  if (v.training) facts.unshift({ label: 'Training on', value: v.training_on });

  return (
    <>
      <header className="run-head">
        <div className="run-title">
          <h1>{v.name}</h1>
          <StatePill state={v.state} />
        </div>
        <p className="quiet-note">
          {v.training ? `Training on ${v.training_on}; this is its copy on ${remote}, as of its last sync.` : `Its GPU server is gone; this is what it synced to ${remote}.`}
        </p>
        <div className="run-progress">
          <Progress value={v.step} max={total} />
          <dl className="run-stats">
            <div>
              <dt className="visually-hidden">Step</dt>
              <dd>
                {v.step.toLocaleString()}
                <span className="of"> / {total?.toLocaleString() ?? '?'}</span>
              </dd>
            </div>
          </dl>
        </div>
        <dl className="card facts run-facts">
          {facts.map(f => (
            <div key={f.label}>
              <dt>{f.label}</dt>
              <dd title={f.value}>{f.value}</dd>
            </div>
          ))}
        </dl>
      </header>

      <Section title="Samples" description={byStep.length ? 'Grouped by step, newest first.' : undefined}>
        {!byStep.length && <p className="quiet-note">No samples were synced for this run.</p>}
        {!v.links && byStep.length > 0 && <p className="quiet-note">{remote} hands out no direct links, so the studio downloads each sample first: they can take a moment.</p>}
        {byStep.map(([step, list]) => (
          <div key={step} className="sample-set">
            <p className="sample-step">{step >= 0 ? `Step ${step.toLocaleString()}` : 'Other'}</p>
            <div className="sample-grid">
              {list.map(s => (
                <button key={s.name} className="sample" onClick={() => setView(s)} title={s.index !== null ? `Prompt ${s.index + 1}` : s.name} aria-label={`Open ${s.name}`}>
                  <img src={raw(s)} alt={s.name} loading="lazy" />
                </button>
              ))}
            </div>
          </div>
        ))}
      </Section>

      <Section title="Loss" actions={loss.data?.key && <span className="mono chart-key">{loss.data.key}</span>}>
        {!v.has_loss ? (
          <p className="quiet-note">No loss log was synced for this run.</p>
        ) : (
          <div className="card chart-card">
            <LossChart points={loss.data?.points ?? []} checkpoints={checkpointSteps} totalSteps={total} />
          </div>
        )}
        <ErrorNote error={loss.error} />
      </Section>

      {!v.training && (
        <Section title="How did it turn out?" description="Your rating stays with the run on its storage, to learn which settings work.">
          <Rating
            outcome={v.outcome}
            onRate={async o => {
              const path = `${base}/outcome?${q}`;
              if (o) await call(server, 'PUT', path, o);
              else await del(server, path);
              run.reload();
            }}
          />
        </Section>
      )}

      <Section title="Files" description="The finished LoRA, every checkpoint kept, the samples and logs. Download any of them, or delete what you don't need.">
        <RunFileExplorer server={server} remote={remote} name={v.name} training={v.training} onChanged={() => (run.reload(), files.reload())} />
      </Section>

      <Section title="Log">{v.has_log ? <LogTail text={log} /> : <p className="quiet-note">No log was synced for this run.</p>}</Section>

      {v.config && (
        <Section title="Settings">
          <details className="card saved-config">
            <summary>The run's config</summary>
            <pre className="log">{JSON.stringify(v.config, null, 2)}</pre>
          </details>
        </Section>
      )}

      {view && (
        <SampleViewer server={server} items={byStep.flatMap(([, list]) => list)} current={view} onPick={setView} onClose={() => setView(null)} config={p.sample} trigger={p.trigger_word} src={raw} />
      )}
    </>
  );
}
