import { Check, Eye, Plus, Rocket, ScanFace, Sparkles, Type, Wand2 } from 'lucide-react';
import type { ReactNode } from 'react';
import type { PhotoFilter } from './PhotoGrid';
import type { PhotoFinding, PhotoFixOp, PhotoReview } from '../lib/photoTypes';
import { href } from '../lib/route';

// The one thing to do next with a dataset, worked out from the server's photo
// review and the caption count: fix what blocks training, then what weakens
// it, then caption, then train. A warning can be skipped (remembered per
// dataset); the server's judge decides what is wrong, this only orders it.

type Act = { label: string; icon: ReactNode; run: () => void; primary?: boolean };
type Step = { id: string; stage: 0 | 1 | 2; title: string; detail?: string; acts: Act[]; wait?: boolean; skip?: boolean; note?: string };

export type NextStepProps = {
  review: PhotoReview | null;
  images: number;
  captioned: number;
  gpus: number;
  /** the first ready GPU server's name (a face check on the studio API runs there) */
  gpuName?: string;
  /** a GPU server on its way, while none is ready ("Slate Tiger · RTX 3090 is renting") */
  renting?: string;
  /** the renting server was rented from Train on it: the page carries on by itself */
  rentingForTrain?: boolean;
  studioApi: boolean;
  busy: boolean;
  skipped: string[];
  onSkip: (id: string) => void;
  onUnskip: () => void;
  onFix: (op: PhotoFixOp, done: string) => void;
  onShow: (filter: PhotoFilter) => void;
  onAdd: () => void;
  onCaption: () => void;
  onCaptions: () => void;
  onCheckFaces: () => void;
  onTrain: () => void;
};

const n = (k: number, one: string, many = one + 's') => `${k} ${k === 1 ? one : many}`;

/** The flag every one of these photos has, so the grid shows just them; else every flagged photo. */
function sharedFlag(r: PhotoReview, files: string[], message = ''): PhotoFilter {
  const items = r.items.filter(i => files.includes(i.file));
  if (!items.length) return 'flagged';
  const common = items[0].flags.filter(fl => items.every(i => i.flags.includes(fl)));
  const exact = common.filter(fl => (r.counts[fl] ?? 0) === files.length);
  const named = (fl: string) => message.toLowerCase().includes(fl.replace(/_/g, ' '));
  return exact.find(named) ?? exact[0] ?? common.find(named) ?? common[0] ?? 'flagged';
}

/** What a warning offers: its ready-made fix, a look at the photos, or the place to act. */
function actsFor(f: PhotoFinding, p: NextStepProps, r: PhotoReview): Act[] {
  const show = (filter: PhotoFilter, label = 'Show them'): Act => ({ label, icon: <Eye />, run: () => p.onShow(filter) });
  const k = f.files?.length ?? 0;
  switch (f.op?.op) {
    case 'set_aside':
    case 'set_aside_flagged': {
      // Identity outliers often flip once the user sets the right reference photo:
      // make reviewing them primary rather than bulk-excluding them on one click.
      const reviewFirst = f.id === 'identity_outliers';
      const showAct = show(f.id === 'duplicates' ? 'duplicate' : reviewFirst ? 'not_them' : 'flagged');
      const leaveAct: Act = {
        label: k ? `Leave ${k === 1 ? 'it' : 'them'} out` : 'Leave them out',
        icon: <Wand2 />,
        primary: !reviewFirst,
        run: () => p.onFix(f.op!, `Left out ${n(k, 'photo')}. They are under Left out below; Restore puts them back.`),
      };
      return reviewFirst ? [{ ...showAct, primary: true }, leaveAct] : [leaveAct, showAct];
    }
    case 'convert':
      return [{ label: 'Convert them', icon: <Wand2 />, primary: true, run: () => p.onFix(f.op!, `Converted ${n(k, 'file')}. The originals are kept under Originals kept.`) }];
    case 'rename_same_stem':
      return [{ label: 'Rename them', icon: <Wand2 />, primary: true, run: () => p.onFix(f.op!, `Renamed ${n(k, 'file')}.`) }];
  }
  switch (f.id) {
    case 'count_none':
    case 'count_very_low':
    case 'count_low':
      return [{ label: 'Add photos', icon: <Plus />, primary: true, run: p.onAdd }];
    case 'to_look_at':
      return [show(sharedFlag(r, f.files ?? [], f.message), `Show ${k === 1 ? 'it' : 'them'}`)];
    case 'low_res_share':
      return [show('small')];
    case 'two_people':
      return [show(null, 'Show the photos')];
    case 'people_in_captions':
      return [{ label: 'Open captions', icon: <Type />, run: p.onCaptions }];
    default:
      return f.fix && /^add\b/i.test(f.fix) ? [{ label: 'Add photos', icon: <Plus />, run: p.onAdd }] : [];
  }
}

export function nextSteps(p: NextStepProps): Step[] {
  const r = p.review;
  if (!p.images) return [];
  if (!r) return [{ id: 'loading', stage: 0, title: 'Checking the photos…', acts: [], wait: true }];
  if (r.pending > 0)
    return [{ id: 'pending', stage: 0, title: `Checking the photos: ${r.total - r.pending} of ${r.total} done.`, detail: 'The next step shows up when every photo is checked.', acts: [], wait: true }];

  const steps: Step[] = [];
  for (const f of r.findings) {
    if (f.level === 'info' || f.id === 'pending') continue;
    steps.push({ id: f.id, stage: 0, title: f.message, detail: f.fix, acts: actsFor(f, p, r), skip: f.level !== 'block' });
  }
  const person = r.kind === 'person';
  const canFaces = r.faces.available || r.faces.on_gpu;
  if (person && canFaces && (r.faces.state === 'none' || r.faces.state === 'failed' || r.faces.state === 'stopped' || r.faces.stale)) {
    const again = r.faces.stale || r.faces.state === 'failed';
    // the studio API checks on a GPU server it rents: the photos go there and the results come back
    const gpu = r.faces.on_gpu && !r.faces.available;
    steps.push({
      id: r.faces.stale ? 'faces_stale' : 'faces',
      stage: 0,
      title: r.faces.stale ? 'Photos changed after the face check.' : 'Check the faces.',
      detail: gpu
        ? p.gpus
          ? `Finds other people, look-alikes, angles and framing. The photos are checked on ${p.gpuName ?? 'your GPU server'} and the results kept here; a minute or two.`
          : 'Finds other people, look-alikes, angles and framing. It runs on a GPU server: rent one and the results come back here.'
        : 'Finds other people, look-alikes, angles and framing. It runs on the CPU and takes a minute or two.',
      acts:
        gpu && !p.gpus
          ? [{ label: 'Rent a GPU server to check faces', icon: <ScanFace />, primary: true, run: () => (location.hash = href({ page: 'rent' })) }]
          : [{ label: again ? 'Check faces again' : 'Check faces', icon: <ScanFace />, primary: true, run: p.onCheckFaces }],
      skip: true,
    });
  }
  const missing = Math.max(0, p.images - p.captioned);
  if (missing > 0) {
    const acts: Act[] = p.gpus
      ? [
          { label: `Caption ${n(missing, 'photo')}`, icon: <Sparkles />, primary: true, run: p.onCaption },
          { label: 'Write them', icon: <Type />, run: p.onCaptions },
        ]
      : [
          { label: 'Write them', icon: <Type />, primary: true, run: p.onCaptions },
          { label: 'Rent a GPU server to caption', icon: <Sparkles />, run: () => (location.hash = href({ page: 'rent' })) },
        ];
    steps.push({
      id: 'captions',
      stage: 1,
      title: missing === p.images ? `No photo has a caption yet.` : `${n(missing, 'photo')} ${missing === 1 ? 'has' : 'have'} no caption.`,
      detail: p.gpus
        ? 'A model on your GPU server writes them; you can edit any of them after.'
        : 'Captioning with a model needs a running GPU server. Without captions the trainer uses the trigger word alone.',
      acts,
      skip: true,
    });
  }
  const faceNote = person && !canFaces && p.studioApi ? ' Faces are checked on the GPU server, in New run.' : '';
  steps.push({
    id: 'train',
    stage: 2,
    title: `Ready to train: grade ${r.grade}, ${n(r.usable, 'usable photo')}.`,
    detail: (r.grade_line || '') + faceNote,
    // the GPU server the train dialog waits for: its progress stays in view after the dialog closes
    note:
      !p.gpus && p.renting
        ? p.rentingForTrain
          ? `${p.renting}. When it's ready, this page copies the photos there and opens New run.`
          : `${p.renting}. Train on it picks it as soon as it's ready.`
        : undefined,
    acts: [{ label: 'Train on it', icon: <Rocket />, primary: true, run: p.onTrain }],
  });
  return steps;
}

const stages = ['Photos', 'Captions', 'Train'];

export function NextStep(p: NextStepProps) {
  const all = nextSteps(p);
  if (!all.length || p.busy) return null;
  const open = all.filter(s => !s.skip || !p.skipped.includes(s.id));
  const step = open[0];
  const left = open.filter(s => s.stage === step.stage && !s.wait).length - 1;
  const hidden = all.length - open.length;
  return (
    <section className={step.stage === 2 ? 'card next-step is-ready' : 'card next-step'} aria-label="Next step" aria-live="polite">
      <ol className="next-stages">
        {stages.map((label, i) => (
          <li key={label} className={i < step.stage ? 'is-done' : i === step.stage ? 'is-now' : undefined}>
            <span className="next-dot">{i < step.stage ? <Check /> : i + 1}</span>
            {label}
          </li>
        ))}
      </ol>
      <div className="next-body">
        <div className="next-text">
          <p className="next-title">
            {step.wait && <span className="next-spin" aria-hidden />}
            {step.title}
          </p>
          {step.detail && <p className="muted next-detail">{step.detail}</p>}
          {step.note && (
            <p className="next-note">
              <span className="next-spin" aria-hidden />
              {step.note}
            </p>
          )}
          {(left > 0 || hidden > 0) && (
            <p className="quiet-note next-more">
              {left > 0 && <>{n(left, 'more thing', 'more things')} to look at after this</>}
              {left > 0 && hidden > 0 && ' · '}
              {hidden > 0 && (
                <button type="button" className="link" onClick={p.onUnskip}>
                  {n(hidden, 'skipped step')}: show again
                </button>
              )}
            </p>
          )}
        </div>
      </div>
      {(step.acts.length > 0 || step.skip) && (
        <div className="next-acts">
          {step.skip && (
            <button type="button" className="btn btn-ghost" onClick={() => p.onSkip(step.id)}>
              {step.stage === 1 ? 'Train without' : 'Skip'}
            </button>
          )}
          {step.acts.map(a => (
            <button key={a.label} type="button" className={a.primary ? 'btn btn-primary' : 'btn'} onClick={a.run}>
              {a.icon}
              {a.label}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
