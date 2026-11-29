// How a run turned out: great, okay or poor, and a note. Kept with the run
// (and on its storage), to learn later which settings work.
import { useEffect, useState } from 'react';
import type { Outcome } from '../lib/api';
import { ErrorNote } from './ui';

const ratings: { value: Outcome['rating']; label: string; tone: string }[] = [
  { value: 'great', label: 'Great', tone: 'tone-ok' },
  { value: 'okay', label: 'Okay', tone: 'tone-warn' },
  { value: 'poor', label: 'Poor', tone: 'tone-danger' },
];

export const ratingLabel = (o: Outcome | null | undefined) => ratings.find(r => r.value === o?.rating);

export function RatingBadge({ outcome }: { outcome: Outcome | null | undefined }) {
  const r = ratingLabel(outcome);
  return r ? (
    <span className={`badge ${r.tone}`} title={outcome?.note || undefined}>
      {r.label}
    </span>
  ) : null;
}

export function Rating({ outcome, onRate }: { outcome: Outcome | null | undefined; onRate: (o: { rating: Outcome['rating']; note: string } | null) => Promise<void> }) {
  const [note, setNote] = useState(outcome?.note ?? '');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => setNote(outcome?.note ?? ''), [outcome?.at]); // eslint-disable-line react-hooks/exhaustive-deps
  const send = async (o: { rating: Outcome['rating']; note: string } | null) => {
    setBusy(true);
    setError(null);
    try {
      await onRate(o);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="rating">
      <div className="rating-row" role="radiogroup" aria-label="How did it turn out?">
        {ratings.map(r => (
          <button
            key={r.value}
            type="button"
            role="radio"
            aria-checked={outcome?.rating === r.value}
            className={outcome?.rating === r.value ? `btn btn-sm rating-btn is-on ${r.tone}` : 'btn btn-sm rating-btn'}
            disabled={busy}
            onClick={() => send(outcome?.rating === r.value ? null : { rating: r.value, note })}
          >
            {r.label}
          </button>
        ))}
        <input
          className="rating-note"
          value={note}
          onChange={e => setNote(e.target.value)}
          onBlur={() => outcome && note.trim() !== (outcome.note ?? '') && send({ rating: outcome.rating, note: note.trim() })}
          onKeyDown={e => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
          placeholder={outcome ? 'Why? (likeness, flexibility, overtrained at…)' : 'Pick a rating, then a note on why'}
          aria-label="Note"
          maxLength={2000}
          disabled={busy || !outcome}
        />
      </div>
      <ErrorNote error={error} />
    </div>
  );
}
