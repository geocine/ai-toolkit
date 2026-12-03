import { useEffect, useState } from 'react';
import { post, type CaptionFix, type Server } from '../lib/api';
import { Select } from './Select';
import { ErrorNote } from './ui';

type BulkOp = 'prefix' | 'suffix' | 'replace';
const bulkLabels: Record<BulkOp, string> = { prefix: 'Add to the start', suffix: 'Add to the end', replace: 'Find and replace' };

/**
 * Edits every caption at once (or only the ones shown, when a filter is on)
 * through captions/fix: a preview first, then Apply. Prefix and suffix are
 * added once, so applying twice changes nothing. No regex here; the API has it.
 */
export function BulkCaptions({
  server,
  dataset,
  trigger,
  files,
  locked,
  onApplied,
}: {
  server: Server;
  dataset: string;
  trigger: string;
  files: string[] | null;
  locked: boolean;
  onApplied: () => void;
}) {
  const [op, setOp] = useState<BulkOp>('prefix');
  const [text, setText] = useState('');
  const [find, setFind] = useState('');
  const [preview, setPreview] = useState<CaptionFix | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const ops = op === 'replace' ? [{ op, find, with: text }] : [{ op, text }];
  const ready = op === 'replace' ? find !== '' : text.trim() !== '';
  const send = (apply: boolean) => post<CaptionFix>(server, `/v1/datasets/${encodeURIComponent(dataset)}/captions/fix`, { ops, trigger, apply, ...(files ? { files } : {}) });
  const run = async (apply: boolean) => {
    setBusy(true);
    setError(null);
    try {
      const r = await send(apply);
      if (apply) {
        setPreview(null);
        setText('');
        setFind('');
        onApplied();
      } else setPreview(r);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };
  // a changed edit needs a fresh preview
  useEffect(() => setPreview(null), [op, text, find, files?.join('\u0000')]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <details className="bulk-captions">
      <summary>Edit {files ? `the ${files.length} shown captions` : 'all captions'} at once</summary>
      <div className="bulk-row">
        <Select value={op} onChange={e => setOp(e.target.value as BulkOp)} aria-label="Edit">
          {(Object.keys(bulkLabels) as BulkOp[]).map(o => (
            <option key={o} value={o}>
              {bulkLabels[o]}
            </option>
          ))}
        </Select>
        {op === 'replace' && <input value={find} onChange={e => setFind(e.target.value)} placeholder="Find" aria-label="Find" spellCheck={false} />}
        <input
          value={text}
          onChange={e => setText(e.target.value)}
          placeholder={op === 'replace' ? 'Replace with (empty removes it)' : op === 'prefix' ? 'e.g. photo of [trigger],' : 'e.g. , film grain'}
          aria-label={op === 'replace' ? 'Replace with' : 'Text'}
          spellCheck={false}
        />
        <button className="btn btn-sm" disabled={!ready || busy || locked} onClick={() => run(false)}>
          Preview
        </button>
      </div>
      {preview && (
        <div className="bulk-preview">
          {preview.changes.length === 0 ? (
            <p className="quiet-note">Nothing would change.</p>
          ) : (
            <>
              <ul>
                {preview.changes.slice(0, 3).map(c => (
                  <li key={c.file}>
                    <span className="muted mono">{c.file}</span>
                    <span className="bulk-before">{c.before ?? ''}</span>
                    <span className="bulk-after">{c.after}</span>
                  </li>
                ))}
              </ul>
              <button className="btn btn-sm btn-primary" disabled={busy || locked} onClick={() => run(true)}>
                {busy ? 'Saving…' : `Apply to ${preview.changes.length} caption${preview.changes.length === 1 ? '' : 's'}`}
              </button>
            </>
          )}
        </div>
      )}
      <ErrorNote error={error} />
    </details>
  );
}
