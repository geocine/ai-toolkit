// A stored secret read back from the server only when asked, then copied.
// When the browser refuses the clipboard (plain http, Safari after a slow
// request), the value shows in a selected field to copy by hand.
import { useEffect, useRef, useState } from 'react';
import { copyText } from '../lib/machines';

export function CopySecret({ label = 'Copy', reveal, value }: { label?: string; reveal?: () => Promise<string>; value?: string }) {
  const [state, setState] = useState<'idle' | 'busy' | 'copied' | 'manual' | 'error'>('idle');
  const [text, setText] = useState('');
  const [error, setError] = useState('');
  const field = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (state !== 'copied') return;
    const t = setTimeout(() => setState('idle'), 2000);
    return () => clearTimeout(t);
  }, [state]);
  useEffect(() => {
    if (state === 'manual') field.current?.select();
  }, [state]);

  const run = async () => {
    setState('busy');
    try {
      const v = value ?? (reveal ? await reveal() : '');
      if (await copyText(v)) {
        setText('');
        setState('copied');
      } else {
        setText(v);
        setState('manual');
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setState('error');
    }
  };

  if (state === 'manual')
    return (
      <span className="copy-secret">
        <input ref={field} className="copy-secret-value" readOnly value={text} onFocus={e => e.target.select()} aria-label="Copy this value" spellCheck={false} />
        <button
          type="button"
          className="link"
          onClick={() => {
            setText('');
            setState('idle');
          }}
        >
          Hide
        </button>
      </span>
    );
  return (
    <span className="copy-secret">
      <button type="button" className="link" onClick={run} disabled={state === 'busy'}>
        {state === 'busy' ? 'Copying…' : state === 'copied' ? 'Copied' : label}
      </button>
      {state === 'error' && <span className="task-error">{error}</span>}
    </span>
  );
}
