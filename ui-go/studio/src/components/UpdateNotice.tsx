// A tab left open across a deploy keeps running the old build. The server
// serving this studio says its version in /v1/health; when that changes, the
// studio offers a reload instead of failing on files the new image no longer
// has.
import { RefreshCw } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { servedHere } from '../lib/auth';

const EVERY = 60_000;

export function UpdateNotice() {
  const first = useRef<string | null>(null);
  const [changed, setChanged] = useState(false);
  useEffect(() => {
    if (!servedHere()) return;
    let stop = false;
    const check = async () => {
      if (stop || document.visibilityState !== 'visible') return;
      try {
        const r = await fetch('/v1/health', { cache: 'no-store' });
        if (!r.ok) return;
        const v = ((await r.json()) as { version?: string }).version ?? '';
        if (!v) return;
        if (first.current === null) first.current = v;
        else if (v !== first.current) setChanged(true);
      } catch {
        /* the server is restarting: ask again later */
      }
    };
    check();
    const t = setInterval(check, EVERY);
    document.addEventListener('visibilitychange', check);
    return () => {
      stop = true;
      clearInterval(t);
      document.removeEventListener('visibilitychange', check);
    };
  }, []);
  if (!changed) return null;
  return (
    <div className="toast" role="status">
      <span>A new version of the studio is ready.</span>
      <button className="btn btn-sm btn-primary" onClick={() => window.location.reload()}>
        <RefreshCw />
        Reload
      </button>
    </div>
  );
}
