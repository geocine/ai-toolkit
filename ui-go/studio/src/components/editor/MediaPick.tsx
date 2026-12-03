// A control or validation image for the job editor (upstream's
// SampleControlImage): uploaded to the GPU server the run trains on, through
// its own POST /v1/media/upload, and stored in the config as that server's
// path. Without a server, the path can still be typed.
import { ImagePlus, X } from 'lucide-react';
import { useRef, useState } from 'react';
import { ApiError, mediaUrl, url, type Server } from '../../lib/api';
import { useEditor } from './fields';

function uploadImage(s: Server, file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('files', file, file.name);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url(s, '/v1/media/upload'));
    if (s.token) xhr.setRequestHeader('Authorization', `Bearer ${s.token}`);
    xhr.onerror = () => reject(new ApiError(0, 'network', 'upload failed: network error'));
    xhr.onload = () => {
      let body: any = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* empty */
      }
      const path = body?.files?.[0];
      if (xhr.status >= 200 && xhr.status < 300 && typeof path === 'string') resolve(path);
      else reject(new ApiError(xhr.status, 'upload', body?.error ?? xhr.statusText ?? 'upload failed'));
    };
    xhr.send(form);
  });
}

const isAudio = (p: string) => /\.(mp3|wav|flac|ogg)$/i.test(p);

/** An audio file's cover art, as upstream's SampleControlImage shows it (a video gets its thumbnail from mediaUrl). */
function artUrl(s: Server, absPath: string): string {
  const idx = Math.max(absPath.lastIndexOf('/'), absPath.lastIndexOf('\\'));
  const folder = idx === 0 ? absPath[0] : absPath.slice(0, idx);
  return url(s, `/v1/media/art/${encodeURIComponent(folder)}/${encodeURIComponent(absPath.slice(idx + 1))}`);
}

export function MediaPick({ value, label, onChange, allowAudio }: { value: string | null; label: string; onChange: (path: string | null) => void; allowAudio?: boolean }) {
  const e = useEditor();
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pick = async (f: File) => {
    if (!e.server) return;
    setBusy(true);
    setError(null);
    try {
      onChange(await uploadImage(e.server, f));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="ed-media">
      <div className="ed-media-box">
        {value && e.server ? (
          <img src={isAudio(value) ? artUrl(e.server, value) : mediaUrl(e.server, value, true)} alt="" title={value} onError={ev => (ev.currentTarget.style.visibility = 'hidden')} />
        ) : value ? (
          <span className="mono ed-media-path">{value.split(/[\\/]/).pop()}</span>
        ) : null}
        {!value && (
          <button type="button" className="ed-media-add" disabled={!e.server || busy || e.readOnly} onClick={() => input.current?.click()} title={e.server ? label : 'Needs a GPU server to upload to'}>
            <ImagePlus size={18} />
            <span>{busy ? 'Uploading…' : label}</span>
          </button>
        )}
        {value && !e.readOnly && (
          <button type="button" className="btn btn-icon btn-ghost ed-media-clear" aria-label="Remove" title="Remove" onClick={() => onChange(null)}>
            <X size={14} />
          </button>
        )}
      </div>
      {!e.server && !value && !e.readOnly && <input className="ed-media-text" placeholder="Path on the GPU server" onChange={ev => ev.target.value.trim() && onChange(ev.target.value.trim())} />}
      {error && <small className="field-error">{error}</small>}
      <input
        ref={input}
        type="file"
        hidden
        accept={allowAudio ? 'image/*,video/*,audio/*' : 'image/*,video/*'}
        onChange={ev => {
          const f = ev.target.files?.[0];
          ev.target.value = '';
          if (f) pick(f);
        }}
      />
    </div>
  );
}
