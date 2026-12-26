import { useState } from 'react';
import { call, get, type Items, type Server } from '../lib/api';
import { Select } from './Select';
import { ErrorNote, useLoad } from './ui';

export type CaptionPrompt = { id: string; name: string; text: string; built_in: boolean };

/** A slug for a new caption prompt preset's id. */
const promptId = (name: string) =>
  (
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '')
      .slice(0, 40) || 'prompt'
  ).replace(/^-/, '');

/**
 * Caption prompt selector + live editable preview, backed by /v1/caption-prompts:
 * pick a built-in or saved preset to view and use its full prompt, edit it,
 * save a new preset, update one of yours, or delete one of yours.
 */
export function CaptionPromptField({
  server,
  prompt,
  setPrompt,
  fallback,
  extra,
  className = 'field field-wide',
}: {
  server: Server;
  prompt: string;
  setPrompt: (p: string) => void;
  fallback: string;
  /** Optional extra named prompts (e.g. a training preset's own prompt). */
  extra?: [string, string][];
  className?: string;
}) {
  const list = useLoad(server, s => get<Items<CaptionPrompt>>(s, '/v1/caption-prompts'), []);
  const items = list.data?.items ?? [];
  const extras = (extra ?? []).filter(([, text]) => text.trim() && text.trim() !== fallback.trim() && !items.some(p => p.text.trim() === text.trim()));
  const trimmed = prompt.trim();
  const chosen = items.find(p => p.text.trim() === trimmed);
  const chosenExtra = !chosen ? extras.find(([, text]) => text.trim() === trimmed) : undefined;
  const [editingOwn, setEditingOwn] = useState<CaptionPrompt | null>(null);
  const [naming, setNaming] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const selectValue = chosen ? chosen.id : chosenExtra ? `extra:${chosenExtra[0]}` : trimmed === fallback.trim() ? '' : '*';

  const save = async (name: string, replaceId?: string) => {
    const cleanName = name.trim();
    const cleanText = prompt.trim();
    if (!cleanName || !cleanText) return;
    setBusy(true);
    setError(null);
    try {
      let id = replaceId ?? promptId(cleanName);
      if (!replaceId) {
        while (items.some(p => p.id === id && (p.built_in || p.name !== cleanName))) {
          id = `${id.slice(0, 44)}-${Math.floor(Math.random() * 1000)}`;
        }
      }
      await call(server, 'PUT', `/v1/caption-prompts/${encodeURIComponent(id)}`, { name: cleanName, text: cleanText });
      setNaming(null);
      setEditingOwn(null);
      await list.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  const remove = async (p: CaptionPrompt) => {
    setBusy(true);
    setError(null);
    try {
      await call(server, 'DELETE', `/v1/caption-prompts/${encodeURIComponent(p.id)}`);
      if (editingOwn?.id === p.id) setEditingOwn(null);
      await list.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  const canUpdateOwn = !!editingOwn && !chosen && trimmed.length > 0 && editingOwn.text.trim() !== trimmed;

  return (
    <div className={className}>
      <span>Prompt</span>
      <div className="prompt-pick">
        <Select
          value={selectValue}
          onChange={e => {
            const v = e.target.value;
            setNaming(null);
            if (v === '') {
              setEditingOwn(null);
              setPrompt(fallback);
              return;
            }
            if (v.startsWith('extra:')) {
              const found = extras.find(([k]) => `extra:${k}` === v);
              setEditingOwn(null);
              if (found) setPrompt(found[1]);
              return;
            }
            const p = items.find(x => x.id === v);
            if (p) {
              setEditingOwn(p.built_in ? null : p);
              setPrompt(p.text);
            }
          }}
          aria-label="Prompt preset"
        >
          <option value="">The captioner's own prompt</option>
          {selectValue === '*' && <option value="*">Custom (unsaved)</option>}
          {extras.map(([k]) => (
            <option key={`extra:${k}`} value={`extra:${k}`}>
              {k}
            </option>
          ))}
          {items.map(p => (
            <option key={p.id} value={p.id}>
              {p.name}
              {p.built_in ? '' : ' (yours)'}
            </option>
          ))}
        </Select>
        {chosen && !chosen.built_in ? (
          <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => remove(chosen)}>
            Delete
          </button>
        ) : (
          <>
            {canUpdateOwn && (
              <button type="button" className="btn btn-sm" disabled={busy} onClick={() => save(editingOwn.name, editingOwn.id)}>
                Update
              </button>
            )}
            {naming === null && (
              <button type="button" className="btn btn-sm" disabled={busy || !trimmed} onClick={() => setNaming(chosen ? `${chosen.name} copy` : '')}>
                Save as preset
              </button>
            )}
          </>
        )}
      </div>
      {naming !== null && (
        <div className="prompt-pick">
          <input
            autoFocus
            value={naming}
            onChange={e => setNaming(e.target.value)}
            placeholder="Preset name"
            maxLength={80}
            onKeyDown={e => e.key === 'Enter' && naming.trim() && (e.preventDefault(), save(naming))}
          />
          <button type="button" className="btn btn-sm btn-primary" disabled={busy || !naming.trim() || !trimmed} onClick={() => save(naming)}>
            Save
          </button>
          <button type="button" className="btn btn-sm btn-ghost" disabled={busy} onClick={() => setNaming(null)}>
            Cancel
          </button>
        </div>
      )}
      <textarea
        rows={5}
        value={prompt}
        onChange={e => {
          if (chosen && !chosen.built_in) setEditingOwn(chosen);
          setPrompt(e.target.value);
        }}
        placeholder="Write or pick a caption prompt…"
      />
      <small>
        This exact prompt is sent to the captioner. Keep <span className="mono">[trigger]</span> as written: the trainer puts your trigger word there.
      </small>
      <ErrorNote error={error} />
    </div>
  );
}
