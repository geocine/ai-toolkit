import { AlertTriangle, Copy, Plus, Upload, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { Server } from '../lib/api';
import { addImage, type CollectionLora, type GalleryItem, type UsedLora } from '../lib/collection';
import { readGenMeta, type GenMetaSource } from '../lib/genMeta';
import { Dialog } from './Dialog';
import { NumberInput } from './NumberInput';
import { Select } from './Select';
import { Callout, ErrorNote, Progress } from './ui';

const ACCEPT = 'image/png,image/jpeg,image/webp,image/gif,video/mp4,video/webm';
export const isGalleryMedia = (f: File) => /\.(png|jpe?g|webp|gif|mp4|webm)$/i.test(f.name) || /^(image\/(png|jpeg|webp|gif)|video\/(mp4|webm))$/.test(f.type);

async function sha256Hex(file: File): Promise<string> {
  try {
    if (!globalThis.crypto?.subtle) return '';
    const buf = await file.arrayBuffer();
    const digest = await crypto.subtle.digest('SHA-256', buf);
    return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
  } catch {
    return '';
  }
}

interface Entry {
  id: string;
  file: File;
  sha256: string;
  preview: string;
  isVideo: boolean;
  source: GenMetaSource;
  prompt: string;
  negative: string;
  model: string;
  seed: string;
  steps: string;
  guidance: string;
  width: string;
  height: string;
  loras: UsedLora[];
  attachLoraId: string;
  settings: Record<string, unknown> | null;
}

let entrySeq = 0;

function normKey(s: string): string {
  return s
    .toLowerCase()
    .replace(/\.(safetensors|ckpt|pt|bin)$/i, '')
    .replace(/[^a-z0-9]+/g, '');
}

/** Tries to match an extracted LoRA name from ComfyUI/A1111 against the user's collection LoRAs. */
function matchCollectionLora(used: UsedLora[], collection: CollectionLora[]): CollectionLora | undefined {
  if (!used.length || !collection.length) return undefined;
  const want = used.map(u => normKey(u.name)).filter(Boolean);
  for (const l of collection) {
    const k = normKey(l.name);
    if (k && want.some(w => w === k || w.includes(k) || k.includes(w))) return l;
  }
  return undefined;
}

const sourceLabel: Record<Exclude<GenMetaSource, null>, string> = {
  comfyui: 'ComfyUI',
  a1111: 'A1111 / Forge',
  swarmui: 'SwarmUI',
};

/**
 * Upload modal for Gallery and LoRA Samples: reads ComfyUI / A1111 / SwarmUI
 * metadata and dimensions from each file automatically, lets the user review
 * or fill in prompt and parameters, and attaches images to a LoRA.
 */
export function GalleryUploadDialog({
  server,
  remoteId,
  initialFiles,
  loras = [],
  existing = [],
  fixedLora,
  defaultLoraId = '',
  onDone,
  onClose,
}: {
  server: Server;
  remoteId: string;
  initialFiles: File[];
  loras?: CollectionLora[];
  /** Existing gallery items to flag duplicate uploads before sending. */
  existing?: GalleryItem[];
  /** When opened from a LoRA page, every upload becomes a sample of this LoRA. */
  fixedLora?: CollectionLora;
  /** Default LoRA to attach to (e.g. current Gallery filter). */
  defaultLoraId?: string;
  onDone(): void;
  onClose(): void;
}) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [idx, setIdx] = useState(0);
  const [parsing, setParsing] = useState(true);
  const [uploading, setUploading] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState<unknown>(null);
  const moreRef = useRef<HTMLInputElement>(null);
  const previews = useRef<string[]>([]);
  const mounted = useRef(true);

  const parseAndAdd = async (files: File[], isCancelled?: () => boolean) => {
    const valid = files.filter(isGalleryMedia);
    if (!valid.length) return;
    setParsing(true);
    try {
      const built = await Promise.all(
        valid.map(async file => {
          const [m, sha256] = await Promise.all([readGenMeta(file), sha256Hex(file)]);
          const matched = fixedLora ? undefined : matchCollectionLora(m.loras, loras);
          const attachLoraId = fixedLora ? fixedLora.id : defaultLoraId || matched?.id || '';
          const usedLoras: UsedLora[] = m.loras.length
            ? m.loras.map(u => {
                const hit = (fixedLora ? [fixedLora] : loras).find(l => normKey(l.name) === normKey(u.name));
                return hit ? { ...u, id: hit.id } : u;
              })
            : fixedLora
              ? [{ id: fixedLora.id, name: fixedLora.name, strength: fixedLora.strength }]
              : [];
          return {
            id: `u${++entrySeq}`,
            file,
            sha256,
            preview: '',
            isVideo: file.type.startsWith('video/') || /\.(mp4|webm)$/i.test(file.name),
            source: m.source,
            prompt: m.prompt,
            negative: m.negative,
            model: m.model || fixedLora?.base_model || '',
            seed: m.seed !== undefined ? String(m.seed) : '',
            steps: m.steps !== undefined ? String(m.steps) : '',
            guidance: m.guidance !== undefined ? String(m.guidance) : '',
            width: m.width !== undefined ? String(m.width) : '',
            height: m.height !== undefined ? String(m.height) : '',
            loras: usedLoras,
            attachLoraId,
            settings: m.settings ?? null,
          } satisfies Entry;
        }),
      );
      if (isCancelled?.() || !mounted.current) return;
      for (const e of built) {
        e.preview = URL.createObjectURL(e.file);
        previews.current.push(e.preview);
      }
      setEntries(prev => [...prev, ...built]);
    } finally {
      if (!isCancelled?.() && mounted.current) setParsing(false);
    }
  };

  useEffect(() => {
    mounted.current = true;
    let cancelled = false;
    parseAndAdd(initialFiles, () => cancelled);
    return () => {
      cancelled = true;
      mounted.current = false;
      for (const u of previews.current) URL.revokeObjectURL(u);
      previews.current = [];
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Allow pasting an image right into the dialog
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const fs = [...(e.clipboardData?.files ?? [])].filter(isGalleryMedia);
      if (fs.length) {
        e.preventDefault();
        parseAndAdd(fs);
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  });

  const dupReason = useMemo(() => {
    const existingShas = new Set(existing.map(x => x.sha256).filter((s): s is string => !!s));
    const seenBatch = new Map<string, string>();
    const map = new Map<string, 'gallery' | 'batch'>();
    for (const e of entries) {
      const w = Number(e.width) || 0;
      const h = Number(e.height) || 0;
      const inGallery =
        (e.sha256 && existingShas.has(e.sha256)) ||
        existing.some(x => !x.sha256 && x.size === e.file.size && w > 0 && h > 0 && x.width === w && x.height === h);
      if (inGallery) {
        map.set(e.id, 'gallery');
        continue;
      }
      const key = e.sha256 || `${e.file.name}:${e.file.size}:${e.file.lastModified}`;
      if (seenBatch.has(key)) {
        map.set(e.id, 'batch');
      } else {
        seenBatch.set(key, e.id);
      }
    }
    return map;
  }, [entries, existing]);

  const dupCount = dupReason.size;
  const removeDuplicates = () => {
    const next = entries.filter(e => !dupReason.has(e.id));
    if (!next.length) {
      onClose();
      return;
    }
    setEntries(next);
    setIdx(0);
  };

  const safeIdx = Math.min(idx, Math.max(0, entries.length - 1));
  const cur = entries[safeIdx];
  const curDup = cur ? dupReason.get(cur.id) : undefined;

  const patchCur = (fn: (e: Entry) => Entry) => setEntries(prev => prev.map((e, i) => (i === safeIdx ? fn(e) : e)));

  const removeAt = (i: number) => {
    const next = entries.filter((_, j) => j !== i);
    if (!next.length) {
      onClose();
      return;
    }
    setEntries(next);
    setIdx(prev => Math.max(0, Math.min(prev, next.length - 1)));
  };

  const applyToAll = () => {
    if (!cur || entries.length < 2) return;
    setEntries(prev =>
      prev.map((e, i) =>
        i === safeIdx
          ? e
          : {
              ...e,
              prompt: cur.prompt,
              negative: cur.negative,
              model: cur.model,
              steps: cur.steps,
              guidance: cur.guidance,
              loras: cur.loras.map(l => ({ ...l })),
              attachLoraId: cur.attachLoraId,
            },
      ),
    );
  };

  const submit = async () => {
    if (!entries.length || uploading) return;
    setError(null);
    const snapshot = [...entries];
    setUploading({ done: 0, total: snapshot.length });
    const uploadedIds = new Set<string>();
    try {
      for (let i = 0; i < snapshot.length; i++) {
        const e = snapshot[i];
        const num = (s: string) => (s.trim() !== '' && Number.isFinite(Number(s)) ? Number(s) : undefined);
        const seedVal = num(e.seed);
        const stepsVal = num(e.steps);
        const guidanceVal = num(e.guidance);
        const wVal = num(e.width);
        const hVal = num(e.height);
        const cleanLoras = e.loras
          .map(l => ({ ...l, name: l.name.trim(), strength: Number.isFinite(l.strength) ? l.strength : 1 }))
          .filter(l => l.name);
        const meta: Partial<GalleryItem> = {
          from: 'upload',
          prompt: e.prompt.trim(),
          negative: e.negative.trim() || undefined,
          model: e.model.trim() || undefined,
          seed: seedVal !== undefined ? Math.round(seedVal) : undefined,
          steps: stepsVal !== undefined ? Math.round(stepsVal) : undefined,
          guidance: guidanceVal,
          width: wVal !== undefined && wVal > 0 ? Math.round(wVal) : undefined,
          height: hVal !== undefined && hVal > 0 ? Math.round(hVal) : undefined,
          loras: cleanLoras.length ? cleanLoras : undefined,
          settings: e.settings ?? undefined,
        };
        await addImage(server, remoteId, e.file, e.file.name, meta, fixedLora?.id ?? (e.attachLoraId || undefined), { dedupe: true });
        uploadedIds.add(e.id);
        setUploading({ done: i + 1, total: snapshot.length });
      }
      onDone();
      onClose();
    } catch (e) {
      if (uploadedIds.size > 0) {
        setEntries(prev => prev.filter(x => !uploadedIds.has(x.id)));
        setIdx(0);
        onDone();
      }
      setError(e);
      setUploading(null);
    }
  };

  return (
    <Dialog
      wide
      title={fixedLora ? `Add samples to ${fixedLora.name}` : 'Add images to gallery'}
      description="ComfyUI, A1111/Forge and SwarmUI prompts and parameters are read automatically from PNG, WebP and JPEG files. Edit any field before uploading."
      onClose={() => !uploading && onClose()}
      footer={
        <>
          <input
            ref={moreRef}
            type="file"
            accept={ACCEPT}
            multiple
            hidden
            onChange={e => {
              const fs = [...(e.target.files ?? [])];
              e.target.value = '';
              if (fs.length) parseAndAdd(fs);
            }}
          />
          <button type="button" className="btn btn-ghost" disabled={!!uploading} onClick={() => moreRef.current?.click()}>
            <Plus /> Add more
          </button>
          <span style={{ flex: 1 }} />
          <button type="button" className="btn btn-ghost" disabled={!!uploading} onClick={onClose}>
            Cancel
          </button>
          <button type="button" className="btn btn-primary" disabled={!entries.length || parsing || !!uploading} onClick={submit}>
            <Upload /> {uploading ? `Uploading ${uploading.done} / ${uploading.total}…` : `Add ${entries.length} image${entries.length === 1 ? '' : 's'}`}
          </button>
        </>
      }
    >
      {parsing && !entries.length ? (
        <p className="muted">Reading image metadata…</p>
      ) : (
        cur && (
          <div className="gu-body">
            {dupCount > 0 && (
              <Callout kind="warn">
                <div className="gu-dup-bar">
                  <span>
                    <AlertTriangle size={14} aria-hidden style={{ verticalAlign: '-2px', marginRight: 6 }} />
                    {dupCount} duplicate image{dupCount === 1 ? '' : 's'} detected (already in the gallery or repeated in this batch).
                    {fixedLora ? ' Uploading will reuse existing gallery copies and attach them to this LoRA.' : ' Duplicates are skipped automatically on upload.'}
                  </span>
                  {!uploading && (
                    <button type="button" className="btn btn-sm" onClick={removeDuplicates}>
                      Remove {dupCount} duplicate{dupCount === 1 ? '' : 's'}
                    </button>
                  )}
                </div>
              </Callout>
            )}
            {entries.length > 1 && (
              <div className="gu-strip" role="tablist" aria-label="Images to upload">
                {entries.map((e, i) => {
                  const dup = dupReason.get(e.id);
                  return (
                    <div key={e.id} className={`gu-thumb${i === safeIdx ? ' is-on' : ''}${dup ? ' is-dup' : ''}`}>
                      <button type="button" className="gu-thumb-hit" onClick={() => setIdx(i)} aria-selected={i === safeIdx} title={dup ? `${e.file.name} (duplicate)` : e.file.name}>
                        {e.isVideo ? <video src={e.preview} muted /> : <img src={e.preview} alt="" />}
                        {dup ? <span className="gu-thumb-tag gu-thumb-dup">Dup</span> : e.source && <span className="gu-thumb-tag">{sourceLabel[e.source]}</span>}
                      </button>
                      {!uploading && (
                        <button type="button" className="gu-thumb-x" aria-label={`Remove ${e.file.name}`} onClick={() => removeAt(i)}>
                          <X size={12} />
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            <div className="gu-main">
              <div className="gu-preview">
                {cur.isVideo ? <video src={cur.preview} controls muted /> : <img src={cur.preview} alt="" />}
                <div className="gu-preview-meta">
                  <span className="mono" title={cur.file.name}>
                    {cur.file.name}
                  </span>
                  <div className="gu-badges">
                    {curDup === 'gallery' && <span className="badge tone-warn">Already in gallery</span>}
                    {curDup === 'batch' && <span className="badge tone-warn">Duplicate in batch</span>}
                    {cur.source ? <span className="badge tone-ok">{sourceLabel[cur.source]} metadata</span> : <span className="badge tone-quiet">No embedded metadata</span>}
                    {cur.width && cur.height && (
                      <span className="badge tone-quiet num">
                        {cur.width} × {cur.height}
                      </span>
                    )}
                  </div>
                </div>
              </div>

              <div className="gu-fields">
                {!fixedLora && loras.length > 0 && (
                  <label className="field">
                    <span>Sample of LoRA</span>
                    <Select value={cur.attachLoraId} onChange={e => patchCur(x => ({ ...x, attachLoraId: e.target.value }))}>
                      <option value="">Gallery only (no LoRA)</option>
                      {loras.map(l => (
                        <option key={l.id} value={l.id}>
                          {l.name}
                        </option>
                      ))}
                    </Select>
                  </label>
                )}

                <label className="field">
                  <span>Prompt</span>
                  <textarea rows={3} value={cur.prompt} placeholder="Prompt used to generate this image…" onChange={e => patchCur(x => ({ ...x, prompt: e.target.value }))} />
                </label>

                <label className="field">
                  <span>Negative prompt</span>
                  <input value={cur.negative} placeholder="Optional" onChange={e => patchCur(x => ({ ...x, negative: e.target.value }))} />
                </label>

                <div className="gu-params">
                  <label className="field gu-span-2">
                    <span>Base model</span>
                    <input value={cur.model} placeholder="e.g. Flux, Z-Image, SDXL…" onChange={e => patchCur(x => ({ ...x, model: e.target.value }))} />
                  </label>
                  <label className="field">
                    <span>Seed</span>
                    <input value={cur.seed} inputMode="numeric" placeholder="Optional" onChange={e => patchCur(x => ({ ...x, seed: e.target.value }))} />
                  </label>
                  <label className="field">
                    <span>Steps</span>
                    <input value={cur.steps} inputMode="numeric" placeholder="Optional" onChange={e => patchCur(x => ({ ...x, steps: e.target.value }))} />
                  </label>
                  <label className="field">
                    <span>Guidance / CFG</span>
                    <input value={cur.guidance} inputMode="decimal" placeholder="Optional" onChange={e => patchCur(x => ({ ...x, guidance: e.target.value }))} />
                  </label>
                  <label className="field">
                    <span>Size (W × H)</span>
                    <div className="gu-size">
                      <input value={cur.width} inputMode="numeric" placeholder="W" aria-label="Width" onChange={e => patchCur(x => ({ ...x, width: e.target.value }))} />
                      <span className="muted">×</span>
                      <input value={cur.height} inputMode="numeric" placeholder="H" aria-label="Height" onChange={e => patchCur(x => ({ ...x, height: e.target.value }))} />
                    </div>
                  </label>
                </div>

                <div className="field">
                  <div className="gu-loras-head">
                    <span>LoRAs used</span>
                    <button
                      type="button"
                      className="btn btn-sm btn-ghost"
                      onClick={() => patchCur(x => ({ ...x, loras: [...x.loras, { name: fixedLora?.name ?? '', strength: fixedLora?.strength ?? 1, id: fixedLora?.id }] }))}
                    >
                      <Plus size={14} /> Add LoRA
                    </button>
                  </div>
                  {cur.loras.length > 0 && (
                    <div className="gu-loras">
                      {cur.loras.map((l, li) => (
                        <div key={li} className="gu-lora-row">
                          <input
                            value={l.name}
                            placeholder="LoRA name"
                            onChange={e => patchCur(x => ({ ...x, loras: x.loras.map((r, j) => (j === li ? { ...r, name: e.target.value } : r)) }))}
                          />
                          <NumberInput
                            step={0.05}
                            fallback={1}
                            value={l.strength}
                            aria-label="Strength"
                            className="gu-lora-str"
                            onValue={n => patchCur(x => ({ ...x, loras: x.loras.map((r, j) => (j === li ? { ...r, strength: n } : r)) }))}
                          />
                          <button
                            type="button"
                            className="btn btn-sm btn-ghost btn-icon"
                            aria-label="Remove LoRA"
                            onClick={() => patchCur(x => ({ ...x, loras: x.loras.filter((_, j) => j !== li) }))}
                          >
                            <X size={14} />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {entries.length > 1 && (
                  <div className="gu-batch-act">
                    <button type="button" className="btn btn-sm" onClick={applyToAll}>
                      <Copy size={14} /> Copy prompt &amp; params to all {entries.length} images
                    </button>
                  </div>
                )}

                {cur.settings && (
                  <details className="gv-settings">
                    <summary>Extracted workflow / settings</summary>
                    <pre className="mono">{JSON.stringify(cur.settings, null, 2).slice(0, 8000)}</pre>
                  </details>
                )}
              </div>
            </div>
          </div>
        )
      )}
      {uploading && <Progress value={uploading.done} max={uploading.total} />}
      <ErrorNote error={error} />
    </Dialog>
  );
}
