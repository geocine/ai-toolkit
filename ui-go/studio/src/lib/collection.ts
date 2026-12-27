// The LoRA collection, its gallery and stacks, kept on the studio's storage
// (internal/collection). Every call goes to the studio (home) with the
// storage it lives on (?remote=): the default sync storage, else the first.
import { useLoad } from '../components/ui';
import { ApiError, call, del, get, post, putBytes, url, type Items, type Remote, type Server, type Settings } from './api';

export interface UsedLora {
  id?: string;
  name: string;
  strength: number;
}

/** One image in the gallery and how it was made. */
export interface GalleryItem {
  id: string;
  key: string;
  thumb_key?: string;
  size: number;
  sha256?: string;
  kind: 'image' | 'video';
  prompt: string;
  negative?: string;
  seed?: number;
  width?: number;
  height?: number;
  focal_x?: number;
  focal_y?: number;
  steps?: number;
  guidance?: number;
  model?: string;
  loras?: UsedLora[];
  /** the whole generation request, to make it again */
  settings?: Record<string, unknown> | null;
  from: 'generate' | 'run' | 'upload';
  run?: string;
  step?: number;
  lora_ids: string[];
  created_at: string;
  url?: string;
  thumb_url?: string;
  duplicate?: boolean;
}

export interface CollectionLora {
  id: string;
  name: string;
  description: string;
  usage: string;
  trigger_words: string[];
  strength: number;
  base_model: string;
  file: { key: string; size: number; sha256: string; url?: string };
  source: { kind: 'run' | 'upload' | 'merge' | 'key'; run?: string; step?: number; key?: string; from?: string[] };
  samples: GalleryItem[];
  created_at: string;
  updated_at: string;
}

export interface Stack {
  id: string;
  name: string;
  description: string;
  items: { id: string; strength: number }[];
  created_at: string;
  updated_at: string;
}

/** The storage the collection lives on: the default sync storage, else the first. */
export function useCollectionRemote(home: Server | null) {
  return useLoad(
    home,
    async s => {
      const [remotes, settings] = await Promise.all([get<Items<Remote>>(s, '/v1/remotes'), get<Settings>(s, '/v1/settings').catch(() => null)]);
      const list = remotes.items;
      return list.find(r => r.id === settings?.sync_remote_default || r.name === settings?.sync_remote_default) ?? list[0] ?? null;
    },
    [],
  );
}

const q = (remote: string, extra = '') => `remote=${encodeURIComponent(remote)}${extra}`;

export const listLoras = (s: Server, remote: string) => get<Items<CollectionLora>>(s, `/v1/collection/loras?${q(remote)}`).then(r => r.items);
export const getLora = (s: Server, remote: string, id: string) => get<CollectionLora>(s, `/v1/collection/loras/${id}?${q(remote)}`);
export const updateLora = (s: Server, remote: string, id: string, body: Partial<Pick<CollectionLora, 'name' | 'description' | 'usage' | 'trigger_words' | 'strength' | 'base_model'>>) =>
  call<CollectionLora>(s, 'PATCH', `/v1/collection/loras/${id}?${q(remote)}`, body);
export const deleteLora = (s: Server, remote: string, id: string) => del<void>(s, `/v1/collection/loras/${id}?${q(remote)}`);
export const addSamples = (s: Server, remote: string, id: string, ids: string[]) => post<CollectionLora>(s, `/v1/collection/loras/${id}/samples?${q(remote)}`, { ids });
export const removeSample = (s: Server, remote: string, id: string, sid: string) => del<CollectionLora>(s, `/v1/collection/loras/${id}/samples/${sid}?${q(remote)}`);
export const coverSample = (s: Server, remote: string, id: string, sid: string) => post<CollectionLora>(s, `/v1/collection/loras/${id}/samples/${sid}/cover?${q(remote)}`);

export interface RunSampleIn {
  key: string;
  prompt: string;
  negative?: string;
  seed?: number;
  width?: number;
  height?: number;
  settings?: Record<string, unknown>;
}

export interface CopyTask {
  id: string;
  remote: string;
  name: string;
  run?: string;
  key: string;
  state: 'copying' | 'done' | 'failed';
  phase: 'downloading' | 'uploading' | 'samples';
  bytes_done: number;
  bytes_total: number;
  samples_done: number;
  samples_total: number;
  percent: number;
  lora_id?: string;
  error?: string;
  started_at: string;
  updated_at: string;
}

export const addFromRun = (
  s: Server,
  body: { remote: string; run: string; key: string; name: string; description?: string; usage?: string; trigger_words?: string[]; strength?: number; base_model?: string; samples?: RunSampleIn[] },
) => post<CollectionLora>(s, '/v1/collection/loras', body);

export const startAddFromRun = (
  s: Server,
  body: { remote: string; run: string; key: string; name: string; description?: string; usage?: string; trigger_words?: string[]; strength?: number; base_model?: string; samples?: RunSampleIn[] },
) => post<CopyTask>(s, '/v1/collection/loras?async=1', body);

export const listCopyTasks = (s: Server, remote: string) => get<Items<CopyTask>>(s, `/v1/collection/copies?${q(remote)}`).then(r => r.items);

export interface GalleryItemPatch {
  prompt?: string;
  negative?: string;
  model?: string;
  seed?: number;
  clear_seed?: boolean;
  steps?: number;
  guidance?: number;
  clear_guidance?: boolean;
  width?: number;
  height?: number;
  loras?: UsedLora[];
  settings?: Record<string, unknown> | null;
}

export const listGallery = (s: Server, remote: string, lora?: string) =>
  get<Items<GalleryItem>>(s, `/v1/collection/gallery?${q(remote, lora ? `&lora=${encodeURIComponent(lora)}` : '')}`).then(r => r.items);
export const updateImage = (s: Server, remote: string, id: string, body: GalleryItemPatch) => call<GalleryItem>(s, 'PATCH', `/v1/collection/gallery/${id}?${q(remote)}`, body);
export const deleteImage = (s: Server, remote: string, id: string) => del<void>(s, `/v1/collection/gallery/${id}?${q(remote)}`);
export const addRunSamples = (s: Server, remote: string, run: string, samples: RunSampleIn[], lora?: string) =>
  post<Items<GalleryItem>>(s, `/v1/collection/gallery/from-run?${q(remote)}`, { run, samples, lora }).then(r => r.items);

/** Keeps one image in the gallery with how it was made; with lora, as its sample. */
export async function addImage(
  s: Server,
  remote: string,
  file: Blob,
  filename: string,
  meta: Partial<GalleryItem>,
  lora?: string,
  opts?: { dedupe?: boolean },
): Promise<GalleryItem> {
  const fd = new FormData();
  fd.append('file', file, filename);
  fd.append('meta', JSON.stringify(meta));
  const headers: Record<string, string> = s.token ? { Authorization: `Bearer ${s.token}` } : {};
  const extra = `${lora ? `&lora=${encodeURIComponent(lora)}` : ''}${opts?.dedupe ? '&dedupe=1' : ''}`;
  const res = await fetch(url(s, `/v1/collection/gallery?${q(remote, extra)}`), { method: 'POST', body: fd, headers, credentials: 'include' });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new ApiError(res.status, data?.error?.code ?? 'error', data?.error?.message ?? data?.error ?? `HTTP ${res.status}`);
  return data as GalleryItem;
}

export const listStacks = (s: Server, remote: string) => get<Items<Stack>>(s, `/v1/collection/stacks?${q(remote)}`).then(r => r.items);
export const saveStack = (s: Server, remote: string, body: { name: string; description: string; items: Stack['items'] }, id?: string) =>
  id ? call<Stack>(s, 'PUT', `/v1/collection/stacks/${id}?${q(remote)}`, body) : post<Stack>(s, `/v1/collection/stacks?${q(remote)}`, body);
export const deleteStack = (s: Server, remote: string, id: string) => del<void>(s, `/v1/collection/stacks/${id}?${q(remote)}`);

/** Where an <img> loads a collection file: its signed link, else through the studio. */
export function imgSrc(s: Server, remote: string, it: { key: string; url?: string }): string {
  return it.url || url(s, `/v1/collection/raw?${q(remote)}&key=${encodeURIComponent(it.key)}`);
}

/** Fast small JPEG thumbnail for grids/covers/filmstrips (direct signed thumb when stored, else lazily generated & cached by the studio). */
export function thumbSrc(s: Server, remote: string, it: { key: string; kind?: string; url?: string; thumb_key?: string; thumb_url?: string }): string {
  if (it.kind === 'video') return imgSrc(s, remote, it);
  if (it.thumb_url) return it.thumb_url;
  if (it.thumb_key) return url(s, `/v1/collection/raw?${q(remote)}&key=${encodeURIComponent(it.thumb_key)}`);
  return url(s, `/v1/collection/raw?${q(remote)}&key=${encodeURIComponent(it.key)}&thumb=1`);
}

/** CSS object-position for a gallery thumbnail: detected face focal point when known, else upper-frame portrait bias (no-op vertically on landscapes). */
export function focalPosition(it: { focal_x?: number; focal_y?: number }): string | undefined {
  if (it.focal_x != null && it.focal_y != null) return `${it.focal_x}% ${it.focal_y}%`;
  return undefined;
}

/** The name a collection LoRA is saved under on a GPU server (as the studio names it). */
export function loraFileName(name: string): string {
  const n = name.replace(/[^A-Za-z0-9._ -]+/g, '_').trim().replace(/\.safetensors$/i, '');
  return (n && n !== '.' && n !== '..' ? n : 'lora') + '.safetensors';
}

const CHUNK = 8 * 1024 * 1024;

/** Uploads a .safetensors LoRA from this computer into the collection, in chunks. */
export async function uploadLora(
  s: Server,
  remote: string,
  f: File,
  card: { name: string; description?: string; usage?: string; trigger_words?: string[]; strength?: number; base_model?: string; merged_from?: string[] },
  onProgress: (done: number) => void,
  signal?: AbortSignal,
): Promise<CollectionLora> {
  const u = await post<{ id: string; offset: number }>(s, '/v1/collection/uploads', { remote, name: f.name, size: f.size });
  try {
    let off = 0;
    while (off < f.size) {
      const end = Math.min(f.size, off + CHUNK);
      const base = off;
      const r = await putBytes<{ offset: number }>(s, `/v1/collection/uploads/${u.id}?offset=${off}`, f.slice(off, end), {}, n => onProgress(base + n), signal);
      off = r.offset;
      onProgress(off);
    }
    return await post<CollectionLora>(s, `/v1/collection/uploads/${u.id}/finish`, card);
  } catch (e) {
    del(s, `/v1/collection/uploads/${u.id}`).catch(() => undefined);
    throw e;
  }
}
