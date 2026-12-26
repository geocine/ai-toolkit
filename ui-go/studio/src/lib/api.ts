// Client for one headless ai-toolkit server (/v1, docs/headless.md).
import type { ProviderKind } from './provisionTypes';

export interface Server {
  id: string;
  name: string;
  base: string; // "https://pod-8675.proxy.runpod.net", or "/aitk" through the dev proxy
  token: string;
  /** Set when the studio linked a GPU server it created (lib/machines.ts). */
  machine?: {
    id: string;
    control: string; // Server.id of the server that created it (holds the provider key)
    provider: ProviderKind;
    via: 'direct' | 'relay';
  };
}

export class ApiError extends Error {
  /** Seconds from Retry-After on a 429, when the browser lets us read it. */
  retryAfter: number | null = null;
  /** error.details from the body, when the server sent any. */
  details: unknown = undefined;
  constructor(public status: number, public code: string, message: string) {
    super(message);
  }
}

export const trimBase = (b: string) => b.replace(/\/+$/, '');

/** A run whose resumable state is kept on a remote (GET /v1/portable/jobs). */
export interface PortableJob {
  name: string;
  step: number;
  state: string;
  lease: { node_label: string; expires_at: string } | null;
  updated_at: string;
  datasets: string[];
  chosen?: { step: number | null; file: string; strength?: number; note?: string; at: number } | null;
  outcome?: Outcome | null;
  /** files the latest attempt started from (0: not recorded) */
  dataset_files?: number;
}
/** How a run turned out (PUT /v1/jobs/{id}/outcome). */
export interface Outcome { rating: 'great' | 'okay' | 'poor'; note?: string; at: number }
/** GET /v1/jobs/{id}/dataset-snapshot */
export interface DatasetSnapshot {
  recorded: boolean;
  datasets: { name: string; files: number; images: number; added: string[]; removed: string[]; changed: string[]; missing: boolean }[];
}
/** GET /v1/portable/jobs/{name}/files: a run's files on a remote, the finished LoRA first. */
export interface PortableFile { name: string; key: string; size: number; step: number | null; kind: 'lora' | 'checkpoint' | 'optimizer' | 'sample' | 'log' | 'config' | 'other'; /** an older checkpoint the remote keeps; continuing the run doesn't use it */ older?: boolean; /** full hash: a GPU server fetching it checks this (none on older checkpoints) */ sha256?: string }
export interface PortableFiles { name: string; step: number; state: string; files: PortableFile[]; links: boolean }
/** GET /v1/portable/jobs/{name}/files/link: a direct download from the bucket, for 15 minutes. */
export interface PortableFileLink { url: string; filename: string; size: number; expires_at: string }
/** DELETE /v1/portable/jobs/{name}: what was removed from the remote. */
export interface PortableDeleted { name: string; objects: number; bytes: number; datasets: string[] }

export function url(s: Server, path: string): string {
  return trimBase(s.base) + path;
}

function headers(s: Server, extra?: HeadersInit): Headers {
  const h = new Headers(extra);
  if (s.token) h.set('Authorization', `Bearer ${s.token}`);
  return h;
}

/** Fired when this studio's own server answers 401: its session ended (lib/auth.ts). */
export const SIGNED_OUT = 'aitk:signed-out';

async function fail(res: Response): Promise<never> {
  if (res.status === 401 && res.url.startsWith(window.location.origin + '/')) window.dispatchEvent(new Event(SIGNED_OUT));
  let code = 'http_' + res.status;
  let message = res.statusText || `HTTP ${res.status}`;
  let details: unknown;
  try {
    const body = await res.json();
    if (body?.error?.code) code = body.error.code;
    details = body?.error?.details;
    if (body?.error?.message) message = body.error.message;
    else if (typeof body?.error === 'string') message = body.error;
  } catch {
    /* not JSON */
  }
  const err = new ApiError(res.status, code, message);
  err.details = details;
  const after = Number(res.headers.get('Retry-After'));
  if (after > 0) err.retryAfter = after;
  throw err;
}

/** signal aborts the request, e.g. AbortSignal.timeout for a poll that must not hang. */
export async function call<T>(s: Server, method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url(s, path), {
      method,
      headers: headers(s, body === undefined ? undefined : { 'Content-Type': 'application/json' }),
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (e) {
    if (signal?.aborted) throw new ApiError(0, 'network', `${s.base} did not answer in time.`);
    throw new ApiError(0, 'network', `cannot reach ${s.base} (${e instanceof Error ? e.message : e}). ` +
      'Check the URL, and that the server allows this origin (AITK_CORS_ORIGINS).');
  }
  if (!res.ok) return fail(res);
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

export const get = <T,>(s: Server, path: string, signal?: AbortSignal) => call<T>(s, 'GET', path, undefined, signal);
export const post = <T,>(s: Server, path: string, body?: unknown) => call<T>(s, 'POST', path, body ?? {});
export const del = <T,>(s: Server, path: string) => call<T>(s, 'DELETE', path);

/** Multipart upload with progress (fetch has no upload progress). */
export function upload<T>(s: Server, path: string, files: File[], onProgress: (done: number, total: number) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    for (const f of files) form.append('files[]', f, f.name);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url(s, path));
    if (s.token) xhr.setRequestHeader('Authorization', `Bearer ${s.token}`);
    xhr.upload.onprogress = e => e.lengthComputable && onProgress(e.loaded, e.total);
    xhr.onerror = () => reject(new ApiError(0, 'network', 'upload failed: network error'));
    xhr.onload = () => {
      let body: any = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* empty */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as T);
      else reject(new ApiError(xhr.status, body?.error?.code ?? 'http_' + xhr.status, body?.error?.message ?? xhr.statusText));
    };
    xhr.send(form);
  });
}

export interface SignedLink { url: string; path: string; expires_at: string }

/**
 * Downloads through a signed link (POST /v1/links): the browser fetches the
 * file itself and streams it to disk, so multi-GB checkpoints and bundles
 * never sit in memory. `path` is a server path with its query, e.g.
 * /v1/files/content?root=training&path=...&download=1.
 */
export async function signedDownload(s: Server, path: string): Promise<void> {
  const link = await post<SignedLink>(s, '/v1/links', { path });
  const a = document.createElement('a');
  // base + the relative path works through the dev proxy and behind path prefixes
  a.href = url(s, link.path);
  a.rel = 'noopener';
  a.download = '';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

/** A checkpoint (or any file in the training folder) as an attachment. */
export const trainingFilePath = (rel: string) => `/v1/files/content?root=training&path=${encodeURIComponent(rel)}&download=1`;

/** PUT of raw bytes with upload progress, for chunked uploads. */
export function putBytes<T>(
  s: Server,
  path: string,
  body: Blob,
  headers: Record<string, string>,
  onProgress: (loaded: number) => void,
  signal?: AbortSignal,
): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('PUT', url(s, path));
    if (s.token) xhr.setRequestHeader('Authorization', `Bearer ${s.token}`);
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    for (const [k, v] of Object.entries(headers)) xhr.setRequestHeader(k, v);
    xhr.upload.onprogress = e => onProgress(e.loaded);
    const onAbort = () => xhr.abort();
    signal?.addEventListener('abort', onAbort);
    const done = () => signal?.removeEventListener('abort', onAbort);
    xhr.onabort = () => {
      done();
      reject(new DOMException('aborted', 'AbortError'));
    };
    xhr.onerror = () => {
      done();
      reject(new ApiError(0, 'network', 'upload interrupted: network error'));
    };
    xhr.onload = () => {
      done();
      let b: any = null;
      try {
        b = JSON.parse(xhr.responseText);
      } catch {
        /* empty */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(b as T);
      else reject(new ApiError(xhr.status, b?.error?.code ?? 'http_' + xhr.status, b?.error?.message ?? xhr.statusText));
    };
    xhr.send(body);
  });
}

/** Public media URL (the server serves /v1/media/img without a token, for <img>). */
export function mediaUrl(s: Server, absPath: string, thumb = false, ver?: string | number): string {
  const idx = Math.max(absPath.lastIndexOf('/'), absPath.lastIndexOf('\\'));
  const folder = idx === 0 ? absPath[0] : absPath.slice(0, idx);
  const name = absPath.slice(idx + 1);
  const qs: string[] = [];
  if (thumb) qs.push('thumb=1');
  if (ver !== undefined && ver !== '') qs.push(`v=${encodeURIComponent(String(ver))}`);
  return url(s, `/v1/media/img/${encodeURIComponent(folder)}/${encodeURIComponent(name)}`) + (qs.length ? `?${qs.join('&')}` : '');
}

export interface AitkEvent {
  id: number;
  type: string;
  job_id: string | null;
  at: string;
  data: any;
}

/**
 * Follows /v1/events/stream. EventSource cannot send Authorization, so this
 * reads the stream with fetch and reconnects with Last-Event-ID.
 * Returns a stop function.
 */
export function streamEvents(s: Server, query: string, onEvent: (e: AitkEvent) => void, onState?: (live: boolean) => void): () => void {
  const ctl = new AbortController();
  let last = 0;
  let afterNow = true;
  let stopped = false;
  const run = async () => {
    while (!stopped) {
      try {
        // the first connect skips history (after=now); reconnects resume from
        // the last event seen
        const h = headers(s, last ? { 'Last-Event-ID': String(last) } : undefined);
        const from = last || !afterNow ? '' : '&after=now';
        const res = await fetch(url(s, `/v1/events/stream?${query}${from}`), { headers: h, signal: ctl.signal });
        if (res.status === 400 && from) {
          afterNow = false; // older server: no after=now, take the replay
          continue;
        }
        if (!res.ok || !res.body) throw new Error(`stream ${res.status}`);
        onState?.(true);
        const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
        let buf = '';
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += value;
          let i: number;
          while ((i = buf.indexOf('\n\n')) >= 0) {
            const frame = buf.slice(0, i);
            buf = buf.slice(i + 2);
            const data = frame.split('\n').filter(l => l.startsWith('data:')).map(l => l.slice(5).trim()).join('\n');
            if (!data) continue;
            try {
              const e = JSON.parse(data) as AitkEvent;
              if (e.id) last = e.id;
              onEvent(e);
            } catch {
              /* partial or non-JSON frame */
            }
          }
        }
      } catch {
        if (stopped) return;
      }
      onState?.(false);
      if (!stopped) await new Promise(r => setTimeout(r, 2000));
    }
  };
  run();
  return () => {
    stopped = true;
    ctl.abort();
  };
}

// ---- types (docs/headless.md) ----

export type JobState = 'draft' | 'queued' | 'starting' | 'running' | 'stopping' | 'stopped' | 'completed' | 'failed' | 'interrupted';
export interface JobConfig {
  job: string;
  config: { name: string; process: Record<string, any>[] };
  meta?: Record<string, any>;
}
export interface Checkpoint { name: string; path: string; step: number | null; size: number; modified: string; sha256?: string }
export interface Sample { name: string; path: string; step: number | null; index: number | null; modified: string }
export interface Attempt { n: number; started_at: string; ended_at: string | null; end_state: string | null; start_step: number; end_step: number | null; auto: boolean }
export interface Job {
  id: string; name: string; type: string; gpu_ids: string; state: JobState; status: string; info: string;
  step: number; total_steps: number | null; speed: string; queue_position?: number; created_at: string; updated_at: string;
  config: JobConfig; policy: { auto_resume: boolean; sync_remote: string | null; auto_upload_remote: string | null; keep_checkpoints?: number | null };
  attempts: number; last_attempt: Attempt | null; latest_checkpoint: Checkpoint | null;
  chosen?: { step: number | null; file: string; strength?: number; note?: string; at: number } | null;
  outcome?: Outcome | null;
}
export interface Dataset { name: string; path: string; images: number; captions: number; size: number; modified: string }
export interface DatasetItem { file: string; caption: string | null; size: number; width?: number; height?: number }
export interface DatasetDetail extends Dataset { items: DatasetItem[]; next_cursor: string | null; caption_job: Job | null; photo_job?: Job | null; remote_task?: unknown }
export interface CaptionOption { value: unknown; label: string }
export type CaptionFlag = 'missing' | 'no_trigger' | 'trigger_case' | 'truncated' | 'hedging' | 'preamble' | 'duplicate';
export interface CaptionCheck { items: { file: string; caption: string | null; flags: CaptionFlag[] }[]; total: number; flagged: number; counts: Partial<Record<CaptionFlag, number>>; trigger: string }
export interface Preflight { ok: boolean; checks: { level: 'block' | 'warn' | 'info'; message: string; fix?: string }[] }
export interface CaptionFix { changes: { file: string; before: string | null; after: string }[]; applied: boolean }
export interface Captioner {
  name: string; label: string; group: string; defaults: Record<string, unknown>;
  model_options: CaptionOption[]; caption_prompts: Record<string, string>; additional_sections: string[];
}
export interface CaptionCatalog { captioners: Captioner[]; default_config: JobConfig; options: Record<string, CaptionOption[]> }
export interface Remote { id: string; name: string; kind: 's3' | 'hf' | 'fs'; config: Record<string, any>; /** set by the server's environment: every start writes it again */ from_env?: boolean }
export interface Upload { id: string; remote_id: string; job_id: string | null; path: string; url: string | null; state: 'queued' | 'running' | 'done' | 'failed'; bytes: number; bytes_done: number; error: string | null }
export interface SyncStatus { remote: string | null; last_sync_at: string | null; last_error: string | null; step?: number | null; lease: { node_label: string; expires_at: string } | null }
export interface Settings { training_folder: string; datasets_folder: string; sync_remote_default?: string | null }
/** mode is 'studio-api' on the studio API, which creates GPU servers but never trains; 'worker' on a GPU server reached through its tunnel; older servers omit it. */
export interface Health { ok: boolean; version: string; upstream_version: string; started_at: string; mode?: 'server' | 'studio' | 'worker' | 'studio-api' }
export interface SystemInfo { gpus: { index: number; name: string; memory?: { total: number; used: number } }[]; toolkit_root: string }
export interface LossSeries { keys: string[]; key: string; points: { step: number; value: number }[] }
export interface Items<T> { items: T[] }

// run bundles (docs/headless.md, Run bundles; docs/bundle-format.md)
export type TaskState = 'queued' | 'running' | 'done' | 'failed';
export type TaskPhase = '' | 'downloading' | 'reading' | 'restoring' | 'building' | 'uploading';
export interface BundleTask {
  id: string; kind: 'import' | 'push'; state: TaskState; phase: TaskPhase; bytes: number; bytes_done: number;
  job_id: string | null; job_name: string | null; dataset: string | null; source: string; ref: string | null;
  remote: string | null; key: string | null; url: string | null; upload_id: string | null;
  skipped: string[] | null; warnings: string[] | null; error: { code: string; message: string } | null;
  created_at: string; updated_at: string;
}
export interface BundleUpload { id: string; filename: string; size: number; received: number; complete: boolean; chunk_size: number; created_at: string; updated_at: string; expires_at: string }
export interface BundleSummary {
  format: number; name: string; step: number; total_steps: number | null; size: number; sha256?: string; created_at: string;
  images: number; datasets: string[] | null; base_model?: string; arch?: string; checkpoints: string[] | null; optimizer: boolean; server_version: string;
}
export interface LibraryBundle { id: string; key: string; size: number; modified: string; summary: BundleSummary | null }
