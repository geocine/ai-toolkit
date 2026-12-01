// Copies a LoRA from one GPU server to another, server to server: the target
// pulls it (POST /v1/files/fetch) from a short-lived signed link on the
// source. Tried in order of cost:
//   1. the source's own address (a machine's base_url, or the server's base):
//      bytes go straight from A to B;
//   2. the link as minted, through the studio's relay: for a source behind a
//      tunnel, or one B cannot reach directly.
// The target checks the sha256 before using the file and reuses a copy it
// already holds, so asking twice costs nothing.
import { get, post, trimBase, type Items, type Server } from './api';
import type { Machine } from './provisionTypes';

export interface Lora {
  name: string;
  root: 'training' | 'models';
  path: string;
  abs_path: string;
  run: string;
  size: number;
  modified: string;
  sha256?: string;
}

export interface FetchTask {
  id: string;
  state: 'running' | 'done' | 'failed';
  path: string;
  abs_path: string;
  sha256: string;
  bytes: number;
  total: number;
  reused: boolean;
  error: string;
}

/** Where other servers reach `s` directly, or null when only the relay does (a tunnel). */
export async function directBase(s: Server, servers: Server[]): Promise<string | null> {
  if (!s.machine) return /^https?:\/\//.test(s.base) ? trimBase(s.base) : null;
  if (s.machine.via === 'direct') return trimBase(s.base);
  const owner = servers.find(x => x.id === s.machine!.control);
  if (!owner) return null;
  const m = await get<Items<Machine>>(owner, '/v1/machines')
    .then(r => r.items.find(x => x.id === s.machine!.id))
    .catch(() => undefined);
  return m && !m.tunnel && m.base_url ? trimBase(m.base_url) : null;
}

export async function copyLora(src: Server, lora: Lora, dst: Server, servers: Server[], onProgress: (t: FetchTask) => void, signal?: AbortSignal): Promise<FetchTask> {
  const sha = lora.sha256 ?? (await get<{ sha256: string }>(src, `/v1/files/hash?root=${lora.root}&path=${encodeURIComponent(lora.path)}`)).sha256;
  // 15 minutes: enough to start; a resumed download asks for a new link
  const link = await post<{ url: string; path: string }>(src, '/v1/links', { path: `/v1/files/content?root=${lora.root}&path=${encodeURIComponent(lora.path)}`, ttl_s: 900 });
  const urls: string[] = [];
  const direct = await directBase(src, servers);
  if (direct) urls.push(direct + link.path);
  if (/^https?:\/\//.test(link.url) && !urls.includes(link.url)) urls.push(link.url);
  if (!urls.length) throw new Error(`${src.name} has no address another server can download from.`);
  let last: FetchTask | null = null;
  for (const u of urls) {
    let t = await post<FetchTask>(dst, '/v1/files/fetch', { url: u, path: `loras/${lora.name}`, sha256: sha, size: lora.size });
    onProgress(t);
    while (t.state === 'running') {
      if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
      await new Promise(r => setTimeout(r, 800));
      t = await get<FetchTask>(dst, `/v1/files/fetches/${t.id}`);
      onProgress(t);
    }
    if (t.state === 'done') return t;
    last = t;
  }
  throw new Error(last?.error || 'the copy failed');
}
