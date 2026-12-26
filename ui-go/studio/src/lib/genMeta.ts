// Reads embedded generation metadata (ComfyUI prompt/workflow, A1111/Forge
// parameters, SwarmUI sui_image_params) and dimensions from PNG, WebP and JPEG
// files directly in the browser before upload, so gallery uploads carry their
// prompt and generation parameters automatically.
//
// Untrusted bytes: every read is bounds-checked and nothing throws.

import type { UsedLora } from './collection';

export type GenMetaSource = 'comfyui' | 'a1111' | 'swarmui' | null;

export interface ParsedGenMeta {
  source: GenMetaSource;
  prompt: string;
  negative: string;
  model: string;
  seed?: number;
  steps?: number;
  guidance?: number;
  width?: number;
  height?: number;
  loras: UsedLora[];
  settings?: Record<string, unknown> | null;
}

const MAX_SETTINGS_BYTES = 200_000;

/** Reads generation metadata and dimensions from an image or video File. */
export async function readGenMeta(file: File): Promise<ParsedGenMeta> {
  const empty: ParsedGenMeta = { source: null, prompt: '', negative: '', model: '', loras: [] };
  if (file.type.startsWith('video/')) return empty;
  try {
    // Cap at 64 MB for in-browser metadata scanning (huge files still upload fine).
    if (file.size > 64 << 20) return empty;
    const buf = new Uint8Array(await file.arrayBuffer());
    const dims = readDimensions(buf);
    const chunks = await extractTextChunks(buf);

    let parsed: ParsedGenMeta | null = null;
    // 1. ComfyUI: "prompt" JSON graph (+ optional "workflow")
    if (chunks.prompt) {
      parsed = parseComfyUI(chunks.prompt, chunks.workflow);
    }
    // 2. SwarmUI: JSON in "parameters" containing sui_image_params
    if (!parsed && chunks.parameters) {
      const t = chunks.parameters.trim();
      if (t.startsWith('{')) {
        parsed = parseSwarmUI(t) ?? parseComfyUI(t, chunks.workflow);
      } else {
        parsed = parseA1111(t);
      }
    }
    // 3. Fallback: EXIF UserComment / ImageDescription / Comment
    if (!parsed && chunks.comment) {
      const t = chunks.comment.trim();
      if (t.startsWith('{')) {
        parsed = parseSwarmUI(t) ?? parseComfyUI(t, chunks.workflow);
      } else if (/Steps:\s*\d+/i.test(t)) {
        parsed = parseA1111(t);
      }
    }
    const out = parsed ?? empty;
    if (!out.width && dims.width) out.width = dims.width;
    if (!out.height && dims.height) out.height = dims.height;
    return out;
  } catch {
    return empty;
  }
}

// ---- Low-level container readers (PNG, WebP, JPEG, GIF) ----

const pngSig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const exifPrefix = [0x45, 0x78, 0x69, 0x66, 0x00, 0x00]; // "Exif\0\0"

function startsWith(b: Uint8Array, prefix: number[], off = 0): boolean {
  if (off + prefix.length > b.length) return false;
  for (let i = 0; i < prefix.length; i++) if (b[off + i] !== prefix[i]) return false;
  return true;
}

function u16be(b: Uint8Array, o: number): number {
  return (b[o] << 8) | b[o + 1];
}

function u32be(b: Uint8Array, o: number): number {
  return ((b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]) >>> 0;
}

function u32le(b: Uint8Array, o: number): number {
  return (b[o] | (b[o + 1] << 8) | (b[o + 2] << 16) | (b[o + 3] << 24)) >>> 0;
}

function ascii(b: Uint8Array, s: number, e: number): string {
  let out = '';
  for (let i = s; i < e && i < b.length; i++) out += String.fromCharCode(b[i]);
  return out;
}

const utf8Dec = new TextDecoder('utf-8', { fatal: false });
const latin1Dec = new TextDecoder('latin1');

function readDimensions(b: Uint8Array): { width?: number; height?: number } {
  if (startsWith(b, pngSig) && b.length >= 24 && ascii(b, 12, 16) === 'IHDR') {
    return { width: u32be(b, 16) & 0x7fffffff, height: u32be(b, 20) & 0x7fffffff };
  }
  if (b.length >= 12 && ascii(b, 0, 4) === 'RIFF' && ascii(b, 8, 4) === 'WEBP') {
    let p = 12;
    while (p + 8 <= b.length) {
      const id = ascii(b, p, p + 4);
      const len = u32le(b, p + 4);
      const d = p + 8;
      if (d + len > b.length) break;
      if (id === 'VP8X' && len >= 10) {
        return { width: (b[d + 4] | (b[d + 5] << 8) | (b[d + 6] << 16)) + 1, height: (b[d + 7] | (b[d + 8] << 8) | (b[d + 9] << 16)) + 1 };
      }
      if (id === 'VP8 ' && len >= 10 && b[d + 3] === 0x9d && b[d + 4] === 0x01 && b[d + 5] === 0x2a) {
        return { width: (b[d + 6] | (b[d + 7] << 8)) & 0x3fff, height: (b[d + 8] | (b[d + 9] << 8)) & 0x3fff };
      }
      if (id === 'VP8L' && len >= 5 && b[d] === 0x2f) {
        const v = u32le(b, d + 1);
        return { width: (v & 0x3fff) + 1, height: ((v >>> 14) & 0x3fff) + 1 };
      }
      p = d + len + (len & 1);
    }
  }
  if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) {
    let p = 2;
    while (p + 4 <= b.length) {
      while (p < b.length && b[p] === 0xff) p++;
      if (p >= b.length) break;
      const m = b[p++];
      if (m === 0xd9 || m === 0xda) break;
      if (m === 0x01 || (m >= 0xd0 && m <= 0xd8)) continue;
      if (p + 2 > b.length) break;
      const len = u16be(b, p);
      if (len < 2 || p + len > b.length) break;
      if (((m >= 0xc0 && m <= 0xc3) || (m >= 0xc5 && m <= 0xc7) || (m >= 0xc9 && m <= 0xcb) || (m >= 0xcd && m <= 0xcf)) && len >= 7) {
        return { height: u16be(b, p + 3), width: u16be(b, p + 5) };
      }
      p += len;
    }
  }
  if (b.length >= 10 && (ascii(b, 0, 6) === 'GIF87a' || ascii(b, 0, 6) === 'GIF89a')) {
    return { width: b[6] | (b[7] << 8), height: b[8] | (b[9] << 8) };
  }
  return {};
}

interface RawChunks {
  prompt?: string;
  workflow?: string;
  parameters?: string;
  comment?: string;
}

async function inflateZlib(data: Uint8Array): Promise<Uint8Array | null> {
  if (typeof DecompressionStream === 'undefined') return null;
  try {
    const ds = new DecompressionStream('deflate');
    const w = ds.writable.getWriter();
    w.write(data as unknown as BufferSource).catch(() => {});
    w.close().catch(() => {});
    const out = await new Response(ds.readable).arrayBuffer();
    return new Uint8Array(out);
  } catch {
    return null;
  }
}

async function extractTextChunks(b: Uint8Array): Promise<RawChunks> {
  const out: RawChunks = {};
  const put = (key: string, val: string) => {
    const k = key.toLowerCase().trim();
    const v = val.trim();
    if (!v) return;
    if (k === 'prompt' && !out.prompt) out.prompt = v;
    else if (k === 'workflow' && !out.workflow) out.workflow = v;
    else if (k === 'parameters' && !out.parameters) out.parameters = v;
    else if ((k === 'comment' || k === 'description' || k === 'usercomment') && !out.comment) out.comment = v;
  };

  if (startsWith(b, pngSig)) {
    let p = 8;
    while (p + 12 <= b.length) {
      const len = u32be(b, p);
      const type = ascii(b, p + 4, p + 8);
      const d = p + 8;
      if (d + len + 4 > b.length) break;
      const chunk = b.subarray(d, d + len);
      if (type === 'tEXt') {
        const nul = chunk.indexOf(0);
        if (nul > 0) {
          const k = latin1Dec.decode(chunk.subarray(0, nul));
          const textBytes = chunk.subarray(nul + 1);
          // ComfyUI writes UTF-8 in tEXt despite PNG's Latin-1 spec.
          put(k, utf8Dec.decode(textBytes));
        }
      } else if (type === 'iTXt') {
        const nul = chunk.indexOf(0);
        if (nul > 0 && nul + 3 < chunk.length) {
          const k = latin1Dec.decode(chunk.subarray(0, nul));
          const compFlag = chunk[nul + 1];
          // skip compression method (1 byte), language tag (NUL-term), translated keyword (NUL-term)
          let q = nul + 3;
          const langEnd = chunk.indexOf(0, q);
          if (langEnd >= 0) {
            const transEnd = chunk.indexOf(0, langEnd + 1);
            if (transEnd >= 0) {
              const payload = chunk.subarray(transEnd + 1);
              if (compFlag === 0) put(k, utf8Dec.decode(payload));
              else {
                const inf = await inflateZlib(payload);
                if (inf) put(k, utf8Dec.decode(inf));
              }
            }
          }
        }
      } else if (type === 'zTXt') {
        const nul = chunk.indexOf(0);
        if (nul > 0 && nul + 2 < chunk.length && chunk[nul + 1] === 0) {
          const k = latin1Dec.decode(chunk.subarray(0, nul));
          const inf = await inflateZlib(chunk.subarray(nul + 2));
          if (inf) put(k, utf8Dec.decode(inf));
        }
      } else if (type === 'eXIf') {
        readExifText(startsWith(chunk, exifPrefix) ? chunk.subarray(6) : chunk, out);
      }
      p = d + len + 4;
      if (type === 'IEND') break;
    }
    return out;
  }

  if (b.length >= 12 && ascii(b, 0, 4) === 'RIFF' && ascii(b, 8, 4) === 'WEBP') {
    let p = 12;
    while (p + 8 <= b.length) {
      const id = ascii(b, p, p + 4);
      const len = u32le(b, p + 4);
      const d = p + 8;
      if (d + len > b.length) break;
      if (id === 'EXIF') {
        const chunk = b.subarray(d, d + len);
        readExifText(startsWith(chunk, exifPrefix) ? chunk.subarray(6) : chunk, out);
      }
      p = d + len + (len & 1);
    }
    return out;
  }

  if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) {
    let p = 2;
    while (p + 4 <= b.length) {
      while (p < b.length && b[p] === 0xff) p++;
      if (p >= b.length) break;
      const m = b[p++];
      if (m === 0xd9 || m === 0xda) break;
      if (m === 0x01 || (m >= 0xd0 && m <= 0xd8)) continue;
      if (p + 2 > b.length) break;
      const len = u16be(b, p);
      if (len < 2 || p + len > b.length) break;
      const seg = b.subarray(p + 2, p + len);
      if (m === 0xe1 && startsWith(seg, exifPrefix)) {
        readExifText(seg.subarray(6), out);
      } else if (m === 0xfe) {
        // JPEG COM marker
        const text = utf8Dec.decode(seg).trim();
        if (text) put('comment', text);
      }
      p += len;
    }
  }

  return out;
}

/** Reads ImageDescription (0x010e), Make (0x010f) and Exif UserComment (0x9286) from TIFF bytes. */
function readExifText(t: Uint8Array, out: RawChunks) {
  if (t.length < 8) return;
  const le = t[0] === 0x49 && t[1] === 0x49;
  const be = t[0] === 0x4d && t[1] === 0x4d;
  if (!le && !be) return;
  const u16 = (o: number) => (le ? t[o] | (t[o + 1] << 8) : (t[o] << 8) | t[o + 1]);
  const u32 = (o: number) => (le ? u32le(t, o) : u32be(t, o));
  if (u16(2) !== 42) return;
  const ifd0 = u32(4);

  const readBytes = (typ: number, count: number, valOff: number): Uint8Array | null => {
    const unit = typ === 1 || typ === 2 || typ === 7 ? 1 : typ === 3 ? 2 : typ === 4 ? 4 : 0;
    if (!unit || count <= 0 || count > 2_000_000) return null;
    const total = count * unit;
    const off = total <= 4 ? valOff : u32(valOff);
    if (off < 0 || off + total > t.length) return null;
    return t.subarray(off, off + total);
  };

  const decodeUserComment = (raw: Uint8Array): string => {
    if (raw.length >= 8) {
      const head = ascii(raw, 0, 8);
      const body = raw.subarray(8);
      if (head.startsWith('ASCII')) return utf8Dec.decode(body).replace(/\0+$/, '');
      if (head.startsWith('UNICODE')) {
        // Detect UTF-16BE vs UTF-16LE by null-byte distribution on ASCII range
        let evenZero = 0,
          oddZero = 0;
        for (let i = 0; i + 1 < Math.min(body.length, 64); i += 2) {
          if (body[i] === 0) evenZero++;
          if (body[i + 1] === 0) oddZero++;
        }
        try {
          return new TextDecoder(evenZero > oddZero ? 'utf-16be' : 'utf-16le').decode(body).replace(/\0+$/, '');
        } catch {
          return utf8Dec.decode(body).replace(/\0+$/, '');
        }
      }
    }
    return utf8Dec.decode(raw).replace(/\0+$/, '');
  };

  const applyTag = (s: string) => {
    const clean = s.replace(/\0+$/, '').trim();
    if (!clean) return;
    if (/^prompt\s*:\s*\{/i.test(clean)) {
      if (!out.prompt) out.prompt = clean.replace(/^prompt\s*:\s*/i, '').trim();
    } else if (/^workflow\s*:\s*\{/i.test(clean)) {
      if (!out.workflow) out.workflow = clean.replace(/^workflow\s*:\s*/i, '').trim();
    } else if (/Steps:\s*\d+/i.test(clean) || clean.startsWith('{')) {
      if (!out.parameters) out.parameters = clean;
    } else if (!out.comment) {
      out.comment = clean;
    }
  };

  const walk = (off: number, depth: number) => {
    if (depth > 2 || off < 8 || off + 2 > t.length) return;
    const n = Math.min(u16(off), 256);
    for (let i = 0; i < n; i++) {
      const e = off + 2 + i * 12;
      if (e + 12 > t.length) break;
      const tag = u16(e);
      const typ = u16(e + 2);
      const count = u32(e + 4);
      if (tag === 0x8769 && typ === 4 && count === 1) {
        walk(u32(e + 8), depth + 1);
      } else if (tag === 0x010e || tag === 0x010f) {
        const raw = readBytes(typ, count, e + 8);
        if (raw) applyTag(utf8Dec.decode(raw));
      } else if (tag === 0x9286) {
        const raw = readBytes(typ, count, e + 8);
        if (raw) applyTag(decodeUserComment(raw));
      }
    }
  };
  walk(ifd0, 0);
}

// ---- ComfyUI prompt graph parser ----

interface ComfyNode {
  class_type?: string;
  inputs?: Record<string, unknown>;
}

function isLink(v: unknown): v is [string | number, number] {
  return Array.isArray(v) && v.length === 2 && (typeof v[0] === 'string' || typeof v[0] === 'number') && typeof v[1] === 'number';
}

function cleanName(p: string): string {
  const base = p.split(/[\\/]/).pop() ?? p;
  return base.replace(/\.(safetensors|ckpt|pt|pth|bin|gguf)$/i, '').trim();
}

function numOf(v: unknown): number | undefined {
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v);
    if (Number.isFinite(n)) return n;
  }
  return undefined;
}

function parseComfyUI(promptRaw: string, workflowRaw?: string): ParsedGenMeta | null {
  let obj: unknown;
  try {
    obj = JSON.parse(promptRaw);
  } catch {
    return null;
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return null;
  const graph = obj as Record<string, ComfyNode>;
  const entries = Object.entries(graph).filter(([, n]) => n && typeof n === 'object' && typeof n.class_type === 'string');
  if (!entries.length) return null;

  const node = (v: unknown): ComfyNode | null => (isLink(v) ? (graph[String(v[0])] ?? null) : null);

  const traceString = (v: unknown, depth = 0): string => {
    if (depth > 8) return '';
    if (typeof v === 'string') return v.trim();
    const n = node(v);
    if (!n?.inputs) return '';
    const ins = n.inputs;
    // Flux / SDXL / standard text encoders & string primitives
    const parts: string[] = [];
    for (const k of ['t5xxl', 'clip_l', 'text_g', 'text_l', 'text', 'prompt', 'string', 'value', 'positive', 'text_positive']) {
      if (k in ins) {
        const s = traceString(ins[k], depth + 1);
        if (s && !parts.includes(s)) parts.push(s);
      }
    }
    if (parts.length) return parts.join(', ');
    // Conditioning pass-throughs (FluxGuidance, ConditioningCombine, ControlNetApply, etc.)
    for (const k of ['conditioning', 'conditioning_1', 'conditioning_2', 'cond', 'input', 'a', 'b']) {
      if (k in ins) {
        const s = traceString(ins[k], depth + 1);
        if (s && !parts.includes(s)) parts.push(s);
      }
    }
    return parts.join(', ');
  };

  const traceNumber = (v: unknown, keys: string[], depth = 0): number | undefined => {
    if (depth > 6) return undefined;
    const direct = numOf(v);
    if (direct !== undefined) return direct;
    const n = node(v);
    if (!n?.inputs) return undefined;
    for (const k of keys) {
      if (k in n.inputs) {
        const found = traceNumber(n.inputs[k], keys, depth + 1);
        if (found !== undefined) return found;
      }
    }
    return undefined;
  };

  const traceGuidance = (v: unknown, depth = 0): number | undefined => {
    if (depth > 6) return undefined;
    const n = node(v);
    if (!n?.inputs) return undefined;
    const ct = (n.class_type ?? '').toLowerCase();
    if (ct.includes('guidance') || ct.includes('cliptextencodeflux')) {
      const g = numOf(n.inputs.guidance);
      if (g !== undefined) return g;
    }
    for (const k of ['conditioning', 'positive', 'cond', 'guider']) {
      if (k in n.inputs) {
        const g = traceGuidance(n.inputs[k], depth + 1);
        if (g !== undefined) return g;
      }
    }
    return undefined;
  };

  // Find the primary sampler node (prefer KSampler* / SamplerCustom* / Krea*)
  const samplers = entries.filter(([, n]) => {
    const ct = n.class_type!.toLowerCase();
    return ct.includes('ksampler') || ct.includes('samplercustom') || (ct.includes('sampler') && n.inputs && ('steps' in n.inputs || 'sigmas' in n.inputs || 'guider' in n.inputs));
  });
  const primary = samplers[0]?.[1] ?? null;

  let prompt = '';
  let negative = '';
  let seed: number | undefined;
  let steps: number | undefined;
  let guidance: number | undefined;
  let samplerName = '';
  let scheduler = '';
  let denoise: number | undefined;

  if (primary?.inputs) {
    const ins = primary.inputs;
    seed = traceNumber(ins.seed ?? ins.noise_seed ?? ins.noise, ['noise_seed', 'seed', 'value']);
    steps = traceNumber(ins.steps ?? ins.sigmas, ['steps', 'value']);
    guidance = numOf(ins.cfg);
    denoise = numOf(ins.denoise);
    if (typeof ins.sampler_name === 'string') samplerName = ins.sampler_name;
    else {
      const sn = node(ins.sampler);
      if (sn?.inputs && typeof sn.inputs.sampler_name === 'string') samplerName = sn.inputs.sampler_name;
    }
    if (typeof ins.scheduler === 'string') scheduler = ins.scheduler;
    else {
      const sc = node(ins.sigmas);
      if (sc?.inputs && typeof sc.inputs.scheduler === 'string') scheduler = sc.inputs.scheduler;
    }
    // Guider-based samplers (SamplerCustomAdvanced -> CFGGuider / BasicGuider)
    const guider = node(ins.guider);
    const condSource = guider?.inputs ?? ins;
    if (guider?.inputs && guidance === undefined) guidance = numOf(guider.inputs.cfg);
    if ('positive' in condSource) {
      prompt = traceString(condSource.positive);
      const fg = traceGuidance(condSource.positive);
      if (fg !== undefined) guidance = fg;
    } else if ('conditioning' in condSource) {
      prompt = traceString(condSource.conditioning);
      const fg = traceGuidance(condSource.conditioning);
      if (fg !== undefined) guidance = fg;
    }
    if ('negative' in condSource) {
      const negNode = node(condSource.negative);
      if (!negNode?.class_type?.toLowerCase().includes('zeroout')) {
        negative = traceString(condSource.negative);
      }
    }
  }

  // Fallbacks across the graph if sampler wasn't standard
  if (!prompt) {
    for (const [, n] of entries) {
      const ct = n.class_type!.toLowerCase();
      if (ct.includes('cliptextencode') && n.inputs) {
        const s = traceString(n.inputs.text ?? n.inputs.t5xxl ?? n.inputs.text_g ?? n.inputs.prompt);
        if (s) {
          prompt = s;
          break;
        }
      }
    }
  }
  if (guidance === undefined) {
    for (const [, n] of entries) {
      if (n.class_type!.toLowerCase().includes('fluxguidance') && n.inputs) {
        guidance = numOf(n.inputs.guidance);
        if (guidance !== undefined) break;
      }
    }
  }

  // Base model
  let model = '';
  for (const [, n] of entries) {
    const ct = n.class_type!.toLowerCase();
    if (!n.inputs) continue;
    if (ct.includes('checkpointloader') || ct.includes('unetloader') || ct.includes('diffusionmodel') || ct.includes('modelloader')) {
      for (const k of ['ckpt_name', 'unet_name', 'model_name', 'diffusion_model']) {
        if (typeof n.inputs[k] === 'string' && n.inputs[k]) {
          model = cleanName(n.inputs[k] as string);
          break;
        }
      }
      if (model) break;
    }
  }

  // LoRAs
  const loras: UsedLora[] = [];
  const seenLora = new Set<string>();
  const addLora = (rawName: unknown, rawStr: unknown) => {
    if (typeof rawName !== 'string' || !rawName.trim() || rawName.toLowerCase() === 'none') return;
    const name = cleanName(rawName);
    const strength = numOf(rawStr) ?? 1;
    const key = `${name.toLowerCase()}@${strength}`;
    if (seenLora.has(key)) return;
    seenLora.add(key);
    loras.push({ name, strength });
  };

  for (const [, n] of entries) {
    const ct = n.class_type!.toLowerCase();
    if (!n.inputs || !ct.includes('lora')) continue;
    const ins = n.inputs;
    if ('lora_name' in ins) {
      addLora(ins.lora_name, ins.strength_model ?? ins.strength ?? 1);
    }
    // rgthree Power Lora Loader: lora_1: { on: true, lora: "...", strength: 0.8 }
    for (const [k, v] of Object.entries(ins)) {
      if (k.startsWith('lora_') && v && typeof v === 'object' && !Array.isArray(v)) {
        const rec = v as Record<string, unknown>;
        if (rec.on !== false && rec.lora) addLora(rec.lora, rec.strength ?? rec.strengthTwo ?? 1);
      }
      // Stackers: lora_name_1 + strength_model_1 / model_weight_1
      const m = /^lora_name_(\d+)$/.exec(k);
      if (m && ins[`switch_${m[1]}`] !== 'Off') {
        addLora(v, ins[`strength_model_${m[1]}`] ?? ins[`model_weight_${m[1]}`] ?? ins[`lora_wt_${m[1]}`] ?? 1);
      }
    }
  }

  // Dimensions fallback from EmptyLatentImage / EmptySD3LatentImage
  let width: number | undefined;
  let height: number | undefined;
  for (const [, n] of entries) {
    const ct = n.class_type!.toLowerCase();
    if (ct.includes('emptylatent') || ct.includes('emptysd3latent') || ct.includes('latentimage')) {
      const w = numOf(n.inputs?.width);
      const h = numOf(n.inputs?.height);
      if (w && h) {
        width = Math.round(w);
        height = Math.round(h);
        break;
      }
    }
  }

  // Keep the full ComfyUI graph in settings (trimmed if huge)
  const settings: Record<string, unknown> = {
    source: 'comfyui',
    ...(samplerName ? { sampler: samplerName } : {}),
    ...(scheduler ? { scheduler } : {}),
    ...(denoise !== undefined ? { denoise } : {}),
    prompt: graph,
  };
  if (workflowRaw && workflowRaw.length < MAX_SETTINGS_BYTES) {
    try {
      const wf = JSON.parse(workflowRaw);
      if (JSON.stringify(settings).length + workflowRaw.length < MAX_SETTINGS_BYTES) {
        settings.workflow = wf;
      }
    } catch {
      /* ignore malformed workflow */
    }
  }
  const finalSettings = JSON.stringify(settings).length <= MAX_SETTINGS_BYTES ? settings : { source: 'comfyui', sampler: samplerName || undefined, scheduler: scheduler || undefined };

  return {
    source: 'comfyui',
    prompt,
    negative,
    model,
    seed: seed !== undefined ? Math.round(seed) : undefined,
    steps: steps !== undefined ? Math.round(steps) : undefined,
    guidance,
    width,
    height,
    loras,
    settings: finalSettings,
  };
}

// ---- SwarmUI parser ----

function parseSwarmUI(raw: string): ParsedGenMeta | null {
  let obj: Record<string, unknown>;
  try {
    obj = JSON.parse(raw);
  } catch {
    return null;
  }
  const p = obj?.sui_image_params as Record<string, unknown> | undefined;
  if (!p || typeof p !== 'object') return null;
  const loraNames = Array.isArray(p.loras) ? p.loras : [];
  const loraWeights = Array.isArray(p.loraweights) ? p.loraweights : [];
  const loras: UsedLora[] = loraNames
    .map((n, i) => (typeof n === 'string' && n.trim() ? { name: cleanName(n), strength: numOf(loraWeights[i]) ?? 1 } : null))
    .filter((x): x is UsedLora => !!x);
  return {
    source: 'swarmui',
    prompt: typeof p.prompt === 'string' ? p.prompt.trim() : '',
    negative: typeof p.negativeprompt === 'string' ? p.negativeprompt.trim() : '',
    model: typeof p.model === 'string' ? cleanName(p.model) : '',
    seed: numOf(p.seed),
    steps: numOf(p.steps),
    guidance: numOf(p.cfgscale),
    width: numOf(p.width),
    height: numOf(p.height),
    loras,
    settings: { source: 'swarmui', ...p },
  };
}

// ---- Automatic1111 / Forge / Civitai parameters parser ----

function parseA1111(raw: string): ParsedGenMeta | null {
  const lines = raw.replace(/\r\n/g, '\n').split('\n');
  const paramIdx = lines.findIndex(l => /^Steps:\s*\d+/i.test(l.trim()));
  if (paramIdx < 0) return null;

  const head = lines.slice(0, paramIdx).join('\n');
  const negMatch = /\nNegative prompt:\s*/i.exec(head);
  let prompt = (negMatch ? head.slice(0, negMatch.index) : head).trim();
  const negative = negMatch ? head.slice(negMatch.index + negMatch[0].length).trim() : '';

  // Inline <lora:name:strength> tags
  const loras: UsedLora[] = [];
  const seen = new Set<string>();
  const loraRe = /<lora:([^:>]+):([^>]+)>/gi;
  let m: RegExpExecArray | null;
  while ((m = loraRe.exec(prompt))) {
    const name = cleanName(m[1]);
    const strength = numOf(m[2].split(':')[0]) ?? 1;
    const key = `${name.toLowerCase()}@${strength}`;
    if (!seen.has(key)) {
      seen.add(key);
      loras.push({ name, strength });
    }
  }
  prompt = prompt.replace(loraRe, '').replace(/\s{2,}/g, ' ').trim();

  const paramLine = lines.slice(paramIdx).join(' ');
  const kv: Record<string, string> = {};
  // Split top-level "Key: Value" pairs (respecting quoted values like Lora hashes: "...")
  const pairRe = /([A-Za-z0-9 _/-]+):\s*("(?:[^"\\]|\\.)*"|[^,]+)/g;
  while ((m = pairRe.exec(paramLine))) {
    kv[m[1].trim().toLowerCase()] = m[2].trim().replace(/^"|"$/g, '');
  }

  let width: number | undefined;
  let height: number | undefined;
  const sizeM = /^(\d+)\s*x\s*(\d+)$/i.exec(kv.size ?? '');
  if (sizeM) {
    width = Number(sizeM[1]);
    height = Number(sizeM[2]);
  }

  return {
    source: 'a1111',
    prompt,
    negative,
    model: kv.model ? cleanName(kv.model) : '',
    seed: numOf(kv.seed),
    steps: numOf(kv.steps),
    guidance: numOf(kv['distilled cfg scale']) ?? numOf(kv['cfg scale']),
    width,
    height,
    loras,
    settings: { source: 'a1111', parameters: raw, ...kv },
  };
}
