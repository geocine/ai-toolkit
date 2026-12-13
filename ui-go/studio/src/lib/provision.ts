// GPU servers on RunPod, Vast.ai and QuickPod, created through the server that
// holds your provider keys:
// any aitk server the studio knows (/v1/providers, /v1/machines; docs/headless.md).
// The studio never calls a provider itself, and provider keys are sent to the
// server that holds them once and never kept in the browser.
import { call, del, get, post, type Items, type Server } from './api';
import type {
  AdoptRequest,
  GpuRecommendation,
  LaunchProfile,
  LaunchRequest,
  Machine,
  MachineLink,
  MachineLogs,
  KeptLog,
  MachinePatch,
  Offer,
  OfferQuery,
  Provider,
  ProviderInstance,
  ProviderKind,
  ProviderTemplate,
  ProviderTest,
  ProviderUpdate,
  RecommendQuery,
} from './provisionTypes';

const k = (kind: ProviderKind) => encodeURIComponent(kind);
const m = (id: string) => encodeURIComponent(id);

/**
 * Query string from any flat object: every defined key becomes a param and
 * booleans travel as 1. Empty strings and false are left out, so new
 * OfferQuery keys need no change here.
 */
export function query(q: object): string {
  const p = new URLSearchParams();
  for (const [key, v] of Object.entries(q)) {
    if (v === undefined || v === null || v === '' || v === false) continue;
    p.set(key, v === true ? '1' : String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : '';
}

export const providers = async (s: Server) => (await get<Items<Provider>>(s, '/v1/providers')).items;
export const updateProvider = (s: Server, kind: ProviderKind, u: ProviderUpdate) => call<Provider>(s, 'PUT', `/v1/providers/${k(kind)}`, u);
/** Verifies the key at the provider first; a bad key is a provider_auth error and nothing is stored. */
export const setKey = (s: Server, kind: ProviderKind, apiKey: string) => updateProvider(s, kind, { api_key: apiKey });
/** Removes the stored key; a key from the server's environment still applies. */
export const removeKey = (s: Server, kind: ProviderKind) => del<void>(s, `/v1/providers/${k(kind)}`);
/** The stored key itself, to copy to another setup (POST: only this origin's signed-in page). */
export const revealKey = (s: Server, kind: ProviderKind) => post<{ api_key: string; source: 'api' | 'env' }>(s, `/v1/providers/${k(kind)}/key/reveal`);
// launch profiles: saved launch settings (internal/provision/profiles.go)
export type ProfileInput = Omit<LaunchProfile, 'id' | 'env' | 'warnings' | 'default' | 'created_at' | 'updated_at'> & {
  env: { name: string; value?: string; secret?: boolean }[];
};
export const launchProfiles = (s: Server) => get<{ items: LaunchProfile[]; default_id: string | null }>(s, '/v1/launch-profiles');
export const createProfile = (s: Server, p: ProfileInput) => post<LaunchProfile>(s, '/v1/launch-profiles', p);
export const updateProfile = (s: Server, id: string, p: ProfileInput) => call<LaunchProfile>(s, 'PUT', `/v1/launch-profiles/${encodeURIComponent(id)}`, p);
export const deleteProfile = (s: Server, id: string) => del<void>(s, `/v1/launch-profiles/${encodeURIComponent(id)}`);
export const setDefaultProfile = (s: Server, id: string | null) => call<{ items: LaunchProfile[]; default_id: string | null }>(s, 'PUT', '/v1/launch-profiles/default', { id });
export const revealProfile = (s: Server, id: string) => post<{ env: Record<string, string> }>(s, `/v1/launch-profiles/${encodeURIComponent(id)}/reveal`);
export const testKey = (s: Server, kind: ProviderKind) => post<ProviderTest>(s, `/v1/providers/${k(kind)}/test`);
/** Cheapest first. */
export const offers = async (s: Server, kind: ProviderKind, q: OfferQuery = {}) =>
  (await get<Items<Offer>>(s, `/v1/providers/${k(kind)}/offers${query(q)}`)).items;
/**
 * The default GPU pick on one provider: best value and best speed in the
 * smallest VRAM tier the model fits (internal/gpupick). It only suggests;
 * picks are null when nothing qualifies, and message then says why.
 */
export const recommend = (s: Server, kind: ProviderKind, q: RecommendQuery = {}) => get<GpuRecommendation>(s, `/v1/providers/${k(kind)}/recommend${query(q)}`);
/** recommend across every provider with a key, or the ones listed; notes say which could not be searched. */
export const recommendAll = (s: Server, q: RecommendQuery & { providers?: ProviderKind[] } = {}) => {
  const { providers: only, ...rest } = q;
  return get<GpuRecommendation>(s, `/v1/hosts/recommend${query({ providers: only?.join(','), ...rest })}`);
};
export const templates = async (s: Server, kind: ProviderKind) => (await get<Items<ProviderTemplate>>(s, `/v1/providers/${k(kind)}/templates`)).items;
/**
 * Every aitk-labelled server on the provider account, newest first, also the
 * ones no server tracks any more (machine_id null). One provider call.
 */
export const instances = async (s: Server, kind: ProviderKind) => (await get<Items<ProviderInstance>>(s, `/v1/providers/${k(kind)}/instances`)).items;
/** Tracks an untracked instance on s. token is needed unless token_known (always on QuickPod). */
export const adopt = (s: Server, kind: ProviderKind, req: AdoptRequest) => post<Machine>(s, `/v1/providers/${k(kind)}/adopt`, req);

/** Newest first; active=true leaves out ended machines. */
export const machines = async (s: Server, active = false, signal?: AbortSignal) =>
  (await get<Items<Machine>>(s, `/v1/machines${active ? '?active=1' : ''}`, signal)).items;
/** 201 with a new machine, 200 with the existing one for a repeated request_id. */
export const launch = (s: Server, req: LaunchRequest) => post<Machine>(s, '/v1/machines', req);
export const getMachine = (s: Server, id: string, refresh = false) => get<Machine>(s, `/v1/machines/${m(id)}${refresh ? '?refresh=1' : ''}`);
/** Rename, or paste the template's token (re-probes at once). */
export const patchMachine = (s: Server, id: string, p: MachinePatch) => call<Machine>(s, 'PATCH', `/v1/machines/${m(id)}`, p);
export const stop = (s: Server, id: string) => post<Machine>(s, `/v1/machines/${m(id)}/stop`);
export const start = (s: Server, id: string) => post<Machine>(s, `/v1/machines/${m(id)}/start`);
/** Irreversible. confirmSelf is needed when the machine is the server answering. */
export const terminate = (s: Server, id: string, confirmSelf = false) =>
  post<Machine>(s, `/v1/machines/${m(id)}/terminate`, confirmSelf ? { confirm_self: true } : {});
/** Drops the row. Refused while the machine may still bill, unless force. */
export const forget = (s: Server, id: string, force = false) => del<void>(s, `/v1/machines/${m(id)}${force ? '?force=1' : ''}`);
/** The machine's URL and token; only for a ready machine that is not open. */
export const link = (s: Server, id: string) => post<MachineLink>(s, `/v1/machines/${m(id)}/link`);
export const logs = (s: Server, id: string, tail = 200) => get<MachineLogs>(s, `/v1/machines/${m(id)}/logs?tail=${tail}`);
/** The logs this studio copied from the machine while it ran: its own ("server") and each run's. */
export const keptLogs = (s: Server, id: string) => get<{ items: KeptLog[] }>(s, `/v1/machines/${m(id)}/kept-logs`);
/** A window of one kept log by byte offset (negative: from the end). */
export const keptLog = (s: Server, id: string, log: string, offset = -262144) =>
  get<{ offset: number; next_offset: number; size: number; text: string }>(s, `/v1/machines/${m(id)}/kept-logs/${encodeURIComponent(log)}?offset=${offset}&limit=1048576`);
