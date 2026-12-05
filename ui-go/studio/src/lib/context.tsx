// Servers the studio knows, which of them train (the GPU servers), the
// studio's own server, and the user's presets. There is no global "active"
// server: Runs lists every GPU server's runs, and a page that works on one
// GPU server picks it itself (usePick), remembered per page.
import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { get, type Health, type Items, type Server } from './api';
import type { Machine } from './provisionTypes';
import { isHome } from './auth';
import { syncPresets, type Local } from './presetSync';
import { builtInPresets, type Preset } from './presets';
import { useStored } from './store';

interface Studio {
  servers: Server[];
  setServers: (s: Server[] | ((p: Server[]) => Server[])) => void;
  /** The server that serves this studio (or, from the dev server, the first one added): datasets, presets, notifications, renting. */
  home: Server | null;
  /** The servers that train: every GPU server the studio rented, and every added server that is not the studio API. */
  gpuServers: Server[];
  /** False until every added (not rented) server has answered once, so a page does not show "none" before it knows. */
  fleetReady: boolean;
  /** The last health check of an added server; 'down' when it did not answer. */
  health: Record<string, Health | 'down'>;
  /** Each page's chosen server, by page. */
  picks: Record<string, string>;
  setPick: (scope: string, id: string) => void;
  /** The server chosen in the sidebar before pages had their own choice: every page's first choice. */
  lastActive: string;
  presets: Preset[];
  imported: Preset[];
  /** Adds an imported or copied preset. */
  addPreset: (p: Preset) => void;
  /** Stores an edited preset: a built-in one as an override of the shipped version. */
  savePreset: (p: Preset) => void;
  /** Drops the override of a built-in preset. */
  resetPreset: (id: string) => void;
  /** Deletes an imported preset (here and, at the next sync, on the servers). */
  deletePreset: (id: string) => void;
}

const Ctx = createContext<Studio | null>(null);

export function StudioProvider({ children }: { children: ReactNode }) {
  const [servers, setServers] = useStored<Server[]>('aitk.studio.servers', []);
  const [picks, setPicks] = useStored<Record<string, string>>('aitk.studio.picks', {});
  // the old global choice, kept as every page's starting choice
  const [legacy] = useStored<string>('aitk.studio.active', '');
  const [health, setHealth] = useState<Record<string, Health | 'down'>>({});

  // added servers (a rented one always trains): what each is, every 30 s
  const added = servers.filter(s => !s.machine);
  const addedKey = added.map(s => `${s.id} ${s.base} ${s.token}`).join('|');
  useEffect(() => {
    let cancelled = false;
    const run = () =>
      added.forEach(s =>
        get<Health>(s, '/v1/health', AbortSignal.timeout(10000)).then(
          h => !cancelled && setHealth(m => ({ ...m, [s.id]: h })),
          () => !cancelled && setHealth(m => ({ ...m, [s.id]: m[s.id] && m[s.id] !== 'down' ? m[s.id] : 'down' })),
        ),
      );
    run();
    const every = setInterval(run, 30_000);
    return () => {
      cancelled = true;
      clearInterval(every);
    };
  }, [addedKey]); // eslint-disable-line react-hooks/exhaustive-deps
  // a rented GPU server that is gone (terminated, or no longer listed by the
  // server that created it) leaves every page: it never answers again. Only
  // when its owner answered, so a server that is down is never taken for gone.
  const linkedKey = servers.map(s => (s.machine ? `${s.id} ${s.machine.id} ${s.machine.control}` : '')).join('|');
  useEffect(() => {
    let cancelled = false;
    const run = () => {
      const owners = new Set(servers.flatMap(s => (s.machine ? [s.machine.control] : [])));
      owners.forEach(id => {
        const owner = servers.find(s => s.id === id);
        if (!owner) return;
        get<Items<Machine>>(owner, '/v1/machines', AbortSignal.timeout(15000)).then(
          l => {
            if (cancelled) return;
            const alive = new Set(l.items.filter(m => m.status !== 'terminated').map(m => m.id));
            setServers(list => {
              const next = list.filter(s => !s.machine || s.machine.control !== id || alive.has(s.machine.id));
              return next.length === list.length ? list : next;
            });
          },
          () => {},
        );
      });
    };
    run();
    const every = setInterval(run, 60_000);
    return () => {
      cancelled = true;
      clearInterval(every);
    };
  }, [linkedKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const [imported, setImported] = useStored<Preset[]>('aitk.studio.presets', []);
  const [edits, setEdits] = useStored<Record<string, Preset>>('aitk.studio.presetEdits', {});
  const [deleted, setDeleted] = useStored<Record<string, number>>('aitk.studio.presetDeleted', {});
  const [resets, setResets] = useStored<Record<string, number>>('aitk.studio.presetResets', {});

  // presets follow the studio's own server both ways (lib/presetSync.ts)
  const local = useRef<Local>({ imported, edits, deleted, resets });
  local.current = { imported, edits, deleted, resets };
  const activeServer = homeOf(servers);
  useEffect(() => {
    if (!activeServer) return;
    let cancelled = false;
    const run = async () => {
      const c = await syncPresets(activeServer, local.current);
      if (cancelled) return;
      if (c.imported) setImported(c.imported);
      if (c.edits) setEdits(c.edits);
      if (c.deleted) setDeleted(c.deleted);
      if (c.resets) setResets(c.resets);
    };
    // soon after a change here; every 30 s and on coming back to the tab for
    // what agents changed on the server
    const t = setTimeout(run, 800);
    const every = setInterval(() => document.visibilityState === 'visible' && run(), 30_000);
    const onVisible = () => document.visibilityState === 'visible' && run();
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      cancelled = true;
      clearTimeout(t);
      clearInterval(every);
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, [activeServer?.id, activeServer?.base, activeServer?.token, imported, edits, deleted, resets]); // eslint-disable-line react-hooks/exhaustive-deps

  const value = useMemo<Studio>(() => {
    const home = homeOf(servers);
    const gpuServers = servers.filter(s => {
      if (s.machine) return true;
      const h = health[s.id];
      return !!h && (h === 'down' || h.mode !== 'studio-api');
    });
    const fleetReady = servers.every(s => s.machine || health[s.id]);
    const setPick = (scope: string, id: string) => setPicks(p => ({ ...p, [scope]: id }));
    // an edited built-in shows the notes it ships with, then the ones its edits got
    const presets = [
      ...builtInPresets.map(b => {
        const e = edits[b.id];
        return e ? { ...e, notes: [...b.notes, ...e.notes.filter(n => !b.notes.some(s => s.title === n.title))] } : b;
      }),
      ...imported,
    ];
    const savePreset = (p: Preset) => {
      const at = { ...p, updatedAt: Date.now() };
      if (p.builtIn) setEdits(e => ({ ...e, [p.id]: { ...at, edited: true } }));
      else setImported(list => list.map(x => (x.id === p.id ? at : x)));
    };
    const addPreset = (p: Preset) => setImported(list => [...list, { ...p, updatedAt: Date.now() }]);
    const resetPreset = (id: string) => {
      setEdits(e => {
        const { [id]: _, ...rest } = e;
        return rest;
      });
      setResets(r => ({ ...r, [id]: Date.now() }));
    };
    const deletePreset = (id: string) => {
      setImported(list => list.filter(x => x.id !== id));
      setDeleted(d => ({ ...d, [id]: Date.now() }));
    };
    return { servers, setServers, home, gpuServers, fleetReady, health, picks, lastActive: legacy, setPick, presets, imported, addPreset, savePreset, resetPreset, deletePreset };
  }, [servers, health, picks, legacy, imported, edits, setServers, setPicks, setImported, setEdits, setDeleted, setResets]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStudio(): Studio {
  const v = useContext(Ctx);
  if (!v) throw new Error('useStudio outside StudioProvider');
  return v;
}

/** How links name a server: a rented one by its machine id (the same in every browser), an added one by its id here. */
export const serverKey = (s: Server) => s.machine?.id ?? s.id;
export const byKey = (servers: Server[], key: string | undefined) => (key ? (servers.find(s => serverKey(s) === key) ?? null) : null);

/** The studio's own server: the one at this page's origin, else the first added one. */
function homeOf(servers: Server[]): Server | null {
  return servers.find(s => !s.machine && isHome(s)) ?? servers.find(s => !s.machine) ?? servers[0] ?? null;
}

/**
 * A page's server among `among`: the one picked on this page before, else
 * `prefer`, else the first. setPick remembers it for this page.
 */
export function usePick(scope: string, among: Server[], prefer?: Server | null) {
  const { picks, setPick, lastActive } = useStudio();
  const server = among.find(s => s.id === picks[scope]) ?? (prefer && among.find(s => s.id === prefer.id)) ?? among.find(s => s.id === lastActive) ?? among[0] ?? null;
  return { server, setPick: (id: string) => setPick(scope, id) };
}

/** The GPU server a part of a page works on (a run, the new run's, the one Generate uses). */
const Scope = createContext<Server | null>(null);
export function ServerScope({ server, children }: { server: Server | null; children: ReactNode }) {
  return <Scope.Provider value={server}>{children}</Scope.Provider>;
}

/** The server set by the nearest ServerScope, for pages that work on one server. */
export function useServer(): Server | null {
  return useContext(Scope);
}
