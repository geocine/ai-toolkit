import {
  Activity,
  Bell,
  ChevronDown,
  ChevronRight,
  Database,
  EyeOff,
  GalleryHorizontalEnd,
  Images,
  KeyRound,
  Layers,
  Library,
  Plug,
  SlidersHorizontal,
  List,
  LogOut,
  Menu,
  Monitor,
  Moon,
  Server as ServerIcon,
  Sparkles,
  Sun,
  Timer,
  X,
} from 'lucide-react';
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react';
import { SignIn } from './components/SignIn';
import { LifeBanner } from './components/LifeBanner';
import { Empty, NeedGpu, PageHeader, ServerPicker } from './components/ui';
import { get, type Health, type Server } from './lib/api';
import { adoptHome, getSession, isHosted, SIGNED_OUT, signOut, takeSignInError, type AuthSession } from './lib/auth';
import { byKey, ServerScope, StudioProvider, usePick, useStudio } from './lib/context';
import { LifecycleProvider } from './lib/lifecycle';
import { useStored } from './lib/store';
import { href, useRoute, type Route } from './lib/route';
import { useTheme, type Theme } from './lib/theme';
import { usePanic, usePanicHotkey } from './lib/panic';
import { ActivityPanel } from './components/ActivityPanel';
import { Lifecycle } from './pages/Lifecycle';
import { NewRun } from './pages/NewRun';
import { PresetEdit, Presets } from './pages/Presets';
import { RunView } from './pages/RunView';
import { SavedRun } from './pages/SavedRun';
import { Runs } from './pages/Runs';
import { Servers } from './pages/Servers';
import { Monitor as GpuMonitor } from './pages/Monitor';
import { UpdateNotice } from './components/UpdateNotice';
import { McpPage } from './pages/Mcp';
import { DatasetsPage } from './pages/Datasets';
import { Generate } from './pages/Generate';
import { Rent } from './pages/Rent';
import { NotifyPage } from './pages/Notify';
import { Profiles } from './pages/Profiles';
import { Storage } from './pages/Storage';
import { Secrets } from './pages/Secrets';
import { Loras } from './pages/Loras';
import { LoraDetail } from './pages/LoraDetail';
import { Gallery } from './pages/Gallery';

// sub: an item under the one above it (the breadcrumbs say the same, crumbsFor)
const nav: { label: string; icon: ReactNode; route: Route; match: Route['page'][]; sub?: boolean }[] = [
  // New run is the Runs page's own button: it sits under Runs (crumbsFor)
  { label: 'Runs', icon: <List />, route: { page: 'runs' }, match: ['runs', 'run', 'new'] },
  { label: 'Generate', icon: <Sparkles />, route: { page: 'generate' }, match: ['generate'] },
  { label: 'LoRAs', icon: <Library />, route: { page: 'loras' }, match: ['loras', 'lora'] },
  { label: 'Gallery', icon: <GalleryHorizontalEnd />, route: { page: 'gallery' }, match: ['gallery'] },
  { label: 'Datasets', icon: <Images />, route: { page: 'datasets' }, match: ['datasets'] },
  { label: 'Presets', icon: <Layers />, route: { page: 'presets' }, match: ['presets'] },
  { label: 'GPU servers', icon: <Activity />, route: { page: 'monitor' }, match: ['monitor', 'rent'] },
  { label: 'Templates', icon: <SlidersHorizontal />, route: { page: 'templates' }, match: ['templates'], sub: true },
  { label: 'When done', icon: <Timer />, route: { page: 'lifecycle' }, match: ['lifecycle'], sub: true },
  { label: 'Servers', icon: <ServerIcon />, route: { page: 'servers' }, match: ['servers'] },
  { label: 'Storage', icon: <Database />, route: { page: 'storage' }, match: ['storage'] },
  { label: 'Secrets', icon: <KeyRound />, route: { page: 'secrets' }, match: ['secrets'] },
  { label: 'Notifications', icon: <Bell />, route: { page: 'notify' }, match: ['notify'] },
  { label: 'MCP', icon: <Plug />, route: { page: 'mcp' }, match: ['mcp'] },
];

/** GPU servers is the section of its sub-items: lit (softly) while one of them is open */
const inSection = (parent: Route['page'], page: Route['page']) => parent === 'monitor' && ['templates', 'lifecycle'].includes(page);

function Mark() {
  return (
    <svg className="brand-mark" viewBox="0 0 20 20" aria-hidden>
      <rect width="20" height="20" rx="6" fill="var(--accent)" />
      <path d="M10 4.5a5.5 5.5 0 1 0 0 11z" fill="var(--accent-fg)" />
      <circle cx="10" cy="10" r="5.5" fill="none" stroke="var(--accent-fg)" strokeWidth="1.5" />
    </svg>
  );
}

/** Reachability of the studio's own server, for the sidebar footer. */
function ServerStatus({ health }: { health: Health | 'down' | undefined }) {
  const state = health === 'down' ? 'down' : health ? 'up' : 'checking';
  const label = state === 'up' ? 'Connected' : state === 'down' ? 'Unreachable' : 'Checking';
  const data = health && health !== 'down' ? health : null;
  return (
    <p className={`conn conn-${state}`}>
      <span className="dot" aria-hidden />
      {label}
      {data?.upstream_version && <span className="conn-version">ai-toolkit {data.upstream_version}</span>}
    </p>
  );
}

const themes: { value: Theme; label: string; icon: ReactNode }[] = [
  { value: 'system', label: 'System theme', icon: <Monitor /> },
  { value: 'light', label: 'Light theme', icon: <Sun /> },
  { value: 'dark', label: 'Dark theme', icon: <Moon /> },
];

function ThemeToggle() {
  const [theme, setTheme] = useTheme();
  return (
    <div className="theme-toggle" role="radiogroup" aria-label="Theme">
      {themes.map(t => (
        <button
          key={t.value}
          type="button"
          role="radio"
          aria-checked={theme === t.value}
          aria-label={t.label}
          title={t.label}
          className={theme === t.value ? 'is-on' : ''}
          onClick={() => setTheme(t.value)}
        >
          {t.icon}
        </button>
      ))}
    </div>
  );
}

function PanicButton() {
  const [on, setOn] = usePanic();
  return (
    <button
      type="button"
      className={`btn btn-icon btn-ghost panic-btn${on ? ' is-on' : ''}`}
      aria-pressed={on}
      aria-label={on ? 'Show images' : 'Hide all images'}
      title={on ? 'Show images again (Ctrl+Shift+H or )' : 'Panic: hide every image (Ctrl+Shift+H or )'}
      onClick={() => setOn(!on)}
    >
      <EyeOff />
    </button>
  );
}

function Shell() {
  usePanicHotkey();
  const route = useRoute();
  const { servers, home, gpuServers, health } = useStudio();
  const hosted = isHosted(useContext(AuthCtx).session);
  // GPU servers' sub-items (Templates, When done), folded or not, remembered
  const [navFolded, setNavFolded] = useStored<boolean>('aitk.studio.navFolded', false);
  const [menu, setMenu] = useState(false);
  useEffect(() => setMenu(false), [route]);
  // hosted: no other servers to add, and when done is set on each GPU server (GPU servers page)
  const shownNav = nav.filter(t => !(hosted && (t.route.page === 'servers' || t.route.page === 'lifecycle')));
  // one sub-item alone sits at the top level: a group of one is a detour
  const nested = shownNav.filter(t => t.sub).length > 1;
  // "when done" belongs to one GPU server: the one the When done page shows.
  // Hosted, it is set from the GPU servers page and only asked for there.
  const life = usePick('lifecycle', gpuServers);
  const lifeOn = route.page === 'lifecycle' ? byKey(gpuServers, route.on) : null;
  useEffect(() => {
    if (lifeOn && lifeOn.id !== life.server?.id) life.setPick(lifeOn.id);
  }, [lifeOn?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const lifeServer = lifeOn ?? life.server;
  return (
    <LifecycleProvider server={hosted && route.page !== 'lifecycle' ? null : lifeServer}>
      <div className="app">
        <aside className={menu ? 'sidebar is-open' : 'sidebar'}>
          <div className="sidebar-top">
            <a className="brand" href={href({ page: 'runs' })}>
              <Mark />
              <span className="brand-name">Studio</span>
              <span className="brand-sub">ai-toolkit</span>
            </a>
            <button className="btn btn-ghost btn-icon menu-btn" aria-label={menu ? 'Close menu' : 'Open menu'} aria-expanded={menu} onClick={() => setMenu(m => !m)}>
              {menu ? <X /> : <Menu />}
            </button>
          </div>
          <div className="sidebar-body">
            <nav className="nav">
              {shownNav
                // folded: GPU servers' sub-items hide, unless one of them is open
                .filter(t => !nested || !t.sub || !navFolded || t.match.includes(route.page))
                .map(t => {
                  // hosted: the servers route shows the GPU servers page (the Servers item is hidden)
                  const on = t.match.includes(route.page) || (hosted && route.page === 'servers' && t.route.page === 'monitor');
                  const parent = nested && t.route.page === 'monitor';
                  const sub = nested && t.sub;
                  const link = (
                    <a
                      key={t.label}
                      href={href(t.route)}
                      className={`nav-item${sub ? ' nav-sub' : ''}${on ? ' is-active' : nested && !t.sub && inSection(t.route.page, route.page) ? ' is-section' : ''}`}
                      aria-current={on ? 'page' : undefined}
                    >
                      {t.icon}
                      {t.label}
                    </a>
                  );
                  if (!parent) return link;
                  return (
                    <div key={t.label} className="nav-group-head">
                      {link}
                      <button
                        type="button"
                        className="nav-fold"
                        aria-label={navFolded ? 'Show the GPU server pages' : 'Hide the GPU server pages'}
                        aria-expanded={!navFolded}
                        onClick={() => setNavFolded(f => !f)}
                      >
                        <ChevronDown className={navFolded ? 'is-folded' : undefined} aria-hidden />
                      </button>
                    </div>
                  );
                })}
            </nav>
            <div className="sidebar-foot">
              <ActivityPanel />
              <div className="server-pick">
                {home ? (
                  <>
                    <span className="server-pick-label">{hosted ? 'Studio' : 'Studio server'}</span>
                    <span className="server-pick-name">{home.name}</span>
                    <ServerStatus health={health[home.id]} />
                    {gpuServers.length > 0 && (
                      <a className="conn-gpus" href={href({ page: 'monitor' })}>
                        {gpuServers.length === 1 ? '1 GPU server' : `${gpuServers.length} GPU servers`}
                      </a>
                    )}
                  </>
                ) : (
                  <a className="conn conn-none" href={href({ page: 'servers' })}>
                    <span className="dot" aria-hidden />
                    None yet, add one
                  </a>
                )}
              </div>
              <div className="theme-row">
                <span>Theme</span>
                <ThemeToggle />
                <PanicButton />
              </div>
              <Account />
            </div>
          </div>
        </aside>
        {menu && <div className="scrim" onClick={() => setMenu(false)} aria-hidden />}
        <main className="main">
          <div className="page" key={route.page + (route.page === 'run' ? route.id : route.page === 'saved' ? route.remote + '/' + route.name : '')}>
            <Crumbs route={route} />
            {route.page !== 'lifecycle' && <LifeBanner />}
            {route.page === 'runs' && <Runs />}
            {route.page === 'run' && <RunRoute id={route.id} on={route.on} />}
            {route.page === 'saved' && <SavedRun remote={route.remote} name={route.name} />}
            {route.page === 'generate' && <GenerateRoute lora={route.lora} stack={route.stack} />}
            {route.page === 'loras' && <Loras />}
            {route.page === 'lora' && <LoraDetail id={route.id} />}
            {route.page === 'gallery' && <Gallery />}
            {route.page === 'new' && <NewRun />}
            {route.page === 'presets' && (route.edit ? <PresetEditRoute id={route.edit} /> : <Presets />)}
            {route.page === 'lifecycle' &&
              (lifeServer ? (
                <ServerScope server={lifeServer}>
                  <Lifecycle picker={<ServerPicker label="On" servers={gpuServers} value={lifeServer} onChange={life.setPick} />} />
                </ServerScope>
              ) : (
                <NeedGpu title="When done" />
              ))}
            {route.page === 'monitor' && <GpuMonitor find={route.find} />}
            {route.page === 'templates' && <Profiles />}
            {route.page === 'datasets' && <DatasetsPage name={route.name} />}
            {route.page === 'notify' && <NotifyPage />}
            {route.page === 'mcp' && <McpPage />}
            {route.page === 'rent' && <Rent />}
            {route.page === 'servers' && (hosted ? <GpuMonitor create={route.create} /> : <Servers create={route.create} />)}
            {route.page === 'storage' && <StorageRoute servers={servers} home={home} />}
            {route.page === 'secrets' && <Secrets />}
          </div>
        </main>
      </div>
    </LifecycleProvider>
  );
}

/** Who is signed in to this studio's own server, and how to sign out (null: no sign-in here). */
const AuthCtx = createContext<{ session: AuthSession | null; signOut: () => void }>({ session: null, signOut: () => {} });

function Account() {
  const { session, signOut } = useContext(AuthCtx);
  const s = session?.session;
  if (!s) return null;
  return (
    <div className="account-row">
      <span className="account-name" title={s.method === 'github' ? `Signed in with GitHub as ${s.user}` : 'Signed in with the access token'}>
        {s.method === 'github' ? s.user : 'Access token'}
      </span>
      <button type="button" className="btn btn-ghost btn-sm" onClick={signOut}>
        <LogOut />
        Sign out
      </button>
    </div>
  );
}

/**
 * Served by a server that needs credentials: its sign-in screen until a
 * session exists, then the studio with that server added (no token: the
 * session cookie goes with every same-origin request). Anywhere else (dev
 * server, an open or older server) the studio shows as before.
 */
function AuthGate({ children }: { children: ReactNode }) {
  const [state, setState] = useState<{ phase: 'checking' | 'out' | 'in' | 'none'; session: AuthSession | null }>({ phase: 'checking', session: null });
  const [error] = useState(takeSignInError);
  const check = useCallback(async () => {
    const s = await getSession();
    // an open server needs no sign-in, but its session still says how the studio is served
    if (!s || s.open) return setState({ phase: 'none', session: s ?? null });
    if (s.signed_in) adoptHome();
    setState({ phase: s.signed_in ? 'in' : 'out', session: s });
  }, []);
  useEffect(() => {
    check();
    window.addEventListener(SIGNED_OUT, check);
    return () => window.removeEventListener(SIGNED_OUT, check);
  }, [check]);
  const out = useCallback(async () => {
    await signOut();
    check();
  }, [check]);

  if (state.phase === 'checking') return null;
  if (state.phase === 'out' && state.session) return <SignIn session={state.session} error={error} onSignedIn={check} />;
  return <AuthCtx.Provider value={{ session: state.session, signOut: out }}>{children}</AuthCtx.Provider>;
}

export function App() {
  return (
    <AuthGate>
      <StudioProvider>
        <Shell />
        <UpdateNotice />
      </StudioProvider>
    </AuthGate>
  );
}

/** Generate runs on a GPU server, picked on the page (remembered for it). */
function GenerateRoute({ lora, stack }: { lora?: string; stack?: string }) {
  const { gpuServers, fleetReady } = useStudio();
  const { server, setPick } = usePick('generate', gpuServers);
  if (!server) {
    if (!fleetReady) return <PageHeader title="Generate" />;
    return (
      <>
        <PageHeader title="Generate" />
        <Empty
          icon={<Sparkles />}
          action={
            <a className="btn btn-primary" href={href({ page: 'monitor' })}>
              Rent a GPU server
            </a>
          }
        >
          Inference runs on a GPU server. Rent one or add one, then come back here.
        </Empty>
      </>
    );
  }
  return <Generate server={server} gpuServers={gpuServers} onServer={setPick} collect={lora || stack ? { lora, stack } : undefined} />;
}

/**
 * A run lives on one GPU server: the one its link names (on=), else, for a
 * link from before (a notification, say), whichever GPU server has it.
 */
function RunRoute({ id, on }: { id: string; on?: string }) {
  const { gpuServers, fleetReady } = useStudio();
  const named = byKey(gpuServers, on);
  const [found, setFound] = useState<{ id: string; server: Server | null } | null>(null);
  const keys = gpuServers.map(s => s.id).join();
  useEffect(() => {
    if (named || !fleetReady) return;
    let live = true;
    setFound(null);
    Promise.all(
      gpuServers.map(s =>
        get(s, `/v1/jobs/${encodeURIComponent(id)}`, AbortSignal.timeout(15000)).then(
          () => s,
          () => null,
        ),
      ),
    ).then(r => live && setFound({ id, server: r.find(Boolean) ?? null }));
    return () => {
      live = false;
    };
  }, [id, named?.id, keys, fleetReady]); // eslint-disable-line react-hooks/exhaustive-deps
  const server = named ?? (found?.id === id ? found.server : null);
  if (!server) {
    if (!gpuServers.length && fleetReady) return <NeedGpu title="Run" />;
    if (found?.id !== id) return <PageHeader title="Run" description={fleetReady ? 'Looking for this run on your GPU servers…' : undefined} />;
    return (
      <>
        <PageHeader title="Run" />
        <Empty
          icon={<List />}
          action={
            <a className="btn" href={href({ page: 'runs' })}>
              All runs
            </a>
          }
        >
          None of your GPU servers has this run. The GPU server it trained on may be gone.
        </Empty>
      </>
    );
  }
  return (
    <ServerScope server={server}>
      <RunView id={id} />
    </ServerScope>
  );
}

/** A preset's editor reads datasets and models from a GPU server, when there is one. */
function PresetEditRoute({ id }: { id: string }) {
  const { gpuServers } = useStudio();
  const { server } = usePick('generate', gpuServers);
  return <PresetEdit id={id} server={server} />;
}

/** Storage is set on a server: the studio's own (it hands it to the GPU servers it rents), or another one picked here. */
function StorageRoute({ servers, home }: { servers: Server[]; home: Server | null }) {
  const { server, setPick } = usePick('storage', servers, home);
  if (!server) return <PageHeader title="Storage" description="Add a server first: storage is set on a server." />;
  return <Storage key={server.id} server={server} picker={servers.length > 1 ? <ServerPicker label="On" servers={servers} value={server} onChange={setPick} /> : null} />;
}

/**
 * A page's parents, so no page stands alone: a run and New run sit under Runs, a dataset under Datasets, renting and everything about GPU servers
 * under GPU servers. Top-level pages (in the sidebar on their own) have none.
 */
function crumbsFor(r: Route): { label: string; route: Route }[] {
  const gpus = { label: 'GPU servers', route: { page: 'monitor' } as Route };
  switch (r.page) {
    case 'run':
    case 'saved':
    case 'new':
      return [{ label: 'Runs', route: { page: 'runs' } }];
    case 'datasets':
      return r.name ? [{ label: 'Datasets', route: { page: 'datasets' } }] : [];
    case 'lora':
      return [{ label: 'LoRAs', route: { page: 'loras' } }];
    case 'presets':
      return r.edit ? [{ label: 'Presets', route: { page: 'presets' } }] : [];
    case 'rent':
    case 'lifecycle':
    case 'templates':
      return [gpus];
  }
  return [];
}

function Crumbs({ route }: { route: Route }) {
  const trail = crumbsFor(route);
  if (!trail.length) return null;
  return (
    <nav aria-label="Breadcrumb">
      <ol className="crumbs">
        {trail.map(c => (
          <li key={c.label}>
            <a href={href(c.route)}>{c.label}</a>
            <ChevronRight aria-hidden />
          </li>
        ))}
      </ol>
    </nav>
  );
}
