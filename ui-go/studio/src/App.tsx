import { Activity, Bell, BookOpen, Database, Images, Layers, Plug, SlidersHorizontal, List, LogOut, Menu, Monitor, Moon, Plus, Server as ServerIcon, Sparkles, Sun, Timer, X } from 'lucide-react';
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react';
import { SignIn } from './components/SignIn';
import { StudioApiNote } from './components/StudioApiNote';
import { LifeBanner } from './components/LifeBanner';
import { Empty, PageHeader, useLoad } from './components/ui';
import { get, type Health } from './lib/api';
import { adoptHome, getSession, isHosted, SIGNED_OUT, signOut, takeSignInError, type AuthSession } from './lib/auth';
import { StudioProvider, useStudio } from './lib/context';
import { LifecycleProvider } from './lib/lifecycle';
import { href, useRoute, type Route } from './lib/route';
import { useTheme, type Theme } from './lib/theme';
import { Lifecycle } from './pages/Lifecycle';
import { NewRun } from './pages/NewRun';
import { PresetEdit, Presets } from './pages/Presets';
import { RunView } from './pages/RunView';
import { Runs } from './pages/Runs';
import { Servers } from './pages/Servers';
import { Monitor as GpuMonitor } from './pages/Monitor';
import { UpdateNotice } from './components/UpdateNotice';
import { McpPage } from './pages/Mcp';
import { DatasetsPage } from './pages/Datasets';
import { Generate } from './pages/Generate';
import { Templates } from './pages/Templates';
import { Rent } from './pages/Rent';
import { NotifyPage } from './pages/Notify';
import { Profiles } from './pages/Profiles';
import { Storage } from './pages/Storage';
import { Select } from './components/Select';

const nav: { label: string; icon: ReactNode; route: Route; match: Route['page'][] }[] = [
  { label: 'Runs', icon: <List />, route: { page: 'runs' }, match: ['runs', 'run'] },
  { label: 'New run', icon: <Plus />, route: { page: 'new' }, match: ['new'] },
  { label: 'Generate', icon: <Sparkles />, route: { page: 'generate' }, match: ['generate'] },
  { label: 'Datasets', icon: <Images />, route: { page: 'datasets' }, match: ['datasets'] },
  { label: 'Presets', icon: <Layers />, route: { page: 'presets' }, match: ['presets'] },
  { label: 'When done', icon: <Timer />, route: { page: 'lifecycle' }, match: ['lifecycle'] },
  { label: 'GPU servers', icon: <Activity />, route: { page: 'monitor' }, match: ['monitor', 'rent'] },
  { label: 'Launch profiles', icon: <SlidersHorizontal />, route: { page: 'profiles' }, match: ['profiles'] },
  { label: 'Templates', icon: <BookOpen />, route: { page: 'templates' }, match: ['templates'] },
  { label: 'Servers', icon: <ServerIcon />, route: { page: 'servers' }, match: ['servers'] },
  { label: 'Storage', icon: <Database />, route: { page: 'storage' }, match: ['storage'] },
  { label: 'Notifications', icon: <Bell />, route: { page: 'notify' }, match: ['notify'] },
  { label: 'MCP', icon: <Plug />, route: { page: 'mcp' }, match: ['mcp'] },
];

function Mark() {
  return (
    <svg className="brand-mark" viewBox="0 0 20 20" aria-hidden>
      <rect width="20" height="20" rx="6" fill="var(--accent)" />
      <path d="M10 4.5a5.5 5.5 0 1 0 0 11z" fill="var(--accent-fg)" />
      <circle cx="10" cy="10" r="5.5" fill="none" stroke="var(--accent-fg)" strokeWidth="1.5" />
    </svg>
  );
}

/**
 * What the active server's last health check said it is. mode is null when it
 * has not answered (unreachable, or no server); pending holds until the first
 * check for the active server comes back either way.
 */
type Mode = NonNullable<Health['mode']>;
const ActiveMode = createContext<{ mode: Mode | null; pending: boolean }>({ mode: null, pending: false });

/**
 * A page that needs the trainer: the studio API shows the note instead, under the
 * same nav. Until the first check answers only the header shows, so the page
 * neither flashes nor starts its own loads against the studio API.
 */
function Trainer({ title, children }: { title: string; children: ReactNode }) {
  const { mode, pending } = useContext(ActiveMode);
  if (pending) return <PageHeader title={title} />;
  return mode === 'studio-api' ? <StudioApiNote title={title} /> : <>{children}</>;
}

/** Reachability of the active server, for the sidebar footer. */
function ServerStatus({ health }: { health: { data: Health | null; error: unknown } }) {
  const state = health.error ? 'down' : health.data ? 'up' : 'checking';
  const label = state === 'up' ? 'Connected' : state === 'down' ? 'Unreachable' : 'Checking';
  return (
    <p className={`conn conn-${state}`} title={health.error instanceof Error ? health.error.message : undefined}>
      <span className="dot" aria-hidden />
      {label}
      {state === 'up' && health.data?.upstream_version && <span className="conn-version">ai-toolkit {health.data.upstream_version}</span>}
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

function Shell() {
  const route = useRoute();
  const { servers, active, setActiveId } = useStudio();
  const hosted = isHosted(useContext(AuthCtx).session);
  const [menu, setMenu] = useState(false);
  useEffect(() => setMenu(false), [route]);
  // each answer carries its server id: right after a switch the previous
  // server's answer is still held for a render and must not count for this one.
  // A failed poll keeps that server's last health, as useLoad would.
  const lastOk = useRef<{ id: string; data: Health } | null>(null);
  const probe = useLoad(
    active,
    async s => {
      try {
        const data = await get<Health>(s, '/v1/health');
        lastOk.current = { id: s.id, data };
        return { id: s.id, data: data as Health | null, error: null as unknown };
      } catch (error) {
        return { id: s.id, data: lastOk.current?.id === s.id ? lastOk.current.data : null, error };
      }
    },
    [],
    30000,
  );
  const health = probe.data && probe.data.id === active?.id ? probe.data : null;
  // older servers send no mode: they are ordinary servers
  const activeMode: Mode | null = health?.data ? (health.data.mode ?? 'server') : null;
  const pending = !!active && !health;
  return (
    <ActiveMode.Provider value={{ mode: activeMode, pending }}>
      {/* the studio API has no "when done": wait for health instead of asking it */}
      <LifecycleProvider server={activeMode && activeMode !== 'studio-api' ? active : null}>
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
                {nav
                  // hosted: no other servers to add, and when done is set on each GPU server (GPU servers page)
                  .filter(t => !(hosted && (t.route.page === 'servers' || t.route.page === 'lifecycle')))
                  .map(t => {
                    // hosted: the servers route shows the GPU servers page (the Servers item is hidden)
                    const on = t.match.includes(route.page) || (hosted && route.page === 'servers' && t.route.page === 'monitor');
                    return (
                      <a key={t.label} href={href(t.route)} className={on ? 'nav-item is-active' : 'nav-item'} aria-current={on ? 'page' : undefined}>
                        {t.icon}
                        {t.label}
                      </a>
                    );
                  })}
              </nav>
              <div className="sidebar-foot">
                <div className="server-pick">
                  <label htmlFor="server-pick">{hosted ? 'Train on' : 'Server'}</label>
                  {servers.length ? (
                    <>
                      {hosted && servers.length === 1 ? (
                        // hosted, nothing else to train on yet: a name, not a choice
                        <span id="server-pick" className="server-pick-name">
                          {servers[0].name}
                        </span>
                      ) : (
                        <Select id="server-pick" value={active?.id ?? ''} onChange={e => setActiveId(e.target.value)}>
                          {servers.map(s => (
                            <option key={s.id} value={s.id}>
                              {s.name}
                            </option>
                          ))}
                        </Select>
                      )}
                      {active && <ServerStatus health={health ?? { data: null, error: null }} />}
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
                </div>
                <Account />
              </div>
            </div>
          </aside>
          {menu && <div className="scrim" onClick={() => setMenu(false)} aria-hidden />}
          <main className="main">
            <div className="page" key={route.page + (route.page === 'run' ? route.id : '')}>
              {route.page !== 'lifecycle' && <LifeBanner />}
              {route.page === 'runs' && (
                <Trainer title="Runs">
                  <Runs />
                </Trainer>
              )}
              {route.page === 'run' && (
                <Trainer title="Run">
                  <RunView id={route.id} />
                </Trainer>
              )}
              {route.page === 'generate' && <GenerateRoute hosted={hosted} activeMode={activeMode} />}
              {route.page === 'new' && (
                <Trainer title="New run">
                  <NewRun />
                </Trainer>
              )}
              {route.page === 'presets' &&
                (route.edit ? (
                  <PresetEdit id={route.edit} server={activeMode && activeMode !== 'studio-api' ? active : null} />
                ) : route.tab === 'data' ? (
                  activeMode === 'studio-api' ? (
                    <Presets tab="data" runsOnly />
                  ) : (
                    <Trainer title="Presets">
                      <Presets tab="data" />
                    </Trainer>
                  )
                ) : (
                  <Presets tab="settings" />
                ))}
              {route.page === 'lifecycle' && (
                <Trainer title="When done">
                  <Lifecycle />
                </Trainer>
              )}
              {route.page === 'monitor' && <GpuMonitor find={route.find} />}
              {route.page === 'templates' && <Templates kind={route.kind} />}
              {route.page === 'datasets' && <DatasetsPage name={route.name} />}
              {route.page === 'notify' && <NotifyPage />}
              {route.page === 'profiles' && <Profiles />}
              {route.page === 'mcp' && <McpPage />}
              {route.page === 'rent' && <Rent />}
              {route.page === 'servers' && (hosted ? <GpuMonitor create={route.create} /> : <Servers create={route.create} activeMode={activeMode} />)}
              {route.page === 'storage' && (active ? <Storage key={active.id} server={active} /> : <PageHeader title="Storage" description="Add a server first: storage is set on a server." />)}
            </div>
          </main>
        </div>
      </LifecycleProvider>
    </ActiveMode.Provider>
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

/**
 * Generate runs on a GPU server: the active one, unless it is the studio API
 * (no GPU), then the first GPU server the studio created. The page offers the
 * others.
 */
function GenerateRoute({ hosted, activeMode }: { hosted: boolean; activeMode: Mode | null }) {
  const { servers, active, setActiveId } = useStudio();
  const gpu = hosted ? servers.filter(s => s.machine) : servers.filter(s => !(s.id === active?.id && activeMode === 'studio-api'));
  const [pick, setPick] = useState<string | null>(null);
  const server = gpu.find(s => s.id === pick) ?? gpu.find(s => s.id === active?.id) ?? gpu[0] ?? null;
  if (!server) {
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
  return (
    <Generate
      server={server}
      gpuServers={gpu}
      onServer={id => {
        setPick(id);
        if (!hosted) setActiveId(id);
      }}
    />
  );
}
