// Sign-in to the server that serves this studio (/v1/auth, handlers/v1auth).
// The session is an HttpOnly cookie: same-origin requests carry it, so the
// studio keeps no token for its own server.
import { trimBase, type Server } from './api';
import { load, save, uid } from './store';

export interface AuthSession {
  open: boolean;
  signed_in: boolean;
  session: { user: string; method: 'github' | 'token'; created_at: string; expires_at: string } | null;
  github: boolean;
  /** AITK_STUDIO_MULTI_SERVER: show the Servers page (add servers by URL and token). */
  multi_server?: boolean;
}

/** Hosted: served by a server that keeps the studio to itself and its GPU servers. */
export const isHosted = (s: AuthSession | null) => !!s && !s.multi_server;

/** Served by a server at /studio/ (not the dev server or a file). */
export const servedHere = () => window.location.pathname.startsWith('/studio');

export { SIGNED_OUT } from './api';

/** True for a server reached at this page's origin, directly or through its relay. */
export function isHome(s: Server): boolean {
  const o = window.location.origin;
  const b = trimBase(s.base);
  return b === o || b.startsWith(o + '/');
}

/** The session, or null when nobody here asks for one (not served by a server, or an older one). */
export async function getSession(): Promise<AuthSession | null> {
  if (!servedHere()) return null;
  try {
    const res = await fetch('/v1/auth/session', { cache: 'no-store' });
    if (!res.ok) return null;
    return (await res.json()) as AuthSession;
  } catch {
    return null;
  }
}

async function failMessage(res: Response): Promise<string> {
  try {
    const b = await res.json();
    return b?.error?.message ?? `HTTP ${res.status}`;
  } catch {
    return `HTTP ${res.status}`;
  }
}

export async function signInWithToken(token: string): Promise<void> {
  const res = await fetch('/v1/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token }),
  });
  if (!res.ok) throw new Error(await failMessage(res));
}

export async function signOut(): Promise<void> {
  await fetch('/v1/auth/logout', { method: 'POST' }).catch(() => {});
  forgetHomeTokens();
}

const SERVERS = 'aitk.studio.servers';
const ACTIVE = 'aitk.studio.active';

/** Drops any token stored for this origin's server: the cookie stands in for it. */
export function forgetHomeTokens() {
  const list = load<Server[]>(SERVERS, []);
  if (list.some(s => isHome(s) && s.token)) save(SERVERS, list.map(s => (isHome(s) ? { ...s, token: '' } : s)));
}

/** After sign-in: this origin's server is in the list (tokenless) and active when nothing else is. */
export function adoptHome() {
  forgetHomeTokens();
  const list = load<Server[]>(SERVERS, []);
  const o = window.location.origin;
  let home = list.find(s => trimBase(s.base) === o);
  if (!home) {
    home = { id: uid(), name: window.location.host, base: o, token: '' };
    save(SERVERS, [home, ...list]);
  }
  const active = load<string>(ACTIVE, '');
  if (!active || !list.some(s => s.id === active)) save(ACTIVE, home.id);
}

/** What a failed GitHub sign-in came back with (?signin_error=), cleared from the URL. */
export function takeSignInError(): string | null {
  const q = new URLSearchParams(window.location.search);
  const code = q.get('signin_error');
  if (!code) return null;
  const login = q.get('login');
  window.history.replaceState(null, '', window.location.pathname + window.location.hash);
  switch (code) {
    case 'not_allowed':
      return `${login ? `GitHub account ${login}` : 'That GitHub account'} is not allowed to sign in here (AITK_GITHUB_USERS).`;
    case 'denied':
      return 'GitHub sign-in was cancelled.';
    case 'state':
      return 'That sign-in expired or was started in another tab. Try again.';
    default:
      return 'GitHub sign-in failed. Check the server log, then try again.';
  }
}
