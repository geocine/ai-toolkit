// The sign-in screen for the server that serves this studio (lib/auth.ts).
import { KeyRound } from 'lucide-react';
import { useState } from 'react';
import { signInWithToken, type AuthSession } from '../lib/auth';

function GitHubMark() {
  return (
    <svg viewBox="0 0 16 16" aria-hidden width="16" height="16" fill="currentColor">
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}

export function SignIn({ session, error, onSignedIn }: { session: AuthSession; error: string | null; onSignedIn: () => void }) {
  const [useToken, setUseToken] = useState(!session.github);
  const [token, setToken] = useState('');
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(error);

  const submit = async () => {
    setBusy(true);
    setProblem(null);
    try {
      await signInWithToken(token.trim());
      onSignedIn();
    } catch (e) {
      setProblem(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };

  return (
    <main className="signin">
      <div className="card signin-card">
        <div className="signin-head">
          <svg className="brand-mark" viewBox="0 0 20 20" aria-hidden>
            <rect width="20" height="20" rx="6" fill="var(--accent)" />
            <path d="M10 4.5a5.5 5.5 0 1 0 0 11z" fill="var(--accent-fg)" />
            <circle cx="10" cy="10" r="5.5" fill="none" stroke="var(--accent-fg)" strokeWidth="1.5" />
          </svg>
          <h1>Sign in to Studio</h1>
          <p className="muted">{window.location.host}</p>
        </div>

        {problem && (
          <p className="callout callout-danger signin-problem" role="alert">
            {problem}
          </p>
        )}

        {session.github && (
          <a className="btn btn-primary signin-wide" href="/v1/auth/github/start">
            <GitHubMark />
            Sign in with GitHub
          </a>
        )}

        {useToken ? (
          <form
            className="signin-form"
            onSubmit={e => {
              e.preventDefault();
              if (token.trim()) submit();
            }}
          >
            <label className="field">
              <span>Access token</span>
              <input
                type="password"
                autoComplete="current-password"
                autoFocus={!session.github}
                value={token}
                placeholder="AI_TOOLKIT_AUTH or an aitk_… API key"
                onChange={e => setToken(e.target.value)}
              />
              <small>Kept by the server as a session; this browser stores only a cookie.</small>
            </label>
            <button className={session.github ? 'btn signin-wide' : 'btn btn-primary signin-wide'} type="submit" disabled={busy || !token.trim()}>
              <KeyRound />
              {busy ? 'Signing in…' : 'Sign in with token'}
            </button>
          </form>
        ) : (
          <button type="button" className="link signin-alt" onClick={() => setUseToken(true)}>
            Use an access token instead
          </button>
        )}
      </div>
    </main>
  );
}
