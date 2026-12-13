import { useEffect, useState } from 'react';
import type { Server } from '../lib/api';
import { useStored } from '../lib/store';
import { perHour, providerNames } from '../lib/machines';
import { providers, testKey } from '../lib/provision';
import type { Machine, ProviderKind } from '../lib/provisionTypes';
import { useLoad } from './ui';

// What the GPU servers cost: what is billing now (running servers, and the
// disk of stopped ones), an estimate of what the servers listed have cost so
// far, and per provider account its credit (as the provider reports it) with
// how long it lasts at its own rate. Credit does not move between providers,
// so "runs out first" is the soonest account, never a sum.

const billingNow = (m: Machine) => (['terminated', 'failed'].includes(m.status) ? 0 : m.status === 'stopped' ? (m.stopped_price_per_hour ?? 0) : (m.price_per_hour ?? 0));

const spentSoFar = (m: Machine, now: number) => {
  const from = Date.parse(m.created_at);
  if (!from || m.price_per_hour == null || m.status === 'stopped') return 0;
  const to = m.ended_at ? Date.parse(m.ended_at) : now;
  return (m.price_per_hour * Math.max(0, to - from)) / 3_600_000;
};

function span(h: number): string {
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} min`;
  if (h < 48) return `${Math.round(h)} h`;
  return `${Math.round(h / 24)} days`;
}

/** how urgent a time left is */
const tone = (h: number) => (h < 6 ? 'is-danger' : h < 24 ? 'is-warn' : 'is-ok');

const money = (v: number) => `$${v.toFixed(2)}`;

/** the bar's full width: three days left or more */
const FULL_H = 72;

/** a server on a provider account that nothing here tracks: it bills too */
export type UntrackedBill = { provider: ProviderKind; price_per_hour: number | null; status: string };

export function UsagePanel({ owner, machines, untracked = [] }: { owner: Server | null; machines: Machine[]; untracked?: UntrackedBill[] }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 60_000);
    return () => clearInterval(t);
  }, []);
  // the accounts with a key, and the credit of those that report it (every 5 minutes)
  const credits = useLoad(
    owner,
    async s => {
      const list = (await providers(s)).filter(p => p.configured);
      return Promise.all(
        list.map(p =>
          (p.capabilities.credit ? testKey(s, p.kind) : Promise.reject()).then(
            t => ({ kind: p.kind, label: p.label, console: p.console_url, credit: t.ok ? (t.credit ?? null) : null }),
            () => ({ kind: p.kind, label: p.label, console: p.console_url, credit: null as number | null }),
          ),
        ),
      );
    },
    [],
    300_000,
  );
  const accounts = credits.data ?? [];
  // until the accounts are known, hold their place: as many cards as last time
  const pending = !!owner && credits.data == null && credits.error == null;
  const [seen, setSeen] = useStored('aitk.studio.usageAccounts', 0);
  const kinds = [...new Set<ProviderKind>([...accounts.map(a => a.kind), ...machines.map(m => m.provider), ...untracked.map(u => u.provider)])];
  useEffect(() => {
    if (credits.data) setSeen(kinds.length);
  }, [credits.data, kinds.length, setSeen]);
  if (pending) return <UsageSkeleton cards={Math.max(seen, kinds.length, 1)} />;
  if (!kinds.length) return null;

  const rows = kinds.map(k => {
    const a = accounts.find(x => x.kind === k);
    const other = untracked.filter(u => u.provider === k && u.status !== 'stopped' && u.status !== 'terminated');
    const burn = machines.filter(m => m.provider === k).reduce((n, m) => n + billingNow(m), 0) + other.reduce((n, u) => n + (u.price_per_hour ?? 0), 0);
    const servers = machines.filter(m => m.provider === k && billingNow(m) > 0).length + other.length;
    const left = a?.credit != null && burn > 0 ? a.credit / burn : null;
    return { kind: k, label: a?.label ?? providerNames[k] ?? k, console: a?.console, credit: a?.credit ?? null, burn, servers, left };
  });
  const burn = rows.reduce((n, r) => n + r.burn, 0);
  const spent = machines.reduce((n, m) => n + spentSoFar(m, now), 0);
  const first = rows.filter(r => r.left != null).sort((a, b) => a.left! - b.left!)[0];

  return (
    <section className="usage" aria-label="Usage">
      <div className="usage-top">
        <div className="usage-stat">
          <span className="usage-label">Billing now</span>
          <strong className="num">{perHour(burn)}</strong>
        </div>
        <div className="usage-stat">
          <span className="usage-label">Spent on these servers</span>
          <strong className="num" title="Estimated from each server's hourly price since it was created; the provider's bill is what counts">
            ~{money(spent)}
          </strong>
        </div>
        <div className={`usage-stat${first ? ` ${tone(first.left!)}` : ''}`}>
          <span className="usage-label">Runs out first</span>
          <strong className="num">{first ? `${first.label} · ${span(first.left!)}` : burn > 0 ? 'credit not reported' : 'nothing billing'}</strong>
        </div>
      </div>
      <ul className="usage-accounts">
        {rows.map(r => (
          <li key={r.kind} className="usage-account">
            <div className="usage-account-head">
              <span className="usage-provider">{r.label}</span>
              <strong className="num">{r.credit != null ? money(r.credit) : '—'}</strong>
            </div>
            <div className={`usage-bar${r.left != null ? ` ${tone(r.left)}` : ''}`} aria-hidden>
              <span style={{ width: r.left != null ? `${Math.max(3, Math.min(100, (r.left / FULL_H) * 100))}%` : r.credit != null ? '100%' : '0%' }} />
            </div>
            <p className="usage-account-foot num">
              {r.burn > 0 ? (
                <>
                  {perHour(r.burn)}
                  {r.servers > 1 ? ` · ${r.servers} servers` : ''}
                  {r.left != null && <span className={`usage-left ${tone(r.left)}`}> · {span(r.left)} left</span>}
                </>
              ) : (
                <span className="muted">{r.credit != null ? 'nothing billing' : 'credit not reported'}</span>
              )}
              {r.console && r.left != null && r.left < 24 && (
                <a className="usage-topup" href={r.console} target="_blank" rel="noreferrer">
                  Add credit
                </a>
              )}
            </p>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** the panel's shape while the accounts load, so the page does not shift when they land */
function UsageSkeleton({ cards }: { cards: number }) {
  return (
    <section className="usage" aria-label="Usage" aria-busy>
      <div className="usage-top">
        {['Billing now', 'Spent on these servers', 'Runs out first'].map(l => (
          <div key={l} className="usage-stat">
            <span className="usage-label">{l}</span>
            <strong className="skel skel-stat" aria-hidden />
          </div>
        ))}
      </div>
      <ul className="usage-accounts">
        {Array.from({ length: cards }, (_, i) => (
          <li key={i} className="usage-account" aria-hidden>
            <div className="usage-account-head">
              <span className="skel skel-line" style={{ width: 70 }} />
              <span className="skel skel-line" style={{ width: 48 }} />
            </div>
            <div className="usage-bar" />
            <span className="skel skel-line" style={{ width: 110 }} />
          </li>
        ))}
      </ul>
    </section>
  );
}
