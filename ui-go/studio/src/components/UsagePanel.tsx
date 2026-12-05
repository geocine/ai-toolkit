import { useEffect, useState } from 'react';
import type { Server } from '../lib/api';
import { perHour, providerNames } from '../lib/machines';
import { providers, testKey } from '../lib/provision';
import type { Machine, ProviderKind } from '../lib/provisionTypes';
import { useLoad } from './ui';

// What the GPU servers cost: each provider account's credit (as the provider
// reports it), what is billing now (running servers, and the disk of stopped
// ones), about how long the credit lasts at that rate, and what the servers
// listed have cost so far (estimated from their hourly price).

const billingNow = (m: Machine) => (['terminated', 'failed'].includes(m.status) ? 0 : m.status === 'stopped' ? (m.stopped_price_per_hour ?? 0) : (m.price_per_hour ?? 0));

const spentSoFar = (m: Machine, now: number) => {
  const from = Date.parse(m.created_at);
  if (!from || m.price_per_hour == null || m.status === 'stopped') return 0;
  const to = m.ended_at ? Date.parse(m.ended_at) : now;
  return (m.price_per_hour * Math.max(0, to - from)) / 3_600_000;
};

function hoursLeft(h: number): string {
  if (h < 1) return `about ${Math.max(1, Math.round(h * 60))} min left`;
  if (h < 48) return `about ${Math.round(h)} h left`;
  return `about ${Math.round(h / 24)} days left`;
}

const money = (v: number) => `$${v.toFixed(2)}`;

export function UsagePanel({ owner, machines }: { owner: Server | null; machines: Machine[] }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 60_000);
    return () => clearInterval(t);
  }, []);
  // the accounts that report credit, and their credit (every 5 minutes)
  const credits = useLoad(
    owner,
    async s => {
      const list = (await providers(s)).filter(p => p.configured && p.capabilities.credit);
      return Promise.all(
        list.map(p =>
          testKey(s, p.kind).then(
            t => ({ kind: p.kind, label: p.label, credit: t.ok ? (t.credit ?? null) : null }),
            () => ({ kind: p.kind, label: p.label, credit: null as number | null }),
          ),
        ),
      );
    },
    [],
    300_000,
  );
  const accounts = credits.data ?? [];
  const kinds = [...new Set<ProviderKind>([...accounts.map(a => a.kind), ...machines.map(m => m.provider)])];
  if (!kinds.length) return null;
  const burnOf = (k: ProviderKind) => machines.filter(m => m.provider === k).reduce((n, m) => n + billingNow(m), 0);
  const burn = machines.reduce((n, m) => n + billingNow(m), 0);
  const spent = machines.reduce((n, m) => n + spentSoFar(m, now), 0);
  const credit = accounts.reduce((n, a) => n + (a.credit ?? 0), 0);
  const anyCredit = accounts.some(a => a.credit != null);

  return (
    <section className="card usage" aria-label="Usage">
      <div className="usage-total">
        <div>
          <span className="usage-label">Billing now</span>
          <strong className="num">{perHour(burn)}</strong>
        </div>
        {anyCredit && (
          <div>
            <span className="usage-label">Credit</span>
            <strong className="num">{money(credit)}</strong>
          </div>
        )}
        {anyCredit && (
          <div>
            <span className="usage-label">At this rate</span>
            <strong className="num">{burn > 0 ? hoursLeft(credit / burn) : 'nothing billing'}</strong>
          </div>
        )}
        <div>
          <span className="usage-label">Spent on these servers</span>
          <strong className="num" title="Estimated from each server's hourly price since it was created; the provider's bill is what counts">
            about {money(spent)}
          </strong>
        </div>
      </div>
      {kinds.length > 1 || accounts.length ? (
        <ul className="usage-accounts">
          {kinds.map(k => {
            const a = accounts.find(x => x.kind === k);
            const b = burnOf(k);
            const empty = a?.credit != null && b > 0 && a.credit / b < 3;
            return (
              <li key={k} className={empty ? 'is-low' : undefined}>
                <span className="usage-provider">{a?.label ?? providerNames[k] ?? k}</span>
                <span className="num">{a?.credit != null ? `${money(a.credit)} credit` : 'credit not reported'}</span>
                <span className="num muted">{b > 0 ? `${perHour(b)} now` : 'nothing billing'}</span>
                {a?.credit != null && b > 0 && <span className={`num${empty ? ' usage-low' : ' muted'}`}>{hoursLeft(a.credit / b)}</span>}
              </li>
            );
          })}
        </ul>
      ) : null}
    </section>
  );
}
