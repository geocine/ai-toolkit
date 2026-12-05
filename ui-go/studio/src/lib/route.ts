// Hash routes, so dist/ can be hosted as plain files anywhere.
import { useEffect, useState } from 'react';

export type Route =
  | { page: 'runs' }
  | { page: 'run'; id: string; on?: string } // on: serverKey of the GPU server the run is on; absent in older links
  | { page: 'new' }
  | { page: 'generate' }
  | { page: 'presets'; tab?: 'data'; edit?: string }
  | { page: 'lifecycle'; on?: string }
  | { page: 'storage' }
  | { page: 'secrets' }
  | { page: 'monitor'; find?: boolean }
  | { page: 'templates'; kind?: 'runpod' | 'vast' | 'quickpod' }
  | { page: 'datasets'; name?: string }
  | { page: 'notify' }
  | { page: 'profiles' }
  | { page: 'mcp' }
  | { page: 'rent' }
  | { page: 'servers'; create?: boolean };

export function parse(hash: string): Route {
  const [path, query = ''] = hash.replace(/^#\/?/, '').split('?', 2);
  const parts = path.split('/').filter(Boolean).map(decodeURIComponent);
  switch (parts[0]) {
    case 'runs':
      if (!parts[1]) return { page: 'runs' };
      return new URLSearchParams(query).get('on') ? { page: 'run', id: parts[1], on: new URLSearchParams(query).get('on')! } : { page: 'run', id: parts[1] };
    case 'generate':
      return { page: 'generate' };
    case 'new':
      return { page: 'new' };
    case 'presets':
      if (parts[1] === 'edit' && parts[2]) return { page: 'presets', edit: parts[2] };
      return parts[1] === 'data' ? { page: 'presets', tab: 'data' } : { page: 'presets' };
    case 'lifecycle':
      return new URLSearchParams(query).get('on') ? { page: 'lifecycle', on: new URLSearchParams(query).get('on')! } : { page: 'lifecycle' };
    case 'storage':
      return { page: 'storage' };
    case 'secrets':
      return { page: 'secrets' };
    case 'monitor':
      // ?find=1 opens "Find on your account" once (after a template guide)
      return new URLSearchParams(query).get('find') === '1' ? { page: 'monitor', find: true } : { page: 'monitor' };
    case 'datasets':
      return parts[1] ? { page: 'datasets', name: parts[1] } : { page: 'datasets' };
    case 'templates':
      return parts[1] === 'runpod' || parts[1] === 'vast' || parts[1] === 'quickpod' ? { page: 'templates', kind: parts[1] } : { page: 'templates' };
    case 'notify':
      return { page: 'notify' };
    case 'profiles':
      return { page: 'profiles' };
    case 'mcp':
      return { page: 'mcp' };
    case 'rent':
      return { page: 'rent' };
    case 'servers':
      // ?create=1 opens the create dialog once (Servers drops it from the hash)
      return new URLSearchParams(query).get('create') === '1' ? { page: 'servers', create: true } : { page: 'servers' };
  }
  return { page: 'runs' };
}

export function href(r: Route): string {
  if (r.page === 'run') return `#/runs/${encodeURIComponent(r.id)}${r.on ? `?on=${encodeURIComponent(r.on)}` : ''}`;
  if (r.page === 'lifecycle' && r.on) return `#/lifecycle?on=${encodeURIComponent(r.on)}`;
  if (r.page === 'presets' && r.edit) return `#/presets/edit/${encodeURIComponent(r.edit)}`;
  if (r.page === 'presets' && r.tab) return `#/presets/${r.tab}`;
  if (r.page === 'servers' && r.create) return '#/servers?create=1';
  if (r.page === 'monitor' && r.find) return '#/monitor?find=1';
  if (r.page === 'templates' && r.kind) return `#/templates/${r.kind}`;
  if (r.page === 'datasets' && r.name) return `#/datasets/${encodeURIComponent(r.name)}`;
  return `#/${r.page}`;
}

export function go(r: Route) {
  window.location.hash = href(r);
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parse(window.location.hash));
  useEffect(() => {
    const on = () => setRoute(parse(window.location.hash));
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  return route;
}
