// Hash routes, so dist/ can be hosted as plain files anywhere.
import { useEffect, useState } from 'react';

export type Route =
  | { page: 'runs' }
  | { page: 'run'; id: string; on?: string } // on: serverKey of the GPU server the run is on; absent in older links
  | { page: 'saved'; remote: string; name: string } // a run kept on storage, after its GPU server is gone
  | { page: 'new' }
  | { page: 'generate'; lora?: string; stack?: string } // lora / stack: load from the collection once
  | { page: 'loras' }
  | { page: 'lora'; id: string }
  | { page: 'gallery' }
  | { page: 'presets'; edit?: string }
  | { page: 'lifecycle'; on?: string }
  | { page: 'storage' }
  | { page: 'secrets' }
  | { page: 'monitor'; find?: boolean }
  | { page: 'templates' }
  | { page: 'datasets'; name?: string }
  | { page: 'notify' }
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
    case 'saved':
      if (parts[1] && parts[2]) return { page: 'saved', remote: parts[1], name: parts[2] };
      return { page: 'runs' };
    case 'generate': {
      const sp = new URLSearchParams(query);
      if (sp.get('lora')) return { page: 'generate', lora: sp.get('lora')! };
      if (sp.get('stack')) return { page: 'generate', stack: sp.get('stack')! };
      return { page: 'generate' };
    }
    case 'loras':
      return parts[1] ? { page: 'lora', id: parts[1] } : { page: 'loras' };
    case 'gallery':
      return { page: 'gallery' };
    case 'new':
      return { page: 'new' };
    case 'presets':
      if (parts[1] === 'edit' && parts[2]) return { page: 'presets', edit: parts[2] };
      return { page: 'presets' };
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
      return { page: 'templates' };
    case 'notify':
      return { page: 'notify' };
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
  if (r.page === 'lora') return `#/loras/${encodeURIComponent(r.id)}`;
  if (r.page === 'generate' && r.lora) return `#/generate?lora=${encodeURIComponent(r.lora)}`;
  if (r.page === 'generate' && r.stack) return `#/generate?stack=${encodeURIComponent(r.stack)}`;
  if (r.page === 'saved') return `#/saved/${encodeURIComponent(r.remote)}/${encodeURIComponent(r.name)}`;
  if (r.page === 'lifecycle' && r.on) return `#/lifecycle?on=${encodeURIComponent(r.on)}`;
  if (r.page === 'presets' && r.edit) return `#/presets/edit/${encodeURIComponent(r.edit)}`;
  if (r.page === 'servers' && r.create) return '#/servers?create=1';
  if (r.page === 'monitor' && r.find) return '#/monitor?find=1';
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
