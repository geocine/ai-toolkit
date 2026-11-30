// Templates: the one place for the manual setup per provider (the QuickPod
// template the studio launches from, or a server started by hand).
import { ProviderGuide } from '../components/ProviderGuide';
import { isHome } from '../lib/auth';
import { useStudio } from '../lib/context';
import type { ProviderKind } from '../lib/provisionTypes';
import { go } from '../lib/route';

export function Templates({ kind }: { kind?: ProviderKind }) {
  const { servers, active } = useStudio();
  const owner = servers.find(s => !s.machine && isHome(s)) ?? (active && !active.machine ? active : null) ?? active ?? null;
  return (
    <ProviderGuide
      page
      owner={owner}
      initial={kind ?? 'quickpod'}
      onClose={() => go({ page: 'monitor' })}
      onAddServer={() => go({ page: 'monitor', find: true })}
    />
  );
}
