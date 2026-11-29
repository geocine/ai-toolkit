// Rent a GPU: the Create a GPU server form as a full page (more room for the
// offer list, the price and Create stay at the bottom). The server that rents
// is the one serving this studio, else the one in use.
import { useState } from 'react';
import { CreateGpuServer } from '../components/CreateGpuServer';
import { ProviderGuide } from '../components/ProviderGuide';
import { isHome } from '../lib/auth';
import { useStudio } from '../lib/context';
import { useMachines } from '../lib/machines';
import type { ProviderKind } from '../lib/provisionTypes';
import { go } from '../lib/route';

export function Rent() {
  const { servers, active } = useStudio();
  const owner = servers.find(s => !s.machine && isHome(s)) ?? (active && !active.machine ? active : null) ?? active ?? null;
  const tracked = useMachines(servers);
  const [guide, setGuide] = useState<{ kind?: ProviderKind } | null>(null);
  return (
    <>
      <CreateGpuServer
        page
        owner={owner}
        onClose={() => go({ page: 'monitor' })}
        onCreated={(m, o) => tracked.put(o.id, m)}
        onGuide={kind => setGuide({ kind })}
        onAddServer={() => go({ page: 'monitor' })}
      />
      {guide && <ProviderGuide owner={owner} initial={guide.kind} onClose={() => setGuide(null)} onAddServer={() => go({ page: 'monitor' })} />}
    </>
  );
}
