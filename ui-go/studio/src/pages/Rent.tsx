// Rent a GPU: the Create a GPU server form as a full page (more room for the
// offer list, the price and Create stay at the bottom). The server that rents
// is the one serving this studio, else the one in use.
import { CreateGpuServer } from '../components/CreateGpuServer';
import { isHome } from '../lib/auth';
import { useStudio } from '../lib/context';
import { useMachines } from '../lib/machines';
import { go } from '../lib/route';

export function Rent() {
  const { servers, active } = useStudio();
  const owner = servers.find(s => !s.machine && isHome(s)) ?? (active && !active.machine ? active : null) ?? active ?? null;
  const tracked = useMachines(servers);
  return (
    <>
      <CreateGpuServer
        page
        owner={owner}
        onClose={() => go({ page: 'monitor' })}
        onCreated={(m, o) => tracked.put(o.id, m)}
        onGuide={kind => go({ page: 'templates', kind })}
        onAddServer={() => go({ page: 'monitor' })}
      />
    </>
  );
}
