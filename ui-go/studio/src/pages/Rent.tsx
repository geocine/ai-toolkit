// Rent a GPU: the Create a GPU server form as a full page (more room for the
// offer list, the price and Create stay at the bottom). The server that rents
// is the one serving this studio.
import { CreateGpuServer } from '../components/CreateGpuServer';
import { useStudio } from '../lib/context';
import { useMachines } from '../lib/machines';
import { go } from '../lib/route';

export function Rent() {
  const { servers, home: owner } = useStudio();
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
