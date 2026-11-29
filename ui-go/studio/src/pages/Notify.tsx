// Notifications: where the studio's server sends messages (ntfy, Discord,
// Telegram, Pushover, webhooks) and which events. Training runs on GPU
// servers, so each one gets a copy of these at launch ("Send its
// notifications where this server sends them"); a change here reaches the
// GPU servers created after it.
import { PageHeader } from '../components/ui';
import { isHome } from '../lib/auth';
import { useStudio } from '../lib/context';
import { Notifications } from './Lifecycle';

export function NotifyPage() {
  const { servers, active } = useStudio();
  // the server serving this studio (it creates the GPU servers), else the one in use
  const home = servers.find(s => !s.machine && isHome(s)) ?? active ?? null;
  return (
    <>
      <PageHeader
        title="Notifications"
        description={
          home?.machine
            ? `Sent by ${home.name} itself.`
            : 'Messages to your phone when runs start, save a sample, finish or fail. Every GPU server you create from now on gets a copy of these settings; ones already running keep what they had.'
        }
      />
      {home ? <Notifications key={home.id} server={home} title={false} /> : <p className="quiet-note">Add a server first.</p>}
    </>
  );
}
