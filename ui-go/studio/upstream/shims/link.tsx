// Shim for next/link. Upstream's model notes link to its own Settings page
// (/settings, for the models folder path), which the studio does not have:
// those render as plain text. Any other link opens in a new tab.
import type { ReactNode } from 'react';

export default function Link({ href, children, className: _c, ...rest }: { href: string; children?: ReactNode; className?: string; [k: string]: unknown }) {
  if (typeof href === 'string' && href.startsWith('/')) return <span className="up-deadlink">{children}</span>;
  return (
    <a href={href} target="_blank" rel="noopener noreferrer" {...rest}>
      {children}
    </a>
  );
}
