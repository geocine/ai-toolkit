import { X } from 'lucide-react';
import { useEffect, useRef, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

/** A modal dialog, portalled above the shell. Escape and the backdrop close it. */
export function Dialog({
  title,
  description,
  onClose,
  children,
  footer,
  wide,
  xl,
  terminal,
  inline,
}: {
  title: ReactNode;
  description?: ReactNode;
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
  wide?: boolean;
  /** wider still: a form that lists offers side by side (Create a GPU server) */
  xl?: boolean;
  /** a terminal window: wide, dark edge to edge, the body is the log */
  terminal?: boolean;
  /** A page instead of a modal: no backdrop, no focus trap, the footer sticks to the bottom. */
  inline?: boolean;
}) {
  const panel = useRef<HTMLDivElement>(null);
  const close = useRef(onClose);
  close.current = onClose;
  useEffect(() => {
    if (inline) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && close.current();
    window.addEventListener('keydown', onKey);
    const first = panel.current?.querySelector<HTMLElement>('input:not([type=checkbox]), select, textarea');
    (first ?? panel.current)?.focus();
    const prev = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      window.removeEventListener('keydown', onKey);
      document.body.style.overflow = prev;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  if (inline)
    return (
      <div ref={panel} className="dialog-inline" aria-label={typeof title === 'string' ? title : undefined}>
        <header className="page-head">
          <div className="page-head-main">
            <h1>{title}</h1>
            {description && <p className="page-desc">{description}</p>}
          </div>
        </header>
        <div className="dialog-inline-body">{children}</div>
        {footer && <footer className="dialog-foot dialog-inline-foot">{footer}</footer>}
      </div>
    );
  return createPortal(
    <div className="dialog-backdrop" onMouseDown={e => e.target === e.currentTarget && onClose()}>
      <div ref={panel} className={terminal ? 'dialog dialog-term' : xl ? 'dialog dialog-xl' : wide ? 'dialog dialog-wide' : 'dialog'} role="dialog" aria-modal="true" aria-label={typeof title === 'string' ? title : undefined} tabIndex={-1}>
        <header className="dialog-head">
          <div className="dialog-titles">
            <h2>{title}</h2>
            {description && <p className="dialog-desc">{description}</p>}
          </div>
          <button className="btn btn-ghost btn-icon" onClick={onClose} aria-label="Close">
            <X />
          </button>
        </header>
        <div className="dialog-body">{children}</div>
        {footer && <footer className="dialog-foot">{footer}</footer>}
      </div>
    </div>,
    document.body,
  );
}

/** A confirm dialog for destructive actions (filled danger lives only here). */
export function Confirm({
  title,
  children,
  confirm,
  onConfirm,
  onClose,
  busy,
  busyText,
}: {
  title: string;
  children: ReactNode;
  confirm: string;
  onConfirm: () => void;
  onClose: () => void;
  busy?: boolean;
  /** the button while busy, e.g. "Terminating…"; a line under the text says it too */
  busyText?: string;
}) {
  return (
    <Dialog
      title={title}
      onClose={onClose}
      footer={
        <>
          <button className="btn btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button className="btn btn-danger-fill" onClick={onConfirm} disabled={busy} aria-busy={busy || undefined}>
            {busy && <span className="btn-spin" aria-hidden />}
            {busy ? (busyText ?? `${confirm}…`) : confirm}
          </button>
        </>
      }
    >
      <div className="dialog-text">{children}</div>
    </Dialog>
  );
}
