// One section of the job editor: a card with its title, how many of its
// values differ from the baseline, an optional one-line summary, and a
// collapse toggle. The rail (JobEditor.tsx) scrolls to it by id.
import { ChevronDown } from 'lucide-react';
import { createContext, useContext, type ReactNode } from 'react';
import { SectionMatch, useEditor } from './fields';
import { sectionTitles, type SectionId } from './state';

export interface SectionsCtx {
  counts: Partial<Record<SectionId, number>>;
  collapsed: Set<SectionId>;
  toggle: (id: SectionId) => void;
}
export const Sections = createContext<SectionsCtx>({ counts: {}, collapsed: new Set(), toggle: () => {} });

export function EditorSection({
  id,
  summary,
  toggle,
  children,
}: {
  id: SectionId;
  summary?: ReactNode;
  /** a section that is itself on or off (validation): a switch in its header */
  toggle?: { on: boolean; label: string; set: (on: boolean) => void };
  children: ReactNode;
}) {
  const e = useEditor();
  const s = useContext(Sections);
  const title = sectionTitles[id];
  const q = e.query.trim().toLowerCase();
  const titleMatches = !!q && title.toLowerCase().includes(q);
  const filtering = !!q || e.changedOnly;
  const open = filtering || !s.collapsed.has(id);
  const n = s.counts[id] ?? 0;
  return (
    <section id={`ed-${id}`} className={`ed-section card${filtering ? ' is-filtering' : ''}`} aria-labelledby={`ed-${id}-title`}>
      <header className="ed-section-head">
        <button type="button" className="ed-section-toggle" aria-expanded={open} onClick={() => s.toggle(id)} disabled={filtering}>
          <ChevronDown size={16} className={open ? '' : 'is-closed'} />
          <h2 id={`ed-${id}-title`}>{title}</h2>
        </button>
        {n > 0 && <span className="badge tone-accent num">{n} changed</span>}
        {summary && <span className="muted ed-summary">{summary}</span>}
        {toggle && (
          <label className="check ed-section-switch">
            <input type="checkbox" checked={toggle.on} disabled={e.readOnly} onChange={ev => toggle.set(ev.target.checked)} />
            <span>{toggle.label}</span>
          </label>
        )}
      </header>
      {open && (
        <SectionMatch.Provider value={{ id, titleMatches }}>
          <div className="ed-grid">{children}</div>
        </SectionMatch.Provider>
      )}
    </section>
  );
}
