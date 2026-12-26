import { Check, Play } from 'lucide-react';
import { focalPosition, type GalleryItem } from '../lib/collection';

/** A grid of gallery images: click opens one, or ticks it while picking. */
export function ImageGrid(p: {
  items: GalleryItem[];
  src(it: GalleryItem): string;
  picking?: boolean;
  picked?: string[];
  onToggle?(id: string): void;
  onOpen?(it: GalleryItem): void;
  /** a small mark on a thumbnail (e.g. "cover") */
  badge?(it: GalleryItem): string | null;
}) {
  return (
    <ul className="img-grid">
      {p.items.map(it => {
        const on = !!p.picked?.includes(it.id);
        const badge = p.badge?.(it);
        const pos = focalPosition(it);
        return (
          <li key={it.id}>
            <button
              type="button"
              className={`img-cell${on ? ' is-picked' : ''}`}
              title={it.prompt || undefined}
              aria-pressed={p.picking ? on : undefined}
              onClick={() => (p.picking ? p.onToggle?.(it.id) : p.onOpen?.(it))}
            >
              {it.kind === 'video' ? (
                <>
                  <video src={p.src(it)} muted preload="metadata" />
                  <Play className="img-cell-play" size={16} />
                </>
              ) : (
                <img src={p.src(it)} alt={it.prompt} style={pos ? { objectPosition: pos } : undefined} loading="lazy" draggable={false} />
              )}
              {p.picking && <span className="img-cell-tick">{on && <Check size={12} />}</span>}
              {badge && <span className="img-cell-badge">{badge}</span>}
            </button>
          </li>
        );
      })}
    </ul>
  );
}
