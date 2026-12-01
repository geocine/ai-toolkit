// Model archs a GPU server's ai-toolkit knows but this studio build does not
// (a newer upstream on the server, or the user's own extensions/ package).
// They come from GET /v1/templates as data only: defaults and sections, never
// code, so the editor can switch to them but has no notes or custom options.
import { modelArchs, type ModelArch } from 'virtual:aitk-upstream';
import { get, type Server } from './api';

interface CatalogArch {
  name: string;
  label: string;
  group: string;
  defaults: Record<string, unknown[]> | null;
  disable_sections: string[] | null;
  additional_sections: string[] | null;
  controls: string[] | null;
  is_video_model: boolean;
}

export async function serverArchs(s: Server): Promise<ModelArch[]> {
  const c = await get<{ archs: CatalogArch[] }>(s, '/v1/templates');
  const known = new Set(modelArchs.map(a => a.name));
  return c.archs
    .filter(a => !known.has(a.name))
    .map(a => ({
      name: a.name,
      label: `${a.label} (from the server)`,
      group: a.group,
      defaults: a.defaults ?? {},
      disableSections: a.disable_sections ?? [],
      additionalSections: a.additional_sections ?? [],
      controls: a.controls ?? [],
      isVideoModel: a.is_video_model,
      source: 'server',
    }));
}
