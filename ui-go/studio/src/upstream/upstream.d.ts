// What the studio uses from upstream's job editor (ui-go/studio/upstream/entry.ts,
// compiled from ui/src and extensions_built_in at build time). Kept by hand
// so the studio's strict tsc never type-checks upstream's sources; the drift
// test (tests/upstream-drift.test.mjs) fails when upstream changes a shape
// the editor depends on.
declare module 'virtual:aitk-upstream' {
  import type { ReactNode } from 'react';
  // same shape as JobConfig in lib/api.ts (a relative import is not allowed here)
  export interface JobConfig {
    job: string;
    config: { name: string; process: Record<string, any>[] };
    meta?: Record<string, any>;
  }

  export interface ConfigDoc {
    title: ReactNode;
    description: ReactNode;
  }
  export interface SelectOption {
    readonly value: string;
    readonly label: string;
  }
  export interface GroupedSelectOption {
    readonly label: string;
    readonly options: SelectOption[];
  }
  export type SetConfig = (value: any, key: string) => void;

  export interface CustomModelSelectOption {
    type?: 'select';
    label: string;
    options: SelectOption[];
    getValue: (config: JobConfig) => string | undefined;
    onChange: (value: string, config: JobConfig, setJobConfig: SetConfig) => void;
    doc?: ConfigDoc;
  }
  export interface CustomModelCheckboxOption {
    type: 'checkbox';
    label: string;
    getValue: (config: JobConfig) => boolean;
    onChange: (value: boolean, config: JobConfig, setJobConfig: SetConfig) => void;
    doc?: ConfigDoc;
  }
  export type CustomModelOption = CustomModelSelectOption | CustomModelCheckboxOption;

  export interface SampleTag {
    title: string;
    type: 'text' | 'multiline' | 'number';
    full?: boolean;
  }
  export type SampleTags = Record<string, SampleTag>;

  export interface ModelArch {
    name: string;
    label: string;
    group: 'image' | 'instruction' | 'video' | 'experimental' | 'audio' | 'llm' | string;
    controls?: string[];
    isVideoModel?: boolean;
    hasMultiLinePrompts?: boolean;
    defaults?: Record<string, [unknown, unknown] | unknown[]>;
    disableSections?: string[];
    additionalSections?: string[];
    accuracyRecoveryAdapters?: Record<string, string>;
    sampleTags?: SampleTags;
    gateUrl?: string;
    modelNotes?: ReactNode;
    customModelSelectOptions?: CustomModelOption[];
    /** where it came from: extensions_built_in/<pkg> or extensions/<pkg> (studio addition) */
    source: string;
  }

  export interface JobTypeOption extends SelectOption {
    disableSections?: string[];
    onActivate?: (config: JobConfig) => JobConfig;
    onDeactivate?: (config: JobConfig) => JobConfig;
  }

  export const modelArchs: ModelArch[];
  export const archErrors: string[];
  export const quantizationOptions: SelectOption[];
  export const defaultQtype: string;
  export const jobTypeOptions: JobTypeOption[];
  export function groupModelOptions(archs: ModelArch[]): GroupedSelectOption[];

  export const defaultJobConfig: JobConfig;
  export const defaultDatasetConfig: Record<string, any>;
  export const defaultSliderConfig: Record<string, any>;
  export const defaultCompileOptions: Record<string, any>;
  export function migrateJobConfig(c: JobConfig): JobConfig;
  export function handleModelArchChange(archs: ModelArch[], currentArch: string, newArch: string, config: JobConfig, set: SetConfig): void;
  export function setNestedValue<T>(obj: T, value: unknown, path?: string): T;
  export function tagsToObj(s: string): Record<string, any>;
  export function objToTags(o: Record<string, any>): string;
  export function getDoc(key: string | null | undefined): ConfigDoc | null;

  // ---- Generate (ui/src/app/generate, ui/src/utils/engineStream.ts) ----
  export type GenerateModality = 'image' | 'video' | 'audio';
  export interface GenerateDefaults {
    arch: string;
    label: string;
    group: string;
    modality: GenerateModality;
    model: Record<string, any>;
    sample: Record<string, any>;
    needsControlImage: boolean;
    sizeLocked: boolean;
    sampleTags?: SampleTags;
  }
  export function getGenerateDefaults(arch: ModelArch): GenerateDefaults;
  export const defaultInferenceJobConfig: JobConfig;
  export interface EngineFrame {
    header: any;
    payload: Uint8Array;
  }
  export interface PreviewInfo {
    format: string;
    channels: number;
    dims: number;
    spatial: number;
    temporal: number;
    reshape: string | null;
    factors: number[][];
    bias: number[] | null;
  }
  export interface LatentImage {
    width: number;
    height: number;
    frames: number;
    frameData: Uint8ClampedArray[];
  }
  export function readEngineFrames(response: Response, onFrame: (f: EngineFrame) => void, signal?: AbortSignal): Promise<void>;
  export function payloadToFloat32(header: any, payload: Uint8Array): Float32Array;
  export function latentToImage(header: any, data: Float32Array, preview: PreviewInfo | null): LatentImage | null;
}
