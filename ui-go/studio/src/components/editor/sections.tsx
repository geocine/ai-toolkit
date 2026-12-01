// The job editor's sections: upstream's new-job form (ui/src/app/jobs/new/
// SimpleJob.tsx), card for card, with the same conditions and the same
// multi-key writes. Kept in upstream's order so a diff against SimpleJob.tsx
// after a rebase reads top to bottom; tests/upstream-drift.test.mjs checks the
// option lists and the config paths against it.
import { Copy, FlipHorizontal2, FlipVertical2, Info, Plus, SquareDashed, Wand2, X } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  defaultCompileOptions,
  defaultDatasetConfig,
  defaultQtype,
  objToTags,
  quantizationOptions,
  tagsToObj,
  type GroupedSelectOption,
  type ModelArch,
  type SampleTags,
  type SelectOption,
} from 'virtual:aitk-upstream';
import { Dialog } from '../Dialog';
import { AreaField, CheckField, CreatableField, Group, NumberField, RangeField, SelectField, TextField, useEditor, type Options } from './fields';
import { MediaPick } from './MediaPick';
import { EditorSection } from './Section';
import { clone, P } from './state';

export interface ArchView {
  arch: ModelArch | undefined;
  disabled: string[];
  has: (section: string) => boolean;
  isVideo: boolean;
  isAudio: boolean;
  isLlm: boolean;
}

export function archView(arch: ModelArch | undefined, disabled: string[]): ArchView {
  return {
    arch,
    disabled,
    has: s => !!arch?.additionalSections?.includes(s),
    isVideo: arch?.group === 'video',
    isAudio: arch?.group === 'audio',
    isLlm: arch?.group === 'llm',
  };
}

const useP0 = () => useEditor().cfg.config.process[0] as Record<string, any>;

// ---- upstream's inline option lists (SimpleJob.tsx) ----

export const optimizerOptions: SelectOption[] = [
  { value: 'adafactor', label: 'Adafactor' },
  { value: 'adam', label: 'Adam' },
  { value: 'adamw', label: 'AdamW' },
  { value: 'adamw8bit', label: 'AdamW8Bit' },
  { value: 'automagic', label: 'Automagic' },
  { value: 'automagic2', label: 'Automagic v2' },
  { value: 'automagic3', label: 'Automagic v3' },
  { value: 'automagic4', label: 'Automagic v4' },
  { value: 'prodigyopt', label: 'Prodigy' },
  { value: 'prodigy8bit', label: 'Prodigy8Bit' },
];
export const timestepTypeOptions: SelectOption[] = [
  { value: 'sigmoid', label: 'Sigmoid' },
  { value: 'linear', label: 'Linear' },
  { value: 'shift', label: 'Shift' },
  { value: 'weighted', label: 'Weighted' },
];
export const timestepBiasOptions: SelectOption[] = [
  { value: 'balanced', label: 'Balanced' },
  { value: 'content', label: 'High Noise' },
  { value: 'style', label: 'Low Noise' },
];
export const lossTypeOptions: SelectOption[] = [
  { value: 'mse', label: 'Mean Squared Error' },
  { value: 'mae', label: 'Mean Absolute Error' },
  { value: 'wavelet', label: 'Wavelet' },
  { value: 'stepped', label: 'Stepped Recovery' },
];
export const targetTypeOptions: SelectOption[] = [
  { value: 'lora', label: 'LoRA' },
  { value: 'lokr', label: 'LoKr' },
];
export const lokrFactorOptions: SelectOption[] = [
  { value: '-1', label: 'Auto' },
  { value: '4', label: '4' },
  { value: '8', label: '8' },
  { value: '16', label: '16' },
  { value: '32', label: '32' },
];
export const saveDtypeOptions: SelectOption[] = [
  { value: 'bf16', label: 'BF16' },
  { value: 'fp16', label: 'FP16' },
  { value: 'fp32', label: 'FP32' },
];
export const validationSigmaOptions: SelectOption[] = [
  { value: '0.5', label: '0.5' },
  { value: '1, 0.5', label: '1.0, 0.5' },
  { value: '1, 0.66, 0.33', label: '1.0, 0.66, 0.33' },
  { value: '1, 0.75, 0.5, 0.25', label: '1.0, 0.75, 0.5, 0.25' },
];
export const captionExtOptions: SelectOption[] = [
  { value: 'txt', label: 'txt' },
  { value: 'json', label: 'json' },
  { value: 'caption', label: 'caption' },
];
export const samplerOptions: SelectOption[] = [
  { value: 'flowmatch', label: 'FlowMatch' },
  { value: 'ddpm', label: 'DDPM' },
];
export const resolutionChoices = [256, 512, 768, 1024, 1280, 1328, 1536, 2048];

/** The transformer quantization list, grouped when the arch ships accuracy recovery adapters. */
function transformerQuantOptions(arch: ModelArch | undefined): Options {
  const ara = Object.entries(arch?.accuracyRecoveryAdapters ?? {});
  if (!ara.length) return quantizationOptions;
  const groups: GroupedSelectOption[] = [
    { label: 'Standard', options: [quantizationOptions[0], quantizationOptions[1]] },
    { label: 'Accuracy Recovery Adapters', options: ara.map(([label, value]) => ({ value, label })) },
  ];
  if (quantizationOptions.length > 2) groups.push({ label: 'Additional Quantization Options', options: quantizationOptions.slice(2) });
  return groups;
}

// ---- sections ----

export function JobSection({ v }: { v: ArchView }) {
  return (
    <EditorSection id="job">
      <TextField required label="Training name" path="config.name" docKey="config.name" placeholder="Enter training name" emptyAs="" />
      {!v.disabled.includes('trigger_word') && <TextField required label="Trigger word" path={`${P}trigger_word`} docKey="config.process[0].trigger_word" emptyAs={null} />}
    </EditorSection>
  );
}

export function ModelSection({ v, archOptions, onArch, notInBundle }: { v: ArchView; archOptions: Options; onArch: (to: string) => void; notInBundle: string | null }) {
  const e = useEditor();
  const p = useP0();
  const a = v.arch;
  const [notes, setNotes] = useState(false);
  const [gate, setGate] = useState(false);
  return (
    <EditorSection id="model">
      <SelectField label="Model architecture" path={`${P}model.arch`} options={archOptions} onChange={onArch} wide />
      {notInBundle && <div className="ed-note ed-wide">{notInBundle}</div>}
      <TextField required label="Name or path" path={`${P}model.name_or_path`} docKey="config.process[0].model.name_or_path" emptyAs={null} wide />
      {v.has('model.model_kwargs.instruction') && (
        <AreaField required label="LLM prompt" path={`${P}model.model_kwargs.instruction`} docKey="model.model_kwargs.instruction" rows={2} placeholder="Describe this in detail." wide />
      )}
      {v.has('model.assistant_lora_path') && (
        <TextField label="Training adapter path" path={`${P}model.assistant_lora_path`} docKey="config.process[0].model.assistant_lora_path" emptyAs={undefined} wide />
      )}
      {v.has('model.unconditional_lora_path') && (
        <TextField label="Unconditional adapter path" path={`${P}model.unconditional_lora_path`} docKey="config.process[0].model.unconditional_lora_path" emptyAs={undefined} wide />
      )}
      {a?.customModelSelectOptions?.map(o =>
        o.type === 'checkbox' ? (
          <CheckField key={o.label} label={o.label} path={`${P}model.model_kwargs`} doc={o.doc} checked={!!o.getValue(e.cfg)} onChange={val => o.onChange(val, e.cfg, e.set)} />
        ) : (
          <SelectField key={o.label} label={o.label} path={`${P}model.model_kwargs`} doc={o.doc} options={o.options} value={o.getValue(e.cfg) ?? ''} onChange={val => o.onChange(val, e.cfg, e.set)} />
        ),
      )}
      {(a?.modelNotes || a?.gateUrl) && (
        <div className="ed-wide row">
          {a?.modelNotes && (
            <button type="button" className="btn btn-sm" onClick={() => setNotes(true)}>
              <Info size={14} /> Model notes
            </button>
          )}
          {a?.gateUrl && (
            <button type="button" className="btn btn-sm" onClick={() => setGate(true)}>
              <Info size={14} /> Gated on Hugging Face
            </button>
          )}
        </div>
      )}
      {notes && a?.modelNotes && (
        <Dialog title={`Notes: ${a.label}`} onClose={() => setNotes(false)}>
          <div className="up-prose">{a.modelNotes}</div>
        </Dialog>
      )}
      {gate && a?.gateUrl && (
        <Dialog title="Gated model" onClose={() => setGate(false)}>
          <div className="up-prose">
            <p>This model is gated on Hugging Face. Accept its terms on the model page before training:</p>
            <p>
              <a href={a.gateUrl} target="_blank" rel="noopener noreferrer">
                {a.gateUrl}
              </a>
            </p>
            <p>
              The GPU server also needs a Hugging Face{' '}
              <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noopener noreferrer">
                read token
              </a>
              : set HF_TOKEN in the launch profile or template.
            </p>
          </div>
        </Dialog>
      )}
      {v.has('model.low_vram') && <CheckField label="Low VRAM" path={`${P}model.low_vram`} />}
      {v.has('model.model_kwargs.kv_cache') && <CheckField label="KV cache" path={`${P}model.model_kwargs.kv_cache`} docKey="model.model_kwargs.kv_cache" />}
      {v.has('model.qie.match_target_res') && <CheckField label="Match target res" path={`${P}model.model_kwargs.match_target_res`} docKey="model.qie.match_target_res" />}
      {v.has('model.layer_offloading') && (
        <>
          <CheckField label="Layer offloading (experimental)" path={`${P}model.layer_offloading`} docKey="model.layer_offloading" />
          {p.model?.layer_offloading && (
            <>
              <RangeField
                label="Transformer offload"
                path={`${P}model.layer_offloading_transformer_percent`}
                min={0}
                max={100}
                unit="%"
                value={Math.round((p.model?.layer_offloading_transformer_percent ?? 1) * 100)}
                onChange={val => e.set(val * 0.01, `${P}model.layer_offloading_transformer_percent`)}
              />
              <RangeField
                label="Text encoder offload"
                path={`${P}model.layer_offloading_text_encoder_percent`}
                min={0}
                max={100}
                unit="%"
                value={Math.round((p.model?.layer_offloading_text_encoder_percent ?? 1) * 100)}
                onChange={val => e.set(val * 0.01, `${P}model.layer_offloading_text_encoder_percent`)}
              />
            </>
          )}
        </>
      )}
    </EditorSection>
  );
}

export function QuantizeSection({ v }: { v: ArchView }) {
  const e = useEditor();
  const m = useP0().model ?? {};
  const options = useMemo(() => transformerQuantOptions(v.arch), [v.arch]);
  return (
    <EditorSection id="quantize">
      <SelectField
        label="Transformer"
        path={`${P}model.qtype`}
        paths={[`${P}model.quantize`, `${P}model.qtype`]}
        options={options}
        value={m.quantize ? String(m.qtype ?? '') : ''}
        onChange={val => {
          e.set(val !== '', `${P}model.quantize`);
          e.set(val === '' ? defaultQtype : val, `${P}model.qtype`);
        }}
      />
      {!v.disabled.includes('model.quantize_te') && !v.isLlm && (
        <SelectField
          label="Text encoder"
          path={`${P}model.qtype_te`}
          paths={[`${P}model.quantize_te`, `${P}model.qtype_te`]}
          options={quantizationOptions}
          value={m.quantize_te ? String(m.qtype_te ?? '') : ''}
          onChange={val => {
            e.set(val !== '', `${P}model.quantize_te`);
            e.set(val === '' ? defaultQtype : val, `${P}model.qtype_te`);
          }}
        />
      )}
      {!v.isLlm && (
        <CheckField
          label="Compile model"
          path={`${P}model.compile`}
          paths={[`${P}model.compile`, ...Object.keys(defaultCompileOptions).map(k => `${P}model.${k}`)]}
          onChange={val => {
            e.set(val, `${P}model.compile`);
            for (const k in defaultCompileOptions) e.set(val ? defaultCompileOptions[k] : undefined, `${P}model.${k}`);
          }}
        />
      )}
    </EditorSection>
  );
}

export function MultistageSection() {
  return (
    <EditorSection id="multistage">
      <Group label="Stages to train" docKey="model.multistage">
        <CheckField label="High noise" path={`${P}model.model_kwargs.train_high_noise`} />
        <CheckField label="Low noise" path={`${P}model.model_kwargs.train_low_noise`} />
      </Group>
      <NumberField required label="Switch every" path={`${P}train.switch_boundary_every`} docKey="train.switch_boundary_every" min={1} placeholder="eg. 1" />
    </EditorSection>
  );
}

export function TargetSection({ v }: { v: ArchView }) {
  const e = useEditor();
  const n = useP0().network ?? {};
  const type = n.type ?? 'lora';
  return (
    <EditorSection id="target">
      <SelectField label="Target type" path={`${P}network.type`} options={targetTypeOptions} value={type} />
      {type === 'lokr' && (
        <SelectField
          label="LoKr factor"
          path={`${P}network.lokr_factor`}
          options={lokrFactorOptions}
          value={String(n.lokr_factor ?? -1)}
          onChange={val => e.set(parseInt(val, 10), `${P}network.lokr_factor`)}
        />
      )}
      {type === 'lora' && (
        <>
          <NumberField
            required
            label="Linear rank"
            path={`${P}network.linear`}
            paths={[`${P}network.linear`, `${P}network.linear_alpha`]}
            min={0}
            max={1024}
            placeholder="eg. 16"
            hint={n.linear_alpha != null && n.linear_alpha !== n.linear ? `Alpha is ${n.linear_alpha}, set apart from the rank: it stays as it is.` : undefined}
            onChange={val => {
              // upstream writes the rank to alpha too; an alpha set apart in YAML is left alone
              if (n.linear_alpha == null || n.linear_alpha === n.linear) e.set(val ?? undefined, `${P}network.linear_alpha`);
              e.set(val ?? undefined, `${P}network.linear`);
            }}
          />
          {!v.disabled.includes('network.conv') && (
            <NumberField
              label="Conv rank"
              path={`${P}network.conv`}
              paths={[`${P}network.conv`, `${P}network.conv_alpha`]}
              min={0}
              max={1024}
              placeholder="eg. 16"
              onChange={val => {
                if (n.conv_alpha == null || n.conv_alpha === n.conv) e.set(val ?? undefined, `${P}network.conv_alpha`);
                e.set(val ?? undefined, `${P}network.conv`);
              }}
            />
          )}
        </>
      )}
    </EditorSection>
  );
}

export function SliderSection() {
  return (
    <EditorSection id="slider">
      <TextField label="Target class" path={`${P}slider.target_class`} placeholder="eg. person" emptyAs="" />
      <TextField label="Positive prompt" path={`${P}slider.positive_prompt`} placeholder="eg. person who is happy" emptyAs="" />
      <TextField label="Negative prompt" path={`${P}slider.negative_prompt`} placeholder="eg. person who is sad" emptyAs="" />
      <TextField label="Anchor class" path={`${P}slider.anchor_class`} emptyAs="" />
    </EditorSection>
  );
}

export function SaveSection() {
  return (
    <EditorSection id="save">
      <SelectField label="Data type" path={`${P}save.dtype`} options={saveDtypeOptions} />
      <NumberField required label="Save every" path={`${P}save.save_every`} min={1} placeholder="eg. 250" />
      <NumberField required label="Max step saves to keep" path={`${P}save.max_step_saves_to_keep`} min={1} placeholder="eg. 4" />
    </EditorSection>
  );
}

export function TrainingSection({ v }: { v: ArchView }) {
  const e = useEditor();
  const t = useP0().train ?? {};
  return (
    <EditorSection id="training">
      <NumberField required label="Batch size" path={`${P}train.batch_size`} min={1} placeholder="eg. 4" />
      <NumberField required label="Gradient accumulation" path={`${P}train.gradient_accumulation`} min={1} placeholder="eg. 1" />
      <NumberField required label="Steps" path={`${P}train.steps`} min={1} placeholder="eg. 2000" />
      <SelectField label="Optimizer" path={`${P}train.optimizer`} options={optimizerOptions} />
      <NumberField required label="Learning rate" path={`${P}train.lr`} min={0} placeholder="eg. 0.0001" />
      <NumberField required label="Weight decay" path={`${P}train.optimizer_params.weight_decay`} min={0} placeholder="eg. 0.0001" />
      {!v.isLlm && (
        <>
          {!v.disabled.includes('train.timestep_type') && <SelectField label="Timestep type" path={`${P}train.timestep_type`} options={timestepTypeOptions} />}
          <SelectField label="Timestep bias" path={`${P}train.content_or_style`} options={timestepBiasOptions} />
          <SelectField label="Loss type" path={`${P}train.loss_type`} options={lossTypeOptions} />
          {v.has('train.audio_loss_multiplier') && (
            <NumberField
              label="Audio loss multiplier"
              path={`${P}train.audio_loss_multiplier`}
              docKey="train.audio_loss_multiplier"
              min={0}
              value={t.audio_loss_multiplier ?? 1.0}
              placeholder="eg. 1.0"
            />
          )}
        </>
      )}
      <Group label="EMA (exponential moving average)">
        <CheckField label="Use EMA" path={`${P}train.ema_config.use_ema`} />
      </Group>
      {t.ema_config?.use_ema && <NumberField label="EMA decay" path={`${P}train.ema_config.ema_decay`} min={0} placeholder="eg. 0.99" />}
      {!v.isLlm && (
        <Group label="Text encoder optimizations">
          {!v.disabled.includes('train.unload_text_encoder') && (
            <CheckField
              label="Unload TE"
              path={`${P}train.unload_text_encoder`}
              paths={[`${P}train.unload_text_encoder`]}
              docKey="train.unload_text_encoder"
              onChange={val => {
                e.set(val, `${P}train.unload_text_encoder`);
                if (val) e.set(false, `${P}train.cache_text_embeddings`);
              }}
            />
          )}
          <CheckField
            label="Cache text embeddings"
            path={`${P}train.cache_text_embeddings`}
            docKey="train.cache_text_embeddings"
            onChange={val => {
              e.set(val, `${P}train.cache_text_embeddings`);
              if (val) e.set(false, `${P}train.unload_text_encoder`);
            }}
          />
        </Group>
      )}
      {!(v.disabled.includes('train.diff_output_preservation') && v.disabled.includes('train.blank_prompt_preservation')) && (
        <Group label="Regularization">
          {!v.disabled.includes('train.diff_output_preservation') && (
            <CheckField
              label="Differential output preservation"
              path={`${P}train.diff_output_preservation`}
              docKey="train.diff_output_preservation"
              onChange={val => {
                e.set(val, `${P}train.diff_output_preservation`);
                if (val && t.blank_prompt_preservation) e.set(false, `${P}train.blank_prompt_preservation`);
              }}
            />
          )}
          {!v.disabled.includes('train.blank_prompt_preservation') && (
            <CheckField
              label="Blank prompt preservation"
              path={`${P}train.blank_prompt_preservation`}
              docKey="train.blank_prompt_preservation"
              onChange={val => {
                e.set(val, `${P}train.blank_prompt_preservation`);
                if (val && t.diff_output_preservation) e.set(false, `${P}train.diff_output_preservation`);
              }}
            />
          )}
        </Group>
      )}
      {!v.disabled.includes('train.diff_output_preservation') && t.diff_output_preservation && (
        <>
          <NumberField label="DOP loss multiplier" path={`${P}train.diff_output_preservation_multiplier`} min={0} placeholder="eg. 1.0" />
          <TextField label="DOP preservation class" path={`${P}train.diff_output_preservation_class`} placeholder="eg. woman" emptyAs="" />
        </>
      )}
      {!v.disabled.includes('train.blank_prompt_preservation') && t.blank_prompt_preservation && (
        <NumberField label="BPP loss multiplier" path={`${P}train.blank_prompt_preservation_multiplier`} min={0} value={t.blank_prompt_preservation_multiplier || 1.0} placeholder="eg. 1.0" />
      )}
      {!v.isLlm && (
        <Group label="Other">
          <CheckField
            label="Contrastive guidance loss"
            path={`${P}train.do_guidance_loss`}
            paths={[`${P}train.do_guidance_loss`, `${P}train.guidance_loss_target`]}
            docKey="train.do_guidance_loss"
            onChange={val => {
              if (val) {
                e.set(true, `${P}train.do_guidance_loss`);
                if (!t.guidance_loss_target) e.set(4.0, `${P}train.guidance_loss_target`);
              } else {
                e.set(undefined, `${P}train.do_guidance_loss`);
                e.set(undefined, `${P}train.guidance_loss_target`);
              }
            }}
          />
        </Group>
      )}
      {!v.isLlm && t.do_guidance_loss && (
        <NumberField label="Guidance loss target" path={`${P}train.guidance_loss_target`} docKey="train.guidance_loss_target" min={0} value={t.guidance_loss_target || 4.0} placeholder="eg. 3.0" />
      )}
    </EditorSection>
  );
}

export function ValidationSection() {
  const e = useEditor();
  const vc = useP0().train?.validation_config as
    { validation_items: { image_path: string; prompt: string }[]; resolution: number; validate_every_n_steps: number; validation_sigmas?: number[] } | undefined;
  const path = `${P}train.validation_config`;
  return (
    <EditorSection
      id="validation"
      toggle={{
        on: !!vc,
        label: 'Run validation',
        set: on => e.set(on ? { validation_items: [{ image_path: '', prompt: '' }], resolution: 1024, validate_every_n_steps: 1, validation_sigmas: [0.5] } : undefined, path),
      }}
    >
      {vc ? (
        <>
          <p className="muted ed-wide ed-prose">
            A stable loss check on a fixed set of images: each one is encoded once and predicted at the chosen sigmas with fixed seeds, so the logged val/loss compares across the run. Use images of
            the concept you train, but not images from the dataset.
          </p>
          <NumberField required label="Validate every" path={`${path}.validate_every_n_steps`} min={1} placeholder="eg. 10" />
          <NumberField required label="Validation resolution" path={`${path}.resolution`} min={64} placeholder="eg. 512" />
          <SelectField
            label="Validation sigmas"
            path={`${path}.validation_sigmas`}
            options={validationSigmaOptions}
            value={(vc.validation_sigmas ?? [1.0, 0.75, 0.5, 0.25]).join(', ')}
            onChange={val =>
              e.set(
                val.split(',').map(x => parseFloat(x)),
                `${path}.validation_sigmas`,
              )
            }
          />
          <div className="ed-wide ed-items">
            <span className="ed-items-label">Validation images ({vc.validation_items.length})</span>
            {vc.validation_items.map((item, i) => (
              <div key={i} className="ed-item">
                <MediaPick value={item.image_path || null} label="Add image" onChange={pth => e.set(pth ?? '', `${path}.validation_items[${i}].image_path`)} />
                <div className="ed-item-body">
                  <TextField label="Prompt" path={`${path}.validation_items[${i}].prompt`} placeholder="Enter prompt" emptyAs="" />
                </div>
                <RemoveButton
                  label="Remove this image"
                  onClick={() =>
                    e.set(
                      vc.validation_items.filter((_, j) => j !== i),
                      `${path}.validation_items`,
                    )
                  }
                />
              </div>
            ))}
            {!e.readOnly && (
              <button type="button" className="btn btn-sm" onClick={() => e.set([...vc.validation_items, { image_path: '', prompt: '' }], `${path}.validation_items`)}>
                <Plus size={14} /> Add validation image
              </button>
            )}
          </div>
        </>
      ) : (
        <p className="muted ed-wide">Off. A fixed loss check on held-out images, logged as val/loss.</p>
      )}
    </EditorSection>
  );
}

export function AdvancedSection() {
  const e = useEditor();
  const t = useP0().train ?? {};
  return (
    <EditorSection id="advanced">
      <CheckField
        label="Do differential guidance"
        path={`${P}train.do_differential_guidance`}
        paths={[`${P}train.do_differential_guidance`, `${P}train.differential_guidance_scale`]}
        docKey="train.do_differential_guidance"
        onChange={val => {
          e.set(val ? true : undefined, `${P}train.do_differential_guidance`);
          if (!val) e.set(undefined, `${P}train.differential_guidance_scale`);
          else if (t.differential_guidance_scale == null) e.set(3.0, `${P}train.differential_guidance_scale`);
        }}
      />
      {!!t.differential_guidance_scale && (
        <NumberField label="Differential guidance scale" path={`${P}train.differential_guidance_scale`} min={0} value={t.differential_guidance_scale || 3.0} placeholder="eg. 3.0" />
      )}
      <CheckField label="Pool datasets" path={`${P}train.pool_datasets`} docKey="train.pool_datasets" onChange={val => e.set(val ? true : undefined, `${P}train.pool_datasets`)} />
    </EditorSection>
  );
}

function RemoveButton({ label, onClick }: { label: string; onClick: () => void }) {
  const e = useEditor();
  if (e.readOnly) return null;
  return (
    <button type="button" className="btn btn-icon btn-ghost" aria-label={label} title={label} onClick={onClick}>
      <X size={16} />
    </button>
  );
}

export function DatasetsSection({ v, firstLocked }: { v: ArchView; firstLocked?: string }) {
  const e = useEditor();
  const p = useP0();
  const datasets: Record<string, any>[] = p.datasets ?? [];
  const dsOptions = (cur: string | null | undefined, blank: boolean) => {
    const opts: SelectOption[] = [...(blank ? [{ value: '', label: '(none)' }] : []), ...e.datasets];
    if (cur && !opts.some(o => o.value === cur)) opts.push({ value: cur, label: cur });
    return opts;
  };
  const add = () => {
    const nd: Record<string, any> = clone(defaultDatasetConfig);
    nd.controls = v.arch?.controls ?? [];
    for (const key in v.arch?.defaults ?? {}) {
      const marker = 'datasets[x].';
      const idx = key.indexOf(marker);
      if (idx !== -1) nd[key.slice(idx + marker.length)] = (v.arch!.defaults![key] as unknown[])[0];
    }
    e.set([...datasets, nd], `${P}datasets`);
  };
  return (
    <EditorSection id="datasets" summary={`${datasets.length} dataset${datasets.length === 1 ? '' : 's'}`}>
      {datasets.map((d, i) => {
        const dp = `${P}datasets[${i}]`;
        const pathField = (label: string, key: string, docKey?: string, blank = true) =>
          e.datasets.length ? (
            <SelectField label={label} path={`${dp}.${key}`} docKey={docKey} options={dsOptions(d[key], blank)} value={d[key] ?? ''} onChange={val => e.set(val === '' ? null : val, `${dp}.${key}`)} />
          ) : (
            <TextField label={label} path={`${dp}.${key}`} docKey={docKey} emptyAs={null} placeholder="Folder on the GPU server" />
          );
        return (
          <div key={i} className="ed-dataset ed-wide">
            <div className="ed-dataset-head">
              <strong>Dataset {i + 1}</strong>
              {i === 0 && firstLocked && <span className="muted">{firstLocked}</span>}
              {!e.readOnly && (
                <span className="row">
                  <button
                    type="button"
                    className="btn btn-icon btn-ghost"
                    title="Duplicate this dataset"
                    aria-label="Duplicate this dataset"
                    onClick={() => {
                      const next = [...datasets];
                      next.splice(i + 1, 0, clone(d));
                      e.set(next, `${P}datasets`);
                    }}
                  >
                    <Copy size={16} />
                  </button>
                  {!(i === 0 && firstLocked) && (
                    <RemoveButton
                      label="Remove this dataset"
                      onClick={() =>
                        e.set(
                          datasets.filter((_, j) => j !== i),
                          `${P}datasets`,
                        )
                      }
                    />
                  )}
                </span>
              )}
            </div>
            <div className="ed-grid">
              {pathField('Target dataset', 'folder_path', undefined, false)}
              {v.has('datasets.control_path') && pathField('Control dataset', 'control_path', 'datasets.control_path')}
              {v.has('datasets.multi_control_paths') && (
                <>
                  {pathField('Control dataset 1', 'control_path_1', 'datasets.multi_control_paths')}
                  {pathField('Control dataset 2', 'control_path_2', 'datasets.multi_control_paths')}
                  {pathField('Control dataset 3', 'control_path_3', 'datasets.multi_control_paths')}
                </>
              )}
              <NumberField label="LoRA weight" path={`${dp}.network_weight`} placeholder="eg. 1.0" />
              <NumberField label="Num repeats" path={`${dp}.num_repeats`} docKey="dataset.num_repeats" value={d.num_repeats || 1} placeholder="eg. 1" />
              <NumberField label="Batch size" path={`${dp}.batch_size`} min={1} allowEmpty placeholder={`${p.train?.batch_size ?? ''} (training batch size)`} />
              <TextField label="Default caption" path={`${dp}.default_caption`} placeholder="eg. A photo of a cat" emptyAs="" />
              <NumberField required label="Caption dropout rate" path={`${dp}.caption_dropout_rate`} docKey="datasets.caption_dropout_rate" min={0} placeholder="eg. 0.05" />
              <CreatableField label="Caption extension" path={`${dp}.caption_ext`} options={captionExtOptions} />
              {v.has('datasets.num_frames') && !d.auto_frame_count && <NumberField required label="Num frames" path={`${dp}.num_frames`} docKey="datasets.num_frames" min={1} placeholder="eg. 41" />}
              <Group label="Settings">
                <CheckField label="Cache latents" path={`${dp}.cache_latents_to_disk`} />
                <CheckField label="Is regularization" path={`${dp}.is_reg`} />
                {v.has('datasets.auto_frame_count') && <CheckField label="Auto frame count" path={`${dp}.auto_frame_count`} docKey="datasets.auto_frame_count" />}
                {v.has('datasets.do_i2v') && <CheckField label="Do I2V" path={`${dp}.do_i2v`} docKey="datasets.do_i2v" />}
                {(['do_audio', 'audio_normalize', 'audio_preserve_pitch'] as const).map(
                  k =>
                    v.has(`datasets.${k}`) && (
                      <CheckField
                        key={k}
                        label={{ do_audio: 'Do audio', audio_normalize: 'Audio normalize', audio_preserve_pitch: 'Audio preserve pitch' }[k]}
                        path={`${dp}.${k}`}
                        docKey={`datasets.${k}`}
                        onChange={val => e.set(val ? true : undefined, `${dp}.${k}`)}
                      />
                    ),
                )}
              </Group>
              {!v.isAudio && !v.isLlm && (
                <Group label="Flipping" docKey="datasets.flip">
                  <CheckField
                    label={
                      <>
                        Flip X <FlipHorizontal2 size={14} />
                      </>
                    }
                    path={`${dp}.flip_x`}
                  />
                  <CheckField
                    label={
                      <>
                        Flip Y <FlipVertical2 size={14} />
                      </>
                    }
                    path={`${dp}.flip_y`}
                  />
                </Group>
              )}
              {!v.isAudio && (
                <Group label="Resolutions">
                  <div className="ed-res">
                    {resolutionChoices.map(r => (
                      <CheckField
                        key={r}
                        label={String(r)}
                        path={`${dp}.resolution`}
                        checked={(d.resolution ?? []).includes(r)}
                        onChange={() => {
                          const cur: number[] = d.resolution ?? [];
                          e.set(cur.includes(r) ? cur.filter(x => x !== r) : [...cur, r], `${dp}.resolution`);
                        }}
                      />
                    ))}
                  </div>
                </Group>
              )}
            </div>
          </div>
        );
      })}
      {!e.readOnly && (
        <button type="button" className="btn btn-sm ed-wide" onClick={add}>
          <Plus size={14} /> Add dataset
        </button>
      )}
    </EditorSection>
  );
}

/** Upstream splits the arch's sample tags into rows of up to five, a "full" tag on its own row. */
function tagRows(tags: SampleTags): SampleTags[] {
  const rows: SampleTags[] = [];
  let row: SampleTags = {};
  for (const [k, tag] of Object.entries(tags)) {
    if ((tag.full && Object.keys(row).length) || Object.keys(row).length >= 5) {
      rows.push(row);
      row = {};
    }
    row[k] = tag;
    if (tag.full) {
      rows.push(row);
      row = {};
    }
  }
  if (Object.keys(row).length) rows.push(row);
  return rows;
}

export function SampleSection({ v, onUpsample, onBoxes }: { v: ArchView; onUpsample: () => void; onBoxes: (i: number) => void }) {
  const e = useEditor();
  const s = useP0().sample ?? {};
  const t = useP0().train ?? {};
  const samples: Record<string, any>[] = s.samples ?? [];
  const sp = `${P}sample`;
  const rows = v.arch?.sampleTags ? tagRows(v.arch.sampleTags) : null;
  /** a per-sample override: empty removes the key, as upstream does */
  const override = (i: number, key: string, raw: string, keep: RegExp, asString = false) => {
    const val = raw.replace(keep, '');
    if (val === '') {
      const next = clone(samples);
      delete next[i][key];
      e.set(next, `${sp}.samples`);
    } else if (asString) e.set(val, `${sp}.samples[${i}].${key}`);
    else if (!Number.isNaN(parseInt(val, 10))) e.set(parseInt(val, 10), `${sp}.samples[${i}].${key}`);
  };
  return (
    <EditorSection id="sample" summary={t.disable_sampling ? 'sampling off' : `every ${s.sample_every ?? '?'} steps · ${samples.length} prompts`}>
      <NumberField required label="Sample every" path={`${sp}.sample_every`} min={1} placeholder="eg. 250" />
      <NumberField required label="Sample start step" path={`${sp}.sample_start_step`} min={0} value={s.sample_start_step ?? 0} placeholder="eg. 0" />
      {!v.isLlm && (
        <>
          <SelectField label="Sampler" path={`${sp}.sampler`} options={samplerOptions} />
          <NumberField required label="Guidance scale" path={`${sp}.guidance_scale`} min={0} placeholder="eg. 1.0" />
          <NumberField required label="Sample steps" path={`${sp}.sample_steps`} min={1} placeholder="eg. 1" />
        </>
      )}
      {!v.isAudio && !v.isLlm && (
        <>
          <NumberField required label="Width" path={`${sp}.width`} min={0} placeholder="eg. 1024" />
          <NumberField required label="Height" path={`${sp}.height`} min={0} placeholder="eg. 1024" />
          {v.isVideo && (
            <>
              <NumberField required label="Num frames" path={`${sp}.num_frames`} min={0} placeholder="eg. 0" />
              <NumberField required label="FPS" path={`${sp}.fps`} min={0} placeholder="eg. 0" />
            </>
          )}
        </>
      )}
      {!v.isLlm && (
        <>
          <NumberField required label="Seed" path={`${sp}.seed`} min={0} placeholder="eg. 0" />
          {v.has('sample.duration') && <NumberField required label="Duration (seconds)" path={`${sp}.duration`} min={1} value={s.duration ?? 120} placeholder="eg. 120" />}
          <CheckField label="Walk seed" path={`${sp}.walk_seed`} />
        </>
      )}
      <Group label="Advanced sampling">
        <CheckField
          label="Skip first sample"
          path={`${P}train.skip_first_sample`}
          onChange={val => {
            e.set(val, `${P}train.skip_first_sample`);
            if (val) e.set(false, `${P}train.force_first_sample`);
          }}
        />
        <CheckField
          label="Force first sample"
          path={`${P}train.force_first_sample`}
          docKey="train.force_first_sample"
          onChange={val => {
            e.set(val, `${P}train.force_first_sample`);
            if (val) e.set(false, `${P}train.skip_first_sample`);
          }}
        />
        <CheckField
          label="Disable sampling"
          path={`${P}train.disable_sampling`}
          onChange={val => {
            e.set(val, `${P}train.disable_sampling`);
            if (val) e.set(false, `${P}train.force_first_sample`);
          }}
        />
      </Group>
      <div className="ed-wide ed-items">
        <div className="ed-items-head">
          <span className="ed-items-label">Sample prompts ({samples.length})</span>
          {v.has('ideogram_4_prompt') && !e.readOnly && (
            <button type="button" className="btn btn-sm" disabled={!samples.some(x => (x.prompt ?? '').trim())} onClick={onUpsample}>
              <Wand2 size={14} /> Upsample prompts
            </button>
          )}
        </div>
        {samples.map((sample, i) => {
          const tagged = rows ? tagsToObj(sample.prompt ?? '') : null;
          const setTag = (k: string, val: unknown) => e.set(objToTags({ ...tagged, [k]: val }), `${sp}.samples[${i}].prompt`);
          return (
            <div key={i} className="ed-item ed-sample">
              <div className="ed-item-body">
                {rows && tagged ? (
                  rows.map((row, ri) => (
                    <div key={ri} className="ed-tag-row">
                      {Object.entries(row).map(([k, tag]) =>
                        tag.type === 'multiline' ? (
                          <AreaField key={k} label={tag.title} path={`${sp}.samples[${i}].prompt`} value={tagged[k] ?? ''} onChange={val => setTag(k, val)} />
                        ) : tag.type === 'number' ? (
                          <NumberField key={k} label={tag.title} path={`${sp}.samples[${i}].prompt`} value={tagged[k] ?? null} onChange={val => setTag(k, val ?? '')} />
                        ) : (
                          <TextField key={k} label={tag.title} path={`${sp}.samples[${i}].prompt`} value={tagged[k] ?? ''} onChange={val => setTag(k, val)} />
                        ),
                      )}
                    </div>
                  ))
                ) : v.arch?.hasMultiLinePrompts ? (
                  <AreaField required label={`Prompt ${i + 1}`} path={`${sp}.samples[${i}].prompt`} placeholder="Enter prompt" />
                ) : (
                  <TextField required={!v.isLlm} label={`Prompt ${i + 1}`} path={`${sp}.samples[${i}].prompt`} placeholder={v.isLlm ? 'blank = LLM prompt' : 'Enter prompt'} emptyAs="" />
                )}
                {v.has('ideogram_4_prompt') && !e.readOnly && (
                  <div>
                    <button type="button" className="btn btn-sm" onClick={() => onBoxes(i)}>
                      <SquareDashed size={14} /> Edit caption and boxes
                    </button>
                  </div>
                )}
                <div className="ed-sample-overrides">
                  {!v.isAudio && !v.isLlm && (
                    <>
                      <TextField
                        label="Width"
                        path={`${sp}.samples[${i}].width`}
                        value={sample.width ? String(sample.width) : ''}
                        placeholder={`${s.width} (default)`}
                        onChange={val => override(i, 'width', val, /\D/g)}
                      />
                      <TextField
                        label="Height"
                        path={`${sp}.samples[${i}].height`}
                        value={sample.height ? String(sample.height) : ''}
                        placeholder={`${s.height} (default)`}
                        onChange={val => override(i, 'height', val, /\D/g)}
                      />
                    </>
                  )}
                  {!v.isLlm && (
                    <TextField
                      label="Seed"
                      path={`${sp}.samples[${i}].seed`}
                      value={sample.seed ? String(sample.seed) : ''}
                      placeholder={`${s.walk_seed ? (s.seed ?? 0) + i : s.seed} (default)`}
                      onChange={val => override(i, 'seed', val, /\D/g)}
                    />
                  )}
                  <TextField
                    label="LoRA scale"
                    path={`${sp}.samples[${i}].network_multiplier`}
                    value={sample.network_multiplier ? String(sample.network_multiplier) : ''}
                    placeholder="1.0 (default)"
                    onChange={val => override(i, 'network_multiplier', val, /[^0-9.-]/g, true)}
                  />
                </div>
                {v.has('datasets.multi_control_paths') && (
                  <div className="ed-ctrl-row">
                    {['ctrl_img_1', 'ctrl_img_2', 'ctrl_img_3'].map((k, ci) => (
                      <MediaPick
                        key={k}
                        label={`Control image ${ci + 1}`}
                        value={sample[k] ?? null}
                        onChange={pth => {
                          if (pth) e.set(pth, `${sp}.samples[${i}].${k}`);
                          else {
                            const next = clone(samples);
                            delete next[i][k];
                            e.set(next, `${sp}.samples`);
                          }
                        }}
                      />
                    ))}
                  </div>
                )}
                {v.has('sample.ctrl_img') && (
                  <MediaPick
                    label={v.isLlm ? 'Add media' : 'Control image'}
                    allowAudio={v.isLlm}
                    value={sample.ctrl_img ?? null}
                    onChange={pth => {
                      if (pth) e.set(pth, `${sp}.samples[${i}].ctrl_img`);
                      else {
                        const next = clone(samples);
                        delete next[i].ctrl_img;
                        e.set(next, `${sp}.samples`);
                      }
                    }}
                  />
                )}
              </div>
              <RemoveButton
                label={`Remove prompt ${i + 1}`}
                onClick={() =>
                  e.set(
                    samples.filter((_, j) => j !== i),
                    `${sp}.samples`,
                  )
                }
              />
            </div>
          );
        })}
        {!e.readOnly && (
          <button type="button" className="btn btn-sm" onClick={() => e.set([...samples, { prompt: '' }], `${sp}.samples`)}>
            <Plus size={14} /> Add prompt
          </button>
        )}
      </div>
    </EditorSection>
  );
}

/** Keys the form has no field for (logging, performance_log_every, extra trainer keys...). */
export function OtherSection({ paths, onYaml }: { paths: string[]; onYaml: () => void }) {
  if (!paths.length) return null;
  return (
    <EditorSection id="other" summary={`${paths.length} changed`}>
      <div className="ed-wide">
        <p className="muted">Changed keys this form has no field for. They train as written; edit them in YAML.</p>
        <ul className="ed-other">
          {paths.map(p => (
            <li key={p} className="mono">
              {p}
            </li>
          ))}
        </ul>
        <button type="button" className="btn btn-sm" onClick={onYaml}>
          Open YAML
        </button>
      </div>
    </EditorSection>
  );
}
