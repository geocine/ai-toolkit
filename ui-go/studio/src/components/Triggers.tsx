// The "when done" triggers besides the runs finishing: a time limit, an idle
// server and a stalled run (internal/lifecycle/triggers.go). One editor for
// creating a GPU server, launch profiles and a running server's When done.
import { Select } from './Select';

export type TriggerAction = 'stop' | 'destroy';

export interface TriggerValue {
  /** hours; 0 is off */
  limitH: number;
  limitAction: TriggerAction;
  /** minutes; 0 is off */
  idleMin: number;
  idleAction: TriggerAction;
  /** minutes; 0 is off */
  stallMin: number;
  stallStop: boolean;
}

export const noTriggers: TriggerValue = { limitH: 0, limitAction: 'stop', idleMin: 0, idleAction: 'stop', stallMin: 0, stallStop: false };

// what a trigger starts at when ticked
const START = { limitH: 10, idleMin: 30, stallMin: 30 };

/** The fields as the launch request, a profile and PATCH /v1/lifecycle name them. */
export function triggerFields(v: TriggerValue) {
  return {
    limit_h: v.limitH,
    limit_action: v.limitAction,
    idle_min: v.idleMin,
    idle_action: v.idleAction,
    stall_min: v.stallMin,
    stall_stop: v.stallStop,
  };
}

/** From a profile, a launch request or a lifecycle status (missing fields are off). */
export function triggersFrom(x: {
  limit_h?: number;
  limit_action?: TriggerAction;
  idle_min?: number;
  idle_action?: TriggerAction;
  stall_min?: number;
  stall_stop?: boolean;
}): TriggerValue {
  return {
    limitH: x.limit_h ?? 0,
    limitAction: x.limit_action ?? 'stop',
    idleMin: x.idle_min ?? 0,
    idleAction: x.idle_action ?? 'stop',
    stallMin: x.stall_min ?? 0,
    stallStop: x.stall_stop ?? false,
  };
}

/** How many AITK_WHEN_DONE_* variables a launch adds for them. */
export function triggerEnvCount(v: TriggerValue): number {
  return (v.limitH > 0 ? 2 : 0) + (v.idleMin > 0 ? 2 : 0) + (v.stallMin > 0 ? (v.stallStop ? 2 : 1) : 0) + (v.limitH > 0 || v.idleMin > 0 ? 1 : 0);
}

function num(s: string, max: number): number {
  const n = Number(s);
  return Number.isFinite(n) && n > 0 ? Math.min(n, max) : 0;
}

function ActionSelect({ value, onChange, disabled, label }: { value: TriggerAction; onChange: (v: TriggerAction) => void; disabled?: boolean; label: string }) {
  return (
    <Select value={value} onChange={e => onChange(e.target.value as TriggerAction)} disabled={disabled} aria-label={label} className="trigger-action">
      <option value="stop">Stop</option>
      <option value="destroy">Delete</option>
    </Select>
  );
}

/**
 * actionsOff: stopping or deleting is not possible here (QuickPod without
 * the key); why says so. The stall report still works.
 */
export function Triggers({ value, onChange, actionsOff, why }: { value: TriggerValue; onChange: (v: TriggerValue) => void; actionsOff?: boolean; why?: string }) {
  const set = (p: Partial<TriggerValue>) => onChange({ ...value, ...p });
  return (
    <div className="triggers">
      <div className="trigger">
        <label className="check">
          <input type="checkbox" checked={value.limitH > 0} disabled={actionsOff} onChange={e => set({ limitH: e.target.checked ? START.limitH : 0 })} />
          Time limit
        </label>
        {value.limitH > 0 && (
          <div className="trigger-row">
            <ActionSelect value={value.limitAction} onChange={a => set({ limitAction: a })} label="Time limit action" />
            <span>after</span>
            <input
              className="num trigger-num"
              type="number"
              min={0.5}
              max={720}
              step={0.5}
              value={value.limitH}
              onChange={e => set({ limitH: num(e.target.value, 720) || 0.5 })}
              aria-label="Hours"
            />
            <span>hours</span>
          </div>
        )}
        <small>Whatever is running. Warns 10 minutes ahead; a delete becomes a stop if a run is still going or its results are only on the server.</small>
      </div>

      <div className="trigger">
        <label className="check">
          <input type="checkbox" checked={value.idleMin > 0} disabled={actionsOff} onChange={e => set({ idleMin: e.target.checked ? START.idleMin : 0 })} />
          When idle
        </label>
        {value.idleMin > 0 && (
          <div className="trigger-row">
            <ActionSelect value={value.idleAction} onChange={a => set({ idleAction: a })} label="Idle action" />
            <span>after</span>
            <input
              className="num trigger-num"
              type="number"
              min={5}
              max={10080}
              step={5}
              value={value.idleMin}
              onChange={e => set({ idleMin: num(e.target.value, 10080) || 5 })}
              aria-label="Minutes"
            />
            <span>minutes with no run and the GPU under 5%</span>
          </div>
        )}
        <small>Catches a server left on after you stopped working. Results that are only on the server keep it up.</small>
      </div>

      <div className="trigger">
        <label className="check">
          <input type="checkbox" checked={value.stallMin > 0} onChange={e => set({ stallMin: e.target.checked ? START.stallMin : 0, stallStop: e.target.checked && value.stallStop })} />
          Stalled run
        </label>
        {value.stallMin > 0 && (
          <div className="trigger-row">
            <span>Tell me when a run is stuck on one step for</span>
            <input
              className="num trigger-num"
              type="number"
              min={5}
              max={10080}
              step={5}
              value={value.stallMin}
              onChange={e => set({ stallMin: num(e.target.value, 10080) || 5 })}
              aria-label="Minutes"
            />
            <span>minutes</span>
            <label className="check">
              <input type="checkbox" checked={value.stallStop} onChange={e => set({ stallStop: e.target.checked })} />
              and stop it
            </label>
          </div>
        )}
        <small>A hung run keeps billing without training. With a stop, the run ends; When done then sees it as failed.</small>
      </div>
      {actionsOff && why && <small className="field-hint">{why}</small>}
    </div>
  );
}
