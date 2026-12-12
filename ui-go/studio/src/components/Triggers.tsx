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
export function triggersFrom(x: { limit_h?: number; limit_action?: TriggerAction; idle_min?: number; idle_action?: TriggerAction; stall_min?: number; stall_stop?: boolean }): TriggerValue {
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
 *
 * One row each: off, it says in a line what it does; on, its settings sit on
 * the same row and the fine print goes under it.
 */
export function Triggers({ value, onChange, actionsOff, why }: { value: TriggerValue; onChange: (v: TriggerValue) => void; actionsOff?: boolean; why?: string }) {
  const set = (p: Partial<TriggerValue>) => onChange({ ...value, ...p });
  return (
    <div className="trigger-list">
      <Row
        name="Time limit"
        on={value.limitH > 0}
        disabled={actionsOff}
        onToggle={on => set({ limitH: on ? START.limitH : 0 })}
        off="Stop or delete it after a set time, whatever is running."
        note="Warns 10 minutes ahead. A delete becomes a stop while a run is going or its results are only on the server."
      >
        <ActionSelect value={value.limitAction} onChange={a => set({ limitAction: a })} label="Time limit action" />
        <span>after</span>
        <input className="num trigger-num" type="number" min={0.5} max={720} step={0.5} value={value.limitH} onChange={e => set({ limitH: num(e.target.value, 720) || 0.5 })} aria-label="Hours" />
        <span>hours</span>
      </Row>
      <Row
        name="When idle"
        on={value.idleMin > 0}
        disabled={actionsOff}
        onToggle={on => set({ idleMin: on ? START.idleMin : 0 })}
        off="Stop or delete it when you've left it on with nothing to do."
        note="Idle: no run or transfer, no new output from a Generate engine (loading, downloading or making images), and the GPU under 5%. Results that are only on the server keep it up."
      >
        <ActionSelect value={value.idleAction} onChange={a => set({ idleAction: a })} label="Idle action" />
        <span>after</span>
        <input className="num trigger-num" type="number" min={5} max={10080} step={5} value={value.idleMin} onChange={e => set({ idleMin: num(e.target.value, 10080) || 5 })} aria-label="Minutes" />
        <span>idle minutes</span>
      </Row>
      <Row
        name="Stalled run"
        on={value.stallMin > 0}
        onToggle={on => set({ stallMin: on ? START.stallMin : 0, stallStop: on && value.stallStop })}
        off="Tell me when a run stops making progress: a hung run still bills."
        note={`Stuck: no new step and no new log output, so a download or start-up that is still printing is fine, and one that went silent counts.${value.stallStop ? ' The run ends, and When done sees it as failed.' : ''}`}
      >
        <span>no progress for</span>
        <input className="num trigger-num" type="number" min={5} max={10080} step={5} value={value.stallMin} onChange={e => set({ stallMin: num(e.target.value, 10080) || 5 })} aria-label="Minutes" />
        <span>minutes</span>
        <label className="check">
          <input type="checkbox" checked={value.stallStop} onChange={e => set({ stallStop: e.target.checked })} />
          and stop it
        </label>
      </Row>
      {actionsOff && why && <p className="trigger-why">{why}</p>}
    </div>
  );
}

function Row({
  name,
  on,
  disabled,
  onToggle,
  off,
  note,
  children,
}: {
  name: string;
  on: boolean;
  disabled?: boolean;
  onToggle: (on: boolean) => void;
  off: string;
  note?: string;
  children: React.ReactNode;
}) {
  return (
    <div className={`trigger-item${on ? ' is-on' : ''}`}>
      <label className="trigger-name check">
        <input type="checkbox" checked={on} disabled={disabled} onChange={e => onToggle(e.target.checked)} />
        {name}
      </label>
      {on ? <div className="trigger-row">{children}</div> : <span className="trigger-off">{off}</span>}
      {on && note && <small className="trigger-note">{note}</small>}
    </div>
  );
}
