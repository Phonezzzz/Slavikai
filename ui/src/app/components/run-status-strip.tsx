import { deriveComputerStatus } from '../../features/workspace/computer-status';
import type {
  AutoState,
  PlanEnvelope,
  SessionMode,
  TaskExecutionState,
  UiDecision,
} from '../types';
import { StatusBadge } from './ui/status-badge';

type RunStatusStripProps = {
  mode: SessionMode;
  activePlan: PlanEnvelope | null;
  activeTask: TaskExecutionState | null;
  autoState: AutoState | null;
  decision: UiDecision | null;
};

// Chat-lane view of the same derived run fact the workspace header
// shows: goal, current step/workers, terminal status and error stay
// visible without opening the workspace panel. Absent facts claim
// nothing; an empty goal on a present run is stated, not blank.
export function RunStatusStrip({
  mode,
  activePlan,
  activeTask,
  autoState,
  decision,
}: RunStatusStripProps) {
  // The strip exists to show the auto run fact, including its terminal
  // state after the user leaves Auto mode: derive it as an auto fact,
  // not through the current mode (which would fall through to idle and
  // lose goal/terminal/error).
  const status = deriveComputerStatus({
    mode: autoState ? 'auto' : mode, activePlan, activeTask, autoState, decision,
  });
  const goalMissing = autoState != null && !status.goal;
  return (
    <section
      aria-label="Статус работы"
      className="my-4 rounded-xl border border-zinc-700 bg-zinc-900 p-4 text-sm text-zinc-200"
    >
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="font-semibold">Работа агента</h2>
        <StatusBadge tone={status.tone}>{status.label}</StatusBadge>
        {status.updatedAtLabel ? (
          <span className="text-xs text-zinc-500">{status.updatedAtLabel}</span>
        ) : null}
      </div>
      {status.goal ? (
        <p className="mt-2 whitespace-pre-wrap text-xs text-zinc-300">{status.goal}</p>
      ) : goalMissing ? (
        <p role="alert" className="mt-2 text-xs text-amber-200">
          Цель работы сервером не указана.
        </p>
      ) : null}
      {status.stepLabel || status.detail ? (
        <p className="mt-1 text-xs text-zinc-400">
          {[status.stepLabel, status.detail].filter(Boolean).join(' · ')}
        </p>
      ) : null}
    </section>
  );
}
