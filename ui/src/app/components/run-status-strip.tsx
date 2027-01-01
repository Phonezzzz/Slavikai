import { deriveComputerStatus } from '../../features/workspace/computer-status';
import type {
  AutoState,
  PlanEnvelope,
  SessionMode,
  TaskExecutionState,
  UiDecision,
} from '../types';
import { StatusBadge } from './ui/status-badge';
import { useCurrentAutoTask } from '../current-auto-task';

type RunStatusStripProps = {
  mode: SessionMode;
  activePlan: PlanEnvelope | null;
  activeTask: TaskExecutionState | null;
  autoState: AutoState | null;
  decision: UiDecision | null;
  sessionId?: string | null;
  sessionHeader?: string;
  generationActive?: boolean;
  generationCancelling?: boolean;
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
  sessionId = null, sessionHeader = 'X-Slavik-Session',
  generationActive = false, generationCancelling = false,
}: RunStatusStripProps) {
  // The strip exists to show the auto run fact, including its terminal
  // state after the user leaves Auto mode: derive it as an auto fact,
  // not through the current mode (which would fall through to idle and
  // lose goal/terminal/error).
  const status = deriveComputerStatus({
    mode: autoState ? 'auto' : mode, activePlan, activeTask, autoState, decision,
  });
  const active = generationActive || autoState?.status === 'running'
    || autoState?.status === 'waiting_approval' || (decision?.status === 'pending');
  const readback = useCurrentAutoTask(sessionId, sessionHeader, mode === 'auto', active,
    JSON.stringify([autoState?.run_id, autoState?.status, decision?.id, decision?.status, generationCancelling]));
  const canonical = readback?.availability === 'verified' ? readback : null;
  if (sessionId && mode === 'auto' && !autoState && !generationActive && !canonical && readback === null) return null;
  if (canonical) {
    const label = {
      generation_active: 'Генерация активна', cancelling: 'Остановка…',
      waiting_approval: 'Ожидает подтверждения', recovery_required: 'Требуется восстановление',
      stop_requested: 'Запрошена остановка', unknown: 'Активность не подтверждена',
    }[canonical.activity];
    const limits = canonical.activity === 'waiting_approval' ? canonical.recorded_limits : null;
    return (
      <section aria-label="Статус работы" className="my-2 py-1 text-sm text-zinc-200">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-[13px] font-medium text-zinc-300">Работа агента</h2>
          <StatusBadge tone="neutral">{label}</StatusBadge>
          {canonical.run_state === 'recovery_required' ? <span className="text-xs text-zinc-500">Сохранённый Run</span> : null}
        </div>
        <p className="mt-2 max-h-24 overflow-y-auto whitespace-pre-wrap break-words text-xs text-zinc-300">{canonical.goal}</p>
        <p className="mt-1 text-xs text-zinc-400">{limits
          ? `На момент паузы: цикл модели ${limits.iteration}/${limits.max_iterations}, вызовы инструментов ${limits.tool_calls_used}/${limits.max_tool_calls ?? 'неизвестно'}`
          : 'Текущие лимиты не подтверждены.'}</p>
        {limits ? <p className="text-xs text-zinc-400">{`Записанные пределы: токены ${limits.max_model_tokens ?? 'неизвестно'}, файлы ${limits.max_files_touched ?? 'неизвестно'}, время ${limits.deadline_seconds === null ? 'неизвестно' : `${limits.deadline_seconds} с (исходное)`}`}</p> : null}
        {canonical.operation_approval ? (
          <p className="text-xs text-zinc-400">{{
            pending: 'Подтверждение операции: ожидается решения владельца (разрешение ещё не выдано)',
            expired: 'Подтверждение операции: срок запроса истёк',
            revoked: 'Подтверждение операции: запрос отозван',
            consumed: 'Подтверждение операции: одноразовое подтверждение использовано',
            stop_requested: 'Подтверждение операции: запрошена остановка',
            unknown: 'Подтверждение операции: состояние не подтверждено',
          }[canonical.operation_approval.status]}
            {canonical.operation_approval.tool ? ` · ${canonical.operation_approval.tool}` : ''}
            {canonical.operation_approval.expires_at
              ? ` · срок до ${canonical.operation_approval.expires_at}` : ''}</p>
        ) : null}
        <p className="text-xs text-zinc-500">Общие полномочия задачи не подтверждены.</p>
      </section>
    );
  }
  const unverified = sessionId && mode === 'auto' && (readback?.availability === 'unknown' || (active && readback === null));
  const goalMissing = autoState != null && !status.goal;
  return (
    <section
      aria-label="Статус работы"
      className="my-2 py-1 text-sm text-zinc-200"
    >
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="text-[13px] font-medium text-zinc-300">Работа агента</h2>
        <StatusBadge tone={unverified ? 'neutral' : status.tone}>{unverified ? 'Состояние не подтверждено' : status.label}</StatusBadge>
        {status.updatedAtLabel ? (
          <span className="text-xs text-zinc-500">{status.updatedAtLabel}</span>
        ) : null}
      </div>
      {unverified ? (
        <p role="status" className="mt-1 text-xs text-zinc-500">Текущий Run не подтверждён сервером.</p>
      ) : status.goal ? (
        <p className="mt-2 whitespace-pre-wrap text-xs text-zinc-300">{status.goal}</p>
      ) : goalMissing ? (
        <p role="alert" className="mt-2 text-xs text-amber-200">
          Цель работы сервером не указана.
        </p>
      ) : null}
      {!unverified && (status.stepLabel || status.detail) ? (
        <p className="mt-1 text-xs text-zinc-400">
          {[status.stepLabel, status.detail].filter(Boolean).join(' · ')}
        </p>
      ) : null}
    </section>
  );
}
