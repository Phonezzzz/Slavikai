import type {
  AutoState,
  PlanEnvelope,
  SessionMode,
  TaskExecutionState,
  UiDecision,
} from '../../app/types';
import { formatUpdatedAtLabel } from '../../app/session-payload';
import type { StatusTone } from '../../app/components/ui/status-badge';

export type ComputerRunStatus =
  | 'idle'
  | 'unknown'
  | 'plan_draft'
  | 'plan_approved'
  | 'planning'
  | 'running'
  | 'waiting_approval'
  | 'verifying'
  | 'completed'
  | 'failed'
  | 'cancelled';

export type ComputerStatus = {
  status: ComputerRunStatus;
  label: string;
  tone: StatusTone;
  isActive: boolean;
  goal: string | null;
  stepLabel: string | null;
  detail: string | null;
  updatedAtLabel: string | null;
};

const STATUS_META: Record<
  ComputerRunStatus,
  { label: string; tone: StatusTone; active: boolean }
> = {
  idle: { label: 'Нет активной работы', tone: 'neutral', active: false },
  // An unrecognised server status is shown as unknown, never as idle or
  // running: the run may still be active.
  unknown: { label: 'Статус неизвестен', tone: 'waiting', active: false },
  // A draft/approved plan is not active work yet.
  plan_draft: { label: 'Черновик плана', tone: 'neutral', active: false },
  plan_approved: { label: 'План согласован', tone: 'neutral', active: false },
  planning: { label: 'Планирование', tone: 'active', active: true },
  running: { label: 'Выполняется', tone: 'active', active: true },
  waiting_approval: { label: 'Ждёт подтверждения', tone: 'waiting', active: true },
  verifying: { label: 'Проверка результата', tone: 'active', active: true },
  completed: { label: 'Завершено', tone: 'success', active: false },
  failed: { label: 'Ошибка', tone: 'error', active: false },
  cancelled: { label: 'Отменено', tone: 'cancelled', active: false },
};

const AUTO_STATUS_MAP: Record<string, ComputerRunStatus> = {
  running: 'running',
  planning: 'planning',
  coding: 'running',
  merging: 'running',
  verifying: 'verifying',
  waiting_approval: 'waiting_approval',
  completed: 'completed',
  failed_conflict: 'failed',
  failed_verifier: 'failed',
  failed_worker: 'failed',
  failed_internal: 'failed',
  cancelled: 'cancelled',
};

const TASK_STATUS_MAP: Record<string, ComputerRunStatus> = {
  running: 'running',
  completed: 'completed',
  failed: 'failed',
  cancelled: 'cancelled',
};

const PLAN_STATUS_MAP: Record<string, ComputerRunStatus> = {
  draft: 'plan_draft',
  approved: 'plan_approved',
  running: 'running',
  completed: 'completed',
  failed: 'failed',
  cancelled: 'cancelled',
};

// Only coder statuses known to mean "actively working" count as active
// workers; failed/completed/unknown statuses must not inflate the count.
const ACTIVE_CODER_STATUSES = new Set([
  'running',
  'coding',
  'working',
  'in_progress',
  'active',
  'planning',
  'merging',
  'verifying',
]);

export const countActiveWorkers = (coders: Array<Record<string, unknown>>): number =>
  coders.filter(
    (coder) => coder && typeof coder === 'object'
      && typeof coder.status === 'string'
      && ACTIVE_CODER_STATUSES.has(coder.status),
  ).length;

function firstNonEmpty(...values: Array<string | null | undefined>): string | null {
  for (const value of values) {
    if (typeof value === 'string' && value.trim()) {
      return value.trim();
    }
  }
  return null;
}

function autoStepLabel(autoState: AutoState): string | null {
  switch (autoState.status) {
    case 'running':
      return 'Работа над задачей';
    case 'planning':
      return 'Планирование подхода';
    case 'coding': {
      const active = countActiveWorkers(autoState.coders);
      return active > 0 ? `Активных исполнителей: ${active}` : 'Работа над задачей';
    }
    case 'merging':
      return 'Объединение изменений';
    case 'verifying':
      return 'Проверка результата';
    case 'waiting_approval':
      return 'Запрошено подтверждение';
    case 'completed':
      return 'Работа завершена';
    case 'cancelled':
      return 'Отменено';
    default:
      return null;
  }
}

function planStepLabel(activePlan: PlanEnvelope): string | null {
  const activeStep = activePlan.steps.find(
    (step) => step.status === 'doing' || step.status === 'waiting_approval',
  );
  if (activeStep) {
    return `Шаг: ${activeStep.title || activeStep.step_id}`;
  }
  return activePlan.steps.length > 0 ? `Шагов в плане: ${activePlan.steps.length}` : null;
}

function buildStatus(
  status: ComputerRunStatus,
  goal: string | null,
  stepLabel: string | null,
  detail: string | null,
  updatedAt: string | null | undefined,
): ComputerStatus {
  const meta = STATUS_META[status];
  return {
    status,
    label: meta.label,
    tone: meta.tone,
    isActive: meta.active,
    goal,
    stepLabel,
    detail,
    updatedAtLabel: formatUpdatedAtLabel(updatedAt),
  };
}

export function deriveComputerStatus(input: {
  mode: SessionMode;
  activePlan: PlanEnvelope | null;
  activeTask: TaskExecutionState | null;
  autoState: AutoState | null;
  decision: UiDecision | null | undefined;
}): ComputerStatus {
  const { mode, activePlan, activeTask, autoState, decision } = input;

  if (decision && (decision.status === 'unknown' || decision.unreadable === true)) {
    return buildStatus(
      'unknown',
      firstNonEmpty(autoState?.goal, activePlan?.goal),
      null,
      'Решение есть, но нечитаемо; отправка заблокирована.',
      decision.updated_at,
    );
  }

  if (decision && decision.status === 'pending' && decision.blocking) {
    return buildStatus(
      'waiting_approval',
      firstNonEmpty(autoState?.goal, activePlan?.goal),
      firstNonEmpty(
        activePlan ? planStepLabel(activePlan) : null,
        autoState ? autoStepLabel(autoState) : null,
      ),
      decision.summary?.trim() || 'Решение требует вашего ответа.',
      decision.updated_at,
    );
  }

  // Any present-but-unknown run state wins over idle and over a known
  // sibling state: the unknown part may be the active one.
  if (autoState && autoState.status === 'unknown') {
    return buildStatus(
      'unknown',
      autoState.goal?.trim() || null,
      null,
      'Сервер прислал непонятный статус работы; она может ещё идти.',
      autoState.updated_at,
    );
  }
  if (activeTask && activeTask.status === 'unknown') {
    return buildStatus(
      'unknown',
      activePlan?.goal?.trim() || null,
      null,
      'Сервер прислал непонятный статус задачи; она может ещё идти.',
      activeTask.updated_at,
    );
  }
  if (activePlan && activePlan.status === 'unknown') {
    return buildStatus(
      'unknown',
      activePlan.goal?.trim() || null,
      planStepLabel(activePlan),
      'Сервер прислал непонятный статус плана.',
      activePlan.updated_at,
    );
  }
  if (mode === 'unknown' && !autoState && !activeTask && !activePlan) {
    return buildStatus('unknown', null, null, 'Режим работы неизвестен.', null);
  }

  if ((mode === 'auto' || mode === 'unknown') && autoState && autoState.status !== 'idle' && AUTO_STATUS_MAP[autoState.status]) {
    return buildStatus(
      AUTO_STATUS_MAP[autoState.status],
      autoState.goal?.trim() || null,
      autoStepLabel(autoState),
      autoState.error?.trim() || null,
      autoState.updated_at,
    );
  }

  if (activeTask && TASK_STATUS_MAP[activeTask.status]) {
    const step = activeTask.current_step_id
      ? `Шаг: ${activeTask.current_step_id}`
      : activePlan
        ? planStepLabel(activePlan)
        : null;
    return buildStatus(
      TASK_STATUS_MAP[activeTask.status],
      activePlan?.goal?.trim() || null,
      step,
      null,
      activeTask.updated_at,
    );
  }

  if (activePlan && PLAN_STATUS_MAP[activePlan.status]) {
    return buildStatus(
      PLAN_STATUS_MAP[activePlan.status],
      activePlan.goal?.trim() || null,
      planStepLabel(activePlan),
      null,
      activePlan.updated_at,
    );
  }

  return buildStatus('idle', null, null, null, null);
}
