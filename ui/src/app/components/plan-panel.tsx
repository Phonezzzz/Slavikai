import { useState } from 'react';
import type { ModeTransitionsContract, PlanEnvelope, SessionMode, TaskExecutionState } from '../types';
import {
  formatUpdatedAtLabel,
  UNCONFIRMED_PLAN_CANCEL_MESSAGE,
  type PlanCancelFact,
} from '../session-payload';

type PlanPanelProps = {
  mode: SessionMode;
  plan: PlanEnvelope | null;
  task: TaskExecutionState | null;
  modeTransitions: ModeTransitionsContract | null;
  planCancel?: PlanCancelFact | null;
  busy: boolean;
  cancelling: boolean;
  blocked: boolean;
  error: string | null;
  onDraft: (goal: string) => Promise<void> | void;
  onApprove: (plan: PlanEnvelope) => Promise<void> | void;
  onExecute: (plan: PlanEnvelope) => Promise<void> | void;
  onCancel: () => Promise<void> | void;
};
const statusLabels = {
  unknown: 'Статус неизвестен', draft: 'Черновик', approved: 'Согласован', running: 'Выполняется', completed: 'Завершён', failed: 'Ошибка', cancelled: 'Отменён',
};
const stepLabels = { unknown: 'Статус неизвестен', todo: 'Ожидает', doing: 'Выполняется', waiting_approval: 'Ждёт подтверждения', blocked: 'Заблокирован', done: 'Готово', failed: 'Ошибка' };
const buttonClass = 'rounded-full bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 transition-colors duration-150 hover:bg-zinc-700 disabled:cursor-not-allowed disabled:opacity-50';
const primaryButtonClass = 'rounded-full bg-zinc-100 px-3 py-1.5 text-xs font-medium text-zinc-900 transition-colors duration-150 hover:bg-white disabled:cursor-not-allowed disabled:opacity-50';

export function PlanPanel({ mode, plan, task, modeTransitions, planCancel, busy, cancelling, blocked, error, onDraft, onApprove, onExecute, onCancel }: PlanPanelProps) {
  const [goal, setGoal] = useState('');
  const running = plan?.status === 'running' || task?.status === 'running';
  // An unknown plan/task status may hide active work: no draft, approve or
  // execute until the server sends a recognisable state.
  const unknownState = plan?.status === 'unknown' || task?.status === 'unknown';
  // Unconfirmed plan stop: its own warning, distinct from the general
  // error. Shown only while the plan/task it names is still running;
  // a fact for a superseded plan/task (or a settled/not-attempted
  // fact) claims nothing here. An unreadable fact has no ids to bind
  // and stays visible while work runs (fail-closed, never settled).
  // A hashed id (the server's bounded form of an oversize plan/task
  // id) cannot be literal-compared with the raw workflow id here;
  // the server serves the fact only bound to the current execution,
  // so it likewise stays visible while work runs instead of the
  // warning vanishing for exactly the oversize ids it protects.
  const planCancelUnconfirmed = running && planCancel != null
    && (planCancel.state === 'unconfirmed' || planCancel.state === 'unknown')
    && (planCancel.planId === null || planCancel.planIdHashed
      || planCancel.planId === plan?.plan_id)
    && (planCancel.taskId === null || planCancel.taskIdHashed
      || planCancel.taskId === task?.task_id);
  const disabled = busy || blocked || running || unknownState;
  // An unreadable plan revision carries no binding fact: approving or
  // executing that exact plan version is fail-closed (cancel stays).
  const revisionUnknown = plan != null && plan.plan_revision_known === false;
  // A partially unreadable plan must not be approved or executed as if
  // the displayed content were the whole server plan (cancel/draft stay).
  const contentUnreadable = plan?.content_unreadable === true;
  const freshness = formatUpdatedAtLabel(task?.updated_at) ?? formatUpdatedAtLabel(plan?.updated_at);
  // Ignore a stale transitions snapshot whose currentMode no longer
  // matches the session mode (mode changed in another tab).
  const freshTransitions = modeTransitions && modeTransitions.currentMode === mode ? modeTransitions : null;
  const canExecute = plan?.status === 'approved' && (mode === 'act' || freshTransitions?.targets.act.allowed === true);
  const lists = plan ? [
    ['Входит в задачу', plan.scope_in], ['Вне задачи', plan.scope_out], ['Допущения', plan.assumptions],
    ['Нужны данные', plan.inputs_needed], ['Условия завершения', plan.exit_criteria],
  ] as const : [];
  return <section aria-label="Карточка плана" className="my-2 py-2 text-sm text-zinc-200">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h2 className="font-semibold">План задачи</h2>
      {plan ? <span role="status" className="text-xs text-zinc-400">{statusLabels[plan.status]} · {revisionUnknown ? 'Версия неизвестна' : `Версия ${plan.plan_revision}`}{freshness ? ` · ${freshness}` : ''}</span> : null}
    </div>
    {unknownState ? <p role="alert" className="mt-2 text-xs text-amber-200">Статус неизвестен: сервер прислал непонятное состояние плана или задачи, действия с планом недоступны.</p> : null}
    {planCancelUnconfirmed ? <p role="alert" className="mt-2 text-xs text-amber-200">{UNCONFIRMED_PLAN_CANCEL_MESSAGE}</p> : null}
    {contentUnreadable ? <p role="alert" className="mt-2 text-xs text-amber-200">Содержимое плана показано неполно: часть данных сервер прислал в нечитаемом виде, согласование и запуск недоступны.</p> : null}
    <p className="mt-2 text-xs text-zinc-400">Подготовка плана не запускает выполнение. Согласуйте показанный план, затем отдельно подтвердите запуск.</p>
    {plan ? <div className="mt-3 space-y-3 break-words">
      {plan.goal.trim()
        ? <p className="whitespace-pre-wrap">{plan.goal}</p>
        : <p role="alert" className="text-xs text-amber-200">Цель плана сервером не указана.</p>}
      {lists.map(([title, items]) => items.length ? <div key={title}>
        <h3 className="text-xs font-medium text-zinc-400">{title}</h3>
        <ul className="ml-5 list-disc text-xs">{items.map((item, index) => <li key={index}>{item}</li>)}</ul>
      </div> : null)}
      <ol className="space-y-2" aria-label="Шаги плана">{plan.steps.map((step, index) => <li key={step.step_id} className="border-l border-zinc-800 py-1 pl-3">
        <div className="flex flex-wrap justify-between gap-2"><span>{index + 1}. {step.title}</span><span className="text-xs text-zinc-400">{stepLabels[step.status]}</span></div>
        <p className="mt-1 whitespace-pre-wrap text-xs text-zinc-400">{step.description}</p>
        {step.allowed_tool_kinds.length ? <p className="mt-1 text-xs text-zinc-400">Действия: {step.allowed_tool_kinds.join(', ')}</p> : null}
        {step.acceptance_checks.length ? <ul className="mt-1 ml-5 list-disc text-xs">{step.acceptance_checks.map((check, i) => <li key={i}>{check}</li>)}</ul> : null}
        {step.details ? <p className="mt-1 whitespace-pre-wrap text-xs text-zinc-400">{step.details}</p> : null}
      </li>)}</ol>
      {plan.audit_log.length ? <details className="text-xs text-zinc-400"><summary>Результаты проверки</summary><pre className="mt-2 whitespace-pre-wrap break-all">{JSON.stringify(plan.audit_log, null, 2)}</pre></details> : null}
    </div> : null}
    {mode === 'plan' && !running ? <form className="mt-4 flex flex-wrap gap-2" onSubmit={(event) => { event.preventDefault(); if (goal.trim() && !disabled) void onDraft(goal.trim()); }}>
      <input aria-label="Цель плана" value={goal} onChange={(event) => setGoal(event.target.value)} disabled={disabled}
        placeholder={plan ? 'Цель нового плана' : 'Что нужно сделать?'} className="min-w-0 flex-1 rounded-full border-0 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-500 outline-none ring-1 ring-zinc-800 focus:ring-zinc-700" />
      <button type="submit" className={buttonClass} disabled={disabled || !goal.trim()}>Подготовить план</button>
    </form> : null}
    <div className="mt-3 flex flex-wrap gap-2">
      {plan?.status === 'draft' && mode === 'plan' ? <button type="button" className={primaryButtonClass} disabled={disabled || revisionUnknown || contentUnreadable} onClick={() => { void onApprove(plan); }}>Согласовать план</button> : null}
      {plan?.status === 'approved' ? <button type="button" className={primaryButtonClass} title={freshTransitions?.targets.act.message ?? undefined}
        disabled={disabled || revisionUnknown || contentUnreadable || !canExecute} onClick={() => { void onExecute(plan); }}>Выполнить план</button> : null}
      {running ? <button type="button" className={buttonClass} disabled={cancelling} onClick={() => { void onCancel(); }}>{cancelling ? 'Останавливаем…' : 'Остановить план'}</button> : null}
    </div>
    {error ? <p role="alert" className="mt-3 text-xs text-rose-300">{error}</p> : null}
  </section>;
}
