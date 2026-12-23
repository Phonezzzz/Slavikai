import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { PlanPanel } from '../components/plan-panel';
import {
  parseModeTransitions, parsePlanCancel, parsePlanEnvelope, parseTaskExecution,
  UNCONFIRMED_PLAN_CANCEL_MESSAGE,
} from '../session-payload';
import { SESSION_MODE_VALUES } from '../types';

afterEach(cleanup);
const plan = parsePlanEnvelope({ plan_id: 'P', plan_hash: 'H', plan_revision: 1, status: 'draft', goal: 'Проверить проект',
  scope_in: ['Файлы проекта'], scope_out: ['Deploy'], assumptions: ['Есть доступ к проекту'], inputs_needed: [],
  steps: [{ step_id: 'S', title: 'Прочитать файлы', description: 'Только выбранный проект', allowed_tool_kinds: ['read'], acceptance_checks: ['Найден README'], status: 'todo' }],
  exit_criteria: ['Отчёт готов'], created_at: '', updated_at: '' })!;
const transitions = parseModeTransitions({ current_mode: 'plan', targets: Object.fromEntries(SESSION_MODE_VALUES.map(mode => [mode, {
  allowed: mode === 'act', requires_confirm: mode === 'act', reason_code: null, message: null,
}])) });
const props = () => ({ mode: 'plan' as const, plan, task: null, modeTransitions: transitions, busy: false, cancelling: false,
  blocked: false, error: null, onDraft: vi.fn(), onApprove: vi.fn(), onExecute: vi.fn(), onCancel: vi.fn() });

it('shows the actual plan and approves only the displayed envelope without executing', () => {
  const p = props(); render(<PlanPanel {...p} />);
  expect(screen.getByText('Проверить проект')).toBeTruthy();
  expect(screen.getByText('Только выбранный проект')).toBeTruthy(); expect(screen.getByText('Deploy')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Согласовать план' }));
  expect(p.onApprove).toHaveBeenCalledWith(plan); expect(p.onExecute).not.toHaveBeenCalled();
});

it('executes only the displayed approved plan through the existing confirmation path', () => {
  const p = props(); const approved = { ...plan, status: 'approved' as const, plan_revision: 2 };
  render(<PlanPanel {...p} plan={approved} />);
  fireEvent.click(screen.getByRole('button', { name: 'Выполнить план' }));
  expect(p.onExecute).toHaveBeenCalledWith(approved); expect(p.onApprove).not.toHaveBeenCalled();
});

it('drafts a goal explicitly without chat dispatch', () => {
  const p = props(); render(<PlanPanel {...p} plan={null} />);
  fireEvent.change(screen.getByRole('textbox', { name: 'Цель плана' }), { target: { value: '  Новая цель  ' } });
  fireEvent.click(screen.getByRole('button', { name: 'Подготовить план' }));
  expect(p.onDraft).toHaveBeenCalledWith('Новая цель'); expect(p.onExecute).not.toHaveBeenCalled();
});

it('keeps cancellation available while execution or a confirmation request is busy', () => {
  const p = props(); const task = parseTaskExecution({ task_id: 'T', plan_id: 'P', plan_hash: 'H', status: 'running', current_step_id: 'S', started_at: '', updated_at: '' });
  const { rerender } = render(<PlanPanel {...p} mode="act" busy blocked plan={{ ...plan, status: 'running' }} task={task} />);
  fireEvent.click(screen.getByRole('button', { name: 'Остановить план' })); expect(p.onCancel).toHaveBeenCalledTimes(1);
  rerender(<PlanPanel {...p} mode="act" busy cancelling plan={{ ...plan, status: 'running' }} task={task} />);
  expect((screen.getByRole('button', { name: 'Останавливаем…' }) as HTMLButtonElement).disabled).toBe(true);
});

it('blocks approval and execution during a pending decision', () => {
  const p = props(); render(<PlanPanel {...p} blocked plan={{ ...plan, status: 'approved' }} />);
  fireEvent.click(screen.getByRole('button', { name: 'Выполнить план' })); expect(p.onExecute).not.toHaveBeenCalled();
});

it('does not execute from a stale transitions snapshot after a mode change elsewhere', () => {
  const p = props();
  const approved = { ...plan, status: 'approved' as const, plan_revision: 2 };
  const stale = parseModeTransitions({ current_mode: 'plan', targets: Object.fromEntries(SESSION_MODE_VALUES.map(mode => [mode, {
    allowed: mode === 'act', requires_confirm: mode === 'act', reason_code: null, message: null,
  }])) });
  render(<PlanPanel {...p} mode="ask" plan={approved} modeTransitions={stale} />);
  const button = screen.getByRole('button', { name: 'Выполнить план' }) as HTMLButtonElement;
  expect(button.disabled).toBe(true);
  fireEvent.click(button);
  expect(p.onExecute).not.toHaveBeenCalled();
});

it('shows the unconfirmed plan-stop warning separately and keeps cancel available', () => {
  const p = props();
  const task = parseTaskExecution({ task_id: 'T', plan_id: 'P', plan_hash: 'H', status: 'running', current_step_id: 'S', started_at: '', updated_at: '' });
  const unconfirmed = parsePlanCancel({
    attempted: true, settled: false, unconfirmed: true,
    plan_id: 'P', task_id: 'T', reason_code: 'settlement_timeout',
  });
  const { rerender } = render(<PlanPanel {...p} mode="act" plan={{ ...plan, status: 'running' }} task={task} planCancel={unconfirmed} />);
  expect(screen.getByText(UNCONFIRMED_PLAN_CANCEL_MESSAGE)).toBeTruthy();
  // The plan is still running and cancel can be repeated.
  const button = screen.getByRole('button', { name: 'Остановить план' }) as HTMLButtonElement;
  expect(button.disabled).toBe(false);
  fireEvent.click(button);
  expect(p.onCancel).toHaveBeenCalledTimes(1);
  // A settled fact shows no warning.
  const settled = parsePlanCancel({
    attempted: true, settled: true, unconfirmed: false,
    plan_id: 'P', task_id: 'T', reason_code: null,
  });
  rerender(<PlanPanel {...p} mode="act" plan={{ ...plan, status: 'running' }} task={task} planCancel={settled} />);
  expect(screen.queryByText(UNCONFIRMED_PLAN_CANCEL_MESSAGE)).toBeNull();
  // A fact for a superseded plan/task claims nothing here.
  const stale = parsePlanCancel({
    attempted: true, settled: false, unconfirmed: true,
    plan_id: 'OTHER', task_id: 'OTHER', reason_code: 'settlement_timeout',
  });
  rerender(<PlanPanel {...p} mode="act" plan={{ ...plan, status: 'running' }} task={task} planCancel={stale} />);
  expect(screen.queryByText(UNCONFIRMED_PLAN_CANCEL_MESSAGE)).toBeNull();
  // An unreadable fact stays visible while work runs (fail-closed).
  rerender(<PlanPanel {...p} mode="act" plan={{ ...plan, status: 'running' }} task={task} planCancel={parsePlanCancel('garbage')} />);
  expect(screen.getByText(UNCONFIRMED_PLAN_CANCEL_MESSAGE)).toBeTruthy();
  // A hashed fact identity (the server's bounded form of oversize
  // plan/task ids) cannot literal-match the raw workflow ids, but
  // the warning must not vanish for exactly those ids: it stays
  // visible while the oversize execution runs, and a settled
  // hashed fact still shows nothing.
  const hashedId = `sha256:${'b'.repeat(64)}`;
  const longPlan = { ...plan, plan_id: `plan-${'p'.repeat(5000)}`, status: 'running' as const };
  const longTask = parseTaskExecution({
    task_id: `task-${'t'.repeat(5000)}`, plan_id: longPlan.plan_id,
    plan_hash: 'H', status: 'running', current_step_id: 'S', started_at: '', updated_at: '',
  });
  const hashedUnconfirmed = parsePlanCancel({
    attempted: true, settled: false, unconfirmed: true,
    plan_id: hashedId, plan_id_hashed: true,
    task_id: hashedId, task_id_hashed: true,
    reason_code: 'settlement_timeout',
  });
  rerender(<PlanPanel {...p} mode="act" plan={longPlan} task={longTask} planCancel={hashedUnconfirmed} />);
  expect(screen.getByText(UNCONFIRMED_PLAN_CANCEL_MESSAGE)).toBeTruthy();
  const hashedSettled = parsePlanCancel({
    attempted: true, settled: true, unconfirmed: false,
    plan_id: hashedId, plan_id_hashed: true,
    task_id: hashedId, task_id_hashed: true, reason_code: null,
  });
  rerender(<PlanPanel {...p} mode="act" plan={longPlan} task={longTask} planCancel={hashedSettled} />);
  expect(screen.queryByText(UNCONFIRMED_PLAN_CANCEL_MESSAGE)).toBeNull();
  // The same canonical spelling without the marker is a literal id
  // for a different plan and claims nothing here.
  const literalHashedForm = parsePlanCancel({
    attempted: true, settled: false, unconfirmed: true,
    plan_id: hashedId, task_id: hashedId, reason_code: 'settlement_timeout',
  });
  rerender(<PlanPanel {...p} mode="act" plan={longPlan} task={longTask} planCancel={literalHashedForm} />);
  expect(screen.queryByText(UNCONFIRMED_PLAN_CANCEL_MESSAGE)).toBeNull();
});

it('chat generation busy and plan-cancel warning never block the plan stop', () => {
  const p = props();
  const task = parseTaskExecution({ task_id: 'T', plan_id: 'P', plan_hash: 'H', status: 'running', current_step_id: 'S', started_at: '', updated_at: '' });
  const unconfirmed = parsePlanCancel({
    attempted: true, settled: false, unconfirmed: true,
    plan_id: 'P', task_id: 'T', reason_code: 'settlement_timeout',
  });
  // busy carries the derived chat generationActive fact from App:
  // it disables draft/approve/execute, but the plan's own stop
  // stays available beside its unconfirmed warning.
  render(<PlanPanel {...p} mode="act" busy blocked plan={{ ...plan, status: 'running' }} task={task} planCancel={unconfirmed} />);
  expect(screen.getByText(UNCONFIRMED_PLAN_CANCEL_MESSAGE)).toBeTruthy();
  const button = screen.getByRole('button', { name: 'Остановить план' }) as HTMLButtonElement;
  expect(button.disabled).toBe(false);
  fireEvent.click(button);
  expect(p.onCancel).toHaveBeenCalledTimes(1);
});
