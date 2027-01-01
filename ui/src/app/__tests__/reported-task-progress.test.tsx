import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import { Canvas } from '../components/canvas';
import { PlanPanel } from '../components/plan-panel';
import { parsePlanEnvelope, parseTaskExecution, parsePlanCancel, UNCONFIRMED_PLAN_CANCEL_MESSAGE } from '../session-payload';

beforeAll(() => { Element.prototype.scrollIntoView = vi.fn(); });
afterEach(cleanup);

const plan = parsePlanEnvelope({
  plan_id: 'P', plan_hash: 'H', plan_revision: 3, status: 'running', goal: 'Проверить проект',
  scope_in: ['Файлы проекта'], scope_out: ['Deploy'], assumptions: [], inputs_needed: [],
  steps: [
    { step_id: 'A', title: 'Прочитать проект', description: 'Проверка файлов', allowed_tool_kinds: ['read'], acceptance_checks: ['README'], status: 'done' },
    { step_id: 'B', title: 'Запустить тесты', description: 'Только разрешённая команда', allowed_tool_kinds: ['test'], acceptance_checks: ['Тесты'], status: 'waiting_approval' },
    { step_id: 'C', title: 'Подготовить отчёт', description: 'Сверка результата', allowed_tool_kinds: [], acceptance_checks: [], status: 'todo' },
  ],
  exit_criteria: ['Отчёт готов'], audit_log: [], created_at: '', updated_at: '',
})!;
const task = parseTaskExecution({
  task_id: 'T', plan_id: 'P', plan_hash: 'H', status: 'running', current_step_id: 'B', started_at: '', updated_at: '',
})!;
const props = () => ({
  mode: 'act' as const, plan, task, modeTransitions: null, busy: true, cancelling: false,
  blocked: true, error: null, onDraft: vi.fn(), onApprove: vi.fn(), onExecute: vi.fn(), onCancel: vi.fn(),
});

it('shows only last reported multi-step facts with details collapsed and existing STOP available', () => {
  const p = props();
  render(<PlanPanel {...p} />);
  const region = screen.getByRole('region', { name: 'Ход задачи' });
  expect(within(region).getByText('Проверить проект')).toBeTruthy();
  expect(within(region).getByText('По данным сервера: 1 из 3 шагов отмечены готовыми.')).toBeTruthy();
  expect(within(region).getByText(/Последний сообщённый шаг: Запустить тесты/)).toBeTruthy();
  const disclosure = within(region).getByText('Шаги и детали плана').closest('details')!;
  expect(disclosure.open).toBe(false);
  fireEvent.click(within(region).getByRole('button', { name: 'Остановить план' }));
  expect(p.onCancel).toHaveBeenCalledTimes(1);
  expect(p.onApprove).not.toHaveBeenCalled();
  expect(p.onExecute).not.toHaveBeenCalled();
  fireEvent.click(disclosure.querySelector('summary')!);
  expect(disclosure.open).toBe(true);
  expect(disclosure.querySelector('[aria-label="Шаги плана"]')?.textContent).toContain('Подготовить отчёт');
  expect(disclosure.textContent).toContain('Отчёт готов');
  fireEvent.click(disclosure.querySelector('summary')!);
  expect(disclosure.open).toBe(false);
});

it('does not invent a current step at admission and keeps unconfirmed STOP warning visible', () => {
  const p = props();
  render(<PlanPanel {...p} plan={{ ...plan, steps: plan.steps.map(step => ({ ...step, status: 'todo' })) }} task={{ ...task, current_step_id: null }} planCancel={parsePlanCancel({
    attempted: true, settled: false, unconfirmed: true, plan_id: 'P', task_id: 'T', reason_code: 'settlement_timeout',
  })} />);
  const region = screen.getByRole('region', { name: 'Ход задачи' });
  expect(within(region).getByText('В последнем отчёте сервер не указал шаг.')).toBeTruthy();
  expect(within(region).getByText(UNCONFIRMED_PLAN_CANCEL_MESSAGE)).toBeTruthy();
  expect((within(region).getByRole('button', { name: 'Остановить план' }) as HTMLButtonElement).disabled).toBe(false);
});

it('removes active progress on completion, unknown, mismatched and single-step states', () => {
  const p = props();
  const view = render(<PlanPanel {...p} />);
  expect(screen.getByRole('region', { name: 'Ход задачи' })).toBeTruthy();
  for (const override of [
    { plan: { ...plan, status: 'completed' as const }, task: { ...task, status: 'completed' as const } },
    { task: { ...task, plan_hash: 'OTHER' } },
    { task: { ...task, status: 'unknown' as const } },
    { task: { ...task, current_step_id: 'missing' } },
    { plan: { ...plan, content_unreadable: true } },
    { plan: { ...plan, plan_revision_known: false } },
    { task: { ...task, current_step_id: 'A' } },
    { plan: { ...plan, steps: [...plan.steps, { ...plan.steps[1], step_id: 'D', status: 'doing' as const }] } },
    { plan: { ...plan, steps: [...plan.steps, plan.steps[0]] } },
    { plan: { ...plan, steps: [plan.steps[0]] }, task: { ...task, current_step_id: 'A' } },
  ]) {
    view.rerender(<PlanPanel {...p} {...override} />);
    expect(screen.queryByRole('region', { name: 'Ход задачи' })).toBeNull();
  }
});

it('docks the one existing panel outside the scroll transcript, with no duplicate', () => {
  const p = props();
  const { container, rerender } = render(<Canvas sessionId="session" workflowPanel={<PlanPanel {...p} />}
    workflowPanelDocked messages={[{ id: 'm', messageId: 'm', role: 'user', content: 'Existing dialogue' }]} />);
  const region = screen.getByRole('region', { name: 'Ход задачи' });
  const transcript = container.querySelector('[data-scrollbar="auto"]')!;
  expect(transcript.contains(region)).toBe(false);
  expect(container.querySelector('[data-workflow-dock]')?.contains(region)).toBe(true);
  expect(screen.getAllByRole('region', { name: 'Ход задачи' })).toHaveLength(1);
  rerender(<Canvas sessionId="other" workflowPanel={<PlanPanel {...p} plan={null} task={null} />}
    messages={[{ id: 'm', messageId: 'm', role: 'user', content: 'Other dialogue' }]} />);
  expect(container.querySelector('[data-workflow-dock]')).toBeNull();
  expect(screen.queryByRole('region', { name: 'Ход задачи' })).toBeNull();
});

it('does not claim completion from reported step counts before the terminal report', () => {
  const p = props();
  const runningPlan = { ...plan, steps: plan.steps.map(step => ({ ...step, status: 'done' as const })) };
  const rendered = render(<PlanPanel {...p} plan={runningPlan} task={{ ...task, current_step_id: null }} />);
  const region = screen.getByRole('region', { name: 'Ход задачи' });
  expect(within(region).getByText('По данным сервера: 3 из 3 шагов отмечены готовыми.')).toBeTruthy();
  expect(within(region).getByRole('status').textContent).toContain('Выполняется');
  expect(within(region).getByRole('button', { name: 'Остановить план' })).toBeTruthy();
  rendered.rerender(<PlanPanel {...p} plan={{ ...runningPlan, status: 'completed' }} task={{ ...task, status: 'completed' }} />);
  expect(screen.queryByRole('region', { name: 'Ход задачи' })).toBeNull();
  expect(screen.getByRole('status').textContent).toContain('Завершён');
  expect(screen.queryByRole('button', { name: 'Остановить план' })).toBeNull();
});

it('distinguishes explicit null from malformed or missing step evidence through reparsing', () => {
  const p = props();
  const admissionPlan = { ...plan, steps: plan.steps.map(step => ({ ...step, status: 'todo' as const })) };
  const raw = { task_id: 'T', plan_id: 'P', plan_hash: 'H', status: 'running', started_at: '', updated_at: '' };
  const explicitNull = parseTaskExecution({ ...raw, current_step_id: null })!;
  expect(explicitNull.current_step_id_known).toBe(true);
  const rendered = render(<PlanPanel {...p} plan={admissionPlan} task={parseTaskExecution(explicitNull)} />);
  expect(screen.getByRole('region', { name: 'Ход задачи' })).toBeTruthy();
  expect(screen.getByText('В последнем отчёте сервер не указал шаг.')).toBeTruthy();
  for (const payload of [raw, { ...raw, current_step_id: 17 }, { ...raw, current_step_id: {} },
    { ...raw, current_step_id: null, current_step_id_known: false }]) {
    const parsed = parseTaskExecution(payload)!;
    expect(parsed.current_step_id).toBeNull(); // legacy consumer shape stays unchanged
    const reparsed = parseTaskExecution(parsed)!;
    expect(parsed.current_step_id_known).toBe(false);
    expect(reparsed.current_step_id_known).toBe(false);
    rendered.rerender(<PlanPanel {...p} plan={admissionPlan} task={reparsed} />);
    expect(screen.queryByRole('region', { name: 'Ход задачи' })).toBeNull();
    expect(screen.queryByText('В последнем отчёте сервер не указал шаг.')).toBeNull();
    expect(screen.getByRole('button', { name: 'Остановить план' })).toBeTruthy();
  }
  rendered.rerender(<PlanPanel {...p} task={parseTaskExecution(parseTaskExecution({ ...raw, current_step_id: 'B' }))} />);
  expect(screen.getByRole('region', { name: 'Ход задачи' })).toBeTruthy();
  expect(screen.getByText(/Последний сообщённый шаг: Запустить тесты/)).toBeTruthy();
});
