import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { DecisionPanel } from '../components/decision-panel';
import { PlanPanel } from '../components/plan-panel';
import { RunStatusStrip } from '../components/run-status-strip';
import { getDecisionDisplayState } from '../decision-display';
import { assertKnownPlanRevision, mergeSessionArtifact, parseAutoState, parsePlanEnvelope, parseSessionArtifacts, parseUiDecision } from '../session-payload';
import { buildMessageBlocks } from '../../features/messages/block-factory';

afterEach(cleanup);

const decisionPayload = (overrides: Record<string, unknown> = {}) => ({
  id: 'd1', kind: 'approval', decision_type: 'tool_approval', status: 'pending',
  blocking: true, reason: 'risk', summary: 'Записать файл', proposed_action: {},
  options: [
    { id: 'once', title: 'Разрешить один раз', action: 'approve_once', payload: {}, risk: 'high' },
    { id: 'no', title: 'Отклонить', action: 'reject', payload: {} },
  ],
  default_option_id: null, context: {},
  created_at: '2026-01-01T03:00:00', updated_at: '2026-01-01T03:04:05', resolved_at: null,
  ...overrides,
});

describe('approval display honesty', () => {
  it('parses absent or unrecognised option risk as unknown, never invented low', () => {
    const decision = parseUiDecision(decisionPayload())!;
    expect(decision.options[0].risk).toBe('high');
    expect(decision.options[1].risk).toBe('unknown');
    const weird = parseUiDecision(decisionPayload({
      options: [{ id: 'x', title: 'X', action: 'confirm', payload: {}, risk: 'critical' }],
    }))!;
    expect(weird.options[0].risk).toBe('unknown');
  });

  it('shows option risk, blocking state and freshness', () => {
    const decision = parseUiDecision(decisionPayload())!;
    render(<DecisionPanel decision={decision} busy={false} error={null} onRespond={vi.fn()} />);
    expect(screen.getByText('(риск высокий)')).toBeTruthy();
    expect(screen.getByText('(риск неизвестен)')).toBeTruthy();
    expect(screen.getByText(/Блокирует отправку до ответа/)).toBeTruthy();
    expect(screen.getByText(/обновлено 03:04:05/)).toBeTruthy();
  });

  it('fail-closes responding when some options are unreadable', () => {
    const decision = parseUiDecision(decisionPayload({
      options: [
        { id: 'once', title: 'Разрешить', action: 'approve_once', payload: {}, risk: 'low' },
        { broken: true },
      ],
    }))!;
    expect(decision.optionsUnreadable).toBe(true);
    render(<DecisionPanel decision={decision} busy={false} error={null} onRespond={vi.fn()} />);
    expect(screen.getByRole('alert').textContent).toContain('Варианты ответа нечитаемы');
    expect(screen.queryByRole('button', { name: /Разрешить/ })).toBeNull();
  });

  it('shows an explicit gap for a pending decision without options', () => {
    const decision = parseUiDecision(decisionPayload({ options: [] }))!;
    render(<DecisionPanel decision={decision} busy={false} error={null} onRespond={vi.fn()} />);
    expect(screen.getByRole('alert').textContent).toContain('Варианты ответа нечитаемы');
  });

  it('keeps an executing decision visible without answer buttons', () => {
    const decision = parseUiDecision(decisionPayload({ status: 'executing' }))!;
    expect(getDecisionDisplayState(decision).shouldRender).toBe(true);
    expect(getDecisionDisplayState(decision).isExecuting).toBe(true);
    render(<DecisionPanel decision={decision} busy={false} error={null} onRespond={vi.fn()} />);
    expect(screen.getByText('Подтверждено, выполняется')).toBeTruthy();
    expect(screen.queryByRole('button', { name: /Разрешить один раз/ })).toBeNull();
  });
});

describe('goal and version honesty', () => {
  const planProps = (plan: ReturnType<typeof parsePlanEnvelope>) => ({
    mode: 'plan' as const, plan, task: null, modeTransitions: null, busy: false,
    cancelling: false, blocked: false, error: null,
    onDraft: vi.fn(), onApprove: vi.fn(), onExecute: vi.fn(), onCancel: vi.fn(),
  });

  it('states a missing plan goal and unknown revision, blocking approve', () => {
    const plan = parsePlanEnvelope({
      plan_id: 'P', plan_hash: 'H', status: 'draft', goal: '',
      scope_in: [], scope_out: [], assumptions: [], inputs_needed: [], audit_log: [],
      steps: [], exit_criteria: [], created_at: '', updated_at: '',
    })!;
    expect(plan.plan_revision_known).toBe(false);
    render(<PlanPanel {...planProps(plan)} />);
    expect(screen.getByText('Цель плана сервером не указана.')).toBeTruthy();
    expect(screen.getByText(/Версия неизвестна/)).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Согласовать план' }) as HTMLButtonElement).disabled).toBe(true);
  });

  it('never rounds a fractional or unsafe plan revision into a known version', () => {
    const base = {
      plan_id: 'P', plan_hash: 'H', status: 'draft', goal: 'Цель',
      scope_in: [], scope_out: [], assumptions: [], inputs_needed: [], audit_log: [],
      steps: [], exit_criteria: [], created_at: '', updated_at: '',
    };
    for (const plan_revision of [1.5, 2 ** 53, '2', 0, -3]) {
      const plan = parsePlanEnvelope({ ...base, plan_revision })!;
      expect(plan.plan_revision_known).toBe(false);
    }
    const draft = parsePlanEnvelope({ ...base, plan_revision: 1.5 })!;
    const { unmount } = render(<PlanPanel {...planProps(draft)} />);
    expect(screen.getByText(/Версия неизвестна/)).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Согласовать план' }) as HTMLButtonElement).disabled).toBe(true);
    unmount();
    const approved = parsePlanEnvelope({ ...base, status: 'approved', plan_revision: 2.9 })!;
    const second = render(<PlanPanel {...planProps(approved)} mode="act" />);
    expect((screen.getByRole('button', { name: 'Выполнить план' }) as HTMLButtonElement).disabled).toBe(true);
    second.unmount();
    const running = parsePlanEnvelope({ ...base, status: 'running', plan_revision: 1.5 })!;
    render(<PlanPanel {...planProps(running)} mode="act" />);
    expect((screen.getByRole('button', { name: 'Остановить план' }) as HTMLButtonElement).disabled).toBe(false);
    // Send-path guard: the placeholder revision is never sent, even
    // by a programmatic approve/execute caller.
    expect(() => assertKnownPlanRevision(draft)).toThrow(/revision is unknown/);
    const known = parsePlanEnvelope({ ...base, plan_revision: 3 })!;
    expect(() => assertKnownPlanRevision(known)).not.toThrow();
  });

  it('does not invent a worker pool size for an auto run', () => {
    const auto = parseAutoState({
      run_id: 'r', status: 'coding', goal: 'Цель', started_at: '', updated_at: '',
      planner: {}, plan: null, coders: [], merge: {}, verifier: null, approval: null, error: null,
    })!;
    expect(auto).not.toHaveProperty('pool_size');
  });
});

describe('chat run status strip', () => {
  const auto = (overrides: Record<string, unknown> = {}) => parseAutoState({
    run_id: 'r', status: 'coding', goal: 'Починить авторизацию',
    started_at: '2026-01-01T03:00:00', updated_at: '2026-01-01T03:04:05',
    planner: {}, plan: null,
    coders: [{ status: 'running' }, { status: 'failed' }],
    merge: {}, verifier: null, approval: null, error: null, ...overrides,
  });

  it('shows goal, status, active workers and freshness in chat', () => {
    render(<RunStatusStrip mode="auto" activePlan={null} activeTask={null}
      autoState={auto()} decision={null} />);
    expect(screen.getByText('Починить авторизацию')).toBeTruthy();
    expect(screen.getByText('Выполняется')).toBeTruthy();
    expect(screen.getByText(/Активных исполнителей: 1/)).toBeTruthy();
    expect(screen.getByText(/обновлено 03:04:05/)).toBeTruthy();
  });

  it('states a missing goal and shows terminal failure with its error', () => {
    render(<RunStatusStrip mode="auto" activePlan={null} activeTask={null}
      autoState={auto({ status: 'failed_internal', goal: '', error: 'Сбой исполнителя' })}
      decision={null} />);
    expect(screen.getByText('Цель работы сервером не указана.')).toBeTruthy();
    expect(screen.getByText('Ошибка')).toBeTruthy();
    expect(screen.getByText(/Сбой исполнителя/)).toBeTruthy();
  });

  it('renders unknown run status explicitly', () => {
    render(<RunStatusStrip mode="auto" activePlan={null} activeTask={null}
      autoState={auto({ status: 'teleporting' })} decision={null} />);
    expect(screen.getByText('Статус неизвестен')).toBeTruthy();
  });
});

describe('final tool summary honesty', () => {
  it('does not claim tool activity from a trace id alone', () => {
    const blocks = buildMessageBlocks('workspace', {
      kind: 'message',
      message: {
        id: 'm1', messageId: 'm1', role: 'assistant', content: 'Готово',
        runtimeMeta: {
          messageId: 'm1', lane: 'workspace', traceId: 'trace-1', isFinal: true, mwvReport: null,
        },
      },
      meta: null,
    });
    const tool = blocks.find((block) => block.kind === 'tool');
    expect(tool?.kind === 'tool' ? tool.summary : null).toBe('Детали трассировки');
  });
});

describe('review fix pass', () => {
  it('keeps terminal auto fact visible after leaving Auto mode', () => {
    const autoState = parseAutoState({
      run_id: 'r', status: 'failed_internal', goal: 'Починить авторизацию',
      started_at: '2026-01-01T03:00:00', updated_at: '2026-01-01T03:04:05',
      planner: {}, plan: null, coders: [], merge: {}, verifier: null,
      approval: null, error: 'Сбой исполнителя',
    });
    render(<RunStatusStrip mode="ask" activePlan={null} activeTask={null}
      autoState={autoState} decision={null} />);
    expect(screen.getByText('Починить авторизацию')).toBeTruthy();
    expect(screen.getByText('Ошибка')).toBeTruthy();
    expect(screen.getByText(/Сбой исполнителя/)).toBeTruthy();
    expect(screen.queryByText('Цель работы сервером не указана.')).toBeNull();
    expect(screen.queryByText('Нет активной работы')).toBeNull();
  });

  it('does not claim composer blocking for an executing decision', () => {
    const decision = parseUiDecision(decisionPayload({
      status: 'executing',
      options: [{ broken: true }],
    }))!;
    render(<DecisionPanel decision={decision} busy={false} error={null} onRespond={vi.fn()} />);
    expect(screen.getByText(/Ответ уже дан/)).toBeTruthy();
    expect(screen.queryByText(/Блокирует отправку/)).toBeNull();
    expect(screen.queryByText(/Варианты ответа нечитаемы/)).toBeNull();
  });

  it('fail-closes approve/execute for a partially unreadable plan', () => {
    const plan = parsePlanEnvelope({
      plan_id: 'P', plan_hash: 'H', plan_revision: 2, status: 'approved',
      goal: 'Цель', scope_in: ['Файлы', 42], scope_out: [], assumptions: [],
      inputs_needed: [], audit_log: [],
      steps: [
        { step_id: 'S1', title: 'Шаг', description: '', allowed_tool_kinds: ['read'],
          acceptance_checks: [], status: 'todo', details: null },
        { title: 'Без id', status: 'todo' },
      ],
      exit_criteria: [], created_at: '', updated_at: '',
    })!;
    expect(plan.content_unreadable).toBe(true);
    render(<PlanPanel mode="act" plan={plan} task={null} modeTransitions={null}
      busy={false} cancelling={false} blocked={false} error={null}
      onDraft={vi.fn()} onApprove={vi.fn()} onExecute={vi.fn()} onCancel={vi.fn()} />);
    expect(screen.getByText(/Содержимое плана показано неполно/)).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Выполнить план' }) as HTMLButtonElement).disabled).toBe(true);
  });

  it('keeps a fully readable plan approvable', () => {
    const plan = parsePlanEnvelope({
      plan_id: 'P', plan_hash: 'H', plan_revision: 1, status: 'draft',
      goal: 'Цель', scope_in: [], scope_out: [], assumptions: [],
      inputs_needed: [], audit_log: [],
      steps: [{ step_id: 'S1', title: 'Шаг', description: '', allowed_tool_kinds: [],
        acceptance_checks: [], status: 'todo', details: null }],
      exit_criteria: [], created_at: '', updated_at: '',
    })!;
    expect(plan.content_unreadable).toBeUndefined();
    render(<PlanPanel mode="plan" plan={plan} task={null} modeTransitions={null}
      busy={false} cancelling={false} blocked={false} error={null}
      onDraft={vi.fn()} onApprove={vi.fn()} onExecute={vi.fn()} onCancel={vi.fn()} />);
    expect((screen.getByRole('button', { name: 'Согласовать план' }) as HTMLButtonElement).disabled).toBe(false);
  });
});

describe('artifact version placeholder honesty', () => {
  const artifact = (version: unknown, content: string) => parseSessionArtifacts([{
    id: 'a1', kind: 'output', version, content, content_digest: `digest-${content}`,
  }])[0];

  it('a corrupt incoming version never proves stale or fresh against a known version', () => {
    const known = artifact(3, 'newer');
    const corrupt = artifact(2.5, 'corrupt');
    expect(corrupt.versionKnown).toBe(false);
    expect(artifact(2 ** 53, 'unsafe').versionKnown).toBe(false);
    // Unknown incoming cannot prove it is newer: the known record stays.
    expect(mergeSessionArtifact([known], corrupt)).toEqual([known]);
    // A proven version replaces an unproven existing record.
    expect(mergeSessionArtifact([corrupt], known)).toEqual([known]);
  });

  it('legacy absent version still parses as known version 1', () => {
    const legacy = parseSessionArtifacts([{ id: 'a1', kind: 'output', content: 'old' }])[0];
    expect(legacy.version).toBe(1);
    expect(legacy.versionKnown).toBe(true);
    const known = artifact(3, 'newer');
    expect(mergeSessionArtifact([known], legacy)).toEqual([known]);
    expect(mergeSessionArtifact([legacy], known)).toEqual([known]);
  });
});

describe('placeholder re-parse honesty', () => {
  it('re-parsing a parsed plan never launders the placeholder into a known revision', () => {
    const base = {
      plan_id: 'P', plan_hash: 'H', status: 'approved', goal: 'Цель',
      scope_in: [], scope_out: [], assumptions: [], inputs_needed: [],
      audit_log: [], steps: [], exit_criteria: [],
      created_at: '', updated_at: '', approved_at: null, approved_by: null,
    };
    const parsed = parsePlanEnvelope({ ...base, plan_revision: 8.5 })!;
    expect(parsed.plan_revision_known).toBe(false);
    const reparsed = parsePlanEnvelope(parsed)!;
    expect(reparsed.plan_revision_known).toBe(false);
    expect(() => assertKnownPlanRevision(reparsed)).toThrow();
  });

  it('re-parsing a parsed artifact never launders the placeholder into a known version', () => {
    const parsed = parseSessionArtifacts([{ id: 'a1', kind: 'output', version: 2.5, content: 'x' }])[0];
    expect(parsed.versionKnown).toBe(false);
    const reparsed = parseSessionArtifacts([parsed])[0];
    expect(reparsed.versionKnown).toBe(false);
  });
});
