import { act, cleanup, render, renderHook, screen } from '@testing-library/react';
import { createElement, type ReactNode } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ComposerModes } from '../components/composer-modes';
import { DecisionPanel } from '../components/decision-panel';
import { PlanPanel } from '../components/plan-panel';
import { getDecisionDisplayState } from '../decision-display';
import {
  formatUpdatedAtLabel,
  parseAutoState,
  parseChatCancelOutcome,
  parseModeTransitions,
  parsePlanEnvelope,
  parseSessionMode,
  parseTaskExecution,
  parseUiDecision,
} from '../session-payload';
import { SESSION_MODE_VALUES } from '../types';
import { createStreamingAssistantMessage, interruptToolActivity, useSessionTransport } from '../use-session-transport';
import { BrowserSubjectProvider } from '../browser-subject';
import { countActiveWorkers, deriveComputerStatus } from '../../features/workspace/computer-status';

afterEach(cleanup);

const autoPayload = (status: string) => ({
  run_id: 'run-1', status, goal: 'Цель', pool_size: 2,
  started_at: '2026-01-01T03:00:00', updated_at: '2026-01-01T03:04:05',
  planner: {}, plan: null, coders: [], merge: {}, verifier: null, approval: null, error: null,
});
const planPayload = (status: string, stepStatus = 'todo') => ({
  plan_id: 'P', plan_hash: 'H', plan_revision: 1, status, goal: 'Цель плана',
  scope_in: [], scope_out: [], assumptions: [], inputs_needed: [], audit_log: [],
  steps: [{ step_id: 'S', title: 'Шаг', description: '', allowed_tool_kinds: [], acceptance_checks: [], status: stepStatus, details: null }],
  exit_criteria: [], created_at: '2026-01-01T03:00:00', updated_at: '2026-01-01T03:04:05',
  approved_at: null, approved_by: null,
});
const taskPayload = (status: string) => ({
  task_id: 'T', plan_id: 'P', plan_hash: 'H', current_step_id: 'S', status,
  started_at: '2026-01-01T03:00:00', updated_at: '2026-01-01T03:04:05',
});

describe('honest unknown parsers (E06)', () => {
  it('maps an unrecognised mode to unknown, not ask', () => {
    expect(parseSessionMode('ask')).toBe('ask');
    expect(parseSessionMode('turbo')).toBe('unknown');
    expect(parseSessionMode(undefined)).toBe('unknown');
    expect(parseSessionMode(null)).toBe('unknown');
  });

  it('refuses transitions for an unrecognised current mode', () => {
    const targets = Object.fromEntries(SESSION_MODE_VALUES.map((mode) => [mode, {
      allowed: true, reason_code: null, requires_confirm: false, message: null,
    }]));
    expect(parseModeTransitions({ current_mode: 'turbo', targets })).toBeNull();
    expect(parseModeTransitions({ current_mode: 'ask', targets })).not.toBeNull();
  });

  it('maps unknown auto/plan/step/task statuses to unknown, absent stays absent', () => {
    expect(parseAutoState(null)).toBeNull();
    expect(parseAutoState(undefined)).toBeNull();
    expect(parseAutoState(autoPayload('coding'))?.status).toBe('coding');
    expect(parseAutoState(autoPayload('teleporting'))?.status).toBe('unknown');
    expect(parseAutoState({ status: 'coding' })?.status).toBe('coding');
    expect(parseAutoState('garbage')?.status).toBe('unknown');

    expect(parsePlanEnvelope(null)).toBeNull();
    expect(parsePlanEnvelope(planPayload('draft'))?.status).toBe('draft');
    const unknownPlan = parsePlanEnvelope(planPayload('frozen', 'levitating'));
    expect(unknownPlan?.status).toBe('unknown');
    expect(unknownPlan?.steps[0]?.status).toBe('unknown');

    expect(parseTaskExecution(null)).toBeNull();
    expect(parseTaskExecution(taskPayload('running'))?.status).toBe('running');
    expect(parseTaskExecution(taskPayload('paused-forever'))?.status).toBe('unknown');
  });

  it('distinguishes an absent decision from a present unreadable one', () => {
    expect(parseUiDecision(null)).toBeNull();
    expect(parseUiDecision(undefined)).toBeNull();
    const unreadable = parseUiDecision({ id: 'D', kind: 'approval', status: 'mystery' });
    expect(unreadable?.status).toBe('unknown');
    expect(unreadable?.unreadable).toBe(true);
    expect(unreadable?.blocking).toBe(true);
    expect(parseUiDecision('garbage')?.status).toBe('unknown');
    // DOT P2 on #367: missing/non-boolean blocking is unreadable, never a
    // silent false that unblocks the composer; a real false stays readable.
    const baseDecision = { id: 'D', kind: 'approval', status: 'pending', reason: 'r', summary: 's', created_at: '', updated_at: '', options: [] };
    expect(parseUiDecision(baseDecision)?.status).toBe('unknown');
    expect(parseUiDecision({ ...baseDecision, blocking: 'yes' })?.status).toBe('unknown');
    const nonBlocking = parseUiDecision({ ...baseDecision, blocking: false });
    expect(nonBlocking?.status).toBe('pending');
    expect(nonBlocking?.blocking).toBe(false);
    expect(getDecisionDisplayState(nonBlocking).isBlocking).toBe(false);
    const state = getDecisionDisplayState(unreadable);
    expect(state.isUnreadable).toBe(true);
    expect(state.isBlocking).toBe(true);
    expect(state.shouldRender).toBe(true);
    expect(getDecisionDisplayState(null).isBlocking).toBe(false);
  });

  it('only an explicit cancelled:true confirms a chat stop', () => {
    expect(parseChatCancelOutcome({ cancelled: true, stream_id: 's1' }))
      .toEqual({ kind: 'confirmed', streamId: 's1' });
    expect(parseChatCancelOutcome({ cancelled: false, stream_id: 's1' }).kind).toBe('unconfirmed');
    expect(parseChatCancelOutcome({ stream_id: 's1' }).kind).toBe('unconfirmed');
    expect(parseChatCancelOutcome(null).kind).toBe('unconfirmed');
  });

  it('formats freshness from updated_at and invents nothing for bad input', () => {
    expect(formatUpdatedAtLabel('2026-01-01T03:04:05')).toBe('обновлено 03:04:05');
    expect(formatUpdatedAtLabel('not-a-date')).toBeNull();
    expect(formatUpdatedAtLabel('')).toBeNull();
    expect(formatUpdatedAtLabel(undefined)).toBeNull();
  });
});

describe('deriveComputerStatus honest states', () => {
  const base = { activePlan: null, activeTask: null, autoState: null, decision: null };

  it('shows unknown auto state instead of idle, with freshness', () => {
    const result = deriveComputerStatus({
      ...base, mode: 'auto', autoState: parseAutoState(autoPayload('teleporting')),
    });
    expect(result.status).toBe('unknown');
    expect(result.label).toBe('Статус неизвестен');
    expect(result.isActive).toBe(false);
    expect(result.updatedAtLabel).toBe('обновлено 03:04:05');
  });

  it('shows unknown task/plan/mode instead of invented running/draft/ask', () => {
    expect(deriveComputerStatus({
      ...base, mode: 'act', activeTask: parseTaskExecution(taskPayload('mystery')),
    }).status).toBe('unknown');
    expect(deriveComputerStatus({
      ...base, mode: 'plan', activePlan: parsePlanEnvelope(planPayload('frozen')),
    }).status).toBe('unknown');
    expect(deriveComputerStatus({ ...base, mode: 'unknown' }).status).toBe('unknown');
    expect(deriveComputerStatus({ ...base, mode: 'ask' }).status).toBe('idle');
  });

  it('does not present a draft/approved plan as active work', () => {
    for (const status of ['draft', 'approved'] as const) {
      const result = deriveComputerStatus({
        ...base, mode: 'plan', activePlan: parsePlanEnvelope(planPayload(status)),
      });
      expect(result.isActive).toBe(false);
      expect(result.status).not.toBe('planning');
      expect(result.updatedAtLabel).toBe('обновлено 03:04:05');
    }
  });

  it('counts only known active worker statuses', () => {
    expect(countActiveWorkers([
      { status: 'running' }, { status: 'coding' }, { status: 'completed' },
      { status: 'failed' }, { status: 'mystery' }, {}, { status: 42 },
    ])).toBe(2);
    const coding = parseAutoState({
      ...autoPayload('coding'),
      coders: [{ status: 'failed' }, { status: 'mystery' }, { status: 'running' }],
    });
    const result = deriveComputerStatus({ ...base, mode: 'auto', autoState: coding });
    expect(result.stepLabel).toBe('1 worker active');
  });

  it('surfaces an unreadable decision as unknown, not waiting/idle', () => {
    const result = deriveComputerStatus({
      ...base, mode: 'ask', decision: parseUiDecision({ id: 'D', status: 'mystery' }),
    });
    expect(result.status).toBe('unknown');
  });
});

describe('fail-closed display components', () => {
  it('blocks mode switches and says so for an unknown mode', () => {
    const change = vi.fn(async () => {});
    render(<ComposerModes sessionId="C" mode="unknown" transitions={null} busy={false} onChangeMode={change} />);
    expect(screen.getByText(/Статус неизвестен/)).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Агент' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('combobox', { name: 'Рабочая среда' }) as HTMLSelectElement).value).toBe('unknown');
  });

  it('blocks mode switches while an unreadable decision exists', () => {
    const targets = Object.fromEntries(SESSION_MODE_VALUES.map((mode) => [mode, {
      allowed: true, reason_code: null, requires_confirm: false, message: null,
    }]));
    const transitions = parseModeTransitions({ current_mode: 'ask', targets });
    render(<ComposerModes sessionId="C" mode="ask" transitions={transitions} busy={false}
      decision={parseUiDecision({ id: 'D', status: 'mystery' })} onChangeMode={vi.fn()} />);
    expect((screen.getByRole('button', { name: 'Агент' }) as HTMLButtonElement).disabled).toBe(true);
  });

  it('renders an unreadable decision without action buttons', () => {
    const decision = parseUiDecision({ id: 'D', status: 'mystery' })!;
    render(<DecisionPanel decision={decision} busy={false} error={null} onRespond={vi.fn()} />);
    expect(screen.getByText('Решение есть, но нечитаемо')).toBeTruthy();
    expect(screen.queryByRole('button', { name: /approve/i })).toBeNull();
  });

  it('shows unknown plan/step labels, freshness, and no plan actions', () => {
    const plan = parsePlanEnvelope(planPayload('frozen', 'levitating'));
    render(<PlanPanel mode="plan" plan={plan} task={parseTaskExecution(taskPayload('mystery'))}
      modeTransitions={null} busy={false} cancelling={false} blocked={false} error={null}
      onDraft={vi.fn()} onApprove={vi.fn()} onExecute={vi.fn()} onCancel={vi.fn()} />);
    expect(screen.getAllByText(/Статус неизвестен/).length).toBeGreaterThan(0);
    expect(screen.getByText(/обновлено 03:04:05/)).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Согласовать план' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Выполнить план' })).toBeNull();
    expect((screen.getByRole('button', { name: 'Подготовить план' }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe('tool activity honesty', () => {
  const running = { callId: 'c1', toolName: 'read_file', status: 'running' as const, summary: null };
  const done = { callId: 'c2', toolName: 'grep', status: 'success' as const, summary: 'ok' };

  it('is visible before the first text delta', () => {
    const message = createStreamingAssistantMessage(
      { streamId: 's1', content: '' }, 'chat', [running],
    );
    expect(message).not.toBeNull();
    expect(message?.toolActivity).toEqual([running]);
    expect(createStreamingAssistantMessage({ streamId: 's1', content: '' }, 'chat', null)).toBeNull();
    expect(createStreamingAssistantMessage(null, 'chat', null)).toBeNull();
  });

  it('marks unfinished tools unknown at a terminal boundary and drops completed ones', () => {
    const settled = interruptToolActivity([running, done]);
    expect(settled).toHaveLength(1);
    expect(settled[0]?.status).toBe('unknown');
    expect(settled[0]?.summary).toMatch(/результат неизвестен/);
    // The settled unknown call stays visible without a live stream...
    expect(createStreamingAssistantMessage(null, 'chat', settled)).not.toBeNull();
    // ...and settling again (e.g. the HTTP 200 after a cancelled
    // generation) keeps it unknown instead of erasing it.
    expect(interruptToolActivity(settled)).toEqual(settled);
  });
});

describe('live tool activity during snapshot load (Codex P2 on #367)', () => {
  it('keeps a tool started over SSE when the session snapshot lands', () => {
    let emit: ((event: MessageEvent<string>) => void) | null = null;
    vi.stubGlobal('EventSource', class {
      set onmessage(handler: (event: MessageEvent<string>) => void) { emit = handler; }
      set onopen(_handler: unknown) {}
      set onerror(_handler: unknown) {}
      close() {}
    });
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(BrowserSubjectProvider, { subject: 'a'.repeat(64), children });
    const hook = renderHook(() => useSessionTransport({
      sessionHeader: 'X-Test', selectedConversation: 'C', forceCanvasNext: false,
      consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(),
      onStatusMessage: vi.fn(), onStreamWarning: vi.fn(), onRuntimePayload: vi.fn(),
      onOpenStreamedArtifact: vi.fn(), setArtifactViewerArtifactId: vi.fn(),
      loadSessions: async () => [],
    }), { wrapper });
    act(() => {
      emit?.({ data: JSON.stringify({
        type: 'chat.tool.started',
        payload: { call_id: 'c1', name: 'read_file' },
      }) } as MessageEvent<string>);
    });
    expect(hook.result.current.streamingAssistantCanvasMessage?.toolActivity)
      .toEqual([{ callId: 'c1', toolName: 'read_file', status: 'running', summary: null }]);
    act(() => {
      hook.result.current.bridge.applyLoadedConversation({
        chatMessages: [], outputContent: null, files: [], artifacts: [],
      });
    });
    // The snapshot does not restore tool activity; it must not erase it.
    expect(hook.result.current.streamingAssistantCanvasMessage?.toolActivity)
      .toEqual([{ callId: 'c1', toolName: 'read_file', status: 'running', summary: null }]);
    vi.unstubAllGlobals();
  });

  it('settles a tool adopted mid-stream when its stream ends (second tab)', () => {
    let emit: ((event: MessageEvent<string>) => void) | null = null;
    vi.stubGlobal('EventSource', class {
      set onmessage(handler: (event: MessageEvent<string>) => void) { emit = handler; }
      set onopen(_handler: unknown) {}
      set onerror(_handler: unknown) {}
      close() {}
    });
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(BrowserSubjectProvider, { subject: 'a'.repeat(64), children });
    const hook = renderHook(() => useSessionTransport({
      sessionHeader: 'X-Test', selectedConversation: 'C', forceCanvasNext: false,
      consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(),
      onStatusMessage: vi.fn(), onStreamWarning: vi.fn(), onRuntimePayload: vi.fn(),
      onOpenStreamedArtifact: vi.fn(), setArtifactViewerArtifactId: vi.fn(),
      loadSessions: async () => [],
    }), { wrapper });
    // No chat.stream.start: this tab connected after it. The tool event
    // carries stream_id, and the terminal done must settle the tool.
    act(() => {
      emit?.({ data: JSON.stringify({
        type: 'chat.tool.started',
        payload: { call_id: 'c1', name: 'read_file', stream_id: 's1' },
      }) } as MessageEvent<string>);
    });
    act(() => {
      emit?.({ data: JSON.stringify({
        type: 'chat.stream.done',
        payload: { stream_id: 's1' },
      }) } as MessageEvent<string>);
    });
    const activity = hook.result.current.streamingAssistantCanvasMessage?.toolActivity;
    expect(activity).toHaveLength(1);
    expect(activity?.[0]?.status).toBe('unknown');
    vi.unstubAllGlobals();
  });

  it('settles a tool when started and done arrive in the same batch', () => {
    let emit: ((event: MessageEvent<string>) => void) | null = null;
    vi.stubGlobal('EventSource', class {
      set onmessage(handler: (event: MessageEvent<string>) => void) { emit = handler; }
      set onopen(_handler: unknown) {}
      set onerror(_handler: unknown) {}
      close() {}
    });
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(BrowserSubjectProvider, { subject: 'a'.repeat(64), children });
    const hook = renderHook(() => useSessionTransport({
      sessionHeader: 'X-Test', selectedConversation: 'C', forceCanvasNext: false,
      consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(),
      onStatusMessage: vi.fn(), onStreamWarning: vi.fn(), onRuntimePayload: vi.fn(),
      onOpenStreamedArtifact: vi.fn(), setArtifactViewerArtifactId: vi.fn(),
      loadSessions: async () => [],
    }), { wrapper });
    // Both events before any render: the terminal handler must see the
    // started call in the ref, not a deferred state updater queue.
    act(() => {
      emit?.({ data: JSON.stringify({
        type: 'chat.tool.started',
        payload: { call_id: 'c1', name: 'read_file', stream_id: 's1' },
      }) } as MessageEvent<string>);
      emit?.({ data: JSON.stringify({
        type: 'chat.stream.done',
        payload: { stream_id: 's1' },
      }) } as MessageEvent<string>);
    });
    const activity = hook.result.current.streamingAssistantCanvasMessage?.toolActivity;
    expect(activity).toHaveLength(1);
    expect(activity?.[0]?.status).toBe('unknown');
    vi.unstubAllGlobals();
  });
});
