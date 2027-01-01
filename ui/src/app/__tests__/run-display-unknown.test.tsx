import { act, cleanup, render, renderHook, screen, waitFor } from '@testing-library/react';
import { createElement, useState, type ReactNode } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ComposerModes } from '../components/composer-modes';
import { HostStopWarningBanner } from '../components/host-stop-warning';
import { DecisionPanel } from '../components/decision-panel';
import { PlanPanel } from '../components/plan-panel';
import { getDecisionDisplayState } from '../decision-display';
import {
  classifyHostStop,
  formatUpdatedAtLabel,
  parseAutoState,
  parseActiveGeneration,
  parseChatCancelOutcome,
  parseModeTransitions,
  parsePlanCancel,
  parseRunStopStreamId,
  parsePlanEnvelope,
  parseSessionMode,
  parseTaskExecution,
  parseUiDecision,
  UNCONFIRMED_HOST_STOP_MESSAGE,
} from '../session-payload';
import { SESSION_MODE_VALUES } from '../types';
import { createStreamingAssistantMessage, interruptToolActivity, useSessionTransport } from '../use-session-transport';
import { BrowserSubjectProvider } from '../browser-subject';
import { countActiveWorkers, deriveComputerStatus } from '../../features/workspace/computer-status';

afterEach(cleanup);

const autoPayload = (status: string) => ({
  run_id: 'run-1', status, goal: 'Цель',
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
    expect(parseChatCancelOutcome({ cancelled: true, session_id: 'C', stream_id: 's1' }))
      .toEqual({ kind: 'confirmed', sessionId: 'C', streamId: 's1', hostStop: 'absent' });
    expect(parseChatCancelOutcome({ cancelled: false, stream_id: 's1' }).kind).toBe('unconfirmed');
    expect(parseChatCancelOutcome({ stream_id: 's1' }).kind).toBe('unconfirmed');
    expect(parseChatCancelOutcome(null).kind).toBe('unconfirmed');
    // Generation mismatch (DOT P2 on #375): a typed refusal with
    // the current snapshot, distinct from an unconfirmed stop.
    expect(parseChatCancelOutcome({
      cancelled: false, session_id: 'C', stream_id: null,
      reason_code: 'generation_mismatch',
      active_generation: { stream_id: 's2', cancelling: false },
    })).toEqual({
      kind: 'mismatch', sessionId: 'C', streamId: null, hostStop: 'absent',
      activeGeneration: { kind: 'active', streamId: 's2', cancelling: false },
    });
    expect(parseChatCancelOutcome({
      cancelled: false, session_id: 'C', stream_id: null,
      reason_code: 'generation_mismatch', active_generation: null,
    })).toMatchObject({ kind: 'mismatch', activeGeneration: { kind: 'none' } });
    // A mismatch without a readable snapshot claims nothing
    // refreshable and stays unconfirmed, never invented idle.
    expect(parseChatCancelOutcome({
      cancelled: false, reason_code: 'generation_mismatch',
    }).kind).toBe('unconfirmed');
    expect(parseChatCancelOutcome({
      cancelled: false, reason_code: 'generation_mismatch',
      active_generation: { stream_id: 42 },
    }).kind).toBe('unconfirmed');
  });

  it('classifies the host-stop settlement fail-closed', () => {
    expect(classifyHostStop(undefined)).toBe('absent');
    expect(classifyHostStop(null)).toBe('unknown');
    expect(classifyHostStop('settled')).toBe('unknown');
    expect(classifyHostStop({})).toBe('unknown');
    expect(classifyHostStop({ attempted: 'yes' })).toBe('unknown');
    expect(classifyHostStop({ attempted: false, settled: false, unconfirmed: false }))
      .toBe('not_attempted');
    expect(classifyHostStop({ attempted: true, settled: false, unconfirmed: true }))
      .toBe('unconfirmed');
    expect(classifyHostStop({ attempted: true, settled: true, unconfirmed: false }))
      .toBe('settled');
    // Attempted but neither confirmed nor explicitly unconfirmed:
    // unknown, never a clean stop.
    expect(classifyHostStop({ attempted: true, settled: true })).toBe('unknown');
    expect(classifyHostStop({ attempted: true, settled: false, unconfirmed: false }))
      .toBe('unknown');
    expect(classifyHostStop({ attempted: true })).toBe('unknown');
    const local = { attempted: true, settled: true, unconfirmed: false, covers: ['local_desktop_cleanup'] };
    expect(classifyHostStop(local)).toBe('unknown');
    expect(classifyHostStop({ ...local, local_desktop_cleanup: { state: 'unknown', resources: 'confirmed', rollback: 'unknown' } })).toBe('unknown');
    expect(classifyHostStop({ ...local, local_desktop_cleanup: { state: 'confirmed', resources: 'confirmed', rollback: 'not_applicable' } })).toBe('settled');
    expect(classifyHostStop({ ...local, covers: ['local_desktop_cleanup', 'workspace_processes'], local_desktop_cleanup: { state: 'confirmed', resources: 'confirmed', rollback: 'not_applicable' } })).toBe('unknown');
    const noStart = { state: 'not_started', resources: 'not_attempted', rollback: 'not_applicable' };
    expect(classifyHostStop({ ...local, attempted: false, settled: false, local_desktop_cleanup: noStart })).toBe('not_attempted');
    expect(classifyHostStop({ ...local, local_desktop_cleanup: noStart })).toBe('unknown');
    // The cancel outcome carries the host fact beside the generation fact.
    expect(parseChatCancelOutcome({
      cancelled: true,
      session_id: 'C',
      stream_id: 's1',
      run_stop: { attempted: true, settled: false, unconfirmed: true },
    })).toEqual({
      kind: 'confirmed', sessionId: 'C', streamId: 's1', hostStop: 'unconfirmed',
    });
    // The fact names its generation; a legacy fact without the field
    // (or a garbage one) binds to nothing, never to an invented id.
    expect(parseRunStopStreamId({ stream_id: 's1' })).toBe('s1');
    expect(parseRunStopStreamId({ stream_id: '  s1  ' })).toBe('s1');
    expect(parseRunStopStreamId({})).toBeNull();
    expect(parseRunStopStreamId({ stream_id: null })).toBeNull();
    expect(parseRunStopStreamId({ stream_id: 42 })).toBeNull();
    expect(parseRunStopStreamId(null)).toBeNull();
    expect(parseRunStopStreamId('s1')).toBeNull();
  });

  it('classifies the plan-cancel settlement fail-closed', () => {
    expect(parsePlanCancel(undefined)).toBeNull();
    expect(parsePlanCancel(null)).toBeNull();
    expect(parsePlanCancel({
      attempted: true, settled: false, unconfirmed: true,
      plan_id: 'P', task_id: 'T', reason_code: 'settlement_timeout',
    })).toEqual({
      state: 'unconfirmed', planId: 'P', taskId: 'T',
      planIdHashed: false, taskIdHashed: false,
      reasonCode: 'settlement_timeout',
    });
    // A hashed identity is claimed only by the exact marker beside
    // the canonical hashed form; a forged or malformed marker, or
    // one beside a literal id, claims nothing.
    const hashedId = `sha256:${'a'.repeat(64)}`;
    expect(parsePlanCancel({
      attempted: true, settled: false, unconfirmed: true,
      plan_id: hashedId, plan_id_hashed: true,
      task_id: hashedId, task_id_hashed: 'true',
      reason_code: 'settlement_timeout',
    })).toEqual({
      state: 'unconfirmed', planId: hashedId, taskId: hashedId,
      planIdHashed: true, taskIdHashed: false,
      reasonCode: 'settlement_timeout',
    });
    expect(parsePlanCancel({
      attempted: true, settled: false, unconfirmed: true,
      plan_id: 'P', plan_id_hashed: true, task_id: null,
      reason_code: 'settlement_timeout',
    })?.planIdHashed).toBe(false);
    expect(parsePlanCancel({
      attempted: true, settled: true, unconfirmed: false,
      plan_id: 'P', task_id: null, reason_code: 'not_running',
    })?.state).toBe('settled');
    expect(parsePlanCancel({
      attempted: false, settled: false, unconfirmed: false,
    })?.state).toBe('not_attempted');
    // Present but unreadable/contradictory: unknown, never settled.
    expect(parsePlanCancel('cancelled')?.state).toBe('unknown');
    expect(parsePlanCancel({})?.state).toBe('unknown');
    expect(parsePlanCancel({ attempted: 'yes', settled: true, unconfirmed: false })?.state)
      .toBe('unknown');
    expect(parsePlanCancel({ attempted: true, settled: true, unconfirmed: true })?.state)
      .toBe('unknown');
    expect(parsePlanCancel({ attempted: true, settled: false, unconfirmed: false })?.state)
      .toBe('unknown');
  });

  it('parses active_generation fail-closed', () => {
    expect(parseActiveGeneration(undefined)).toEqual({ kind: 'absent' });
    expect(parseActiveGeneration(null)).toEqual({ kind: 'none' });
    expect(parseActiveGeneration({ stream_id: 's1', cancelling: true }))
      .toEqual({ kind: 'active', streamId: 's1', cancelling: true });
    expect(parseActiveGeneration({ stream_id: 's1' })).toEqual({ kind: 'unknown' });
    expect(parseActiveGeneration({ stream_id: '', cancelling: false }))
      .toEqual({ kind: 'unknown' });
    expect(parseActiveGeneration('s1')).toEqual({ kind: 'unknown' });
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
    expect(result.stepLabel).toBe('Активных исполнителей: 1');
  });

  it('surfaces an unreadable decision as unknown, not waiting/idle', () => {
    const result = deriveComputerStatus({
      ...base, mode: 'ask', decision: parseUiDecision({ id: 'D', status: 'mystery' }),
    });
    expect(result.status).toBe('unknown');
  });
});

describe('fail-closed display components', () => {
  it('blocks mode switches for an unknown mode without a system text above the composer', () => {
    const change = vi.fn(async () => {});
    render(<ComposerModes sessionId="C" mode="unknown" transitions={null} busy={false} onChangeMode={change} />);
    expect(screen.queryByText(/Status unknown/)).toBeNull();
    expect(screen.getByRole('combobox', { name: 'Working environment' }).getAttribute('title'))
      .toMatch(/Status unknown/);
    expect((screen.getByRole('button', { name: 'Agent' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('combobox', { name: 'Working environment' }) as HTMLSelectElement).value).toBe('unknown');
  });

  it('blocks mode switches while an unreadable decision exists', () => {
    const targets = Object.fromEntries(SESSION_MODE_VALUES.map((mode) => [mode, {
      allowed: true, reason_code: null, requires_confirm: false, message: null,
    }]));
    const transitions = parseModeTransitions({ current_mode: 'ask', targets });
    render(<ComposerModes sessionId="C" mode="ask" transitions={transitions} busy={false}
      decision={parseUiDecision({ id: 'D', status: 'mystery' })} onChangeMode={vi.fn()} />);
    expect((screen.getByRole('button', { name: 'Agent' }) as HTMLButtonElement).disabled).toBe(true);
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


describe('unconfirmed host stop display (E06)', () => {
  const unconfirmedRunStop = {
    run_id: 'run-1', covers: 'host_bridge_processes', attempted: true,
    settled: false, unconfirmed: true, reason: 'unconfirmed_stop',
    desktop: { stopped: false, unconfirmed: true },
    error: null, effect_seq: 11, effect_outcome: 'effect',
  };
  const settledRunStop = {
    ...unconfirmedRunStop, settled: true, unconfirmed: false,
    reason: 'settled', desktop: { stopped: true, unconfirmed: false },
  };

  const connectTransport = (fetchMock: ReturnType<typeof vi.fn>) => {
    let emit: ((event: MessageEvent<string>) => void) | null = null;
    vi.stubGlobal('EventSource', class {
      set onmessage(handler: (event: MessageEvent<string>) => void) { emit = handler; }
      set onopen(_handler: unknown) {}
      set onerror(_handler: unknown) {}
      close() {}
    });
    vi.stubGlobal('fetch', fetchMock);
    localStorage.clear();
    let next = 0;
    vi.stubGlobal('crypto', {
      randomUUID: () => `request-${++next}`,
      subtle: { digest: async (_algorithm: string, input: Uint8Array) => input.buffer },
    });
    const onStatusMessage = vi.fn();
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(BrowserSubjectProvider, { subject: 'a'.repeat(64), children });
    const hook = renderHook(
      ({ conversation }: { conversation: string }) => useSessionTransport({
        sessionHeader: 'X-Test', selectedConversation: conversation,
        forceCanvasNext: false,
        consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(),
        onStatusMessage, onStreamWarning: vi.fn(), onRuntimePayload: vi.fn(),
        onOpenStreamedArtifact: vi.fn(), setArtifactViewerArtifactId: vi.fn(),
        loadSessions: async () => [],
      }),
      { wrapper, initialProps: { conversation: 'C' } },
    );
    const emitEvent = (type: string, payload: unknown) => {
      act(() => {
        emit?.({ data: JSON.stringify({ type, payload }) } as MessageEvent<string>);
      });
    };
    const switchConversation = (conversation: string) => {
      act(() => {
        hook.rerender({ conversation });
      });
    };
    return { hook, onStatusMessage, emitEvent, switchConversation };
  };

  const jsonResponse = (payload: unknown) => ({
    ok: true,
    status: 200,
    headers: { get: () => null },
    json: async () => payload,
  });

  it('cancel with unconfirmed host stop clears sending and warns', async () => {
    let resolveSend: ((value: unknown) => void) | null = null;
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/chat/send') {
        return new Promise((resolve) => { resolveSend = resolve; });
      }
      if (url === '/ui/api/chat/cancel') {
        return Promise.resolve(jsonResponse({
          cancelled: true, stream_id: 's1', run_stop: unconfirmedRunStop,
        }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, onStatusMessage } = connectTransport(fetchMock);
    let sendPromise: Promise<boolean> | null = null;
    act(() => {
      sendPromise = hook.result.current.handleSendChat({ content: 'long task' } as never);
    });
    await waitFor(() => expect(hook.result.current.sending).toBe(true));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/send', expect.anything(),
    ));
    let cancelled = false;
    await act(async () => {
      cancelled = await hook.result.current.handleCancelChat();
    });
    expect(cancelled).toBe(true);
    expect(hook.result.current.sending).toBe(false);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // The warning is not the general status message.
    expect(onStatusMessage).not.toHaveBeenCalledWith(UNCONFIRMED_HOST_STOP_MESSAGE);
    // The send request settles afterwards; it must neither resurrect
    // sending nor erase the host-stop warning with a clean status.
    await act(async () => {
      resolveSend?.(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    expect(hook.result.current.sending).toBe(false);
    expect(onStatusMessage).toHaveBeenLastCalledWith(null);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    vi.unstubAllGlobals();
  });

  it('restores the warning from session.workflow and clears it on a settled fact', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, onStatusMessage, emitEvent } = connectTransport(fetchMock);
    emitEvent('session.workflow', {
      mode: 'ask', active_plan: null, active_task: null, auto_state: null,
      run_stop: unconfirmedRunStop,
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // A not-attempted fact claims nothing and does not erase the warning.
    onStatusMessage.mockClear();
    emitEvent('session.workflow', {
      mode: 'ask', active_plan: null, active_task: null, auto_state: null,
      run_stop: { attempted: false, settled: false, unconfirmed: false },
    });
    expect(onStatusMessage).not.toHaveBeenCalled();
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('session.workflow', {
      mode: 'ask', active_plan: null, active_task: null, auto_state: null,
      run_stop: settledRunStop,
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('initial workflow snapshot restores generation and STOP together', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    // First frame after (re)connect: the initial session.workflow
    // snapshot carries both facts; the tab adopts the live
    // cancelling generation and shows its unconfirmed STOP.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null,
      active_generation: { stream_id: 's1', cancelling: true },
      run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's1', cancelling: true });
    expect(hook.result.current.generationActive).toBe(true);
    expect(hook.result.current.generationCancelling).toBe(true);
    // Server-side cancelling can be joined/repeated (idempotent).
    expect(hook.result.current.canCancelGeneration).toBe(true);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // A snapshot built before the cancel must not downgrade the
    // cancelling flag of the same generation.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null,
      active_generation: { stream_id: 's1', cancelling: false },
      run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's1', cancelling: true });
    // Explicit null + settled fact: both clear together.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, active_generation: null,
      run_stop: { ...settledRunStop, stream_id: 's1' },
    });
    expect(hook.result.current.activeGeneration).toBeNull();
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('loaded conversation snapshot applies the pair, stale capture does not', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    const bridge = hook.result.current.bridge;
    // Session select/load: facts captured at fetch start land with
    // the loaded conversation.
    const capture = bridge.captureGenerationSnapshot();
    act(() => {
      bridge.applyLoadedConversation({
        chatMessages: [], outputContent: null, files: [], artifacts: [],
        generationFacts: {
          activeGeneration: { stream_id: 's1', cancelling: false },
          runStop: { ...unconfirmedRunStop, stream_id: 's1' },
        },
        generationCapture: capture,
      });
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's1', cancelling: false });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // A capture taken before fresher evidence (the settled fact
    // below) must not resurrect the warning or the generation.
    const staleCapture = bridge.captureGenerationSnapshot();
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, active_generation: null,
      run_stop: { ...settledRunStop, stream_id: 's1' },
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    act(() => {
      bridge.applyGenerationSnapshot({
        activeGeneration: { stream_id: 's1', cancelling: false },
        runStop: { ...unconfirmedRunStop, stream_id: 's1' },
      }, staleCapture);
    });
    expect(hook.result.current.activeGeneration).toBeNull();
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('stale SSE snapshot cannot close a generation an HTTP load restored', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    const bridge = hook.result.current.bridge;
    // HTTP session load (snapshot seq 10) restores live generation
    // s1 from another tab with its unconfirmed STOP.
    const capture = bridge.captureGenerationSnapshot();
    act(() => {
      bridge.applyLoadedConversation({
        chatMessages: [], outputContent: null, files: [], artifacts: [],
        generationFacts: {
          activeGeneration: { stream_id: 's1', cancelling: true },
          runStop: { ...unconfirmedRunStop, stream_id: 's1' },
          snapshotSeq: 10,
        },
        generationCapture: capture,
      });
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's1', cancelling: true });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // An older initial/replay session.workflow (seq 9) delivered
    // after the HTTP load must not close s1 or settle its warning:
    // delivery order across channels is not freshness (Codex P2
    // on #382).
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, active_generation: null,
      run_stop: { ...settledRunStop, stream_id: 's1' },
      generation_snapshot_seq: 9,
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's1', cancelling: true });
    expect(hook.result.current.canCancelGeneration).toBe(true);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // The actual SSE snapshot (seq 11) still shows s1 live: Stop
    // survives the stale replay (DOT #382: fresh HTTP -> old
    // replay -> actual SSE).
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null,
      active_generation: { stream_id: 's1', cancelling: true },
      run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
      generation_snapshot_seq: 11,
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's1', cancelling: true });
    expect(hook.result.current.canCancelGeneration).toBe(true);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // A fresher snapshot (seq 12) still closes it: explicit null
    // from a fresh snapshot is the server saying it ended.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, active_generation: null,
      run_stop: { ...settledRunStop, stream_id: 's1' },
      generation_snapshot_seq: 12,
    });
    expect(hook.result.current.activeGeneration).toBeNull();
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('rejected snapshot sequence can still apply over SSE', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    const bridge = hook.result.current.bridge;
    // HTTP load captures before fresher evidence; its snapshot
    // (seq 10, live s1) is then rejected by the capture guard.
    const staleCapture = bridge.captureGenerationSnapshot();
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, active_generation: null, run_stop: null,
      generation_snapshot_seq: 9,
    });
    act(() => {
      bridge.applyGenerationSnapshot({
        activeGeneration: { stream_id: 's1', cancelling: false },
        runStop: { ...unconfirmedRunStop, stream_id: 's1' },
        snapshotSeq: 10,
      }, staleCapture);
    });
    expect(hook.result.current.activeGeneration).toBeNull();
    // The same pair over SSE (same seq, never applied) must land:
    // the rejected copy raised only the seen watermark.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null,
      active_generation: { stream_id: 's1', cancelling: false },
      run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
      generation_snapshot_seq: 10,
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's1', cancelling: false });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    vi.unstubAllGlobals();
  });

  it('server restart epoch adopts smaller seq, late old instance cannot return', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    const bridge = hook.result.current.bridge;
    // Old instance: seq 20, live cancelling s1.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null,
      active_generation: { stream_id: 's1', cancelling: true },
      run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
      generation_snapshot_seq: 20,
      generation_snapshot_epoch: 'epoch-a',
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's1', cancelling: true });
    // Restart (clock may have moved backwards): the authoritative
    // SSE initial snapshot carries a new epoch with seq 1 and the
    // generation gone; it must land despite the smaller seq.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, active_generation: null, run_stop: null,
      generation_snapshot_seq: 1,
      generation_snapshot_epoch: 'epoch-b',
    });
    expect(hook.result.current.activeGeneration).toBeNull();
    expect(hook.result.current.hostStopWarning).toBeNull();
    // Late answer from the retired instance (HTTP or SSE) cannot
    // resurrect s1 or move the watermark back.
    const capture = bridge.captureGenerationSnapshot();
    act(() => {
      bridge.applyGenerationSnapshot({
        activeGeneration: { stream_id: 's1', cancelling: true },
        runStop: { ...unconfirmedRunStop, stream_id: 's1' },
        snapshotSeq: 21,
        snapshotEpoch: 'epoch-a',
      }, capture);
    });
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null,
      active_generation: { stream_id: 's1', cancelling: true },
      run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
      generation_snapshot_seq: 22,
      generation_snapshot_epoch: 'epoch-a',
    });
    expect(hook.result.current.activeGeneration).toBeNull();
    expect(hook.result.current.hostStopWarning).toBeNull();
    // New instance keeps working inside its epoch.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null,
      active_generation: { stream_id: 's2', cancelling: false },
      run_stop: { ...unconfirmedRunStop, stream_id: 's2' },
      generation_snapshot_seq: 2,
      generation_snapshot_epoch: 'epoch-b',
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's2', cancelling: false });
    vi.unstubAllGlobals();
  });

  it('settled workflow fact alone shows no warning', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, onStatusMessage, emitEvent } = connectTransport(fetchMock);
    emitEvent('session.workflow', {
      mode: 'ask', active_plan: null, active_task: null, auto_state: null,
      run_stop: settledRunStop,
    });
    emitEvent('session.workflow', {
      mode: 'ask', active_plan: null, active_task: null, auto_state: null,
      run_stop: null,
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    expect(onStatusMessage).not.toHaveBeenCalledWith(UNCONFIRMED_HOST_STOP_MESSAGE);
    vi.unstubAllGlobals();
  });

  it('restores the warning from the resync state snapshot', async () => {
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/state') {
        return Promise.resolve(jsonResponse({
          mode: 'ask', active_plan: null, active_task: null, auto_state: null,
          pending_decision: null, run_stop: unconfirmedRunStop,
        }));
      }
      if (/^\/ui\/api\/sessions\//.test(url)) {
        return Promise.resolve(jsonResponse({ session: { messages: [] } }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    emitEvent('session.resync_required', {});
    await waitFor(() => expect(hook.result.current.hostStopWarning)
      .toBe(UNCONFIRMED_HOST_STOP_MESSAGE));
    vi.unstubAllGlobals();
  });

  it('resync active_generation restores the live generation and binds the warning', async () => {
    let statePayload: Record<string, unknown> = {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, pending_decision: null,
      active_generation: { stream_id: 's2', cancelling: true },
      run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
    };
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/state') {
        return Promise.resolve(jsonResponse(statePayload));
      }
      if (/^\/ui\/api\/sessions\//.test(url)) {
        return Promise.resolve(jsonResponse({ session: { messages: [] } }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    // Warning restored for the stopped generation s1...
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    expect(hook.result.current.activeGeneration).toBeNull();
    // ...the resync snapshot reports a newer live generation s2: the
    // tab adopts it and the s1 warning is superseded, even though the
    // same snapshot still carries the s1 run_stop fact.
    emitEvent('session.resync_required', {});
    await waitFor(() => expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's2', cancelling: true }));
    expect(hook.result.current.hostStopWarning).toBeNull();
    expect(hook.result.current.chatStreamingState?.streamId).toBe('s2');
    // An unreadable active_generation claims nothing.
    statePayload = { ...statePayload, active_generation: { stream_id: 42 } };
    emitEvent('session.resync_required', {});
    await act(async () => { await Promise.resolve(); });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's2', cancelling: true });
    // Explicit null: no live generation; the adopted stream clears.
    statePayload = { ...statePayload, active_generation: null, run_stop: null };
    emitEvent('session.resync_required', {});
    await waitFor(() => expect(hook.result.current.activeGeneration).toBeNull());
    expect(hook.result.current.chatStreamingState).toBeNull();
    vi.unstubAllGlobals();
  });

  it.each(['chat.stream.done', 'chat.stream.error'])(
    'a resync snapshot captured before %s does not resurrect the finished stream',
    async (terminal) => {
      let resolveState: ((value: unknown) => void) | null = null;
      const fetchMock = vi.fn((url: string) => {
        if (url === '/ui/api/state') {
          return new Promise((resolve) => { resolveState = resolve; });
        }
        if (/^\/ui\/api\/sessions\//.test(url)) {
          return Promise.resolve(jsonResponse({ session: { messages: [] } }));
        }
        return Promise.reject(new Error(`unexpected fetch ${url}`));
      });
      const { hook, emitEvent } = connectTransport(fetchMock);
      // The GET captures active_generation s1 while it is live...
      emitEvent('session.resync_required', {});
      await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
        '/ui/api/state', expect.anything(),
      ));
      // ...the terminal lands before the response does...
      emitEvent('chat.stream.start', { stream_id: 's1' });
      emitEvent(terminal, { stream_id: 's1' });
      expect(hook.result.current.activeGeneration).toBeNull();
      expect(hook.result.current.chatStreamingState).toBeNull();
      // ...so the stale active fact is rejected whole: no current
      // stream, no empty streaming message beside the final answer.
      await act(async () => {
        resolveState?.(jsonResponse({
          session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
          auto_state: null, pending_decision: null, run_stop: null,
          active_generation: { stream_id: 's1', cancelling: false },
        }));
        await Promise.resolve();
      });
      expect(hook.result.current.activeGeneration).toBeNull();
      expect(hook.result.current.chatStreamingState).toBeNull();
      expect(hook.result.current.streamingAssistantCanvasMessage).toBeNull();
      // A live newer generation in the next snapshot still adopts.
      emitEvent('session.resync_required', {});
      await act(async () => {
        resolveState?.(jsonResponse({
          session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
          auto_state: null, pending_decision: null, run_stop: null,
          active_generation: { stream_id: 's2', cancelling: false },
        }));
        await Promise.resolve();
      });
      expect(hook.result.current.activeGeneration)
        .toEqual({ streamId: 's2', cancelling: false });
      expect(hook.result.current.chatStreamingState?.streamId).toBe('s2');
      vi.unstubAllGlobals();
    },
  );

  it('a resync snapshot captured before a cancel does not resurrect the settled stream', async () => {
    let resolveState: ((value: unknown) => void) | null = null;
    let resolveSend: ((value: unknown) => void) | null = null;
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/state') {
        return new Promise((resolve) => { resolveState = resolve; });
      }
      if (url === '/ui/api/chat/send') {
        return new Promise((resolve) => { resolveSend = resolve; });
      }
      if (url === '/ui/api/chat/cancel') {
        return Promise.resolve(jsonResponse({
          cancelled: true, session_id: 'C', stream_id: 's1',
        }));
      }
      if (/^\/ui\/api\/sessions\//.test(url)) {
        return Promise.resolve(jsonResponse({ session: { messages: [] } }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    let sendPromise: Promise<boolean> | null = null;
    act(() => {
      sendPromise = hook.result.current.handleSendChat({ content: 'long task' } as never);
    });
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/send', expect.anything(),
    ));
    emitEvent('session.resync_required', {});
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      '/ui/api/state', expect.anything(),
    ));
    emitEvent('chat.stream.start', { stream_id: 's1' });
    await act(async () => {
      await hook.result.current.handleCancelChat();
    });
    expect(hook.result.current.activeGeneration).toBeNull();
    await act(async () => {
      resolveState?.(jsonResponse({
        session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
        auto_state: null, pending_decision: null,
        active_generation: { stream_id: 's1', cancelling: true },
      }));
      await Promise.resolve();
    });
    expect(hook.result.current.activeGeneration).toBeNull();
    expect(hook.result.current.chatStreamingState).toBeNull();
    expect(hook.result.current.streamingAssistantCanvasMessage).toBeNull();
    await act(async () => {
      resolveSend?.(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    vi.unstubAllGlobals();
  });

  it('stale snapshot facts do not overwrite a newer live stream', async () => {
    let resolveState: ((value: unknown) => void) | null = null;
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/state') {
        return new Promise((resolve) => { resolveState = resolve; });
      }
      if (/^\/ui\/api\/sessions\//.test(url)) {
        return Promise.resolve(jsonResponse({ session: { messages: [] } }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    emitEvent('session.resync_required', {});
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      '/ui/api/state', expect.anything(),
    ));
    // A newer generation starts while the GET is in flight; the
    // snapshot's older active/run_stop facts predate it.
    emitEvent('chat.stream.start', { stream_id: 's2' });
    await act(async () => {
      resolveState?.(jsonResponse({
        session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
        auto_state: null, pending_decision: null,
        active_generation: { stream_id: 's1', cancelling: false },
        run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
      }));
      await Promise.resolve();
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's2', cancelling: false });
    expect(hook.result.current.chatStreamingState?.streamId).toBe('s2');
    expect(hook.result.current.hostStopWarning).toBeNull();
    // The same for a stale explicit null captured before s3 started.
    emitEvent('session.resync_required', {});
    emitEvent('chat.stream.start', { stream_id: 's3' });
    await act(async () => {
      resolveState?.(jsonResponse({
        session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
        auto_state: null, pending_decision: null, run_stop: null,
        active_generation: null,
      }));
      await Promise.resolve();
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's3', cancelling: false });
    expect(hook.result.current.chatStreamingState?.streamId).toBe('s3');
    vi.unstubAllGlobals();
  });

  it('a resync-closed live stream refreshes cancelling without recreating streaming', async () => {
    let resolveState: ((value: unknown) => void) | null = null;
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/state') {
        return new Promise((resolve) => { resolveState = resolve; });
      }
      if (/^\/ui\/api\/sessions\//.test(url)) {
        return Promise.resolve(jsonResponse({ session: { messages: [] } }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    emitEvent('chat.stream.start', { stream_id: 's1' });
    expect(hook.result.current.chatStreamingState?.streamId).toBe('s1');
    // resync_required abandons the local stream; the snapshot says
    // it is still live and cancelling. The known active generation
    // learns the flag, but no streaming message is recreated for a
    // stream this tab already closed.
    emitEvent('session.resync_required', {});
    expect(hook.result.current.chatStreamingState).toBeNull();
    await act(async () => {
      resolveState?.(jsonResponse({
        session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
        auto_state: null, pending_decision: null,
        active_generation: { stream_id: 's1', cancelling: true },
      }));
      await Promise.resolve();
    });
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's1', cancelling: true });
    expect(hook.result.current.chatStreamingState).toBeNull();
    // Once its terminal lands, a later snapshot cannot bring it back.
    emitEvent('chat.stream.done', { stream_id: 's1' });
    expect(hook.result.current.activeGeneration).toBeNull();
    emitEvent('session.resync_required', {});
    await act(async () => {
      resolveState?.(jsonResponse({
        session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
        auto_state: null, pending_decision: null,
        active_generation: { stream_id: 's1', cancelling: true },
      }));
      await Promise.resolve();
    });
    expect(hook.result.current.activeGeneration).toBeNull();
    expect(hook.result.current.chatStreamingState).toBeNull();
    vi.unstubAllGlobals();
  });

  it('a stale run_stop fact does not reappear after a newer stream finished', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    emitEvent('chat.stream.start', { stream_id: 's1' });
    emitEvent('chat.stream.done', { stream_id: 's1' });
    emitEvent('chat.stream.start', { stream_id: 's2' });
    emitEvent('chat.stream.done', { stream_id: 's2' });
    // Delayed workflow/decision facts for the older generation.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    emitEvent('decision.packet', {
      session_id: 'C', decision: null,
      workflow: {
        mode: 'ask', active_plan: null, active_task: null, auto_state: null,
        run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
      },
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    // The last seen generation's own fact still restores, and the
    // stale older fact neither replaces nor clears it.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: { ...unconfirmedRunStop, stream_id: 's2' },
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('decision.packet', {
      session_id: 'C', decision: null,
      workflow: {
        mode: 'ask', active_plan: null, active_task: null, auto_state: null,
        run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
      },
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    vi.unstubAllGlobals();
  });

  it('a late terminal of another stream does not clear the live stream warning', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    emitEvent('chat.stream.start', { stream_id: 's1' });
    emitEvent('chat.stream.start', { stream_id: 's2' });
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: { ...unconfirmedRunStop, stream_id: 's2' },
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('chat.stream.done', { stream_id: 's1' });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    expect(hook.result.current.chatStreamingState?.streamId).toBe('s2');
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's2', cancelling: false });
    vi.unstubAllGlobals();
  });

  it('explicit run_stop:null clears the warning, an absent field does not', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, onStatusMessage, emitEvent } = connectTransport(fetchMock);
    // Second tab: the warning is restored from the workflow fact...
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: unconfirmedRunStop,
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // ...an older payload without the field claims nothing...
    onStatusMessage.mockClear();
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null,
    });
    expect(onStatusMessage).not.toHaveBeenCalled();
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // ...and the fresh explicit reset (a new generation claimed the
    // slot in the other tab) clears it.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: null,
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    // The decision-workflow path follows the same rule.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: unconfirmedRunStop,
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    onStatusMessage.mockClear();
    emitEvent('decision.packet', {
      session_id: 'C', decision: null,
      workflow: { mode: 'ask', active_plan: null, active_task: null, auto_state: null },
    });
    expect(onStatusMessage).not.toHaveBeenCalled();
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('decision.packet', {
      session_id: 'C', decision: null,
      workflow: {
        mode: 'ask', active_plan: null, active_task: null, auto_state: null,
        run_stop: null,
      },
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('resync state: explicit run_stop:null clears, absent field does not', async () => {
    let statePayload: Record<string, unknown> = {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, pending_decision: null,
    };
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/state') {
        return Promise.resolve(jsonResponse(statePayload));
      }
      if (/^\/ui\/api\/sessions\//.test(url)) {
        return Promise.resolve(jsonResponse({ session: { messages: [] } }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: unconfirmedRunStop,
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('session.resync_required', {});
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      '/ui/api/state', expect.anything(),
    ));
    // Let the snapshot land: no run_stop field, warning survives.
    await act(async () => { await Promise.resolve(); });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    statePayload = { ...statePayload, run_stop: null };
    emitEvent('session.resync_required', {});
    await waitFor(() => expect(hook.result.current.hostStopWarning).toBeNull());
    vi.unstubAllGlobals();
  });

  it('a stale resync snapshot null does not erase a fresher local cancel warning', async () => {
    let resolveState: ((value: unknown) => void) | null = null;
    let resolveSend: ((value: unknown) => void) | null = null;
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/state') {
        return new Promise((resolve) => { resolveState = resolve; });
      }
      if (url === '/ui/api/chat/send') {
        return new Promise((resolve) => { resolveSend = resolve; });
      }
      if (url === '/ui/api/chat/cancel') {
        return Promise.resolve(jsonResponse({
          cancelled: true, session_id: 'C', stream_id: 's1',
          run_stop: unconfirmedRunStop,
        }));
      }
      if (/^\/ui\/api\/sessions\//.test(url)) {
        return Promise.resolve(jsonResponse({ session: { messages: [] } }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, onStatusMessage, emitEvent } = connectTransport(fetchMock);
    let sendPromise: Promise<boolean> | null = null;
    act(() => {
      sendPromise = hook.result.current.handleSendChat({ content: 'long task' } as never);
    });
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/send', expect.anything(),
    ));
    // The resync GET starts before the cancel; its snapshot predates
    // the settlement and carries the pre-cancel explicit null.
    emitEvent('session.resync_required', {});
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      '/ui/api/state', expect.anything(),
    ));
    await act(async () => {
      await hook.result.current.handleCancelChat();
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    await act(async () => {
      resolveState?.(jsonResponse({
        session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
        auto_state: null, pending_decision: null, run_stop: null,
      }));
      await Promise.resolve();
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    await act(async () => {
      resolveSend?.(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    expect(onStatusMessage).toHaveBeenLastCalledWith(null);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    vi.unstubAllGlobals();
  });

  const deferredCancelTransport = () => {
    let resolveSend: ((value: unknown) => void) | null = null;
    let resolveCancel: ((value: unknown) => void) | null = null;
    const sendResolvers: Array<(value: unknown) => void> = [];
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/chat/send') {
        return new Promise((resolve) => {
          resolveSend = resolve;
          sendResolvers.push(resolve);
        });
      }
      if (url === '/ui/api/chat/cancel') {
        return new Promise((resolve) => { resolveCancel = resolve; });
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const transport = connectTransport(fetchMock);
    const startSend = async () => {
      let sendPromise!: Promise<boolean>;
      act(() => {
        sendPromise = transport.hook.result.current
          .handleSendChat({ content: 'long task' } as never);
      });
      await waitFor(() => expect(transport.hook.result.current.sending).toBe(true));
      await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
        '/ui/api/chat/send', expect.anything(),
      ));
      return { sendPromise };
    };
    const startCancel = () => {
      let cancelPromise!: Promise<boolean>;
      act(() => {
        cancelPromise = transport.hook.result.current.handleCancelChat();
      });
      return cancelPromise;
    };
    return {
      ...transport, fetchMock, startSend, startCancel, sendResolvers,
      resolveSend: (value: unknown) => resolveSend?.(value),
      resolveCancel: (value: unknown) => resolveCancel?.(value),
    };
  };

  it('a deferred cancel response after a chat switch touches nothing', async () => {
    const t = deferredCancelTransport();
    const { sendPromise } = await t.startSend();
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    t.switchConversation('D');
    // The new chat starts streaming its own generation.
    t.emitEvent('chat.stream.start', { stream_id: 's2' });
    t.emitEvent('chat.stream.delta', { stream_id: 's2', delta: 'other chat' });
    t.onStatusMessage.mockClear();
    let cancelled = true;
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's1',
        run_stop: unconfirmedRunStop,
      }));
      cancelled = await cancelPromise;
    });
    expect(cancelled).toBe(false);
    expect(t.onStatusMessage).not.toHaveBeenCalled();
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    // The new chat keeps its sending/streaming state.
    expect(t.hook.result.current.sending).toBe(true);
    expect(t.hook.result.current.chatStreamingState)
      .toEqual({ streamId: 's2', content: 'other chat' });
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    vi.unstubAllGlobals();
  });

  it('a deferred cancel error after a chat switch stays silent', async () => {
    const t = deferredCancelTransport();
    const { sendPromise } = await t.startSend();
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    t.switchConversation('D');
    t.onStatusMessage.mockClear();
    let cancelled = true;
    await act(async () => {
      t.resolveCancel({
        ok: false, status: 504, headers: { get: () => null },
        json: async () => ({ error: { message: 'timeout' } }),
      });
      cancelled = await cancelPromise;
    });
    expect(cancelled).toBe(false);
    expect(t.onStatusMessage).not.toHaveBeenCalled();
    expect(t.hook.result.current.sending).toBe(true);
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    vi.unstubAllGlobals();
  });

  it('a late cancel after a newer stream in the same chat touches nothing', async () => {
    const t = deferredCancelTransport();
    const { sendPromise } = await t.startSend();
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    // A newer generation (another tab) starts and streams.
    t.emitEvent('chat.stream.start', { stream_id: 's2' });
    t.emitEvent('chat.stream.delta', { stream_id: 's2', delta: 'new answer' });
    t.onStatusMessage.mockClear();
    let cancelled = true;
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's1',
        run_stop: unconfirmedRunStop,
      }));
      cancelled = await cancelPromise;
    });
    expect(cancelled).toBe(false);
    expect(t.onStatusMessage).not.toHaveBeenCalled();
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    expect(t.hook.result.current.sending).toBe(true);
    expect(t.hook.result.current.chatStreamingState)
      .toEqual({ streamId: 's2', content: 'new answer' });
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    vi.unstubAllGlobals();
  });

  it('a late cancel after a newer send in the same chat touches nothing', async () => {
    const t = deferredCancelTransport();
    const { sendPromise: firstSend } = await t.startSend();
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    // The first generation settles on its own; a new send starts while
    // the cancel response is still in flight.
    await act(async () => {
      t.sendResolvers[0]?.(jsonResponse({ messages: [] }));
      await firstSend;
    });
    expect(t.hook.result.current.sending).toBe(false);
    const { sendPromise: secondSend } = await t.startSend();
    t.onStatusMessage.mockClear();
    let cancelled = true;
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's1',
        run_stop: unconfirmedRunStop,
      }));
      cancelled = await cancelPromise;
    });
    expect(cancelled).toBe(false);
    expect(t.onStatusMessage).not.toHaveBeenCalled();
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    expect(t.hook.result.current.sending).toBe(true);
    await act(async () => {
      t.sendResolvers[1]?.(jsonResponse({ messages: [] }));
      await secondSend;
    });
    vi.unstubAllGlobals();
  });

  it('a current cancel still settles UI and closes its stream', async () => {
    const t = deferredCancelTransport();
    const { sendPromise } = await t.startSend();
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    t.emitEvent('chat.stream.delta', { stream_id: 's1', delta: 'partial' });
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    let cancelled = false;
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's1',
        run_stop: settledRunStop,
      }));
      cancelled = await cancelPromise;
    });
    expect(cancelled).toBe(true);
    expect(t.hook.result.current.sending).toBe(false);
    expect(t.hook.result.current.chatStreamingState).toBeNull();
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    expect(t.onStatusMessage).toHaveBeenLastCalledWith(null);
    // A late delta from the cancelled stream must not resurrect it.
    t.emitEvent('chat.stream.delta', { stream_id: 's1', delta: 'late' });
    expect(t.hook.result.current.chatStreamingState).toBeNull();
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    vi.unstubAllGlobals();
  });
  it('unrelated status clearing cannot hide the warning banner', () => {
    // App wiring: the banner renders transport.hostStopWarning while
    // rename/settings/bootstrap/select completion only clear the
    // general status message. A workflow fact restored before
    // bootstrap/select finishes must survive their status clearing.
    let emit: ((event: MessageEvent<string>) => void) | null = null;
    vi.stubGlobal('EventSource', class {
      set onmessage(handler: (event: MessageEvent<string>) => void) { emit = handler; }
      set onopen(_handler: unknown) {}
      set onerror(_handler: unknown) {}
      close() {}
    });
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new Error('no fetch expected'))));
    let setStatusMessage: ((message: string | null) => void) | null = null;
    const Harness = () => {
      const [statusMessage, setStatus] = useState<string | null>(null);
      setStatusMessage = setStatus;
      const transport = useSessionTransport({
        sessionHeader: 'X-Test', selectedConversation: 'C',
        forceCanvasNext: false,
        consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(),
        onStatusMessage: setStatus, onStreamWarning: vi.fn(),
        onRuntimePayload: vi.fn(), onOpenStreamedArtifact: vi.fn(),
        setArtifactViewerArtifactId: vi.fn(), loadSessions: async () => [],
      });
      return createElement(
        'div', null,
        createElement(HostStopWarningBanner, { message: transport.hostStopWarning }),
        createElement('div', null, statusMessage ?? ''),
      );
    };
    render(createElement(BrowserSubjectProvider, {
      subject: 'a'.repeat(64), children: createElement(Harness),
    }));
    const emitEvent = (type: string, payload: unknown) => {
      act(() => {
        emit?.({ data: JSON.stringify({ type, payload }) } as MessageEvent<string>);
      });
    };
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: unconfirmedRunStop,
    });
    expect(screen.getByRole('alert').textContent).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // Successful rename / folder move / download: setStatusMessage(null).
    act(() => { setStatusMessage?.(null); });
    expect(screen.getByRole('alert').textContent).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // Another operation reports, then bootstrap/select completion
    // clears the status after the workflow fact already restored it.
    act(() => { setStatusMessage?.('Settings saved.'); });
    act(() => { setStatusMessage?.(null); });
    expect(screen.getByRole('alert').textContent).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // Only the fact's own rules clear it.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: settledRunStop,
    });
    expect(screen.queryByRole('alert')).toBeNull();
    vi.unstubAllGlobals();
  });

  // Stream A finished, the user sent B and pressed cancel before B's
  // first SSE event. B's stream.start during the cancel wait is the
  // first observation of the already-sent B, not a newer generation.
  const cancelBeforeFirstStreamEvent = async () => {
    const t = deferredCancelTransport();
    const { sendPromise: firstSend } = await t.startSend();
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    t.emitEvent('chat.stream.delta', { stream_id: 's1', delta: 'answer A' });
    t.emitEvent('chat.stream.done', { stream_id: 's1' });
    await act(async () => {
      t.sendResolvers[0]?.(jsonResponse({ messages: [] }));
      await firstSend;
    });
    expect(t.hook.result.current.sending).toBe(false);
    const { sendPromise: secondSend } = await t.startSend();
    await waitFor(() => expect(t.sendResolvers).toHaveLength(2));
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    t.emitEvent('chat.stream.start', { stream_id: 's2' });
    t.emitEvent('chat.stream.delta', { stream_id: 's2', delta: 'answer B' });
    return { t, secondSend, cancelPromise };
  };

  it('cancel before the first SSE event of the current send still applies', async () => {
    const { t, secondSend, cancelPromise } = await cancelBeforeFirstStreamEvent();
    let cancelled = false;
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's2',
        run_stop: unconfirmedRunStop,
      }));
      cancelled = await cancelPromise;
    });
    expect(cancelled).toBe(true);
    expect(t.hook.result.current.sending).toBe(false);
    expect(t.hook.result.current.chatStreamingState).toBeNull();
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    await act(async () => {
      t.sendResolvers[1]?.(jsonResponse({ messages: [] }));
      await secondSend;
    });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    vi.unstubAllGlobals();
  });

  it('a 504 for a cancel before the first SSE event is shown', async () => {
    const { t, secondSend, cancelPromise } = await cancelBeforeFirstStreamEvent();
    let cancelled = true;
    await act(async () => {
      t.resolveCancel({
        ok: false, status: 504, headers: { get: () => null },
        json: async () => ({ error: { message: 'stop timeout' } }),
      });
      cancelled = await cancelPromise;
    });
    expect(cancelled).toBe(false);
    expect(t.onStatusMessage).toHaveBeenLastCalledWith('stop timeout');
    // The stop is unconfirmed: sending and B's stream stay visible.
    expect(t.hook.result.current.sending).toBe(true);
    expect(t.hook.result.current.chatStreamingState)
      .toEqual({ streamId: 's2', content: 'answer B' });
    await act(async () => {
      t.sendResolvers[1]?.(jsonResponse({ messages: [] }));
      await secondSend;
    });
    vi.unstubAllGlobals();
  });

  it('a truly newer stream after the current send still stales its cancel', async () => {
    const { t, secondSend, cancelPromise } = await cancelBeforeFirstStreamEvent();
    // B was observed; a further generation (another tab) starts while
    // B's cancel answer is still in flight.
    t.emitEvent('chat.stream.start', { stream_id: 's3' });
    t.emitEvent('chat.stream.delta', { stream_id: 's3', delta: 'answer C' });
    t.onStatusMessage.mockClear();
    let cancelled = true;
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's2',
        run_stop: unconfirmedRunStop,
      }));
      cancelled = await cancelPromise;
    });
    expect(cancelled).toBe(false);
    expect(t.onStatusMessage).not.toHaveBeenCalled();
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    expect(t.hook.result.current.sending).toBe(true);
    expect(t.hook.result.current.chatStreamingState)
      .toEqual({ streamId: 's3', content: 'answer C' });
    await act(async () => {
      t.sendResolvers[1]?.(jsonResponse({ messages: [] }));
      await secondSend;
    });
    vi.unstubAllGlobals();
  });

  // Codex P2 on #371: generation A's STOP waits on the bridge while
  // another tab already starts B. The server refuses A's late
  // settlement as the workflow fact and B's claim publishes no
  // session.workflow (the fact was still null), so no workflow reset
  // ever follows. A's cancel answer lands before B's SSE events and
  // legitimately shows the warning; observing B's stream -- a plain
  // Ask with no workflow event -- must then drop the stale warning.
  it('a newer stream from another tab clears the stale warning', async () => {
    const t = deferredCancelTransport();
    const { sendPromise } = await t.startSend();
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    t.emitEvent('chat.stream.delta', { stream_id: 's1', delta: 'answer A' });
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    let cancelled = false;
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's1',
        run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
      }));
      cancelled = await cancelPromise;
    });
    expect(cancelled).toBe(true);
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // B starts in another tab; no session.workflow reset follows.
    t.emitEvent('chat.stream.start', { stream_id: 's2' });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    t.emitEvent('chat.stream.delta', { stream_id: 's2', delta: 'answer B' });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    expect(t.hook.result.current.chatStreamingState)
      .toEqual({ streamId: 's2', content: 'answer B' });
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('a workflow-restored warning clears when the next stream is observed', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    // Fresh tab: the fact itself names the stopped generation.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // The stopped stream's own late terminal is not a newer
    // generation and must not clear its warning.
    emitEvent('chat.stream.done', { stream_id: 's1' });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // Another tab's plain Ask: stream events only, no workflow reset.
    emitEvent('chat.stream.start', { stream_id: 's2' });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('a legacy workflow warning without stream_id clears on the next stream', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    // This tab watched generation A finish; the restored fact
    // predates the stream_id field and binds to the last seen stream.
    emitEvent('chat.stream.start', { stream_id: 's1' });
    emitEvent('chat.stream.done', { stream_id: 's1' });
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: unconfirmedRunStop,
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('chat.stream.start', { stream_id: 's2' });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('closed and stopped streams never clear the warning', async () => {
    const t = deferredCancelTransport();
    const { sendPromise } = await t.startSend();
    // An older stream this tab already saw finish.
    t.emitEvent('chat.stream.start', { stream_id: 's0' });
    t.emitEvent('chat.stream.done', { stream_id: 's0' });
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's1',
        run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
      }));
      await cancelPromise;
    });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // Late events of the closed older stream and of the stopped
    // stream itself are not a newer generation.
    t.emitEvent('chat.stream.start', { stream_id: 's0' });
    t.emitEvent('chat.stream.delta', { stream_id: 's0', delta: 'stale' });
    t.emitEvent('chat.stream.done', { stream_id: 's0' });
    t.emitEvent('chat.stream.delta', { stream_id: 's1', delta: 'late' });
    t.emitEvent('chat.stream.done', { stream_id: 's1' });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    expect(t.hook.result.current.chatStreamingState).toBeNull();
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    vi.unstubAllGlobals();
  });

  it('a stale workflow fact does not reappear beside a live newer stream', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    emitEvent('chat.stream.start', { stream_id: 's2' });
    emitEvent('chat.stream.delta', { stream_id: 's2', delta: 'answer B' });
    // The previous generation's fact arrives after B is already live.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    expect(hook.result.current.chatStreamingState)
      .toEqual({ streamId: 's2', content: 'answer B' });
    vi.unstubAllGlobals();
  });

  // Fix-pass 3 semantics for the warning itself: cancel answered
  // before the current send's first SSE event. That first observation
  // is the stopped generation, not a newer one -- with the stream id
  // known from the answer, and with an older server that names none.
  it('the first stream event of the stopped send does not clear its warning', async () => {
    const t = deferredCancelTransport();
    const { sendPromise: firstSend } = await t.startSend();
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    t.emitEvent('chat.stream.done', { stream_id: 's1' });
    await act(async () => {
      t.sendResolvers[0]?.(jsonResponse({ messages: [] }));
      await firstSend;
    });
    const { sendPromise: secondSend } = await t.startSend();
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's2',
        run_stop: { ...unconfirmedRunStop, stream_id: 's2' },
      }));
      await cancelPromise;
    });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // B's own first SSE events arrive after its cancel answer.
    t.emitEvent('chat.stream.start', { stream_id: 's2' });
    t.emitEvent('chat.stream.delta', { stream_id: 's2', delta: 'answer B' });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // A truly newer generation does clear it.
    t.emitEvent('chat.stream.start', { stream_id: 's3' });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    await act(async () => {
      t.sendResolvers[1]?.(jsonResponse({ messages: [] }));
      await secondSend;
    });
    vi.unstubAllGlobals();
  });

  it('an unknown-owner warning survives the first observation of the send', async () => {
    const t = deferredCancelTransport();
    const { sendPromise } = await t.startSend();
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    // Older server: the answer names no stream at all.
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', run_stop: unconfirmedRunStop,
      }));
      await cancelPromise;
    });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // First observation of this send's own stream: not a newer
    // generation, the warning stays.
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    t.emitEvent('chat.stream.delta', { stream_id: 's1', delta: 'answer' });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // The next generation after it clears the warning.
    t.emitEvent('chat.stream.done', { stream_id: 's1' });
    t.emitEvent('chat.stream.start', { stream_id: 's2' });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    vi.unstubAllGlobals();
  });

  // Fix-pass 7/8 (Codex P2, DOT P2 on #371): a local send never
  // clears the warning by itself -- no HTTP answer proves a
  // generation started (/end-session answers 200 with a confirmation
  // request, an idempotent replay repeats a stored answer, the root
  // gate answers 202; none claims the run_stop slot). It clears
  // only on evidence: the claim's workflow reset/settled fact,
  // observation of the new generation's stream, or a session change.
  // Every refusal and non-start answer leaves it shown.
  const showWorkflowWarning = (
    emitEvent: (type: string, payload: unknown) => void,
  ) => {
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
    });
  };
  const errorResponse = (status: number, message: string) => ({
    ok: false, status, headers: { get: () => null },
    json: async () => ({ error: { message } }),
  });

  it('a pending-send conflict keeps the warning and sends nothing', async () => {
    const fetchMock = vi.fn(() => Promise.resolve(jsonResponse({ messages: [] })));
    const { hook, emitEvent } = connectTransport(fetchMock);
    showWorkflowWarning(emitEvent);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // An empty send is refused before anything else and keeps it too.
    await act(async () => {
      expect(await hook.result.current.handleSendChat({ content: '  ' } as never))
        .toBe(false);
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // A previous send's unconfirmed key is still in localStorage.
    localStorage.setItem('slavikai:pending-send:C', JSON.stringify({
      key: 'old-key', fingerprint: 'deadbeef', regenerated: false,
    }));
    const confirmMock = vi.fn(() => false);
    vi.stubGlobal('confirm', confirmMock);
    await act(async () => {
      expect(await hook.result.current.handleSendChat({ content: 'another text' } as never))
        .toBe(false);
    });
    expect(fetchMock).not.toHaveBeenCalled();
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // Discarding the old key is a separate action: still no
    // generation started, so the warning stays.
    confirmMock.mockReturnValue(true);
    await act(async () => {
      expect(await hook.result.current.handleSendChat({ content: 'another text' } as never))
        .toBe(false);
    });
    expect(fetchMock).not.toHaveBeenCalled();
    expect(localStorage.getItem('slavikai:pending-send:C')).toBeNull();
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // The next send answers ok, but no stream or workflow evidence
    // of a start was observed: the warning stays until the claim's
    // workflow reset arrives.
    await act(async () => {
      expect(await hook.result.current.handleSendChat({ content: 'another text' } as never))
        .toBe(true);
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: null,
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('neighbouring pre-HTTP send refusals keep the warning', async () => {
    const fetchMock = vi.fn((url: string) => {
      if (/\/messages\/last$/.test(url)) {
        return Promise.resolve(errorResponse(409, 'cannot delete'));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    showWorkflowWarning(emitEvent);
    // Storage refusal while persisting the pending-send identity.
    const setItem = vi.spyOn(Storage.prototype, 'setItem')
      .mockImplementation(() => { throw new Error('quota'); });
    await act(async () => {
      expect(await hook.result.current.handleSendChat({ content: 'next' } as never))
        .toBe(false);
    });
    setItem.mockRestore();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // A corrupt pending-send identity is refused before dispatch.
    localStorage.setItem('slavikai:pending-send:C', 'not json');
    await act(async () => {
      expect(await hook.result.current.handleSendChat({ content: 'next' } as never))
        .toBe(false);
    });
    expect(fetchMock).not.toHaveBeenCalled();
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // Regeneration without a target answer.
    localStorage.clear();
    await act(async () => {
      expect(await hook.result.current.handleSendChat(
        { content: 'again', regenerateLast: true } as never,
      )).toBe(false);
    });
    expect(fetchMock).not.toHaveBeenCalled();
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // The regeneration delete is refused: the send itself never goes
    // out and no generation starts.
    localStorage.clear();
    await act(async () => {
      expect(await hook.result.current.handleSendChat(
        { content: 'again', regenerateLast: true, regenerationTargetId: 'm1' } as never,
      )).toBe(false);
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toContain('/messages/last');
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    vi.unstubAllGlobals();
  });

  it('HTTP refusal, lost connection, the 202 root gate and a bare ok keep the warning; the new stream clears it', async () => {
    let mode: 'refuse' | 'network' | 'gate' | 'ok' = 'refuse';
    const fetchMock = vi.fn(() => {
      if (mode === 'refuse') {
        return Promise.resolve(errorResponse(409, 'generation in progress'));
      }
      if (mode === 'network') {
        return Promise.reject(new Error('connection lost'));
      }
      if (mode === 'gate') {
        return Promise.resolve({ ...jsonResponse({ messages: [] }), status: 202 });
      }
      return Promise.resolve(jsonResponse({ messages: [] }));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    showWorkflowWarning(emitEvent);
    vi.stubGlobal('confirm', vi.fn(() => false));
    const send = async () => {
      let result = false;
      await act(async () => {
        result = await hook.result.current.handleSendChat({ content: 'next' } as never);
      });
      return result;
    };
    // The server refused before claiming the run_stop slot.
    expect(await send()).toBe(false);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // No response, no stream, no workflow evidence of a start.
    mode = 'network';
    expect(await send()).toBe(false);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // 202 root gate: a decision exists, no generation started yet.
    mode = 'gate';
    expect(await send()).toBe(true);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // A bare ok is not evidence of a start either (it may be an
    // /end-session answer or an idempotent replay): still shown.
    mode = 'ok';
    expect(await send()).toBe(true);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // The new generation's stream is the evidence that clears it.
    emitEvent('chat.stream.start', { stream_id: 's2' });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('a failure after an ok response without start evidence keeps the warning', async () => {
    const fetchMock = vi.fn(() => Promise.resolve({
      ok: true, status: 200, headers: { get: () => null },
      json: async () => { throw new Error('bad json'); },
    }));
    const { hook, emitEvent } = connectTransport(fetchMock);
    showWorkflowWarning(emitEvent);
    await act(async () => {
      expect(await hook.result.current.handleSendChat({ content: 'next' } as never))
        .toBe(false);
    });
    // The response body was unreadable and no stream/workflow start
    // evidence was observed, so nothing superseded the fact yet;
    // the claim's workflow reset clears it when it arrives.
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: null,
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  // The fresher fact lands while the send request is in flight: the
  // fetch mock applies it before answering with the refusal. The
  // refusal itself neither clears nor resurrects the warning.
  const refusedSendWithDuringFlight = (
    duringFlight: (t: ReturnType<typeof connectTransport>) => void,
  ) => {
    let transport: ReturnType<typeof connectTransport> | null = null;
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/chat/send' && transport) {
        duringFlight(transport);
        return Promise.resolve(errorResponse(409, 'generation in progress'));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    transport = connectTransport(fetchMock);
    showWorkflowWarning(transport.emitEvent);
    window.confirm = vi.fn(() => false);
    return transport;
  };
  const sendRefused = async (t: ReturnType<typeof connectTransport>) => {
    await act(async () => {
      expect(await t.hook.result.current.handleSendChat({ content: 'next' } as never))
        .toBe(false);
    });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
  };

  it('a refused send does not resurrect the warning beside a newer stream', async () => {
    // Another tab's generation starts while this request is refused.
    const t = refusedSendWithDuringFlight((transport) => {
      transport.emitEvent('chat.stream.start', { stream_id: 's2' });
    });
    await sendRefused(t);
    vi.unstubAllGlobals();
  });

  it('a refused send does not resurrect the warning after a workflow reset', async () => {
    const t = refusedSendWithDuringFlight((transport) => {
      transport.emitEvent('session.workflow', {
        session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
        auto_state: null, run_stop: null,
      });
    });
    await sendRefused(t);
    vi.unstubAllGlobals();
  });

  it('a refused send does not resurrect the warning after a session change', async () => {
    const t = refusedSendWithDuringFlight((transport) => {
      transport.hook.result.current.bridge.clearConversationState();
    });
    await sendRefused(t);
    vi.unstubAllGlobals();
  });

  it('unknown host stop shows from cancel and workflow; a legacy fact survives the first stream only', async () => {
    const t = deferredCancelTransport();
    const { sendPromise } = await t.startSend();
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's1',
        // Attempted, but neither settled nor explicitly unconfirmed.
        run_stop: { attempted: true, settled: true, stream_id: 's1' },
      }));
      await cancelPromise;
    });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    vi.unstubAllGlobals();

    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null,
      run_stop: { attempted: true, settled: false, unconfirmed: false, stream_id: 's1' },
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: settledRunStop,
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    // Legacy fact without stream_id in a fresh tab: the owner is
    // unknown, so the first observed stream may be the stopped
    // generation itself and must not clear it; the next one does.
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: unconfirmedRunStop,
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('chat.stream.start', { stream_id: 's1' });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('chat.stream.done', { stream_id: 's1' });
    emitEvent('chat.stream.start', { stream_id: 's2' });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('a session change and an approval continuation clear the warning', () => {
    const fetchMock = vi.fn(() => Promise.reject(new Error('no fetch expected')));
    const { hook, emitEvent } = connectTransport(fetchMock);
    showWorkflowWarning(emitEvent);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    act(() => {
      hook.result.current.bridge.clearConversationState();
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    // The approval continuation claims the run_stop slot; its
    // decision workflow carries the explicit reset.
    showWorkflowWarning(emitEvent);
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('decision.packet', {
      session_id: 'C', decision: null,
      workflow: {
        mode: 'ask', active_plan: null, active_task: null, auto_state: null,
        run_stop: null,
      },
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  // Fix-pass 8 (DOT P2 on #371): ok answers that start no generation
  // must not erase the warning. /end-session answers 200 with a
  // confirmation decision and no workflow fact; an idempotent replay
  // repeats the stored answer. Neither claims the run_stop slot.
  it('an /end-session 200 confirmation request keeps the warning', async () => {
    const fetchMock = vi.fn(() => Promise.resolve(jsonResponse({
      session_id: 'C',
      decision: { id: 'd1', decision_type: 'end_session', status: 'pending' },
      messages: [], output: null, lane: 'chat',
    })));
    const { hook, emitEvent } = connectTransport(fetchMock);
    showWorkflowWarning(emitEvent);
    await act(async () => {
      expect(await hook.result.current.handleSendChat(
        { content: '/end-session' } as never,
      )).toBe(true);
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // Rejecting the end-session decision starts nothing either; only
    // a later generation's claim/stream clears the fact.
    emitEvent('chat.stream.start', { stream_id: 's2' });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('an idempotent replay of a stored ok answer keeps the warning', async () => {
    // The stored payload of a completed generation, replayed for a
    // retried key: HTTP 200, messages present, but no new generation
    // started and no stream/workflow evidence accompanies it.
    const fetchMock = vi.fn(() => Promise.resolve(jsonResponse({
      session_id: 'C',
      messages: [{
        message_id: 'm1', role: 'assistant', content: 'done', lane: 'chat',
      }],
      output: null, lane: 'chat',
    })));
    const { hook, emitEvent } = connectTransport(fetchMock);
    showWorkflowWarning(emitEvent);
    await act(async () => {
      expect(await hook.result.current.handleSendChat({ content: 'next' } as never))
        .toBe(true);
    });
    expect(hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: null,
    });
    expect(hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('a successful send clears the warning only on stream/workflow evidence during flight', async () => {
    const t = deferredCancelTransport();
    showWorkflowWarning(t.emitEvent);
    const { sendPromise } = await t.startSend();
    // In flight, nothing observed yet: the warning is still shown.
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // The claim's workflow reset is the start evidence.
    t.emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: null,
    });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    // Same for the stream alone, with no workflow reset following.
    showWorkflowWarning(t.emitEvent);
    const second = await t.startSend();
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    t.emitEvent('chat.stream.start', { stream_id: 's2' });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    await act(async () => {
      t.sendResolvers[1]?.(jsonResponse({ messages: [] }));
      await second.sendPromise;
    });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('an unknown-owner warning clears on the stream of a send dispatched after it', async () => {
    const t = deferredCancelTransport();
    // Legacy fact without stream_id in a fresh tab: owner unknown,
    // no last-seen stream to step from.
    t.emitEvent('session.workflow', {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, run_stop: unconfirmedRunStop,
    });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    const { sendPromise } = await t.startSend();
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // This send's generation stream: started after the stopped one
    // settled, so it supersedes despite the unknown owner.
    t.emitEvent('chat.stream.start', { stream_id: 's2' });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    vi.unstubAllGlobals();
  });

  it('a refused send does not lose the last-seen stream for an unknown-owner warning', async () => {
    const t = deferredCancelTransport();
    const { sendPromise } = await t.startSend();
    const cancelPromise = t.startCancel();
    await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    // Older server: no stream named, owner stays unknown.
    await act(async () => {
      t.resolveCancel(jsonResponse({
        cancelled: true, session_id: 'C', run_stop: unconfirmedRunStop,
      }));
      await cancelPromise;
    });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    t.emitEvent('chat.stream.done', { stream_id: 's1' });
    await act(async () => {
      t.resolveSend(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    // A bare ok settled the send; the warning and its last-seen
    // stream survive for the generation-step rule.
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    window.confirm = vi.fn(() => false);
    const refused = await t.startSend();
    await act(async () => {
      t.sendResolvers[1]?.(errorResponse(409, 'generation in progress'));
      expect(await refused.sendPromise).toBe(false);
    });
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // The next generation still clears it in one step.
    t.emitEvent('chat.stream.start', { stream_id: 's2' });
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('a cancel answered not_attempted or absent keeps the previous warning; settled clears it', async () => {
    const t = deferredCancelTransport();
    showWorkflowWarning(t.emitEvent);
    const cancelWith = async (payload: unknown, sendIndex: number) => {
      const { sendPromise } = await t.startSend();
      await waitFor(() => expect(
        t.fetchMock.mock.calls.filter(
          (call: unknown[]) => call[0] === '/ui/api/chat/send',
        ),
      ).toHaveLength(sendIndex + 1));
      const cancelPromise = t.startCancel();
      await waitFor(() => expect(t.fetchMock).toHaveBeenCalledWith(
        '/ui/api/chat/cancel', expect.anything(),
      ));
      let cancelled = false;
      await act(async () => {
        t.resolveCancel(jsonResponse(payload));
        cancelled = await cancelPromise;
      });
      expect(cancelled).toBe(true);
      await act(async () => {
        t.sendResolvers[sendIndex]?.(jsonResponse({ messages: [] }));
        await sendPromise;
      });
    };
    // No bound run: the server attempted no host STOP and left the
    // previous workflow fact authoritative.
    await cancelWith({
      cancelled: true, session_id: 'C', stream_id: null,
      run_stop: {
        attempted: false, settled: false, unconfirmed: false,
        reason: 'no_bound_run', stream_id: null,
      },
    }, 0);
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // An older server naming no fact at all claims nothing either.
    await cancelWith({ cancelled: true, session_id: 'C', stream_id: 's2' }, 1);
    expect(t.hook.result.current.hostStopWarning).toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // Only an attempted, settled host stop clears it.
    await cancelWith({
      cancelled: true, session_id: 'C', stream_id: 's3',
      run_stop: { ...settledRunStop, stream_id: 's3' },
    }, 2);
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });
  // Derived generation fact (Codex P2 on #375): Stop availability
  // and the cancel guard read generationActive/canCancelGeneration,
  // never the local sending flag alone. The table below walks the
  // restoration sources x Stop availability x terminal outcomes.
  const resyncTransport = (
    statePayloadRef: { current: Record<string, unknown> },
    cancelPayloads: unknown[],
  ) => {
    const fetchMock = vi.fn((url: string, _init?: { headers?: Record<string, string> }) => {
      if (url === '/ui/api/state') {
        return Promise.resolve(jsonResponse(statePayloadRef.current));
      }
      if (url === '/ui/api/chat/cancel') {
        const payload = cancelPayloads.shift();
        return Promise.resolve(
          payload && typeof payload === 'object' && 'ok' in payload
            ? payload
            : jsonResponse(payload),
        );
      }
      if (/^\/ui\/api\/sessions\//.test(url)) {
        return Promise.resolve(jsonResponse({ session: { messages: [] } }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const transport = connectTransport(fetchMock);
    const cancelCalls = () => fetchMock.mock.calls
      .filter((call: unknown[]) => call[0] === '/ui/api/chat/cancel');
    return { ...transport, fetchMock, cancelCalls };
  };
  const stateWith = (activeGeneration: unknown) => ({
    current: {
      session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
      auto_state: null, pending_decision: null, run_stop: null,
      ...(activeGeneration === 'absent'
        ? {}
        : { active_generation: activeGeneration }),
    } as Record<string, unknown>,
  });

  it('resync-restored foreign generation offers Stop and cancel really sends (Codex P2)', async () => {
    const state = stateWith({ stream_id: 's2', cancelling: false });
    const t = resyncTransport(state, [{
      cancelled: true, session_id: 'C', stream_id: 's2',
      run_stop: { ...unconfirmedRunStop, stream_id: 's2' },
    }]);
    // This tab never sent: no generation known, cancel is a no-op
    // without a request.
    expect(t.hook.result.current.sending).toBe(false);
    expect(t.hook.result.current.generationActive).toBe(false);
    expect(t.hook.result.current.canCancelGeneration).toBe(false);
    await act(async () => {
      expect(await t.hook.result.current.handleCancelChat()).toBe(false);
    });
    expect(t.cancelCalls()).toHaveLength(0);
    // Resync restores the other tab's generation: Stop becomes
    // available although sending stays false.
    t.emitEvent('session.resync_required', {});
    await waitFor(() => expect(t.hook.result.current.generationActive).toBe(true));
    expect(t.hook.result.current.sending).toBe(false);
    expect(t.hook.result.current.generationCancelling).toBe(false);
    expect(t.hook.result.current.canCancelGeneration).toBe(true);
    expect(t.hook.result.current.chatStreamingState?.streamId).toBe('s2');
    // Cancel from the restored tab sends the request bound to this
    // session; the confirmed answer settles the derived fact and
    // the unconfirmed host stop still warns (warning only on fact).
    let cancelled = false;
    await act(async () => {
      cancelled = await t.hook.result.current.handleCancelChat();
    });
    expect(cancelled).toBe(true);
    expect(t.cancelCalls()).toHaveLength(1);
    expect(t.cancelCalls()[0][1]).toMatchObject({
      method: 'POST',
      headers: { 'X-Test': 'C', 'Content-Type': 'application/json' },
      // The request names the shown generation; the server
      // CAS-checks it instead of stopping whatever is live.
      body: JSON.stringify({ expected_stream_id: 's2' }),
    });
    expect(t.hook.result.current.generationActive).toBe(false);
    expect(t.hook.result.current.canCancelGeneration).toBe(false);
    expect(t.hook.result.current.chatStreamingState).toBeNull();
    expect(t.hook.result.current.hostStopWarning)
      .toBe(UNCONFIRMED_HOST_STOP_MESSAGE);
    // Repeat cancel after the confirmed stop is a no-op.
    await act(async () => {
      expect(await t.hook.result.current.handleCancelChat()).toBe(false);
    });
    expect(t.cancelCalls()).toHaveLength(1);
    vi.unstubAllGlobals();
  });

  it('a server-cancelling restored generation can be joined, unconfirmed stays retryable', async () => {
    const state = stateWith({ stream_id: 's2', cancelling: true });
    const t = resyncTransport(state, [
      { cancelled: false, session_id: 'C', stream_id: 's2' },
      {
        cancelled: true, session_id: 'C', stream_id: 's2',
        run_stop: { ...settledRunStop, stream_id: 's2' },
      },
    ]);
    t.emitEvent('session.resync_required', {});
    await waitFor(() => expect(t.hook.result.current.generationActive).toBe(true));
    // The server fact says a cancel is already in flight; joining
    // it (idempotent server cancel) is still offered, so an
    // unconfirmed stop from the other tab is retryable here.
    expect(t.hook.result.current.generationCancelling).toBe(true);
    expect(t.hook.result.current.canCancelGeneration).toBe(true);
    await act(async () => {
      expect(await t.hook.result.current.handleCancelChat()).toBe(false);
    });
    expect(t.cancelCalls()).toHaveLength(1);
    expect(t.onStatusMessage).toHaveBeenLastCalledWith(
      'Остановка не подтверждена: генерация может ещё идти.',
    );
    // Unconfirmed: generation and Stop both stay, repeat sends.
    expect(t.hook.result.current.generationActive).toBe(true);
    expect(t.hook.result.current.canCancelGeneration).toBe(true);
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    await act(async () => {
      expect(await t.hook.result.current.handleCancelChat()).toBe(true);
    });
    expect(t.cancelCalls()).toHaveLength(2);
    expect(t.hook.result.current.generationActive).toBe(false);
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('absent and unknown active_generation claim nothing, explicit null clears', async () => {
    const state = stateWith('absent');
    const t = resyncTransport(state, []);
    // Absent (older server): no invented Stop.
    t.emitEvent('session.resync_required', {});
    await act(async () => { await Promise.resolve(); });
    expect(t.hook.result.current.generationActive).toBe(false);
    // Unknown (unreadable): still no invented Stop, cancel no-op.
    state.current = stateWith({ stream_id: 42 }).current;
    t.emitEvent('session.resync_required', {});
    await act(async () => { await Promise.resolve(); });
    expect(t.hook.result.current.generationActive).toBe(false);
    expect(t.hook.result.current.canCancelGeneration).toBe(false);
    // Adopt a live generation, then absent/unknown claim nothing
    // over the known fact.
    state.current = stateWith({ stream_id: 's1', cancelling: false }).current;
    t.emitEvent('session.resync_required', {});
    await waitFor(() => expect(t.hook.result.current.generationActive).toBe(true));
    state.current = stateWith('absent').current;
    t.emitEvent('session.resync_required', {});
    await act(async () => { await Promise.resolve(); });
    expect(t.hook.result.current.generationActive).toBe(true);
    state.current = stateWith('garbage').current;
    t.emitEvent('session.resync_required', {});
    await act(async () => { await Promise.resolve(); });
    expect(t.hook.result.current.generationActive).toBe(true);
    // Explicit null is the server saying idle: Stop clears.
    state.current = stateWith(null).current;
    t.emitEvent('session.resync_required', {});
    await waitFor(() => expect(t.hook.result.current.generationActive).toBe(false));
    expect(t.hook.result.current.chatStreamingState).toBeNull();
    await act(async () => {
      expect(await t.hook.result.current.handleCancelChat()).toBe(false);
    });
    expect(t.cancelCalls()).toHaveLength(0);
    vi.unstubAllGlobals();
  });

  it.each(['chat.stream.done', 'chat.stream.error'])(
    'terminal %s after snapshot adopt removes Stop and the closed stream never resurrects',
    async (terminal) => {
      const state = stateWith({ stream_id: 's1', cancelling: false });
      const t = resyncTransport(state, []);
      t.emitEvent('session.resync_required', {});
      await waitFor(() => expect(t.hook.result.current.canCancelGeneration).toBe(true));
      t.emitEvent(terminal, { stream_id: 's1' });
      expect(t.hook.result.current.generationActive).toBe(false);
      expect(t.hook.result.current.canCancelGeneration).toBe(false);
      // Late progress/start/tool of the closed stream and a stale
      // snapshot naming it again resurrect nothing.
      t.emitEvent('chat.stream.delta', { stream_id: 's1', delta: 'late' });
      t.emitEvent('chat.stream.start', { stream_id: 's1' });
      t.emitEvent('chat.tool.started', {
        stream_id: 's1', call_id: 'c1', name: 'tool',
      });
      expect(t.hook.result.current.generationActive).toBe(false);
      expect(t.hook.result.current.chatStreamingState).toBeNull();
      t.emitEvent('session.resync_required', {});
      await act(async () => { await Promise.resolve(); });
      expect(t.hook.result.current.generationActive).toBe(false);
      await act(async () => {
        expect(await t.hook.result.current.handleCancelChat()).toBe(false);
      });
      expect(t.cancelCalls()).toHaveLength(0);
      vi.unstubAllGlobals();
    },
  );

  it('foreign SSE generation offers Stop; fresh explicit null clears it and closes the stream', async () => {
    const state = stateWith(null);
    const t = resyncTransport(state, []);
    // Another tab's stream observed over SSE, this tab never sent.
    t.emitEvent('chat.stream.start', { stream_id: 's1' });
    t.emitEvent('chat.stream.delta', { stream_id: 's1', delta: 'answer' });
    expect(t.hook.result.current.sending).toBe(false);
    expect(t.hook.result.current.generationActive).toBe(true);
    expect(t.hook.result.current.canCancelGeneration).toBe(true);
    // The resync GET starts after the stream was observed, so its
    // explicit null is fresh evidence the generation ended (the
    // terminal was missed): Stop clears with it.
    t.emitEvent('session.resync_required', {});
    await waitFor(() => expect(t.hook.result.current.generationActive).toBe(false));
    expect(t.hook.result.current.chatStreamingState).toBeNull();
    // The cleared stream is closed: late delta cannot resurrect it.
    t.emitEvent('chat.stream.delta', { stream_id: 's1', delta: 'late' });
    expect(t.hook.result.current.generationActive).toBe(false);
    expect(t.hook.result.current.chatStreamingState).toBeNull();
    vi.unstubAllGlobals();
  });

  it('own send keeps Stop before the stream and after the send settles without a terminal', async () => {
    let resolveSend: ((value: unknown) => void) | null = null;
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/chat/send') {
        return new Promise((resolve) => { resolveSend = resolve; });
      }
      if (url === '/ui/api/chat/cancel') {
        return Promise.resolve(jsonResponse({
          cancelled: true, session_id: 'C', stream_id: 's1',
          run_stop: { ...settledRunStop, stream_id: 's1' },
        }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    let sendPromise: Promise<boolean> | null = null;
    act(() => {
      sendPromise = hook.result.current.handleSendChat({ content: 'long task' } as never);
    });
    await waitFor(() => expect(hook.result.current.sending).toBe(true));
    // Own HTTP send in flight, stream not observed yet: Stop.
    expect(hook.result.current.generationActive).toBe(true);
    expect(hook.result.current.canCancelGeneration).toBe(true);
    emitEvent('chat.stream.start', { stream_id: 's1' });
    await act(async () => {
      resolveSend?.(jsonResponse({ messages: [] }));
      await sendPromise;
    });
    // Send settled but no terminal landed: the known generation
    // still offers Stop instead of flipping back to Send.
    expect(hook.result.current.sending).toBe(false);
    expect(hook.result.current.generationActive).toBe(true);
    expect(hook.result.current.canCancelGeneration).toBe(true);
    await act(async () => {
      expect(await hook.result.current.handleCancelChat()).toBe(true);
    });
    expect(hook.result.current.generationActive).toBe(false);
    vi.unstubAllGlobals();
  });

  it('two synchronous Stop clicks send one cancel request', async () => {
    let resolveCancel: ((value: unknown) => void) | null = null;
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/chat/cancel') {
        return new Promise((resolve) => { resolveCancel = resolve; });
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    emitEvent('chat.stream.start', { stream_id: 's1' });
    let first!: Promise<boolean>;
    let second!: Promise<boolean>;
    act(() => {
      first = hook.result.current.handleCancelChat();
      second = hook.result.current.handleCancelChat();
    });
    expect(fetchMock.mock.calls
      .filter((call: unknown[]) => call[0] === '/ui/api/chat/cancel'))
      .toHaveLength(1);
    expect(hook.result.current.generationCancelling).toBe(true);
    expect(hook.result.current.canCancelGeneration).toBe(false);
    let results: boolean[] = [];
    await act(async () => {
      resolveCancel?.(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's1',
      }));
      results = await Promise.all([first, second]);
    });
    expect(results).toEqual([true, false]);
    expect(hook.result.current.generationActive).toBe(false);
    vi.unstubAllGlobals();
  });

  it('a stale cancel answer from the restored tab touches neither the newer stream nor the warning', async () => {
    let resolveCancel: ((value: unknown) => void) | null = null;
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/chat/cancel') {
        return new Promise((resolve) => { resolveCancel = resolve; });
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, onStatusMessage, emitEvent } = connectTransport(fetchMock);
    emitEvent('chat.stream.start', { stream_id: 's1' });
    let cancelPromise!: Promise<boolean>;
    act(() => {
      cancelPromise = hook.result.current.handleCancelChat();
    });
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      '/ui/api/chat/cancel', expect.anything(),
    ));
    // A newer generation starts while the answer is in flight.
    emitEvent('chat.stream.start', { stream_id: 's2' });
    emitEvent('chat.stream.delta', { stream_id: 's2', delta: 'new answer' });
    onStatusMessage.mockClear();
    let cancelled = true;
    await act(async () => {
      resolveCancel?.(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's1',
        run_stop: { ...unconfirmedRunStop, stream_id: 's1' },
      }));
      cancelled = await cancelPromise;
    });
    expect(cancelled).toBe(false);
    expect(onStatusMessage).not.toHaveBeenCalled();
    expect(hook.result.current.hostStopWarning).toBeNull();
    expect(hook.result.current.generationActive).toBe(true);
    expect(hook.result.current.activeGeneration)
      .toEqual({ streamId: 's2', cancelling: false });
    expect(hook.result.current.chatStreamingState)
      .toEqual({ streamId: 's2', content: 'new answer' });
    vi.unstubAllGlobals();
  });

  it('resync-closed live generation still offers Stop bound to the snapshot stream', async () => {
    let resolveState: ((value: unknown) => void) | null = null;
    const fetchMock = vi.fn((url: string) => {
      if (url === '/ui/api/state') {
        return new Promise((resolve) => { resolveState = resolve; });
      }
      if (url === '/ui/api/chat/cancel') {
        return Promise.resolve(jsonResponse({
          cancelled: true, session_id: 'C', stream_id: 's1',
          run_stop: { ...settledRunStop, stream_id: 's1' },
        }));
      }
      if (/^\/ui\/api\/sessions\//.test(url)) {
        return Promise.resolve(jsonResponse({ session: { messages: [] } }));
      }
      return Promise.reject(new Error(`unexpected fetch ${url}`));
    });
    const { hook, emitEvent } = connectTransport(fetchMock);
    emitEvent('chat.stream.start', { stream_id: 's1' });
    // resync_required abandons the local stream; the snapshot says
    // the generation is still live and cancelling. No streaming
    // message is recreated, but Stop stays bound to s1.
    emitEvent('session.resync_required', {});
    await act(async () => {
      resolveState?.(jsonResponse({
        session_id: 'C', mode: 'ask', active_plan: null, active_task: null,
        auto_state: null, pending_decision: null, run_stop: null,
        active_generation: { stream_id: 's1', cancelling: true },
      }));
      await Promise.resolve();
    });
    expect(hook.result.current.chatStreamingState).toBeNull();
    expect(hook.result.current.generationActive).toBe(true);
    expect(hook.result.current.generationCancelling).toBe(true);
    expect(hook.result.current.canCancelGeneration).toBe(true);
    await act(async () => {
      expect(await hook.result.current.handleCancelChat()).toBe(true);
    });
    expect(fetchMock.mock.calls
      .filter((call: unknown[]) => call[0] === '/ui/api/chat/cancel'))
      .toHaveLength(1);
    expect(hook.result.current.generationActive).toBe(false);
    vi.unstubAllGlobals();
  });

  it('cancel mismatch adopts the answered generation; repeat Stop names it (DOT P2)', async () => {
    const state = stateWith({ stream_id: 's1', cancelling: false });
    const t = resyncTransport(state, [
      {
        cancelled: false, session_id: 'C', stream_id: null,
        expected_stream_id: 's1', reason_code: 'generation_mismatch',
        active_generation: { stream_id: 's2', cancelling: false },
      },
      {
        cancelled: true, session_id: 'C', stream_id: 's2',
        run_stop: { ...settledRunStop, stream_id: 's2' },
      },
    ]);
    t.emitEvent('session.resync_required', {});
    await waitFor(() => expect(t.hook.result.current.activeGeneration)
      .toEqual({ streamId: 's1', cancelling: false }));
    // The shown generation s1 is gone server-side and s2 runs
    // instead: the mismatch answer cancels nothing, refreshes the
    // snapshot/Stop to s2, and invents no host-stop warning.
    await act(async () => {
      expect(await t.hook.result.current.handleCancelChat()).toBe(false);
    });
    expect(t.cancelCalls()).toHaveLength(1);
    expect((t.cancelCalls()[0][1] as { body?: string }).body)
      .toBe(JSON.stringify({ expected_stream_id: 's1' }));
    expect(t.hook.result.current.activeGeneration)
      .toEqual({ streamId: 's2', cancelling: false });
    expect(t.hook.result.current.chatStreamingState?.streamId).toBe('s2');
    expect(t.hook.result.current.generationActive).toBe(true);
    expect(t.hook.result.current.canCancelGeneration).toBe(true);
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    expect(t.onStatusMessage).toHaveBeenLastCalledWith(
      'Показанная генерация уже сменилась; новая не остановлена.',
    );
    // A late delta of the shown-but-gone s1 cannot resurrect it.
    t.emitEvent('chat.stream.delta', { stream_id: 's1', delta: 'late' });
    expect(t.hook.result.current.chatStreamingState?.streamId).toBe('s2');
    // Repeat Stop is a fresh decision against s2 now on screen.
    await act(async () => {
      expect(await t.hook.result.current.handleCancelChat()).toBe(true);
    });
    expect(t.cancelCalls()).toHaveLength(2);
    expect((t.cancelCalls()[1][1] as { body?: string }).body)
      .toBe(JSON.stringify({ expected_stream_id: 's2' }));
    expect(t.hook.result.current.generationActive).toBe(false);
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    vi.unstubAllGlobals();
  });

  it('cancel mismatch with no live generation clears Stop without a warning', async () => {
    const state = stateWith({ stream_id: 's1', cancelling: false });
    const t = resyncTransport(state, [{
      cancelled: false, session_id: 'C', stream_id: null,
      expected_stream_id: 's1', reason_code: 'generation_mismatch',
      active_generation: null,
    }]);
    t.emitEvent('session.resync_required', {});
    await waitFor(() => expect(t.hook.result.current.canCancelGeneration).toBe(true));
    await act(async () => {
      expect(await t.hook.result.current.handleCancelChat()).toBe(false);
    });
    expect(t.hook.result.current.activeGeneration).toBeNull();
    expect(t.hook.result.current.generationActive).toBe(false);
    expect(t.hook.result.current.canCancelGeneration).toBe(false);
    expect(t.hook.result.current.chatStreamingState).toBeNull();
    expect(t.hook.result.current.hostStopWarning).toBeNull();
    expect(t.onStatusMessage).toHaveBeenLastCalledWith(
      'Показанная генерация уже завершилась.',
    );
    // Nothing shown, nothing to stop: repeat is a no-op.
    await act(async () => {
      expect(await t.hook.result.current.handleCancelChat()).toBe(false);
    });
    expect(t.cancelCalls()).toHaveLength(1);
    vi.unstubAllGlobals();
  });

});
