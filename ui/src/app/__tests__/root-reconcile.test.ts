import { act, renderHook, waitFor } from '@testing-library/react';
import { createElement, type MutableRefObject, type ReactNode } from 'react';
import { BrowserSubjectProvider } from '../browser-subject';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { loadSessionSecuritySummary, DEFAULT_SESSION_SECURITY_SUMMARY } from '../session-security';
import { loadLastModel, saveLastModel } from '../session-storage';
import { DEFAULT_COMPOSER_SETTINGS } from '../session-payload';
import type { SessionTransportBridge } from '../session-bridges';
import type { PlanEnvelope, SessionSummary } from '../types';
import { useSessionRuntimeController } from '../use-session-runtime-controller';
import { useSessionTransport } from '../use-session-transport';

const browserWrapper = ({ children }: { children: ReactNode }) => createElement(BrowserSubjectProvider, { subject: 'a'.repeat(64), children });

vi.mock('../session-security', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../session-security')>();
  return {
    ...actual,
    loadSessionSecuritySummary: vi.fn(async () => actual.DEFAULT_SESSION_SECURITY_SUMMARY),
  };
});

vi.mock('../session-storage', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../session-storage')>();
  return {
    ...actual,
    loadLastSessionId: vi.fn(() => 'C'),
    loadLastModel: vi.fn(() => null),
    saveLastSessionId: vi.fn(),
    saveLastModel: vi.fn(),
  };
});

type Deferred<T> = {
  resolve: (value: T) => void;
  promise: Promise<T>;
};

const deferred = <T,>(): Deferred<T> => {
  let resolve: Deferred<T>['resolve'] = () => {};
  const promise = new Promise<T>((nextResolve) => {
    resolve = nextResolve;
  });
  return { resolve, promise };
};

const jsonResponse = (payload: unknown): Response =>
  ({
    ok: true,
    status: 200,
    headers: new Headers(),
    json: async () => payload,
  }) as Response;

const reviewedPlan: PlanEnvelope = {
  plan_id: 'shown-plan', plan_hash: 'shown-hash', plan_revision: 7, plan_revision_known: true, status: 'approved', goal: 'goal',
  scope_in: [], scope_out: [], assumptions: [], inputs_needed: [], audit_log: [], steps: [], exit_criteria: [],
  created_at: '', updated_at: '', approved_at: null, approved_by: null,
};

const sessionSummary = (sessionId: string): SessionSummary => ({
  session_id: sessionId,
  title: sessionId,
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
  message_count: 0,
  chat_message_count: 0,
  workspace_message_count: 0,
  last_message_lane: null,
});

const sessionPayload = (sessionId: string, workspaceRoot: string) => ({
  session: {
    session_id: sessionId,
    messages: [],
    artifacts: [],
    computer_events: [],
    selected_model: null,
    workspace_root: workspaceRoot,
    mode: 'ask',
    decision: null,
    active_plan: null,
    active_task: null,
    auto_state: null,
    mode_transitions: null,
  },
});

const createHarness = (restore: 'bootstrap' | 'create' | null = null, initialState?: Deferred<Response>) => {
  const restoredModel = { provider: 'local', model: 'restored' };
  vi.mocked(loadLastModel).mockReturnValue(restore ? restoredModel : null);
  const availableModels = [{ provider: 'local', models: ['restored'], error: null }];
  const sessionRequests = new Map<string, Deferred<Response>>();
  const rootRequests = new Map<string, Deferred<Response>>();
  const modelRequests = new Map<string, Deferred<Response>>();
  const workflowRequests = new Map<string, Deferred<Response>>();
  if (initialState) workflowRequests.set('C:/ui/api/state', initialState);
  const createRequests: { current: Deferred<Response> | null } = { current: null };
  const roots = new Map([
    ['C', '/root-C'],
    ['A', '/root-A'],
    ['B', '/root-B'],
  ]);

  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const headers = new Headers(init?.headers);
    const sessionId = headers.get('X-Test') ?? '';

    // These fixtures exercise the legacy conversation controller, without
    // the primary endpoint or pin metadata. Explicit 404 is its contract,
    // not a transport failure that could mask uncertainty.
    if (url === '/ui/api/primary-session') return new Response('{}', { status: 404 });

    if (url === '/ui/api/sessions' && init?.method === 'POST') {
      if (createRequests.current) return createRequests.current.promise;
      return jsonResponse({ session_id: 'N', selected_model: null });
    }

    const workflowPending = workflowRequests.get(`${sessionId}:${url}`);
    if (workflowPending) return workflowPending.promise;

    if (url === '/ui/api/session-model') {
      const pending = modelRequests.get(sessionId);
      if (pending) return pending.promise;
    }

    if (url === '/ui/api/workspace/root') {
      const pending = rootRequests.get(sessionId);
      if (pending) {
        return pending.promise;
      }
      return jsonResponse({ root_path: roots.get(sessionId) ?? '' });
    }

    const sessionMatch = url.match(/^\/ui\/api\/sessions\/([^/]+)$/);
    if (sessionMatch) {
      const requestedSession = decodeURIComponent(sessionMatch[1]);
      const pending = sessionRequests.get(requestedSession);
      if (pending) {
        return pending.promise;
      }
      return jsonResponse(
        sessionPayload(requestedSession, roots.get(requestedSession) ?? ''),
      );
    }
    if (url.endsWith('/output')) {
      return jsonResponse({ output: null });
    }
    if (url.endsWith('/files')) {
      return jsonResponse({ files: [] });
    }
    throw new Error(`Unexpected fetch: ${url}`);
  });
  vi.stubGlobal('fetch', fetchMock);

  const transport: SessionTransportBridge = {
    captureGenerationSnapshot: vi.fn(() => ({
      hostStopVersion: 0, lastSeenStreamId: null, conversationEpoch: 0,
    })),
    applyGenerationSnapshot: vi.fn(),
    applyLoadedConversation: vi.fn(),
    applySessionPayload: vi.fn(() => ({ lane: 'chat' as const })),
    clearConversationState: vi.fn(),
    abandonInitialLoad: vi.fn(),
  };
  const transportRef: MutableRefObject<SessionTransportBridge | null> = {
    current: transport,
  };
  const sessions = ['C', 'A', 'B'].map(sessionSummary);
  const onStatusMessage = vi.fn();
  const hook = renderHook(() =>
    useSessionRuntimeController({
      sessionHeader: 'X-Test',
      providerModels: restore ? availableModels : [],
      loadSessions: vi.fn(async () => sessions),
      loadModels: vi.fn(async () => restore === 'bootstrap' ? availableModels : []),
      loadComposerSettings: vi.fn(async () => DEFAULT_COMPOSER_SETTINGS),
      onStatusMessage,
      transportRef,
    }),
    { wrapper: browserWrapper },
  );

  return { ...hook, sessionRequests, rootRequests, modelRequests, workflowRequests, onStatusMessage, fetchMock, createRequests, transport, transportRef };
};

const connectRealTransport = (h: ReturnType<typeof createHarness>) => {
  vi.stubGlobal('EventSource', class { close() {} });
  const transport = renderHook(() => useSessionTransport({
    sessionHeader: 'X-Test', selectedConversation: h.result.current.selectedConversation,
    forceCanvasNext: false, consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(),
    onStatusMessage: vi.fn(), onStreamWarning: vi.fn(),
    onRuntimePayload: (payload) => h.result.current.applyRuntimePayload(payload),
    onWorkflowSnapshotStart: () => h.result.current.captureWorkflowVersion(),
    onWorkflowSnapshotPayload: (payload, version) =>
      h.result.current.applyWorkflowSnapshotPayload(payload, version),
    onOpenStreamedArtifact: vi.fn(), setArtifactViewerArtifactId: vi.fn(), loadSessions: async () => [],
  }), { wrapper: browserWrapper });
  h.transportRef.current = transport.result.current.bridge;
  return transport;
};

afterEach(() => {
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

describe('useSessionRuntimeController root reconciliation', () => {
  const workflowActions = [
    ['handleChangeMode', '/ui/api/mode'],
    ['handlePlanDraft', '/ui/api/plan/draft'],
    ['handlePlanApprove', '/ui/api/plan/approve'],
    ['handlePlanExecute', '/ui/api/plan/execute'],
    ['handlePlanCancel', '/ui/api/plan/cancel'],
  ] as const;
  type WorkflowAction = typeof workflowActions[number][0];
  const invoke = (runtime: ReturnType<typeof useSessionRuntimeController>, action: WorkflowAction) => {
    if (action === 'handleChangeMode') return runtime.handleChangeMode('plan');
    if (action === 'handlePlanDraft') return runtime.handlePlanDraft('goal');
    if (action === 'handlePlanApprove') return runtime.handlePlanApprove(reviewedPlan);
    if (action === 'handlePlanExecute') return runtime.handlePlanExecute(reviewedPlan);
    return runtime[action]();
  };
  const workflowResponse = () => jsonResponse({ mode: 'auto', active_plan: null, active_task: null });

  it.each(workflowActions)('fences late %s success and finally from the next chat request', async (action, endpoint) => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const old = deferred<Response>(); h.workflowRequests.set(`C:${endpoint}`, old);
    let first: Promise<void>;
    act(() => { first = invoke(h.result.current, action); });
    await act(async () => { await h.result.current.handleSelectConversation('B'); });
    expect(h.result.current.modeBusy).toBe(false);
    const next = deferred<Response>(); h.workflowRequests.set(`B:${endpoint}`, next);
    let second: Promise<void>;
    act(() => { second = invoke(h.result.current, action); });
    await act(async () => { old.resolve(workflowResponse()); await first!; });
    expect(h.result.current.sessionMode).toBe('ask');
    expect(h.result.current.modeBusy).toBe(true);
    await act(async () => { next.resolve(workflowResponse()); await second!; });
    expect(h.result.current.sessionMode).toBe('auto');
    expect(h.result.current.modeBusy).toBe(false);
  });

  it.each(workflowActions)('fences late %s error after returning to the same chat', async (action, endpoint) => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const old = deferred<Response>(); h.workflowRequests.set(`C:${endpoint}`, old);
    let first: Promise<void>;
    act(() => { first = invoke(h.result.current, action); });
    await act(async () => { await h.result.current.handleSelectConversation('B'); await h.result.current.handleSelectConversation('C'); });
    h.onStatusMessage.mockClear();
    await act(async () => {
      old.resolve({ ok: false, status: 409, json: async () => ({ error: { message: 'stale workflow' } }) } as Response);
      await first!;
    });
    expect(h.result.current.modeError).toBeNull();
    expect(h.onStatusMessage).not.toHaveBeenCalled();
  });

  it.each(workflowActions)('submits %s only once before React renders', async (action, endpoint) => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>(); h.workflowRequests.set(`C:${endpoint}`, pending);
    let first: Promise<void>; let duplicate: Promise<void>;
    act(() => { first = invoke(h.result.current, action); duplicate = invoke(h.result.current, action); });
    await act(async () => { pending.resolve(workflowResponse()); await Promise.all([first!, duplicate!]); });
    expect(h.fetchMock.mock.calls.filter(([url]) => url === endpoint)).toHaveLength(1);
  });

  it.each([['approve', '/ui/api/plan/approve'], ['execute', '/ui/api/plan/execute']] as const)('sends the displayed plan binding for %s', async (operation, endpoint) => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>(); h.workflowRequests.set(`C:${endpoint}`, pending);
    let request: Promise<void>;
    act(() => { request = operation === 'approve'
      ? h.result.current.handlePlanApprove(reviewedPlan) : h.result.current.handlePlanExecute(reviewedPlan); });
    const [, options] = h.fetchMock.mock.calls.find(([url]) => url === endpoint)!;
    expect(JSON.parse(String(options?.body))).toEqual({ plan_id: 'shown-plan', plan_hash: 'shown-hash', plan_revision: 7 });
    expect(new Headers(options?.headers).get('X-Test')).toBe('C');
    if (operation === 'execute') expect(new Headers(options?.headers).get('Idempotency-Key')).toBeTruthy();
    await act(async () => { pending.resolve(workflowResponse()); await request!; });
  });

  it('does not overwrite a completed mode change with the initial state response', async () => {
    const initial = deferred<Response>();
    const h = createHarness(null, initial);
    await waitFor(() => expect(h.fetchMock.mock.calls.some(([url]) => url === '/ui/api/state')).toBe(true));
    const change = deferred<Response>(); h.workflowRequests.set('C:/ui/api/mode', change);
    let request: Promise<void>;
    act(() => { request = h.result.current.handleChangeMode('auto'); });
    await act(async () => { change.resolve(workflowResponse()); await request!; });
    expect(h.result.current.sessionMode).toBe('auto');
    await act(async () => { initial.resolve(jsonResponse({ mode: 'ask' })); await initial.promise; });
    expect(h.result.current.sessionMode).toBe('auto');
  });

  it('restores plan_cancel from the runtime-init state snapshot', async () => {
    const initial = deferred<Response>();
    const h = createHarness(null, initial);
    await waitFor(() => expect(h.fetchMock.mock.calls.some(([url]) => url === '/ui/api/state')).toBe(true));
    await act(async () => {
      initial.resolve(jsonResponse({
        mode: 'plan', active_plan: null, active_task: null, auto_state: null,
        mode_transitions: null, pending_decision: null,
        plan_cancel: {
          attempted: true, settled: false, unconfirmed: true,
          plan_id: 'P', task_id: 'T', reason_code: 'settlement_timeout',
        },
      }));
      await initial.promise;
    });
    expect(h.result.current.planCancel).toEqual({
      state: 'unconfirmed', planId: 'P', taskId: 'T',
      planIdHashed: false, taskIdHashed: false,
      reasonCode: 'settlement_timeout',
    });
  });

  it('keeps a fresher plan_cancel over a stale runtime-init snapshot', async () => {
    const initial = deferred<Response>();
    const h = createHarness(null, initial);
    await waitFor(() => expect(h.fetchMock.mock.calls.some(([url]) => url === '/ui/api/state')).toBe(true));
    act(() => h.result.current.applyRuntimePayload({
      mode: 'plan', active_plan: null, active_task: null, auto_state: null,
      mode_transitions: null,
      plan_cancel: {
        attempted: true, settled: false, unconfirmed: true,
        plan_id: 'P', task_id: 'T', reason_code: 'settlement_timeout',
      },
    }));
    expect(h.result.current.planCancel?.state).toBe('unconfirmed');
    await act(async () => {
      initial.resolve(jsonResponse({
        mode: 'ask', active_plan: null, active_task: null, auto_state: null,
        mode_transitions: null, pending_decision: null, plan_cancel: null,
      }));
      await initial.promise;
    });
    expect(h.result.current.sessionMode).toBe('plan');
    expect(h.result.current.planCancel?.state).toBe('unconfirmed');
  });

  it('session load snapshot keeps fresher workflow fields and still restores the decision', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const sessionB = 'B';
    const pendingB = deferred<Response>();
    h.sessionRequests.set(sessionB, pendingB);
    let select!: Promise<void>;
    act(() => { select = h.result.current.handleSelectConversation('B'); });
    await waitFor(() => expect(h.fetchMock.mock.calls.some(
      ([url]) => url === `/ui/api/sessions/${sessionB}`,
    )).toBe(true));
    // A fresher workflow observation lands while the load snapshot
    // (captured before it) is still in flight.
    act(() => h.result.current.applyRuntimePayload({
      mode: 'plan', active_plan: null, active_task: null, auto_state: null,
      mode_transitions: null,
      plan_cancel: {
        attempted: true, settled: false, unconfirmed: true,
        plan_id: 'P', task_id: 'T', reason_code: 'settlement_timeout',
      },
    }));
    await act(async () => {
      pendingB.resolve(jsonResponse({
        session: {
          ...sessionPayload('B', '/root-B').session,
          mode: 'ask',
          plan_cancel: null,
          decision: {
            id: 'D', kind: 'approval', decision_type: 'plan_execute',
            status: 'pending', blocking: true, reason: 'r', summary: 's',
            created_at: '', updated_at: '', options: [],
          },
        },
      }));
      await select;
    });
    expect(h.result.current.selectedConversation).toBe('B');
    expect(h.result.current.sessionMode).toBe('plan');
    expect(h.result.current.planCancel?.state).toBe('unconfirmed');
    // The decision nothing fresher claimed still restores from the load.
    expect(h.result.current.pendingDecision?.id).toBe('D');
  });

  it('keeps an in-flight workflow request owned when New Chat fails', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/mode', pending);
    let request: Promise<void>;
    act(() => { request = h.result.current.handleChangeMode('plan'); });
    h.createRequests.current = deferred<Response>();
    let creation: Promise<void>;
    act(() => { creation = h.result.current.handleCreateConversation(); });
    await act(async () => {
      h.createRequests.current!.resolve({ ok: false, status: 500, json: async () => ({}) } as Response);
      await creation!;
      pending.resolve(workflowResponse()); await request!;
    });
    expect(h.result.current.selectedConversation).toBe('C');
    expect(h.result.current.sessionMode).toBe('auto');
    expect(h.result.current.modeBusy).toBe(false);
  });

  it('does not publish a workflow error after unmount', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/mode', pending);
    let request: Promise<void>;
    act(() => { request = h.result.current.handleChangeMode('plan'); });
    h.onStatusMessage.mockClear();
    h.unmount();
    await act(async () => {
      pending.resolve({ ok: false, status: 409, json: async () => ({ error: { message: 'unmounted' } }) } as Response);
      await request!;
    });
    expect(h.onStatusMessage).not.toHaveBeenCalled();
  });

  it('does not publish an old plan execute confirmation in the next chat', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/plan/execute', pending);
    let request: Promise<void>;
    act(() => { request = h.result.current.handlePlanExecute(reviewedPlan); });
    await act(async () => { await h.result.current.handleSelectConversation('B'); });
    await act(async () => {
      pending.resolve({ ok: false, status: 409, json: async () => ({
        mode: 'plan', error: { code: 'switch_to_act_required' },
        decision: { id: 'old-plan', kind: 'approval', status: 'pending', reason: 'plan', summary: 'old', created_at: '', updated_at: '' },
      }) } as Response);
      await request!;
    });
    expect(h.result.current.sessionMode).toBe('ask');
    expect(h.result.current.pendingDecision).toBeNull();
  });

  it('ignores late model success and keeps the next chat request busy', async () => {
    const harness = createHarness();
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('C'));
    const oldModel = deferred<Response>();
    harness.modelRequests.set('C', oldModel);
    let oldRequest: Promise<boolean>;
    act(() => { oldRequest = harness.result.current.handleSetModel('local', 'old'); });
    await act(async () => { await harness.result.current.handleSelectConversation('B'); });
    expect(harness.result.current.savingModel).toBe(false);
    const newModel = deferred<Response>();
    harness.modelRequests.set('B', newModel);
    let newRequest: Promise<boolean>;
    act(() => { newRequest = harness.result.current.handleSetModel('local', 'new'); });
    await act(async () => {
      oldModel.resolve(jsonResponse({ selected_model: { provider: 'local', model: 'old' } }));
      expect(await oldRequest!).toBe(false);
    });
    expect(harness.result.current.selectedModel).toBeNull();
    expect(harness.result.current.savingModel).toBe(true);
    await act(async () => {
      newModel.resolve(jsonResponse({ selected_model: { provider: 'local', model: 'new' } }));
      expect(await newRequest!).toBe(true);
    });
    expect(harness.result.current.selectedModel?.model).toBe('new');
    expect(harness.result.current.savingModel).toBe(false);
  });
  it('ignores a late error after returning to the original chat', async () => {
    const harness = createHarness();
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>();
    harness.modelRequests.set('C', pending);
    let request: Promise<boolean>;
    act(() => { request = harness.result.current.handleSetModel('local', 'old'); });
    await act(async () => { await harness.result.current.handleSelectConversation('B'); });
    await act(async () => { await harness.result.current.handleSelectConversation('C'); });
    harness.onStatusMessage.mockClear();
    await act(async () => {
      pending.resolve({ ok: false, status: 409, json: async () => ({ error: { message: 'stale error' } }) } as Response);
      expect(await request!).toBe(false);
    });
    expect(harness.onStatusMessage).not.toHaveBeenCalled();
    expect(harness.result.current.savingModel).toBe(false);
    expect(harness.result.current.selectedModel).toBeNull();
  });

  it('shows the refusal reason and keeps the exact current model', async () => {
    const harness = createHarness();
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>();
    harness.modelRequests.set('C', pending);
    let request: Promise<boolean>;
    act(() => { request = harness.result.current.handleSetModel('local', 'other'); });
    harness.onStatusMessage.mockClear();
    await act(async () => {
      pending.resolve({ ok: false, status: 409, json: async () => ({
        error: {
          code: 'model_change_busy',
          message: 'Сессия выполняет запрос. Дождитесь завершения или отмените его.',
          details: { selected_model: { provider: 'local', model: 'current' } },
        },
      }) } as Response);
      expect(await request!).toBe(false);
    });
    expect(harness.onStatusMessage).toHaveBeenCalledWith(
      'Сессия выполняет запрос. Дождитесь завершения или отмените его.',
    );
    expect(harness.result.current.selectedModel).toEqual({ provider: 'local', model: 'current' });
    expect(harness.result.current.savingModel).toBe(false);
  });

  it.each([
    ['null payload', null],
    ['null details', { error: { message: 'busy', details: null } }],
    ['non-object details', { error: { message: 'busy', details: 'current' } }],
    ['non-object selected_model', { error: { message: 'busy', details: { selected_model: 'current' } } }],
    ['empty provider', { error: { message: 'busy', details: { selected_model: { provider: '', model: 'x' } } } }],
    ['missing model', { error: { message: 'busy', details: { selected_model: { provider: 'local' } } } }],
  ])('keeps the local model on a refusal with %s', async (_label, payload) => {
    const harness = createHarness();
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('C'));
    const first = deferred<Response>();
    harness.modelRequests.set('C', first);
    let setupRequest: Promise<boolean>;
    act(() => { setupRequest = harness.result.current.handleSetModel('local', 'current'); });
    await act(async () => {
      first.resolve(jsonResponse({ selected_model: { provider: 'local', model: 'current' } }));
      expect(await setupRequest!).toBe(true);
    });
    expect(harness.result.current.selectedModel).toEqual({ provider: 'local', model: 'current' });
    const pending = deferred<Response>();
    harness.modelRequests.set('C', pending);
    let request: Promise<boolean>;
    act(() => { request = harness.result.current.handleSetModel('local', 'other'); });
    harness.onStatusMessage.mockClear();
    await act(async () => {
      pending.resolve({ ok: false, status: 409, json: async () => payload } as Response);
      expect(await request!).toBe(false);
    });
    expect(harness.result.current.selectedModel).toEqual({ provider: 'local', model: 'current' });
    expect(harness.result.current.savingModel).toBe(false);
  });

  it('does not submit the same model action twice before React renders', async () => {
    const harness = createHarness();
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>();
    harness.modelRequests.set('C', pending);
    let request: Promise<boolean>;
    await act(async () => {
      request = harness.result.current.handleSetModel('local', 'new');
      expect(await harness.result.current.handleSetModel('local', 'duplicate')).toBe(false);
    });
    await act(async () => {
      pending.resolve(jsonResponse({ selected_model: { provider: 'local', model: 'new' } }));
      expect(await request!).toBe(true);
    });
    expect(harness.result.current.selectedModel?.model).toBe('new');
  });

  it.each([['bootstrap', true], ['bootstrap', false], ['create', true], ['create', false]] as const)('fences late %s model restoration success=%s after chat switch', async (source, success) => {
    const harness = createHarness(source);
    const pending = deferred<Response>();
    harness.modelRequests.set(source === 'bootstrap' ? 'C' : 'N', pending);
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('C'));
    let creation: Promise<void> | undefined;
    if (source === 'create') {
      act(() => { creation = harness.result.current.handleCreateConversation(); });
    }
    await waitFor(() => expect(harness.fetchMock).toHaveBeenCalledWith('/ui/api/session-model', expect.anything()));
    await act(async () => { await harness.result.current.handleSelectConversation('B'); });
    vi.mocked(saveLastModel).mockClear();
    harness.onStatusMessage.mockClear();
    await act(async () => {
      pending.resolve(success
        ? jsonResponse({ selected_model: { provider: 'local', model: 'restored' } })
        : { ok: false, status: 409, json: async () => ({ error: { message: 'stale restore' } }) } as Response);
      await creation;
      await pending.promise;
    });
    expect(harness.result.current.selectedConversation).toBe('B');
    expect(harness.result.current.selectedModel).toBeNull();
    expect(saveLastModel).not.toHaveBeenCalled();
    expect(harness.onStatusMessage).not.toHaveBeenCalled();
  });

  it('keeps a current model selection when New Chat fails', async () => {
    const harness = createHarness();
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('C'));
    const model = deferred<Response>();
    const creation = deferred<Response>();
    harness.modelRequests.set('C', model);
    harness.createRequests.current = creation;
    let selection: Promise<boolean>;
    let newChat: Promise<void>;
    act(() => { selection = harness.result.current.handleSetModel('local', 'new'); });
    act(() => { newChat = harness.result.current.handleCreateConversation(); });
    await act(async () => {
      creation.resolve({ ok: false, status: 500, json: async () => ({ error: { message: 'failed create' } }) } as Response);
      await newChat!;
      model.resolve(jsonResponse({ selected_model: { provider: 'local', model: 'new' } }));
      expect(await selection!).toBe(true);
    });
    expect(harness.result.current.selectedConversation).toBe('C');
    expect(harness.result.current.selectedModel?.model).toBe('new');
  });

  it('drops A reconcile as soon as switch to B begins, while B load is pending', async () => {
    const harness = createHarness();
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('C'));

    const rootA = deferred<Response>();
    harness.rootRequests.set('A', rootA);
    await act(async () => {
      await harness.result.current.handleSelectConversation('A');
    });
    expect(harness.result.current.workspaceRoot).toBe('/root-A');

    const sessionB = deferred<Response>();
    harness.sessionRequests.set('B', sessionB);
    let switchToB: Promise<void> = Promise.resolve();
    act(() => {
      switchToB = harness.result.current.handleSelectConversation('B');
    });
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('B'));

    await act(async () => {
      rootA.resolve(jsonResponse({ root_path: '/root-A-stale' }));
      await rootA.promise;
      await Promise.resolve();
    });
    expect(harness.result.current.workspaceRoot).toBe('/root-A');

    await act(async () => {
      sessionB.resolve(jsonResponse(sessionPayload('B', '/root-B')));
      await switchToB;
    });
    expect(harness.result.current.workspaceRoot).toBe('/root-B');
  });

  it('A -> B -> A reentrant switch never applies the stale B load', async () => {
    const harness = createHarness();
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('C'));
    await act(async () => {
      await harness.result.current.handleSelectConversation('A');
    });
    expect(harness.result.current.workspaceRoot).toBe('/root-A');

    const sessionB = deferred<Response>();
    harness.sessionRequests.set('B', sessionB);
    let switchToB: Promise<void> = Promise.resolve();
    act(() => {
      switchToB = harness.result.current.handleSelectConversation('B');
    });
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('B'));

    const sessionA2 = deferred<Response>();
    const rootA2 = deferred<Response>();
    harness.sessionRequests.set('A', sessionA2);
    harness.rootRequests.set('A', rootA2);
    let switchBackToA: Promise<void> = Promise.resolve();
    act(() => {
      switchBackToA = harness.result.current.handleSelectConversation('A');
    });
    await waitFor(() => expect(harness.result.current.selectedConversation).toBe('A'));

    await act(async () => {
      sessionB.resolve(jsonResponse(sessionPayload('B', '/root-B-stale')));
      await switchToB;
    });
    expect(harness.result.current.workspaceRoot).toBe('/root-A');

    await act(async () => {
      sessionA2.resolve(jsonResponse(sessionPayload('A', '/root-A-current')));
      await switchBackToA;
    });
    expect(harness.result.current.workspaceRoot).toBe('/root-A-current');

    await act(async () => {
      rootA2.resolve(jsonResponse({ root_path: '/root-A-current' }));
      await rootA2.promise;
    });
    expect(harness.result.current.workspaceRoot).toBe('/root-A-current');
  });
});

const decisionPayload = (id = 'D') => ({
  id, kind: 'approval', decision_type: 'plan_execute', status: 'pending', blocking: true,
  reason: 'plan', summary: 'Run plan', created_at: '', updated_at: '',
});

describe('plan card request ownership', () => {
  it('keeps terminal SSE state while publishing decision results through the real transport callback', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const transport = connectRealTransport(h);
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload() }));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/decision/respond', pending);
    let request: Promise<void>;
    act(() => { request = h.result.current.handleDecisionRespond('approve_once'); });
    act(() => h.result.current.applyRuntimePayload({ mode: 'act', active_plan: { ...reviewedPlan, status: 'completed', plan_revision: 9 } }));
    await act(async () => {
      pending.resolve(jsonResponse({ mode: 'act', active_plan: { ...reviewedPlan, status: 'running', plan_revision: 8 },
        messages: [{ message_id: 'done', role: 'assistant', content: 'Result', created_at: '2026-10-24T18:29:00Z', trace_id: null, parent_user_message_id: null }] }));
      await request!;
    });
    expect(h.result.current.activePlan?.status).toBe('completed');
    expect(h.result.current.activePlan?.plan_revision).toBe(9);
    expect(transport.result.current.chatMessages[0]?.content).toBe('Result');
  });

  it('clears transport state when the selected chat is deleted (E06)', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const clearsBefore = vi.mocked(h.transport.clearConversationState).mock.calls.length;
    await act(async () => { await h.result.current.handleDeleteConversation('C'); });
    expect(h.result.current.selectedConversation).toBe('C');
    // Session change after delete goes through beginConversationChange,
    // which owns transport clearing (tool activity must not leak).
    expect(vi.mocked(h.transport.clearConversationState).mock.calls.length)
      .toBeGreaterThan(clearsBefore);
  });

  it('clears the previous plan while the selected chat workflow is loading', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload({ mode: 'act', active_plan: { ...reviewedPlan, status: 'running' }, active_task: { task_id: 'task-C', plan_id: reviewedPlan.plan_id, plan_hash: reviewedPlan.plan_hash, status: 'running', started_at: '', updated_at: '' }, auto_state: { run_id: 'run-C', status: 'coding', goal: 'goal-C', started_at: '', updated_at: '' } }));
    expect(h.result.current.activePlan?.status).toBe('running');
    expect(h.result.current.activeTask?.task_id).toBe('task-C');
    expect(h.result.current.autoState?.run_id).toBe('run-C');
    const session = deferred<Response>(); h.sessionRequests.set('B', session);
    const state = deferred<Response>(); h.workflowRequests.set('B:/ui/api/state', state);
    let selection: Promise<void>;
    act(() => { selection = h.result.current.handleSelectConversation('B'); });
    expect(h.result.current.selectedConversation).toBe('B');
    // E06: while B's workflow is still loading the mode is unknown, not an
    // invented 'ask'.
    expect(h.result.current.sessionMode).toBe('unknown');
    expect(h.result.current.activePlan).toBeNull();
    expect(h.result.current.activeTask).toBeNull();
    expect(h.result.current.autoState).toBeNull();
    await act(async () => {
      const workflow = { mode: 'act', active_plan: { ...reviewedPlan, plan_id: 'plan-B', status: 'running' } };
      session.resolve(jsonResponse({ session: { ...sessionPayload('B', '/root-B').session, ...workflow } }));
      state.resolve(jsonResponse(workflow));
      await selection!;
    });
    expect(h.result.current.activePlan?.plan_id).toBe('plan-B');
    expect(h.result.current.sessionMode).toBe('act');
  });

  it('publishes action results when an executing decision event precedes its HTTP reply', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const transport = connectRealTransport(h);
    const decision = { ...decisionPayload(), decision_type: 'project.command/github_import' };
    act(() => h.result.current.applyRuntimePayload({ decision }));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/decision/respond', pending);
    const resume = vi.fn(); let request: Promise<void>;
    act(() => { request = h.result.current.handleDecisionRespond('approve_once', null, resume); });
    act(() => h.result.current.applyRuntimePayload({ decision: { ...decision, status: 'executing' } }));
    const payload = { decision: { ...decision, status: 'resolved' }, messages: [{ message_id: 'import-done', role: 'assistant', content: 'Imported', created_at: '2026-10-24T18:29:00Z', trace_id: null, parent_user_message_id: null }], resume: { source_endpoint: 'project.command', data: { root_applied: '/imported-project' } } };
    await act(async () => { pending.resolve(jsonResponse(payload)); await request!; });
    expect(transport.result.current.chatMessages[0]?.content).toBe('Imported');
    expect(h.result.current.workspaceRoot).toBe('/imported-project');
    expect(h.result.current.pendingDecision?.status).toBe('executing');
    expect(h.result.current.decisionBusy).toBe(false);
    expect(resume).toHaveBeenCalledWith(payload.resume);
    // Позднее terminal-событие содержит только workflow и не восстанавливает потерянный результат действия.
    act(() => h.result.current.applyRuntimePayload({ decision: { ...decision, status: 'resolved' } }));
    expect(h.result.current.workspaceRoot).toBe('/imported-project');
    expect(h.result.current.pendingDecision?.status).toBe('resolved');
  });

  it.each(['success', 'error'] as const)('ignores late decision %s in another chat', async (outcome) => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload() }));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/decision/respond', pending);
    const resume = vi.fn(); const rejected = vi.fn();
    let request: Promise<void>;
    act(() => { request = h.result.current.handleDecisionRespond('reject', null, resume, rejected); });
    await act(async () => { await h.result.current.handleSelectConversation('B'); });
    expect(h.result.current.decisionBusy).toBe(false);
    await act(async () => {
      pending.resolve(outcome === 'success' ? jsonResponse({ mode: 'act', resume: { root_path: '/old' } })
        : { ok: false, json: async () => ({ error: { message: 'old error' } }) } as Response);
      await request!;
    });
    expect(h.result.current.sessionMode).toBe('ask');
    expect(h.result.current.decisionError).toBeNull();
    expect(resume).not.toHaveBeenCalled(); expect(rejected).not.toHaveBeenCalled();
  });

  it('sends one confirmation for synchronous duplicate clicks', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload() }));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/decision/respond', pending);
    let first: Promise<void>; let duplicate: Promise<void>;
    act(() => { first = h.result.current.handleDecisionRespond('approve_once'); duplicate = h.result.current.handleDecisionRespond('approve_once'); });
    expect(h.fetchMock.mock.calls.filter(([url]) => url === '/ui/api/decision/respond')).toHaveLength(1);
    await act(async () => { pending.resolve(jsonResponse({ mode: 'act' })); await Promise.all([first!, duplicate!]); });
  });

  it('keeps newer workflow events after a late HTTP execute snapshot', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/plan/execute', pending);
    let request: Promise<void>;
    act(() => { request = h.result.current.handlePlanExecute(reviewedPlan); });
    act(() => h.result.current.applyRuntimePayload({ mode: 'act', active_plan: { ...reviewedPlan, status: 'completed', plan_revision: 9 } }));
    await act(async () => { pending.resolve(jsonResponse({ mode: 'act', active_plan: { ...reviewedPlan, status: 'running', plan_revision: 8 } })); await request!; });
    expect(h.result.current.activePlan?.status).toBe('completed');
  });

  it.each(['execute', 'decision'] as const)('can cancel during %s and ignore its late result', async (operation) => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload() }));
    const pending = deferred<Response>(); const cancel = deferred<Response>();
    const endpoint = operation === 'execute' ? '/ui/api/plan/execute' : '/ui/api/decision/respond';
    h.workflowRequests.set(`C:${endpoint}`, pending); h.workflowRequests.set('C:/ui/api/plan/cancel', cancel);
    const resume = vi.fn(); let request: Promise<void>; let cancellation: Promise<void>;
    act(() => { request = operation === 'execute' ? h.result.current.handlePlanExecute(reviewedPlan)
      : h.result.current.handleDecisionRespond('approve_once', null, resume); });
    act(() => { cancellation = h.result.current.handlePlanCancel(); void h.result.current.handlePlanCancel(); });
    expect(h.fetchMock.mock.calls.filter(([url]) => url === '/ui/api/plan/cancel')).toHaveLength(1);
    await act(async () => {
      cancel.resolve(jsonResponse({ mode: 'act', active_plan: { ...reviewedPlan, status: 'cancelled' } })); await cancellation!;
      pending.resolve(jsonResponse({ mode: 'act', active_plan: { ...reviewedPlan, status: 'running' } })); await request!;
    });
    expect(h.result.current.activePlan?.status).toBe('cancelled'); expect(resume).not.toHaveBeenCalled();
    expect(h.result.current.decisionBusy).toBe(false); expect(h.result.current.modeBusy).toBe(false);
  });

  it('completes the current decision callback when its response clears the decision', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload() }));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/decision/respond', pending);
    const resume = vi.fn(); let request: Promise<void>;
    act(() => { request = h.result.current.handleDecisionRespond('approve_once', null, resume); });
    await act(async () => { pending.resolve(jsonResponse({ decision: null, resume: { output: 'done' } })); await request!; });
    expect(h.result.current.pendingDecision).toBeNull();
    expect(resume).toHaveBeenCalledWith({ output: 'done' });
    expect(h.result.current.decisionBusy).toBe(false);
  });

  it('does not attach an old request error to the next decision', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload() }));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/decision/respond', pending);
    let request: Promise<void>;
    act(() => { request = h.result.current.handleDecisionRespond('approve_once'); });
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload('new') }));
    expect(h.result.current.decisionBusy).toBe(true);
    await act(async () => { pending.resolve({ ok: false, json: async () => ({ error: { message: 'old error' } }) } as Response); await request!; });
    expect(h.result.current.pendingDecision?.id).toBe('new');
    expect(h.result.current.decisionError).toBeNull();
    expect(h.result.current.decisionBusy).toBe(false);
  });

  it('delivers an actual terminal approval result even if a newer workflow event arrived', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload() }));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/decision/respond', pending);
    const resume = vi.fn(); let request: Promise<void>;
    act(() => { request = h.result.current.handleDecisionRespond('approve_once', null, resume); });
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload('new') }));
    const result = { source_endpoint: 'workspace.tool', tool_name: 'desktop_shell', ok: true, data: { output: 'real output', exit_code: 0 } };
    await act(async () => { pending.resolve(jsonResponse({ decision: null, resume: result })); await request!; });
    expect(resume).toHaveBeenCalledExactlyOnceWith(result);
    expect(h.result.current.pendingDecision?.id).toBe('new');
  });

  it('publishes completed action results without overwriting the next decision', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const transport = connectRealTransport(h);
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload() }));
    const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/decision/respond', pending);
    const resume = vi.fn(); let request: Promise<void>;
    act(() => { request = h.result.current.handleDecisionRespond('approve_once', null, resume); });
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload('new') }));
    await act(async () => { pending.resolve(jsonResponse({ decision: null, mode: 'act', messages: [{ message_id: 'continued', role: 'assistant', content: 'Continuation result', created_at: '2026-10-24T20:42:00Z', trace_id: null, parent_user_message_id: null }] })); await request!; });
    expect(transport.result.current.chatMessages[0]?.content).toBe('Continuation result');
    expect(h.result.current.sessionMode).toBe('ask');
    expect(h.result.current.pendingDecision?.id).toBe('new'); expect(resume).not.toHaveBeenCalled();
    expect(h.result.current.decisionBusy).toBe(false);
  });
});


it('retains response transition permissions when its workflow event arrived first', async () => {
  const h = createHarness();
  await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
  const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/plan/approve', pending);
  let request: Promise<void>;
  act(() => { request = h.result.current.handlePlanApprove(reviewedPlan); });
  act(() => h.result.current.applyRuntimePayload({ mode: 'plan', active_plan: reviewedPlan, active_task: null }));
  const mode_transitions = { current_mode: 'plan', targets: Object.fromEntries(['ask', 'plan', 'act', 'auto', 'desktop'].map(mode => [mode, { allowed: mode === 'act', requires_confirm: false }])) };
  await act(async () => { pending.resolve(jsonResponse({ mode: 'plan', active_plan: reviewedPlan, active_task: null, mode_transitions })); await request!; });
  expect(h.result.current.modeTransitions?.targets.act.allowed).toBe(true);
});

it.each([false, true])('preserves completed Auto state and approve permissions when HTTP omits auto_state (SSE first: %s)', async (eventFirst) => {
  const h = createHarness();
  await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
  const auto_state = { run_id: 'completed-auto', status: 'completed', goal: 'previous goal', started_at: '', updated_at: '' };
  const transitions = (allowed: boolean) => ({ current_mode: 'plan', targets: Object.fromEntries(['ask', 'plan', 'act', 'auto', 'desktop'].map(mode => [mode, { allowed: mode === 'act' && allowed, requires_confirm: false }])) });
  act(() => h.result.current.applyRuntimePayload({ mode: 'plan', auto_state, mode_transitions: transitions(false) }));
  const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/plan/approve', pending);
  let request: Promise<void>;
  act(() => { request = h.result.current.handlePlanApprove(reviewedPlan); });
  if (eventFirst) act(() => h.result.current.applyRuntimePayload({ mode: 'plan', active_plan: reviewedPlan, active_task: null, auto_state }));
  await act(async () => {
    pending.resolve(jsonResponse({ mode: 'plan', active_plan: reviewedPlan, active_task: null, mode_transitions: transitions(true) }));
    await request!;
  });
  expect(h.result.current.modeTransitions?.targets.act.allowed).toBe(true);
  expect(h.result.current.autoState?.run_id).toBe('completed-auto');
  expect(h.result.current.activePlan?.status).toBe('approved');
});

it('applies an explicit auto_state reset in a workflow HTTP response', async () => {
  const h = createHarness();
  await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
  act(() => h.result.current.applyRuntimePayload({ auto_state: { run_id: 'completed-auto', status: 'completed', goal: 'previous goal', started_at: '', updated_at: '' } }));
  const pending = deferred<Response>(); h.workflowRequests.set('C:/ui/api/mode', pending);
  let request: Promise<void>;
  act(() => { request = h.result.current.handleChangeMode('auto'); });
  await act(async () => { pending.resolve(jsonResponse({ mode: 'auto', auto_state: null })); await request!; });
  expect(h.result.current.autoState).toBeNull();
});


it.each(['none', 'decision', 'workflow-replay'])('refreshes server permissions after a terminal plan despite a later %s event', async (laterEvent) => {
  const h = createHarness();
  await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
  const metadata = deferred<Response>(); h.sessionRequests.set('C', metadata);
  act(() => h.result.current.applyRuntimePayload({ mode: 'act', active_plan: { ...reviewedPlan, status: 'completed', plan_revision: 9 } }));
  if (laterEvent !== 'none') act(() => h.result.current.applyRuntimePayload({
    decision: { ...decisionPayload(), status: 'resolved' },
    ...(laterEvent === 'workflow-replay' ? { mode: 'act', active_plan: { ...reviewedPlan, status: 'completed', plan_revision: 9 } } : {}),
  }));
  const mode_transitions = { current_mode: 'act', targets: Object.fromEntries(['ask', 'plan', 'act', 'auto', 'desktop'].map(mode => [mode, { allowed: mode === 'ask', requires_confirm: false }])) };
  await act(async () => { metadata.resolve(jsonResponse({ session: { active_plan: { ...reviewedPlan, status: 'completed', plan_revision: 9 }, mode_transitions } })); });
  await waitFor(() => expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(true));
});

it('does not overwrite newer transition permissions with terminal metadata', async () => {
  const h = createHarness();
  await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
  const metadata = deferred<Response>(); h.sessionRequests.set('C', metadata);
  const plan = { ...reviewedPlan, status: 'completed', plan_revision: 9 };
  const permissions = (allowed: boolean) => ({ current_mode: 'act', targets: Object.fromEntries(['ask', 'plan', 'act', 'auto', 'desktop'].map(mode => [mode, { allowed: mode === 'ask' && allowed, requires_confirm: false }])) });
  act(() => h.result.current.applyRuntimePayload({ mode: 'act', active_plan: plan }));
  act(() => h.result.current.applyRuntimePayload({ mode_transitions: permissions(false) }));
  await act(async () => { metadata.resolve(jsonResponse({ session: { active_plan: plan, mode_transitions: permissions(true) } })); });
  expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(false);
});

it('restarts terminal permissions loading after a mode change and rejects the old reply', async () => {
  const h = createHarness();
  await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
  const oldMetadata = deferred<Response>(); h.sessionRequests.set('C', oldMetadata);
  const plan = { ...reviewedPlan, status: 'completed', plan_revision: 9 };
  const permissions = (mode: string) => ({ current_mode: mode, targets: Object.fromEntries(['ask', 'plan', 'act', 'auto', 'desktop'].map(target => [target, { allowed: target !== mode, requires_confirm: false }])) });
  act(() => h.result.current.applyRuntimePayload({ mode: 'act', active_plan: plan }));
  const metadataCalls = h.fetchMock.mock.calls.filter(([url]) => url === `/ui/api/sessions/${h.result.current.selectedConversation}`);
  const oldSignal = metadataCalls[metadataCalls.length - 1]?.[1]?.signal;
  const nextMetadata = deferred<Response>(); h.sessionRequests.set('C', nextMetadata);
  act(() => h.result.current.applyRuntimePayload({ mode: 'ask' }));
  expect(oldSignal?.aborted).toBe(true);
  await act(async () => {
    nextMetadata.resolve(jsonResponse({ session: { active_plan: plan, mode_transitions: permissions('ask') } }));
    await nextMetadata.promise;
  });
  await act(async () => { oldMetadata.resolve(jsonResponse({ session: { active_plan: plan, mode_transitions: permissions('act') } })); });
  expect(h.result.current.modeTransitions?.currentMode).toBe('ask');
  expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(false);
});

it('does not publish a late session security refresh into a different conversation', async () => {
  const h = createHarness();
  await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
  const old = deferred<typeof DEFAULT_SESSION_SECURITY_SUMMARY>();
  vi.mocked(loadSessionSecuritySummary).mockImplementationOnce(() => old.promise);
  let pending!: Promise<void>;
  act(() => { pending = h.result.current.refreshSessionSecuritySummary(); });
  await act(async () => { await h.result.current.handleSelectConversation('B'); });
  await act(async () => { old.resolve({ policyLabel: 'YOLO', safeMode: false, yoloActive: true }); await pending; });
  expect(h.result.current.sessionSecuritySummary).toEqual(DEFAULT_SESSION_SECURITY_SUMMARY);
});

it('reconciles a closed save for the selected session and ignores a different saved session', async () => {
  const h = createHarness();
  await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
  const reload = vi.mocked(loadSessionSecuritySummary);
  reload.mockResolvedValueOnce({ policyLabel: 'YOLO', safeMode: false, yoloActive: true });
  await act(async () => { await h.result.current.refreshSessionSecuritySummary('C'); });
  expect(h.result.current.sessionSecuritySummary.yoloActive).toBe(true);
  const oldRefresh = h.result.current.refreshSessionSecuritySummary;
  await act(async () => { await h.result.current.handleSelectConversation('B'); });
  const count = reload.mock.calls.length;
  await act(async () => { await oldRefresh('C'); });
  expect(reload.mock.calls).toHaveLength(count);
  expect(h.result.current.sessionSecuritySummary.yoloActive).toBe(false);
});

// E06 resync: mode and mode_transitions are one snapshot. A tab that lost
// the session.workflow event (mode changed in another tab) must restore
// its mode switches from the resync GET alone, and a late resync response
// must not overwrite a fresher pair delivered by SSE meanwhile.
describe('mode snapshot resync', () => {
  const transitionsFor = (currentMode: string, allowedTarget: string) => ({
    current_mode: currentMode,
    targets: Object.fromEntries(['ask', 'plan', 'act', 'auto', 'desktop'].map((mode) => [
      mode, { allowed: mode === allowedTarget, requires_confirm: false },
    ])),
  });

  const connectTransportWithEvents = (h: ReturnType<typeof createHarness>) => {
    const sources: { onmessage: ((event: { data: string }) => void) | null }[] = [];
    vi.stubGlobal('EventSource', class {
      onmessage: ((event: { data: string }) => void) | null = null;
      onopen: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor() { sources.push(this); }
      close() {}
    });
    const transport = renderHook(() => useSessionTransport({
      sessionHeader: 'X-Test', selectedConversation: h.result.current.selectedConversation,
      forceCanvasNext: false, consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(),
      onStatusMessage: vi.fn(), onStreamWarning: vi.fn(),
      onRuntimePayload: (payload) => h.result.current.applyRuntimePayload(payload),
    onWorkflowSnapshotStart: () => h.result.current.captureWorkflowVersion(),
    onWorkflowSnapshotPayload: (payload, version) =>
      h.result.current.applyWorkflowSnapshotPayload(payload, version),
      onOpenStreamedArtifact: vi.fn(), setArtifactViewerArtifactId: vi.fn(), loadSessions: async () => [],
    }), { wrapper: browserWrapper });
    h.transportRef.current = transport.result.current.bridge;
    const emit = (type: string, payload: unknown) => {
      act(() => { sources[0]?.onmessage?.({ data: JSON.stringify({ type, payload }) }); });
    };
    return { transport, emit };
  };

  it('restores mode switches from the resync state snapshot without another SSE event', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    // This tab still shows ask; the mode changed to plan in another tab
    // and its session.workflow event was lost.
    act(() => h.result.current.applyRuntimePayload({
      mode: 'ask', mode_transitions: transitionsFor('ask', 'plan'),
    }));
    expect(h.result.current.modeTransitions?.currentMode).toBe('ask');
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    emit('session.resync_required', {});
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    await act(async () => {
      state.resolve(jsonResponse({
        mode: 'plan', active_plan: null, active_task: null, auto_state: null,
        pending_decision: null, mode_transitions: transitionsFor('plan', 'act'),
      }));
      await state.promise;
    });
    expect(h.result.current.sessionMode).toBe('plan');
    expect(h.result.current.modeTransitions?.currentMode).toBe('plan');
    expect(h.result.current.modeTransitions?.targets.act.allowed).toBe(true);
  });

  it('does not let a late resync response overwrite a fresher SSE workflow pair', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    act(() => h.result.current.applyRuntimePayload({
      mode: 'ask', mode_transitions: transitionsFor('ask', 'plan'),
    }));
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    emit('session.resync_required', {});
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    // Fresher pair arrives over SSE while the resync GET is in flight.
    emit('session.workflow', {
      mode: 'act', active_plan: null, active_task: null, auto_state: null,
      mode_transitions: transitionsFor('act', 'ask'),
    });
    expect(h.result.current.sessionMode).toBe('act');
    expect(h.result.current.modeTransitions?.currentMode).toBe('act');
    await act(async () => {
      state.resolve(jsonResponse({
        mode: 'plan', active_plan: null, active_task: null, auto_state: null,
        pending_decision: null, mode_transitions: transitionsFor('plan', 'act'),
      }));
      await state.promise;
    });
    expect(h.result.current.sessionMode).toBe('act');
    expect(h.result.current.modeTransitions?.currentMode).toBe('act');
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(true);
  });

  it('restores the mode pair when auto.progress lands during the resync GET', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    // Missed session.workflow: this tab still shows ask with ask switches.
    act(() => h.result.current.applyRuntimePayload({
      mode: 'ask', mode_transitions: transitionsFor('ask', 'plan'),
    }));
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    emit('session.resync_required', {});
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    // Partial progress carries only auto_state; it must not cancel the
    // snapshot that restores the mode/mode_transitions pair.
    emit('auto.progress', {
      auto_state: { run_id: 'run-fresh', status: 'coding', goal: 'goal', started_at: '', updated_at: '' },
    });
    expect(h.result.current.autoState?.run_id).toBe('run-fresh');
    // Transitions are derived from auto_state server-side, so the GET
    // that predates the progress is not a consistent snapshot: the
    // resync refetches instead of mixing fresh auto_state with the
    // older transitions.
    const consistent = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', consistent);
    await act(async () => {
      state.resolve(jsonResponse({
        mode: 'plan', active_plan: null, active_task: null, auto_state: null,
        pending_decision: null, mode_transitions: transitionsFor('plan', 'act'),
      }));
      await state.promise;
    });
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(2));
    await act(async () => {
      consistent.resolve(jsonResponse({
        mode: 'plan', active_plan: null, active_task: null,
        auto_state: { run_id: 'run-fresh', status: 'coding', goal: 'goal', started_at: '', updated_at: '' },
        pending_decision: null, mode_transitions: transitionsFor('plan', 'act'),
      }));
      await consistent.promise;
    });
    expect(h.result.current.sessionMode).toBe('plan');
    expect(h.result.current.modeTransitions?.currentMode).toBe('plan');
    expect(h.result.current.modeTransitions?.targets.act.allowed).toBe(true);
    // The fresher progress auto_state survives the older snapshot field.
    expect(h.result.current.autoState?.run_id).toBe('run-fresh');
  });

  it('does not apply stale transition permissions after auto becomes active during the resync GET', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    act(() => h.result.current.applyRuntimePayload({
      mode: 'auto', mode_transitions: transitionsFor('auto', 'ask'),
    }));
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    emit('session.resync_required', {});
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    // The auto run becomes active while the GET is in flight; the GET
    // snapshot still allows Desktop and leaving Auto. Mode name alone
    // matching must not make those stale permissions usable.
    emit('auto.progress', {
      auto_state: { run_id: 'run-active', status: 'coding', goal: 'goal', started_at: '', updated_at: '' },
    });
    const consistent = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', consistent);
    await act(async () => {
      state.resolve(jsonResponse({
        mode: 'auto', active_plan: null, active_task: null, auto_state: null,
        pending_decision: null, mode_transitions: transitionsFor('auto', 'desktop'),
      }));
      await state.promise;
    });
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(2));
    // Stale permissions were not applied while refetching.
    expect(h.result.current.modeTransitions?.targets.desktop.allowed).toBe(false);
    await act(async () => {
      consistent.resolve(jsonResponse({
        mode: 'auto', active_plan: null, active_task: null,
        auto_state: { run_id: 'run-active', status: 'coding', goal: 'goal', started_at: '', updated_at: '' },
        pending_decision: null, mode_transitions: transitionsFor('auto', 'act'),
      }));
      await consistent.promise;
    });
    expect(h.result.current.sessionMode).toBe('auto');
    expect(h.result.current.modeTransitions?.targets.desktop.allowed).toBe(false);
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(false);
    expect(h.result.current.autoState?.run_id).toBe('run-active');
  });

  it('holds transitions back when auto progress lands during every resync attempt', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    act(() => h.result.current.applyRuntimePayload({
      mode: 'auto', mode_transitions: transitionsFor('auto', 'desktop'),
    }));
    let pending = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', pending);
    emit('session.resync_required', {});
    for (let attempt = 0; attempt < 3; attempt += 1) {
      await waitFor(() => expect(h.fetchMock.mock.calls
        .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(attempt + 1));
      emit('auto.progress', {
        auto_state: {
          run_id: `run-${attempt}`, status: 'coding', goal: 'goal', started_at: '', updated_at: '',
        },
      });
      const next = deferred<Response>();
      h.workflowRequests.set('C:/ui/api/state', next);
      const current = pending;
      pending = next;
      await act(async () => {
        current.resolve(jsonResponse({
          mode: 'auto', active_plan: null, active_task: null, auto_state: null,
          pending_decision: null, mode_transitions: transitionsFor('auto', 'desktop'),
        }));
        await current.promise;
      });
    }
    // Mode is restored, but no consistent transitions snapshot was
    // obtained: switches stay disabled instead of using stale
    // permissions, and the freshest auto_state is preserved.
    expect(h.result.current.sessionMode).toBe('auto');
    expect(h.result.current.modeTransitions).toBeNull();
    expect(h.result.current.autoState?.run_id).toBe('run-2');
    // One deferred reconciliation recovers a consistent snapshot after
    // progress quiets down, without a reload or another SSE event.
    const consistent = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', consistent);
    const fetchesBefore = h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length;
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length)
      .toBeGreaterThan(fetchesBefore), { timeout: 4000 });
    await act(async () => {
      consistent.resolve(jsonResponse({
        mode: 'auto', active_plan: null, active_task: null,
        auto_state: { run_id: 'run-2', status: 'coding', goal: 'goal', started_at: '', updated_at: '' },
        pending_decision: null, mode_transitions: transitionsFor('auto', 'act'),
      }));
      await consistent.promise;
    });
    expect(h.result.current.modeTransitions?.currentMode).toBe('auto');
    expect(h.result.current.modeTransitions?.targets.desktop.allowed).toBe(false);
    expect(h.result.current.autoState?.run_id).toBe('run-2');
  });

  it('restores the mode pair when a decision-only packet lands during the resync GET', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    act(() => h.result.current.applyRuntimePayload({
      mode: 'ask', mode_transitions: transitionsFor('ask', 'plan'),
    }));
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    emit('session.resync_required', {});
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    // Server decision.packet payloads carry only the decision; the pair
    // restoration must still apply, without clobbering that decision.
    emit('decision.packet', {
      decision: {
        id: 'fresh-decision', kind: 'approval', status: 'pending',
        reason: 'plan', summary: 'fresh', created_at: '', updated_at: '',
      },
      cleared: false,
    });
    expect(h.result.current.pendingDecision?.id).toBe('fresh-decision');
    await act(async () => {
      state.resolve(jsonResponse({
        mode: 'plan', active_plan: null, active_task: null, auto_state: null,
        pending_decision: null, mode_transitions: transitionsFor('plan', 'act'),
      }));
      await state.promise;
    });
    expect(h.result.current.sessionMode).toBe('plan');
    expect(h.result.current.modeTransitions?.currentMode).toBe('plan');
    expect(h.result.current.modeTransitions?.targets.act.allowed).toBe(true);
    expect(h.result.current.pendingDecision?.id).toBe('fresh-decision');
  });

  it('restores the decision from the resync GET when a fresher workflow lands during it', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    act(() => h.result.current.applyRuntimePayload({
      mode: 'ask', mode_transitions: transitionsFor('ask', 'plan'),
    }));
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    emit('session.resync_required', {});
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    // Reconnect delivers resync_required, then the initial
    // session.workflow, while the GET is in flight. session.workflow
    // carries no decision, so discarding the whole GET would lose the
    // pending approval this resync exists to restore.
    emit('session.workflow', {
      mode: 'plan', active_plan: null, active_task: null, auto_state: null,
      mode_transitions: transitionsFor('plan', 'act'),
    });
    await act(async () => {
      state.resolve(jsonResponse({
        mode: 'ask', active_plan: null, active_task: null, auto_state: null,
        pending_decision: {
          id: 'restored-decision', kind: 'approval', status: 'pending',
          reason: 'plan', summary: 'restored', created_at: '', updated_at: '',
        },
        mode_transitions: transitionsFor('ask', 'plan'),
      }));
      await state.promise;
    });
    // Fresher workflow pair survives; decision is restored from the GET.
    expect(h.result.current.sessionMode).toBe('plan');
    expect(h.result.current.modeTransitions?.currentMode).toBe('plan');
    expect(h.result.current.pendingDecision?.id).toBe('restored-decision');
  });

  it('holds transitions back when the snapshot permits Desktop during an observed active auto run', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    act(() => h.result.current.applyRuntimePayload({
      mode: 'auto', mode_transitions: transitionsFor('auto', 'ask'),
    }));
    // Active run observed before the resync; no progress lands during
    // the GET, but the snapshot still carries the pre-run auto_state
    // and permissions that allow Desktop and leaving Auto.
    emit('auto.progress', {
      auto_state: { run_id: 'run-active', status: 'running', goal: 'goal', started_at: '', updated_at: '' },
    });
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    emit('session.resync_required', {});
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    await act(async () => {
      state.resolve(jsonResponse({
        mode: 'auto', active_plan: null, active_task: null, auto_state: null,
        pending_decision: null, mode_transitions: transitionsFor('auto', 'desktop'),
      }));
      await state.promise;
    });
    await waitFor(() => expect(h.result.current.modeTransitions).toBeNull());
    expect(h.result.current.sessionMode).toBe('auto');
    expect(h.result.current.autoState?.run_id).toBe('run-active');
    // Fresh workflow pair cancels the deferred reconciliation.
    emit('session.workflow', {
      mode: 'auto', active_plan: null, active_task: null,
      auto_state: { run_id: 'run-active', status: 'running', goal: 'goal', started_at: '', updated_at: '' },
      mode_transitions: transitionsFor('auto', 'act'),
    });
    expect(h.result.current.modeTransitions?.targets.desktop.allowed).toBe(false);
  });

  it('accepts a snapshot with a newer auto revision after a missed completion', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    act(() => h.result.current.applyRuntimePayload({
      mode: 'auto', mode_transitions: transitionsFor('auto', 'ask'),
    }));
    emit('auto.progress', {
      auto_state: { run_id: 'run-1', status: 'running', goal: 'goal', started_at: '', updated_at: '' },
      auto_state_revision: 5,
    });
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    emit('session.resync_required', {});
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    // This tab missed the completion event; the snapshot revision
    // proves it postdates the observed progress, so its permissions
    // unblock the switches instead of being held back forever.
    await act(async () => {
      state.resolve(jsonResponse({
        mode: 'auto', active_plan: null, active_task: null,
        auto_state: { run_id: 'run-1', status: 'completed', goal: 'goal', started_at: '', updated_at: '' },
        auto_state_revision: 6,
        pending_decision: null, mode_transitions: transitionsFor('auto', 'desktop'),
      }));
      await state.promise;
    });
    expect(h.result.current.modeTransitions?.targets.desktop.allowed).toBe(true);
    expect(h.result.current.autoState?.status).toBe('completed');
  });

  it('rejects a snapshot whose auto revision predates observed progress', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    act(() => h.result.current.applyRuntimePayload({
      mode: 'auto', mode_transitions: transitionsFor('auto', 'ask'),
    }));
    emit('auto.progress', {
      auto_state: { run_id: 'run-1', status: 'running', goal: 'goal', started_at: '', updated_at: '' },
      auto_state_revision: 5,
    });
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    emit('session.resync_required', {});
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    await act(async () => {
      state.resolve(jsonResponse({
        mode: 'auto', active_plan: null, active_task: null, auto_state: null,
        auto_state_revision: 4,
        pending_decision: null, mode_transitions: transitionsFor('auto', 'desktop'),
      }));
      await state.promise;
    });
    await waitFor(() => expect(h.result.current.modeTransitions).toBeNull());
    expect(h.result.current.autoState?.run_id).toBe('run-1');
    // Deferred reconciliation is bounded per episode: after three
    // deferred attempts the GET series stops instead of polling
    // forever against a snapshot that never reconciles.
    const stateFetches = () => h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length;
    await waitFor(() => expect(stateFetches()).toBeGreaterThan(10), { timeout: 6000 });
    const settled = stateFetches();
    await new Promise((resolve) => { setTimeout(resolve, 1600); });
    expect(stateFetches()).toBe(settled);
    emit('session.workflow', {
      mode: 'auto', active_plan: null, active_task: null,
      auto_state: { run_id: 'run-1', status: 'running', goal: 'goal', started_at: '', updated_at: '' },
      auto_state_revision: 5,
      mode_transitions: transitionsFor('auto', 'act'),
    });
    expect(h.result.current.modeTransitions?.targets.desktop.allowed).toBe(false);
  }, 15000);

  it('forwards mode_transitions from a decision.packet workflow', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { emit } = connectTransportWithEvents(h);
    act(() => h.result.current.applyRuntimePayload({
      mode: 'ask', mode_transitions: transitionsFor('ask', 'plan'),
    }));
    emit('decision.packet', {
      decision: null,
      workflow: {
        mode: 'plan', active_plan: null, active_task: null, auto_state: null,
        mode_transitions: transitionsFor('plan', 'act'),
      },
    });
    expect(h.result.current.sessionMode).toBe('plan');
    expect(h.result.current.modeTransitions?.currentMode).toBe('plan');
    expect(h.result.current.modeTransitions?.targets.act.allowed).toBe(true);
  });

  it('applies mode_transitions from the initial state snapshot', async () => {
    const initial = deferred<Response>();
    const h = createHarness(null, initial);
    await waitFor(() => expect(h.fetchMock.mock.calls
      .some(([url]) => url === '/ui/api/state')).toBe(true));
    await act(async () => {
      initial.resolve(jsonResponse({
        mode: 'plan', active_plan: null, active_task: null, auto_state: null,
        pending_decision: null, mode_transitions: transitionsFor('plan', 'act'),
      }));
      await initial.promise;
    });
    expect(h.result.current.sessionMode).toBe('plan');
    expect(h.result.current.modeTransitions?.currentMode).toBe('plan');
    expect(h.result.current.modeTransitions?.targets.act.allowed).toBe(true);
  });

  it('one resync snapshot applies the plan revision group and the active generation together', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const { transport, emit } = connectTransportWithEvents(h);
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    emit('session.resync_required', {});
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    // Rev8 running plan/task, its unconfirmed plan_cancel fact and
    // the live chat generation arrive in one snapshot: the workflow
    // group applies atomically and the derived Stop fact with it.
    await act(async () => {
      state.resolve(jsonResponse({
        session_id: 'C', mode: 'act',
        active_plan: { ...reviewedPlan, plan_revision: 8, status: 'running' },
        active_task: {
          task_id: 'task-P', plan_id: reviewedPlan.plan_id,
          plan_hash: reviewedPlan.plan_hash, current_step_id: null,
          status: 'running', started_at: '', updated_at: '',
        },
        auto_state: null, pending_decision: null,
        plan_cancel: {
          attempted: true, settled: false, unconfirmed: true,
          plan_id: reviewedPlan.plan_id, task_id: 'task-P',
          reason_code: 'settlement_timeout',
        },
        mode_transitions: transitionsFor('act', 'ask'),
        active_generation: { stream_id: 's1', cancelling: false },
        run_stop: null,
      }));
      await state.promise;
    });
    expect(h.result.current.activePlan?.plan_revision).toBe(8);
    expect(h.result.current.activePlan?.status).toBe('running');
    expect(h.result.current.activeTask?.status).toBe('running');
    expect(h.result.current.planCancel?.state).toBe('unconfirmed');
    expect(transport.result.current.sending).toBe(false);
    expect(transport.result.current.generationActive).toBe(true);
    expect(transport.result.current.canCancelGeneration).toBe(true);
    // The plan-cancel warning does not block the chat STOP, and the
    // chat cancel outcome does not clear the plan fact.
    const cancel = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/chat/cancel', cancel);
    let cancelPromise!: Promise<boolean>;
    act(() => {
      cancelPromise = transport.result.current.handleCancelChat();
    });
    await act(async () => {
      cancel.resolve(jsonResponse({
        cancelled: true, session_id: 'C', stream_id: 's1',
        run_stop: {
          attempted: true, settled: true, unconfirmed: false,
          stream_id: 's1',
        },
      }));
      expect(await cancelPromise).toBe(true);
    });
    expect(transport.result.current.generationActive).toBe(false);
    expect(h.result.current.activePlan?.plan_revision).toBe(8);
    expect(h.result.current.planCancel?.state).toBe('unconfirmed');
  });

});

// E06 snapshot atomicity: mode/activePlan/activeTask/autoState/
// planCancel/modeTransitions are one server snapshot. Overlapping
// loads must never assemble a plan of one revision with the task or
// transitions of another (Codex P2 on #375); the decision restores
// independently beside a fresher workflow group.
describe('workflow snapshot atomicity (E06)', () => {
  const transitionsFor = (currentMode: string, allowedTarget: string) => ({
    current_mode: currentMode,
    targets: Object.fromEntries(['ask', 'plan', 'act', 'auto', 'desktop'].map((mode) => [
      mode, { allowed: mode === allowedTarget, requires_confirm: false },
    ])),
  });
  const planAt = (revision: number, status: string) => ({
    ...reviewedPlan, plan_revision: revision, status,
  });
  const taskAt = (status: string) => ({
    task_id: 'task-P', plan_id: reviewedPlan.plan_id, plan_hash: reviewedPlan.plan_hash,
    current_step_id: null, status, started_at: '', updated_at: '',
  });
  const workflowAt = (
    revision: number,
    status: string,
    taskStatus: string | null = status,
    allowedTarget = 'ask',
  ) => ({
    mode: 'act',
    active_plan: planAt(revision, status),
    active_task: taskStatus === null ? null : taskAt(taskStatus),
    auto_state: null,
    plan_cancel: null,
    mode_transitions: transitionsFor('act', allowedTarget),
  });
  const unconfirmedCancel = {
    attempted: true, settled: false, unconfirmed: true,
    plan_id: reviewedPlan.plan_id, task_id: 'task-P', reason_code: 'settlement_timeout',
  };

  // Select B with both the session load and the state load in
  // flight: the two overlapping snapshot sources of the finding.
  const startSelectB = async () => {
    const sessionB = 'B';
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const session = deferred<Response>();
    h.sessionRequests.set('B', session);
    const state = deferred<Response>();
    h.workflowRequests.set('B:/ui/api/state', state);
    let select!: Promise<void>;
    act(() => { select = h.result.current.handleSelectConversation('B'); });
    await waitFor(() => expect(h.fetchMock.mock.calls.some(
      ([url]) => url === `/ui/api/sessions/${sessionB}`,
    )).toBe(true));
    await waitFor(() => expect(h.fetchMock.mock.calls.some(
      ([url, init]) => url === '/ui/api/state'
        && new Headers(init?.headers).get('X-Test') === 'B',
    )).toBe(true));
    const resolveSession = async (workflow: Record<string, unknown>, decision: unknown = null) => {
      await act(async () => {
        session.resolve(jsonResponse({
          session: { ...sessionPayload('B', '/root-B').session, ...workflow, decision },
        }));
        await select;
      });
    };
    const resolveState = async (workflow: Record<string, unknown>, decision: unknown = null) => {
      await act(async () => {
        state.resolve(jsonResponse({ ...workflow, pending_decision: decision }));
        await state.promise;
      });
    };
    return { h, resolveSession, resolveState };
  };

  it('applies a newer plan revision with its completed task and transitions as one snapshot', async () => {
    const { h, resolveSession, resolveState } = await startSelectB();
    await resolveSession(workflowAt(7, 'running', 'running', 'plan'));
    expect(h.result.current.activePlan?.plan_revision).toBe(7);
    expect(h.result.current.activeTask?.status).toBe('running');
    // The state load started before the session load applied, but its
    // snapshot postdates it: rev8 completed plan, completed task and
    // the rev8 transitions land together, never rev8 beside the
    // still-running rev7 task.
    await resolveState(workflowAt(8, 'completed', 'completed', 'ask'));
    expect(h.result.current.activePlan?.plan_revision).toBe(8);
    expect(h.result.current.activePlan?.status).toBe('completed');
    expect(h.result.current.activeTask?.status).toBe('completed');
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(true);
    expect(h.result.current.modeTransitions?.targets.plan.allowed).toBe(false);
  });

  it('keeps the newer snapshot whole when the older overlapping load lands second', async () => {
    const { h, resolveSession, resolveState } = await startSelectB();
    await resolveState(workflowAt(8, 'completed', 'completed', 'ask'));
    await resolveSession(workflowAt(7, 'running', 'running', 'plan'));
    expect(h.result.current.activePlan?.plan_revision).toBe(8);
    expect(h.result.current.activePlan?.status).toBe('completed');
    expect(h.result.current.activeTask?.status).toBe('completed');
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(true);
  });

  it('a snapshot newer than the SSE workflow between the loads supersedes it whole', async () => {
    const { h, resolveSession } = await startSelectB();
    act(() => h.result.current.applyRuntimePayload(workflowAt(7, 'running', 'running', 'plan')));
    // The session load started before the SSE event, but its
    // snapshot postdates it; the decision rides beside the group.
    await resolveSession(workflowAt(8, 'completed', 'completed', 'ask'), decisionPayload());
    expect(h.result.current.activePlan?.plan_revision).toBe(8);
    expect(h.result.current.activeTask?.status).toBe('completed');
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(true);
    expect(h.result.current.pendingDecision?.id).toBe('D');
  });

  it('a stale snapshot never resurrects a terminal SSE workflow, decision still restores', async () => {
    const { h, resolveSession, resolveState } = await startSelectB();
    act(() => h.result.current.applyRuntimePayload(workflowAt(8, 'completed', 'completed', 'ask')));
    await resolveSession(workflowAt(7, 'running', 'running', 'plan'), decisionPayload());
    expect(h.result.current.activePlan?.status).toBe('completed');
    expect(h.result.current.activeTask?.status).toBe('completed');
    expect(h.result.current.pendingDecision?.id).toBe('D');
    await resolveState(workflowAt(7, 'running', 'running', 'plan'));
    expect(h.result.current.activePlan?.plan_revision).toBe(8);
    expect(h.result.current.activeTask?.status).toBe('completed');
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(true);
  });

  it('a newer plan revision without a task clears the running task with it', async () => {
    const { h, resolveSession, resolveState } = await startSelectB();
    await resolveSession(workflowAt(7, 'running', 'running', 'plan'));
    await resolveState(workflowAt(8, 'completed', null, 'ask'));
    expect(h.result.current.activePlan?.status).toBe('completed');
    expect(h.result.current.activeTask).toBeNull();
  });

  it('an unprovable task-without-plan snapshot does not mix into the applied group', async () => {
    const { h, resolveSession, resolveState } = await startSelectB();
    await resolveSession({
      mode: 'ask', active_plan: null, active_task: null, auto_state: null,
      plan_cancel: null, mode_transitions: transitionsFor('ask', 'plan'),
    });
    await resolveState({
      mode: 'act', active_plan: null, active_task: taskAt('running'), auto_state: null,
      plan_cancel: null, mode_transitions: transitionsFor('act', 'ask'),
    });
    expect(h.result.current.sessionMode).toBe('ask');
    expect(h.result.current.activeTask).toBeNull();
    expect(h.result.current.modeTransitions?.currentMode).toBe('ask');
  });

  it('fresh auto progress during a load is kept and transitions are held back', async () => {
    const { h, resolveSession } = await startSelectB();
    act(() => h.result.current.applyRuntimePayload({
      auto_state: { run_id: 'run-fresh', status: 'coding', goal: 'goal', started_at: '', updated_at: '' },
    }));
    await resolveSession({
      mode: 'plan', active_plan: null, active_task: null, auto_state: null,
      plan_cancel: null, mode_transitions: transitionsFor('plan', 'act'),
    });
    expect(h.result.current.sessionMode).toBe('plan');
    expect(h.result.current.autoState?.run_id).toBe('run-fresh');
    // Transitions derived without the fresh auto run must not open
    // switches beside it.
    expect(h.result.current.modeTransitions).toBeNull();
  });

  it('a fresher plan_cancel fact survives a load that restores the rest of the group', async () => {
    const { h, resolveSession } = await startSelectB();
    act(() => h.result.current.applyRuntimePayload({ plan_cancel: unconfirmedCancel }));
    await resolveSession({
      mode: 'plan', active_plan: null, active_task: null, auto_state: null,
      plan_cancel: null, mode_transitions: transitionsFor('plan', 'act'),
    });
    expect(h.result.current.sessionMode).toBe('plan');
    expect(h.result.current.modeTransitions?.currentMode).toBe('plan');
    expect(h.result.current.planCancel?.state).toBe('unconfirmed');
  });

  it('a mutation response newer than the SSE workflow applies its whole group', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/plan/execute', pending);
    let request!: Promise<void>;
    act(() => { request = h.result.current.handlePlanExecute(reviewedPlan); });
    act(() => h.result.current.applyRuntimePayload(workflowAt(7, 'running', 'running', 'plan')));
    await act(async () => {
      pending.resolve(jsonResponse(workflowAt(8, 'completed', 'completed', 'ask')));
      await request;
    });
    expect(h.result.current.activePlan?.plan_revision).toBe(8);
    expect(h.result.current.activeTask?.status).toBe('completed');
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(true);
  });

  it('a mutation response does not overwrite auto progress observed after its plan revision', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/plan/execute', pending);
    let request!: Promise<void>;
    act(() => { request = h.result.current.handlePlanExecute(reviewedPlan); });
    act(() => h.result.current.applyRuntimePayload(workflowAt(7, 'running', 'running', 'plan')));
    act(() => h.result.current.applyRuntimePayload({
      auto_state: { run_id: 'run-fresh', status: 'coding', goal: 'goal', started_at: '', updated_at: '' },
    }));
    await act(async () => {
      pending.resolve(jsonResponse(workflowAt(8, 'completed', 'completed', 'ask')));
      await request;
    });
    // The rev8 response predates the observed auto run for auto_state;
    // applying it whole would erase the run, applying it in part
    // would mix revisions. The coherent rev7 group stays.
    expect(h.result.current.activePlan?.plan_revision).toBe(7);
    expect(h.result.current.activeTask?.status).toBe('running');
    expect(h.result.current.autoState?.run_id).toBe('run-fresh');
  });

  it('a decision response newer than the SSE workflow applies plan and task together', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload({ decision: decisionPayload() }));
    const pending = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/decision/respond', pending);
    let request!: Promise<void>;
    act(() => { request = h.result.current.handleDecisionRespond('approve_once'); });
    act(() => h.result.current.applyRuntimePayload(workflowAt(7, 'running', 'running', 'plan')));
    await act(async () => {
      pending.resolve(jsonResponse({ ...workflowAt(8, 'completed', 'completed', 'ask'), decision: null }));
      await request;
    });
    expect(h.result.current.activePlan?.status).toBe('completed');
    expect(h.result.current.activeTask?.status).toBe('completed');
    expect(h.result.current.pendingDecision).toBeNull();
  });

  it('a cancel response newer than the SSE workflow settles plan, task and fact together', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const pending = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/plan/cancel', pending);
    let request!: Promise<void>;
    act(() => { request = h.result.current.handlePlanCancel(); });
    act(() => h.result.current.applyRuntimePayload({
      ...workflowAt(7, 'running', 'running', 'plan'), plan_cancel: unconfirmedCancel,
    }));
    await act(async () => {
      pending.resolve(jsonResponse({
        ...workflowAt(8, 'cancelled', 'cancelled', 'ask'),
        plan_cancel: {
          attempted: true, settled: true, unconfirmed: false,
          plan_id: reviewedPlan.plan_id, task_id: 'task-P', reason_code: null,
        },
      }));
      await request;
    });
    expect(h.result.current.activePlan?.status).toBe('cancelled');
    expect(h.result.current.activeTask?.status).toBe('cancelled');
    expect(h.result.current.planCancel?.state).toBe('settled');
  });

  it('a stale resync snapshot does not overwrite a workflow applied during its GET', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const sources: { onmessage: ((event: { data: string }) => void) | null }[] = [];
    vi.stubGlobal('EventSource', class {
      onmessage: ((event: { data: string }) => void) | null = null;
      onopen: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor() { sources.push(this); }
      close() {}
    });
    const transport = renderHook(() => useSessionTransport({
      sessionHeader: 'X-Test', selectedConversation: h.result.current.selectedConversation,
      forceCanvasNext: false, consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(),
      onStatusMessage: vi.fn(), onStreamWarning: vi.fn(),
      onRuntimePayload: (payload) => h.result.current.applyRuntimePayload(payload),
      onWorkflowSnapshotStart: () => h.result.current.captureWorkflowVersion(),
      onWorkflowSnapshotPayload: (payload, version) =>
        h.result.current.applyWorkflowSnapshotPayload(payload, version),
      onOpenStreamedArtifact: vi.fn(), setArtifactViewerArtifactId: vi.fn(), loadSessions: async () => [],
    }), { wrapper: browserWrapper });
    h.transportRef.current = transport.result.current.bridge;
    const state = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/state', state);
    act(() => {
      sources[0]?.onmessage?.({ data: JSON.stringify({ type: 'session.resync_required', payload: {} }) });
    });
    await waitFor(() => expect(h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/state').length).toBeGreaterThan(1));
    // A session load / mutation applies the terminal group while the
    // resync GET (captured before it) is still in flight.
    act(() => h.result.current.applyRuntimePayload(workflowAt(8, 'completed', 'completed', 'ask')));
    await act(async () => {
      state.resolve(jsonResponse({
        ...workflowAt(7, 'running', 'running', 'plan'), pending_decision: decisionPayload(),
      }));
      await state.promise;
    });
    expect(h.result.current.activePlan?.plan_revision).toBe(8);
    expect(h.result.current.activeTask?.status).toBe('completed');
    // The decision the resync exists to restore still lands.
    expect(h.result.current.pendingDecision?.id).toBe('D');
  });

  it('a stale live payload with a lower plan revision does not roll the group back', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload(workflowAt(8, 'completed', 'completed', 'ask')));
    act(() => h.result.current.applyRuntimePayload({
      ...workflowAt(7, 'running', 'running', 'plan'), decision: decisionPayload(),
    }));
    expect(h.result.current.activePlan?.plan_revision).toBe(8);
    expect(h.result.current.activeTask?.status).toBe('completed');
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(true);
    expect(h.result.current.pendingDecision?.id).toBe('D');
  });

  it('a late load for the previous session never applies its workflow group', async () => {
    const { h, resolveSession } = await startSelectB();
    await act(async () => { await h.result.current.handleSelectConversation('A'); });
    expect(h.result.current.sessionMode).toBe('ask');
    await resolveSession(workflowAt(8, 'completed', 'completed', 'ask'));
    expect(h.result.current.selectedConversation).toBe('A');
    expect(h.result.current.sessionMode).toBe('ask');
    expect(h.result.current.activePlan).toBeNull();
    expect(h.result.current.activeTask).toBeNull();
  });

  it('plan cancel names the shown plan/task; mismatch applies the actual group, repeat names the new plan', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload({
      ...workflowAt(7, 'running', 'running', 'plan'), plan_cancel: unconfirmedCancel,
    }));
    expect(h.result.current.planCancel?.state).toBe('unconfirmed');
    const cancelCalls = () => h.fetchMock.mock.calls
      .filter(([url]) => url === '/ui/api/plan/cancel');
    const first = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/plan/cancel', first);
    let request!: Promise<void>;
    act(() => { request = h.result.current.handlePlanCancel(); });
    // The request names exactly what is on screen; the server
    // CAS-checks it instead of stopping the current plan blindly.
    expect(cancelCalls()).toHaveLength(1);
    expect(JSON.parse(String(cancelCalls()[0][1]?.body))).toEqual({
      expected_plan_id: reviewedPlan.plan_id, expected_task_id: 'task-P',
    });
    expect(new Headers(cancelCalls()[0][1]?.headers).get('Content-Type'))
      .toBe('application/json');
    // The shown plan was already replaced server-side: nothing was
    // stopped, and the mismatch snapshot (new plan, its task, its
    // own plan_cancel fact, transitions) applies as one group --
    // the old unconfirmed fact does not ride beside the new plan
    // as an invented warning.
    await act(async () => {
      first.resolve(jsonResponse({
        ok: true, session_id: 'C', cancelled: false,
        reason_code: 'plan_mismatch',
        expected_plan_id: reviewedPlan.plan_id, expected_task_id: 'task-P',
        mode: 'act',
        active_plan: { ...reviewedPlan, plan_id: 'new-plan', plan_revision: 1, status: 'running' },
        active_task: {
          task_id: 'task-Q', plan_id: 'new-plan', plan_hash: reviewedPlan.plan_hash,
          current_step_id: null, status: 'running', started_at: '', updated_at: '',
        },
        auto_state: null, plan_cancel: null,
        mode_transitions: transitionsFor('act', 'ask'),
      }));
      await request;
    });
    expect(h.result.current.activePlan?.plan_id).toBe('new-plan');
    expect(h.result.current.activePlan?.status).toBe('running');
    expect(h.result.current.activeTask?.task_id).toBe('task-Q');
    expect(h.result.current.activeTask?.status).toBe('running');
    expect(h.result.current.planCancel).toBeNull();
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(true);
    expect(h.result.current.modeError).toBeNull();
    expect(h.onStatusMessage).toHaveBeenLastCalledWith(
      'План на экране уже не актуален; ничего не остановлено.',
    );
    // A repeat cancel is a fresh decision against the new plan
    // now on screen, and names it.
    const second = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/plan/cancel', second);
    act(() => { request = h.result.current.handlePlanCancel(); });
    expect(cancelCalls()).toHaveLength(2);
    expect(JSON.parse(String(cancelCalls()[1][1]?.body))).toEqual({
      expected_plan_id: 'new-plan', expected_task_id: 'task-Q',
    });
    await act(async () => {
      second.resolve(jsonResponse({
        ok: true, session_id: 'C', cancelled: true, mode: 'act',
        active_plan: { ...reviewedPlan, plan_id: 'new-plan', plan_revision: 1, status: 'cancelled' },
        active_task: {
          task_id: 'task-Q', plan_id: 'new-plan', plan_hash: reviewedPlan.plan_hash,
          current_step_id: null, status: 'cancelled', started_at: '', updated_at: '',
        },
        auto_state: null,
        plan_cancel: {
          attempted: true, settled: true, unconfirmed: false,
          plan_id: 'new-plan', task_id: 'task-Q', reason_code: null,
        },
        mode_transitions: transitionsFor('act', 'ask'),
      }));
      await request;
    });
    expect(h.result.current.activePlan?.status).toBe('cancelled');
    expect(h.result.current.activeTask?.status).toBe('cancelled');
    expect(h.result.current.planCancel?.state).toBe('settled');
  });

  it('plan cancel without a shown task names only the shown plan', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload(workflowAt(7, 'running', null, 'plan')));
    const pending = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/plan/cancel', pending);
    let request!: Promise<void>;
    act(() => { request = h.result.current.handlePlanCancel(); });
    const calls = h.fetchMock.mock.calls.filter(([url]) => url === '/ui/api/plan/cancel');
    expect(JSON.parse(String(calls[0][1]?.body))).toEqual({
      expected_plan_id: reviewedPlan.plan_id,
    });
    await act(async () => {
      pending.resolve(jsonResponse({
        ...workflowAt(7, 'cancelled', null, 'ask'),
        plan_cancel: {
          attempted: true, settled: true, unconfirmed: false,
          plan_id: reviewedPlan.plan_id, task_id: null, reason_code: 'not_running',
        },
      }));
      await request;
    });
    expect(h.result.current.activePlan?.status).toBe('cancelled');
    expect(h.result.current.planCancel?.state).toBe('settled');
  });

  it('a mismatch answer without the whole workflow group applies nothing', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload({
      ...workflowAt(7, 'running', 'running', 'plan'), plan_cancel: unconfirmedCancel,
    }));
    const pending = deferred<Response>();
    h.workflowRequests.set('C:/ui/api/plan/cancel', pending);
    let request!: Promise<void>;
    act(() => { request = h.result.current.handlePlanCancel(); });
    await act(async () => {
      // No plan_cancel / mode_transitions: the snapshot is not a
      // whole group, so the new plan must not land beside the old
      // fact and no warning is invented or cleared.
      pending.resolve(jsonResponse({
        ok: true, session_id: 'C', cancelled: false,
        reason_code: 'plan_mismatch', mode: 'act',
        active_plan: { ...reviewedPlan, plan_id: 'new-plan', plan_revision: 1, status: 'running' },
        active_task: {
          task_id: 'task-Q', plan_id: 'new-plan', plan_hash: reviewedPlan.plan_hash,
          current_step_id: null, status: 'running', started_at: '', updated_at: '',
        },
      }));
      await request;
    });
    expect(h.result.current.activePlan?.plan_id).toBe(reviewedPlan.plan_id);
    expect(h.result.current.activeTask?.task_id).toBe('task-P');
    expect(h.result.current.planCancel?.state).toBe('unconfirmed');
    expect(h.result.current.modeError).toBe('Failed to cancel plan.');
  });

  // Placeholder revision honesty (#401 remainder): an unknown plan
  // revision carries only a placeholder value, so it must never
  // prove stale, fresh or superseded in workflow comparisons.
  it('does not drop an unknown-revision plan group as stale beside a known revision', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    act(() => h.result.current.applyRuntimePayload(workflowAt(8, 'completed', 'completed', 'ask')));
    expect(h.result.current.activePlan?.status).toBe('completed');
    // Live payloads are ordered; a fractional revision is unknown,
    // not revision 1, so it cannot prove this group stale.
    act(() => h.result.current.applyRuntimePayload(workflowAt(8.5, 'running', 'running', 'plan')));
    expect(h.result.current.activePlan?.status).toBe('running');
    expect(h.result.current.activePlan?.plan_revision_known).toBe(false);
    expect(h.result.current.activeTask?.status).toBe('running');
  });

  it('an unknown evidence revision does not prove a snapshot supersedes the fresher workflow', async () => {
    const { h, resolveSession } = await startSelectB();
    act(() => h.result.current.applyRuntimePayload(workflowAt(7.5, 'running', 'running', 'plan')));
    expect(h.result.current.activePlan?.plan_revision_known).toBe(false);
    // The snapshot revision is known and higher than the placeholder,
    // but the fresher observation revision is unknown: supersede is
    // unproven, so the snapshot group must not replace it whole.
    await resolveSession(workflowAt(8, 'completed', 'completed', 'ask'));
    expect(h.result.current.activePlan?.status).toBe('running');
    expect(h.result.current.activePlan?.plan_revision_known).toBe(false);
    expect(h.result.current.activeTask?.status).toBe('running');
  });

  it('does not refresh terminal permissions on placeholder revision equality', async () => {
    const h = createHarness();
    await waitFor(() => expect(h.result.current.selectedConversation).toBe('C'));
    const metadata = deferred<Response>(); h.sessionRequests.set('C', metadata);
    act(() => h.result.current.applyRuntimePayload(workflowAt(9.5, 'completed', 'completed', 'plan')));
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(false);
    await act(async () => {
      metadata.resolve(jsonResponse({
        session: {
          active_plan: planAt(9.5, 'completed'),
          mode_transitions: transitionsFor('act', 'ask'),
        },
      }));
      await metadata.promise;
    });
    // Both revisions are unknown placeholders: equality proves
    // nothing, so the fetched permissions must not land.
    expect(h.result.current.modeTransitions?.targets.ask.allowed).toBe(false);
  });

});
