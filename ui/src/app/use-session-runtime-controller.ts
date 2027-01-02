import { useBrowserSubject } from './browser-subject';
import { fetchPrimaryChat, readPrimaryRevision, updatePrimaryChat, type PrimaryChatState, type KnownPrimaryChat } from './primary-chat';
import { useEffect, useRef, useState, type MutableRefObject } from 'react';

import { RootReconcileGuard, shouldAbandonInitialLoadOnError } from './root-reconcile';
import type { ComposerUiSettings, PlanCancelFact } from './session-payload';
import {
  assertKnownPlanRevision,
  extractErrorMessage,
  extractSessionIdFromPayload,
  parseAutoState,
  parseDecisionResumeWorkspaceRoot,
  parseMessages,
  parseModeTransitions,
  parsePlanCancel,
  parsePlanEnvelope,
  parseRouteOptions,
  parseRouteOptionsState,
  parseSelectedModel,
  parseSessionArtifacts,
  parseSessionFiles,
  parseSessionMode,
  parseSessionOutput,
  parseTaskExecution,
  parseUiDecision,
  parseWorkspaceRoot,
} from './session-payload';
import {
  DEFAULT_SESSION_SECURITY_SUMMARY,
  loadSessionSecuritySummary,
  type SessionSecuritySummary,
} from './session-security';
import {
  loadLastModel,
  loadLastSessionId,
  saveLastModel,
  saveLastSessionId,
} from './session-storage';
import type { SessionTransportBridge } from './session-bridges';
import type {
  AutoState,
  ComputerActivityEvent,
  DecisionRespondChoice,
  KnownSessionMode,
  ModeTransitionsContract,
  PlanEnvelope,
  ProviderModels,
  RouteOptions,
  RouteOptionsState,
  SelectedModel,
  SessionMode,
  SessionSummary,
  TaskExecutionState,
  UiDecision,
} from './types';

type WorkflowSnapshot = {
  mode: SessionMode;
  workspaceRoot?: string;
  activePlan: PlanEnvelope | null;
  activeTask: TaskExecutionState | null;
  autoState?: AutoState | null;
  modeTransitions: ModeTransitionsContract | null;
  planCancel?: PlanCancelFact | null;
  // Raw generation facts from the same snapshot, applied through
  // the transport bridge under its freshness capture. Absent
  // (older payload) claims nothing.
  activeGeneration?: unknown;
  runStop?: unknown;
  generationSnapshotSeq?: unknown;
  generationSnapshotEpoch?: unknown;
  // Not a workflow field: the cancel answer refused because the
  // shown plan/task was already replaced (nothing was stopped).
  // The snapshot beside it is the current workflow group.
  planCancelMismatch?: boolean;
};

type WorkflowField = keyof WorkflowSnapshot | 'decision';
type WorkflowEvidence = { version: number; signature: string; planId?: string; planRevision?: number };

type UseSessionRuntimeControllerOptions = {
  sessionHeader: string;
  providerModels: ProviderModels[];
  loadSessions: () => Promise<SessionSummary[]>;
  loadModels: () => Promise<ProviderModels[]>;
  loadComposerSettings: () => Promise<ComposerUiSettings>;
  onStatusMessage: (message: string | null) => void;
  transportRef: MutableRefObject<SessionTransportBridge | null>;
};

export type SessionRuntimeControllerResult = {
  selectedConversation: string | null;
  primaryChat: PrimaryChatState;
  primaryBusy: boolean;
  primaryCanDesignate: boolean;
  refreshPrimaryChat: () => Promise<PrimaryChatState>;
  handleSetPrimaryChat: (sessionId: string | null, observedPointer: KnownPrimaryChat) => Promise<void>;
  selectedModel: SelectedModel | null;
  savingModel: boolean;
  routeOptionsState: RouteOptionsState | null;
  savingRouteOptions: boolean;
  sessionMode: SessionMode;
  activePlan: PlanEnvelope | null;
  activeTask: TaskExecutionState | null;
  autoState: AutoState | null;
  planCancel: PlanCancelFact | null;
  modeTransitions: ModeTransitionsContract | null;
  pendingDecision: UiDecision | null;
  decisionBusy: boolean;
  decisionError: string | null;
  sessionSecuritySummary: SessionSecuritySummary;
  workspaceRoot: string;
  computerEvents: ComputerActivityEvent[];
  modeBusy: boolean;
  planCancelling: boolean;
  modeError: string | null;
  handleSelectConversation: (sessionId: string) => Promise<void>;
  handleCreateConversation: () => Promise<void>;
  handleDeleteConversation: (sessionId: string) => Promise<void>;
  handleSetModel: (provider: string, model: string) => Promise<boolean>;
  handleSetRouteOptions: (options: RouteOptions | null) => Promise<boolean>;
  handleChangeMode: (mode: KnownSessionMode) => Promise<void>;
  handlePlanDraft: (goal: string) => Promise<void>;
  handlePlanApprove: (plan: PlanEnvelope) => Promise<void>;
  handlePlanExecute: (plan: PlanEnvelope) => Promise<void>;
  handlePlanCancel: () => Promise<void>;
  handleDecisionRespond: (
    choice: DecisionRespondChoice,
    editedPayload?: Record<string, unknown> | null,
    onResume?: (resume: unknown) => void,
    onRejected?: () => void,
  ) => Promise<void>;
  applyWorkspaceRoot: (workspaceRoot: string) => void;
  refreshSessionSecuritySummary: (sessionId?: string | null) => Promise<void>;
  applyRuntimePayload: (payload: unknown) => void;
  captureWorkflowVersion: () => number;
  applyWorkflowSnapshotPayload: (payload: unknown, version: number) => void;
};

const isModelAvailable = (model: SelectedModel, providers: ProviderModels[]) =>
  providers.some((provider) => provider.provider === model.provider && provider.models.includes(model.model));

const parseProvidedAutoState = (payload: unknown): Pick<WorkflowSnapshot, 'autoState'> => {
  const body = payload as { auto_state?: unknown };
  return body.auto_state === undefined ? {} : { autoState: parseAutoState(body.auto_state) };
};

// Absent plan_cancel (older payload) claims nothing and keeps the
// current fact; an explicit null is the server's reset (new
// plan/task) and clears it.
const parseProvidedPlanCancel = (payload: unknown): Pick<WorkflowSnapshot, 'planCancel'> => {
  const body = payload as { plan_cancel?: unknown };
  return body.plan_cancel === undefined ? {} : { planCancel: parsePlanCancel(body.plan_cancel) };
};

// Generation pair from a workflow snapshot payload, provided-only:
// absent fields claim nothing and must not clear fresher facts.
const parseProvidedGenerationFacts = (
  payload: unknown,
): Pick<
  WorkflowSnapshot,
  'activeGeneration' | 'runStop' | 'generationSnapshotSeq' | 'generationSnapshotEpoch'
> => {
  const body = payload as {
    active_generation?: unknown;
    run_stop?: unknown;
    generation_snapshot_seq?: unknown;
    generation_snapshot_epoch?: unknown;
  };
  return {
    ...(body.active_generation === undefined
      ? {} : { activeGeneration: body.active_generation }),
    ...(body.run_stop === undefined ? {} : { runStop: body.run_stop }),
    ...(body.generation_snapshot_seq === undefined
      ? {} : { generationSnapshotSeq: body.generation_snapshot_seq }),
    ...(body.generation_snapshot_epoch === undefined
      ? {} : { generationSnapshotEpoch: body.generation_snapshot_epoch }),
  };
};

const setSessionModelRemote = async (
  sessionId: string,
  sessionHeader: string,
  provider: string,
  model: string,
  options?: RouteOptions | null,
): Promise<{ model: SelectedModel; route: RouteOptionsState | null }> => {
  const response = await fetch('/ui/api/session-model', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      [sessionHeader]: sessionId,
    },
    body: JSON.stringify(
      options === undefined ? { provider, model } : { provider, model, options },
    ),
  });
  const payload: unknown = await response.json();
  if (!response.ok) {
    // A refusal may carry the server-confirmed current selection;
    // keep showing it (never the rejected model) alongside the
    // honest reason. Absent or malformed detail claims nothing and
    // must not overwrite the local selection.
    const refusal = new Error(extractErrorMessage(payload, 'Failed to set model.')) as
      Error & { selectedModel?: SelectedModel | null };
    const error = (payload as { error?: unknown } | null)?.error;
    const details = (error as { details?: unknown } | null)?.details;
    if (details && typeof details === 'object' && 'selected_model' in details) {
      const claimed = (details as { selected_model?: unknown }).selected_model;
      const parsed = parseSelectedModel(claimed);
      if (claimed === null) {
        refusal.selectedModel = null;
      } else if (parsed && parsed.provider.trim() && parsed.model.trim()) {
        refusal.selectedModel = parsed;
      }
    }
    throw refusal;
  }
  const parsed = parseSelectedModel((payload as { selected_model?: unknown }).selected_model);
  return {
    model: parsed || { provider, model },
    route: parseRouteOptionsState((payload as { route?: unknown }).route),
  };
};

const loadRouteOptionsRemote = async (
  sessionId: string,
): Promise<RouteOptionsState | null> => {
  const response = await fetch(
    `/ui/api/sessions/${encodeURIComponent(sessionId)}/route-options`,
  );
  const payload: unknown = await response.json();
  if (!response.ok) {
    throw new Error(extractErrorMessage(payload, 'Failed to load route options.'));
  }
  return parseRouteOptionsState(payload);
};

const setSessionModeRemote = async (
  sessionId: string,
  sessionHeader: string,
  mode: KnownSessionMode,
): Promise<WorkflowSnapshot> => {
  const response = await fetch('/ui/api/mode', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      [sessionHeader]: sessionId,
    },
    body: JSON.stringify({
      mode,
      confirm: mode === 'act',
    }),
  });
  const payload: unknown = await response.json();
  if (!response.ok) {
    throw new Error(extractErrorMessage(payload, 'Failed to set mode.'));
  }
  return {
    mode: parseSessionMode((payload as { mode?: unknown }).mode),
    workspaceRoot: parseWorkspaceRoot((payload as { workspace_root?: unknown }).workspace_root) || undefined,
    activePlan: parsePlanEnvelope((payload as { active_plan?: unknown }).active_plan),
    activeTask: parseTaskExecution((payload as { active_task?: unknown }).active_task),
    ...parseProvidedAutoState(payload),
    ...parseProvidedPlanCancel(payload),
    ...parseProvidedGenerationFacts(payload),
    modeTransitions: parseModeTransitions(
      (payload as { mode_transitions?: unknown }).mode_transitions,
    ),
  };
};

const draftPlanRemote = async (
  sessionId: string,
  sessionHeader: string,
  goal: string,
): Promise<WorkflowSnapshot> => {
  const response = await fetch('/ui/api/plan/draft', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      [sessionHeader]: sessionId,
    },
    body: JSON.stringify({ goal }),
  });
  const payload: unknown = await response.json();
  if (!response.ok) {
    throw new Error(extractErrorMessage(payload, 'Failed to draft plan.'));
  }
  return {
    mode: parseSessionMode((payload as { mode?: unknown }).mode),
    activePlan: parsePlanEnvelope((payload as { active_plan?: unknown }).active_plan),
    activeTask: parseTaskExecution((payload as { active_task?: unknown }).active_task),
    ...parseProvidedAutoState(payload),
    ...parseProvidedPlanCancel(payload),
    ...parseProvidedGenerationFacts(payload),
    modeTransitions: parseModeTransitions(
      (payload as { mode_transitions?: unknown }).mode_transitions,
    ),
  };
};

const approvePlanRemote = async (
  sessionId: string,
  sessionHeader: string,
  plan: PlanEnvelope,
): Promise<WorkflowSnapshot> => {
  assertKnownPlanRevision(plan);
  const response = await fetch('/ui/api/plan/approve', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      [sessionHeader]: sessionId,
    },
    body: JSON.stringify({ plan_id: plan.plan_id, plan_hash: plan.plan_hash, plan_revision: plan.plan_revision }),
  });
  const payload: unknown = await response.json();
  if (!response.ok) {
    throw new Error(extractErrorMessage(payload, 'Failed to approve plan.'));
  }
  return {
    mode: parseSessionMode((payload as { mode?: unknown }).mode),
    activePlan: parsePlanEnvelope((payload as { active_plan?: unknown }).active_plan),
    activeTask: parseTaskExecution((payload as { active_task?: unknown }).active_task),
    ...parseProvidedAutoState(payload),
    ...parseProvidedPlanCancel(payload),
    ...parseProvidedGenerationFacts(payload),
    modeTransitions: parseModeTransitions(
      (payload as { mode_transitions?: unknown }).mode_transitions,
    ),
  };
};

const executePlanRemote = async (
  sessionId: string,
  sessionHeader: string,
  plan: PlanEnvelope,
): Promise<WorkflowSnapshot & { decision: UiDecision | null }> => {
  assertKnownPlanRevision(plan);
  const response = await fetch('/ui/api/plan/execute', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Idempotency-Key': crypto.randomUUID(),
      [sessionHeader]: sessionId,
    },
    body: JSON.stringify({ plan_id: plan.plan_id, plan_hash: plan.plan_hash, plan_revision: plan.plan_revision }),
  });
  const payload: unknown = await response.json();
  if (!response.ok) {
    const error = (payload as { error?: { code?: unknown } }).error;
    const code = error && typeof error === 'object' ? (error as { code?: unknown }).code : null;
    if (code !== 'switch_to_act_required') {
      throw new Error(extractErrorMessage(payload, 'Failed to execute plan.'));
    }
  }
  return {
    mode: parseSessionMode((payload as { mode?: unknown }).mode),
    activePlan: parsePlanEnvelope((payload as { active_plan?: unknown }).active_plan),
    activeTask: parseTaskExecution((payload as { active_task?: unknown }).active_task),
    ...parseProvidedAutoState(payload),
    ...parseProvidedPlanCancel(payload),
    ...parseProvidedGenerationFacts(payload),
    modeTransitions: parseModeTransitions(
      (payload as { mode_transitions?: unknown }).mode_transitions,
    ),
    decision: parseUiDecision((payload as { decision?: unknown }).decision),
  };
};

const cancelPlanRemote = async (
  sessionId: string,
  sessionHeader: string,
  expectedPlanId: string | null,
  expectedTaskId: string | null,
): Promise<WorkflowSnapshot> => {
  // The request names the plan/task on screen; the server
  // CAS-checks them against the current workflow before any
  // signal/fact/cleanup instead of stopping whatever plan is
  // current now. No shown plan/task keeps the legacy unnamed
  // request (older flow with nothing on screen to bind).
  const binding = {
    ...(expectedPlanId ? { expected_plan_id: expectedPlanId } : {}),
    ...(expectedTaskId ? { expected_task_id: expectedTaskId } : {}),
  };
  const response = await fetch('/ui/api/plan/cancel', {
    method: 'POST',
    headers: {
      ...(Object.keys(binding).length > 0
        ? { 'Content-Type': 'application/json' }
        : {}),
      [sessionHeader]: sessionId,
    },
    ...(Object.keys(binding).length > 0
      ? { body: JSON.stringify(binding) }
      : {}),
  });
  const payload: unknown = await response.json();
  if (!response.ok) {
    throw new Error(extractErrorMessage(payload, 'Failed to cancel plan.'));
  }
  const body = (payload && typeof payload === 'object' && !Array.isArray(payload))
    ? payload as Record<string, unknown>
    : {};
  const mismatch = body.reason_code === 'plan_mismatch';
  if (mismatch && (body.cancelled !== false
      || !('mode' in body) || !('active_plan' in body)
      || !('active_task' in body) || !('plan_cancel' in body)
      || !('mode_transitions' in body))) {
    // A mismatch is only as good as its snapshot: without the
    // whole current workflow group (plan_cancel fact included)
    // nothing applies in part and no warning is invented or
    // cleared beside a plan it does not belong to.
    throw new Error('Failed to cancel plan.');
  }
  return {
    mode: parseSessionMode(body.mode),
    activePlan: parsePlanEnvelope(body.active_plan),
    activeTask: parseTaskExecution(body.active_task),
    ...parseProvidedAutoState(payload),
    ...parseProvidedPlanCancel(payload),
    ...parseProvidedGenerationFacts(payload),
    modeTransitions: parseModeTransitions(body.mode_transitions),
    ...(mismatch ? { planCancelMismatch: true } : {}),
  };
};

export function useSessionRuntimeController({
  sessionHeader,
  providerModels,
  loadSessions,
  loadModels,
  loadComposerSettings,
  onStatusMessage,
  transportRef,
}: UseSessionRuntimeControllerOptions): SessionRuntimeControllerResult {
  const browserSubject = useBrowserSubject();
  const resyncFetchInFlightRef = useRef(false);
  const reconcileGuardRef = useRef(new RootReconcileGuard());
  const [selectedConversation, setSelectedConversation] = useState<string | null>(null);
  const [primaryChat, setPrimaryChat] = useState<PrimaryChatState>({kind:'loading'});
  const primaryChatRef = useRef<PrimaryChatState>(primaryChat);
  const [primaryBusy, setPrimaryBusy] = useState(false);
  const primaryReadRef = useRef<Promise<PrimaryChatState> | null>(null);
  const primaryMutationRef = useRef(false);
  const primaryRefreshPendingRef = useRef(false);
  const primaryLifecycleRef = useRef(0);
  type PrimaryTarget = {sessionId:string; historyRevision:string; generation:number};
  const [primaryTarget, setPrimaryTarget] = useState<PrimaryTarget|null>(null);
  const primaryTargetRef = useRef<PrimaryTarget|null>(null);
  const notePrimaryTarget = (target:PrimaryTarget|null) => {
    primaryTargetRef.current = target;
    setPrimaryTarget(target);
  };
  const publishPrimary = (pointer:PrimaryChatState) => {
    primaryChatRef.current = pointer;
    setPrimaryChat(pointer);
  };
  const refreshPrimaryChat = (): Promise<PrimaryChatState> => {
    if (primaryMutationRef.current) {
      // A read started before the write lands cannot reconcile it. Queue
      // one authoritative read after settlement; never queue another write.
      primaryRefreshPendingRef.current = true;
      return Promise.resolve(primaryChatRef.current);
    }
    if (primaryReadRef.current) return primaryReadRef.current;
    const lifecycle = primaryLifecycleRef.current;
    setPrimaryBusy(true);
    const task = fetchPrimaryChat().then(pointer => {
      if (primaryLifecycleRef.current === lifecycle && primaryReadRef.current === task) {
        publishPrimary(pointer);
      }
      return pointer;
    }).finally(() => {
      if (primaryLifecycleRef.current === lifecycle && primaryReadRef.current === task) {
        primaryReadRef.current = null;
        setPrimaryBusy(false);
      }
    });
    primaryReadRef.current = task;
    return task;
  };

  const securitySessionRef = useRef(selectedConversation);
  securitySessionRef.current = selectedConversation;
  const selectedConversationRef = useRef<string | null>(null);
  selectedConversationRef.current = selectedConversation;
  const [selectedModel, setSelectedModel] = useState<SelectedModel | null>(null);
  const [savingModel, setSavingModel] = useState(false);
  const [routeOptionsState, setRouteOptionsState] = useState<RouteOptionsState | null>(null);
  const [savingRouteOptions, setSavingRouteOptions] = useState(false);
  const routeOptionsRequestRef = useRef<symbol | null>(null);
  const modelRequestRef = useRef<symbol | null>(null);
  const workflowRequestRef = useRef<symbol | null>(null);
  const decisionRequestRef = useRef<symbol | null>(null);
  const cancelRequestRef = useRef<symbol | null>(null);
  const workflowVersionRef = useRef(0);
  const workflowEvidenceRef = useRef(new Map<WorkflowField, WorkflowEvidence>());
  const decisionIdentityRef = useRef<string | null>(null);
  const [planCancelling, setPlanCancelling] = useState(false);
  const initialStateAbortRef = useRef<AbortController | null>(null);
  const securityRequestRef = useRef<symbol | null>(null);
  const beginConversationChange = () => {
    // Single owner of session-change clearing: select, create, and both
    // delete-replacement branches go through here, so tool activity (and
    // the rest of transport state) from the previous conversation cannot
    // leak into the next one (Codex P2 on #367).
    transportRef.current?.clearConversationState();
    notePrimaryTarget(null);
    setSessionSecuritySummary(DEFAULT_SESSION_SECURITY_SUMMARY);
    securityRequestRef.current = null;
    modelRequestRef.current = null;
    workflowRequestRef.current = null;
    decisionRequestRef.current = null;
    cancelRequestRef.current = null;
    setDecisionBusy(false);
    setDecisionError(null);
    setPlanCancelling(false);
    initialStateAbortRef.current?.abort();
    workflowEvidenceRef.current.clear();
    setSessionMode('unknown');
    setActivePlan(null);
    setActiveTask(null);
    setComputerEvents([]);
    setAutoState(null);
    setPlanCancel(null);
    setModeTransitions(null);
    setModeBusy(false);
    setModeError(null);
    setSavingModel(false);
    setRouteOptionsState(null);
    setSavingRouteOptions(false);
    routeOptionsRequestRef.current = null;
    return reconcileGuardRef.current.begin();
  };
  const [pendingDecision, setPendingDecision] = useState<UiDecision | null>(null);
  const [decisionBusy, setDecisionBusy] = useState(false);
  const [decisionError, setDecisionError] = useState<string | null>(null);
  const applyDecision = (decision: UiDecision | null) => {
    decisionIdentityRef.current = decision?.id ?? null;
    setPendingDecision(decision);
  };
  const [sessionSecuritySummary, setSessionSecuritySummary] = useState<SessionSecuritySummary>(
    DEFAULT_SESSION_SECURITY_SUMMARY,
  );
  const [workspaceRoot, setWorkspaceRoot] = useState('');
  const [sessionMode, setSessionMode] = useState<SessionMode>('unknown');
  const [activePlan, setActivePlan] = useState<PlanEnvelope | null>(null);
  const [activeTask, setActiveTask] = useState<TaskExecutionState | null>(null);
  const [autoState, setAutoState] = useState<AutoState | null>(null);
  const [planCancel, setPlanCancel] = useState<PlanCancelFact | null>(null);
  const [modeTransitions, setModeTransitions] = useState<ModeTransitionsContract | null>(null);
  const [computerEvents, setComputerEvents] = useState<ComputerActivityEvent[]>([]);
  const [modeBusy, setModeBusy] = useState(false);
  const [modeError, setModeError] = useState<string | null>(null);
  const [lastModelApplied, setLastModelApplied] = useState(false);
  const [deletingSessionId, setDeletingSessionId] = useState<string | null>(null);

  const parseComputerEvents = (value: unknown): ComputerActivityEvent[] => {
    if (!Array.isArray(value)) {
      return [];
    }
    return value
      .filter((item): item is Record<string, unknown> => typeof item === 'object' && item !== null)
      .map((item) => ({
        kind: typeof item.kind === 'string' ? item.kind : 'unknown',
        call_id: typeof item.call_id === 'string' ? item.call_id : undefined,
        tool: typeof item.tool === 'string' ? item.tool : '',
        ts: typeof item.ts === 'number' ? item.ts : 0,
        ok: typeof item.ok === 'boolean' ? item.ok : undefined,
        path: typeof item.path === 'string' ? item.path : undefined,
        command: typeof item.command === 'string' ? item.command : undefined,
        error: typeof item.error === 'string' ? item.error : undefined,
        duration_ms: typeof item.duration_ms === 'number' ? item.duration_ms : undefined,
      }));
  };

  const observeWorkflow = (field: WorkflowField, value: unknown) => {
    const plan = field === 'activePlan' ? parsePlanEnvelope(value) : null;
    // An unknown revision carries only a placeholder: record no
    // revision fact, so no comparison can prove stale/fresh from it.
    workflowEvidenceRef.current.set(field, { version: workflowVersionRef.current,
      signature: JSON.stringify(value),
      ...(plan ? { planId: plan.plan_id,
        ...(plan.plan_revision_known === true ? { planRevision: plan.plan_revision } : {}) } : {}),
    });
  };
  // mode/activePlan/activeTask/autoState/planCancel/modeTransitions
  // are one server snapshot (mode_transitions are derived from the
  // rest): they apply as a group or not at all, never assembled
  // across revisions -- a completed plan beside the previous
  // revision's running task reads as active work. The decision is
  // restored independently beside the group.
  const workflowGroupFields: Array<keyof WorkflowSnapshot> = [
    'mode', 'activePlan', 'activeTask', 'autoState', 'planCancel', 'modeTransitions',
  ];
  // Provided group fields a fresher observation (applied after this
  // request started) already claimed with a different value.
  const workflowBlockers = (snapshot: Partial<WorkflowSnapshot>, version: number) =>
    workflowGroupFields.filter((field) => {
      if (!(field in snapshot) || snapshot[field] === undefined) return false;
      const evidence = workflowEvidenceRef.current.get(field);
      return !!evidence && evidence.version > version
        && evidence.signature !== JSON.stringify(snapshot[field]);
    });
  // A strictly newer plan revision proves this snapshot postdates
  // the fresher plan observation. It supersedes the fields that
  // observation claimed in the same batch (one evidence version),
  // so the new revision's task/transitions/facts land with the
  // plan. A field claimed in a later batch (auto progress after
  // the plan event) is not proven superseded by the revision.
  const supersedesBlockers = (
    snapshot: Partial<WorkflowSnapshot>,
    version: number,
    blockers: Array<keyof WorkflowSnapshot>,
  ) => {
    const plan = workflowEvidenceRef.current.get('activePlan');
    return !!snapshot.activePlan && snapshot.activePlan.plan_id !== ''
      && !!plan && plan.version > version
      && plan.planId === snapshot.activePlan.plan_id
      && plan.planRevision !== undefined
      && snapshot.activePlan.plan_revision_known === true
      && snapshot.activePlan.plan_revision > plan.planRevision
      && blockers.every(
        (field) => workflowEvidenceRef.current.get(field)?.version === plan.version,
      );
  };
  const canApplyWorkflow = (snapshot: Partial<WorkflowSnapshot & { decision: UiDecision | null }>, version: number) => {
    const decision = workflowEvidenceRef.current.get('decision');
    if ('decision' in snapshot && decision && decision.version > version
        && decision.signature !== JSON.stringify(snapshot.decision)) return false;
    const blockers = workflowBlockers(snapshot, version);
    return blockers.length === 0 || supersedesBlockers(snapshot, version, blockers);
  };

  // Snapshot loads (session load/create, runtime-init state, resync
  // state) race fresher observations the same way mutation
  // responses do. The group applies whole, or -- when only
  // autoState/planCancel were claimed by a fresher partial event
  // (auto.progress, a cancel settlement) -- beside that fresher
  // fact, with transitions held back when they were derived
  // without the fresh auto run. Any other blocker keeps the
  // current coherent group; the decision still restores beside it.
  // Applying records evidence, so the next overlapping snapshot is
  // read against this one instead of landing blindly after it.
  const applySnapshotWorkflowFields = (
    snapshot: Partial<WorkflowSnapshot> & { decision?: UiDecision | null },
    version: number,
  ) => {
    workflowVersionRef.current += 1;
    const blockers: Array<keyof WorkflowSnapshot> = workflowBlockers(snapshot, version);
    const factsOnly = blockers.every(
      (field) => field === 'autoState' || field === 'planCancel',
    );
    const superseded = supersedesBlockers(snapshot, version, blockers);
    // Superseded blockers apply with the group; only facts kept
    // beside a partial restore stay at their fresher value.
    const kept = (field: keyof WorkflowSnapshot) => factsOnly && !superseded
      && blockers.some((blocker) => blocker === field);
    if (blockers.length === 0 || factsOnly || superseded) {
      if (snapshot.mode !== undefined && !kept('mode')) {
        observeWorkflow('mode', snapshot.mode);
        setSessionMode(snapshot.mode);
      }
      if ('activePlan' in snapshot && !kept('activePlan')) {
        observeWorkflow('activePlan', snapshot.activePlan ?? null);
        setActivePlan(snapshot.activePlan ?? null);
      }
      if ('activeTask' in snapshot && !kept('activeTask')) {
        observeWorkflow('activeTask', snapshot.activeTask ?? null);
        setActiveTask(snapshot.activeTask ?? null);
      }
      if (snapshot.autoState !== undefined && !kept('autoState')) {
        observeWorkflow('autoState', snapshot.autoState);
        setAutoState(snapshot.autoState);
      }
      if (snapshot.planCancel !== undefined && !kept('planCancel')) {
        observeWorkflow('planCancel', snapshot.planCancel);
        setPlanCancel(snapshot.planCancel);
      }
      if (kept('autoState')) {
        // Transitions derived without the fresher auto run must not
        // open switches beside it; switches stay disabled until a
        // consistent snapshot or workflow event lands.
        observeWorkflow('modeTransitions', null);
        setModeTransitions(null);
      } else if ('modeTransitions' in snapshot && !kept('modeTransitions')) {
        observeWorkflow('modeTransitions', snapshot.modeTransitions ?? null);
        setModeTransitions(snapshot.modeTransitions ?? null);
      }
    }
    if ('decision' in snapshot) {
      const evidence = workflowEvidenceRef.current.get('decision');
      if (!evidence || evidence.version <= version
          || evidence.signature === JSON.stringify(snapshot.decision ?? null)) {
        observeWorkflow('decision', snapshot.decision ?? null);
        applyDecision(snapshot.decision ?? null);
        setDecisionError(null);
      }
    }
  };

  const captureWorkflowVersion = () => workflowVersionRef.current;

  // Resync state snapshot from the transport: same group-atomic
  // application as the controller's own loads, read against the
  // version captured when its GET started, so a workflow applied
  // during the GET (load, mutation, SSE) is never overwritten or
  // mixed with the snapshot's older revision.
  const applyWorkflowSnapshotPayload = (payload: unknown, version: number) => {
    const body = payload as {
      decision?: unknown;
      mode?: unknown;
      active_plan?: unknown;
      active_task?: unknown;
      auto_state?: unknown;
      mode_transitions?: unknown;
      plan_cancel?: unknown;
    };
    const snapshot: Partial<WorkflowSnapshot> & { decision?: UiDecision | null } = {};
    if (body.mode !== undefined) snapshot.mode = parseSessionMode(body.mode);
    if (body.active_plan !== undefined) snapshot.activePlan = parsePlanEnvelope(body.active_plan);
    if (body.active_task !== undefined) snapshot.activeTask = parseTaskExecution(body.active_task);
    if (body.auto_state !== undefined) snapshot.autoState = parseAutoState(body.auto_state);
    if (body.plan_cancel !== undefined) snapshot.planCancel = parsePlanCancel(body.plan_cancel);
    if (body.mode_transitions !== undefined) {
      snapshot.modeTransitions = parseModeTransitions(body.mode_transitions);
    }
    if (body.decision !== undefined) snapshot.decision = parseUiDecision(body.decision);
    if (Object.keys(snapshot).length > 0) initialStateAbortRef.current?.abort();
    applySnapshotWorkflowFields(snapshot, version);
  };

  const applyRuntimePayload = (payload: unknown) => {
    const body = payload as {
      decision?: unknown;
      selected_model?: unknown;
      route_options?: unknown;
      mode?: unknown;
      active_plan?: unknown;
      active_task?: unknown;
      auto_state?: unknown;
      mode_transitions?: unknown;
      computer_events?: unknown;
      computer_event_delta?: unknown;
      plan_cancel?: unknown;
    };
    if (body.mode !== undefined || body.active_plan !== undefined || body.active_task !== undefined
        || body.auto_state !== undefined || body.decision !== undefined || body.mode_transitions !== undefined
        || body.plan_cancel !== undefined) {
      initialStateAbortRef.current?.abort();
      workflowVersionRef.current += 1;
    }
    if (body.decision !== undefined) {
      observeWorkflow('decision', parseUiDecision(body.decision));
      applyDecision(parseUiDecision(body.decision));
      setDecisionError(null);
    }
    // Live payloads are ordered, so a lower revision of the same
    // plan is a stale replay or a late response: its workflow group
    // must not roll back beside fresher facts it omits. The
    // decision above is independent and still applies.
    const incomingPlan = body.active_plan !== undefined
      ? parsePlanEnvelope(body.active_plan) : null;
    const planEvidence = workflowEvidenceRef.current.get('activePlan');
    // Only a known incoming revision can prove the group stale; an
    // unknown revision is not revision 1 and proves neither stale
    // nor fresh, so the ordered live group still applies.
    const stalePlanGroup = !!incomingPlan && incomingPlan.plan_id !== ''
      && planEvidence?.planId === incomingPlan.plan_id
      && planEvidence.planRevision !== undefined
      && incomingPlan.plan_revision_known === true
      && incomingPlan.plan_revision < planEvidence.planRevision;
    const parsedModel = parseSelectedModel(body.selected_model);
    if (parsedModel) {
      setSelectedModel(parsedModel);
      saveLastModel(browserSubject, parsedModel);
    }
    if (body.route_options !== undefined) {
      const requested = parseRouteOptions(body.route_options);
      setRouteOptionsState((current) => (current
        ? { ...current, requested }
        : current));
      const sessionId = selectedConversationRef.current;
      if (sessionId) {
        void refreshRouteOptions(sessionId, reconcileGuardRef.current.snapshot());
      }
    }
    if (body.mode !== undefined && !stalePlanGroup) {
      observeWorkflow('mode', parseSessionMode(body.mode));
      setSessionMode(parseSessionMode(body.mode));
    }
    if (body.active_plan !== undefined && !stalePlanGroup) {
      observeWorkflow('activePlan', parsePlanEnvelope(body.active_plan));
      setActivePlan(parsePlanEnvelope(body.active_plan));
    }
    if (body.active_task !== undefined && !stalePlanGroup) {
      observeWorkflow('activeTask', parseTaskExecution(body.active_task));
      setActiveTask(parseTaskExecution(body.active_task));
    }
    if (body.auto_state !== undefined && !stalePlanGroup) {
      observeWorkflow('autoState', parseAutoState(body.auto_state));
      setAutoState(parseAutoState(body.auto_state));
    }
    if (body.mode_transitions !== undefined && !stalePlanGroup) {
      observeWorkflow('modeTransitions', parseModeTransitions(body.mode_transitions));
      setModeTransitions(parseModeTransitions(body.mode_transitions));
    }
    if (body.computer_events !== undefined) {
      setComputerEvents(parseComputerEvents(body.computer_events));
    }
    if (body.computer_event_delta !== undefined) {
      setComputerEvents((previous) => {
        const keyed = new Map(previous.map((event) => [JSON.stringify(event), event]));
        for (const event of parseComputerEvents(body.computer_event_delta)) {
          keyed.set(JSON.stringify(event), event);
        }
        return [...keyed.values()].slice(-200);
      });
    }
    if (body.plan_cancel !== undefined && !stalePlanGroup) {
      observeWorkflow('planCancel', parsePlanCancel(body.plan_cancel));
      setPlanCancel(parsePlanCancel(body.plan_cancel));
    }
  };

  const refreshSessionSecuritySummary = async (sessionId?: string | null): Promise<void> => {
    const activeSessionId = sessionId ?? selectedConversation;
    if (!activeSessionId) {
      setSessionSecuritySummary(DEFAULT_SESSION_SECURITY_SUMMARY);
      return;
    }
    if (activeSessionId !== securitySessionRef.current) return;
    const generation = reconcileGuardRef.current.snapshot();
    const request = Symbol();
    securityRequestRef.current = request;
    setSessionSecuritySummary(DEFAULT_SESSION_SECURITY_SUMMARY);
    try {
      const summary = await loadSessionSecuritySummary(activeSessionId, sessionHeader);
      if (reconcileGuardRef.current.isCurrent(generation) && securityRequestRef.current === request) setSessionSecuritySummary(summary);
    } finally {
      if (securityRequestRef.current === request) securityRequestRef.current = null;
    }
  };

  const refreshRouteOptions = async (
    sessionId: string,
    generation: number,
  ): Promise<void> => {
    const request = Symbol();
    routeOptionsRequestRef.current = request;
    try {
      const state = await loadRouteOptionsRemote(sessionId);
      if (routeOptionsRequestRef.current !== request
        || !reconcileGuardRef.current.isCurrent(generation)) return;
      if (state) setRouteOptionsState(state);
    } catch {
      // Requested options from the session payload stay visible;
      // capabilities remain honestly unknown until a later load.
    } finally {
      if (routeOptionsRequestRef.current === request) {
        routeOptionsRequestRef.current = null;
      }
    }
  };

  // The list does not expose pin metadata. For an automatic fallback,
  // check the exact owned ordinary session before selecting it unless
  // the server positively reported the legacy route is unsupported. The normal load still follows selection
  // so SSE's initial-snapshot boundary is opened and settled as before.
  const verifyOrdinaryFallback = async (sessionId: string, designated = false): Promise<void> => {
    const response = await fetch(`/ui/api/sessions/${encodeURIComponent(sessionId)}`, {
      headers: { [sessionHeader]: sessionId }, cache: 'no-store',
    });
    const body = await response.json() as { session?: { session_id?: unknown; connected_project?: unknown; history_revision?: unknown } };
    if (!response.ok || body?.session?.session_id !== sessionId || body.session.connected_project !== null
      || (designated && !readPrimaryRevision(body.session.history_revision))) {
      throw new Error(designated ? 'Primary chat changed or is unavailable. Reopen the ordinary chat.'
        : 'Select an ordinary chat or open a project explicitly.');
    }
  };

  const loadConversation = async (
    sessionId: string,
    generation: number,
    automatic = false,
    expectedPrimary?: KnownPrimaryChat,
    strictOrdinary = false,
  ): Promise<SelectedModel | null> => {
    const workflowVersion = workflowVersionRef.current;
    const generationCapture = transportRef.current?.captureGenerationSnapshot();
    const [sessionResponse, outputResponse, filesResponse] =
      await Promise.all([
        fetch(`/ui/api/sessions/${encodeURIComponent(sessionId)}`, {
          headers: {
            [sessionHeader]: sessionId,
          },
        }),
        fetch(`/ui/api/sessions/${encodeURIComponent(sessionId)}/output`, {
          headers: {
            [sessionHeader]: sessionId,
          },
        }),
        fetch(`/ui/api/sessions/${encodeURIComponent(sessionId)}/files`, {
          headers: {
            [sessionHeader]: sessionId,
          },
        }),
      ]);

    const [sessionPayload, outputPayload, filesPayload]: unknown[] =
      await Promise.all([
        sessionResponse.json(),
        outputResponse.json(),
        filesResponse.json(),
      ]);

    if (!sessionResponse.ok) {
      throw new Error(extractErrorMessage(sessionPayload, 'Failed to load chat session.'));
    }
    if (!outputResponse.ok) {
      throw new Error(extractErrorMessage(outputPayload, 'Failed to load canvas output.'));
    }
    if (!filesResponse.ok) {
      throw new Error(extractErrorMessage(filesPayload, 'Failed to load session files.'));
    }

    if (!reconcileGuardRef.current.isCurrent(generation)) return null;
    const session = (sessionPayload as { session?: { selected_model?: unknown } }).session;
    const observed = session as { session_id?: unknown; history_revision?: unknown; connected_project?: unknown } | undefined;
    const historyRevision = readPrimaryRevision(observed?.history_revision);
    const ordinary = observed?.session_id === sessionId && observed.connected_project === null;
    if (expectedPrimary && (!ordinary || !historyRevision)) {
      throw new Error('Primary chat changed or is unavailable. Reopen the ordinary chat.');
    }
    // Ordinary startup preserves existing fallback for an older server
    // without pin metadata, but never silently opens a known project.
    if (automatic && !expectedPrimary
      && (strictOrdinary ? !ordinary : observed?.connected_project != null)) {
      throw new Error('Select an ordinary chat or open a project explicitly.');
    }
    if (expectedPrimary) {
      if (primaryMutationRef.current) throw new Error('Primary chat changed or is unavailable. Reopen the ordinary chat.');
      if (primaryReadRef.current) await primaryReadRef.current;
      if (!reconcileGuardRef.current.isCurrent(generation)) return null;
      const confirmed = await refreshPrimaryChat();
      if (!reconcileGuardRef.current.isCurrent(generation)) return null;
      if (confirmed.kind !== 'known' || confirmed.sessionId !== expectedPrimary.sessionId
        || confirmed.revision !== expectedPrimary.revision) {
        throw new Error('Primary chat changed or is unavailable. Reopen the ordinary chat.');
      }
    }
    const securityRequest = Symbol();
    securityRequestRef.current = securityRequest;
    let securitySummary = DEFAULT_SESSION_SECURITY_SUMMARY;
    try {
      securitySummary = await loadSessionSecuritySummary(sessionId, sessionHeader);
    } catch {
      securitySummary = DEFAULT_SESSION_SECURITY_SUMMARY;
    }
    if (!reconcileGuardRef.current.isCurrent(generation)) {
      return null;
    }
    // A focus refresh or explicit designation may settle while the
    // ancillary security read is pending. Recheck the latest published
    // pointer synchronously at the point where the snapshot is applied.
    if (expectedPrimary) {
      const current = primaryChatRef.current;
      if (primaryMutationRef.current || current.kind !== 'known'
        || current.sessionId !== expectedPrimary.sessionId || current.revision !== expectedPrimary.revision) {
        throw new Error('Primary chat changed or is unavailable. Reopen the ordinary chat.');
      }
    }
    transportRef.current?.applyLoadedConversation({
      chatMessages: parseMessages((session as { messages?: unknown } | undefined)?.messages),
      outputContent: parseSessionOutput((outputPayload as { output?: unknown }).output).content,
      files: parseSessionFiles((filesPayload as { files?: unknown }).files),
      artifacts: parseSessionArtifacts((session as { artifacts?: unknown } | undefined)?.artifacts),
      generationFacts: {
        activeGeneration: (session as { active_generation?: unknown } | undefined)
          ?.active_generation,
        runStop: (session as { run_stop?: unknown } | undefined)?.run_stop,
        snapshotSeq: (session as { generation_snapshot_seq?: unknown } | undefined)
          ?.generation_snapshot_seq,
        snapshotEpoch:
          (session as { generation_snapshot_epoch?: unknown } | undefined)
            ?.generation_snapshot_epoch,
      },
      generationCapture,
    });
    if (securityRequestRef.current === securityRequest) setSessionSecuritySummary(securitySummary);
    setWorkspaceRoot(
      parseWorkspaceRoot((session as { workspace_root?: unknown } | undefined)?.workspace_root),
    );
    applySnapshotWorkflowFields({
      mode: parseSessionMode((session as { mode?: unknown } | undefined)?.mode),
      activePlan: parsePlanEnvelope((session as { active_plan?: unknown } | undefined)?.active_plan),
      activeTask: parseTaskExecution((session as { active_task?: unknown } | undefined)?.active_task),
      autoState: parseAutoState((session as { auto_state?: unknown } | undefined)?.auto_state),
      planCancel: parsePlanCancel((session as { plan_cancel?: unknown } | undefined)?.plan_cancel),
      modeTransitions: parseModeTransitions(
        (session as { mode_transitions?: unknown } | undefined)?.mode_transitions,
      ),
      decision: parseUiDecision((session as { decision?: unknown } | undefined)?.decision),
    }, workflowVersion);
    setComputerEvents(
      parseComputerEvents((session as { computer_events?: unknown } | undefined)?.computer_events),
    );
    const parsedSelectedModel = parseSelectedModel(session?.selected_model);
    setSelectedModel(parsedSelectedModel);
    const requested = parseRouteOptions(
      (session as { route_options?: unknown } | undefined)?.route_options,
    );
    setRouteOptionsState((current) => (current && current.requested === requested
      ? current
      : {
        provider: parsedSelectedModel?.provider ?? null,
        model: parsedSelectedModel?.model ?? null,
        requested,
        effective: { reasoning_effort: null, thinking: 'unknown', reasoning_summary: null },
        capabilities: {
          effort: 'unknown', thinking: 'unknown', summary: 'unknown',
          effort_default: null, summary_default: null,
        },
        discrepancies: [],
        matchesRequest: true,
        quota: 'unknown',
        fallbackEnabled: false,
        fallbackRoutes: [],
      }));
    notePrimaryTarget(ordinary && historyRevision
      ? {sessionId,historyRevision,generation} : null);
    void refreshRouteOptions(sessionId, generation);
    return parsedSelectedModel;
  };

  const createConversation = async (generation: number, activateOnSuccess = false): Promise<{
    generation: number;
    sessionId: string | null;
    selectedModel: SelectedModel | null;
  }> => {
    const workflowVersion = workflowVersionRef.current;
    const generationCapture = transportRef.current?.captureGenerationSnapshot();
    const response = await fetch('/ui/api/sessions', {
      method: 'POST',
    });
    const payload: unknown = await response.json();
    if (!response.ok) {
      throw new Error(extractErrorMessage(payload, 'Failed to create chat.'));
    }
    const headerSession = response.headers.get(sessionHeader);
    const payloadSession = extractSessionIdFromPayload(payload);
    const nextSession = (headerSession && headerSession.trim()) || payloadSession || null;
    const session = (payload as { session?: { messages?: unknown; selected_model?: unknown } }).session;
    if (!nextSession || !reconcileGuardRef.current.isCurrent(generation)) {
      return { generation, sessionId: nextSession, selectedModel: parseSelectedModel(session?.selected_model) };
    }
    const securityRequest = Symbol();
    securityRequestRef.current = securityRequest;
    let securitySummary = DEFAULT_SESSION_SECURITY_SUMMARY;
    if (nextSession) {
      try {
        securitySummary = await loadSessionSecuritySummary(nextSession, sessionHeader);
      } catch {
        securitySummary = DEFAULT_SESSION_SECURITY_SUMMARY;
      }
    }
    if (!nextSession || !reconcileGuardRef.current.isCurrent(generation)) {
      return {
        generation,
        sessionId: nextSession,
        selectedModel: parseSelectedModel(session?.selected_model),
      };
    }
    if (activateOnSuccess) {
      generation = beginConversationChange();
      securityRequestRef.current = securityRequest;
    }
    transportRef.current?.applyLoadedConversation({
      chatMessages: parseMessages(session?.messages),
      outputContent: parseSessionOutput((session as { output?: unknown } | undefined)?.output).content,
      files: parseSessionFiles((session as { files?: unknown } | undefined)?.files),
      artifacts: parseSessionArtifacts((session as { artifacts?: unknown } | undefined)?.artifacts),
      generationFacts: {
        activeGeneration: (session as { active_generation?: unknown } | undefined)
          ?.active_generation,
        runStop: (session as { run_stop?: unknown } | undefined)?.run_stop,
        snapshotSeq: (session as { generation_snapshot_seq?: unknown } | undefined)
          ?.generation_snapshot_seq,
        snapshotEpoch:
          (session as { generation_snapshot_epoch?: unknown } | undefined)
            ?.generation_snapshot_epoch,
      },
      generationCapture,
    });
    const sessionModel = parseSelectedModel(session?.selected_model);
    setWorkspaceRoot(
      parseWorkspaceRoot((session as { workspace_root?: unknown } | undefined)?.workspace_root),
    );
    applySnapshotWorkflowFields({
      mode: parseSessionMode((session as { mode?: unknown } | undefined)?.mode),
      activePlan: parsePlanEnvelope((session as { active_plan?: unknown } | undefined)?.active_plan),
      activeTask: parseTaskExecution((session as { active_task?: unknown } | undefined)?.active_task),
      autoState: parseAutoState((session as { auto_state?: unknown } | undefined)?.auto_state),
      planCancel: parsePlanCancel((session as { plan_cancel?: unknown } | undefined)?.plan_cancel),
      modeTransitions: parseModeTransitions(
        (session as { mode_transitions?: unknown } | undefined)?.mode_transitions,
      ),
      decision: parseUiDecision((session as { decision?: unknown } | undefined)?.decision),
    }, workflowVersion);
    setComputerEvents(
      parseComputerEvents((session as { computer_events?: unknown } | undefined)?.computer_events),
    );
    setSelectedModel(sessionModel);
    if (nextSession) void refreshRouteOptions(nextSession, generation);
    if (securityRequestRef.current === securityRequest) setSessionSecuritySummary(securitySummary);
    return { generation, sessionId: nextSession, selectedModel: sessionModel };
  };

  const applySessionModel = async (sessionId: string, generation: number, provider: string, model: string): Promise<boolean> => {
    if (!reconcileGuardRef.current.isCurrent(generation) || modelRequestRef.current !== null) {
      return false;
    }
    setSavingModel(true);
    const request = Symbol();
    modelRequestRef.current = request;
    const isCurrent = () => modelRequestRef.current === request
      && reconcileGuardRef.current.isCurrent(generation);
    try {
      const result = await setSessionModelRemote(sessionId, sessionHeader, provider, model);
      if (!isCurrent()) return false;
      setSelectedModel(result.model);
      if (result.route) setRouteOptionsState(result.route);
      else void refreshRouteOptions(sessionId, generation);
      saveLastModel(browserSubject, result.model);
      onStatusMessage(null);
      return true;
    } catch (error) {
      if (!isCurrent()) return false;
      const refusal = error as { selectedModel?: SelectedModel | null };
      if (refusal.selectedModel !== undefined) setSelectedModel(refusal.selectedModel);
      const message = error instanceof Error ? error.message : 'Failed to set model.';
      onStatusMessage(message);
      return false;
    } finally {
      if (isCurrent()) {
        modelRequestRef.current = null;
        setSavingModel(false);
      }
    }
  };

  useEffect(() => {
    let cancelled = false;
    const generation = beginConversationChange();

    const bootstrap = async () => {
      let recoveringPrimary = false;
      try {
        const modelsPromise = loadModels();
        const composerPromise = loadComposerSettings().catch(() => null);
        const primaryPromise = refreshPrimaryChat();
        const listedSessions = await loadSessions();
        const primary = await primaryPromise;
        if (cancelled || !reconcileGuardRef.current.isCurrent(generation)) return;

        const storedSession = loadLastSessionId(browserSubject);
        const storedExists =
          storedSession && listedSessions.some((session) => session.session_id === storedSession);
        const primaryId = primary.kind === 'known' ? primary.sessionId : null;
        const primaryExists = primaryId !== null
          && listedSessions.some((session) => session.session_id === primaryId);
        let nextSession = primaryId !== null
          ? (primaryExists ? primaryId : null)
          : storedExists ? storedSession : null;
        if (!primaryId && !nextSession && listedSessions.length > 0) {
          nextSession = listedSessions[0].session_id;
        }
        if (!primaryId && !nextSession) {
          const created = await createConversation(generation);
          nextSession = created.sessionId;
        }
        if (primaryId && !primaryExists) {
          onStatusMessage('Primary chat changed; refresh the chat list.');
        }

        if (!cancelled && reconcileGuardRef.current.isCurrent(generation)) {
          let selectedFromSession: SelectedModel | null = null;
          if (nextSession) {
            recoveringPrimary = primaryId !== null;
            if (primary.kind !== 'unsupported') {
              await verifyOrdinaryFallback(nextSession, recoveringPrimary);
              if (cancelled || !reconcileGuardRef.current.isCurrent(generation)) return;
            }
            // The server pointer itself proves an owned ordinary target at
            // this point; loadConversation rechecks pin and revision before
            // applying its snapshot. Preserve the existing SSE load order.
            setSelectedConversation(nextSession);
            selectedFromSession = await loadConversation(nextSession, generation, true,
              primary.kind === 'known' && primaryId !== null ? primary : undefined,
              primary.kind !== 'unsupported');
            if (cancelled || !reconcileGuardRef.current.isCurrent(generation)) return;
            setSelectedConversation(nextSession);
            saveLastSessionId(browserSubject, nextSession);
          }
          const models = await modelsPromise;
          await composerPromise;
          if (cancelled || !reconcileGuardRef.current.isCurrent(generation)) {
            return;
          }
          if (nextSession && !primaryId && !selectedFromSession && !lastModelApplied) {
            const lastModel = loadLastModel(browserSubject);
            if (lastModel && isModelAvailable(lastModel, models)) {
              const applied = await applySessionModel(
                nextSession, generation, lastModel.provider, lastModel.model,
              );
              if (!applied || !reconcileGuardRef.current.isCurrent(generation)) return;
              setLastModelApplied(true);
            }
          }
          if (!primaryId || primaryExists) onStatusMessage(null);
        }
      } catch (error) {
        if (!cancelled && reconcileGuardRef.current.isCurrent(generation)) {
          const message = error instanceof Error ? error.message : 'Failed to initialize chat.';
          if (recoveringPrimary || message === 'Select an ordinary chat or open a project explicitly.'
            || message === 'Primary chat changed or is unavailable. Reopen the ordinary chat.') {
            setSelectedConversation(null);
            setSelectedModel(null);
            transportRef.current?.abandonInitialLoad();
          }
          onStatusMessage(message);
        }
      }
    };

    void bootstrap();
    const refreshOnFocus = () => { void refreshPrimaryChat(); };
    window.addEventListener('focus', refreshOnFocus);

    return () => {
      cancelled = true;
      primaryLifecycleRef.current++;
      primaryReadRef.current = null;
      primaryMutationRef.current = false;
      primaryRefreshPendingRef.current = false;
      window.removeEventListener('focus', refreshOnFocus);
    };
  }, []);

  useEffect(() => {
    if (!selectedConversation) {
      setSessionSecuritySummary(DEFAULT_SESSION_SECURITY_SUMMARY);
      setWorkspaceRoot('');
      setModeTransitions(null);
    }
  }, [selectedConversation]);

  const handleSelectConversation = async (sessionId: string) => {
    if (!sessionId || (sessionId === selectedConversation
      && (primaryChatRef.current.kind !== 'known' || primaryTargetRef.current !== null))) return;
    const pointer = primaryChatRef.current;
    const expected = pointer.kind === 'known' && pointer.sessionId === sessionId ? pointer : undefined;
    const generation = beginConversationChange();
    if (expected) { setSelectedConversation(null); setSelectedModel(null); }
    else setSelectedConversation(sessionId);
    applyDecision(null);
    setDecisionError(null);
    try {
      if (expected) {
        await verifyOrdinaryFallback(sessionId, true);
        if (!reconcileGuardRef.current.isCurrent(generation)) return;
        setSelectedConversation(sessionId);
      }
      await loadConversation(sessionId, generation, false, expected);
      if (!reconcileGuardRef.current.isCurrent(generation)) return;
      setSelectedConversation(sessionId);
      saveLastSessionId(browserSubject, sessionId);
      onStatusMessage(null);
      void _reconcileWorkspaceRoot(sessionId, generation);
    } catch (error) {
      if (!reconcileGuardRef.current.isCurrent(generation)) {
        return;
      }
      transportRef.current?.abandonInitialLoad();
      if (expected) { setSelectedConversation(null); setSelectedModel(null); }
      const message = error instanceof Error ? error.message : 'Failed to load selected chat.';
      onStatusMessage(message);
    }
  };

  const handleSetPrimaryChat = async (sessionId:string|null, observedPointer:KnownPrimaryChat):Promise<void> => {
    const pointer = primaryChatRef.current;
    if (pointer.kind !== 'known' || primaryMutationRef.current || primaryReadRef.current) return;
    if (observedPointer.sessionId !== pointer.sessionId || observedPointer.revision !== pointer.revision) {
      onStatusMessage('Primary chat changed. Reopen the chat and choose again.');
      void refreshPrimaryChat();
      return;
    }
    const target = primaryTarget; // the snapshot actually rendered when clicked
    if (sessionId !== null && (!target || target !== primaryTargetRef.current
      || target.sessionId !== sessionId || selectedConversationRef.current !== sessionId
      || !reconcileGuardRef.current.isCurrent(target.generation))) {
      onStatusMessage('Reopen the selected chat before choosing it as primary.');
      return;
    }
    if (sessionId === pointer.sessionId) return;
    const lifecycle = primaryLifecycleRef.current;
    primaryMutationRef.current = true;
    setPrimaryBusy(true);
    const result = await updatePrimaryChat(
      sessionId, pointer.revision, sessionId === null ? null : target!.historyRevision,
    );
    if (primaryLifecycleRef.current !== lifecycle) return;
    primaryMutationRef.current = false;
    const refreshQueued = primaryRefreshPendingRef.current;
    primaryRefreshPendingRef.current = false;
    setPrimaryBusy(false);
    if (result.kind === 'confirmed') {
      if (refreshQueued) await refreshPrimaryChat();
      else publishPrimary(result.pointer);
      if (primaryLifecycleRef.current === lifecycle) onStatusMessage(null);
      return;
    }
    if (sessionId !== null && primaryTargetRef.current === target) notePrimaryTarget(null);
    await refreshPrimaryChat();
    if (primaryLifecycleRef.current !== lifecycle) return;
    onStatusMessage(result.kind === 'conflict'
      ? 'Primary chat changed. Reopen the chat and choose again.'
      : 'Primary chat update not confirmed. Check the selection before trying again.');
  };

  const _reconcileWorkspaceRoot = async (
    sessionId: string,
    generation: number,
  ): Promise<void> => {
    try {
      const rootResponse = await fetch('/ui/api/workspace/root', {
        headers: { [sessionHeader]: sessionId },
      });
      if (!reconcileGuardRef.current.isCurrent(generation)) {
        return;
      }
      if (rootResponse.ok) {
        const rootPayload: unknown = await rootResponse.json();
        if (!reconcileGuardRef.current.isCurrent(generation)) {
          return;
        }
        const rootPath = parseWorkspaceRoot(
          (rootPayload as { root_path?: unknown }).root_path,
        );
        if (rootPath) {
          setWorkspaceRoot(rootPath);
        }
      }
    } catch {
      // non-critical reconciliation; root already set from session load
    }
  };

  const handleCreateConversation = async () => {
    let generation = reconcileGuardRef.current.snapshot();
    try {
      const created = await createConversation(generation, true);
      generation = created.generation;
      if (!reconcileGuardRef.current.isCurrent(generation)) {
        return;
      }
      const nextSession = created.sessionId;
      if (!nextSession) {
        onStatusMessage('Failed to create chat.');
        return;
      }
      setSelectedConversation(nextSession);
      applyDecision(null);
      setDecisionError(null);
      await loadConversation(nextSession, generation);
      if (!reconcileGuardRef.current.isCurrent(generation)) {
        return;
      }
      saveLastSessionId(browserSubject, nextSession);
      void _reconcileWorkspaceRoot(nextSession, generation);
      await loadSessions();
      if (!reconcileGuardRef.current.isCurrent(generation)) {
        return;
      }
      if (!created.selectedModel && providerModels.length > 0) {
        const lastModel = loadLastModel(browserSubject);
        if (lastModel && isModelAvailable(lastModel, providerModels)) {
          const applied = await applySessionModel(
            nextSession, generation, lastModel.provider, lastModel.model,
          );
          if (!applied || !reconcileGuardRef.current.isCurrent(generation)) return;
          setLastModelApplied(true);
        }
      }
      onStatusMessage(null);
    } catch (error) {
      if (!reconcileGuardRef.current.isCurrent(generation)) {
        return;
      }
      transportRef.current?.abandonInitialLoad();
      const message = error instanceof Error ? error.message : 'Failed to create chat.';
      onStatusMessage(message);
    }
  };

  const handleDeleteConversation = async (sessionId: string) => {
    if (!sessionId || deletingSessionId === sessionId) {
      return;
    }
    setDeletingSessionId(sessionId);
    let replacementLoadGeneration: number | null = null;
    try {
      const response = await fetch(`/ui/api/sessions/${encodeURIComponent(sessionId)}`, {
        method: 'DELETE',
      });
      const payload: unknown = await response.json();
      if (!response.ok) {
        throw new Error(extractErrorMessage(payload, 'Failed to delete chat.'));
      }

      const wasPrimary = primaryChatRef.current.kind === 'known' && primaryChatRef.current.sessionId === sessionId;
      const designationInFlight = primaryMutationRef.current;
      const updatedSessions = await loadSessions();
      const primary = await refreshPrimaryChat();

      if (selectedConversationRef.current === sessionId) {
        // A still-valid designation is the preferred replacement, not a
        // new implicit designation. A missing designated id is not recreated.
        const primaryId = primary.kind === 'known' && primary.sessionId !== sessionId ? primary.sessionId : null;
        const designated = primaryId !== null && updatedSessions.some(item => item.session_id === primaryId);
        if (primaryId && !designated) {
          beginConversationChange();
          setSelectedConversation(null);
          setSelectedModel(null);
          saveLastSessionId(browserSubject, null);
          onStatusMessage('Primary chat changed; refresh the chat list.');
          return;
        }
        if (updatedSessions.length > 0) {
          const nextSession = designated ? primaryId! : updatedSessions[0].session_id;
          const generation = beginConversationChange();
          replacementLoadGeneration = generation;
          setSelectedConversation(null);
          setSelectedModel(null);
          if (primary.kind !== 'unsupported') {
            await verifyOrdinaryFallback(nextSession, designated);
            if (!reconcileGuardRef.current.isCurrent(generation)) return;
          }
          setSelectedConversation(nextSession);
          await loadConversation(nextSession, generation, true,
            designated && primary.kind === 'known' ? primary : undefined,
            primary.kind !== 'unsupported');
          if (!reconcileGuardRef.current.isCurrent(generation)) return;
          setSelectedConversation(nextSession);
          saveLastSessionId(browserSubject, nextSession);
        } else if (wasPrimary || designationInFlight) {
          beginConversationChange();
          setSelectedConversation(null);
          setSelectedModel(null);
          saveLastSessionId(browserSubject, null);
        } else {
          const generation = beginConversationChange();
          const created = await createConversation(generation);
          if (!reconcileGuardRef.current.isCurrent(generation)) {
            return;
          }
          if (created.sessionId) {
            replacementLoadGeneration = generation;
            setSelectedConversation(created.sessionId);
            await loadConversation(created.sessionId, generation);
            if (!reconcileGuardRef.current.isCurrent(generation)) {
              return;
            }
            await loadSessions();
            saveLastSessionId(browserSubject, created.sessionId);
          } else {
            setSelectedConversation(null);
            setSelectedModel(null);
            saveLastSessionId(browserSubject, null);
          }
        }
      }

      onStatusMessage(null);
    } catch (error) {
      if (shouldAbandonInitialLoadOnError(
        replacementLoadGeneration,
        reconcileGuardRef.current,
      )) {
        transportRef.current?.abandonInitialLoad();
        setSelectedConversation(null);
        setSelectedModel(null);
      }
      const message = error instanceof Error ? error.message : 'Failed to delete chat.';
      onStatusMessage(message);
    } finally {
      setDeletingSessionId(null);
    }
  };

  const handleSetModel = async (provider: string, model: string): Promise<boolean> => {
    if (!selectedConversation || savingModel) return false;
    return applySessionModel(selectedConversation, reconcileGuardRef.current.snapshot(), provider, model);
  };

  const handleSetRouteOptions = async (options: RouteOptions | null): Promise<boolean> => {
    if (!selectedConversation || !selectedModel || savingModel || savingRouteOptions) {
      return false;
    }
    const sessionId = selectedConversation;
    const generation = reconcileGuardRef.current.snapshot();
    const request = Symbol();
    routeOptionsRequestRef.current = request;
    setSavingRouteOptions(true);
    const isCurrent = () => routeOptionsRequestRef.current === request
      && reconcileGuardRef.current.isCurrent(generation);
    try {
      const result = await setSessionModelRemote(
        sessionId, sessionHeader, selectedModel.provider, selectedModel.model, options,
      );
      if (!isCurrent()) return false;
      setSelectedModel(result.model);
      if (result.route) setRouteOptionsState(result.route);
      else await refreshRouteOptions(sessionId, generation);
      onStatusMessage(null);
      return true;
    } catch (error) {
      if (!isCurrent()) return false;
      const refusal = error as { selectedModel?: SelectedModel | null };
      if (refusal.selectedModel !== undefined) setSelectedModel(refusal.selectedModel);
      onStatusMessage(error instanceof Error ? error.message : 'Failed to set route options.');
      return false;
    } finally {
      if (isCurrent()) {
        routeOptionsRequestRef.current = null;
        setSavingRouteOptions(false);
      }
    }
  };

  const applyWorkflowSnapshot = (snapshot: WorkflowSnapshot) => {
    workflowVersionRef.current += 1;
    observeWorkflow('mode', snapshot.mode);
    setSessionMode(snapshot.mode);
    if (snapshot.workspaceRoot) setWorkspaceRoot(snapshot.workspaceRoot);
    observeWorkflow('activePlan', snapshot.activePlan);
    setActivePlan(snapshot.activePlan);
    observeWorkflow('activeTask', snapshot.activeTask);
    setActiveTask(snapshot.activeTask);
    if (snapshot.autoState !== undefined) {
      observeWorkflow('autoState', snapshot.autoState);
      setAutoState(snapshot.autoState);
    }
    if (snapshot.planCancel !== undefined) {
      observeWorkflow('planCancel', snapshot.planCancel);
      setPlanCancel(snapshot.planCancel);
    }
    observeWorkflow('modeTransitions', snapshot.modeTransitions);
    setModeTransitions(snapshot.modeTransitions);
  };

  const runWorkflowRequest = async (
    request: (sessionId: string) => Promise<WorkflowSnapshot & { decision?: UiDecision | null }>,
    fallbackError: string,
    cancellation = false,
  ): Promise<void> => {
    if (!selectedConversation || cancelRequestRef.current
        || (!cancellation && (workflowRequestRef.current || decisionRequestRef.current))) return;
    const generation = reconcileGuardRef.current.snapshot();
    const generationCapture = transportRef.current?.captureGenerationSnapshot();
    initialStateAbortRef.current?.abort();
    const token = Symbol('workflow-request');
    const version = workflowVersionRef.current;
    if (cancellation) {
      cancelRequestRef.current = token;
      decisionRequestRef.current = null;
      setDecisionBusy(false);
      setDecisionError(null);
      setPlanCancelling(true);
    }
    workflowRequestRef.current = token;
    const current = () => workflowRequestRef.current === token
      && reconcileGuardRef.current.isCurrent(generation);
    setModeBusy(true);
    setModeError(null);
    try {
      const updated = await request(selectedConversation);
      if (!current()) return;
      if (canApplyWorkflow(updated, version)) {
        applyWorkflowSnapshot(updated);
        if (generationCapture) {
          transportRef.current?.applyGenerationSnapshot(
            {
              activeGeneration: updated.activeGeneration,
              runStop: updated.runStop,
              snapshotSeq: updated.generationSnapshotSeq,
              snapshotEpoch: updated.generationSnapshotEpoch,
            },
            generationCapture,
          );
        }
        if (updated.planCancelMismatch) {
          // The shown plan was already replaced and nothing was
          // stopped; the applied group is the current plan, so a
          // repeat cancel names it. The plan_cancel fact in that
          // group is the server's own -- no warning is invented.
          onStatusMessage('План на экране уже не актуален; ничего не остановлено.');
        }
        if ('decision' in updated) {
          observeWorkflow('decision', updated.decision ?? null);
          applyDecision(updated.decision ?? null);
        }
      }
    } catch (error) {
      if (!current()) return;
      const message = error instanceof Error ? error.message : fallbackError;
      setModeError(message);
      onStatusMessage(message);
    } finally {
      if (current()) {
        workflowRequestRef.current = null;
        if (cancelRequestRef.current === token) {
          cancelRequestRef.current = null;
          setPlanCancelling(false);
        }
        setModeBusy(false);
      }
    }
  };

  const handleChangeMode = (mode: KnownSessionMode): Promise<void> => runWorkflowRequest(
    (sessionId) => setSessionModeRemote(sessionId, sessionHeader, mode), 'Failed to change mode.',
  );
  const handlePlanDraft = (goal: string): Promise<void> => runWorkflowRequest(
    (sessionId) => draftPlanRemote(sessionId, sessionHeader, goal), 'Failed to draft plan.',
  );
  const handlePlanApprove = (plan: PlanEnvelope): Promise<void> => runWorkflowRequest(
    (sessionId) => approvePlanRemote(sessionId, sessionHeader, plan), 'Failed to approve plan.',
  );
  const handlePlanExecute = (plan: PlanEnvelope): Promise<void> => runWorkflowRequest(
    (sessionId) => executePlanRemote(sessionId, sessionHeader, plan), 'Failed to execute plan.',
  );
  const handlePlanCancel = (): Promise<void> => {
    // Capture the shown plan/task at click time: the binding must
    // name what the user saw, not whatever a later render shows.
    const expectedPlanId = activePlan?.plan_id.trim() ? activePlan.plan_id : null;
    const expectedTaskId = activeTask?.task_id.trim() ? activeTask.task_id : null;
    return runWorkflowRequest(
      (sessionId) => cancelPlanRemote(
        sessionId, sessionHeader, expectedPlanId, expectedTaskId,
      ),
      'Failed to cancel plan.',
      true,
    );
  };

  const handleDecisionRespond = async (
    choice: DecisionRespondChoice,
    editedPayload?: Record<string, unknown> | null,
    onResume?: (resume: unknown) => void,
    onRejected?: () => void,
  ) => {
    if (!selectedConversation || !pendingDecision || pendingDecision.status === 'unknown'
        || pendingDecision.unreadable === true
        || decisionRequestRef.current || workflowRequestRef.current) {
      return;
    }
    const generation = reconcileGuardRef.current.snapshot();
    const generationCapture = transportRef.current?.captureGenerationSnapshot();
    const decisionId = pendingDecision.id;
    const token = Symbol('decision-request');
    const version = workflowVersionRef.current;
    decisionRequestRef.current = token;
    initialStateAbortRef.current?.abort();
    const current = () => decisionRequestRef.current === token
      && reconcileGuardRef.current.isCurrent(generation);
    setDecisionBusy(true);
    setDecisionError(null);
    try {
      const response = await fetch('/ui/api/decision/respond', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          [sessionHeader]: selectedConversation,
        },
        body: JSON.stringify({
          session_id: selectedConversation,
          decision_id: pendingDecision.id,
          choice,
          edited_action: choice === 'edit_and_approve' || choice === 'edit_and_confirm' ? (editedPayload ?? {}) : null,
          edited_plan: choice === 'edit_plan' ? (editedPayload ?? {}) : null,
        }),
      });
      const payload: unknown = await response.json();
      if (!current()) return;
      if (!response.ok) {
        throw new Error(extractErrorMessage(payload, 'Failed to resolve decision.'));
      }
      const sameDecision = decisionIdentityRef.current === decisionId;
      const body = payload as Record<string, unknown>;
      const snapshot: Partial<WorkflowSnapshot & { decision: UiDecision | null }> = {};
      if ('mode' in body) snapshot.mode = parseSessionMode(body.mode);
      if ('active_plan' in body) snapshot.activePlan = parsePlanEnvelope(body.active_plan);
      if ('active_task' in body) snapshot.activeTask = parseTaskExecution(body.active_task);
      if ('auto_state' in body) snapshot.autoState = parseAutoState(body.auto_state);
      if ('mode_transitions' in body) snapshot.modeTransitions = parseModeTransitions(body.mode_transitions);
      if ('plan_cancel' in body) snapshot.planCancel = parsePlanCancel(body.plan_cancel);
      if ('decision' in body) snapshot.decision = parseUiDecision(body.decision);
      // Результат действия принадлежит текущему запросу; SSE может опережать только его workflow.
      transportRef.current?.applySessionPayload(payload, { applyDisplay: false, applyRuntime: false });
      if (canApplyWorkflow(snapshot, version)) {
        applyRuntimePayload(payload);
        if (generationCapture) {
          const facts = parseProvidedGenerationFacts(payload);
          transportRef.current?.applyGenerationSnapshot(
            {
              activeGeneration: facts.activeGeneration,
              runStop: facts.runStop,
              snapshotSeq: facts.generationSnapshotSeq,
              snapshotEpoch: facts.generationSnapshotEpoch,
            },
            generationCapture,
          );
        }
      }
      const resumedWorkspaceRoot = parseDecisionResumeWorkspaceRoot(
        (payload as { resume?: unknown }).resume,
      );
      if (resumedWorkspaceRoot) setWorkspaceRoot(resumedWorkspaceRoot);
      const resume = (payload as { resume?: unknown }).resume;
      const terminalResult = resume && typeof resume === 'object'
        && (resume as Record<string, unknown>).source_endpoint === 'workspace.tool'
        && ['desktop_shell', 'workspace_terminal_run'].includes(String((resume as Record<string, unknown>).tool_name));
      // SSE may settle the same decision before the HTTP response arrives.
      // The request is still in the captured conversation generation; deliver
      // its actual terminal result without applying stale workflow state.
      if (sameDecision || terminalResult) {
        if (choice === 'reject' && sameDecision) onRejected?.();
        onResume?.(resume);
      }
      await loadSessions();
    } catch (error) {
      if (!current()) return;
      if (decisionIdentityRef.current !== decisionId) return;
      const message = error instanceof Error ? error.message : 'Failed to resolve decision.';
      setDecisionError(message);
    } finally {
      if (current()) {
        decisionRequestRef.current = null;
        setDecisionBusy(false);
      }
    }
  };

  useEffect(() => {
    if (!selectedConversation) {
      return;
    }
    let cancelled = false;
    const controller = new AbortController();
    initialStateAbortRef.current = controller;
    const refreshWorkflowSnapshot = async () => {
      if (resyncFetchInFlightRef.current) {
        return;
      }
      resyncFetchInFlightRef.current = true;
      const workflowVersion = workflowVersionRef.current;
      const generationCapture = transportRef.current?.captureGenerationSnapshot();
      try {
        const stateResponse = await fetch('/ui/api/state', {
          signal: controller.signal,
          headers: {
            [sessionHeader]: selectedConversation,
          },
        });
        const statePayload: unknown = await stateResponse.json();
        if (!stateResponse.ok || cancelled || controller.signal.aborted) {
          return;
        }
        const snapshot = statePayload as {
          mode?: unknown;
          active_plan?: unknown;
          active_task?: unknown;
          auto_state?: unknown;
          mode_transitions?: unknown;
          pending_decision?: unknown;
          plan_cancel?: unknown;
          active_generation?: unknown;
          run_stop?: unknown;
          generation_snapshot_seq?: unknown;
          generation_snapshot_epoch?: unknown;
        };
        // Initial/select frame: the state snapshot's generation
        // pair applies here too, under the transport freshness
        // capture, whichever of session load / state lands first.
        if (generationCapture) {
          transportRef.current?.applyGenerationSnapshot(
            {
              activeGeneration: snapshot.active_generation,
              runStop: snapshot.run_stop,
              snapshotSeq: snapshot.generation_snapshot_seq,
              snapshotEpoch: snapshot.generation_snapshot_epoch,
            },
            generationCapture,
          );
        }
        // Per-field freshness on top of the abort above: a field a
        // fresher workflow/decision/load observation already
        // claimed keeps that value; the rest still restores.
        // Absent plan_cancel claims nothing; absent transitions
        // clear to null, never the previous session's contract
        // next to this session's mode.
        applySnapshotWorkflowFields({
          mode: parseSessionMode(snapshot.mode),
          activePlan: parsePlanEnvelope(snapshot.active_plan),
          activeTask: parseTaskExecution(snapshot.active_task),
          autoState: parseAutoState(snapshot.auto_state),
          ...(snapshot.plan_cancel !== undefined
            ? { planCancel: parsePlanCancel(snapshot.plan_cancel) }
            : {}),
          modeTransitions: parseModeTransitions(snapshot.mode_transitions),
          decision: parseUiDecision(snapshot.pending_decision),
        }, workflowVersion);
      } catch {
        // Keep live session state; next event or manual action will recover.
      } finally {
        if (initialStateAbortRef.current === controller) resyncFetchInFlightRef.current = false;
      }
    };
    void refreshWorkflowSnapshot();
    return () => {
      cancelled = true;
      controller.abort();
      if (initialStateAbortRef.current === controller) resyncFetchInFlightRef.current = false;
    };
  }, [selectedConversation]);

  useEffect(() => {
    if (!selectedConversation || !activePlan || !['completed', 'failed', 'cancelled'].includes(activePlan.status)) return;
    const controller = new AbortController();
    const generation = reconcileGuardRef.current.snapshot();
    const version = workflowVersionRef.current;
    const planId = activePlan.plan_id;
    const planRevision = activePlan.plan_revision;
    const planRevisionKnown = activePlan.plan_revision_known === true;
    void (async () => {
      try {
        const response = await fetch(`/ui/api/sessions/${encodeURIComponent(selectedConversation)}`, {
          signal: controller.signal, headers: { [sessionHeader]: selectedConversation },
        });
        const payload: unknown = await response.json();
        if (!response.ok || controller.signal.aborted || !reconcileGuardRef.current.isCurrent(generation)) return;
        const session = (payload as { session?: { active_plan?: unknown; mode_transitions?: unknown } }).session;
        const plan = parsePlanEnvelope(session?.active_plan);
        const transitions = parseModeTransitions(session?.mode_transitions);
        const planEvidence = workflowEvidenceRef.current.get('activePlan');
        const planMoved = !!planEvidence && planEvidence.version > version
          && (planEvidence.planId !== planId || planEvidence.planRevision !== planRevision);
        // Placeholder equality proves nothing: refresh only when
        // both revisions are known and equal.
        if (plan?.plan_id === planId && planRevisionKnown
            && plan.plan_revision_known === true
            && plan.plan_revision === planRevision
            && !planMoved
            && canApplyWorkflow({ modeTransitions: transitions }, version)) {
          workflowVersionRef.current += 1;
          observeWorkflow('modeTransitions', transitions);
          setModeTransitions(transitions);
        }
      } catch {
        // The terminal state stays visible; a later session load refreshes transition permissions.
      }
    })();
    return () => controller.abort();
  }, [selectedConversation, sessionMode, activePlan?.plan_id, activePlan?.plan_revision, activePlan?.plan_revision_known, activePlan?.status, activeTask, autoState]);

  useEffect(() => {
    return () => {
      reconcileGuardRef.current.invalidate();
    };
  }, []);

  return {
    selectedConversation,
    primaryChat,
    primaryBusy,
    primaryCanDesignate: primaryChat.kind === 'known' && !primaryBusy
      && primaryTarget !== null && primaryTarget.sessionId === selectedConversation,
    refreshPrimaryChat,
    handleSetPrimaryChat,
    selectedModel,
    savingModel,
    routeOptionsState,
    savingRouteOptions,
    sessionMode,
    activePlan,
    activeTask,
    autoState,
    planCancel,
    modeTransitions,
    pendingDecision,
    decisionBusy,
    decisionError,
    sessionSecuritySummary,
    workspaceRoot,
    computerEvents,
    modeBusy,
    planCancelling,
    modeError,
    handleSelectConversation,
    handleCreateConversation,
    handleDeleteConversation,
    handleSetModel,
    handleSetRouteOptions,
    handleChangeMode,
    handlePlanDraft,
    handlePlanApprove,
    handlePlanExecute,
    handlePlanCancel,
    handleDecisionRespond,
    applyWorkspaceRoot: (nextWorkspaceRoot: string) => {
      setWorkspaceRoot(parseWorkspaceRoot(nextWorkspaceRoot));
    },
    refreshSessionSecuritySummary,
    applyRuntimePayload,
    captureWorkflowVersion,
    applyWorkflowSnapshotPayload,
  };
}
