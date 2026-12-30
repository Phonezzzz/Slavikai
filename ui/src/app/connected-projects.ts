import { classifyHostStop, extractErrorMessage } from './session-payload';
import type { UiDecision } from './types';

export type ConnectedProjectCard = {
  project_id: string;
  machine_id: string;
  binding_id: string;
  environment: string;
  state: 'online' | 'offline' | 'unknown';
  capabilities: string[];
};
export type ConnectedCatalog = { configured: boolean; connected_only: boolean; projects: readonly ConnectedProjectCard[] };
export type ConnectedPin = { kind: 'pinned'; project_id: string; binding_id: string } | { kind: 'unbound' | 'unknown' };
const record = (value: unknown): Record<string, unknown> | null =>
  value !== null && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : null;
const nonempty = (value: unknown): value is string => typeof value === 'string' && value.trim().length > 0;
const digest = (value: unknown): value is string => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
export const parseConnectedPin = (value: unknown): ConnectedPin => {
  if (value === undefined || value === null) return { kind: 'unbound' };
  const pin = record(value);
  return pin && nonempty(pin.project_id) && digest(pin.binding_id)
    ? { kind: 'pinned', project_id: pin.project_id, binding_id: pin.binding_id }
    : { kind: 'unknown' };
};
export const resolveConnectedBinding = (catalog: ConnectedCatalog | null, pin: ConnectedPin): ConnectedProjectCard | null =>
  pin.kind === 'pinned' && catalog?.configured
    ? catalog.projects.find((item) => item.project_id === pin.project_id && item.binding_id === pin.binding_id) ?? null
    : null;

export async function loadConnectedProjects(): Promise<ConnectedCatalog> {
  const response = await fetch('/ui/api/connected/projects');
  if (response.status === 404) return { configured: false, connected_only: false, projects: [] };
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) throw new Error(extractErrorMessage(payload, 'Connected projects unavailable.'));
  const body = record(payload);
  if (!body || typeof body.configured !== 'boolean' || !Array.isArray(body.projects)
    || (body.connected_only !== undefined && typeof body.connected_only !== 'boolean')) {
    throw new Error('Connected project status is unreadable.');
  }
  const projects: ConnectedProjectCard[] = [];
  for (const raw of body.projects) {
    const item = record(raw);
    if (!item || !nonempty(item.project_id) || !nonempty(item.machine_id) || !digest(item.binding_id)
      || !nonempty(item.environment) || !Array.isArray(item.capabilities)
      || !item.capabilities.every(nonempty) || projects.some((project) => project.project_id === item.project_id)) {
      throw new Error('Connected project status is unreadable.');
    }
    projects.push({ project_id: item.project_id, machine_id: item.machine_id, binding_id: item.binding_id,
      environment: item.environment, state: item.state === 'online' || item.state === 'offline' ? item.state : 'unknown',
      capabilities: item.capabilities });
  }
  if (!body.configured && projects.length) throw new Error('Connected project status is unreadable.');
  // Earlier connected server builds omitted connected_only; configured was sufficient for those.
  return { configured: body.configured, connected_only: body.configured || body.connected_only === true, projects };
}

export async function createConnectedSession(project: ConnectedProjectCard): Promise<{session: Record<string, unknown>}> {
  const response = await fetch(`/ui/api/connected/projects/${encodeURIComponent(project.project_id)}/sessions`, { method: 'POST' });
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) throw new Error(extractErrorMessage(payload, 'Failed to create pinned session.'));
  const session = record(record(payload)?.session);
  const pin = parseConnectedPin(session?.connected_project);
  if (!session || !nonempty(session.session_id) || session.workspace_root !== null || pin.kind !== 'pinned'
    || pin.project_id !== project.project_id || pin.binding_id !== project.binding_id) {
    // Do not silently adopt a different binding even if server created a session.
    throw new Error('Pinned session creation not confirmed. Refresh the project list and chat history before retrying.');
  }
  return { session };
}

export type ConnectedReconciliation = {
  status: 'receipt_observed' | 'no_pending_dispatch' | 'receipt_unconfirmed';
  run_id: string;
  run_state: string;
  automatic_replay: false;
  operation_id?: string;
  receipt_sha256?: string;
  result_ok?: boolean;
  execution_started?: boolean;
};
export async function reconcileConnectedRun(sessionId: string, runId: string, sessionHeader: string, signal?: AbortSignal): Promise<ConnectedReconciliation> {
  const response = await fetch(`/ui/api/connected/sessions/${encodeURIComponent(sessionId)}/runs/${encodeURIComponent(runId)}/reconcile`, {
    method: 'POST', headers: { [sessionHeader]: sessionId }, signal,
  });
  const payload: unknown = await response.json().catch(() => null);
  const body = record(payload);
  if (body && body.run_id === runId && nonempty(body.run_state) && body.automatic_replay === false) {
    const base = { run_id: runId, run_state: body.run_state, automatic_replay: false as const };
    if (response.status === 409 && body.status === 'receipt_unconfirmed') return { ...base, status: body.status };
    if (response.ok && body.status === 'no_pending_dispatch') return { ...base, status: body.status };
    if (response.ok && body.status === 'receipt_observed' && nonempty(body.operation_id) && digest(body.receipt_sha256)
      && typeof body.result_ok === 'boolean' && typeof body.execution_started === 'boolean') {
      return { ...base, status: body.status, operation_id: body.operation_id, receipt_sha256: body.receipt_sha256,
        result_ok: body.result_ok, execution_started: body.execution_started };
    }
  }
  throw new Error(extractErrorMessage(payload, 'Receipt status unknown; no replay was requested.'));
}

// Display policy is only a mirror of the server's connected-only decision gate.
// Never broaden a server-provided option or infer a new approval.
export function connectedDecisionView(decision: UiDecision | null, pin: ConnectedPin): UiDecision | null {
  if (!decision) return null;
  const resume = record(decision.context.resume_payload);
  const oneUseAuto = pin.kind === 'pinned' && decision.decision_type === 'tool_approval'
    && (decision.context.source_endpoint === 'chat.tool_continue' || decision.context.source_endpoint === 'auto.run')
    && resume?.execution_mode === 'auto';
  const options = decision.options.filter((option) => option.action === 'reject' || option.action === 'abort'
    || (oneUseAuto && option.action === 'approve_once'));
  return { ...decision, options,
    default_option_id: options.some((option) => option.id === decision.default_option_id) ? decision.default_option_id : null };
}

export type ConnectedRecoveryStop = {
  session_id: string;
  run_id: string;
  state: 'settled' | 'unconfirmed' | 'unknown';
  reason: string | null;
  pendingDispatches: number | null;
  pendingProviderAttempts: number | null;
};
// Explicit STOP for the exact saved Run, independent of receipt lookup. An
// HTTP answer is not settlement until the typed census confirms all scopes.
export async function stopConnectedRun(sessionId: string, runId: string, sessionHeader: string, signal?: AbortSignal): Promise<ConnectedRecoveryStop> {
  const response = await fetch(`/ui/api/connected/sessions/${encodeURIComponent(sessionId)}/runs/${encodeURIComponent(runId)}/stop`, {
    method: 'POST', headers: { [sessionHeader]: sessionId }, signal,
  });
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) throw new Error(extractErrorMessage(payload, 'STOP status unknown; the fence may have been requested.'));
  const body = record(payload);
  const stop = record(body?.run_stop);
  if (body?.session_id !== sessionId || !stop || stop.run_id !== runId || !Array.isArray(stop.covers) || !stop.covers.includes('connected_executor')) {
    throw new Error('STOP status unknown; the fence may have been requested.');
  }
  const census = record(stop.workspace_processes);
  const count = (value: unknown) => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
  const state = classifyHostStop(stop);
  return { session_id: sessionId, run_id: runId,
    state: state === 'settled' || state === 'unconfirmed' ? state : 'unknown',
    reason: nonempty(stop.reason) ? stop.reason : null,
    pendingDispatches: count(census?.pending_dispatches),
    pendingProviderAttempts: count(census?.pending_provider_attempts) };
}

export type ClarificationTarget = {
  task_run_id: string;
  task_id: string;
  task_revision: number;
  expected_run_version: number;
  decision_id: string;
};
export type ClarificationResult = { task_run_id: string; task_id: string; task_revision: number };

export function clarificationRun(decision: UiDecision | null): string | null {
  const resume = record(decision?.context.resume_payload);
  return decision?.status === 'pending' && decision.decision_type === 'tool_approval'
    && !decision.unreadable && !decision.optionsUnreadable && decision.blocking
    && (decision.context.source_endpoint === 'chat.tool_continue' || decision.context.source_endpoint === 'auto.run')
    && resume?.execution_mode === 'auto' && nonempty(resume.durable_run_id)
    ? resume.durable_run_id : null;
}

function clarificationPath(sessionId: string, runId: string): string {
  return `/ui/api/connected/sessions/${encodeURIComponent(sessionId)}/runs/${encodeURIComponent(runId)}/clarify`;
}
const positiveInteger = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v > 0;
export async function readClarificationTarget(sessionId: string, runId: string, decisionId: string, signal?: AbortSignal): Promise<ClarificationTarget | null> {
  const response = await fetch(clarificationPath(sessionId, runId), { headers: { 'X-Slavik-Session': sessionId }, cache: 'no-store', signal });
  const body = record(await response.json().catch(() => null));
  if (!response.ok) throw new Error(extractErrorMessage(body, 'Clarification eligibility unavailable.'));
  if (body?.eligible === false) return null;
  if (body?.eligible !== true || body.task_run_id !== runId || body.decision_id !== decisionId
    || !nonempty(body.task_id) || body.task_revision !== 1 || !positiveInteger(body.expected_run_version)) {
    throw new Error('Clarification scope or version unreadable.');
  }
  return { task_run_id: runId, task_id: body.task_id, task_revision: body.task_revision,
    expected_run_version: body.expected_run_version, decision_id: decisionId };
}
export async function clarifyConnectedRun(sessionId: string, target: ClarificationTarget, content: string, idempotencyKey: string, signal?: AbortSignal): Promise<ClarificationResult> {
  const response = await fetch(clarificationPath(sessionId, target.task_run_id), {
    method: 'POST', headers: { 'X-Slavik-Session': sessionId, 'Content-Type': 'application/json', 'Idempotency-Key': idempotencyKey },
    body: JSON.stringify({ content, decision_id: target.decision_id, expected_run_version: target.expected_run_version }), signal,
  });
  const payload: unknown = await response.json().catch(() => null);
  const body = record(payload);
  if (!response.ok) {
    const code = record(body?.error)?.code;
    throw new Error(`${nonempty(code) ? code + ': ' : ''}${extractErrorMessage(payload, 'Clarification not confirmed; inspect the run before taking another action.')}`);
  }
  if (!body || (body.session_id !== undefined && body.session_id !== sessionId) || !nonempty(body.task_run_id) || body.task_run_id === target.task_run_id || body.task_id !== target.task_id
      || body.task_revision !== target.task_revision + 1) {
    throw new Error('Clarification outcome unknown; the new task revision could not be confirmed.');
  }
  return { task_run_id: body.task_run_id, task_id: body.task_id, task_revision: body.task_revision };
}
