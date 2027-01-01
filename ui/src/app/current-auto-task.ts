import { useEffect, useMemo, useState } from 'react';

const activities = [
  'generation_active', 'cancelling', 'waiting_approval', 'recovery_required',
  'stop_requested', 'unknown',
] as const;

type Activity = typeof activities[number];

type RecordedLimits = {
  iteration: number;
  max_iterations: number;
  tool_calls_used: number;
  max_tool_calls: number | null;
  max_model_tokens: number | null;
  max_files_touched: number | null;
  deadline_seconds: number | null;
};

const approvalStatuses = [
  'pending', 'expired', 'revoked', 'consumed', 'stop_requested', 'unknown',
] as const;

export type OperationApproval = {
  status: typeof approvalStatuses[number];
  tool: string | null;
  required_categories: string[];
  single_use: true;
  expires_at: string | null;
  broader_task_permissions: 'unknown';
};

export type CurrentAutoTask = { availability: 'unknown' } | {
  availability: 'verified';
  task_run_id: string;
  run_version: number;
  run_state: 'running' | 'recovery_required';
  activity: Activity;
  goal: string;
  stream_id: string | null;
  decision_id: string | null;
  stop_requested: boolean;
  recorded_limits: RecordedLimits | null;
  permission_status: 'unknown';
  operation_approval: OperationApproval | null;
};

const unknown = { availability: 'unknown' } as const;
const integer = (value: unknown, min: number): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value >= min;
const limit = (value: unknown): value is number | null => value === null || integer(value, 1);
const uuid = (value: unknown): value is string => typeof value === 'string'
  && /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(value);
const streamId = (value: unknown): value is string | null => value === null
  || (typeof value === 'string' && /^[0-9a-f]{32}$/.test(value));
const decisionId = (value: unknown): value is string | null => value === null
  || (typeof value === 'string' && value.length > 0 && value.length <= 256);

export function parseCurrentAutoTask(raw: unknown): CurrentAutoTask | null {
  if (raw === null) return null;
  if (!raw || typeof raw !== 'object') return unknown;
  const value = raw as Record<string, unknown>;
  if (value.availability !== 'verified' || !uuid(value.task_run_id)
    || !integer(value.run_version, 0)
    || (value.run_state !== 'running' && value.run_state !== 'recovery_required')
    || !activities.includes(value.activity as Activity)
    || typeof value.goal !== 'string' || value.goal.length < 1 || value.goal.length > 16384
    || !streamId(value.stream_id) || !decisionId(value.decision_id)
    || typeof value.stop_requested !== 'boolean' || value.permission_status !== 'unknown') return unknown;
  const activity = value.activity as Activity;
  if (((activity === 'generation_active' || activity === 'cancelling') && value.stream_id === null)
    || (activity === 'waiting_approval' && (value.stream_id !== null || value.decision_id === null))
    || (activity === 'recovery_required' && value.run_state !== 'recovery_required')
    || (activity === 'stop_requested') !== value.stop_requested) return unknown;
  let recordedLimits: RecordedLimits | null = null;
  if (value.recorded_limits !== null) {
    if (!value.recorded_limits || typeof value.recorded_limits !== 'object') return unknown;
    const r = value.recorded_limits as Record<string, unknown>;
    if (!integer(r.iteration, 1) || !integer(r.max_iterations, 1)
      || !integer(r.tool_calls_used, 0) || !limit(r.max_tool_calls)
      || !limit(r.max_model_tokens) || !limit(r.max_files_touched) || !limit(r.deadline_seconds)) return unknown;
    recordedLimits = { iteration: r.iteration, max_iterations: r.max_iterations,
      tool_calls_used: r.tool_calls_used, max_tool_calls: r.max_tool_calls,
      max_model_tokens: r.max_model_tokens, max_files_touched: r.max_files_touched,
      deadline_seconds: r.deadline_seconds };
  }
  let operationApproval: OperationApproval | null = null;
  if (value.operation_approval !== null && value.operation_approval !== undefined) {
    const a = value.operation_approval as Record<string, unknown>;
    if (!a || typeof a !== 'object'
      || !approvalStatuses.includes(a.status as OperationApproval['status'])
      || !(a.tool === null || (typeof a.tool === 'string' && a.tool.length > 0 && a.tool.length <= 128))
      || !Array.isArray(a.required_categories) || a.required_categories.length > 16
      || !a.required_categories.every(c => typeof c === 'string' && c.length > 0 && c.length <= 64)
      || a.single_use !== true
      || !(a.expires_at === null || (typeof a.expires_at === 'string'
        && !Number.isNaN(Date.parse(a.expires_at))))
      || a.broader_task_permissions !== 'unknown'
      || (a.status === 'unknown'
        ? a.tool !== null || a.expires_at !== null || a.required_categories.length !== 0
        : a.tool === null || a.expires_at === null)) return unknown;
    operationApproval = { status: a.status as OperationApproval['status'],
      tool: a.tool as string | null, required_categories: a.required_categories as string[],
      single_use: true, expires_at: a.expires_at as string | null,
      broader_task_permissions: 'unknown' };
  }
  return { availability: 'verified', task_run_id: value.task_run_id, run_version: value.run_version,
    run_state: value.run_state, activity, goal: value.goal, stream_id: value.stream_id,
    decision_id: value.decision_id, stop_requested: value.stop_requested,
    recorded_limits: recordedLimits, permission_status: 'unknown',
    operation_approval: operationApproval };
}

// Read-only existing status endpoint. The observation belongs only to the
// selected session and the current component lifecycle; no action uses it.
export function useCurrentAutoTask(sessionId: string | null, sessionHeader: string,
  enabled: boolean, active: boolean, refreshKey: string): CurrentAutoTask | null {
  const [snapshot, setSnapshot] = useState<{ key: symbol; value: CurrentAutoTask | null } | null>(null);
  // A -> B -> A is still a new observation, not permission to reuse A's old status.
  const key = useMemo(() => Symbol(), [sessionId, sessionHeader, enabled, active, refreshKey]);
  useEffect(() => {
    if (!sessionId || !enabled) return;
    const controller = new AbortController();
    let inFlight = false;
    const refresh = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const response = await fetch('/ui/api/status', {
          headers: { [sessionHeader]: sessionId }, signal: controller.signal,
          cache: 'no-store',
        });
        const body = response.ok ? await response.json() as { session_id?: unknown; active_auto_task?: unknown } : null;
        if (!controller.signal.aborted) setSnapshot({ key, value: body?.session_id === sessionId
          ? parseCurrentAutoTask(body.active_auto_task) : unknown });
      } catch {
        if (!controller.signal.aborted) setSnapshot({ key, value: unknown });
      } finally {
        inFlight = false;
      }
    };
    void refresh();
    const timer = active ? window.setInterval(() => { void refresh(); }, 4000) : undefined;
    return () => { controller.abort(); if (timer !== undefined) window.clearInterval(timer); };
  }, [sessionId, sessionHeader, enabled, active, key]);
  return enabled && sessionId && snapshot?.key === key ? snapshot.value : null;
}
