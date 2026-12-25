export type ToolCallView = Record<string, unknown>;
export type TraceEventView = Record<string, unknown>;

export type TraceDiagnostics = {
  traceId: string;
  toolCalls: ToolCallView[];
  events: TraceEventView[];
  fetchedAt: number;
  // One of the two detail sources failed (not 404): what loaded is
  // shown, the gap is named instead of failing the whole panel.
  partial: boolean;
  // Both sources failed for a real reason (not 404): the panel
  // shows a muted unavailable note. 404 from either source is the
  // neutral "no details" state, never an error.
  unavailable: boolean;
};

const parseRecordArray = (value: unknown): Record<string, unknown>[] => {
  if (!Array.isArray(value)) {
    return [];
  }
  return value.filter((item): item is Record<string, unknown> => {
    return !!item && typeof item === 'object' && !Array.isArray(item);
  });
};

class TraceFetchError extends Error {
  status: number;
  constructor(status: number) {
    super(`Request failed: ${status}`);
    this.status = status;
  }
}

const fetchJson = async (url: string, signal?: AbortSignal): Promise<unknown> => {
  const response = await fetch(url, { signal });
  if (!response.ok) {
    // Body text is never surfaced; only the status class matters:
    // 404 = no details (neutral), anything else = real failure.
    throw new TraceFetchError(response.status);
  }
  return response.json();
};

const isNotFound = (reason: unknown): boolean =>
  reason instanceof TraceFetchError && reason.status === 404;

export const fetchTraceDiagnostics = async (traceId: string, signal?: AbortSignal): Promise<TraceDiagnostics> => {
  const normalizedTrace = traceId.trim();
  if (!normalizedTrace) {
    throw new Error('trace_id is required.');
  }

  const [toolCallsResult, traceResult] = await Promise.allSettled([
    fetchJson(`/ui/api/tool-calls/${encodeURIComponent(normalizedTrace)}`, signal),
    fetchJson(`/ui/api/trace/${encodeURIComponent(normalizedTrace)}`, signal),
  ]);
  // An abort (timeout/unmount/trace switch) is not a partial
  // result: propagate so the caller keeps its timeout/cancel path.
  for (const result of [toolCallsResult, traceResult]) {
    if (result.status === 'rejected'
      && result.reason instanceof Error
      && result.reason.name === 'AbortError') {
      throw result.reason;
    }
  }

  const toolCalls = toolCallsResult.status === 'fulfilled'
    ? parseRecordArray((toolCallsResult.value as { tool_calls?: unknown }).tool_calls)
    : [];
  const events = traceResult.status === 'fulfilled'
    ? parseRecordArray((traceResult.value as { events?: unknown }).events)
    : [];
  const failures = [toolCallsResult, traceResult]
    .filter((result) => result.status === 'rejected' && !isNotFound(result.reason));
  return {
    traceId: normalizedTrace,
    toolCalls,
    events,
    fetchedAt: Date.now(),
    partial: failures.length === 1,
    unavailable: failures.length === 2,
  };
};
