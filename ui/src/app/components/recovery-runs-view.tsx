import { useEffect, useRef, useState } from 'react';
import { reconcileConnectedRun, stopConnectedRun, type ConnectedReconciliation, type ConnectedRecoveryStop } from '../connected-projects';
import { useLanguage } from '../language';

type Run = {
  task_run_id: string;
  recovery_prior_state: string | null;
  recovery_occurred_at: string | null;
  run_state?: string;
  pending_dispatch?: boolean;
  pending_provider_attempts?: number;
};

type Operation = {
  operation_id: string;
  tool_attempt_id: string;
  request_path: string;
  publication: string;
  publication_source: string | null;
  publication_snapshot_sha256: string | null;
  publication_snapshot_source: string | null;
  publication_cleanup_warning: boolean | null;
  observation: {
    exit_code: number | null;
    capture_error: string | null;
    timed_out: boolean;
    stdout_bytes_seen: number;
    stdout_bytes_retained: number;
    stdout_eof: boolean;
    stderr_bytes_seen: number;
    stderr_bytes_retained: number;
    stderr_eof: boolean;
  } | null;
};

type Page<T> = { next_cursor: string | null } & T;
type Runs = Page<{ runs: Run[] }>;
type Evidence = Page<{
  recovery_reason: string;
  external_effects: string;
  submission: {
    submission_id: string;
    version: number;
    kind: string;
    content_digest: string;
    has_failure: boolean;
  } | null;
  operations: Operation[];
}>;

export function RecoveryRunsView({ sessionId, sessionHeader, connected = false }: {
  sessionId: string;
  sessionHeader: string;
  connected?: boolean;
}) {
  const { t } = useLanguage();
  const captureText = (retained: number, seen: number, eof: boolean) =>
    `${t('retained {retained} of {seen} bytes read').replace('{retained}', String(retained)).replace('{seen}', String(seen))} · ${t(eof ? 'EOF reached' : 'EOF not reached')}`;
  const [runs, setRuns] = useState<Runs | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [evidence, setEvidence] = useState<Evidence | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pending = useRef<AbortController | null>(null);
  const receiptPending = useRef<AbortController | null>(null);
  const stopPending = useRef<AbortController | null>(null);
  const [stopResult, setStopResult] = useState<ConnectedRecoveryStop | null>(null);
  const [stopError, setStopError] = useState<string | null>(null);
  const [stopLoading, setStopLoading] = useState(false);
  const [receipt, setReceipt] = useState<ConnectedReconciliation | null>(null);
  const [receiptError, setReceiptError] = useState<string | null>(null);
  const [receiptLoading, setReceiptLoading] = useState(false);
  useEffect(() => () => { pending.current?.abort(); receiptPending.current?.abort(); stopPending.current?.abort(); }, []);
  const lookupReceipt = async (runId: string) => {
    receiptPending.current?.abort();
    const controller = new AbortController();
    receiptPending.current = controller;
    setReceipt(null); setReceiptError(null); setReceiptLoading(true);
    try {
      const answer = await reconcileConnectedRun(sessionId, runId, sessionHeader, controller.signal);
      if (!controller.signal.aborted) setReceipt(answer);
    } catch (error) {
      if (!controller.signal.aborted) setReceiptError(error instanceof Error ? error.message : 'Receipt status unknown; no replay was requested.');
    } finally { if (!controller.signal.aborted) setReceiptLoading(false); }
  };
  const selectedRun = runs?.runs.find((run) => run.task_run_id === selected);
  const stopSelectedRun = async () => {
    if (!connected || !selected || selectedRun?.task_run_id !== selected || stopPending.current) return;
    // Capture the exact row before POST. Switching the selection aborts only
    // this displayed request, not the durable server fence it may have created.
    const runId = selected;
    const controller = new AbortController();
    stopPending.current = controller;
    setStopResult(null); setStopError(null); setStopLoading(true);
    try {
      const answer = await stopConnectedRun(sessionId, runId, sessionHeader, controller.signal);
      if (!controller.signal.aborted && stopPending.current === controller) setStopResult(answer);
    } catch (error) {
      if (!controller.signal.aborted && stopPending.current === controller) setStopError(
        error instanceof Error ? error.message : 'STOP status unknown; the fence may have been requested.');
    } finally {
      if (stopPending.current === controller) { stopPending.current = null; setStopLoading(false); }
    }
  };

  const read = async (runId?: string, after?: string) => {
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    setLoading(true);
    setError(null);
    if (!runId && !after) setRuns(null);
    if (!after) {
      receiptPending.current?.abort();
      stopPending.current?.abort(); stopPending.current = null;
      setStopResult(null); setStopError(null); setStopLoading(false);
      setReceipt(null); setReceiptError(null); setReceiptLoading(false);
      setSelected(runId ?? null);
      setEvidence(null);
    }
    const session = encodeURIComponent(sessionId);
    const path = runId
      ? `/ui/api/sessions/${session}/runs/${encodeURIComponent(runId)}/recovery-evidence`
      : `/ui/api/sessions/${session}/runs/recovery`;
    const query = after ? `?after=${encodeURIComponent(after)}` : '';
    try {
      const response = await fetch(path + query, {
        headers: { [sessionHeader]: sessionId },
        signal: controller.signal,
      });
      if (!response.ok) throw new Error('Recovery unavailable');
      const body = await response.json();
      if (controller.signal.aborted) return;
      if (runId) {
        const page = body as Evidence;
        setEvidence((previous) => after && previous
          ? { ...page, operations: [...previous.operations, ...page.operations] }
          : page);
      } else {
        const page = body as Runs;
        setRuns((previous) => after && previous
          ? { ...page, runs: [...previous.runs, ...page.runs] }
          : page);
      }
    } catch {
      if (!controller.signal.aborted) setError('Failed to read recovery data.');
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  };

  return (
    <section className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/50 p-4">
      <h3 className="text-sm font-medium text-zinc-200">{t('Run reconciliation')}</h3>
      <button type="button" className="text-xs underline" onClick={() => void read()}>
        {t('Show runs needing reconciliation')}
      </button>
      {loading && <p role="status">{t('Reading data…')}</p>}
      {error && <p role="alert">{t(error)}</p>}
      {runs && !runs.runs.length && <p>{t('No runs awaiting reconciliation in this session.')}</p>}
      {runs && (
        <ul className="space-y-2">
          {runs.runs.map((run) => (
            <li key={run.task_run_id}>
              <button
                type="button"
                className="break-all text-left text-xs underline"
                aria-pressed={selected === run.task_run_id}
                onClick={() => void read(run.task_run_id)}
              >
                {run.task_run_id} · {run.run_state ?? run.recovery_prior_state ?? t('unknown')}{run.recovery_occurred_at ? ` · ${run.recovery_occurred_at}` : ''}
              </button>
              {connected && run.pending_dispatch === true && <p className="text-amber-300">{t('Pending device dispatch; result unknown.')}</p>}
              {connected && typeof run.pending_provider_attempts === 'number' && run.pending_provider_attempts > 0 && <p className="text-amber-300">{t('Provider outcome unknown. No automatic replay.')}</p>}
            </li>
          ))}
        </ul>
      )}
      {runs?.next_cursor && (
        <button type="button" className="text-xs underline" disabled={loading} onClick={() => void read(undefined, runs.next_cursor ?? undefined)}>{t('Next page of runs')}</button>
      )}
      {selected && (
        <button
          type="button"
          className="text-xs underline"
          disabled={loading}
          onClick={() => void read(selected)}
        >
          {t('Refresh selected run evidence')}
        </button>
      )}
      {connected && selectedRun && <div className="space-y-1 break-all rounded-lg border border-zinc-800 p-2 text-xs">
        <p>{t('STOP applies only to the selected run:')} {selectedRun.task_run_id}</p>
        <button type="button" className="rounded bg-zinc-800 px-2 py-1 text-rose-300 disabled:opacity-50" disabled={stopLoading} onClick={() => void stopSelectedRun()}>{t('STOP selected run')}</button>
        {stopLoading && <p role="status">{t('STOP requested; waiting for evidence.')}</p>}
        {stopError && <p role="alert" className="text-amber-300">{t('STOP status unknown; the fence may have been requested.')} {t(stopError)}</p>}
        {stopResult?.run_id === selected && <div role="status">
          <p>{t(stopResult.state === 'settled' ? 'STOP settlement confirmed for this run.' : 'STOP not fully confirmed. Recheck the selected run before retrying.')}</p>
          {stopResult.reason && <p>{t('Reason:')} {stopResult.reason}</p>}
          {stopResult.pendingDispatches !== null && <p>{t('Pending device dispatches:')} {stopResult.pendingDispatches}</p>}
          {stopResult.pendingProviderAttempts !== null && <p>{t('Pending provider attempts:')} {stopResult.pendingProviderAttempts}</p>}
          <p>{t('No automatic replay.')}</p>
        </div>}
      </div>}
      {connected && selected && <div className="space-y-1 break-all text-xs">
        <button type="button" className="underline disabled:opacity-50" disabled={receiptLoading} onClick={() => void lookupReceipt(selected)}>{t('Look up device receipt (no replay)')}</button>
        {receiptLoading && <p role="status">{t('Reading data…')}</p>}
        {receiptError && <p role="alert">{t(receiptError)}</p>}
        {receipt?.run_id === selected && <div role="status">
          <p>{t(receipt.status === 'receipt_observed' ? 'Device receipt observed; run settlement is not confirmed.' : receipt.status === 'no_pending_dispatch' ? 'No pending device dispatch found; run settlement is not confirmed.' : 'Device receipt unconfirmed. Keep the run for reconciliation.')}</p>
          <p>{t('Run state')}: {receipt.run_state} · {t('No automatic replay.')}</p>
          {receipt.receipt_sha256 && <p>SHA-256: {receipt.receipt_sha256}</p>}
          {receipt.result_ok !== undefined && <p>{t(receipt.result_ok ? 'Device reported success.' : 'Device reported failure.')} · {t(receipt.execution_started ? 'Execution started.' : 'Execution did not start.')}</p>}
          {typeof selectedRun?.pending_provider_attempts === 'number' && selectedRun.pending_provider_attempts > 0 && <p className="text-amber-300">{t('Provider outcome unknown. No automatic replay.')}</p>}
        </div>}
      </div>}
      {evidence && selected && (
        <div className="space-y-2 break-all text-xs">
          <h4>{t('Run evidence')} {selected}</h4>
          <p>{t('Reconciliation reason:')} {evidence.recovery_reason === 'server_restart_requires_reconciliation'
            ? t('The server restarted before the run completed.')
            : evidence.recovery_reason}</p>
          <div className="space-y-1">
            <h5>{t('Saved result')}</h5>
            {evidence.submission ? (
              <>
                <p>{t('Result ID:')} {evidence.submission.submission_id}</p>
                <p>{t('Version:')} {evidence.submission.version} · {t('Source:')} {evidence.submission.kind}</p>
                <p>{t('Result SHA-256:')} {evidence.submission.content_digest}</p>
                <p>{t(evidence.submission.has_failure
                  ? 'A failure was recorded in the result.'
                  : 'No failure was recorded in the result.')}</p>
                <p>{t('The record confirms result submission. Acceptance requires separate confirmation.')}</p>
              </>
            ) : (
              <p>{t('No saved result for reconciliation.')}</p>
            )}
          </div>
          <p>{t('External effects:')} {evidence.external_effects}</p>
          {!evidence.operations.length && (
            <p>{t('No saved attempts. External effects still require reconciliation.')}</p>
          )}
          <ul className="space-y-2">
            {evidence.operations.map((operation) => (
              <li key={operation.operation_id}>
                <p>{operation.request_path} · {operation.tool_attempt_id}</p>
                <p>{t('Publication:')} {operation.publication} · {operation.publication_source ?? t('no source')}</p>
                {operation.publication_snapshot_sha256 && (
                  <p>SHA-256: {operation.publication_snapshot_sha256} · {operation.publication_snapshot_source}</p>
                )}
                <p>{operation.observation
                  ? `${t('Exit code:')} ${operation.observation.exit_code ?? t('unknown')}${operation.observation.capture_error ? ` · ${operation.observation.capture_error}` : ''}`
                  : t('No observation')}</p>
                {operation.publication_cleanup_warning === true && (
                  <p>{t('Cleanup failed after publication.')}</p>
                )}
                {operation.observation && (
                  <>
                    {operation.observation.timed_out && <p>{t('Execution timed out.')}</p>}
                    <p>stdout: {captureText(operation.observation.stdout_bytes_retained, operation.observation.stdout_bytes_seen, operation.observation.stdout_eof)}</p>
                    <p>stderr: {captureText(operation.observation.stderr_bytes_retained, operation.observation.stderr_bytes_seen, operation.observation.stderr_eof)}</p>
                  </>
                )}
              </li>
            ))}
          </ul>
          {evidence.next_cursor && (
            <button type="button" className="underline" disabled={loading} onClick={() => void read(selected, evidence.next_cursor ?? undefined)}>
              {t('Next page of evidence')}
            </button>
          )}
        </div>
      )}
    </section>
  );
}
