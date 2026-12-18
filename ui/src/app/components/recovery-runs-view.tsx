import { useEffect, useRef, useState } from 'react';
import { useLanguage } from '../language';

type Run = {
  task_run_id: string;
  recovery_prior_state: string;
  recovery_occurred_at: string;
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

export function RecoveryRunsView({ sessionId, sessionHeader }: {
  sessionId: string;
  sessionHeader: string;
}) {
  const { language, t } = useLanguage();
  const [runs, setRuns] = useState<Runs | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [evidence, setEvidence] = useState<Evidence | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);

  const read = async (runId?: string, after?: string) => {
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    setLoading(true);
    setError(null);
    if (!runId && !after) setRuns(null);
    if (!after) {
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
                {run.task_run_id} · {run.recovery_prior_state} · {run.recovery_occurred_at}
              </button>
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
      {evidence && selected && (
        <div className="space-y-2 break-all text-xs">
          <h4>{language === 'ru' ? `Свидетельства запуска ${selected}` : `Run evidence ${selected}`}</h4>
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
                    <p>{language === 'ru'
                      ? `stdout: сохранено ${operation.observation.stdout_bytes_retained} из ${operation.observation.stdout_bytes_seen} прочитанных байтов · ${operation.observation.stdout_eof ? 'EOF достигнут' : 'EOF не достигнут'}`
                      : `stdout: retained ${operation.observation.stdout_bytes_retained} of ${operation.observation.stdout_bytes_seen} bytes read · ${operation.observation.stdout_eof ? 'EOF reached' : 'EOF not reached'}`}</p>
                    <p>{language === 'ru'
                      ? `stderr: сохранено ${operation.observation.stderr_bytes_retained} из ${operation.observation.stderr_bytes_seen} прочитанных байтов · ${operation.observation.stderr_eof ? 'EOF достигнут' : 'EOF не достигнут'}`
                      : `stderr: retained ${operation.observation.stderr_bytes_retained} of ${operation.observation.stderr_bytes_seen} bytes read · ${operation.observation.stderr_eof ? 'EOF reached' : 'EOF not reached'}`}</p>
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
