import { useEffect, useState } from 'react';
import { fetchTraceDiagnostics, type TraceDiagnostics } from './trace-runtime';

type Result = { id: string; diagnostics: TraceDiagnostics | null; error: string | null };

export function useTraceDetails(open: boolean, traceId: string | null) {
  const id = open ? traceId?.trim() : null;
  const [result, setResult] = useState<Result | null>(null);
  useEffect(() => {
    setResult(null);
    if (!id) return;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => {
      controller.abort();
      setResult({ id, diagnostics: null, error: 'Details timed out. Reopen to retry.' });
    }, 15000);
    void fetchTraceDiagnostics(id, controller.signal).then(
      diagnostics => {
        if (!controller.signal.aborted) setResult({ id, diagnostics, error: null });
      },
      () => {
        if (!controller.signal.aborted) {
          controller.abort();
          setResult({ id, diagnostics: null, error: 'Details unavailable. Reopen to retry.' });
        }
      },
    ).finally(() => window.clearTimeout(timeout));
    return () => {
      window.clearTimeout(timeout);
      controller.abort();
    };
  }, [id]);

  const current = result?.id === id ? result : null;
  return { loading: Boolean(id && !current), error: current?.error, diagnostics: current?.diagnostics };
}
