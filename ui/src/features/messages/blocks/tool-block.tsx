import { useLanguage } from '../../../app/language';
import { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Info, CheckCircle2, ChevronDown, Loader2, Wrench, XCircle } from 'lucide-react';

import { useTraceDetails } from '../use-trace-details';
import { DetailsPanel } from './details-panel';
import type { ToolActivity } from '../types';

type ToolBlockProps = {
  traceId: string;
  summary: string;
  open: boolean;
  onToggle: () => void;
  report: Record<string, unknown> | null;
  neutral?: boolean;
  activity?: ToolActivity | null;
};

const readString = (value: unknown): string | null => {
  if (typeof value !== 'string') {
    return null;
  }
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
};

const getToolCallTitle = (call: Record<string, unknown>, index: number): string => {
  const name =
    readString(call.tool_name)
    ?? readString(call.tool)
    ?? readString(call.name)
    ?? `tool #${index + 1}`;
  const status = readString(call.status)
    ?? (call.ok === true ? 'success' : call.ok === false ? 'error' : null);
  return status ? `${name} (${status})` : name;
};

const readPayload = (call: Record<string, unknown>): unknown => {
  if (call.args !== undefined) {
    return call.args;
  }
  if (call.arguments !== undefined) {
    return call.arguments;
  }
  if (call.input !== undefined) {
    return call.input;
  }
  return null;
};

export function ToolBlock({ traceId, summary, open, onToggle, report, activity, neutral }: ToolBlockProps) {
  const { t } = useLanguage();
  const probeRef = useRef<HTMLSpanElement>(null);
  const [probe, setProbe] = useState(false);
  useEffect(() => {
    if (!neutral || probe) return;
    if (typeof IntersectionObserver === 'undefined') {
      setProbe(true);
      return;
    }
    const node = probeRef.current;
    if (!node) return;
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        observer.disconnect();
        setProbe(true);
      }
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [neutral, probe]);
  const { loading, error, diagnostics } = useTraceDetails(open || (Boolean(neutral) && probe), traceId);

  const detailBody = useMemo(() => {
    const toolCalls = diagnostics?.toolCalls ?? [];
    const events = diagnostics?.events ?? [];
    if (loading) {
      return <div className="message-details-empty">{t('Loading trace details...')}</div>;
    }
    if (error) {
      return <div className="message-details-empty">{t(error)}</div>;
    }
    if (diagnostics?.unavailable && !report) {
      return <div className="message-details-empty">{t('Details unavailable. Reopen to retry.')}</div>;
    }
    if (toolCalls.length === 0 && events.length === 0 && !report) {
      return <div className="message-details-empty">{t('No details.')}</div>;
    }

    return (
      <div className="message-details-stack">
        {diagnostics?.partial ? (
          <div className="message-details-empty">{t('Some details could not be loaded.')}</div>
        ) : null}
        {toolCalls.map((call, index) => {
          const title = getToolCallTitle(call, index);
          const args = readPayload(call);
          const command = call.command;
          const stdout = call.stdout;
          const stderr = call.stderr;
          const errorValue = call.error;
          const result = call.result;

          return (
            <div key={`${traceId}-${index}`} className="message-diagnostic-entry border-0 bg-transparent p-0 shadow-none">
              <div className="message-diagnostic-entry-title">{title}</div>
              {command !== undefined ? (
                <pre className="message-diagnostic-pre">{JSON.stringify(command, null, 2)}</pre>
              ) : null}
              {args !== null ? (
                <pre className="message-diagnostic-pre">{JSON.stringify(args, null, 2)}</pre>
              ) : null}
              {stdout !== undefined ? (
                <pre className="message-diagnostic-pre">{JSON.stringify(stdout, null, 2)}</pre>
              ) : null}
              {stderr !== undefined ? (
                <pre className="message-diagnostic-pre">{JSON.stringify(stderr, null, 2)}</pre>
              ) : null}
              {errorValue !== undefined ? (
                <pre className="message-diagnostic-pre">{JSON.stringify(errorValue, null, 2)}</pre>
              ) : null}
              {result !== undefined ? (
                <pre className="message-diagnostic-pre">{JSON.stringify(result, null, 2)}</pre>
              ) : null}
            </div>
          );
        })}

        {report ? (
          <div className="message-diagnostic-entry border-0 bg-transparent p-0 shadow-none">
            <div className="message-diagnostic-entry-title">{t('MWV report')}</div>
            <pre className="message-diagnostic-pre">{JSON.stringify(report, null, 2)}</pre>
          </div>
        ) : null}

        {events.length > 0 ? (
          <div className="message-diagnostic-entry border-0 bg-transparent p-0 shadow-none">
            <div className="message-diagnostic-entry-title">{t('Trace events')}</div>
            <pre className="message-diagnostic-pre">{JSON.stringify(events, null, 2)}</pre>
          </div>
        ) : null}
      </div>
    );
  }, [t, diagnostics, error, loading, report, traceId]);

  const statusIcon = useMemo(() => {
    if (!activity) return null;
    switch (activity.status) {
      case 'running':
        return <Loader2 className="h-3.5 w-3.5 animate-spin text-zinc-400" />;
      case 'success':
        return <CheckCircle2 className="h-3.5 w-3.5 text-[#9db38a]" />;
      case 'error':
        return <XCircle className="h-3.5 w-3.5 text-rose-400" />;
      case 'approval_required':
        return <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />;
      case 'unknown':
        return <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />;
      default:
        return null;
    }
  }, [activity]);

  const statusLabel = useMemo(() => {
    if (!activity) return null;
    switch (activity.status) {
      case 'running':
        return 'running';
      case 'success':
        return 'success';
      case 'error':
        return 'error';
      case 'approval_required':
        return 'approval required';
      case 'unknown':
        return 'status unknown';
      default:
        return null;
    }
  }, [activity]);

  if (neutral) {
    // A trace identifier alone is not evidence that response details exist.
    // Probe the scoped endpoint before offering the optional disclosure.
    const hasDetails = Boolean(report || diagnostics?.toolCalls.length || diagnostics?.events.length);
    if (!hasDetails) {
      return probe ? null : <span aria-hidden="true" ref={probeRef} className="block h-px w-px" />;
    }
    return (
      <div>
        <button type="button" className="inline-flex items-center gap-1 px-0 py-0.5 text-[11px] text-zinc-500 transition-colors duration-150 hover:text-zinc-300" title={t(summary)}
          aria-label={t(summary)} aria-expanded={open} onClick={onToggle}>
          <Info className="h-3 w-3" aria-hidden="true" />
          <span>{t(summary)}</span>
          <ChevronDown className={`h-3 w-3 transition-transform duration-150 ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
        </button>
        <DetailsPanel open={open}>{detailBody}</DetailsPanel>
      </div>
    );
  }

  if (activity) {
    return (
      <div className="message-diagnostic message-diagnostic--tool message-diagnostic--compact border-0 bg-transparent shadow-none">
        <div className="message-diagnostic-summary flex items-center justify-between gap-2 px-0 py-1 text-[13px] text-zinc-400">
          <div className="message-diagnostic-left">
            {statusIcon}
            <span className="message-diagnostic-tool-name">{activity.toolName}</span>
            <span className="message-diagnostic-divider" />
            <span className={`message-diagnostic-status message-diagnostic-status--${activity.status}`}>
              {statusLabel && t(statusLabel)}
            </span>
            {activity.summary ? (
              <>
                <span className="message-diagnostic-divider" />
                <span className="message-diagnostic-text">{activity.summary}</span>
              </>
            ) : null}
          </div>
          {traceId.trim() ? (
            <button
              type="button"
              onClick={onToggle}
              className="message-diagnostic-toggle inline-flex shrink-0 items-center gap-1 rounded-full border-0 bg-transparent px-1.5 py-0.5 text-[11px] text-zinc-500 transition-colors duration-150 hover:bg-zinc-800 hover:text-zinc-300"
              aria-expanded={open}
              aria-label={t(open ? 'Hide tool details' : 'Show tool details')}
            >
              <ChevronDown className={`h-3.5 w-3.5 transition-transform ${open ? 'rotate-180' : ''}`} />
            </button>
          ) : null}
        </div>
        <DetailsPanel open={open}>{detailBody}</DetailsPanel>
      </div>
    );
  }

  return (
    <div className="message-diagnostic message-diagnostic--tool border-0 bg-transparent shadow-none">
      <div className="message-diagnostic-summary flex items-center justify-between gap-2 px-0 py-1 text-[13px] text-zinc-400">
        <div className="message-diagnostic-left">
          <Wrench className="h-3.5 w-3.5" />
          <span>{t('Execution')}</span>
          <span className="message-diagnostic-divider" />
          <span className="message-diagnostic-text">{summary}</span>
        </div>
        <button
          type="button"
          onClick={onToggle}
          className="message-diagnostic-toggle inline-flex shrink-0 items-center gap-1 rounded-full border-0 bg-transparent px-1.5 py-0.5 text-[11px] text-zinc-500 transition-colors duration-150 hover:bg-zinc-800 hover:text-zinc-300"
          aria-expanded={open}
          aria-label={t(open ? 'Hide tool details' : 'Show tool details')}
        >
          <ChevronDown className={`h-3.5 w-3.5 transition-transform ${open ? 'rotate-180' : ''}`} />
        </button>
      </div>
      <DetailsPanel open={open}>{detailBody}</DetailsPanel>
    </div>
  );
}
