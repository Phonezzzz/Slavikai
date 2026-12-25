import { useLanguage } from '../../../app/language';
import { useMemo } from 'react';
import { ChevronDown, ShieldCheck } from 'lucide-react';

import { useTraceDetails } from '../use-trace-details';
import { DetailsPanel } from './details-panel';

type VerifierBlockProps = {
  summary: string;
  verifier: Record<string, unknown> | null;
  traceId: string | null;
  open: boolean;
  onToggle: () => void;
};

export function VerifierBlock({
  summary,
  verifier,
  traceId,
  open,
  onToggle,
}: VerifierBlockProps) {
  const { t } = useLanguage();
  const { loading, error, diagnostics } = useTraceDetails(open, traceId);

  const detailsBody = useMemo(() => {
    if (loading) {
      return <div className="message-details-empty">{t('Loading verifier details...')}</div>;
    }
    if (error) {
      return <div className="message-details-empty">{t(error)}</div>;
    }
    if (diagnostics?.unavailable && !verifier) {
      return <div className="message-details-empty">{t('Details unavailable. Reopen to retry.')}</div>;
    }
    if (!verifier && !(diagnostics?.events?.length)) {
      return <div className="message-details-empty">{t('No details.')}</div>;
    }

    return (
      <div className="message-details-stack">
        {diagnostics?.partial ? (
          <div className="message-details-empty">{t('Some details could not be loaded.')}</div>
        ) : null}
        {verifier ? (
          <div className="message-diagnostic-entry border-0 bg-transparent p-0 shadow-none">
            <div className="message-diagnostic-entry-title">{t('Verifier payload')}</div>
            <pre className="message-diagnostic-pre">{JSON.stringify(verifier, null, 2)}</pre>
          </div>
        ) : null}

        {diagnostics?.events && diagnostics.events.length > 0 ? (
          <div className="message-diagnostic-entry border-0 bg-transparent p-0 shadow-none">
            <div className="message-diagnostic-entry-title">{t('Trace events')}</div>
            <pre className="message-diagnostic-pre">{JSON.stringify(diagnostics.events, null, 2)}</pre>
          </div>
        ) : null}
      </div>
    );
  }, [t, diagnostics, error, loading, verifier]);

  return (
    <div className="message-diagnostic message-diagnostic--verifier border-0 bg-transparent shadow-none">
      <div className="message-diagnostic-summary flex items-center justify-between gap-2 px-0 py-1 text-[13px] text-zinc-400">
        <div className="message-diagnostic-left">
          <ShieldCheck className="h-3.5 w-3.5" />
          <span>{t('Verifier')}</span>
          <span className="message-diagnostic-divider" />
          <span className="message-diagnostic-text">{summary}</span>
        </div>
        <button
          type="button"
          onClick={onToggle}
          className="message-diagnostic-toggle inline-flex shrink-0 items-center gap-1 rounded-full border-0 bg-transparent px-1.5 py-0.5 text-[11px] text-zinc-500 transition-colors duration-150 hover:bg-zinc-800 hover:text-zinc-300"
          aria-expanded={open}
          aria-label={t(open ? 'Hide verifier details' : 'Show verifier details')}
        >
          <ChevronDown className={`h-3.5 w-3.5 transition-transform duration-150 ${open ? 'rotate-180' : ''}`} />
        </button>
      </div>
      <DetailsPanel open={open}>{detailsBody}</DetailsPanel>
    </div>
  );
}
