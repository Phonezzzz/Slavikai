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
      return <div className="message-details-error">{t(error)}</div>;
    }
    if (!verifier && !(diagnostics?.events?.length)) {
      return <div className="message-details-empty">{t('No details.')}</div>;
    }

    return (
      <div className="message-details-stack">
        {verifier ? (
          <div className="message-diagnostic-entry">
            <div className="message-diagnostic-entry-title">{t('Verifier payload')}</div>
            <pre className="message-diagnostic-pre">{JSON.stringify(verifier, null, 2)}</pre>
          </div>
        ) : null}

        {diagnostics?.events && diagnostics.events.length > 0 ? (
          <div className="message-diagnostic-entry">
            <div className="message-diagnostic-entry-title">{t('Trace events')}</div>
            <pre className="message-diagnostic-pre">{JSON.stringify(diagnostics.events, null, 2)}</pre>
          </div>
        ) : null}
      </div>
    );
  }, [t, diagnostics?.events, error, loading, verifier]);

  return (
    <div className="message-diagnostic message-diagnostic--verifier">
      <div className="message-diagnostic-summary">
        <div className="message-diagnostic-left">
          <ShieldCheck className="h-3.5 w-3.5" />
          <span>{t('Verifier')}</span>
          <span className="message-diagnostic-divider" />
          <span className="message-diagnostic-text">{summary}</span>
        </div>
        <button
          type="button"
          onClick={onToggle}
          className="message-diagnostic-toggle"
          aria-expanded={open}
          aria-label={t(open ? 'Hide verifier details' : 'Show verifier details')}
        >
          <span>{t('Details')}</span>
          <ChevronDown className={`h-3.5 w-3.5 transition-transform ${open ? 'rotate-180' : ''}`} />
        </button>
      </div>
      <DetailsPanel open={open}>{detailsBody}</DetailsPanel>
    </div>
  );
}
