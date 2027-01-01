import { useState } from 'react';
import { ChevronDown } from 'lucide-react';
import { useLanguage } from '../language';
import type { LastUsage, ProviderModels, RouteOptionsState } from '../types';

type ComposerUsageProps = {
  usage: LastUsage | null;
  selectedModel: { provider: string; model: string } | null;
  routeState: RouteOptionsState | null;
  providers: ProviderModels[];
};

// Usage is the last event actually reported in this chat, not a running total
// or a remaining quota. Provider/model state may lag after a model switch.
export function ComposerUsage({ usage, selectedModel, routeState, providers }: ComposerUsageProps) {
  const { t } = useLanguage();
  const [open, setOpen] = useState(false);
  if (!usage && !selectedModel) return null;
  const routeMatches = !!selectedModel && routeState?.provider === selectedModel.provider
    && routeState.model === selectedModel.model;
  const exhausted = !!selectedModel && ((routeMatches && routeState?.quota === 'exhausted')
    || providers.some(provider => provider.provider === selectedModel.provider && provider.quotaLocked === true));
  const shown = (value: number | null) => value !== null && Number.isSafeInteger(value) && value >= 0 ? value : '—';
  return <div className="text-xs text-zinc-400">
    <button type="button" aria-expanded={open}
      aria-label={t('Tokens and quota')} onClick={() => setOpen(current => !current)}
      className="inline-flex items-center gap-1 rounded px-1 py-1 text-[11px] text-zinc-500 hover:text-zinc-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-500">
      {t('Tokens and quota')} <ChevronDown aria-hidden="true" className={`size-3 ${open ? 'rotate-180' : ''}`} />
    </button>
    {open && <div className="mt-1 rounded-lg border border-zinc-800 bg-zinc-900/80 px-3 py-2">
      {usage ? <div role="group" aria-label={t('Last reported token usage')} className="space-y-1">
        <p>{t('Last reported token usage')}</p>
        <dl className="flex flex-wrap gap-x-4 gap-y-1">
          <div className="flex gap-1"><dt>{t('Total tokens')}:</dt><dd className="text-zinc-200">{shown(usage.totalTokens)}</dd></div>
          <div className="flex gap-1"><dt>{t('Input tokens')}:</dt><dd className="text-zinc-200">{shown(usage.promptTokens)}</dd></div>
          <div className="flex gap-1"><dt>{t('Output tokens')}:</dt><dd className="text-zinc-200">{shown(usage.completionTokens)}</dd></div>
        </dl>
      </div> : <p>{t('No token usage has been reported.')}</p>}
      {selectedModel && <p className="mt-2">
        {t('Current model quota')}: <span className={exhausted ? 'text-amber-200' : 'text-zinc-300'}>{t(exhausted ? 'Quota exhausted' : 'Quota unknown')}</span>
      </p>}
    </div>}
  </div>;
}
