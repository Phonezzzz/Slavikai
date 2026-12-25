import { useLanguage } from '../language';
import type { ProviderModels } from '../types';

type PlanQuotaBannerProps = {
  lockedProviders: ProviderModels[];
  onClearLock: (provider: string) => void;
};

// Honest quota pause: the provider proved the limit is exhausted
// but reports no remainder/reset, so none is shown. No Instant
// lane is promised and nothing switches provider automatically;
// other providers stay available by explicit picker choice, and
// the lock clears only by the user's manual decision.
export function PlanQuotaBanner({ lockedProviders, onClearLock }: PlanQuotaBannerProps) {
  const { t } = useLanguage();
  if (lockedProviders.length === 0) return null;
  return (
    <div
      role="status"
      className="mb-2 flex w-full flex-wrap items-center gap-x-3 gap-y-1 rounded-xl bg-zinc-900 px-3 py-2 text-xs leading-5 text-amber-100 ring-1 ring-zinc-800"
    >
      <span>
        {t('ChatGPT plan limit exhausted. The provider does not report the remainder or reset time; check ChatGPT Usage. Other providers remain available by explicit choice.')}
      </span>
      <a
        href="https://chatgpt.com/#settings/Usage"
        target="_blank"
        rel="noreferrer"
        className="font-medium text-zinc-100 underline decoration-zinc-500 underline-offset-2 hover:text-white"
      >
        {t('Check ChatGPT Usage')}
      </a>
      {lockedProviders.map((item) => (
        <button
          key={item.provider}
          type="button"
          onClick={() => onClearLock(item.provider)}
          className="rounded-full bg-zinc-800 px-2.5 py-1 font-medium text-zinc-200 transition-colors hover:bg-zinc-700"
        >
          {t('Unlock manually')}
          {lockedProviders.length > 1 ? ` · ${item.displayName ?? item.provider}` : ''}
        </button>
      ))}
    </div>
  );
}
