import { Check, ChevronDown, ChevronRight, LoaderCircle, Lock, Play, Server } from 'lucide-react';
import { motion } from 'motion/react';
import { useEffect, useRef, useState } from 'react';
import { useLanguage } from '../language';
import { chatGptPlanOrdinal, isChatGptPlanProvider } from '../session-payload';
import type { ProviderModels } from '../types';

type SessionModelPickerProps = {
  sessionId: string | null;
  modelLabel: string;
  providerModels: ProviderModels[];
  selectedModelValue: string | null;
  modelsLoading?: boolean;
  savingModel?: boolean;
  openRequest?: number;
  onOpenModelSettings?: () => void;
  onLoadProviderModels: (provider: string) => Promise<ProviderModels | null>;
  onStartLocalOllama: () => Promise<ProviderModels | null>;
  onSelectModel: (provider: string, model: string) => void;
  onClearPlanQuotaLock?: (provider: string) => Promise<void> | void;
};

const PROVIDER_ORDER = ['local', 'xai', 'inception', 'deepseek', 'openrouter'];
const PROVIDER_LABELS: Record<string, string> = {
  local: 'Local',
  xai: 'xAI',
  inception: 'Inception',
  deepseek: 'DeepSeek',
  openrouter: 'OpenRouter',
};

const sortProviders = (items: ProviderModels[]): ProviderModels[] => {
  return [...items].sort((left, right) => {
    const leftIndex = PROVIDER_ORDER.indexOf(left.provider);
    const rightIndex = PROVIDER_ORDER.indexOf(right.provider);
    const normalizedLeft = leftIndex === -1 ? PROVIDER_ORDER.length : leftIndex;
    const normalizedRight = rightIndex === -1 ? PROVIDER_ORDER.length : rightIndex;
    if (normalizedLeft !== normalizedRight) {
      return normalizedLeft - normalizedRight;
    }
    return left.provider.localeCompare(right.provider);
  });
};

const compactStatusText = (value: string): string => {
  const normalized = value.replace(/\s+/g, ' ').trim();
  if (normalized.length <= 96) {
    return normalized;
  }
  return `${normalized.slice(0, 93)}...`;
};

export function SessionModelPicker({ sessionId, modelLabel, providerModels, selectedModelValue,
  modelsLoading = false, savingModel = false, onLoadProviderModels, onStartLocalOllama, onSelectModel,
  onClearPlanQuotaLock, openRequest, onOpenModelSettings,
}: SessionModelPickerProps) {
  const { t } = useLanguage();
  const [open, setOpen] = useState(false);
  const [requestedSelection, setRequestedSelection] = useState(false);
  const lastOpenRequest = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (!openRequest || openRequest === lastOpenRequest.current) return;
    lastOpenRequest.current = openRequest;
    if (sessionId && !selectedModelValue) {
      setRequestedSelection(true);
      setOpen(true);
    }
  }, [openRequest, sessionId, selectedModelValue]);
  const [search, setSearch] = useState('');
  const [status, setStatus] = useState<string | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const [activeProvider, setActiveProvider] = useState<string | null>(null);
  const [manualModelId, setManualModelId] = useState('');
  const [loadedProviders, setLoadedProviders] = useState<Set<string>>(() => new Set());
  const [startingOllama, setStartingOllama] = useState(false);
  const [clearingProvider, setClearingProvider] = useState<string | null>(null);
  const clearingProviderRef = useRef<string | null>(null);
  const [recoveryError, setRecoveryError] = useState<{ provider: string; message: string } | null>(null);

  const sortedProviders = sortProviders(providerModels);
  const currentProvider = sortedProviders.find((item) => item.provider === activeProvider)
    ?? sortedProviders.find((item) => selectedModelValue?.startsWith(`${item.provider}::`))
    ?? sortedProviders[0] ?? null;
  const currentProviderName = currentProvider?.provider ?? null;
  const currentProviderIsPlan = isChatGptPlanProvider(currentProviderName);
  const currentProviderQuotaLocked = currentProviderIsPlan && currentProvider?.quotaLocked === true;
  const selectedPlanPaused = sortedProviders.some(item => isChatGptPlanProvider(item.provider)
    && item.quotaLocked === true && selectedModelValue?.startsWith(`${item.provider}::`));
  const currentProviderLoaded =
    currentProviderName !== null && loadedProviders.has(currentProviderName);
  const currentProviderError = currentProvider?.error ?? null;
  const query = search.trim().toLowerCase();
  const currentProviderModels = (currentProvider?.models ?? []).filter((model) =>
    model.toLowerCase().includes(query) || currentProvider?.modelDisplayNames?.get(model)?.toLowerCase().includes(query));
  const manualModelAllowed = !modelsLoading && currentProviderName?.startsWith('custom-')
    && (currentProvider?.status === 'models_unavailable' || currentProvider?.status === 'provider_unavailable');

  useEffect(() => {
    if (!open) return;
    const dismiss = (event: PointerEvent) => {
      if (event.target instanceof Node && !rootRef.current?.contains(event.target)) setOpen(false);
    };
    const close = () => setOpen(false);
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { setOpen(false); triggerRef.current?.focus(); }
    };
    document.addEventListener('pointerdown', dismiss);
    document.addEventListener('keydown', onKeyDown);
    window.addEventListener('resize', close);
    return () => {
      document.removeEventListener('pointerdown', dismiss);
      document.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('resize', close);
    };
  }, [open]);
  const handleOpenProvider = async (provider: string) => {
    setActiveProvider(provider);
    setManualModelId('');
    setSearch('');
    setStatus(null);
    try {
      const loaded = await onLoadProviderModels(provider);
      if (loaded) {
        setLoadedProviders((current) => {
          const next = new Set(current);
          next.add(provider);
          return next;
        });
      } else if (isChatGptPlanProvider(provider)) {
        setStatus('The model catalog for this ChatGPT account is unavailable.');
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : `Failed to load ${provider} models.`;
      setStatus(message);
    }
  };

  const handleStartLocalOllama = async () => {
    setStartingOllama(true);
    setStatus(null);
    setActiveProvider('local');
    try {
      const loaded = await onStartLocalOllama();
      if (loaded) {
        setLoadedProviders((current) => {
          const next = new Set(current);
          next.add('local');
          return next;
        });
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to start Local Ollama.';
      setStatus(message);
    } finally {
      setStartingOllama(false);
    }
  };

  const handleClearLocalPause = async (provider: string) => {
    if (!onClearPlanQuotaLock || clearingProviderRef.current !== null
      || !isChatGptPlanProvider(provider) || !providerModels.some(item => item.provider === provider && item.quotaLocked === true)) return;
    clearingProviderRef.current = provider;
    setClearingProvider(provider);
    setRecoveryError(null);
    try {
      await onClearPlanQuotaLock(provider);
    } catch (error) {
      setRecoveryError({ provider, message: error instanceof Error ? error.message : 'Local plan pause could not be cleared.' });
    } finally {
      clearingProviderRef.current = null;
      setClearingProvider(null);
    }
  };

  const handleSelectModel = (provider: string, model: string) => {
    onSelectModel(provider, model);
    setOpen(false);
    triggerRef.current?.focus();
  };

  const anchor = triggerRef.current?.getBoundingClientRect();
  return <div ref={rootRef} className="relative min-w-0" onKeyDown={(event) => {
    if (event.key === 'Escape') { setOpen(false); triggerRef.current?.focus(); }
  }}>
    <button ref={triggerRef} type="button" disabled={!sessionId || savingModel} aria-expanded={open}
      aria-label={t("Select model")} onClick={() => { setRequestedSelection(false); setOpen((value) => !value); }}
      title={savingModel ? t('Saving...') : modelLabel}
      className="inline-flex max-w-[240px] items-center gap-1.5 rounded-full bg-zinc-800/60 px-2.5 py-1 text-xs font-medium text-zinc-200 transition-colors hover:bg-zinc-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-500 disabled:opacity-50">
      <span className="truncate">{modelLabel}</span>
      {selectedPlanPaused ? <span className="shrink-0 inline-flex items-center gap-1 text-[10px] text-amber-200">
        <Lock aria-hidden="true" className="size-3" />{t('Quota exhausted')}
      </span> : null}
      <ChevronDown aria-hidden="true" className={`size-3.5 shrink-0 text-zinc-400 transition-transform ${open ? 'rotate-180' : ''}`} />
    </button>
    {open ? <motion.div role="region" aria-label={t("Model selection")} initial={{ opacity: 0, y: 4, scale: 0.99 }} animate={{ opacity: 1, y: 0, scale: 1 }} transition={{ duration: 0.16, ease: 'easeOut' }}
      style={{
        left: Math.max(16, Math.min(anchor?.left ?? 16, window.innerWidth - 496)),
        bottom: window.innerHeight - (anchor?.top ?? window.innerHeight) + 8,
        maxHeight: Math.max(80, Math.min(window.innerHeight * 0.6, (anchor?.top ?? 96) - 16)),
      }}
      className="fixed z-50 w-[min(480px,calc(100vw-32px))] overflow-auto rounded-2xl bg-zinc-900 p-3 shadow-2xl shadow-black/50 ring-1 ring-zinc-800/60">
      <div className="space-y-2">
        {requestedSelection && !selectedModelValue ? <p role="alert" className="text-xs text-zinc-200">{t("Please select a model first.")}</p> : null}
        <div className="rounded-xl bg-zinc-950/40 p-2">
          {selectedModelValue ? <div className="mb-2 text-[11px] text-zinc-500">{modelLabel}</div> : null}
          <input autoFocus type="search" aria-label={t("Search models")} placeholder={t("Search models")}
            value={search} onChange={(event) => setSearch(event.target.value)}
            className="mb-2 w-full rounded-lg border border-transparent bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100 outline-none transition-colors placeholder:text-zinc-500 focus:border-zinc-700" />
          <div className="grid grid-cols-[120px_1fr] gap-2">
            <div className="space-y-1">
              {sortedProviders.map((provider) => {
                const isActive = provider.provider === currentProviderName;
                const ordinal = chatGptPlanOrdinal(provider.provider, providerModels);
                const providerLabel = provider.displayName ?? PROVIDER_LABELS[provider.provider] ?? provider.provider;
                const label = ordinal === null ? providerLabel : `#${ordinal} · ${providerLabel}`;
                return (
                  <button
                    key={provider.provider}
                    type="button"
                    onClick={() => {
                      void handleOpenProvider(provider.provider);
                    }}
                    disabled={modelsLoading || savingModel || !sessionId}
                    className={`flex w-full items-center justify-between rounded-lg px-2 py-2 text-left text-xs transition-colors ${
                      isActive
                        ? 'bg-zinc-800 text-zinc-50'
                        : 'bg-transparent text-zinc-400 hover:bg-zinc-800/70 hover:text-zinc-200'
                    } disabled:opacity-50`}
                  >
                    <span className="inline-flex min-w-0 items-center gap-1.5">
                      <Server className="h-3.5 w-3.5 shrink-0" />
                      <span className="truncate" title={label}>{label}</span>
                    </span>
                    {isChatGptPlanProvider(provider.provider) && provider.quotaLocked === true
                      ? <Lock aria-label={t('Quota exhausted')} className="h-3 w-3 shrink-0 text-amber-200" />
                      : <ChevronRight className="h-3 w-3 shrink-0 text-zinc-500" />}
                  </button>
                );
              })}
            </div>

            <div className="min-h-[150px] rounded-xl bg-zinc-900/50 p-2">
              {currentProviderName === 'local' && (currentProvider?.models.length ?? 0) === 0 ? (
                <div className="flex h-full min-h-[132px] flex-col justify-center gap-2">
                  <button type="button" onClick={() => { void handleOpenProvider('local'); }}
                    disabled={startingOllama || modelsLoading || savingModel || !sessionId}
                    className="rounded-lg bg-zinc-800 px-3 py-2 text-xs text-zinc-100 hover:bg-zinc-700 disabled:opacity-50">
                    {t('Check local models')}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      void handleStartLocalOllama();
                    }}
                    disabled={startingOllama || modelsLoading || savingModel || !sessionId}
                    className="inline-flex items-center justify-center gap-2 rounded-lg border border-zinc-700/60 bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-100 transition-colors hover:bg-zinc-700 disabled:opacity-50"
                  >
                    {startingOllama ? (
                      <LoaderCircle className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Play className="h-3.5 w-3.5" />
                    )}
                    {t("Start Local Ollama")}
                  </button>
                  <div className="text-[11px] leading-4 text-zinc-500">
                    {t("Local models become selectable after Ollama responds with a model list.")}
                  </div>
                </div>
              ) : null}

              {!currentProviderName ? <p className="text-xs text-zinc-400">{t(modelsLoading ? 'Loading models...' : 'No model connections are available.')}</p> : null}
              {currentProviderName && currentProviderName !== 'local'
              && !currentProviderQuotaLocked
              && !currentProviderLoaded
              && currentProvider?.status !== 'ready'
              && (currentProvider?.models.length ?? 0) === 0
              && !currentProviderError ? (
                <div className="flex h-full min-h-[132px] items-center justify-center text-xs text-zinc-500">
                  {t("Select provider to load its models.")}
                </div>
              ) : null}

              {currentProviderQuotaLocked ? (
                <div className="mb-2 text-xs leading-5 text-amber-200">
                  <p role="status">{t('Plan quota exhausted. Reset time is unknown.')}</p>
                  <details className="mt-1 text-zinc-400">
                    <summary className="cursor-pointer hover:text-zinc-200">{t('Plan recovery')}</summary>
                    <p className="mt-1">{t('Clearing the local pause does not verify quota or entitlement.')}</p>
                    <a href="https://chatgpt.com/#settings/Usage" target="_blank" rel="noreferrer"
                      className="block text-zinc-200 underline underline-offset-2">{t('Check ChatGPT Usage')}</a>
                    {onClearPlanQuotaLock && currentProviderName ? (
                      <button type="button" disabled={clearingProvider !== null || modelsLoading || savingModel || !sessionId}
                        onClick={() => { void handleClearLocalPause(currentProviderName); }}
                        className="mt-1 rounded-lg bg-zinc-800 px-2 py-1 text-left font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-50">
                        {t('Clear local pause after checking availability')}
                      </button>
                    ) : null}
                  </details>
                  {recoveryError?.provider === currentProviderName
                    ? <p role="alert" className="mt-1">{t(recoveryError.message)}</p> : null}
                </div>
              ) : null}

              {currentProviderError ? (
                <div className="text-xs leading-5 text-amber-200">
                  {compactStatusText(t(currentProviderError))}
                </div>
              ) : null}

              {currentProviderIsPlan && !currentProviderQuotaLocked && currentProviderLoaded && !status && !currentProviderError
              && (currentProvider?.models.length ?? 0) === 0 ? (
                <p className="text-xs text-zinc-400">{t("No models are available for this ChatGPT account.")}</p>
              ) : null}
              {currentProviderName && currentProviderName !== 'local' && !currentProviderIsPlan
                && !modelsLoading && !currentProviderError && !manualModelAllowed
                && (currentProviderLoaded || currentProvider?.status === 'ready') && (currentProvider?.models.length ?? 0) === 0
                ? <p className="text-xs text-zinc-400">{t('No models are available for this connection.')}</p> : null}
              {search.trim() && currentProviderModels.length === 0 && (currentProvider?.models.length ?? 0) > 0
                ? <p className="text-xs text-zinc-400">{t("No models found.")}</p> : null}
              {currentProviderModels.length > 0 ? (
                <div className="max-h-56 space-y-1 overflow-y-auto pr-1" data-scrollbar="auto">
                  {currentProviderModels.map((model) => {
                    const value = `${currentProviderName}::${model}`;
                    const selected = selectedModelValue === value;
                    const label = currentProvider?.modelDisplayNames?.get(model) ?? model;
                    return (
                      <button
                        key={value}
                        type="button"
                        onClick={() => {
                          if (currentProviderName) {
                            handleSelectModel(currentProviderName, model);
                          }
                        }}
                        disabled={savingModel || !sessionId || currentProviderQuotaLocked || (currentProviderIsPlan && (modelsLoading || status !== null))}
                        title={label === model ? model : `${label} (${model})`}
                        className={`flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-xs transition-colors ${
                          selected
                            ? 'bg-zinc-100 font-medium text-zinc-950'
                            : 'bg-transparent text-zinc-300 hover:bg-zinc-800'
                        } disabled:opacity-50`}
                      >
                        <span className="block truncate">{label}</span>
                        {selected ? <Check aria-hidden="true" className="size-3.5 shrink-0" /> : null}
                      </button>
                    );
                  })}
                </div>
              ) : null}
              {manualModelAllowed ? (
                <div className="mt-2 flex gap-2">
                  <input
                    aria-label={t("Manual model ID")}
                    placeholder={t("Enter model ID")}
                    value={manualModelId}
                    onChange={(event) => setManualModelId(event.target.value)}
                    className="min-w-0 flex-1 rounded-lg border border-transparent bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100 outline-none transition-colors placeholder:text-zinc-500 focus:border-zinc-700"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      if (currentProviderName && manualModelId.trim()) handleSelectModel(currentProviderName, manualModelId.trim());
                    }}
                    disabled={savingModel || !sessionId || !manualModelId.trim()}
                    className="rounded-lg bg-zinc-100 px-2.5 py-1.5 text-xs font-medium text-zinc-950 transition-colors hover:bg-white disabled:opacity-50"
                  >
                    {t("Set")}
                  </button>
                </div>
              ) : null}
            </div>
          </div>
        </div>
      </div>
      {onOpenModelSettings ? <button type="button" className="mt-2 rounded-lg px-2 py-1 text-xs text-zinc-300 hover:bg-zinc-800" onClick={() => { setOpen(false); onOpenModelSettings(); }}>{t("Configure model connections")}</button> : null}
      {status ? <p role="alert" className="mt-2 text-xs text-amber-200">{t(status)}</p> : null}
    </motion.div> : null}
  </div>;
}
