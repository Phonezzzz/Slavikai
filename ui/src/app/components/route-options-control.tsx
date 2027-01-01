import { useEffect, useState } from 'react';
import { useLanguage } from '../language';
import type {
  ReasoningEffort,
  RouteOptions,
  RouteOptionsState,
  RouteOptionState,
} from '../types';

type RouteOptionsControlProps = {
  state: RouteOptionsState | null;
  busy: boolean;
  saving?: boolean;
  hasModel: boolean;
  onChange: (options: RouteOptions | null) => void;
};

const EFFORTS: Array<{ value: ReasoningEffort | ''; label: string }> = [
  { value: '', label: 'Auto' },
  { value: 'instant', label: 'Instant' },
  { value: 'low', label: 'Low' },
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High' },
  { value: 'max', label: 'Max' },
];

const EMPTY: RouteOptions = {
  reasoning_effort: null,
  thinking_enabled: null,
  reasoning_summary: null,
};

const stateNote = (capability: RouteOptionState, t: (text: string) => string): string => {
  if (capability === 'not_sent') return t('Not sent to this provider');
  if (capability === 'prompt_injected') return t('Via prompt, not a provider parameter');
  if (capability === 'unknown') return t('Support unknown');
  return '';
};

const DISCREPANCY_LABELS: Record<string, string> = {
  effort_requested_but_not_sent: 'Effort is requested but not sent to this provider.',
  thinking_requested_but_not_sent: 'Thinking is requested but not sent to this provider.',
  summary_requested_but_not_sent: 'Summary is requested but not sent to this provider.',
  option_capability_unknown: 'Whether these options reach the provider is unknown.',
};

const nextToggle = (value: boolean | null): boolean | null =>
  value === null ? true : value ? false : null;

const toggleLabel = (value: boolean | null, t: (text: string) => string): string =>
  value === null ? t('Auto') : value ? t('On') : t('Off');

export function RouteOptionsControl({
  state,
  busy,
  saving = false,
  hasModel,
  onChange,
}: RouteOptionsControlProps) {
  const { t } = useLanguage();
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!hasModel) setOpen(false);
  }, [hasModel]);
  const expanded = open && hasModel;
  const requested = state?.requested ?? EMPTY;
  const capabilities = state?.capabilities ?? {
    effort: 'unknown' as RouteOptionState,
    thinking: 'unknown' as RouteOptionState,
    summary: 'unknown' as RouteOptionState,
    effort_default: null,
    summary_default: null,
  };
  const disabled = busy || saving || !hasModel;
  // not_sent blocks enabling an option the provider never receives;
  // clearing an already-requested one stays possible so a model
  // switch cannot trap the session with an unsent request.
  const effortBlocked = capabilities.effort !== 'sent';
  const allowedEfforts = capabilities.effort_levels ?? ['instant', 'low', 'medium', 'high'];
  const deepseek = state?.provider === 'deepseek';
  const thinkingBlocked = ['not_sent', 'unknown'].includes(capabilities.thinking)
    && requested.thinking_enabled === null;
  const summaryBlocked = ['not_sent', 'unknown'].includes(capabilities.summary)
    && requested.reasoning_summary === null;

  const emit = (patch: Partial<RouteOptions>) => {
    const next = { ...requested, ...patch };
    onChange(
      next.reasoning_effort === null
        && next.thinking_enabled === null
        && next.reasoning_summary === null
        ? null
        : next,
    );
  };

  const pill = (
    label: string,
    value: boolean | null,
    capability: RouteOptionState,
    blocked: boolean,
    apply: (next: boolean | null) => void,
  ) => (
    <button
      type="button"
      aria-pressed={value === true}
      aria-label={`${t(label)}: ${toggleLabel(value, t)}`}
      title={stateNote(capability, t) || undefined}
      disabled={disabled || blocked}
      onClick={() => apply(['not_sent', 'unknown'].includes(capability) ? null : nextToggle(value))}
      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-medium transition-colors ${
        value === true
          ? 'bg-zinc-100 text-zinc-950'
          : value === false
            ? 'bg-zinc-800 text-zinc-400'
            : 'bg-zinc-900 text-zinc-300 hover:text-zinc-100'
      } disabled:opacity-50`}
    >
      <span>{t(label)}</span>
      <span className="text-[11px] opacity-70">{toggleLabel(value, t)}</span>
      {capability === 'prompt_injected' ? (
        <span className="text-[11px] opacity-70">{t('via prompt')}</span>
      ) : null}
      {capability === 'not_sent' ? <span className="text-[11px] opacity-70">{t('not sent')}</span> : null}
      {capability === 'unknown' ? (
        <span className="text-[11px] opacity-70">{t('unknown')}</span>
      ) : null}
    </button>
  );

  const effective = state?.effective;
  const effectiveText = state && effective
    ? [
      `${t('Effective')}: ${effective.reasoning_effort ?? t('no effort')}`,
      `${t('Thinking')} ${effective.thinking === 'prompt_injected'
        ? t('via prompt')
        : effective.thinking === 'sent'
          ? effective.thinking_enabled == null ? t('sent') : (effective.thinking_enabled ? t('On') : t('Off')) + ' (' + t('sent') + ')'
          : effective.thinking === 'not_sent'
            ? t('not sent')
            : t('unknown')}`,
      `${t('Summary')} ${effective.reasoning_summary === null
        ? capabilities.summary === 'not_sent' ? t('not sent') : t('unknown')
        : effective.reasoning_summary ? t('On') : t('Off')}`,
    ].join(' · ')
    : null;

  const summaryParts = [
    requested.reasoning_effort ? t(EFFORTS.find((o) => o.value === requested.reasoning_effort)?.label ?? requested.reasoning_effort) : null,
    requested.thinking_enabled !== null ? `${t('Thinking')} ${toggleLabel(requested.thinking_enabled, t)}` : null,
    requested.reasoning_summary !== null ? `${t('Summary')} ${toggleLabel(requested.reasoning_summary, t)}` : null,
  ].filter(Boolean);
  const hasDiscrepancy = Boolean(state && !state.matchesRequest && state.discrepancies.length > 0);
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-1.5" aria-label={t('Route options')}>
      <button type="button" aria-expanded={expanded} disabled={!hasModel}
        title={!hasModel ? t('Select a model first') : undefined}
        onClick={() => setOpen((v) => !v)}
        className={`rounded-full px-2.5 py-1 text-xs font-medium transition-colors ${summaryParts.length || hasDiscrepancy ? 'bg-zinc-800 text-zinc-100' : 'bg-zinc-900 text-zinc-400 hover:text-zinc-100'} disabled:opacity-50`}>
        {summaryParts.length ? summaryParts.join(' · ') : t('Options')}{hasDiscrepancy ? ' !' : ''}
      </button>
      {expanded ? <>
      <label className="inline-flex items-center gap-1.5 text-xs text-zinc-400">
        <span>{t('Effort')}</span>
        <select
          aria-label={t('Reasoning effort')}
          title={stateNote(capabilities.effort, t) || undefined}
          value={requested.reasoning_effort ?? ''}
          disabled={disabled || (effortBlocked && requested.reasoning_effort === null)}
          onChange={(event) => {
            const effort = (event.target.value || null) as ReasoningEffort | null;
            if (effort !== null && (effortBlocked || !allowedEfforts.includes(effort))) return;
            emit({ reasoning_effort: effort, ...(deepseek && effort !== null ? { thinking_enabled: true } : {}) });
          }}
          className="rounded-full border-0 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-200 transition-colors [field-sizing:content] hover:text-zinc-50 disabled:opacity-50"
        >
          {EFFORTS.filter(option => option.value === '' || allowedEfforts.includes(option.value) || option.value === requested.reasoning_effort).map((option) => (
            <option
              key={option.label}
              value={option.value}
              disabled={option.value !== '' && (effortBlocked || !allowedEfforts.includes(option.value))}
            >
              {t(option.label)}{deepseek && option.value === 'medium' ? ' (= ' + t('High') + ')' : ''}
            </option>
          ))}
        </select>
        {capabilities.effort === 'unknown' ? (
          <span className="text-[11px] text-zinc-500">{t('unknown')}</span>
        ) : null}
        {capabilities.effort === 'not_sent' ? (
          <span className="text-[11px] text-zinc-500">{t('not sent')}</span>
        ) : null}
      </label>
      {pill('Thinking', requested.thinking_enabled, capabilities.thinking, thinkingBlocked,
        (next) => emit({ thinking_enabled: next }))}
      {pill('Summary', requested.reasoning_summary, capabilities.summary, summaryBlocked,
        (next) => emit({ reasoning_summary: next }))}
      {state && !state.matchesRequest && state.discrepancies.length > 0 ? (
        <span role="status" className="w-full text-[11px] leading-4 text-amber-200">
          {state.discrepancies
            .map((item) => t(DISCREPANCY_LABELS[item] ?? item))
            .join(' ')}
          {effectiveText ? ` ${effectiveText}.` : ''}
        </span>
      ) : effectiveText ? (
        <span className="w-full text-[11px] leading-4 text-zinc-500">{effectiveText}.</span>
      ) : null}
      {state?.provider?.startsWith('chatgpt-plan-') && effortBlocked ? (
        <span className="w-full text-[11px] leading-4 text-zinc-500">
          {t('Instant is not offered to this client by the provider.')}
        </span>
      ) : null}
      {state?.fallbackEnabled ? (
        <span className="w-full text-[11px] leading-4 text-zinc-500">
          {t('Fallback')}: {state.fallbackRoutes
            .map((route) => `${route.provider}/${route.model}`)
            .join(' → ')}
        </span>
      ) : null}
      </> : hasDiscrepancy ? (
        <span role="status" className="text-[11px] text-amber-200">
          {state!.discrepancies.map((item) => t(DISCREPANCY_LABELS[item] ?? item)).join(' ')}
        </span>
      ) : null}
    </div>
  );
}
