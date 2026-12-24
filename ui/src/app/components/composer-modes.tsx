import { useLanguage } from '../language';
import type { KnownSessionMode, ModeTransitionsContract, SessionMode, UiDecision } from '../types';
import { TargetStateNotice } from './target-state';

const MODE_LABELS: Record<KnownSessionMode, string> = {
  ask: 'Discuss',
  auto: 'Agent',
  plan: 'Plan',
  act: 'Plan execution',
  desktop: 'This computer',
};

type ComposerModesProps = {
  sessionId: string | null;
  mode: SessionMode;
  transitions: ModeTransitionsContract | null;
  busy: boolean;
  decision?: UiDecision | null;
  onChangeMode: (mode: KnownSessionMode) => Promise<void>;
};

export function ComposerModes({ sessionId, mode, transitions, busy, decision = null, onChangeMode }: ComposerModesProps) {
  const { t } = useLanguage();
  const decisionBlocking = decision?.status === 'unknown' || decision?.unreadable === true
    || (decision?.blocking === true
      && (decision.status === 'pending' || decision.status === 'executing'));
  // A mode change from another tab can arrive (SSE session.workflow)
  // without a fresh transitions snapshot; a stale snapshot whose
  // currentMode no longer matches must not drive the environment or
  // permissions until a fresh pair arrives.
  const fresh = transitions && transitions.currentMode === mode ? transitions : null;
  const disabled = !sessionId || busy || decisionBlocking || !fresh;
  const environment = mode === 'unknown' ? 'unknown' : fresh?.presentation.target ?? (mode === 'desktop' ? 'computer' : 'chat');
  const reason = (target: KnownSessionMode) => fresh?.targets[target]?.message
    ?? fresh?.targets[target]?.reasonCode ?? undefined;
  return <div className="flex flex-wrap items-center gap-1.5" aria-label={t("Working mode")}>
    <div className="inline-flex items-center rounded-full bg-zinc-900 p-0.5" role="group" aria-label={t("Chat mode")}>
      {(['ask', 'auto', 'plan'] as const).map((target) => <button
        key={target} type="button" aria-pressed={mode === target}
        title={environment === 'computer' ? t('Select the Chat environment to use chat modes.') : reason(target)}
        disabled={disabled || environment === 'computer' || !fresh?.targets[target]?.allowed}
        onClick={() => { void onChangeMode(target); }}
        className={`rounded-full px-2.5 py-1 text-xs font-medium transition-colors duration-150 ${mode === target
          ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-200'} disabled:opacity-50`}
      >{t(MODE_LABELS[target])}</button>)}
    </div>
    <label className="inline-flex items-center gap-1.5 text-xs text-zinc-400">
      <span className="sr-only">{t("Working environment")}</span>
      <select aria-label={t("Working environment")} value={environment} disabled={disabled}
        onChange={(event) => { void onChangeMode(event.target.value === 'computer' ? 'desktop' : 'ask'); }}
        className="max-w-full rounded-full border-0 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-300 transition-colors duration-150 [field-sizing:content] hover:text-zinc-100 disabled:opacity-50">
        {environment === 'unknown' ? <option value="unknown" disabled>{t("Unknown")}</option> : null}
        <option value="chat" disabled={environment !== 'chat' && !fresh?.targets.ask.allowed}>{t("Chat")}</option>
        <option value="computer" disabled={environment !== 'computer' && !fresh?.targets.desktop.allowed}>{t("This computer")}</option>
      </select>
    </label>
    {mode === 'act' ? <span className="text-xs text-zinc-400">{t("Plan execution")}</span> : null}
    {mode === 'unknown' ? <p className="w-full text-xs text-amber-200">
      {t("Status unknown: mode transitions are unavailable until the server reports a valid state.")}
    </p> : null}
    {environment === 'computer' ? <p className="w-full text-xs text-amber-200">
      {t("Actions on this computer follow its access rules and approvals.")}
    </p> : null}
    {environment === 'computer' ? <TargetStateNotice /> : null}
    {environment === 'computer' && fresh && !fresh.targets.ask.allowed && reason('ask')
      ? <p className="w-full text-xs text-zinc-400">{reason('ask')}</p> : null}
  </div>;
}
