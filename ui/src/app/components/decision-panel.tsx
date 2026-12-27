import { useEffect, useMemo, useState } from 'react';
import { Check, ChevronDown, Pencil, X } from 'lucide-react';

import { formatUpdatedAtLabel } from '../session-payload';
import type { DecisionOptionRisk, DecisionRespondChoice, UiDecision } from '../types';

const riskLabels: Record<DecisionOptionRisk, string> = {
  low: 'риск низкий',
  medium: 'риск средний',
  high: 'риск высокий',
  unknown: 'риск неизвестен',
};

type DecisionPanelProps = {
  decision: UiDecision;
  busy: boolean;
  error: string | null;
  onRespond: (
    choice: DecisionRespondChoice,
    editedPayload?: Record<string, unknown> | null,
  ) => Promise<void> | void;
};

export function DecisionPanel({ decision, busy, error, onRespond }: DecisionPanelProps) {
  const isMemorySave = decision.decision_type === 'memory_save';
  // E02-T04: run ждёт ручного входа (NEEDS_USER_AUTH); окно Chromium — на мониторе ПК.
  const isUserAuth = decision.decision_type === 'user_auth';
  // Отмена run после окна retry: decision expired, кнопок больше нет.
  const isExpired = decision.status === 'expired';
  const isUnreadable = decision.status === 'unknown' || decision.unreadable === true;
  const isExecuting = decision.status === 'executing';
  // Answer options the client could not fully read (or none at all on a
  // pending decision) must not silently narrow the choice: responding
  // is fail-closed and the gap is shown instead of a dead end.
  const optionsUnreadable = decision.status === 'pending'
    && (decision.optionsUnreadable === true || decision.options.length === 0);
  // The blocking label states only what the composer actually does in
  // this state: pending+blocking and unreadable lock it; an answered
  // (executing) or expired decision no longer blocks anything.
  const blockingLabel = isUnreadable
    ? 'Отправка заблокирована, пока решение не прояснится'
    : isExecuting
      ? 'Ответ уже дан'
      : isExpired
        ? 'Решение истекло'
        : decision.blocking
          ? 'Блокирует отправку до ответа'
          : 'Не блокирует отправку';
  const freshness = formatUpdatedAtLabel(decision.updated_at);
  const userAuthExpiresAt = isUserAuth && typeof decision.proposed_action?.attempt_expires_at === 'string'
    ? decision.proposed_action.attempt_expires_at
    : null;
  const proposedMemoryText = isMemorySave && typeof decision.proposed_action?.text === 'string'
    ? decision.proposed_action.text
    : '';
  const initialEditValue = isMemorySave
    ? proposedMemoryText
    : JSON.stringify(decision.proposed_action ?? {}, null, 2);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [editMode, setEditMode] = useState(false);
  const [editAction, setEditAction] = useState<
    'edit_and_approve' | 'edit_plan' | 'edit_and_confirm'
  >('edit_and_approve');
  const [editValue, setEditValue] = useState<string>(initialEditValue);
  const [editError, setEditError] = useState<string | null>(null);
  const memoryClaimLabels = useMemo(
    () => (
      Array.isArray(decision.proposed_action?.claims)
        ? decision.proposed_action.claims.flatMap((claim) => {
          if (!claim || typeof claim !== 'object' || Array.isArray(claim)) return [];
          const summary = 'summary_text' in claim ? claim.summary_text : null;
          const stableKey = 'stable_key' in claim ? claim.stable_key : null;
          const label = typeof summary === 'string' && summary.trim()
            ? summary.trim() : typeof stableKey === 'string' ? stableKey.trim() : '';
          const value = 'value_json' in claim ? JSON.stringify(claim.value_json) : null;
          return label ? [{ label, value }] : [];
        })
        : []
    ),
    [decision.proposed_action],
  );

  useEffect(() => {
    setDetailsOpen(false);
    setEditMode(false);
    setEditValue(initialEditValue);
    setEditError(null);
  }, [decision.id, initialEditValue]);

  const supportsEdit = useMemo(() => {
    return decision.options.some(
      (option) => (
        option.action === 'edit_and_approve'
        || option.action === 'edit_plan'
        || option.action === 'edit_and_confirm'
      ),
    );
  }, [decision.options]);

  const handleApplyEdit = () => {
    if (editAction === 'edit_and_confirm') {
      const text = editValue;
      if (!text.trim()) {
        setEditError('Текст для Memory не может быть пустым.');
        return;
      }
      setEditError(null);
      void onRespond(editAction, { text });
      setEditMode(false);
      return;
    }
    try {
      const parsed = JSON.parse(editValue) as unknown;
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        setEditError('Редактирование требует JSON-объект.');
        return;
      }
      setEditError(null);
      void onRespond(editAction, parsed as Record<string, unknown>);
      setEditMode(false);
    } catch {
      setEditError('Некорректный JSON.');
    }
  };

  return (
    <div className="px-4 py-2">
      <div className="mx-auto w-full max-w-3xl rounded-2xl border border-zinc-800 bg-zinc-900 px-4 py-3">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <h3 className="text-sm font-semibold text-zinc-200">
              {isUnreadable
                ? 'Решение есть, но нечитаемо'
                : isExpired
                  ? 'Вход не выполнен'
                  : isExecuting
                    ? 'Подтверждено, выполняется'
                    : isUserAuth
                      ? 'Нужен ручной вход'
                      : 'Требуется подтверждение'}
            </h3>
            <p className="mt-1 text-xs text-zinc-400">
              {isExpired
                ? 'Время для входа истекло, запуск отменён. Начни задачу заново.'
                : decision.summary}
            </p>
            <p className="mt-1 text-xs text-zinc-400">Причина: {decision.reason}</p>
            <p className="mt-1 text-xs text-zinc-400">
              {blockingLabel}
              {freshness ? ` · ${freshness}` : ''}
            </p>
            {optionsUnreadable && !isExpired && !isUnreadable ? (
              <p role="alert" className="mt-1 text-xs text-amber-200">
                Варианты ответа нечитаемы: сервер прислал неполный список, ответить из интерфейса нельзя.
              </p>
            ) : null}
            {!isExpired && userAuthExpiresAt ? (
              <p className="mt-1 text-xs text-zinc-400">
                Окно открыто до: {new Date(userAuthExpiresAt).toLocaleTimeString()}
              </p>
            ) : null}
          </div>
          <button
            type="button"
            onClick={() => setDetailsOpen((prev) => !prev)}
            className="inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-1 text-xs text-zinc-500 transition-colors duration-150 hover:bg-zinc-800 hover:text-zinc-300"
            title="Show details"
            aria-label="Show details"
          >
            <span>Details</span>
            <ChevronDown className={`h-3.5 w-3.5 transition-transform ${detailsOpen ? 'rotate-180' : ''}`} />
          </button>
        </div>

        {detailsOpen ? (
          <div className="mt-3 rounded-xl bg-zinc-950/60 p-3">
            <pre className="overflow-auto text-[11px] leading-relaxed text-zinc-300">
              {JSON.stringify(decision.proposed_action ?? {}, null, 2)}
            </pre>
          </div>
        ) : null}

        {isMemorySave ? (
          <div className="mt-3 rounded-xl bg-zinc-950/60 p-3">
            <div className="text-xs font-medium text-zinc-300">Будет сохранено</div>
            <p className="mt-1 whitespace-pre-wrap text-sm text-zinc-200">
              {proposedMemoryText}
            </p>
            {memoryClaimLabels.length > 0 ? (
              <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-zinc-400">
                {memoryClaimLabels.map(({ label, value }, index) => (
                  <li key={`${index}-${label}`}>
                    {label}
                    {value !== null ? <pre className="whitespace-pre-wrap break-all">{value}</pre> : null}
                  </li>
                ))}
              </ul>
            ) : null}
          </div>
        ) : null}

        {supportsEdit && editMode ? (
          <div className="mt-3 space-y-2">
            <textarea
              value={editValue}
              onChange={(event) => setEditValue(event.target.value)}
              rows={isMemorySave ? 4 : 6}
              className={`w-full rounded-xl border-0 bg-zinc-950/60 px-3 py-2 text-zinc-200 outline-none ring-1 ring-zinc-800 focus:ring-zinc-700 ${isMemorySave ? 'text-sm' : 'font-mono text-[12px]'}`}
              disabled={busy}
            />
            {editError ? <p className="text-xs text-rose-300">{editError}</p> : null}
          </div>
        ) : null}

        {error ? <p className="mt-3 text-xs text-rose-300">{error}</p> : null}

        {!isExpired && !isUnreadable && !isExecuting && !optionsUnreadable ? (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          {decision.options.map((option) => {
            const action = option.action;
            const isEditAction = action === 'edit_and_approve'
              || action === 'edit_plan'
              || action === 'edit_and_confirm';
            const baseClass =
              action === 'approve_once'
              || action === 'approve_session'
              || action === 'always_allow'
              || action === 'confirm'
                ? 'bg-zinc-100 text-zinc-900 hover:bg-white'
                : 'bg-zinc-800 text-zinc-300 hover:bg-zinc-700';
            const icon = action === 'reject' || action === 'abort'
              ? <X className="h-3.5 w-3.5" />
              : isEditAction
                ? <Pencil className="h-3.5 w-3.5" />
                : <Check className="h-3.5 w-3.5" />;
            const onClick = () => {
              if (isEditAction) {
                setEditAction(action);
                if (editMode && editAction === action) {
                  handleApplyEdit();
                  return;
                }
                setEditMode(true);
                return;
              }
              void onRespond(action as DecisionRespondChoice, null);
            };
            return (
              <button
                key={option.id}
                type="button"
                onClick={onClick}
                disabled={busy}
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-50 ${baseClass}`}
                title={option.title}
                aria-label={option.title}
              >
                {icon}
                <span>
                  {isEditAction && editMode && editAction === action ? 'Apply edit' : option.title}
                </span>
                <span className="opacity-75">({riskLabels[option.risk]})</span>
              </button>
            );
          })}
        </div>
        ) : null}
      </div>
    </div>
  );
}
