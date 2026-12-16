import type { UiDecision } from './types';

export type DecisionDisplayState = {
  decision: UiDecision | null;
  isPending: boolean;
  isExecuting: boolean;
  isUnreadable: boolean;
  isBlocking: boolean;
  shouldRender: boolean;
  busy: boolean;
  error: string | null;
};

export const getDecisionDisplayState = (
  decision: UiDecision | null | undefined,
  busy = false,
  error: string | null = null,
): DecisionDisplayState => {
  const nextDecision = decision ?? null;
  const isPending = nextDecision?.status === 'pending';
  // An approved decision that is executing is still a live fact: it stays
  // visible (without answer buttons) instead of vanishing on approval.
  const isExecuting = nextDecision?.status === 'executing';
  // A decision the client could not parse still exists on the server and
  // may be waiting for an answer: render it and keep the composer blocked
  // (fail-closed) instead of letting it vanish.
  const isUnreadable = nextDecision?.status === 'unknown' || nextDecision?.unreadable === true;
  // E02-T04: отмена run по второму дедлайну ручного входа видна в UI как
  // expired user_auth decision (без кнопок), а не исчезает молча.
  const isExpiredUserAuth =
    nextDecision?.status === 'expired' && nextDecision.decision_type === 'user_auth';
  return {
    decision: nextDecision,
    isPending,
    isExecuting,
    isUnreadable,
    isBlocking: isUnreadable || (isPending && nextDecision.blocking === true),
    shouldRender: isPending || isExecuting || isUnreadable || isExpiredUserAuth,
    busy,
    error,
  };
};
