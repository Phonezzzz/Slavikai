import { formatUpdatedAtLabel } from './session-payload';

// Honest reading of the server target-state fact (GET
// the target-state endpoint): what is actually known about the computer
// (bridge) and browser targets, nothing invented on the client.
//
// The bridge fact is the server's read-only stop-registry read. A
// "known" answer proves the daemon answered that read at `read_at`;
// it does not prove desktop control readiness or capabilities, so
// the wording claims only the answer and the desktop-registry
// unconfirmed-stop count. Host-process stops live in a separate
// registry this read does not cover, so the wording must not
// claim their absence. Absent means the payload carries no fact at all (older
// server): assert nothing. Present but unreadable is unknown,
// never a clean state. The browser fact is the server's read-only
// session/lease projection for the caller's own profile (seam:
// docs/refinement/interaction-e06-browser-state-seam.md), scoped to
// that server process: absent/not_held claim no live session and no
// stranded lease there, never that the profile flock is free
// everywhere. An explicit null (older server) is unknown.

export type BridgeTargetState =
  | { kind: 'known'; unconfirmedStopCount: number; readAt: string | null }
  | { kind: 'unknown'; readAt: string | null }
  | { kind: 'not_configured'; readAt: string | null }
  | { kind: 'absent' };

export type BrowserLeaseState =
  | 'held_by_session'
  | 'unconfirmed'
  | 'not_held'
  | 'unknown';

export type BrowserTargetState =
  | {
      kind: 'known';
      session: 'present' | 'absent';
      lease: BrowserLeaseState;
      readAt: string | null;
    }
  | { kind: 'unknown'; readAt: string | null }
  | { kind: 'absent' };

export type TargetStateFact = {
  bridge: BridgeTargetState;
  browser: BrowserTargetState;
};

export const TARGET_STATE_STALE_MS = 60_000;

const readAtOf = (body: Record<string, unknown>): string | null => {
  const value = body.read_at;
  return typeof value === 'string' && value.trim() ? value : null;
};

export const classifyBridgeTargetState = (bridge: unknown): BridgeTargetState => {
  if (bridge === undefined) {
    return { kind: 'absent' };
  }
  if (!bridge || typeof bridge !== 'object' || Array.isArray(bridge)) {
    return { kind: 'unknown', readAt: null };
  }
  const body = bridge as Record<string, unknown>;
  const readAt = readAtOf(body);
  if (body.state === 'not_configured') {
    return { kind: 'not_configured', readAt };
  }
  if (body.state === 'known') {
    const count = body.unconfirmed_stop_count;
    // Only a real non-negative integer is a value; bool/float/string
    // must not be read as a count (same rule as the server reader).
    if (typeof count === 'number' && Number.isInteger(count) && count >= 0) {
      return { kind: 'known', unconfirmedStopCount: count, readAt };
    }
    return { kind: 'unknown', readAt };
  }
  return { kind: 'unknown', readAt };
};

const BROWSER_LEASE_STATES: ReadonlySet<string> = new Set([
  'held_by_session',
  'unconfirmed',
  'not_held',
  'unknown',
]);

export const classifyBrowserTargetState = (browser: unknown): BrowserTargetState => {
  if (browser === undefined) {
    return { kind: 'absent' };
  }
  // Explicit null is the older server's "no fact yet": unknown,
  // never an invented session state.
  if (!browser || typeof browser !== 'object' || Array.isArray(browser)) {
    return { kind: 'unknown', readAt: null };
  }
  const body = browser as Record<string, unknown>;
  const readAt = readAtOf(body);
  const session = body.session;
  const lease = body.lease;
  if (
    body.state !== 'known'
    || (session !== 'present' && session !== 'absent')
    || typeof lease !== 'string'
    || !BROWSER_LEASE_STATES.has(lease)
  ) {
    return { kind: 'unknown', readAt };
  }
  // Inconsistent pairs are not a fact: a held lease implies a live
  // session, a live session without any lease answer is lease
  // unknown (never not_held), and absent with unknown lease is not
  // a state the projection emits.
  if (
    (session === 'absent' && lease === 'held_by_session')
    || (session === 'present' && lease === 'not_held')
    || (session === 'absent' && lease === 'unknown')
  ) {
    return { kind: 'unknown', readAt };
  }
  return {
    kind: 'known',
    session,
    lease: lease as BrowserLeaseState,
    readAt,
  };
};

export const classifyTargetState = (payload: unknown): TargetStateFact => {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    return {
      bridge: { kind: 'unknown', readAt: null },
      browser: { kind: 'unknown', readAt: null },
    };
  }
  const body = payload as Record<string, unknown>;
  return {
    bridge: classifyBridgeTargetState(body.bridge),
    browser: classifyBrowserTargetState(body.browser),
  };
};

export type TargetStateLine = { text: string; tone: 'warn' | 'muted' };

const freshnessSuffix = (readAt: string | null, now: Date): string => {
  const label = formatUpdatedAtLabel(readAt);
  if (!label || !readAt) {
    return ' Время обновления неизвестно.';
  }
  const ageMs = now.getTime() - new Date(readAt).getTime();
  // A fact older than the stale bound, or stamped in the future by
  // a skewed clock, is not presented as current.
  if (ageMs > TARGET_STATE_STALE_MS || ageMs < -TARGET_STATE_STALE_MS) {
    return ` (${label}; данные могли устареть).`;
  }
  return ` (${label}).`;
};

export const bridgeTargetStateLine = (
  bridge: BridgeTargetState,
  now: Date,
): TargetStateLine | null => {
  switch (bridge.kind) {
    case 'absent':
      return null;
    case 'known':
      if (bridge.unconfirmedStopCount > 0) {
        return {
          text: `Компьютер отвечает. Неподтверждённых остановок процессов рабочего стола: ${bridge.unconfirmedStopCount} — они могут ещё работать.${freshnessSuffix(bridge.readAt, now)}`,
          tone: 'warn',
        };
      }
      return {
        text: `Компьютер отвечает. Неподтверждённых остановок процессов рабочего стола нет.${freshnessSuffix(bridge.readAt, now)}`,
        tone: 'muted',
      };
    case 'not_configured':
      return {
        text: `Управление компьютером не настроено на сервере.${freshnessSuffix(bridge.readAt, now)}`,
        tone: 'warn',
      };
    case 'unknown':
      return {
        text: `Состояние компьютера неизвестно: ответ не получен.${freshnessSuffix(bridge.readAt, now)}`,
        tone: 'warn',
      };
  }
};

export const browserTargetStateLine = (
  browser: BrowserTargetState,
  now: Date,
): TargetStateLine | null => {
  switch (browser.kind) {
    case 'absent':
      return null;
    case 'unknown':
      // Muted, unlike an unknown bridge answer: the missing browser
      // fact itself blocks no action in this environment.
      return {
        text: `Браузер: состояние неизвестно.${freshnessSuffix(browser.readAt, now)}`,
        tone: 'muted',
      };
    case 'known': {
      const fresh = freshnessSuffix(browser.readAt, now);
      if (browser.lease === 'unconfirmed') {
        // A stranded lease predicts real friction (the next launch
        // can be refused) and a possibly-live previous browser.
        return {
          text: browser.session === 'present'
            ? `Браузер: в этом сервере есть живая сессия вашего профиля, но lease профиля не подтверждённо освобождён после прежнего закрытия — прежний браузер мог ещё работать.${fresh}`
            : `Браузер: живой сессии вашего профиля в этом сервере нет, но lease профиля не подтверждённо освобождён — прежний браузер мог ещё работать.${fresh}`,
          tone: 'warn',
        };
      }
      if (browser.session === 'present' && browser.lease === 'held_by_session') {
        return {
          text: `Браузер: в этом сервере есть живая сессия вашего профиля, lease профиля удерживается этой сессией.${fresh}`,
          tone: 'muted',
        };
      }
      if (browser.session === 'present') {
        return {
          text: `Браузер: в этом сервере есть живая сессия вашего профиля; состояние lease неизвестно.${fresh}`,
          tone: 'warn',
        };
      }
      return {
        text: `Браузер: живой сессии вашего профиля в этом сервере нет.${fresh}`,
        tone: 'muted',
      };
    }
  }
};

export interface TargetStateProblem {
  id: 'bridge' | 'browser';
  text: string;
}

// Account notifications are only real setup problems the user must
// know about before using the computer/browser environment: not
// configured, no live browser session, unconfirmed stops/lease, or
// an unknown bridge. Healthy and merely-unknown-browser states are
// not notifications.
export const targetStateProblems = (
  fact: TargetStateFact,
  now: Date,
): TargetStateProblem[] => {
  const problems: TargetStateProblem[] = [];
  const bridge = fact.bridge;
  if (
    bridge.kind === 'not_configured'
    || bridge.kind === 'unknown'
    || (bridge.kind === 'known' && bridge.unconfirmedStopCount > 0)
  ) {
    const line = bridgeTargetStateLine(bridge, now);
    if (line) problems.push({ id: 'bridge', text: line.text });
  }
  const browser = fact.browser;
  if (
    browser.kind === 'known'
    && (browser.session === 'absent' || browser.lease === 'unconfirmed')
  ) {
    const line = browserTargetStateLine(browser, now);
    if (line) problems.push({ id: 'browser', text: line.text });
  }
  return problems;
};
