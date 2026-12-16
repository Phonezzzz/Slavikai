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
// never a clean state. The browser fact does not exist server-side
// yet (explicit null, see
// docs/refinement/interaction-e06-browser-state-seam.md): render
// unknown, do not invent a session/lease state.

export type BridgeTargetState =
  | { kind: 'known'; unconfirmedStopCount: number; readAt: string | null }
  | { kind: 'unknown'; readAt: string | null }
  | { kind: 'not_configured'; readAt: string | null }
  | { kind: 'absent' };

export type TargetStateFact = {
  bridge: BridgeTargetState;
  // True when the payload carries a browser field at all. Its value
  // is null (no server fact yet) or unreadable in this slice; both
  // render as explicit unknown. Absent field asserts nothing.
  browserPresent: boolean;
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

export const classifyTargetState = (payload: unknown): TargetStateFact => {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    return { bridge: { kind: 'unknown', readAt: null }, browserPresent: false };
  }
  const body = payload as Record<string, unknown>;
  return {
    bridge: classifyBridgeTargetState(body.bridge),
    browserPresent: 'browser' in body,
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

export const browserTargetStateLine = (fact: TargetStateFact): TargetStateLine | null => {
  if (!fact.browserPresent) {
    return null;
  }
  // No server browser fact exists yet; unknown is the honest state,
  // shown muted because no action is blocked by the missing fact
  // itself (unlike an unknown bridge answer in this environment).
  return { text: 'Браузер: состояние неизвестно.', tone: 'muted' };
};
