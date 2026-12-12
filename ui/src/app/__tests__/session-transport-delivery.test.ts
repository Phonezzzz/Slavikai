import { describe, expect, it } from 'vitest';

import {
  MAX_CLOSED_STREAM_IDS,
  appendMessageIfAbsent,
  isClosedStream,
  mergeRecoveredMessages,
  rememberClosedStream,
  removeMessagesById,
  takeDeferredReconciliation,
} from '../use-session-transport';
import type { ChatMessage } from '../types';
import {
  RootReconcileGuard,
  shouldAbandonInitialLoadOnError,
} from '../root-reconcile';

const message = (messageId: string, content = 'final'): ChatMessage => ({
  message_id: messageId,
  role: 'assistant',
  lane: 'chat',
  content,
  created_at: '2026-12-12T00:00:00Z',
  trace_id: null,
  parent_user_message_id: null,
  attachments: [],
});

describe('result delivery helpers', () => {
  it('applies message.append exactly once per message_id', () => {
    const first = appendMessageIfAbsent([], message('m-1'));
    const duplicate = appendMessageIfAbsent(first, message('m-1', 'duplicate'));
    expect(duplicate).toBe(first);
    expect(duplicate).toHaveLength(1);
    expect(duplicate[0].content).toBe('final');
    expect(appendMessageIfAbsent(first, message('m-2'))).toHaveLength(2);
  });

  it('removes messages by id for messages.removed', () => {
    const messages = [message('m-1'), message('m-2'), message('m-3')];
    expect(removeMessagesById(messages, new Set(['m-1', 'm-3'])).map((m) => m.message_id))
      .toEqual(['m-2']);
  });

  it('suppresses stale progress from a closed stream', () => {
    let closed = rememberClosedStream([], 'stream-1');
    expect(isClosedStream(closed, 'stream-1')).toBe(true);
    expect(isClosedStream(closed, 'stream-2')).toBe(false);
    closed = rememberClosedStream(closed, 'stream-1');
    expect(closed).toEqual(['stream-1']);
  });

  it('merges resync-recovered messages into a stale initial snapshot', () => {
    const initial = [message('m-1')];
    const recovered = [message('m-1'), message('m-2')];
    expect(mergeRecoveredMessages(initial, recovered).map((m) => m.message_id))
      .toEqual(['m-1', 'm-2']);
    expect(mergeRecoveredMessages(initial, null)).toBe(initial);
    expect(mergeRecoveredMessages([], recovered).map((m) => m.message_id))
      .toEqual(['m-1', 'm-2']);
  });

  it('queues deferred reconciliation once even if the GET fails', () => {
    const recoveredRef = { current: [message('m-1')] as ChatMessage[] | null };
    // Overlapping load still active: not yet.
    expect(takeDeferredReconciliation(recoveredRef, 1, false)).toBe(false);
    // Last overlapping load ended: queue once and consume the marker.
    expect(takeDeferredReconciliation(recoveredRef, 0, false)).toBe(true);
    expect(recoveredRef.current).toBeNull();
    // The reconciliation GET itself fails and ends: no re-queue.
    expect(takeDeferredReconciliation(recoveredRef, 0, false)).toBe(false);
    // Initial load pending: never queue from a load end.
    const pendingRef = { current: [message('m-1')] as ChatMessage[] | null };
    expect(takeDeferredReconciliation(pendingRef, 0, true)).toBe(false);
  });

  it('does not abandon selected chat load when deleting another chat fails', () => {
    const guard = new RootReconcileGuard();
    const selectedLoad = guard.begin();
    // Delete of another chat started no replacement load.
    expect(shouldAbandonInitialLoadOnError(null, guard)).toBe(false);
    // The load this operation started, still current: abandon.
    expect(shouldAbandonInitialLoadOnError(selectedLoad, guard)).toBe(true);
    // Superseded by a newer selection: do not abandon the new load.
    guard.begin();
    expect(shouldAbandonInitialLoadOnError(selectedLoad, guard)).toBe(false);
  });

  it('bounds the closed-stream set', () => {
    let closed: string[] = [];
    for (let index = 0; index < MAX_CLOSED_STREAM_IDS + 10; index += 1) {
      closed = rememberClosedStream(closed, `stream-${index}`);
    }
    expect(closed).toHaveLength(MAX_CLOSED_STREAM_IDS);
    expect(isClosedStream(closed, 'stream-0')).toBe(false);
    expect(isClosedStream(closed, `stream-${MAX_CLOSED_STREAM_IDS + 9}`)).toBe(true);
  });
});
