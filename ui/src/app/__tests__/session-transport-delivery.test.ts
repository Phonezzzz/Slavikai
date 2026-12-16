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
  MAX_SESSION_ARTIFACTS,
  mergeSessionArtifact,
  parseSessionArtifacts,
  removeSessionArtifactsById,
} from '../session-payload';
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

describe('artifact delivery identity/version/retention', () => {
  const rawArtifact = (id: string, content: string, version?: number) => ({
    id,
    kind: 'output',
    artifact_kind: 'file',
    title: 'result.txt',
    content,
    file_name: 'result.txt',
    file_ext: 'txt',
    language: 'txt',
    file_content: content,
    created_at: '2026-12-14T00:00:00Z',
    display_target: 'canvas',
    ...(version === undefined ? {} : { version }),
    content_digest: `digest-${content}`,
  });

  it('parses version/digest and dedups by id keeping the highest version', () => {
    const parsed = parseSessionArtifacts([
      rawArtifact('art-1', 'old', 1),
      rawArtifact('art-1', 'new', 2),
      rawArtifact('art-1', 'stale-replay', 1),
      rawArtifact('art-2', 'legacy'),
    ]);
    expect(parsed.map((item) => [item.id, item.version, item.content])).toEqual([
      ['art-1', 2, 'new'],
      ['art-2', 1, 'legacy'],
    ]);
    expect(parsed[0].contentDigest).toBe('digest-new');
  });

  it('applies artifact.append exactly once and never rolls back to a stale version', () => {
    const v2 = parseSessionArtifacts([rawArtifact('art-1', 'new', 2)])[0];
    const first = mergeSessionArtifact([], v2);
    expect(mergeSessionArtifact(first, v2)).toBe(first);
    const stale = parseSessionArtifacts([rawArtifact('art-1', 'old', 1)])[0];
    expect(mergeSessionArtifact(first, stale)).toBe(first);
    const v3 = parseSessionArtifacts([rawArtifact('art-1', 'newer', 3)])[0];
    const merged = mergeSessionArtifact(first, v3);
    expect(merged).toHaveLength(1);
    expect(merged[0].content).toBe('newer');
    expect(merged[0].version).toBe(3);
  });

  it('removes trimmed artifacts and bounds retention to the newest records', () => {
    let artifacts = parseSessionArtifacts([rawArtifact('art-0', 'zero', 1)]);
    for (let index = 1; index < MAX_SESSION_ARTIFACTS + 5; index += 1) {
      artifacts = mergeSessionArtifact(
        artifacts,
        parseSessionArtifacts([rawArtifact(`art-${index}`, `c-${index}`, 1)])[0],
      );
    }
    expect(artifacts).toHaveLength(MAX_SESSION_ARTIFACTS);
    expect(artifacts[0].id).toBe('art-5');
    const removed = removeSessionArtifactsById(artifacts, new Set(['art-5', 'missing']));
    expect(removed[0].id).toBe('art-6');
    expect(removeSessionArtifactsById(removed, new Set())).toBe(removed);
  });

  it('drops tombstone-shaped records instead of rendering them', () => {
    // Server tombstones (id+version+digest, no kind/content) travel in
    // export/import, never in the client snapshot; if one ever lands in
    // the artifacts list it must not render as a live artifact, and a
    // legacy payload without tombstones parses exactly as before.
    const parsed = parseSessionArtifacts([
      { id: 'art-evicted', version: 3, content_digest: 'a'.repeat(64) },
      rawArtifact('art-live', 'live', 1),
    ]);
    expect(parsed.map((item) => item.id)).toEqual(['art-live']);
  });
});
