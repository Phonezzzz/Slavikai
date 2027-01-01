import { useBrowserSubject } from './browser-subject';
import { translate, useLanguage } from './language';
import { useEffect, useMemo, useRef, useState } from 'react';

import { PendingSendConflict, acknowledgeClientSend, markClientSendRegenerated, prepareClientSend } from './client-send-request';

import type { Artifact } from './components/artifacts-sidebar';
import type {
  CanvasComposerAttachment,
  CanvasMessage,
  CanvasSendPayload,
} from './components/canvas';
import type {
  GenerationSnapshotCapture,
  GenerationSnapshotFacts,
  SessionTransportBridge,
} from './session-bridges';
import {
  buildArtifactsFromSources,
  buildCanvasMessages,
  extractErrorMessage,
  extractSessionIdFromPayload,
  parseDisplayDecision,
  parseMwvReport,
  parseChatCancelOutcome,
  classifyHostStop,
  parseActiveGeneration,
  parseRunStopStreamId,
  UNCONFIRMED_HOST_STOP_MESSAGE,
  mergeSessionArtifact,
  formatTypedProviderError,
  parseLastUsage,
  parseMessages,
  parseSessionArtifacts,
  parseTypedProviderError,
  removeSessionArtifactsById,
  parseSessionFiles,
  parseTraceId,
  toMessageRuntimeMeta,
  type ChatStreamState,
  type PendingUserMessage,
  type SessionArtifactRecord,
} from './session-payload';
import { saveLastSessionId } from './session-storage';
import type {
  ChatAttachment,
  ChatMessage,
  LastUsage,
  MessageLane,
  MessageRuntimeMeta,
  SessionSummary,
} from './types';
import type { ToolActivity } from '../features/messages/types';

type UseSessionTransportOptions = {
  sessionHeader: string;
  selectedConversation: string | null;
  forceCanvasNext: boolean;
  consumeForceCanvasNext: () => void;
  onSessionIdChange: (sessionId: string) => void;
  onStatusMessage: (message: string | null) => void;
  onStreamWarning: (message: string | null) => void;
  onRuntimePayload: (payload: unknown) => void;
  // Resync state snapshots apply through the controller's
  // group-atomic snapshot path, read against the workflow
  // version captured when the GET started.
  onWorkflowSnapshotStart?: () => number;
  onWorkflowSnapshotPayload?: (payload: unknown, version: number) => void;
  onOpenStreamedArtifact: (artifactId: string) => void;
  setArtifactViewerArtifactId: (artifactId: string | null) => void;
  loadSessions: () => Promise<SessionSummary[]>;
  onPlanQuotaExhausted?: () => void;
};

export type SessionTransportResult = {
  chatMessages: ChatMessage[];
  sessionFiles: string[];
  sessionArtifacts: SessionArtifactRecord[];
  streamingContentByArtifactId: Record<string, string>;
  sending: boolean;
  cancelling: boolean;
  // The single derived generation fact every control reads (E06):
  // a generation is active when this tab's send HTTP request is in
  // flight OR the server/SSE fact names a live generation -- a tab
  // that only restored the generation (resync snapshot, another
  // tab's stream) has sending=false and must still offer Stop and
  // block a concurrent send/mode/plan action. generationCancelling
  // is this tab's cancel request in flight or the server-reported
  // cancelling flag of the restored generation. canCancelGeneration
  // is what the Stop button and the cancel guard share: a local
  // cancel already in flight blocks a duplicate from this tab,
  // while a server-side cancelling generation can still be joined
  // (the server cancel is idempotent and waits for settlement), so
  // an unconfirmed stop from another tab stays retryable here.
  generationActive: boolean;
  generationCancelling: boolean;
  canCancelGeneration: boolean;
  pendingUserMessage: PendingUserMessage | null;
  pendingSessionId: string | null;
  chatStreamingState: ChatStreamState | null;
  hostStopWarning: string | null;
  lastUsage: LastUsage | null;
  activeGeneration: { streamId: string; cancelling: boolean } | null;
  canvasMessages: CanvasMessage[];
  pendingCanvasMessage: CanvasMessage | null;
  streamingAssistantCanvasMessage: CanvasMessage | null;
  artifacts: Artifact[];
  handleSendChat: (payload: CanvasSendPayload) => Promise<boolean>;
  handleCancelChat: () => Promise<boolean>;
  bridge: SessionTransportBridge;
};

const toOutputArtifactUiId = (artifactId: string): string => `output-${artifactId}`;

// Result-delivery helpers (pure, unit-tested): a final message delivered over
// SSE must be applied exactly once, and progress from a closed stream must
// never resurrect a transient stream after its final.
export const MAX_CLOSED_STREAM_IDS = 128;

export const appendMessageIfAbsent = (
  messages: ChatMessage[],
  message: ChatMessage,
): ChatMessage[] => (
  messages.some((item) => item.message_id === message.message_id)
    ? messages
    : [...messages, message]
);

export const removeMessagesById = (
  messages: ChatMessage[],
  messageIds: ReadonlySet<string>,
): ChatMessage[] => messages.filter((item) => !messageIds.has(item.message_id));

export const rememberClosedStream = (
  closedStreamIds: readonly string[],
  streamId: string,
  limit: number = MAX_CLOSED_STREAM_IDS,
): string[] => {
  if (!streamId || closedStreamIds.includes(streamId)) {
    return [...closedStreamIds];
  }
  const next = [...closedStreamIds, streamId];
  return next.length > limit ? next.slice(next.length - limit) : next;
};

export const mergeRecoveredMessages = (
  snapshot: ChatMessage[],
  recovered: ChatMessage[] | null,
): ChatMessage[] => (
  recovered
    ? [
      ...snapshot,
      ...recovered.filter(
        (message) => !snapshot.some((item) => item.message_id === message.message_id),
      ),
    ]
    : snapshot
);

// Deferred reconciliation after overlapping loads: queue exactly once.
// Consuming the recovered marker here means a failing reconciliation GET
// cannot re-queue itself through the same load-end path.
export const takeDeferredReconciliation = (
  recoveredRef: { current: ChatMessage[] | null },
  activeLoadCount: number,
  initialLoadPending: boolean,
): boolean => {
  if (activeLoadCount !== 0 || recoveredRef.current === null || initialLoadPending) {
    return false;
  }
  recoveredRef.current = null;
  return true;
};

export const isClosedStream = (
  closedStreamIds: readonly string[],
  streamId: string,
): boolean => closedStreamIds.includes(streamId);

const normalizeComposerAttachments = (
  attachments: CanvasComposerAttachment[],
): ChatAttachment[] => {
  return attachments
    .map((item) => ({
      name: item.name.trim(),
      mime: item.mime.trim(),
      content: item.content,
    }))
    .filter(
      (item) =>
        item.name.length > 0
        && item.mime.length > 0
        && typeof item.content === 'string',
    );
};

const createPendingCanvasMessage = (
  pending: PendingUserMessage | null,
  lane: MessageLane,
): CanvasMessage | null => {
  if (!pending || pending.lane !== lane) {
    return null;
  }
  const prefix = lane === 'workspace' ? 'pending-ws' : 'pending';
  const pendingId = `${prefix}-${Date.now()}-${pending.content.length}-${pending.attachments.length}`;
  return {
    id: pendingId,
    messageId: pendingId,
    role: 'user',
    content: pending.content,
    createdAt: new Date().toISOString(),
    traceId: null,
    parentUserMessageId: null,
    attachments: pending.attachments,
    transient: true,
    runtimeMeta: {
      messageId: pendingId,
      lane,
      traceId: null,
      isFinal: false,
      mwvReport: null,
    },
  };
};

// Unfinished tool calls at a terminal boundary (done/error/cancel/resync)
// become explicitly unknown: their result was never observed, so they must
// neither spin forever nor resurface as running in the next stream.
// Completed calls are dropped; the final message carries the outcome.
export const interruptToolActivity = (activity: ToolActivity[]): ToolActivity[] =>
  activity.flatMap((item) => {
    if (item.status === 'unknown') {
      // Already settled as unknown at an earlier boundary; keep it visible
      // until the next send, stream, or session change.
      return [item];
    }
    if (item.status === 'running' || item.status === 'approval_required') {
      return [{
        ...item,
        status: 'unknown' as const,
        summary: 'результат неизвестен: поток прерван до завершения',
      }];
    }
    return [];
  });

export const createStreamingAssistantMessage = (
  streamingState: ChatStreamState | null,
  lane: MessageLane,
  toolActivity: ToolActivity[] | null,
): CanvasMessage | null => {
  const hasActivity = !!toolActivity && toolActivity.length > 0;
  // Tool activity is visible even before the first text delta (and after a
  // terminal boundary left an interrupted call behind).
  if (!hasActivity && (!streamingState || !streamingState.content.trim())) {
    return null;
  }
  const prefix = lane === 'workspace' ? 'stream-ws' : 'stream';
  const streamId = `${prefix}-${streamingState?.streamId ?? 'interrupted-tools'}`;
  return {
    id: streamId,
    messageId: streamId,
    role: 'assistant',
    content: streamingState?.content ?? '',
    createdAt: new Date().toISOString(),
    traceId: null,
    parentUserMessageId: null,
    attachments: [],
    transient: true,
    runtimeMeta: {
      messageId: streamId,
      lane,
      traceId: null,
      isFinal: false,
      mwvReport: null,
    },
    toolActivity,
  };
};

const extractGenerationErrorMessage = (
  payload: unknown,
  t: (text: string) => string,
): string | null => {
  if (!payload || typeof payload !== 'object') {
    return null;
  }
  const generationError = (payload as { generation_error?: unknown }).generation_error;
  if (!generationError || typeof generationError !== 'object') {
    return null;
  }
  const message = (generationError as { message?: unknown }).message;
  const text = typeof message === 'string' && message.trim() ? message.trim() : null;
  const typed = parseTypedProviderError(generationError);
  if (typed) return formatTypedProviderError(typed, t, text);
  return text;
};

export function useSessionTransport({
  sessionHeader,
  selectedConversation,
  forceCanvasNext,
  consumeForceCanvasNext,
  onSessionIdChange,
  onStatusMessage,
  onStreamWarning,
  onRuntimePayload,
  onWorkflowSnapshotStart,
  onWorkflowSnapshotPayload,
  onOpenStreamedArtifact,
  setArtifactViewerArtifactId,
  loadSessions,
  onPlanQuotaExhausted,
}: UseSessionTransportOptions): SessionTransportResult {
  const { language } = useLanguage();
  const languageRef = useRef(language);
  languageRef.current = language;
  const t = (text: string) => translate(text, languageRef.current);
  const browserSubject = useBrowserSubject();
  const selectedConversationRef = useRef(selectedConversation);
  selectedConversationRef.current = selectedConversation;
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [messageRuntimeMetaById, setMessageRuntimeMetaById] = useState<
    Record<string, MessageRuntimeMeta>
  >({});
  const [sessionFiles, setSessionFiles] = useState<string[]>([]);
  const [sessionArtifacts, setSessionArtifacts] = useState<SessionArtifactRecord[]>([]);
  const [streamingContentByArtifactId, setStreamingContentByArtifactId] = useState<Record<string, string>>({});
  const [sending, setSending] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  // Synchronous mirror of the local cancel request: two Stop clicks
  // in the same tick (before React renders the disabled button)
  // must send one cancel request, not two.
  const cancellingRef = useRef(false);
  const [pendingUserMessage, setPendingUserMessage] = useState<PendingUserMessage | null>(null);
  const [pendingSessionId, setPendingSessionId] = useState<string | null>(null);
  const [chatStreamingState, setChatStreamingState] = useState<ChatStreamState | null>(null);
  const [toolStreamActivity, setToolStreamActivity] = useState<ToolActivity[]>([]);
  const toolStreamActivityRef = useRef<ToolActivity[]>([]);
  const replaceToolActivity = (next: ToolActivity[]) => {
    toolStreamActivityRef.current = next;
    setToolStreamActivity(next);
  };
  const interruptRunningTools = () => {
    replaceToolActivity(interruptToolActivity(toolStreamActivityRef.current));
  };
  const closedStreamIdsRef = useRef<string[]>([]);
  const currentStreamIdRef = useRef<string | null>(null);
  const lastSeenStreamIdRef = useRef<string | null>(null);
  // Highest generation_snapshot_seq seen for this conversation:
  // HTTP and SSE snapshots race across channels, and delivery
  // order does not prove freshness -- the server sequence does.
  const generationSnapshotSeqRef = useRef(0);
  // Highest sequence actually applied: a snapshot rejected by the
  // local capture guard raises the seen watermark (stale pairs
  // stay out) but must not block the same pair arriving again
  // over SSE, since it was never applied (Codex P2 on #382).
  const generationSnapshotAppliedSeqRef = useRef(0);
  const generationSnapshotEpochRef = useRef<string | null>(null);
  const retiredGenerationSnapshotEpochsRef = useRef<Set<string>>(new Set());
  // Unconfirmed host stop (E06): the generation settled but the host
  // processes may still be running. The warning is its own displayed
  // state, separate from the general status message: unrelated
  // operations (rename, settings, bootstrap/select completion) clear
  // only the status message and must not hide this fact. It clears
  // only by the fact's own rules -- a settled/explicit-null workflow
  // fact, a session change, or observation of a truly
  // newer stream generation (another tab's send may publish no
  // workflow reset at all: when the previous fact was still null,
  // claiming the slot changes nothing server-side, and a plain Ask
  // may emit no workflow event either). The warning is bound to the
  // stopped generation's stream id -- from the cancel answer, or
  // from the run_stop fact itself on workflow/resync restore -- so
  // the stopped stream's own late events and closed streams never
  // clear it, while the next stream does. A legacy fact without a
  // stream id binds to the last stream this tab saw; with neither,
  // the owner stays unknown and only a stream newer than the last
  // seen one (a generation-counter step, never the first observation
  // of this tab's own send) clears it. A local send never clears it
  // by itself: no HTTP answer proves a generation started -- the
  // /end-session confirmation request answers 200 and an idempotent
  // replay repeats a stored answer, neither claiming the run_stop
  // slot -- so the warning lives until the claim's workflow reset or
  // the new generation's stream is actually observed. The version
  // counter lets a resync snapshot that predates a local cancel
  // avoid resurrecting or erasing it.
  const [hostStopWarning, setHostStopWarning] = useState<string | null>(null);
  const [lastUsage, setLastUsage] = useState<LastUsage | null>(null);
  // Server-reported live generation from the resync snapshot
  // (active_generation): a tab that missed stream.start (reload,
  // second tab) still knows which generation is active and whether
  // its cancel is in flight, instead of inferring activity only
  // from HTTP answers and stream events it happened to see.
  const [activeGeneration, setActiveGeneration] = useState<
    { streamId: string; cancelling: boolean } | null
  >(null);
  const activeGenerationRef = useRef<{ streamId: string; cancelling: boolean } | null>(null);
  // Stream adopted as current from a snapshot (not from SSE): only
  // that stream may be cleared by a later snapshot's explicit null.
  const snapshotAdoptedStreamIdRef = useRef<string | null>(null);
  const hostStopWarningRef = useRef(false);
  const hostStopWarningStreamIdRef = useRef<string | null>(null);
  const hostStopVersionRef = useRef(0);
  // Armed at a local send's dispatch while a warning is already
  // shown: a stream observed during that send's flight is a
  // generation that started after the stopped one settled (this
  // send's own, or another tab's), so it supersedes even an
  // unknown-owner warning whose first-observation guard would
  // otherwise hold. Showing a (fresher) warning disarms it: a fact
  // raised during the flight is not superseded by this send.
  const localSendMaySupersedeHostStopWarningRef = useRef(false);
  const clearHostStopWarning = () => {
    hostStopVersionRef.current += 1;
    hostStopWarningRef.current = false;
    hostStopWarningStreamIdRef.current = null;
    setHostStopWarning(null);
  };
  const showHostStopWarning = (streamId: string | null) => {
    // A different stream is already live: that generation started
    // after the stopped one settled, so this fact is stale for the
    // UI on screen and must not reappear beside the new generation.
    if (streamId !== null && currentStreamIdRef.current !== null
      && currentStreamIdRef.current !== streamId) {
      clearHostStopWarning();
      return;
    }
    // The same stale fact after the newer generation already
    // finished: the owner stream is closed here and a different
    // stream was observed since, so a delayed workflow/decision
    // fact (or a snapshot captured before that newer stream) must
    // not resurrect the warning beside the finished generation.
    // A legit restore names the last seen stream (its own cancel
    // closed it) or a stream this tab never saw close.
    if (streamId !== null && lastSeenStreamIdRef.current !== null
      && lastSeenStreamIdRef.current !== streamId
      && closedStreamIdsRef.current.includes(streamId)) {
      if (hostStopWarningRef.current
        && hostStopWarningStreamIdRef.current === streamId) {
        clearHostStopWarning();
      }
      return;
    }
    localSendMaySupersedeHostStopWarningRef.current = false;
    if (streamId !== null) {
      hostStopWarningStreamIdRef.current = streamId;
    } else if (!hostStopWarningRef.current) {
      hostStopWarningStreamIdRef.current = lastSeenStreamIdRef.current;
    }
    hostStopWarningRef.current = true;
    hostStopVersionRef.current += 1;
    setHostStopWarning(UNCONFIRMED_HOST_STOP_MESSAGE);
  };
  // Workflow-carried run_stop fact (session.workflow SSE, decision
  // workflow, resync state snapshot): an unconfirmed/unknown attempted
  // settlement restores the warning (second tab, resync); a settled
  // fact clears it. An absent field (older payload) claims nothing and
  // must not erase a fresher local warning, but an explicit null is
  // the server's fresh reset: a new generation claimed the slot and
  // cleared the previous settlement, so a warning restored in another
  // tab must not survive it. not_attempted likewise claims nothing.
  // Callers that apply a snapshot rather than a fresh event guard
  // freshness themselves (the resync version counter below), so a
  // stale snapshot's null cannot erase a fresher local warning.
  const applyWorkflowRunStop = (
    runStop: unknown,
    capturedLastSeenStreamId?: string | null,
  ) => {
    if (runStop === undefined) {
      return;
    }
    // Snapshot callers pass the last seen stream at GET start: if a
    // different stream was observed while the GET was in flight, a
    // run_stop fact that does not name that stream predates the
    // observation -- its explicit null must not erase a warning
    // raised since, and its settlement must not reappear beside
    // the newer generation. Fresh SSE facts pass no capture and
    // rely on the binding guards in showHostStopWarning.
    if (capturedLastSeenStreamId !== undefined
      && lastSeenStreamIdRef.current !== capturedLastSeenStreamId
      && parseRunStopStreamId(runStop) !== lastSeenStreamIdRef.current) {
      return;
    }
    if (runStop === null) {
      clearHostStopWarning();
      return;
    }
    const hostStop = classifyHostStop(runStop);
    if (hostStop === 'unconfirmed' || hostStop === 'unknown') {
      showHostStopWarning(parseRunStopStreamId(runStop));
    } else if (hostStop === 'settled') {
      clearHostStopWarning();
    }
  };
  // Snapshot-carried active_generation (resync state): an
  // active fact binds this tab to that stream -- observing it
  // supersedes a host-stop warning owned by an older generation
  // exactly like its stream.start would, and adopting it as the
  // current stream keeps status/cancel bound to the snapshot's
  // stream_id. A fresh explicit null clears the known generation
  // (adopted or SSE-observed before the GET started); an absent
  // field (older server) or an unreadable fact claims
  // nothing and leaves current knowledge untouched. A snapshot is
  // captured before it lands, so every fact is read against what
  // this tab observed meanwhile: a stream already closed here
  // (done/error/cancel terminal, or abandoned at resync_required)
  // is never restored as the current stream and never gets a fresh
  // streaming message; a different live stream, or a different
  // stream observed during the GET, makes the fact stale; and a
  // stale explicit null never erases a live stream observed since
  // the capture. The one refresh a closed stream may still get is
  // its cancelling flag, and only while it is still the known
  // active generation -- resync_required closed it locally without
  // a terminal, so the snapshot's flag is fresher knowledge, not a
  // resurrection (a terminal/cancel would have cleared it first).
  const applySnapshotActiveGeneration = (
    value: unknown,
    capturedLastSeenStreamId?: string | null,
  ) => {
    const fact = parseActiveGeneration(value);
    if (fact.kind === 'absent' || fact.kind === 'unknown') {
      return;
    }
    if (fact.kind === 'none') {
      if (capturedLastSeenStreamId !== undefined
        && lastSeenStreamIdRef.current !== capturedLastSeenStreamId
        && currentStreamIdRef.current !== null
        && currentStreamIdRef.current === lastSeenStreamIdRef.current
        && activeGenerationRef.current?.streamId === currentStreamIdRef.current) {
        // A different stream was observed while the GET was in
        // flight: the null was captured before that generation
        // registered and is about the previous one, not this one.
        return;
      }
      // Fresh explicit null (the stream was already known when the
      // GET started, or was adopted from an earlier snapshot): the
      // server says no generation is live, so the derived Stop
      // fact clears with it. The cleared stream is closed here so
      // its late delta/tool events cannot resurrect it.
      const clearedStreamId = activeGenerationRef.current?.streamId
        ?? snapshotAdoptedStreamIdRef.current;
      activeGenerationRef.current = null;
      setActiveGeneration(null);
      if (clearedStreamId !== null
        && currentStreamIdRef.current === clearedStreamId) {
        closedStreamIdsRef.current = rememberClosedStream(
          closedStreamIdsRef.current,
          clearedStreamId,
        );
        currentStreamIdRef.current = null;
        setChatStreamingState(null);
      }
      snapshotAdoptedStreamIdRef.current = null;
      return;
    }
    if (capturedLastSeenStreamId !== undefined
      && lastSeenStreamIdRef.current !== capturedLastSeenStreamId
      && lastSeenStreamIdRef.current !== fact.streamId) {
      return;
    }
    if (currentStreamIdRef.current !== null
      && currentStreamIdRef.current !== fact.streamId) {
      return;
    }
    // Cancelling is monotonic for one generation (the token never
    // unsets): a snapshot built before the cancel landed must not
    // downgrade a fresher cancelling:true back to false.
    const cancelling = fact.cancelling
      || (activeGenerationRef.current?.streamId === fact.streamId
        && activeGenerationRef.current.cancelling);
    if (closedStreamIdsRef.current.includes(fact.streamId)) {
      if (activeGenerationRef.current?.streamId === fact.streamId) {
        const next = { streamId: fact.streamId, cancelling };
        activeGenerationRef.current = next;
        setActiveGeneration(next);
      }
      return;
    }
    const next = { streamId: fact.streamId, cancelling };
    activeGenerationRef.current = next;
    setActiveGeneration(next);
    observeStreamId(fact.streamId);
    if (currentStreamIdRef.current === null) {
      currentStreamIdRef.current = fact.streamId;
      snapshotAdoptedStreamIdRef.current = fact.streamId;
      setChatStreamingState((prev) => (
        prev && prev.streamId === fact.streamId
          ? prev
          : { streamId: fact.streamId, content: '' }
      ));
    }
  };
  const noteActiveGeneration = (streamId: string) => {
    if (!streamId || activeGenerationRef.current?.streamId === streamId) {
      return;
    }
    const next = { streamId, cancelling: false };
    activeGenerationRef.current = next;
    setActiveGeneration(next);
    if (snapshotAdoptedStreamIdRef.current !== streamId) {
      snapshotAdoptedStreamIdRef.current = null;
    }
  };
  const clearActiveGeneration = (streamId: string | null) => {
    if (streamId !== null && activeGenerationRef.current?.streamId !== streamId) {
      return;
    }
    activeGenerationRef.current = null;
    setActiveGeneration(null);
    if (snapshotAdoptedStreamIdRef.current === streamId) {
      snapshotAdoptedStreamIdRef.current = null;
    }
  };
  // Cancel-mismatch snapshot: the server refused to stop the
  // generation this tab showed because it no longer holds it, and
  // answered with the generation it does hold. Unlike a resync
  // snapshot this fact is the direct answer to our request, so it
  // replaces the shown generation outright: the shown stream is
  // closed here (its late events must not resurrect it), the
  // answered generation is adopted as current exactly like a
  // snapshot adopt, and Stop then names the generation now on
  // screen. An explicit none clears the derived Stop fact. The
  // answer carries no run_stop, so no host-stop warning is raised
  // or cleared by it directly; observing a truly newer stream
  // supersedes an older warning by the usual stream rules.
  const applyCancelMismatchSnapshot = (
    fact: { kind: 'active'; streamId: string; cancelling: boolean }
      | { kind: 'none' },
    shownStreamId: string | null,
  ) => {
    if (shownStreamId !== null
      && (fact.kind === 'none' || fact.streamId !== shownStreamId)) {
      closedStreamIdsRef.current = rememberClosedStream(
        closedStreamIdsRef.current,
        shownStreamId,
      );
      if (snapshotAdoptedStreamIdRef.current === shownStreamId) {
        snapshotAdoptedStreamIdRef.current = null;
      }
    }
    if (fact.kind === 'none'
      || closedStreamIdsRef.current.includes(fact.streamId)) {
      // No live generation, or the answered one already terminated
      // here: never resurrect a closed stream as current.
      activeGenerationRef.current = null;
      setActiveGeneration(null);
      if (shownStreamId !== null
        && currentStreamIdRef.current === shownStreamId) {
        currentStreamIdRef.current = null;
        setChatStreamingState(null);
      }
      return;
    }
    const next = { streamId: fact.streamId, cancelling: fact.cancelling };
    activeGenerationRef.current = next;
    setActiveGeneration(next);
    observeStreamId(fact.streamId);
    currentStreamIdRef.current = fact.streamId;
    snapshotAdoptedStreamIdRef.current = fact.streamId;
    setChatStreamingState((prev) => (
      prev && prev.streamId === fact.streamId
        ? prev
        : { streamId: fact.streamId, content: '' }
    ));
  };
  // Ownership counters for deferred completions. A cancel response may
  // only mutate local UI while it still owns it: same conversation
  // (no switch, not even away and back), no newer send from this tab,
  // and no newer stream generation observed over SSE (another tab's
  // send). lastSeenStreamIdRef survives a stream's done, so a newer
  // stream that already finished still counts as a new generation.
  const conversationEpochRef = useRef(0);
  const sendGenerationRef = useRef(0);
  const cancelRequestRef = useRef(0);
  const streamGenerationRef = useRef(0);
  const observeStreamId = (streamId: string) => {
    // A late terminal/progress event of an already closed stream is
    // not a new generation and must not stale a current cancel.
    if (!streamId || lastSeenStreamIdRef.current === streamId
      || closedStreamIdsRef.current.includes(streamId)) {
      return;
    }
    const newerThanLastSeen = lastSeenStreamIdRef.current !== null;
    if (newerThanLastSeen) {
      streamGenerationRef.current += 1;
    }
    lastSeenStreamIdRef.current = streamId;
    // A truly next stream supersedes the stopped generation's
    // host-stop warning even when no workflow reset follows it (the
    // claim published nothing, or the new generation is a plain
    // Ask). The stopped stream itself and closed streams returned
    // above; an unknown-owner warning additionally requires the
    // generation step, so the first observation of this tab's own
    // send never clears it falsely -- unless the warning predates
    // that send's dispatch, in which case a stream observed during
    // its flight started after the stopped generation settled and
    // is the confirmed new generation the warning waits for. (The
    // stopped stream's own late events cannot be that observation:
    // closed streams returned above, and SSE order puts its
    // terminal before the settlement fact that raised the warning.)
    if (hostStopWarningRef.current) {
      const ownerStreamId = hostStopWarningStreamIdRef.current;
      if (ownerStreamId !== null
        ? streamId !== ownerStreamId
        : newerThanLastSeen
          || localSendMaySupersedeHostStopWarningRef.current) {
        clearHostStopWarning();
      }
    }
  };
  // SSE message events arriving while a snapshot load is in flight are
  // buffered with a sequence number. Each load registers the sequence
  // boundary at its fetch start; applying its snapshot re-applies only
  // events after that boundary, so a fresh snapshot is never polluted by
  // events it already reflects (e.g. an append whose removal was missed
  // and recovered by the snapshot itself).
  type BufferedMessageEvent =
    | { seq: number; kind: 'append'; message: ChatMessage }
    | { seq: number; kind: 'removed'; messageIds: Set<string> }
    | { seq: number; kind: 'artifact-append'; artifact: SessionArtifactRecord }
    | { seq: number; kind: 'artifacts-removed'; artifactIds: Set<string> };
  const bufferedMessageEventsRef = useRef<BufferedMessageEvent[]>([]);
  const messageEventSeqRef = useRef(0);
  const activeSnapshotBoundariesRef = useRef<number[]>([]);
  const initialLoadBoundaryRef = useRef<number | null>(null);
  // Messages from a snapshot applied while the initial load is still in
  // flight (e.g. resync recovery): merged into the initial snapshot,
  // which may predate them.
  const recoveredMessagesRef = useRef<ChatMessage[] | null>(null);
  const refreshMessagesRef = useRef<(() => Promise<void>) | null>(null);
  const beginSnapshotLoad = (): number => {
    const boundary = messageEventSeqRef.current;
    activeSnapshotBoundariesRef.current.push(boundary);
    return boundary;
  };
  const endSnapshotLoad = (boundary: number) => {
    const active = activeSnapshotBoundariesRef.current;
    const index = active.indexOf(boundary);
    if (index >= 0) {
      active.splice(index, 1);
    }
    const retainAfter = active.length > 0 ? Math.min(...active) : messageEventSeqRef.current;
    bufferedMessageEventsRef.current = bufferedMessageEventsRef.current.filter(
      (event) => event.seq > retainAfter,
    );
    if (takeDeferredReconciliation(
      recoveredMessagesRef,
      active.length,
      initialLoadBoundaryRef.current !== null,
    )) {
      // The last overlapping load ended without applying a snapshot
      // (error path): run the deferred reconciliation reload now.
      void refreshMessagesRef.current?.();
    }
  };
  const applyAppendedMessage = (appended: ChatMessage) => {
    setChatMessages((prev) => appendMessageIfAbsent(prev, appended));
    if (appended.role === 'user') {
      // The persisted user message replaces this tab's optimistic
      // pending copy instead of duplicating it during generation.
      setPendingUserMessage((prev) => (
        prev && prev.content === appended.content ? null : prev
      ));
    }
    setMessageRuntimeMetaById((prev) => (
      prev[appended.message_id]
        ? prev
        : {
          ...prev,
          [appended.message_id]: toMessageRuntimeMeta(appended, 'chat', null),
        }
    ));
  };
  const applyRemovedMessages = (messageIds: Set<string>) => {
    setChatMessages((prev) => removeMessagesById(prev, messageIds));
    setMessageRuntimeMetaById((prev) => {
      const next = { ...prev };
      messageIds.forEach((messageId) => {
        delete next[messageId];
      });
      return next;
    });
  };
  const applyAppendedArtifact = (artifact: SessionArtifactRecord) => {
    setSessionArtifacts((prev) => mergeSessionArtifact(prev, artifact));
  };
  const applyRemovedArtifacts = (artifactIds: Set<string>) => {
    setSessionArtifacts((prev) => removeSessionArtifactsById(prev, artifactIds));
  };
  const recordMessageEvent = (
    event:
      | { kind: 'append'; message: ChatMessage }
      | { kind: 'removed'; messageIds: Set<string> }
      | { kind: 'artifact-append'; artifact: SessionArtifactRecord }
      | { kind: 'artifacts-removed'; artifactIds: Set<string> },
  ) => {
    if (activeSnapshotBoundariesRef.current.length === 0) {
      return;
    }
    messageEventSeqRef.current += 1;
    const buffer = bufferedMessageEventsRef.current;
    buffer.push({ ...event, seq: messageEventSeqRef.current } as BufferedMessageEvent);
    if (buffer.length > 512) {
      buffer.splice(0, buffer.length - 512);
    }
  };
  const applyBufferedMessageEvents = (boundary = 0) => {
    bufferedMessageEventsRef.current
      .filter((event) => event.seq > boundary)
      .forEach((bufferedEvent) => {
        if (bufferedEvent.kind === 'append') {
          applyAppendedMessage(bufferedEvent.message);
        } else if (bufferedEvent.kind === 'removed') {
          applyRemovedMessages(bufferedEvent.messageIds);
        } else if (bufferedEvent.kind === 'artifact-append') {
          applyAppendedArtifact(bufferedEvent.artifact);
        } else {
          applyRemovedArtifacts(bufferedEvent.artifactIds);
        }
      });
  };

  const abandonInitialLoad = () => {
    // Initial load failed: close its snapshot boundary so later resync
    // snapshots are not merged against a load that will never land.
    recoveredMessagesRef.current = null;
    if (initialLoadBoundaryRef.current !== null) {
      const boundary = initialLoadBoundaryRef.current;
      initialLoadBoundaryRef.current = null;
      endSnapshotLoad(boundary);
    }
  };

  const clearConversationState = () => {
    // Invalidate deferred completions from the previous conversation:
    // a cancel still in flight must not mutate the next chat's UI when
    // its response lands, not even after switching away and back.
    conversationEpochRef.current += 1;
    cancelRequestRef.current += 1;
    currentStreamIdRef.current = null;
    lastSeenStreamIdRef.current = null;
    bufferedMessageEventsRef.current = [];
    recoveredMessagesRef.current = null;
    setChatMessages([]);
    setMessageRuntimeMetaById({});
    setSessionFiles([]);
    setSessionArtifacts([]);
    setStreamingContentByArtifactId({});
    setPendingUserMessage(null);
    setPendingSessionId(null);
    setChatStreamingState(null);
    setLastUsage(null);
    replaceToolActivity([]);
    cancellingRef.current = false;
    setCancelling(false);
    localSendMaySupersedeHostStopWarningRef.current = false;
    clearHostStopWarning();
    activeGenerationRef.current = null;
    setActiveGeneration(null);
    snapshotAdoptedStreamIdRef.current = null;
    generationSnapshotSeqRef.current = 0;
    generationSnapshotAppliedSeqRef.current = 0;
    generationSnapshotEpochRef.current = null;
    retiredGenerationSnapshotEpochsRef.current = new Set();
  };

  // Snapshot-load generation facts (initial load, session
  // select/switch, create, mutation answers): captured at fetch
  // start, applied only if no fresher host-stop evidence and no
  // session change landed meanwhile. Active generation first:
  // observing a newer live stream supersedes the previous
  // warning before the snapshot's run_stop fact is read against
  // the adopted stream (same order as the resync snapshot).
  const captureGenerationSnapshot = (): GenerationSnapshotCapture => ({
    hostStopVersion: hostStopVersionRef.current,
    lastSeenStreamId: lastSeenStreamIdRef.current,
    conversationEpoch: conversationEpochRef.current,
  });
  const applyGenerationSnapshot = (
    facts: GenerationSnapshotFacts,
    capture?: GenerationSnapshotCapture,
  ) => {
    // Freshness across channels first: a snapshot older than one
    // already seen (HTTP load vs SSE initial/replay, mutation
    // answer vs live workflow) must not close a generation or
    // settle its STOP warning, however late it was delivered.
    // The seen watermark advances on sight, so a pair rejected
    // by the local capture guard still keeps older pairs out --
    // but the same sequence may apply when it arrives again,
    // because the rejected copy never landed.
    const epoch = typeof facts.snapshotEpoch === 'string' && facts.snapshotEpoch
      ? facts.snapshotEpoch
      : null;
    if (epoch !== null && epoch !== generationSnapshotEpochRef.current) {
      if (retiredGenerationSnapshotEpochsRef.current.has(epoch)) {
        return;
      }
      if (generationSnapshotEpochRef.current !== null
        && !facts.epochAuthoritative) {
        // A different instance over plain HTTP is either a late
        // answer from the old process or the new process before
        // its SSE/resync snapshot landed: neither may move the
        // watermark. The authoritative snapshot adopts it.
        return;
      }
      if (generationSnapshotEpochRef.current !== null) {
        retiredGenerationSnapshotEpochsRef.current.add(
          generationSnapshotEpochRef.current,
        );
      }
      generationSnapshotEpochRef.current = epoch;
      generationSnapshotSeqRef.current = 0;
      generationSnapshotAppliedSeqRef.current = 0;
    }
    const seq = facts.snapshotSeq;
    const sequenced = typeof seq === 'number' && Number.isInteger(seq) && seq > 0;
    if (sequenced) {
      if (seq < generationSnapshotSeqRef.current
        || seq === generationSnapshotAppliedSeqRef.current) {
        return;
      }
      generationSnapshotSeqRef.current = Math.max(
        generationSnapshotSeqRef.current, seq,
      );
    }
    if (capture && (capture.conversationEpoch !== conversationEpochRef.current
      || capture.hostStopVersion !== hostStopVersionRef.current)) {
      return;
    }
    if (sequenced) {
      generationSnapshotAppliedSeqRef.current = seq;
    }
    const capturedLastSeen = capture
      ? capture.lastSeenStreamId
      : lastSeenStreamIdRef.current;
    applySnapshotActiveGeneration(facts.activeGeneration, capturedLastSeen);
    applyWorkflowRunStop(facts.runStop, capturedLastSeen);
  };

  const applyLoadedConversation = (snapshot: {
    chatMessages: ChatMessage[];
    outputContent: string | null;
    files: string[];
    artifacts: SessionArtifactRecord[];
    generationFacts?: GenerationSnapshotFacts;
    generationCapture?: GenerationSnapshotCapture;
  }) => {
    const recovered = recoveredMessagesRef.current;
    recoveredMessagesRef.current = null;
    const mergedMessages = mergeRecoveredMessages(snapshot.chatMessages, recovered);
    setChatMessages(mergedMessages);
    setSessionFiles(snapshot.files);
    setSessionArtifacts(snapshot.artifacts);
    setStreamingContentByArtifactId({});
    setPendingUserMessage(null);
    setPendingSessionId(null);
    setChatStreamingState(null);
    // Live tool activity is not cleared here: SSE for this session may
    // already have delivered chat.tool.started while the snapshot was
    // loading, and the snapshot does not restore it (Codex P2 on #367).
    // Clearing happens on session change (clearConversationState), a new
    // stream, or a new send.
    setMessageRuntimeMetaById(() => {
      const next: Record<string, MessageRuntimeMeta> = {};
      mergedMessages.forEach((message) => {
        if (message.role === 'assistant' || message.role === 'user') {
          next[message.message_id] = toMessageRuntimeMeta(message, 'chat', null);
        }
      });
      return next;
    });
    const boundary = initialLoadBoundaryRef.current;
    applyBufferedMessageEvents(boundary ?? 0);
    if (boundary !== null) {
      initialLoadBoundaryRef.current = null;
      endSnapshotLoad(boundary);
    }
    if (recovered !== null && activeSnapshotBoundariesRef.current.length === 0) {
      // The merge above cannot express deletions the recovered snapshot
      // already reflected; a fresh reload reconciles both directions.
      void refreshMessagesRef.current?.();
    }
    // First frame of the loaded/selected session: the snapshot's
    // live generation and unconfirmed STOP apply with the rest of
    // the load, not only after a later resync. After the message
    // merge above, whose streaming-state reset must not clear the
    // adopted generation.
    if (snapshot.generationFacts && snapshot.generationCapture) {
      applyGenerationSnapshot(snapshot.generationFacts, snapshot.generationCapture);
    }
  };

  const applySessionPayload = (
    payload: unknown,
    options: { applyDisplay: boolean; applyRuntime?: boolean; snapshotBoundary?: number },
  ): { lane: MessageLane } => {
    const body = payload as {
      messages?: unknown;
      lane?: unknown;
      output?: unknown;
      files?: unknown;
      artifacts?: unknown;
      display?: unknown;
      trace_id?: unknown;
      mwv_report?: unknown;
      computer_events?: unknown;
    };

    const lane: MessageLane = 'chat';
    const traceIdFromPayload = parseTraceId(body.trace_id);
    const mwvReportFromPayload = parseMwvReport(body.mwv_report);
    let parsedChatMessagesState =
      body.messages !== undefined ? parseMessages(body.messages) : null;
    let mergedRecovered = false;

    if (parsedChatMessagesState !== null) {
      // A snapshot applied while another load is in flight may be fresher
      // than that load's snapshot: remember it so the later snapshot
      // merges instead of overwriting (and vice versa below).
      const recovered = recoveredMessagesRef.current;
      if (recovered !== null) {
        parsedChatMessagesState = mergeRecoveredMessages(
          parsedChatMessagesState,
          recovered,
        );
        recoveredMessagesRef.current = null;
        mergedRecovered = true;
      }
      setChatMessages(parsedChatMessagesState);
      const otherLoadInFlight = activeSnapshotBoundariesRef.current.some(
        (boundary) => boundary !== options.snapshotBoundary,
      );
      if (otherLoadInFlight || initialLoadBoundaryRef.current !== null) {
        recoveredMessagesRef.current = parsedChatMessagesState;
      }
    }
    if (body.files !== undefined) {
      setSessionFiles(parseSessionFiles(body.files));
    }

    if (body.artifacts !== undefined) {
      setSessionArtifacts(parseSessionArtifacts(body.artifacts));
    }

    setMessageRuntimeMetaById((previous) => {
      const next = { ...previous };
      const upsertForLane = (
        list: ChatMessage[] | null,
        listLane: MessageLane,
      ) => {
        if (!list) {
          return;
        }
        list.forEach((message) => {
          if (message.role !== 'assistant' && message.role !== 'user') {
            return;
          }
          next[message.message_id] = toMessageRuntimeMeta(
            message,
            listLane,
            previous[message.message_id] ?? null,
          );
        });
      };

      upsertForLane(parsedChatMessagesState, 'chat');
      const laneMessages = parsedChatMessagesState ?? chatMessages;
      const lastAssistant = [...laneMessages]
        .reverse()
        .find((message) => message.role === 'assistant');
      if (lastAssistant) {
        const previousMeta = next[lastAssistant.message_id] ?? null;
        next[lastAssistant.message_id] = {
          messageId: lastAssistant.message_id,
          lane,
          traceId: traceIdFromPayload ?? previousMeta?.traceId ?? lastAssistant.trace_id ?? null,
          isFinal: true,
          mwvReport: mwvReportFromPayload ?? previousMeta?.mwvReport ?? null,
        };
      }

      return next;
    });

    if (parsedChatMessagesState !== null || body.artifacts !== undefined) {
      applyBufferedMessageEvents(options.snapshotBoundary ?? 0);
      const otherLoadStillInFlight = activeSnapshotBoundariesRef.current.some(
        (boundary) => boundary !== options.snapshotBoundary,
      );
      if (mergedRecovered && !otherLoadStillInFlight
        && initialLoadBoundaryRef.current === null) {
        // Merge cannot express deletions; a fresh reload reconciles.
        // Deferred while another load is in flight: that load merges the
        // recovered snapshot and triggers the final reconciliation, so
        // overlapping resyncs cannot recurse into a request stream.
        void refreshMessagesRef.current?.();
      }
    }
    if (options.applyDisplay) {
      const displayDecision = parseDisplayDecision(body.display);
      if (displayDecision?.target === 'canvas') {
        const artifactId = displayDecision.artifactId ? toOutputArtifactUiId(displayDecision.artifactId) : null;
        if (artifactId) {
          onOpenStreamedArtifact(artifactId);
        }
      } else {
        setArtifactViewerArtifactId(null);
      }
    }

    if (options.applyRuntime !== false) onRuntimePayload(payload);
    return { lane };
  };

  useEffect(() => {
    if (typeof window === 'undefined' || !selectedConversation) {
      return;
    }
    const activeSessionId = selectedConversation;
    let cancelled = false;
    initialLoadBoundaryRef.current = beginSnapshotLoad();
    let messagesRefreshChain: Promise<void> = Promise.resolve();
    let computerEventVersion = 0;
    const refreshMessagesSnapshot = (): Promise<void> => {
      // Serialize snapshot reloads so an older response cannot land after
      // a newer one. The server consumes its pending resync when queueing
      // the signal, so a transient GET failure must retry here (bounded
      // backoff) instead of silently leaving a missed final invisible.
      messagesRefreshChain = messagesRefreshChain.catch(() => undefined).then(async () => {
        for (let attempt = 0; attempt < 5; attempt += 1) {
          if (cancelled) {
            return;
          }
          if (attempt > 0) {
            await new Promise((resolve) => {
              setTimeout(resolve, 1000 * 2 ** (attempt - 1));
            });
            if (cancelled) {
              return;
            }
          }
          const boundary = beginSnapshotLoad();
          const activityCapture = computerEventVersion;
          try {
            const sessionResponse = await fetch(
              `/ui/api/sessions/${encodeURIComponent(activeSessionId)}`,
              { headers: { [sessionHeader]: activeSessionId } },
            );
            if (!sessionResponse.ok) {
              continue;
            }
            const sessionPayload: unknown = await sessionResponse.json();
            if (cancelled) {
              return;
            }
            const session = (sessionPayload as { session?: { messages?: unknown; computer_events?: unknown } }).session;
            if (session?.computer_events !== undefined && activityCapture === computerEventVersion) {
              onRuntimePayload({ computer_events: session.computer_events });
            }
            applySessionPayload(
              { messages: session?.messages },
              { applyDisplay: false, applyRuntime: false, snapshotBoundary: boundary },
            );
            return;
          } catch {
            // Retry with backoff; the boundary is re-registered per attempt.
          } finally {
            endSnapshotLoad(boundary);
          }
        }
        if (!cancelled) {
          onStreamWarning(
            'Не удалось восстановить сообщения после потери соединения; обновите страницу.',
          );
        }
      });
      return messagesRefreshChain;
    };
    refreshMessagesRef.current = refreshMessagesSnapshot;
    // Each part of the resync snapshot has its own freshness. A full
    // workflow SSE event that lands while the GET is in flight is
    // fresher for mode/active_plan/active_task/auto_state/transitions:
    // the late response must not overwrite that pair. But
    // session.workflow carries no decision, so the GET's
    // pending_decision still restores a lost approval (or its
    // clearing) unless a fresher decision.packet landed meanwhile.
    // Partial events (auto.progress carries only auto_state; a
    // decision.packet without workflow carries only the decision) are
    // fresher for their own field only and must not cancel restoring
    // the rest. mode_transitions are derived from auto_state
    // server-side (Desktop and leaving Auto are denied while an auto
    // run is active), so transitions that permit those while this tab
    // has observed an active auto run are not a consistent snapshot,
    // even when the mode name matches: refetch for a consistent
    // snapshot, and if none arrives, apply the mode with transitions
    // held back (switches stay disabled) rather than stale
    // permissions. Overlapping resyncs apply only the latest fetch.
    let workflowSnapshotVersion = 0;
    let autoStateVersion = 0;
    let decisionVersion = 0;
    let workflowResyncVersion = 0;
    let observedAutoState: unknown = null;
    // Comparable server version of the observed auto_state. A snapshot
    // whose revision is at least the observed one postdates that
    // progress (e.g. this tab missed the run completing) and may
    // unblock the switches; a lower revision is a late snapshot that
    // predates fresher progress and must not cancel it. Without
    // revisions (older payloads) fall back to the active check.
    let observedAutoRevision: number | null = null;
    const recordObservedAuto = (autoState: unknown, revision: unknown) => {
      observedAutoState = autoState ?? null;
      observedAutoRevision = typeof revision === 'number' ? revision : null;
    };
    const observedAutoRunActive = () => {
      const status = (observedAutoState as { status?: unknown } | null)?.status;
      return typeof status === 'string' && [
        'running', 'planning', 'coding', 'merging', 'verifying', 'waiting_approval',
      ].includes(status);
    };
    const transitionsPermitWhileAutoActive = (statePayload: unknown) => {
      const snapshotRevision = (statePayload as {
        auto_state_revision?: unknown;
      }).auto_state_revision;
      if (typeof snapshotRevision === 'number' && observedAutoRevision !== null) {
        return snapshotRevision < observedAutoRevision;
      }
      if (!observedAutoRunActive()) {
        return false;
      }
      const targets = (statePayload as {
        mode_transitions?: { targets?: Record<string, { allowed?: unknown }> };
      }).mode_transitions?.targets;
      if (!targets) {
        return false;
      }
      const mode = (statePayload as { mode?: unknown }).mode;
      return targets.desktop?.allowed === true
        || (mode === 'auto'
          && (targets.ask?.allowed === true || targets.plan?.allowed === true));
    };
    // One deferred, cancellable reconciliation per session: when a
    // resync ends fail-closed (transitions held back), retry once
    // progress has had a chance to quiet down instead of leaving the
    // switches disabled until another event or a reload. A fresh
    // workflow pair or a newer resync cancels it; no parallel GETs.
    let deferredResyncTimer: ReturnType<typeof setTimeout> | null = null;
    // Bounded per resync episode: a snapshot that never reconciles
    // must not turn into an endless GET series. A fresh workflow
    // pair, an explicit resync, or a consistent snapshot starts a
    // new episode.
    let deferredResyncAttempts = 0;
    const cancelDeferredResync = () => {
      if (deferredResyncTimer !== null) {
        clearTimeout(deferredResyncTimer);
        deferredResyncTimer = null;
      }
    };
    const resetDeferredResync = () => {
      cancelDeferredResync();
      deferredResyncAttempts = 0;
    };
    const scheduleDeferredResync = () => {
      if (cancelled || deferredResyncTimer !== null || deferredResyncAttempts >= 3) {
        return;
      }
      deferredResyncAttempts += 1;
      deferredResyncTimer = setTimeout(() => {
        deferredResyncTimer = null;
        if (!cancelled) {
          void refreshWorkflowSnapshot();
        }
      }, 1000);
    };
    const refreshWorkflowSnapshot = async () => {
      cancelDeferredResync();
      workflowResyncVersion += 1;
      const resyncVersion = workflowResyncVersion;
      for (let attempt = 0; attempt < 3; attempt += 1) {
        const capturedSnapshotVersion = workflowSnapshotVersion;
        const capturedAutoStateVersion = autoStateVersion;
        const capturedDecisionVersion = decisionVersion;
        const capturedHostStopVersion = hostStopVersionRef.current;
        const capturedWorkflowVersion = onWorkflowSnapshotStart?.() ?? null;
        const applySnapshotPayload = (payload: unknown) => {
          if (onWorkflowSnapshotPayload && capturedWorkflowVersion !== null) {
            onWorkflowSnapshotPayload(payload, capturedWorkflowVersion);
          } else {
            onRuntimePayload(payload);
          }
        };
        const capturedLastSeenStreamId = lastSeenStreamIdRef.current;
        const stateResponse = await fetch('/ui/api/state', {
          headers: {
            [sessionHeader]: activeSessionId,
          },
        });
        const statePayload: unknown = await stateResponse.json();
        if (!stateResponse.ok || cancelled
          || resyncVersion !== workflowResyncVersion) {
          return;
        }
        const stateSessionId = (statePayload as { session_id?: unknown }).session_id;
        if (typeof stateSessionId === 'string' && stateSessionId
          && stateSessionId !== activeSessionId) {
          return;
        }
        if (capturedSnapshotVersion !== workflowSnapshotVersion) {
          // Fresher workflow pair already applied; only the decision,
          // which session.workflow does not carry, is still restored
          // from this GET.
          if (capturedDecisionVersion === decisionVersion) {
            applySnapshotPayload({
              decision: (statePayload as { pending_decision?: unknown }).pending_decision,
            });
          }
          return;
        }
        const autoStateFresher = capturedAutoStateVersion !== autoStateVersion;
        const transitionsUnsafe = transitionsPermitWhileAutoActive(statePayload);
        if ((autoStateFresher || transitionsUnsafe) && attempt < 2) {
          continue;
        }
        const runtimePayload: Record<string, unknown> = {
          mode: (statePayload as { mode?: unknown }).mode,
          active_plan: (statePayload as { active_plan?: unknown }).active_plan,
          active_task: (statePayload as { active_task?: unknown }).active_task,
          plan_cancel: (statePayload as { plan_cancel?: unknown }).plan_cancel,
          mode_transitions: transitionsUnsafe
            ? null
            : (statePayload as { mode_transitions?: unknown }).mode_transitions ?? null,
        };
        if (!autoStateFresher && !transitionsUnsafe) {
          runtimePayload.auto_state = (statePayload as { auto_state?: unknown }).auto_state;
          recordObservedAuto(
            runtimePayload.auto_state,
            (statePayload as { auto_state_revision?: unknown }).auto_state_revision,
          );
        }
        if (capturedDecisionVersion === decisionVersion) {
          runtimePayload.decision = (statePayload as { pending_decision?: unknown }).pending_decision;
        }
        // A local cancel/send during the GET is fresher than this
        // snapshot for the host-stop warning; the stale-workflow branch
        // above already skips snapshots overtaken by SSE workflow.
        applyGenerationSnapshot(
          {
            activeGeneration:
              (statePayload as { active_generation?: unknown }).active_generation,
            runStop: (statePayload as { run_stop?: unknown }).run_stop,
            snapshotSeq:
              (statePayload as { generation_snapshot_seq?: unknown })
                .generation_snapshot_seq,
            snapshotEpoch:
              (statePayload as { generation_snapshot_epoch?: unknown })
                .generation_snapshot_epoch,
            epochAuthoritative: true,
          },
          {
            hostStopVersion: capturedHostStopVersion,
            lastSeenStreamId: capturedLastSeenStreamId,
            conversationEpoch: conversationEpochRef.current,
          },
        );
        applySnapshotPayload(runtimePayload);
        if (transitionsUnsafe) {
          scheduleDeferredResync();
        } else {
          deferredResyncAttempts = 0;
        }
        return;
      }
    };
    setChatStreamingState(null);
    const handleEventMessage = (event: MessageEvent<string>) => {
      if (cancelled) {
        // Queued event from the previous conversation's EventSource.
        return;
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse(event.data) as unknown;
      } catch {
        return;
      }
      if (!parsed || typeof parsed !== 'object') {
        return;
      }
      const envelope = parsed as { type?: unknown; payload?: unknown };
      if (typeof envelope.type !== 'string' || !envelope.payload || typeof envelope.payload !== 'object') {
        return;
      }
      const payload = envelope.payload as {
        artifact_id?: unknown;
        session_id?: unknown;
        stream_id?: unknown;
        delta?: unknown;
        mode?: unknown;
        lane?: unknown;
        decision?: unknown;
        workflow?: unknown;
        auto_state?: unknown;
        auto_state_revision?: unknown;
        run_stop?: unknown;
        call_id?: unknown;
        name?: unknown;
        result?: unknown;
        message?: unknown;
        message_ids?: unknown;
        artifact?: unknown;
        artifact_ids?: unknown;
        message_text?: unknown;
        code?: unknown;
        typed_error?: unknown;
        prompt_tokens?: unknown;
        completion_tokens?: unknown;
        total_tokens?: unknown;
      };
      const lane: MessageLane = payload.lane === 'workspace' ? 'workspace' : 'chat';
      if (lane === 'workspace') {
        return;
      }
      if (typeof payload.session_id === 'string' && payload.session_id
        && payload.session_id !== activeSessionId) {
        return;
      }
      if (envelope.type === 'message.append') {
        const appended = parseMessages([payload.message])[0];
        if (!appended || appended.lane === 'workspace') {
          return;
        }
        applyAppendedMessage(appended);
        recordMessageEvent({ kind: 'append', message: appended });
        return;
      }
      if (envelope.type === 'messages.removed') {
        const messageIds = new Set(
          Array.isArray(payload.message_ids)
            ? payload.message_ids.filter(
              (item): item is string => typeof item === 'string' && item.length > 0,
            )
            : [],
        );
        if (messageIds.size === 0) {
          return;
        }
        applyRemovedMessages(messageIds);
        recordMessageEvent({ kind: 'removed', messageIds });
        return;
      }
      if (envelope.type === 'artifact.append') {
        // Must-deliver final artifact: a second tab applies it exactly
        // once by id+version+digest without a reload; a replay of the
        // same delivery and a stale lower version are suppressed by
        // the merge.
        const artifact = parseSessionArtifacts([payload.artifact])[0];
        if (!artifact) {
          return;
        }
        applyAppendedArtifact(artifact);
        recordMessageEvent({ kind: 'artifact-append', artifact });
        return;
      }
      if (envelope.type === 'artifacts.removed') {
        const artifactIds = new Set(
          Array.isArray(payload.artifact_ids)
            ? payload.artifact_ids.filter(
              (item): item is string => typeof item === 'string' && item.length > 0,
            )
            : [],
        );
        if (artifactIds.size === 0) {
          return;
        }
        applyRemovedArtifacts(artifactIds);
        recordMessageEvent({ kind: 'artifacts-removed', artifactIds });
        return;
      }
      if (envelope.type === 'chat.stream.start') {
        const streamId =
          typeof payload.stream_id === 'string' ? payload.stream_id.trim() : '';
        if (!streamId || isClosedStream(closedStreamIdsRef.current, streamId)) {
          return;
        }
        observeStreamId(streamId);
        noteActiveGeneration(streamId);
        if (currentStreamIdRef.current !== streamId) {
          replaceToolActivity([]);
        }
        currentStreamIdRef.current = streamId;
        setChatStreamingState({ streamId, content: '' });
        return;
      }
      if (envelope.type === 'chat.stream.delta') {
        const streamId =
          typeof payload.stream_id === 'string' ? payload.stream_id.trim() : '';
        const delta = typeof payload.delta === 'string' ? payload.delta : '';
        const mode = payload.mode === 'replace' ? 'replace' : 'append';
        if (!streamId || !delta || isClosedStream(closedStreamIdsRef.current, streamId)) {
          // Stale progress after done/error must not resurrect the stream.
          return;
        }
        observeStreamId(streamId);
        noteActiveGeneration(streamId);
        currentStreamIdRef.current = streamId;
        setChatStreamingState((prev) => {
          if (!prev || prev.streamId !== streamId) {
            return { streamId, content: delta };
          }
          return { streamId, content: mode === 'replace' ? delta : `${prev.content}${delta}` };
        });
        return;
      }
      if (envelope.type === 'chat.stream.usage') {
        const usage = parseLastUsage(payload);
        if (usage) setLastUsage(usage);
        return;
      }
      if (envelope.type === 'chat.stream.done' || envelope.type === 'chat.stream.error') {
        if (envelope.type === 'chat.stream.error') {
          // The SSE error text must reach the user; a typed code
          // renders its honest label, never a guessed one.
          const rawMessage = typeof (payload as { message?: unknown }).message === 'string'
            ? ((payload as { message?: unknown }).message as string).trim() : '';
          const typed = parseTypedProviderError(payload);
          if (typed?.code === 'quota_exhausted') onPlanQuotaExhausted?.();
          if (typed) onStatusMessage(formatTypedProviderError(typed, t, rawMessage || null));
          else if (rawMessage) onStatusMessage(rawMessage);
        }
        const streamId =
          typeof payload.stream_id === 'string' ? payload.stream_id.trim() : '';
        const closedStreamId = streamId || currentStreamIdRef.current || '';
        // A late terminal for a different stream while another is
        // live is not a newer generation: observing it would clear
        // the live stream's host-stop warning and make the closed
        // stream the last seen one. It still closes its own stream
        // below; only the observation is skipped.
        if (!streamId || currentStreamIdRef.current === null
          || currentStreamIdRef.current === streamId) {
          observeStreamId(streamId);
        }
        if (closedStreamId) {
          closedStreamIdsRef.current = rememberClosedStream(
            closedStreamIdsRef.current,
            closedStreamId,
          );
        }
        // Only the stream this terminal belongs to is cleared; a done for
        // another (older) stream must not wipe the live one. A tab that
        // connected mid-generation may never have seen stream.start, so a
        // terminal with no current stream still settles its tool activity.
        if (!streamId || currentStreamIdRef.current === streamId
          || currentStreamIdRef.current === null) {
          currentStreamIdRef.current = null;
          setChatStreamingState(null);
          interruptRunningTools();
        }
        if (closedStreamId) {
          clearActiveGeneration(closedStreamId);
        }
        return;
      }
      if (envelope.type === 'chat.tool.started' || envelope.type === 'chat.tool.completed') {
        // Tool events carry stream_id. A tab that connected after
        // stream.start adopts it here, so the terminal done/error for this
        // stream settles the tool instead of leaving it running forever
        // (Codex P2 on #367). Events from a closed stream are stale.
        const toolStreamId =
          typeof payload.stream_id === 'string' ? payload.stream_id.trim() : '';
        if (toolStreamId && isClosedStream(closedStreamIdsRef.current, toolStreamId)) {
          return;
        }
        observeStreamId(toolStreamId);
        noteActiveGeneration(toolStreamId);
        if (toolStreamId && currentStreamIdRef.current !== toolStreamId) {
          interruptRunningTools();
          currentStreamIdRef.current = toolStreamId;
          setChatStreamingState((prev) => (
            prev && prev.streamId === toolStreamId
              ? prev
              : { streamId: toolStreamId, content: '' }
          ));
        }
      }
      if (envelope.type === 'chat.tool.started') {
        const callId = typeof payload.call_id === 'string' ? payload.call_id : '';
        const toolName = typeof payload.name === 'string' ? payload.name : 'tool';
        if (!callId) {
          return;
        }
        // Update the ref synchronously, not inside a state updater React
        // may defer: a terminal event in the same batch reads the ref and
        // must see this call to settle it as unknown (Codex P2 on #367).
        if (!toolStreamActivityRef.current.some((a) => a.callId === callId)) {
          replaceToolActivity([
            ...toolStreamActivityRef.current,
            { callId, toolName, status: 'running', summary: null },
          ]);
        }
        return;
      }
      if (envelope.type === 'chat.tool.completed') {
        const callId = typeof payload.call_id === 'string' ? payload.call_id : '';
        const result =
          payload.result && typeof payload.result === 'object'
            ? (payload.result as { ok?: boolean; error?: string; summary?: string })
            : null;
        if (!callId) {
          return;
        }
        const ok = result?.ok === true;
        const summary: string = result?.summary ?? result?.error ?? (ok ? 'completed' : 'failed');
        const status: ToolActivity['status'] = ok ? 'success' : 'error';
        replaceToolActivity(toolStreamActivityRef.current.map((a) =>
          a.callId === callId
            ? { ...a, status, summary }
            : a,
        ));
        return;
      }
      if (envelope.type === 'chat.tool.arguments.delta') {
        return;
      }
      if (envelope.type === 'decision.packet') {
        decisionVersion += 1;
        if (payload.workflow && typeof payload.workflow === 'object') {
          workflowSnapshotVersion += 1;
          resetDeferredResync();
          recordObservedAuto(
            (payload.workflow as { auto_state?: unknown }).auto_state,
            (payload.workflow as { auto_state_revision?: unknown }).auto_state_revision,
          );
          applyGenerationSnapshot({
            activeGeneration:
              (payload.workflow as { active_generation?: unknown }).active_generation,
            runStop: (payload.workflow as { run_stop?: unknown }).run_stop,
            snapshotSeq:
              (payload.workflow as { generation_snapshot_seq?: unknown })
                .generation_snapshot_seq,
            snapshotEpoch:
              (payload.workflow as { generation_snapshot_epoch?: unknown })
                .generation_snapshot_epoch,
            epochAuthoritative: true,
          });
        }
        onRuntimePayload({
          decision: payload.decision,
          mode: payload.workflow && typeof payload.workflow === 'object' ? (payload.workflow as { mode?: unknown }).mode : undefined,
          active_plan:
            payload.workflow && typeof payload.workflow === 'object'
              ? (payload.workflow as { active_plan?: unknown }).active_plan
              : undefined,
          active_task:
            payload.workflow && typeof payload.workflow === 'object'
              ? (payload.workflow as { active_task?: unknown }).active_task
              : undefined,
          auto_state:
            payload.workflow && typeof payload.workflow === 'object'
              ? (payload.workflow as { auto_state?: unknown }).auto_state
              : undefined,
          mode_transitions:
            payload.workflow && typeof payload.workflow === 'object'
              ? (payload.workflow as { mode_transitions?: unknown }).mode_transitions ?? null
              : undefined,
          plan_cancel:
            payload.workflow && typeof payload.workflow === 'object'
              ? (payload.workflow as { plan_cancel?: unknown }).plan_cancel
              : undefined,
        });
        return;
      }
      if (envelope.type === 'session.workflow') {
        workflowSnapshotVersion += 1;
        resetDeferredResync();
        recordObservedAuto(payload.auto_state, payload.auto_state_revision);
        // Initial/reconnect and live workflow snapshots carry the
        // generation pair: active first (a newer live stream
        // supersedes an older warning), then the run_stop fact.
        // Absent active_generation (older server) claims nothing.
        // The snapshot sequence orders this pair against HTTP
        // snapshots: a stale initial/replay null delivered after
        // an HTTP load restored a live generation must not close
        // it (Codex P2 on #382).
        applyGenerationSnapshot({
          activeGeneration:
            (payload as { active_generation?: unknown }).active_generation,
          runStop: payload.run_stop,
          snapshotSeq:
            (payload as { generation_snapshot_seq?: unknown })
              .generation_snapshot_seq,
          snapshotEpoch:
            (payload as { generation_snapshot_epoch?: unknown })
              .generation_snapshot_epoch,
          epochAuthoritative: true,
        });
        onRuntimePayload(payload);
        return;
      }
      if (envelope.type === 'computer.activity') {
        computerEventVersion += 1;
        onRuntimePayload({ computer_event_delta: (payload as { computer_event_delta?: unknown }).computer_event_delta });
        return;
      }
      if (envelope.type === 'auto.progress') {
        autoStateVersion += 1;
        recordObservedAuto(payload.auto_state, payload.auto_state_revision);
        onRuntimePayload({ auto_state: payload.auto_state });
        return;
      }
      if (envelope.type === 'session.resync_required') {
        interruptRunningTools();
        if (currentStreamIdRef.current) {
          closedStreamIdsRef.current = rememberClosedStream(
            closedStreamIdsRef.current,
            currentStreamIdRef.current,
          );
          currentStreamIdRef.current = null;
          setChatStreamingState(null);
        }
        deferredResyncAttempts = 0;
        void refreshWorkflowSnapshot();
        void refreshMessagesSnapshot();
        return;
      }
      const artifactId = typeof payload.artifact_id === 'string' ? payload.artifact_id.trim() : '';
      if (!artifactId) {
        return;
      }
      const uiArtifactId = toOutputArtifactUiId(artifactId);
      if (envelope.type === 'canvas.stream.start') {
        onOpenStreamedArtifact(uiArtifactId);
        setStreamingContentByArtifactId((prev) => ({ ...prev, [uiArtifactId]: '' }));
        return;
      }
      if (envelope.type === 'canvas.stream.delta') {
        const delta = typeof payload.delta === 'string' ? payload.delta : '';
        if (!delta) {
          return;
        }
        setStreamingContentByArtifactId((prev) => ({
          ...prev,
          [uiArtifactId]: `${prev[uiArtifactId] ?? ''}${delta}`,
        }));
        return;
      }
      if (envelope.type === 'canvas.stream.done') {
        setStreamingContentByArtifactId((prev) => {
          const next = { ...prev };
          delete next[uiArtifactId];
          return next;
        });
      }
    };
    const encodedSessionId = encodeURIComponent(selectedConversation);
    const chatEventSource = new EventSource(`/ui/api/chat/events/${encodedSessionId}`);
    chatEventSource.onopen = () => {
      onStreamWarning(null);
    };
    chatEventSource.onmessage = handleEventMessage;
    chatEventSource.onerror = () => {
      onStreamWarning(
        'Live update connection lost; the answer may appear at once instead of streaming.',
      );
    };
    return () => {
      cancelled = true;
      cancelDeferredResync();
      if (initialLoadBoundaryRef.current !== null) {
        endSnapshotLoad(initialLoadBoundaryRef.current);
        initialLoadBoundaryRef.current = null;
      }
      bufferedMessageEventsRef.current = [];
      recoveredMessagesRef.current = null;
      refreshMessagesRef.current = null;
      chatEventSource.close();
      setChatStreamingState(null);
    };
  }, [selectedConversation]);

  const handleSendChat = async (payload: CanvasSendPayload): Promise<boolean> => {
    // The composer blocks dispatch on the derived generationActive
    // fact; this guard stays on the local send alone. An own send
    // that settled is itself evidence its generation finished
    // server-side, even when the terminal/active fact has not
    // landed yet, so a stale activeGeneration must not block the
    // next send here -- the server 409 remains authoritative for a
    // generation that is really still running.
    if (!selectedConversation || sending) {
      return false;
    }
    const trimmed = payload.content.trim();
    const normalizedAttachments = normalizeComposerAttachments(payload.attachments ?? []);
    if (!trimmed && normalizedAttachments.length === 0) {
      return false;
    }
    // The previous run's host-stop warning is not this send's to
    // clear: no HTTP answer proves a generation started (the
    // /end-session confirmation request answers 200, an idempotent
    // replay repeats a stored answer, the root gate answers 202 --
    // none of them claims the run_stop slot), so inferring a start
    // from the status erased the warning while the server STOP fact
    // stood unchanged (DOT P2 on #371). The warning clears only on
    // evidence: the claim's workflow reset/settled fact, observation
    // of the new generation's stream, or a session change. Every
    // refusal and every non-start answer therefore leaves it shown.
    // Last-seen stream at dispatch, restored on settle if this send
    // observed no stream: forgetting it permanently would cost an
    // unknown-owner warning its generation-step clearing rule.
    let dispatchLastSeenStreamId: string | null = null;
    let dispatchConversationEpoch = conversationEpochRef.current;
    setPendingUserMessage({ content: trimmed, attachments: normalizedAttachments, lane: 'chat' });
    setPendingSessionId(selectedConversation);
    setChatStreamingState(null);
    replaceToolActivity([]);
    const forceCanvasForRequest = forceCanvasNext;
    setSending(true);
    const requestBody = JSON.stringify({
      content: trimmed,
      force_canvas: forceCanvasForRequest,
      attachments: normalizedAttachments.length > 0 ? normalizedAttachments : undefined,
      web_search: payload.webSearch === true ? true : undefined,
      bounded_deepseek_read: payload.boundedDeepSeekRead === true ? true : undefined,
    });
    const snapshotBoundary = beginSnapshotLoad();
    try {
      const pendingSend = await prepareClientSend(
        selectedConversation, JSON.stringify([requestBody, payload.regenerateLast === true, payload.regenerationTargetId]),
      );
      if (payload.regenerateLast === true && !pendingSend.regenerated) {
        if (!payload.regenerationTargetId) throw new Error('Отсутствует целевой ответ для повторной генерации.');
        const encodedSessionId = encodeURIComponent(selectedConversation);
        const deleteResponse = await fetch(
          `/ui/api/sessions/${encodedSessionId}/messages/last`,
          {
            method: 'DELETE',
            headers: {
              'If-Match': payload.regenerationTargetId,
              [sessionHeader]: selectedConversation,
            },
          },
        );
        const deletePayload: unknown = await deleteResponse.json();
        if (!deleteResponse.ok) {
          throw new Error(
            extractErrorMessage(deletePayload, 'Failed to remove the previous response.'),
          );
        }
        markClientSendRegenerated(selectedConversation, pendingSend.key);
        applySessionPayload(deletePayload, { applyDisplay: false, snapshotBoundary });
      }
      // Dispatch point: the local refusals are behind us. Supersede
      // any cancel still in flight for the previous generation: its
      // late response must not settle this send's UI. The stream
      // this send starts has not been observed yet; forget the
      // previous generation's stream ids so the first SSE event of
      // this send is its first observation, not a newer foreign
      // generation: a cancel issued before that event must still own
      // this send's answer (and its 504). A stream observed after
      // this send's own stream remains a truly newer generation.
      // The host-stop warning stays shown; arming lets the new
      // generation's stream observation supersede it (see
      // observeStreamId) even when its owner is unknown.
      sendGenerationRef.current += 1;
      localSendMaySupersedeHostStopWarningRef.current =
        hostStopWarningRef.current;
      dispatchLastSeenStreamId = lastSeenStreamIdRef.current;
      dispatchConversationEpoch = conversationEpochRef.current;
      currentStreamIdRef.current = null;
      lastSeenStreamIdRef.current = null;
      const response = await fetch('/ui/api/chat/send', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Idempotency-Key': pendingSend.key,
          [sessionHeader]: selectedConversation,
        },
        body: requestBody,
      });
      const responsePayload: unknown = await response.json();
      if (!response.ok) {
        if (payload.boundedDeepSeekRead === true) {
          // Bounded refusal: keep the draft and the idempotency
          // identity, surface the honest reason, and never offer
          // discard/retry or silently switch to a legacy send.
          throw new Error(extractErrorMessage(responsePayload, 'Bounded read-only request was refused.'));
        }
        if (window.confirm('Результат предыдущего запроса недоступен. Отбросить его ключ? Следующая отправка будет новым запросом и может повторить выполненную работу.')) {
          acknowledgeClientSend(selectedConversation, pendingSend.key);
          onStatusMessage('Ключ отброшен. Проверьте историю и отправьте запрос заново, если это нужно.');
          return false;
        }
        throw new Error(extractErrorMessage(responsePayload, 'Failed to send message.'));
      }

      const headerSession = response.headers.get(sessionHeader);
      const payloadSession = extractSessionIdFromPayload(responsePayload);
      const nextSession =
        (headerSession && headerSession.trim()) || payloadSession || selectedConversation;
      if (nextSession !== selectedConversation) {
        onSessionIdChange(nextSession);
      }
      saveLastSessionId(browserSubject, nextSession);

      setPendingUserMessage(null);
      setPendingSessionId(null);
      setChatStreamingState(null);
      applySessionPayload(responsePayload, { applyDisplay: true, snapshotBoundary });
      // Settle, do not erase: a cancelled/errored generation can still
      // return HTTP 200 without a final message, and the interrupted
      // tool's unknown result must stay visible until the next send or
      // session change (Codex P2 on #367). Completed calls are dropped.
      interruptRunningTools();
      await loadSessions();
      // A cancel that landed while this send was in flight may have
      // raised the unconfirmed host-stop warning; it lives in its own
      // state, so the send's clean status cannot erase it.
      {
        const generationTyped = parseTypedProviderError(
          (responsePayload as { generation_error?: unknown }).generation_error,
        );
        if (generationTyped?.code === 'quota_exhausted') onPlanQuotaExhausted?.();
      }
      onStatusMessage(extractGenerationErrorMessage(responsePayload, t));
      if (forceCanvasForRequest) {
        consumeForceCanvasNext();
      }
      acknowledgeClientSend(selectedConversation, pendingSend.key);
      return true;
    } catch (error) {
      interruptRunningTools();
      if (error instanceof PendingSendConflict && payload.boundedDeepSeekRead === true) {
        // Bounded send against a changed pending identity: typed
        // refusal only. Never offer to drop the previous key,
        // never fall back to a legacy/unbounded send.
        onStatusMessage('Bounded read-only was not sent: a previous request is still unconfirmed and its identity does not match this message. Nothing was sent; the previous request was not discarded.');
        return false;
      }
      if (error instanceof PendingSendConflict && window.confirm('Предыдущий запрос мог выполниться. Отбросить его перед новой отправкой? Новая отправка может повторить выполненную работу.')) {
        acknowledgeClientSend(selectedConversation, error.key);
        onStatusMessage('Предыдущий запрос отброшен. Отправьте новый запрос отдельным действием.');
        return false;
      }
      const message = error instanceof Error ? error.message : 'Failed to send message.';
      onStatusMessage(message);
      return false;
    } finally {
      endSnapshotLoad(snapshotBoundary);
      localSendMaySupersedeHostStopWarningRef.current = false;
      if (dispatchLastSeenStreamId !== null
        && lastSeenStreamIdRef.current === null
        && conversationEpochRef.current === dispatchConversationEpoch
        && selectedConversationRef.current === selectedConversation) {
        lastSeenStreamIdRef.current = dispatchLastSeenStreamId;
      }
      setPendingUserMessage(null);
      setPendingSessionId(null);
      setChatStreamingState(null);
      setSending(false);
    }
  };

  const handleCancelChat = async (): Promise<boolean> => {
    // Derived fact, not just this tab's HTTP send: a tab that only
    // restored the generation (sending=false, activeGeneration set)
    // can stop it. No known generation is a no-op without a
    // request; a local cancel already in flight blocks a duplicate
    // from this tab, while a server-side cancelling generation can
    // be joined/repeated (idempotent server cancel).
    if (!selectedConversation || cancellingRef.current
      || (!sending && activeGenerationRef.current === null)) {
      return false;
    }
    // Capture the owner of this request. The response may land after a
    // chat switch, a newer send from this tab, or a newer stream from
    // another tab; then it is a fact about a generation the UI no
    // longer shows and must not touch status/sending/streaming/tools.
    // (The STOP itself is never redirected: the server settled the
    // generation it named, and its workflow fact reaches whichever tab
    // still shows that session.)
    const cancelSessionId = selectedConversation;
    // Bind the request to the restored generation even when this
    // tab has no current stream for it (snapshot adopt after a
    // resync closed the local stream): the answer must name that
    // stream, never a newer one. The id travels with the request
    // as expected_stream_id and the server CAS-checks it under
    // its lock, so a generation that changed after this tab's
    // snapshot is not the one stopped; the mismatch answer
    // refreshes the snapshot instead. Only a send whose stream
    // was not observed yet names nothing (legacy unnamed cancel).
    const cancelStreamId = currentStreamIdRef.current
      ?? activeGenerationRef.current?.streamId
      ?? null;
    const cancelLastSeenStreamId = lastSeenStreamIdRef.current;
    const cancelConversationEpoch = conversationEpochRef.current;
    const cancelSendGeneration = sendGenerationRef.current;
    const cancelStreamGeneration = streamGenerationRef.current;
    cancelRequestRef.current += 1;
    const cancelRequestId = cancelRequestRef.current;
    const cancelStillCurrent = (
      outcomeSessionId: string | null,
      outcomeStreamId: string | null,
    ): boolean => {
      if (selectedConversationRef.current !== cancelSessionId
        || conversationEpochRef.current !== cancelConversationEpoch
        || sendGenerationRef.current !== cancelSendGeneration
        || streamGenerationRef.current !== cancelStreamGeneration) {
        return false;
      }
      if (outcomeSessionId !== null && outcomeSessionId !== cancelSessionId) {
        return false;
      }
      const currentStreamId = currentStreamIdRef.current;
      if (outcomeStreamId !== null) {
        // The answer names its generation: it must be the stream this
        // request was for (when that was known) and still the live or
        // last-seen one. A newer stream observed since the request --
        // even one that already finished -- makes the answer stale.
        if (cancelStreamId !== null && outcomeStreamId !== cancelStreamId) {
          return false;
        }
        if (currentStreamId !== null && outcomeStreamId !== currentStreamId) {
          return false;
        }
        if (lastSeenStreamIdRef.current !== cancelLastSeenStreamId
          && lastSeenStreamIdRef.current !== outcomeStreamId) {
          return false;
        }
      } else if (cancelStreamId !== null && currentStreamId !== null
        && currentStreamId !== cancelStreamId) {
        // Older server without stream_id: fall back to the stream the
        // request was issued against.
        return false;
      }
      return true;
    };
    cancellingRef.current = true;
    setCancelling(true);
    try {
      const response = await fetch('/ui/api/chat/cancel', {
        method: 'POST',
        headers: {
          [sessionHeader]: cancelSessionId,
          ...(cancelStreamId !== null
            ? { 'Content-Type': 'application/json' }
            : {}),
        },
        ...(cancelStreamId !== null
          ? { body: JSON.stringify({ expected_stream_id: cancelStreamId }) }
          : {}),
      });
      const responsePayload: unknown = await response.json();
      if (!response.ok) {
        // Includes the 504 branch: the server did not confirm the stop in
        // time, so `sending` stays set and the stream stays visible. A
        // late error for a chat/stream no longer shown stays silent.
        if (cancelStillCurrent(null, null)) {
          onStatusMessage(
            extractErrorMessage(responsePayload, 'Failed to stop generation.'),
          );
        }
        return false;
      }
      const outcome = parseChatCancelOutcome(responsePayload);
      if (!cancelStillCurrent(outcome.sessionId, outcome.streamId)) {
        return false;
      }
      if (outcome.kind === 'mismatch') {
        // Nothing was cancelled: the shown generation is gone and
        // the server answered with the one it actually holds.
        // Refresh the snapshot/Stop from that fact; no host-stop
        // warning is invented (the answer claims nothing about
        // host processes). A repeat Stop now names the generation
        // on screen.
        applyCancelMismatchSnapshot(outcome.activeGeneration, cancelStreamId);
        interruptRunningTools();
        setSending(false);
        onStatusMessage(
          outcome.activeGeneration.kind === 'active'
            ? 'Показанная генерация уже сменилась; новая не остановлена.'
            : 'Показанная генерация уже завершилась.',
        );
        return false;
      }
      if (outcome.kind !== 'confirmed') {
        onStatusMessage(
          'Остановка не подтверждена: генерация может ещё идти.',
        );
        return false;
      }
      // Close the settled stream so a late delta cannot resurrect it
      // after the cancel cleared the streaming state.
      const settledStreamId = outcome.streamId
        ?? cancelStreamId
        ?? currentStreamIdRef.current;
      if (settledStreamId) {
        closedStreamIdsRef.current = rememberClosedStream(
          closedStreamIdsRef.current,
          settledStreamId,
        );
      }
      currentStreamIdRef.current = null;
      setChatStreamingState(null);
      interruptRunningTools();
      clearActiveGeneration(settledStreamId);
      setSending(false);
      // The generation is settled; the host processes are a separate
      // fact. An unconfirmed/unknown host stop stays visible instead
      // of being replaced by a clean stop.
      if (outcome.hostStop === 'unconfirmed' || outcome.hostStop === 'unknown') {
        showHostStopWarning(settledStreamId);
      } else if (outcome.hostStop === 'settled') {
        clearHostStopWarning();
      }
      // not_attempted/absent claim nothing about the host processes
      // (no bound run, no caller, older server): the server leaves
      // the previous workflow fact untouched, so a warning already
      // shown for it must not be erased by this answer either.
      onStatusMessage(null);
      return true;
    } catch (error) {
      if (cancelStillCurrent(null, null)) {
        const message = error instanceof Error ? error.message : 'Failed to stop generation.';
        onStatusMessage(message);
      }
      return false;
    } finally {
      // Only the latest cancel request owns the flag: a late response
      // must not re-enable cancelling for a newer request/chat.
      if (cancelRequestRef.current === cancelRequestId) {
        cancellingRef.current = false;
        setCancelling(false);
      }
    }
  };

  const pendingForChat =
    pendingSessionId === selectedConversation && pendingUserMessage?.lane === 'chat'
      ? pendingUserMessage
      : null;

  const canvasMessages = useMemo(
    () => buildCanvasMessages(chatMessages, 'chat', messageRuntimeMetaById),
    [chatMessages, messageRuntimeMetaById],
  );
  const pendingCanvasMessage = useMemo(
    () => createPendingCanvasMessage(pendingForChat, 'chat'),
    [pendingForChat],
  );
  const streamingAssistantCanvasMessage = useMemo(
    () => createStreamingAssistantMessage(chatStreamingState, 'chat', toolStreamActivity.length > 0 ? toolStreamActivity : null),
    [chatStreamingState, toolStreamActivity],
  );
  const artifacts = useMemo(
    () => buildArtifactsFromSources(sessionArtifacts, sessionFiles, streamingContentByArtifactId),
    [sessionArtifacts, sessionFiles, streamingContentByArtifactId],
  );

  const generationActive = sending || activeGeneration !== null;
  const generationCancelling = cancelling
    || activeGeneration?.cancelling === true;
  const canCancelGeneration = generationActive && !cancelling;

  return {
    chatMessages,
    sessionFiles,
    sessionArtifacts,
    streamingContentByArtifactId,
    sending,
    cancelling,
    generationActive,
    generationCancelling,
    canCancelGeneration,
    pendingUserMessage,
    pendingSessionId,
    chatStreamingState,
    hostStopWarning,
    lastUsage,
    activeGeneration,
    canvasMessages,
    pendingCanvasMessage,
    streamingAssistantCanvasMessage,
    artifacts,
    handleSendChat,
    handleCancelChat,
    bridge: {
      captureGenerationSnapshot,
      applyGenerationSnapshot,
      applyLoadedConversation,
      applySessionPayload,
      clearConversationState,
      abandonInitialLoad,
    },
  };
}
