import type {
  ChatMessage,
  MessageLane,
  PlanEnvelope,
  SelectedModel,
  SessionMode,
  TaskExecutionState,
  UiDecision,
  AutoState,
} from './types';
import type { SessionArtifactRecord } from './session-payload';

export type RuntimePayloadSnapshot = {
  decisionProvided?: boolean;
  decision: UiDecision | null;
  selectedModel: SelectedModel | null;
  modeProvided?: boolean;
  mode: SessionMode;
  activePlanProvided?: boolean;
  activePlan: PlanEnvelope | null;
  activeTaskProvided?: boolean;
  activeTask: TaskExecutionState | null;
  autoStateProvided?: boolean;
  autoState: AutoState | null;
};

// Freshness token for a snapshot load carrying the generation
// facts (active_generation + run_stop): captured when the fetch
// starts, read by the transport when it lands, so a snapshot
// overtaken by fresher SSE/cancel evidence cannot resurrect or
// erase either fact.
export type GenerationSnapshotCapture = {
  hostStopVersion: number;
  lastSeenStreamId: string | null;
  conversationEpoch: number;
};

export type GenerationSnapshotFacts = {
  activeGeneration?: unknown;
  runStop?: unknown;
  // Hub-monotonic sequence of the snapshot build, when the server
  // sent one: orders HTTP and SSE snapshots against each other, so
  // a stale pair delivered late cannot close a generation (or
  // settle its STOP warning) that a fresher snapshot restored.
  snapshotSeq?: unknown;
  // Hub-instance epoch the sequence belongs to: sequences compare
  // only inside one epoch, so a server restart (even with the
  // host clock moved backwards) cannot reissue a watermarked
  // pair. A new epoch is adopted only from an authoritative
  // snapshot (SSE initial/live workflow, resync state); the old
  // epoch is retired against late answers from that instance.
  snapshotEpoch?: unknown;
  epochAuthoritative?: boolean;
};

export type SessionTransportBridge = {
  captureGenerationSnapshot: () => GenerationSnapshotCapture;
  applyGenerationSnapshot: (
    facts: GenerationSnapshotFacts,
    capture?: GenerationSnapshotCapture,
  ) => void;
  applyLoadedConversation: (snapshot: {
    chatMessages: ChatMessage[];
    outputContent: string | null;
    files: string[];
    artifacts: SessionArtifactRecord[];
    generationFacts?: GenerationSnapshotFacts;
    generationCapture?: GenerationSnapshotCapture;
  }) => void;
  applySessionPayload: (
    payload: unknown,
    options: { applyDisplay: boolean; applyRuntime?: boolean },
  ) => { lane: MessageLane };
  clearConversationState: () => void;
  abandonInitialLoad: () => void;
};
