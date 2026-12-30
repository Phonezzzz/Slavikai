import type { ReactNode } from 'react';

import { ArtifactPanel } from './artifact-panel';
import { Canvas, type CanvasMessage, type CanvasSendPayload } from './canvas';
import type { Artifact } from './artifacts-sidebar';
import type { DecisionRespondChoice, SessionMode, UiDecision } from '../types';
import type { SlavikAvatarState } from './slavik-avatar';

type ChatSessionScreenProps = {
  composerControls?: ReactNode;
  workflowPanel?: ReactNode;
  sessionId: string | null;
  messages: CanvasMessage[];
  pendingMessage: CanvasMessage | null;
  streamingAssistantMessage: CanvasMessage | null;
  generationActive: boolean;
  connectedOnly?: boolean;
  clarificationQualified?: boolean;
  sendDisabled?: boolean;
  avatarState?: SlavikAvatarState;
  generationCancelling: boolean;
  canCancelGeneration: boolean;
  modelProvider: string | null;
  sessionTitle: string | null;
  statusMessage: string | null;
  longPasteToFileEnabled: boolean;
  longPasteThresholdChars: number;
  forceCanvasNext: boolean;
  artifactPanelOpen: boolean;
  artifactViewerArtifactId: string | null;
  artifacts: Artifact[];
  decision: UiDecision | null;
  decisionBusy: boolean;
  decisionError: string | null;
  runtimeMode: SessionMode;
  onSendMessage: (payload: CanvasSendPayload) => Promise<boolean>;
  onCancelSend: () => Promise<boolean>;
  onSendFeedback: (interactionId: string, rating: 'good' | 'bad') => Promise<boolean>;
  onOpenSessionDrawer: () => void;
  onOpenMobileSidebar?: () => void;
  onToggleForceCanvasNext: () => void;
  onDecisionRespond: (
    choice: DecisionRespondChoice,
    editedAction?: Record<string, unknown> | null,
  ) => void;
  onOpenArtifactPanel: () => void;
  onCloseArtifactPanel: () => void;
  onDownloadArtifact: (artifact: Artifact) => void;
  onDownloadAll: () => void;
};

export function ChatSessionScreen({
  composerControls,
  workflowPanel,
  sessionId,
  messages,
  pendingMessage,
  streamingAssistantMessage,
  generationActive,
  connectedOnly, clarificationQualified, sendDisabled,
  avatarState,
  generationCancelling,
  canCancelGeneration,
  modelProvider,
  sessionTitle,
  statusMessage,
  longPasteToFileEnabled,
  longPasteThresholdChars,
  forceCanvasNext,
  artifactPanelOpen,
  artifactViewerArtifactId,
  artifacts,
  decision,
  decisionBusy,
  decisionError,
  runtimeMode,
  onSendMessage,
  onCancelSend,
  onSendFeedback,
  onOpenSessionDrawer,
  onOpenMobileSidebar,
  onToggleForceCanvasNext,
  onDecisionRespond,
  onOpenArtifactPanel,
  onCloseArtifactPanel,
  onDownloadArtifact,
  onDownloadAll,
}: ChatSessionScreenProps) {
  return (
    <div className="relative flex h-full min-h-0 w-full overflow-hidden">
      <div className="h-full min-h-0 min-w-0 flex-1">
        <Canvas
          className="h-full min-h-0"
          composerControls={composerControls}
          workflowPanel={workflowPanel}
          sessionId={sessionId}
          messages={messages}
          pendingMessage={pendingMessage}
          streamingAssistantMessage={streamingAssistantMessage}
          generationActive={generationActive}
          connectedOnly={connectedOnly} clarificationQualified={clarificationQualified} sendDisabled={sendDisabled}
          avatarState={avatarState}
          generationCancelling={generationCancelling}
          canCancelGeneration={canCancelGeneration}
          onSendMessage={onSendMessage}
          onCancelSend={onCancelSend}
          onSendFeedback={onSendFeedback}
          modelProvider={modelProvider}
          sessionTitle={sessionTitle}
          onOpenSessionDrawer={onOpenSessionDrawer}
          onOpenMobileSidebar={onOpenMobileSidebar}
          onOpenArtifactPanel={!artifactPanelOpen ? onOpenArtifactPanel : undefined}
          artifactsCount={artifacts.length}
          statusMessage={statusMessage}
          longPasteToFileEnabled={longPasteToFileEnabled}
          longPasteThresholdChars={longPasteThresholdChars}
          forceCanvasNext={forceCanvasNext}
          onToggleForceCanvasNext={onToggleForceCanvasNext}
          decision={decision}
          decisionBusy={decisionBusy}
          decisionError={decisionError}
          runtimeMode={runtimeMode}
          onDecisionRespond={onDecisionRespond}
        />
      </div>

      <ArtifactPanel
        isOpen={artifactPanelOpen}
        onClose={onCloseArtifactPanel}
        artifacts={artifacts}
        autoOpenArtifactId={artifactViewerArtifactId}
        onDownloadArtifact={onDownloadArtifact}
        onDownloadAll={onDownloadAll}
      />
    </div>
  );
}
