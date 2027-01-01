import type { ReactNode } from 'react';

import { ArtifactPanel } from './artifact-panel';
import { Canvas, type CanvasMessage, type CanvasSendPayload } from './canvas';
import type { Artifact } from './artifacts-sidebar';
import type { DecisionRespondChoice, SessionMode, UiDecision } from '../types';
import type { SlavikAvatarState } from './slavik-avatar';
import type { SessionSecuritySummary } from '../session-security';

type ChatSessionScreenProps = {
  composerControls?: ReactNode;
  composerDetails?: ReactNode;
  workflowPanel?: ReactNode;
  workflowPanelDocked?: boolean;
  sessionId: string | null;
  messages: CanvasMessage[];
  pendingMessage: CanvasMessage | null;
  streamingAssistantMessage: CanvasMessage | null;
  generationActive: boolean;
  avatarState?: SlavikAvatarState;
  generationCancelling: boolean;
  canCancelGeneration: boolean;
  modelProvider: string | null;
  modelName?: string | null;
  onModelSelectionRequired: () => void;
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
  sessionDrawerOpen?: boolean;
  sessionSecuritySummary?: SessionSecuritySummary;
  onOpenMobileSidebar?: () => void;
  mobileSidebarOpen?: boolean;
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
  composerDetails,
  workflowPanel,
  workflowPanelDocked,
  sessionId,
  messages,
  pendingMessage,
  streamingAssistantMessage,
  generationActive,
  avatarState,
  generationCancelling,
  canCancelGeneration,
  modelProvider,
  modelName,
  onModelSelectionRequired,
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
  sessionDrawerOpen,
  sessionSecuritySummary,
  onOpenMobileSidebar,
  mobileSidebarOpen,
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
          composerDetails={composerDetails}
          workflowPanel={workflowPanel}
          workflowPanelDocked={workflowPanelDocked}
          sessionId={sessionId}
          messages={messages}
          pendingMessage={pendingMessage}
          streamingAssistantMessage={streamingAssistantMessage}
          generationActive={generationActive}
          avatarState={avatarState}
          generationCancelling={generationCancelling}
          canCancelGeneration={canCancelGeneration}
          onSendMessage={onSendMessage}
          onCancelSend={onCancelSend}
          onSendFeedback={onSendFeedback}
          modelProvider={modelProvider}
          modelName={modelName}
          onModelSelectionRequired={onModelSelectionRequired}
          sessionTitle={sessionTitle}
          onOpenSessionDrawer={onOpenSessionDrawer}
          sessionDrawerOpen={sessionDrawerOpen}
          sessionSecuritySummary={sessionSecuritySummary}
          onOpenMobileSidebar={onOpenMobileSidebar}
          mobileSidebarOpen={mobileSidebarOpen}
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
