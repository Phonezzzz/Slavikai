import { useBrowserSubject } from './browser-subject';
import { useLanguage } from './language';
import { getReportedPlanProgress, PlanPanel } from './components/plan-panel';
import { RunStatusStrip } from './components/run-status-strip';
import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';

import type { Artifact } from './components/artifacts-sidebar';
import { ChatSessionScreen } from './components/chat-session-screen';
import { GlobalSettingsShell } from './components/global-settings-shell';
import { HostStopWarningBanner } from './components/host-stop-warning';
import { HistorySidebar } from './components/history-sidebar';
import { MobileNavigationPanel } from './components/mobile-navigation-panel';
import { SearchModal } from './components/search-modal';
import { ComposerModes } from './components/composer-modes';
import { ComposerUsage } from './components/composer-usage';
import { RouteOptionsControl } from './components/route-options-control';
import { deriveSlavikAvatarState } from './components/slavik-avatar';
import { SessionModelPicker } from './components/session-model-picker';
import { SessionControlShell } from './components/session-control-shell';
import { WorkspaceSessionScreen } from './components/workspace-session-screen';
import type { SessionTransportBridge } from './session-bridges';
import {
  DEFAULT_COMPOSER_SETTINGS,
  extractErrorMessage,
  extractFilenameFromDisposition,
  formatCompactModelLabel,
  groupSessionByDate,
  parseComposerSettings,
  parseFolders,
  parseProviderModels,
  parseSessions,
  parseUiTheme,
  parseUserMessageColor,
  sortSessionsByUpdated,
  triggerBrowserDownload,
  resolveUserMessageColor,
  userMessageForeground,
  type ComposerUiSettings,
  type UiTheme,
  type UserMessageColor,
} from './session-payload';
import {
  loadWorkspaceExplorerVisible,
  pathForView,
  saveWorkspaceExplorerVisible,
  viewFromPathname,
  type AppView,
} from './session-storage';
import type { FolderSummary, ProviderModels, SessionSummary } from './types';
import { useRepositoryActions } from './use-repository-actions';
import { useSessionOverlays } from './use-session-overlays';
import { useSessionRuntimeController } from './use-session-runtime-controller';
import { useSessionTransport } from './use-session-transport';

const SESSION_HEADER = 'X-Slavik-Session';
const SCROLLBAR_REVEAL_DISTANCE_PX = 38;

const upsertProviderModels = (
  current: ProviderModels[],
  nextProvider: ProviderModels,
): ProviderModels[] => {
  const updated = current.filter((item) => item.provider !== nextProvider.provider);
  updated.push(nextProvider);
  return updated;
};

export default function App() {
  const browserSubject = useBrowserSubject();
  const { t } = useLanguage();
  const transportRef = useRef<SessionTransportBridge | null>(null);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const [activeView, setActiveView] = useState<AppView>(() => {
    if (typeof window === 'undefined') {
      return 'chat';
    }
    return viewFromPathname(window.location.pathname);
  });
  const [workspaceExplorerVisible] = useState<boolean>(() =>
    loadWorkspaceExplorerVisible(browserSubject),
  );
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [folders, setFolders] = useState<FolderSummary[]>([]);
  const [providerModels, setProviderModels] = useState<ProviderModels[]>([]);
  const modelSummaryGeneration = useRef(0);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [modelPickerRequest, setModelPickerRequest] = useState<{ sessionId: string; sequence: number } | null>(null);
  const [composerSettings, setComposerSettings] = useState<ComposerUiSettings>(
    DEFAULT_COMPOSER_SETTINGS,
  );
  const [uiTheme, setUiTheme] = useState<UiTheme>('default');
  const [userMessageColor, setUserMessageColor] = useState<UserMessageColor>('graphite');
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [streamWarning, setStreamWarning] = useState<string | null>(null);
  const [settingsInitialTab, setSettingsInitialTab] = useState<'access' | 'api' | null>(null);

  const overlays = useSessionOverlays({ activeView });

  const loadSessions = async (): Promise<SessionSummary[]> => {
    const response = await fetch('/ui/api/sessions');
    const payload: unknown = await response.json();
    if (!response.ok) {
      throw new Error(extractErrorMessage(payload, t('Failed to load chat list.')));
    }
    const parsed = sortSessionsByUpdated(
      parseSessions((payload as { sessions?: unknown }).sessions),
    );
    setSessions(parsed);
    return parsed;
  };

  const loadFolders = async (): Promise<FolderSummary[]> => {
    const response = await fetch('/ui/api/folders');
    const payload: unknown = await response.json();
    if (!response.ok) {
      throw new Error(extractErrorMessage(payload, 'Failed to load folders.'));
    }
    const parsed = parseFolders((payload as { folders?: unknown }).folders);
    setFolders(parsed);
    return parsed;
  };

  const loadModels = async (): Promise<ProviderModels[]> => {
    const generation = ++modelSummaryGeneration.current;
    setModelsLoading(true);
    try {
      const response = await fetch('/ui/api/models?summary=1');
      const payload: unknown = await response.json();
      if (!response.ok) {
        throw new Error(extractErrorMessage(payload, 'Failed to load models.'));
      }
      const parsed = parseProviderModels((payload as { providers?: unknown }).providers);
      if (modelSummaryGeneration.current === generation) setProviderModels(parsed);
      return parsed;
    } finally {
      setModelsLoading(false);
    }
  };

  const clearPlanQuotaLock = async (provider: string): Promise<void> => {
    const response = await fetch('/ui/api/plan-quota-lock/clear', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ provider }),
    });
    const payload: unknown = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error(extractErrorMessage(payload, 'Local plan pause could not be cleared.'));
    }
    // This is a local pause receipt, not proof of available provider quota.
    // Malformed, mismatched and still-locked receipts never unlock the UI.
    if (!payload || typeof payload !== 'object'
      || (payload as { provider?: unknown }).provider !== provider
      || (payload as { quota_locked?: unknown }).quota_locked !== false) {
      throw new Error('Local plan pause was not confirmed cleared.');
    }
    setProviderModels((current) => current.map((item) => (
      item.provider === provider ? { ...item, quotaLocked: false } : item
    )));
    await loadModels().catch(() => undefined);
  };

  const loadProviderModels = async (provider: string): Promise<ProviderModels | null> => {
    const normalized = provider.trim().toLowerCase();
    if (!normalized) {
      return null;
    }
    const generation = modelSummaryGeneration.current;
    setModelsLoading(true);
    try {
      const params = new URLSearchParams({ provider: normalized, strict: '1' });
      const response = await fetch(`/ui/api/models?${params.toString()}`);
      const payload: unknown = await response.json();
      if (!response.ok) {
        throw new Error(extractErrorMessage(payload, `Failed to load ${normalized} models.`));
      }
      const parsed = parseProviderModels((payload as { providers?: unknown }).providers);
      const next = parsed.find((item) => item.provider === normalized) ?? null;
      if (next && modelSummaryGeneration.current === generation) {
        setProviderModels((current) => upsertProviderModels(current, next));
      }
      return modelSummaryGeneration.current === generation ? next : null;
    } finally {
      setModelsLoading(false);
    }
  };

  const startLocalOllama = async (): Promise<ProviderModels | null> => {
    setModelsLoading(true);
    try {
      const response = await fetch('/ui/api/local/ollama/start', { method: 'POST' });
      const payload: unknown = await response.json();
      if (!response.ok) {
        throw new Error(extractErrorMessage(payload, 'Failed to start Local Ollama.'));
      }
      const body = payload as { provider?: unknown; models?: unknown };
      const provider = typeof body.provider === 'string' ? body.provider : 'local';
      const models = Array.isArray(body.models)
        ? body.models.filter((item): item is string => typeof item === 'string')
        : [];
      const next: ProviderModels = { provider, models, error: null };
      setProviderModels((current) => upsertProviderModels(current, next));
      return next;
    } finally {
      setModelsLoading(false);
    }
  };

  const loadComposerSettings = async (): Promise<ComposerUiSettings> => {
    const response = await fetch('/ui/api/settings');
    const payload: unknown = await response.json();
    if (!response.ok) {
      throw new Error(extractErrorMessage(payload, 'Failed to load composer settings.'));
    }
    const parsed = parseComposerSettings(payload);
    setComposerSettings(parsed);
    setUiTheme(parseUiTheme(payload));
    setUserMessageColor(parseUserMessageColor(payload));
    return parsed;
  };

  const runtime = useSessionRuntimeController({
    sessionHeader: SESSION_HEADER,
    providerModels,
    loadSessions,
    loadModels,
    loadComposerSettings,
    onStatusMessage: setStatusMessage,
    transportRef,
  });

  const transport = useSessionTransport({
    sessionHeader: SESSION_HEADER,
    selectedConversation: runtime.selectedConversation,
    forceCanvasNext: overlays.forceCanvasNext,
    consumeForceCanvasNext: overlays.consumeForceCanvasNext,
    onSessionIdChange: async (sessionId) => {
      overlays.resetSessionSurfaceState();
      await runtime.handleSelectConversation(sessionId);
    },
    onStatusMessage: setStatusMessage,
    onStreamWarning: setStreamWarning,
    onRuntimePayload: runtime.applyRuntimePayload,
    onWorkflowSnapshotStart: runtime.captureWorkflowVersion,
    onWorkflowSnapshotPayload: runtime.applyWorkflowSnapshotPayload,
    onOpenStreamedArtifact: overlays.openStreamedArtifact,
    setArtifactViewerArtifactId: overlays.setArtifactViewerArtifactId,
    loadSessions,
    onPlanQuotaExhausted: () => { void loadModels().catch(() => undefined); },
  });
  transportRef.current = transport.bridge;

  const repositoryActions = useRepositoryActions({
    sessionId: runtime.selectedConversation,
    sessionHeader: SESSION_HEADER,
    workspaceRoot: runtime.workspaceRoot,
    pendingDecision: runtime.pendingDecision,
    transportRef,
    applyRuntimePayload: runtime.applyRuntimePayload,
    loadSessions,
    onStatusMessage: setStatusMessage,
  });

  useEffect(() => { setModelPickerRequest(null); }, [runtime.selectedConversation]);
  const modelLabel = formatCompactModelLabel(
    runtime.selectedModel,
    providerModels,
    t('Model'),
  );
  const sessionTitle =
    sessions.find((session) => session.session_id === runtime.selectedConversation)?.title ??
    null;
  // A generation ending can mean completion, STOP or a transport failure.
  // Never infer success simply from the absence of an active request.
  const slavikAvatarState = deriveSlavikAvatarState({
    generationActive: transport.generationActive,
    generationCancelling: transport.generationCancelling,
    toolRunning: transport.streamingAssistantCanvasMessage?.toolActivity?.some((a) => a.status === 'running'),
    toolError: transport.streamingAssistantCanvasMessage?.toolActivity?.some((a) => a.status === 'error'),
    waitingApproval: runtime.pendingDecision?.blocking === true && runtime.pendingDecision.status === 'pending',
    agentWorking: runtime.activeTask?.status === 'running' || runtime.activePlan?.status === 'running' || !!transport.streamingAssistantCanvasMessage?.content,
    autoStatus: runtime.autoState?.status ?? null,
    runtimeUnknown: runtime.activeTask?.status === 'unknown' || runtime.activePlan?.status === 'unknown'
      || runtime.pendingDecision?.status === 'unknown' || runtime.pendingDecision?.unreadable === true,
  });
  const selectedModelValue = runtime.selectedModel
    ? `${runtime.selectedModel.provider}::${runtime.selectedModel.model}`
    : null;
  const historyChats = useMemo(
    () =>
      sessions.map((session) => ({
        id: session.session_id,
        title: session.title,
        messageCount: session.message_count,
        chatMessageCount: session.chat_message_count,
        workspaceMessageCount: session.workspace_message_count,
        date: session.updated_at,
        group: groupSessionByDate(session.updated_at),
      })),
    [sessions],
  );
  const searchChats = useMemo(
    () =>
      sessions.map((session) => ({
        id: session.session_id,
        title: session.title,
        date: session.updated_at,
        messageCount: session.message_count,
        preview: '',
      })),
    [sessions],
  );

  useEffect(() => {
    if (typeof window === 'undefined') {
      return;
    }
    let raf = 0;
    const clearReveal = () => {
      const elements = document.querySelectorAll<HTMLElement>('[data-scrollbar="auto"]');
      elements.forEach((element) => element.classList.remove('scrollbar-reveal'));
    };
    const handleMove = (event: MouseEvent) => {
      const x = event.clientX;
      const y = event.clientY;
      if (raf) {
        cancelAnimationFrame(raf);
      }
      raf = window.requestAnimationFrame(() => {
        const elements = document.querySelectorAll<HTMLElement>('[data-scrollbar="auto"]');
        elements.forEach((element) => {
          const rect = element.getBoundingClientRect();
          const hasVertical = element.scrollHeight > element.clientHeight;
          const hasHorizontal = element.scrollWidth > element.clientWidth;
          let reveal = false;

          if (hasVertical) {
            const withinY = y >= rect.top && y <= rect.bottom;
            const nearRight = x >= rect.right - SCROLLBAR_REVEAL_DISTANCE_PX && x <= rect.right;
            reveal = withinY && nearRight;
          }

          if (!reveal && hasHorizontal) {
            const withinX = x >= rect.left && x <= rect.right;
            const nearBottom = y >= rect.bottom - SCROLLBAR_REVEAL_DISTANCE_PX && y <= rect.bottom;
            reveal = withinX && nearBottom;
          }

          element.classList.toggle('scrollbar-reveal', reveal);
        });
      });
    };

    window.addEventListener('mousemove', handleMove, { passive: true });
    window.addEventListener('mouseleave', clearReveal);
    window.addEventListener('blur', clearReveal);

    return () => {
      window.removeEventListener('mousemove', handleMove);
      window.removeEventListener('mouseleave', clearReveal);
      window.removeEventListener('blur', clearReveal);
      if (raf) {
        cancelAnimationFrame(raf);
      }
      clearReveal();
    };
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined') {
      return undefined;
    }
    const syncViewFromLocation = () => {
      setActiveView(viewFromPathname(window.location.pathname));
    };
    syncViewFromLocation();
    window.addEventListener('popstate', syncViewFromLocation);
    return () => {
      window.removeEventListener('popstate', syncViewFromLocation);
    };
  }, []);

  useEffect(() => {
    saveWorkspaceExplorerVisible(browserSubject, workspaceExplorerVisible);
  }, [workspaceExplorerVisible]);

  const setView = (view: AppView) => {
    setActiveView(view);
    if (typeof window === 'undefined') {
      return;
    }
    const nextPath = pathForView(view);
    if (window.location.pathname === nextPath) {
      return;
    }
    window.history.pushState({ view }, '', nextPath);
  };

  const handleWorkspaceSidebarAction = () => {
    setView(activeView === 'workspace' ? 'chat' : 'workspace');
  };

  const createFolder = async (name: string): Promise<FolderSummary> => {
    const response = await fetch('/ui/api/folders', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ name }),
    });
    const payload: unknown = await response.json();
    if (!response.ok) {
      throw new Error(extractErrorMessage(payload, 'Failed to create folder.'));
    }
    const folder = (payload as { folder?: unknown }).folder;
    const parsed = parseFolders(folder ? [folder] : []);
    if (parsed.length === 0) {
      throw new Error('Failed to create folder.');
    }
    return parsed[0];
  };

  const renameSession = async (sessionId: string, title: string): Promise<void> => {
    const response = await fetch(`/ui/api/sessions/${encodeURIComponent(sessionId)}/title`, {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ title }),
    });
    const payload: unknown = await response.json();
    if (!response.ok) {
      throw new Error(extractErrorMessage(payload, 'Failed to rename chat.'));
    }
  };

  const moveSessionToFolder = async (
    sessionId: string,
    folderId: string | null,
  ): Promise<void> => {
    const response = await fetch(`/ui/api/sessions/${encodeURIComponent(sessionId)}/folder`, {
      method: 'PUT',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ folder_id: folderId }),
    });
    const payload: unknown = await response.json();
    if (!response.ok) {
      throw new Error(extractErrorMessage(payload, 'Failed to move chat to folder.'));
    }
  };

  const handleCreateFolder = async () => {
    if (typeof window === 'undefined') {
      return;
    }
    const name = window.prompt(t('Folder name'));
    if (!name || !name.trim()) {
      return;
    }
    try {
      await createFolder(name.trim());
      await loadFolders();
      setStatusMessage(null);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to create folder.';
      setStatusMessage(message);
    }
  };

  const handleRenameChat = async (sessionId: string) => {
    if (typeof window === 'undefined') {
      return;
    }
    const session = sessions.find((item) => item.session_id === sessionId);
    const currentTitle = session?.title ?? '';
    const nextTitle = window.prompt(t('Rename chat'), currentTitle);
    if (!nextTitle || !nextTitle.trim()) {
      return;
    }
    try {
      await renameSession(sessionId, nextTitle.trim());
      await loadSessions();
      setStatusMessage(null);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to rename chat.';
      setStatusMessage(message);
    }
  };

  const handleMoveChatToFolder = async (sessionId: string, folderId: string | null) => {
    try {
      await moveSessionToFolder(sessionId, folderId);
      await loadSessions();
      setStatusMessage(null);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : 'Failed to move chat to folder.';
      setStatusMessage(message);
    }
  };

  const handleSettingsSaved = async () => {
    try {
      await Promise.all([loadModels(), loadComposerSettings(), loadSessions()]);
      setStatusMessage(t('Settings saved.'));
    } catch (error) {
      const message =
        error instanceof Error ? error.message : 'Settings saved, but models refresh failed.';
      setStatusMessage(message);
    }
  };

  const extractErrorFromResponse = async (
    response: Response,
    fallback: string,
  ): Promise<string> => {
    try {
      const payload: unknown = await response.json();
      return extractErrorMessage(payload, fallback);
    } catch {
      return fallback;
    }
  };

  const handleDownloadArtifact = async (artifact: Artifact) => {
    if (!runtime.selectedConversation) {
      return;
    }
    try {
      if (artifact.sourceArtifactId) {
        const response = await fetch(
          `/ui/api/sessions/${encodeURIComponent(runtime.selectedConversation)}/artifacts/${encodeURIComponent(
            artifact.sourceArtifactId,
          )}/download`,
          {
            headers: {
              [SESSION_HEADER]: runtime.selectedConversation,
            },
          },
        );
        if (!response.ok) {
          throw new Error(await extractErrorFromResponse(response, 'Failed to download artifact.'));
        }
        const blob = await response.blob();
        const fallbackName = artifact.fileName?.trim() || `${artifact.name}.${artifact.type.toLowerCase()}`;
        const fileName = extractFilenameFromDisposition(
          response.headers.get('Content-Disposition'),
          fallbackName,
        );
        triggerBrowserDownload(blob, fileName);
        setStatusMessage(null);
        return;
      }
      if (artifact.sessionFilePath) {
        const response = await fetch(
          `/ui/api/sessions/${encodeURIComponent(runtime.selectedConversation)}/files/download?path=${encodeURIComponent(
            artifact.sessionFilePath,
          )}`,
          {
            headers: {
              [SESSION_HEADER]: runtime.selectedConversation,
            },
          },
        );
        if (!response.ok) {
          throw new Error(await extractErrorFromResponse(response, 'Failed to download file.'));
        }
        const blob = await response.blob();
        const fallbackName = artifact.sessionFilePath.split('/').pop() || artifact.name;
        const fileName = extractFilenameFromDisposition(
          response.headers.get('Content-Disposition'),
          fallbackName,
        );
        triggerBrowserDownload(blob, fileName);
        setStatusMessage(null);
        return;
      }
      const fallbackName = artifact.fileName?.trim() || `${artifact.name}.${artifact.type.toLowerCase()}`;
      triggerBrowserDownload(
        new Blob([artifact.content ?? ''], { type: 'text/plain' }),
        fallbackName,
      );
      setStatusMessage(null);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to download artifact.';
      setStatusMessage(message);
    }
  };

  const handleDownloadAllArtifacts = async () => {
    if (!runtime.selectedConversation) {
      return;
    }
    try {
      const response = await fetch(
        `/ui/api/sessions/${encodeURIComponent(runtime.selectedConversation)}/artifacts/download-all`,
        {
          headers: {
            [SESSION_HEADER]: runtime.selectedConversation,
          },
        },
      );
      if (!response.ok) {
        throw new Error(await extractErrorFromResponse(response, 'No downloadable file artifacts.'));
      }
      const blob = await response.blob();
      const fileName = extractFilenameFromDisposition(
        response.headers.get('Content-Disposition'),
        'artifacts.zip',
      );
      triggerBrowserDownload(blob, fileName);
      setStatusMessage(null);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to download artifacts.';
      setStatusMessage(message);
    }
  };

  const handleSendFeedback = async (
    interactionId: string,
    rating: 'good' | 'bad',
  ): Promise<boolean> => {
    try {
      const response = await fetch('/ui/api/feedback', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          interaction_id: interactionId,
          rating,
          labels: [],
          free_text: null,
        }),
      });
      const payload: unknown = await response.json();
      if (!response.ok) {
        throw new Error(extractErrorMessage(payload, 'Failed to save feedback.'));
      }
      setStatusMessage(null);
      return true;
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to save feedback.';
      setStatusMessage(message);
      return false;
    }
  };

  return (
    <div
      // bg-zinc-950 is remapped per data-ui-theme (oled: #000,
      // warm: #161310), so theme preview needs no class swap.
      className="flex h-screen overflow-hidden text-foreground bg-zinc-950"
      data-ui-theme={uiTheme}
      style={{ '--user-message-bg': resolveUserMessageColor(userMessageColor), '--user-message-fg': userMessageForeground(userMessageColor) } as CSSProperties}
    >
      <MobileNavigationPanel open={mobileSidebarOpen} onClose={() => setMobileSidebarOpen(false)}>
      <HistorySidebar
        chats={historyChats}
        folders={folders.map((folder) => ({ id: folder.folder_id, name: folder.name }))}
        activeChatId={runtime.selectedConversation}
        primaryChat={runtime.primaryChat}
        primaryBusy={runtime.primaryBusy}
        primaryCanDesignate={runtime.primaryCanDesignate}
        onSetPrimaryChat={(id, observed) => { void runtime.handleSetPrimaryChat(id, observed); }}
        onRefreshPrimaryChat={() => { void runtime.refreshPrimaryChat(); }}
        onSelectChat={(sessionId) => {
          setMobileSidebarOpen(false);
          setView('chat');
          overlays.resetSessionSurfaceState();
          void runtime.handleSelectConversation(sessionId);
        }}
        onNewChat={() => {
          setMobileSidebarOpen(false);
          setView('chat');
          overlays.resetSessionSurfaceState();
          void runtime.handleCreateConversation();
        }}
        onDeleteChat={(sessionId) => {
          void runtime.handleDeleteConversation(sessionId);
        }}
        onRenameChat={(sessionId) => {
          void handleRenameChat(sessionId);
        }}
        onMoveChatToFolder={(sessionId, folderId) => {
          void handleMoveChatToFolder(sessionId, folderId);
        }}
        onOpenSearch={() => {
          setMobileSidebarOpen(false);
          overlays.setSearchOpen(true);
        }}
        onOpenWorkspace={() => {
          setMobileSidebarOpen(false);
          handleWorkspaceSidebarAction();
        }}
        onOpenSettings={(section) => {
          setMobileSidebarOpen(false);
          setSettingsInitialTab(section ?? null);
          overlays.setSettingsOpen(true);
        }}
        onCreateFolder={() => {
          void handleCreateFolder();
        }}
        onCloseMobile={() => setMobileSidebarOpen(false)}
        compact={false}
        avatarState={slavikAvatarState}
        workspaceActive={activeView === 'workspace'}
        className="border-r border-white/5"
      />
      </MobileNavigationPanel>

      <div className="relative flex h-full min-h-0 min-w-0 flex-1 overflow-hidden">
        <div className="flex min-w-0 flex-1 flex-col">
          <HostStopWarningBanner message={transport.hostStopWarning} />
          <div className="min-h-0 flex-1">
          <ChatSessionScreen
            workflowPanelDocked={runtime.selectedConversation !== null
              && getReportedPlanProgress(runtime.sessionMode, runtime.activePlan, runtime.activeTask) !== null}
            workflowPanel={runtime.sessionMode === 'plan' || runtime.sessionMode === 'act'
              || runtime.activePlan?.status === 'unknown' || runtime.activeTask?.status === 'unknown' ? <PlanPanel
              key={runtime.selectedConversation}
              mode={runtime.sessionMode} plan={runtime.activePlan} task={runtime.activeTask}
              modeTransitions={runtime.modeTransitions}
              planCancel={runtime.planCancel}
              busy={runtime.modeBusy || runtime.decisionBusy || transport.generationActive || transport.generationCancelling}
              cancelling={runtime.planCancelling}
              blocked={runtime.pendingDecision?.status === 'unknown' || runtime.pendingDecision?.unreadable === true
                || (runtime.pendingDecision?.blocking === true
                  && (runtime.pendingDecision.status === 'pending' || runtime.pendingDecision.status === 'executing'))}
              error={runtime.modeError}
              onDraft={runtime.handlePlanDraft} onApprove={runtime.handlePlanApprove}
              onExecute={runtime.handlePlanExecute} onCancel={runtime.handlePlanCancel}
            /> : runtime.sessionMode === 'auto' || (runtime.autoState && runtime.autoState.status !== 'idle') ? <RunStatusStrip
              key={runtime.selectedConversation}
              mode={runtime.sessionMode} activePlan={runtime.activePlan}
              activeTask={runtime.activeTask} autoState={runtime.autoState}
              decision={runtime.pendingDecision}
              sessionId={runtime.selectedConversation} sessionHeader={SESSION_HEADER}
              generationActive={transport.generationActive} generationCancelling={transport.generationCancelling}
            /> : null}
            composerControls={
              <div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex min-w-0 flex-wrap items-center gap-2">
                  <SessionModelPicker
                    key={`model-picker:${runtime.selectedConversation ?? ''}`}
                    sessionId={runtime.selectedConversation}
                    modelLabel={modelLabel}
                    providerModels={providerModels}
                    selectedModelValue={selectedModelValue}
                    modelsLoading={modelsLoading}
                    savingModel={runtime.savingModel}
                    openRequest={modelPickerRequest?.sessionId === runtime.selectedConversation ? modelPickerRequest?.sequence : undefined}
                    onOpenModelSettings={() => { setSettingsInitialTab('api'); overlays.setSettingsOpen(true); }}
                    onLoadProviderModels={loadProviderModels}
                    onStartLocalOllama={startLocalOllama}
                    onSelectModel={(provider, model) => { void runtime.handleSetModel(provider, model); }}
                    onClearPlanQuotaLock={clearPlanQuotaLock}
                  />
                  <RouteOptionsControl
                    key={`route-options:${runtime.selectedConversation ?? ''}`}
                    state={runtime.routeOptionsState}
                    busy={runtime.modeBusy || transport.generationActive || transport.generationCancelling || runtime.decisionBusy
                      || runtime.activeTask?.status === 'running' || runtime.activePlan?.status === 'running'
                      || runtime.activeTask?.status === 'unknown' || runtime.activePlan?.status === 'unknown'}
                    saving={runtime.savingRouteOptions || runtime.savingModel}
                    hasModel={runtime.selectedModel !== null}
                    onChange={(options) => { void runtime.handleSetRouteOptions(options); }}
                  />
                  <ComposerModes
                    sessionId={runtime.selectedConversation}
                    mode={runtime.sessionMode}
                    transitions={runtime.modeTransitions}
                    busy={runtime.modeBusy || transport.generationActive || transport.generationCancelling || runtime.decisionBusy
                      || runtime.activeTask?.status === 'running' || runtime.activePlan?.status === 'running'
                      || runtime.activeTask?.status === 'unknown' || runtime.activePlan?.status === 'unknown'}
                    decision={runtime.pendingDecision}
                    onChangeMode={runtime.handleChangeMode}
                  />
                </div>
              </div>
              </div>
            }
            composerDetails={transport.lastUsage || runtime.selectedModel ? <ComposerUsage key={runtime.selectedConversation}
              usage={transport.lastUsage} selectedModel={runtime.selectedModel}
              routeState={runtime.routeOptionsState} providers={providerModels} /> : null}
            onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
            mobileSidebarOpen={mobileSidebarOpen}
            sessionId={runtime.selectedConversation}
            messages={transport.canvasMessages}
            pendingMessage={transport.pendingCanvasMessage}
            streamingAssistantMessage={transport.streamingAssistantCanvasMessage}
            generationActive={transport.generationActive}
            avatarState={slavikAvatarState}
            generationCancelling={transport.generationCancelling}
            canCancelGeneration={transport.canCancelGeneration}
            modelProvider={runtime.selectedModel?.provider ?? null}
            modelName={runtime.selectedModel?.model ?? null}
            onModelSelectionRequired={() => {
              const sessionId = runtime.selectedConversation;
              if (!sessionId) { setStatusMessage(t('Chat is not ready yet.')); return; }
              setModelPickerRequest(previous => ({ sessionId, sequence: (previous?.sequence ?? 0) + 1 }));
            }}
            sessionTitle={sessionTitle}
            statusMessage={statusMessage ?? streamWarning}
            longPasteToFileEnabled={composerSettings.longPasteToFileEnabled}
            longPasteThresholdChars={composerSettings.longPasteThresholdChars}
            forceCanvasNext={overlays.forceCanvasNext}
            artifactPanelOpen={overlays.artifactPanelOpen}
            artifactViewerArtifactId={overlays.artifactViewerArtifactId}
            artifacts={transport.artifacts}
            decision={runtime.pendingDecision}
            decisionBusy={runtime.decisionBusy || runtime.modeBusy}
            decisionError={runtime.decisionError}
            runtimeMode={runtime.sessionMode}
            onSendMessage={transport.handleSendChat}
            onCancelSend={transport.handleCancelChat}
            onSendFeedback={handleSendFeedback}
            onOpenSessionDrawer={() => overlays.setSessionDrawerOpen(true)}
            sessionDrawerOpen={overlays.sessionDrawerOpen}
            sessionSecuritySummary={runtime.sessionSecuritySummary}
            onToggleForceCanvasNext={() => overlays.setForceCanvasNext((prev) => !prev)}
            onDecisionRespond={(choice, editedAction) => {
              void runtime.handleDecisionRespond(
                choice,
                editedAction,
                repositoryActions.handleDecisionResume,
                repositoryActions.handleDecisionRejected,
              );
            }}
            onOpenArtifactPanel={() => {
              overlays.setArtifactViewerArtifactId(null);
              overlays.setArtifactPanelOpen(true);
            }}
            onCloseArtifactPanel={() => {
              overlays.setArtifactPanelOpen(false);
              overlays.setArtifactViewerArtifactId(null);
            }}
            onDownloadArtifact={handleDownloadArtifact}
            onDownloadAll={handleDownloadAllArtifacts}
          />
          </div>
        </div>
        {activeView === 'workspace' ? (
          <div className="h-full min-h-0 w-[48vw] min-w-[420px] max-w-[920px] border-l border-zinc-800 bg-zinc-950 shadow-[-12px_0_30px_rgba(0,0,0,0.28)] max-lg:absolute max-lg:inset-y-0 max-lg:right-0 max-lg:z-20 max-lg:w-[min(92vw,760px)] max-lg:min-w-0">
            <WorkspaceSessionScreen
              sessionId={runtime.selectedConversation}
              sessionHeader={SESSION_HEADER}
              modelLabel={modelLabel}
              workspaceRoot={runtime.workspaceRoot}
              sessionPolicyLabel={runtime.sessionSecuritySummary.policyLabel}
              sessionYoloActive={runtime.sessionSecuritySummary.yoloActive}
              sessionSafeMode={runtime.sessionSecuritySummary.safeMode}
              messages={[]}
              computerEvents={runtime.computerEvents}
              generationActive={transport.generationActive}
              canCancelRun={transport.canCancelGeneration}
              onCancelRun={transport.handleCancelChat}
              statusMessage={statusMessage ?? streamWarning}
              onBackToChat={() => {
                setView('chat');
              }}
              onOpenSessionDrawer={() => overlays.setSessionDrawerOpen(true)}
              onApplyWorkspaceRoot={runtime.applyWorkspaceRoot}
              mode={runtime.sessionMode}
              activePlan={runtime.activePlan}
              activeTask={runtime.activeTask}
              autoState={runtime.autoState}
              decision={runtime.pendingDecision}
              decisionBusy={runtime.decisionBusy || runtime.modeBusy}
              decisionError={runtime.decisionError}
              onDecisionRespond={(choice, editedAction) => {
                void runtime.handleDecisionRespond(
                  choice,
                  editedAction,
                  repositoryActions.handleDecisionResume,
                  repositoryActions.handleDecisionRejected,
                );
              }}
              refreshToken={repositoryActions.workspaceRefreshToken}
              gitDecisionOutcome={repositoryActions.gitDecisionOutcome}
              terminalDecisionOutcome={repositoryActions.terminalDecisionOutcome}
              explorerVisible={workspaceExplorerVisible}
            />
          </div>
        ) : null}
      </div>

      <SearchModal
        isOpen={overlays.searchOpen}
        onClose={() => overlays.setSearchOpen(false)}
        chats={searchChats}
        onSelectChat={(sessionId) => {
          setView('chat');
          overlays.resetSessionSurfaceState();
          void runtime.handleSelectConversation(sessionId);
          overlays.setSearchOpen(false);
        }}
        onNewChat={() => {
          setView('chat');
          overlays.resetSessionSurfaceState();
          void runtime.handleCreateConversation();
        }}
      />

      <SessionControlShell
        isOpen={overlays.sessionDrawerOpen}
        onClose={() => overlays.setSessionDrawerOpen(false)}
        onSaveSettled={(savedSessionId) => {
          // Ошибка refresh уже оставляет сводку явно недоступной.
          void runtime.refreshSessionSecuritySummary(savedSessionId).catch(() => undefined);
        }}
        sessionId={runtime.selectedConversation}
        sessionHeader={SESSION_HEADER}
        mode={runtime.sessionMode}
        modelLabel={modelLabel}
        selectedModelValue={selectedModelValue}
      />

      <GlobalSettingsShell
        isOpen={overlays.settingsOpen}
        initialTab={settingsInitialTab}
        githubImport={runtime.selectedConversation && runtime.selectedModel && runtime.sessionMode !== 'unknown'
          ? {state:'available',sessionId:runtime.selectedConversation,pendingDecision:runtime.pendingDecision,
            onImport:repositoryActions.handleWorkspaceGithubImport}
          : {state:'session_required'}}
        onClose={() => {
          overlays.setSettingsOpen(false);
          setSettingsInitialTab(null);
        }}
        onSaved={() => {
          void handleSettingsSaved();
        }}
        onRefreshModels={loadModels}
      />
    </div>
  );
}
