import { useBrowserSubject } from './browser-subject';
import { useEffect, useRef, useState } from 'react';
import type { WorkspaceGithubImportResult } from './components/repository-panel';

import type { SessionTransportBridge } from './session-bridges';
import { extractErrorMessage, extractSessionIdFromPayload, parseUiDecision } from './session-payload';
import { saveLastSessionId } from './session-storage';
import type { UiDecision } from './types';

// Human labels for known agent (auto) run statuses; unknown statuses are
// shown as-is rather than invented.
const AGENT_STATUS_LABELS: Record<string, string> = {
  idle: 'ожидание',
  running: 'выполняется',
  planning: 'планирование',
  coding: 'написание кода',
  merging: 'слияние изменений',
  verifying: 'проверка результата',
  waiting_approval: 'ожидает подтверждения',
  completed: 'завершено',
  failed_conflict: 'ошибка: конфликт изменений',
  failed_verifier: 'ошибка: проверка не пройдена',
  failed_worker: 'ошибка исполнителя',
  failed_internal: 'внутренняя ошибка',
  cancelled: 'отменено',
};

export type GitDecisionOutcome = {
  kind: 'success' | 'rejected' | 'failed';
  message: string;
};

export type TerminalDecisionOutcome = {
  decisionId: string;
  sessionId: string;
  workspaceRoot: string;
  lines: string[];
};

export type RepositoryActionsResult = {
  workspaceRefreshToken: number;
  gitDecisionOutcome: GitDecisionOutcome | null;
  terminalDecisionOutcome: TerminalDecisionOutcome | null;
  handleWorkspaceGithubImport: (
    repoUrl: string,
    branch?: string,
  ) => Promise<WorkspaceGithubImportResult>;
  handleDecisionResume: (resume: unknown) => void;
  handleDecisionRejected: () => void;
};

type UseRepositoryActionsOptions = {
  sessionId: string | null;
  sessionHeader: string;
  workspaceRoot?: string;
  pendingDecision: UiDecision | null;
  transportRef: React.MutableRefObject<SessionTransportBridge | null>;
  applyRuntimePayload: (payload: unknown) => void;
  loadSessions: () => Promise<unknown>;
  onStatusMessage: (message: string | null) => void;
};

export function useRepositoryActions({
  sessionId,
  sessionHeader,
  workspaceRoot = "",
  pendingDecision,
  transportRef,
  applyRuntimePayload,
  loadSessions,
  onStatusMessage,
}: UseRepositoryActionsOptions): RepositoryActionsResult {
  const browserSubject = useBrowserSubject();
  const currentSessionRef = useRef(sessionId);
  currentSessionRef.current = sessionId;
  const [workspaceRefreshToken, setWorkspaceRefreshToken] = useState(0);
  const [gitDecisionOutcome, setGitDecisionOutcome] = useState<GitDecisionOutcome | null>(null);

  const [terminalDecisionOutcome, setTerminalDecisionOutcome] = useState<TerminalDecisionOutcome | null>(null);

  useEffect(() => {
    setGitDecisionOutcome(null);
    setTerminalDecisionOutcome(null);
  }, [sessionId, workspaceRoot]);

  useEffect(() => {
    if (pendingDecision?.status !== 'pending' || !pendingDecision.context) {
      return;
    }
    const context = pendingDecision.context as Record<string, unknown>;
    if (context.source_endpoint === 'workspace.git') {
      setGitDecisionOutcome(null);
    }
  }, [pendingDecision?.id, pendingDecision?.status]);

  const handleWorkspaceGithubImport = async (
    repoUrl: string,
    branch?: string,
  ): Promise<WorkspaceGithubImportResult> => {
    if (!sessionId) {
      throw new Error('No active session. Create chat first.');
    }
    const epoch = transportRef.current?.captureGenerationSnapshot().conversationEpoch;
    const stillCurrent = () => currentSessionRef.current === sessionId
      && transportRef.current?.captureGenerationSnapshot().conversationEpoch === epoch;
    if (!stillCurrent()) throw new Error('Current chat changed; import status is unconfirmed here.');
    const normalizedRepoUrl = repoUrl.trim();
    if (!normalizedRepoUrl) {
      throw new Error('Repository URL is required.');
    }
    const normalizedBranch = (branch ?? '').trim();
    const args = normalizedBranch
      ? `${normalizedRepoUrl} --branch ${normalizedBranch}`
      : normalizedRepoUrl;

    const response = await fetch('/ui/api/tools/project', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        [sessionHeader]: sessionId,
      },
      body: JSON.stringify({
        command: 'github_import',
        args,
      }),
    });
    const payload: unknown = await response.json();
    if (!response.ok) {
      throw new Error(extractErrorMessage(payload, 'Failed to run GitHub import.'));
    }

    const headerSession = response.headers.get(sessionHeader)?.trim();
    const payloadSession = extractSessionIdFromPayload(payload);
    if ((!headerSession && !payloadSession) || (headerSession && headerSession !== sessionId)
        || (payloadSession && payloadSession !== sessionId) || !stillCurrent()) {
      throw new Error('Current chat changed; import status is unconfirmed here.');
    }
    saveLastSessionId(browserSubject, sessionId);

    transportRef.current?.applySessionPayload(payload, { applyDisplay: false });
    applyRuntimePayload(payload);
    // A best-effort list refresh is not proof of clone success or failure.
    await loadSessions().catch(() => undefined);
    if (!stillCurrent()) throw new Error('Current chat changed; import status is unconfirmed here.');
    const body = payload as { decision?: unknown; github_import?: unknown };
    if (body.github_import !== undefined) {
      const evidence = body.github_import as { cloned?: unknown; indexed?: unknown } | null;
      if (evidence?.cloned === false) throw new Error('GitHub repository was not cloned.');
      if (evidence?.cloned !== true) throw new Error('GitHub import result is unconfirmed.');
      setWorkspaceRefreshToken((value) => value + 1);
      if (evidence.indexed !== true) {
        return { status: 'partial', message: evidence.indexed === false
          ? 'Repository cloned; indexing failed.' : 'Repository cloned; indexing unconfirmed.' };
      }
      return { status: 'done', message: 'GitHub import completed.' };
    }
    const decision = parseUiDecision(body.decision);
    if (decision?.status === 'unknown' || decision?.unreadable === true) {
      return { status: 'pending', message: 'Import decision is unreadable; result unconfirmed.' };
    }
    if (decision?.status === 'pending' && decision.blocking === true) {
      return { status: 'pending', message: 'Close Settings to review approval in the current chat.' };
    }
    throw new Error('GitHub import result is unconfirmed.');
  };

  const handleDecisionResume = (resume: unknown) => {
    if (!resume || typeof resume !== 'object') {
      onStatusMessage(null);
      return;
    }
    const payload = resume as {
      ok?: unknown;
      data?: unknown;
      source_endpoint?: unknown;
      tool_name?: unknown;
      error?: unknown;
    };
    if (payload.source_endpoint === 'workspace.tool'
        && (payload.tool_name === 'desktop_shell' || payload.tool_name === 'workspace_terminal_run')) {
      const data = payload.data && typeof payload.data === 'object'
        ? payload.data as Record<string, unknown> : {};
      const lines: string[] = [];
      if (typeof data.output === 'string' && data.output) lines.push(data.output);
      if (typeof data.stderr === 'string' && data.stderr) lines.push(`stderr: ${data.stderr}`);
      if (typeof payload.error === 'string' && payload.error) lines.push(`error: ${payload.error}`);
      const exit = typeof data.exit_code === 'number' && Number.isInteger(data.exit_code)
        ? data.exit_code : 'unknown';
      const cwd = typeof data.cwd === 'string' && data.cwd ? data.cwd : 'unknown';
      lines.push(`exit=${exit} cwd=${cwd}`);
      if (sessionId && pendingDecision?.id) {
        setTerminalDecisionOutcome({ decisionId: pendingDecision.id, sessionId, workspaceRoot, lines });
      }
      if (payload.ok === true) setWorkspaceRefreshToken((value) => value + 1);
      onStatusMessage(null);
      return;
    }
    if (payload.source_endpoint === 'workspace.git') {
      const data = payload.data && typeof payload.data === 'object'
        ? (payload.data as { message?: unknown; operation?: unknown })
        : null;
      const operation = data && typeof data.operation === 'string' && data.operation.trim()
        ? data.operation.trim()
        : 'operation';
      const resultMessage = data && typeof data.message === 'string' && data.message.trim()
        ? data.message.trim()
        : null;
      if (payload.ok === true) {
        setGitDecisionOutcome({
          kind: 'success',
          message: resultMessage && resultMessage !== 'ok'
            ? resultMessage
            : `Git ${operation} completed.`,
        });
      } else {
        setGitDecisionOutcome({
          kind: 'failed',
          message:
            typeof payload.error === 'string' && payload.error.trim()
              ? payload.error
              : resultMessage ?? `Git ${operation} failed.`,
        });
      }
      onStatusMessage(null);
      return;
    }
    if (payload.source_endpoint !== 'project.command') {
      if (payload.source_endpoint !== 'auto.run') {
        onStatusMessage(null);
        return;
      }
      const data = payload.data && typeof payload.data === 'object'
        ? (payload.data as { output?: unknown; status?: unknown })
        : null;
      const statusRaw = data && typeof data.status === 'string' ? data.status : null;
      const outputRaw = data && typeof data.output === 'string' ? data.output : null;
      if (payload.ok === true) {
        if (outputRaw && outputRaw.trim()) {
          onStatusMessage(outputRaw.trim());
        } else if (statusRaw) {
          onStatusMessage(`Агент: ${AGENT_STATUS_LABELS[statusRaw] ?? statusRaw}`);
        } else {
          onStatusMessage('Работа агента продолжена.');
        }
      } else {
        onStatusMessage(
          typeof payload.error === 'string' && payload.error.trim() ? payload.error : 'Работа агента завершилась с ошибкой.',
        );
      }
      return;
    }

    const toolName = typeof payload.tool_name === 'string' ? payload.tool_name : 'project';
    const data = payload.data && typeof payload.data === 'object'
      ? (payload.data as { command?: unknown; output?: unknown; result?: unknown })
      : null;
    const command = data && typeof data.command === 'string' ? data.command : null;
    if (command === 'github_import') {
      if (payload.ok === true) setWorkspaceRefreshToken((value) => value + 1);
      const result = typeof data?.result === 'string' && data.result.trim() ? data.result.trim() : null;
      onStatusMessage(result ?? (payload.ok === false ? 'GitHub repository was not cloned.' : 'GitHub import result is unconfirmed.'));
      return;
    }
    if (payload.ok === true) {
      const outputPreview =
        data && typeof data.output === 'string' && data.output.trim()
          ? data.output.trim()
          : null;
      onStatusMessage(
        outputPreview
          ? outputPreview
          : `Project command (${toolName}) completed.`,
      );
      return;
    }
    onStatusMessage(
      typeof payload.error === 'string' && payload.error.trim()
        ? payload.error
        : `Project command (${toolName}) failed.`,
    );
  };

  const handleDecisionRejected = () => {
    if (pendingDecision?.context) {
      const context = pendingDecision.context as Record<string, unknown>;
      if (context.source_endpoint === 'workspace.git') {
        setGitDecisionOutcome({
          kind: 'rejected',
          message: 'Git operation cancelled.',
        });
        return;
      }
    }
    setGitDecisionOutcome(null);
  };

  return {
    workspaceRefreshToken,
    gitDecisionOutcome,
    terminalDecisionOutcome,
    handleWorkspaceGithubImport,
    handleDecisionResume,
    handleDecisionRejected,
  };
}
