import { useLanguage } from '../language';
import {
  memo,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
  type ChangeEvent,
  type ClipboardEvent,
  type KeyboardEvent,
} from "react";
import {
  ArrowDown,
  ArrowUp,
  Copy,
  Edit2,
  RefreshCcw,
  Volume2,
  Pause,
  ThumbsUp,
  ThumbsDown,
  Paperclip,
  Mic,
  Globe2,
  Plus,
  Check,
  PanelRight,
  Shield,
  LoaderCircle,
  X,
  FileText,
  Square,
  Menu,
} from "lucide-react";

import { MessageRenderer } from "../../features/messages";
import type { RenderableMessage } from "../../features/messages";
import { TtsAudioPlayer, useTtsAudioPlayer } from "../../features/audio";
import type { DecisionRespondChoice, MessageRuntimeMeta, SessionMode, UiDecision } from "../types";
import type { ToolActivity } from "../../features/messages/types";
import { getDecisionDisplayState } from "../decision-display";
import type { SessionSecuritySummary } from "../session-security";
import { DecisionPanel } from "./decision-panel";
import { OriginalHistoryControl } from "./original-history";
import { slavikAvatarStatusLabel, type SlavikAvatarState } from "./slavik-avatar";
import {
  MAX_COMPOSER_ATTACHMENTS,
  buildPastedTextAttachment,
  createComposerAttachmentId,
  readComposerAttachmentFromFile,
} from "../../features/composer/attachment-utils";

// ====== Types ======

export interface CanvasMessage {
  id: string;
  messageId: string;
  role: "user" | "assistant";
  content: string;
  createdAt?: string;
  traceId?: string | null;
  parentUserMessageId?: string | null;
  attachments?: Array<{ name: string; mime: string; content: string }>;
  transient?: boolean;
  runtimeMeta?: MessageRuntimeMeta | null;
  toolActivity?: ToolActivity[] | null;
}

export type CanvasComposerAttachment = {
  name: string;
  mime: string;
  content: string;
};

export type CanvasSendPayload = {
  content: string;
  attachments?: CanvasComposerAttachment[];
  webSearch?: boolean;
  boundedDeepSeekRead?: boolean;
  regenerateLast?: boolean;
  regenerationTargetId?: string;
};

export function deliverTranscription(
  text: string,
  insertIntoComposer: (value: string) => void,
): void {
  if (!text.trim()) {
    throw new Error("STT returned empty text.");
  }
  insertIntoComposer(text);
}

// The STT endpoint can answer HTML instead of JSON (Cloudflare
// Access / proxy login page in front of the STT route, wrong route):
// check status and content-type before response.json(), so the
// operator sees a typed speech_upstream_* diagnosis with the actual
// status/content-type instead of a bare "invalid JSON" SyntaxError.
// A typed server error keeps its code: "no key configured" and
// "key delegation required" must not collapse into one message.
export async function readSttTranscription(response: Response): Promise<string> {
  const contentType = (response.headers.get("content-type") ?? "")
    .split(";", 1)[0]
    .trim()
    .toLowerCase();
  const isJson = contentType === "application/json" || contentType.endsWith("+json");
  if (!isJson) {
    const body = await response.text().catch(() => "");
    const looksLikeHtml =
      contentType === "text/html" ||
      /^\s*(<!doctype html|<html)/i.test(body.slice(0, 512));
    const code = looksLikeHtml
      ? "speech_upstream_html_response"
      : "speech_upstream_non_json_response";
    throw new Error(
      `${code}: STT endpoint вернул не-JSON ` +
        `(status=${response.status}, content-type=${contentType || "unknown"}) — ` +
        "похоже на страницу входа (Cloudflare Access/прокси) или неверный маршрут; " +
        "проверьте доступ к /ui/api/stt/transcribe",
    );
  }
  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new Error(
      `speech_upstream_non_json_response: STT endpoint вернул повреждённый JSON ` +
        `(status=${response.status}, content-type=${contentType})`,
    );
  }
  if (!response.ok) {
    const error =
      payload && typeof payload === "object"
        ? (payload as { error?: { code?: unknown; message?: unknown } }).error
        : undefined;
    const message =
      error && typeof error.message === "string" && error.message.trim()
        ? error.message.trim()
        : "STT request failed.";
    const code =
      error && typeof error.code === "string" && error.code.trim()
        ? error.code.trim()
        : null;
    throw new Error(code && !message.startsWith(`${code}:`) ? `${code}: ${message}` : message);
  }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new Error(
      `speech_upstream_non_json_response: STT endpoint вернул JSON не-объект ` +
        `(status=${response.status}, content-type=${contentType})`,
    );
  }
  const text = (payload as { text?: unknown }).text;
  if (typeof text !== "string" || !text.trim()) {
    throw new Error("STT returned empty text.");
  }
  return text;
}

interface CanvasProps {
  composerControls?: ReactNode;
  composerDetails?: ReactNode;
  workflowPanel?: ReactNode;
  workflowPanelDocked?: boolean;
  sessionId?: string | null;
  messages?: CanvasMessage[];
  pendingMessage?: CanvasMessage | null;
  streamingAssistantMessage?: CanvasMessage | null;
  // Derived generation fact from the transport (E06): active when
  // this tab sent OR a live generation was restored/observed, so a
  // tab that did not send still shows Stop instead of Send.
  generationActive?: boolean;
  avatarState?: SlavikAvatarState;
  generationCancelling?: boolean;
  canCancelGeneration?: boolean;
  onSendMessage?: (payload: CanvasSendPayload) => Promise<boolean> | boolean | void;
  onCancelSend?: () => Promise<boolean> | boolean | void;
  onSendFeedback?: (interactionId: string, rating: "good" | "bad") => Promise<boolean>;
  className?: string;
  modelProvider?: string | null;
  modelName?: string | null;
  onModelSelectionRequired?: () => void;
  sessionTitle?: string | null;
  onOpenSessionDrawer?: () => void;
  sessionDrawerOpen?: boolean;
  sessionSecuritySummary?: SessionSecuritySummary;
  onOpenMobileSidebar?: () => void;
  mobileSidebarOpen?: boolean;
  onOpenArtifactPanel?: () => void;
  artifactsCount?: number;
  statusMessage?: string | null;
  forceCanvasNext?: boolean;
  onToggleForceCanvasNext?: () => void;
  longPasteToFileEnabled?: boolean;
  longPasteThresholdChars?: number;
  decision?: UiDecision | null;
  decisionBusy?: boolean;
  decisionError?: string | null;
  runtimeMode?: SessionMode;
  onDecisionRespond?: (
    choice: DecisionRespondChoice,
    editedPayload?: Record<string, unknown> | null,
  ) => Promise<void> | void;
}

// ====== Sub Components ======

const MessageBubble = memo(function MessageBubble({
  message,
}: {
  message: CanvasMessage;
}) {
  const renderable: RenderableMessage = {
    kind: "message",
    message,
    meta: message.runtimeMeta ?? null,
    toolActivity: message.toolActivity ?? null,
  };
  const isUser = message.role === "user";
  if (isUser) {
    return (
      <div className="flex w-full justify-end">
        <div className="min-w-0 max-w-[85%]">
          <MessageRenderer context="chat" message={renderable} />
        </div>
      </div>
    );
  }
  return (
    <div className="flex w-full justify-start">
      <div className="min-w-0 flex-1">
        <MessageRenderer context="chat" message={renderable} />
      </div>
    </div>
  );
});

// Text-only response placeholder before the first token/tool. The sidebar
// (or mobile header while navigation is closed) owns live status.
function GenerationPlaceholder({ avatarState }: { avatarState: SlavikAvatarState }) {
  const { language } = useLanguage();
  const state = avatarState === "idle" || avatarState === "done" ? "thinking" : avatarState;
  return (
    <div className="flex items-center gap-3" data-testid="slavik-generation-placeholder">
      <span className="text-sm text-zinc-400">{slavikAvatarStatusLabel(state, language)}</span>
    </div>
  );
}

function MessageActions({
  message,
  copied,
  speaking,
  feedbackRating,
  feedbackBusy,
  generationActive,
  canRefresh,
  canFeedback,
  onCopy,
  onEdit,
  onRefresh,
  onListenToggle,
  onLike,
  onDislike,
}: {
  message: CanvasMessage;
  copied: boolean;
  speaking: boolean;
  feedbackRating: "good" | "bad" | null;
  feedbackBusy: boolean;
  generationActive: boolean;
  canRefresh: boolean;
  canFeedback: boolean;
  onCopy: () => void;
  onEdit: () => void;
  onRefresh: () => void;
  onListenToggle: () => void;
  onLike: () => void;
  onDislike: () => void;
}) {
  const { t } = useLanguage();
  const isUser = message.role === "user";
  const baseClass =
    "rounded-md p-1 text-zinc-500 transition-colors duration-150 hover:bg-zinc-800 hover:text-zinc-200 disabled:cursor-not-allowed disabled:opacity-40";

  return (
    <div className={`mt-1 flex items-center gap-1 transition-opacity duration-150 ${isUser ? "justify-end" : "justify-start"} ${copied || feedbackRating ? "opacity-100" : "opacity-0 group-hover/message:opacity-100 focus-within:opacity-100 [@media(hover:none)]:opacity-60"}`}>
      <button
        type="button"
        onClick={onCopy}
        className={baseClass}
        title={t("Copy")}
        aria-label={t("Copy")}
      >
        {copied ? <Check className="h-3.5 w-3.5 text-zinc-100" /> : <Copy className="h-3.5 w-3.5" />}
      </button>

      {isUser ? (
        <button
          type="button"
          onClick={onEdit}
          className={baseClass}
          title={t("Edit")}
          aria-label={t("Edit")}
        >
          <Edit2 className="h-3.5 w-3.5" />
        </button>
      ) : null}

      {!isUser ? (
        <>
          <button
            type="button"
            onClick={onRefresh}
            disabled={!canRefresh || generationActive}
            className={baseClass}
            title={t(canRefresh ? "Refresh" : "Refresh unavailable")}
            aria-label={t("Refresh")}
          >
            <RefreshCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onListenToggle}
            className={baseClass}
            title={t(speaking ? "Pause listen" : "Listen")}
            aria-label={t(speaking ? "Pause listen" : "Listen")}
          >
            {speaking ? <Pause className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
          </button>
          <button
            type="button"
            onClick={onLike}
            disabled={!canFeedback || feedbackBusy}
            className={`${baseClass} ${feedbackRating === "good" ? "bg-zinc-800 text-zinc-100" : ""}`}
            title={t(canFeedback ? "Like" : "Like unavailable")}
            aria-label={t("Like")}
          >
            <ThumbsUp className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onDislike}
            disabled={!canFeedback || feedbackBusy}
            className={`${baseClass} ${feedbackRating === "bad" ? "bg-zinc-800 text-rose-300" : ""}`}
            title={t(canFeedback ? "Dislike" : "Dislike unavailable")}
            aria-label={t("Dislike")}
          >
            <ThumbsDown className="h-3.5 w-3.5" />
          </button>
        </>
      ) : null}
    </div>
  );
}

// ====== Main Canvas Component ======

export function Canvas({
  sessionId = null,
  messages = [],
  pendingMessage = null,
  streamingAssistantMessage = null,
  generationActive = false,
  avatarState = "idle",
  generationCancelling = false,
  canCancelGeneration = false,
  onSendMessage,
  onCancelSend,
  onSendFeedback,
  className = "",
  modelProvider = null,
  modelName = null,
  onModelSelectionRequired,
  sessionTitle = null,
  onOpenSessionDrawer,
  sessionDrawerOpen = false,
  sessionSecuritySummary,
  onOpenMobileSidebar,
  mobileSidebarOpen = false,
  onOpenArtifactPanel,
  artifactsCount = 0,
  statusMessage = null,
  forceCanvasNext = false,
  onToggleForceCanvasNext,
  longPasteToFileEnabled = true,
  longPasteThresholdChars = 12000,
  decision = null,
  decisionBusy = false,
  decisionError = null,
  onDecisionRespond,
  runtimeMode,
  composerControls,
  composerDetails,
  workflowPanel,
  workflowPanelDocked = false,
}: CanvasProps) {
  const [inputValue, setInputValue] = useState("");
  const [composerAttachments, setComposerAttachments] = useState<
    Array<CanvasComposerAttachment & { id: string }>
  >([]);
  const [pasteUndo, setPasteUndo] = useState<{
    attachmentId: string;
    originalText: string;
  } | null>(null);
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);
  const [feedbackByMessageId, setFeedbackByMessageId] = useState<Record<string, "good" | "bad">>(
    {},
  );
  const [feedbackBusyMessageId, setFeedbackBusyMessageId] = useState<string | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [sttError, setSttError] = useState<string | null>(null);
  const [webSearchNext, setWebSearchNext] = useState(false);
  const [boundedDeepSeekReadNext, setBoundedDeepSeekReadNext] = useState(false);
  const [boundedError, setBoundedError] = useState<string | null>(null);
  const [actionsMenuOpen, setActionsMenuOpen] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const stickToBottomRef = useRef(true);
  const prevPendingIdRef = useRef<string | null>(null);
  const [showScrollDown, setShowScrollDown] = useState(false);
  const { t, language } = useLanguage();
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const caretSelectionRef = useRef<{ start: number; end: number }>({ start: 0, end: 0 });
  const ttsPlayer = useTtsAudioPlayer(sessionId);
  const displayMessages = useMemo(() => {
    const items = [...messages];
    if (pendingMessage) {
      items.push(pendingMessage);
    }
    if (streamingAssistantMessage) {
      items.push(streamingAssistantMessage);
    }
    return items;
  }, [messages, pendingMessage, streamingAssistantMessage]);
  const latestAssistantMessageId = useMemo(
    () => [...messages].reverse().find((item) => item.role === "assistant")?.messageId ?? null,
    [messages],
  );

  // Stick-to-bottom: follow the stream only while the user is at
  // the bottom; a new own (pending) message re-engages following.
  // Instant jumps, never smooth, so streaming tokens do not lag.
  useEffect(() => {
    if (pendingMessage && pendingMessage.id !== prevPendingIdRef.current) {
      stickToBottomRef.current = true;
      setShowScrollDown(false);
    }
    prevPendingIdRef.current = pendingMessage?.id ?? null;
  }, [pendingMessage]);

  useEffect(() => {
    const el = scrollContainerRef.current;
    if (el && stickToBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [displayMessages]);

  const handleMessagesScroll = () => {
    const el = scrollContainerRef.current;
    if (!el) {
      return;
    }
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    stickToBottomRef.current = nearBottom;
    setShowScrollDown(!nearBottom);
  };

  const scrollToBottom = () => {
    const el = scrollContainerRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
      stickToBottomRef.current = true;
      setShowScrollDown(false);
    }
  };

  useEffect(() => {
    return () => {
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
        mediaRecorderRef.current.stop();
      }
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  useEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) {
      return;
    }
    const lineHeightPx = 24;
    const maxHeight = lineHeightPx * 5;
    textarea.style.height = "auto";
    const nextHeight = Math.min(Math.max(textarea.scrollHeight, lineHeightPx), maxHeight);
    textarea.style.height = `${nextHeight}px`;
    textarea.style.overflowY = textarea.scrollHeight > maxHeight ? "auto" : "hidden";
  }, [inputValue]);

  const canUseMediaRecorder = useMemo(() => {
    if (typeof window === "undefined") {
      return false;
    }
    return (
      typeof window.MediaRecorder !== "undefined"
      && !!window.navigator?.mediaDevices
      && typeof window.navigator.mediaDevices.getUserMedia === "function"
    );
  }, []);

  const effectiveLongPasteThreshold = useMemo(() => {
    const normalized = Number.isFinite(longPasteThresholdChars)
      ? Math.floor(longPasteThresholdChars)
      : 12000;
    return Math.max(1000, Math.min(80000, normalized));
  }, [longPasteThresholdChars]);
  const decisionState = getDecisionDisplayState(decision, decisionBusy, decisionError);
  const composerBlocked = decisionState.isBlocking;
  const webSearchAvailable = modelProvider !== null && modelProvider.trim().length > 0;
  // Per-send bounded read-only is offered only for the exact
  // DeepSeek Flash Agent route under the Restricted profile. The
  // client flag is a request, never an authority: the server
  // re-checks provider/model/mode/profile and may refuse.
  const boundedDeepSeekEligible =
    modelProvider === "deepseek"
    && modelName === "deepseek-flash"
    && runtimeMode === "auto"
    && sessionSecuritySummary?.safeMode === true
    && !sessionSecuritySummary.yoloActive
    && sessionSecuritySummary.policyLabel === "Sandbox";
  const boundedDeepSeekActive = boundedDeepSeekReadNext && boundedDeepSeekEligible;
  // Epoch of the exact send context (session/model/mode/profile).
  // A deferred refusal restores the per-send flag only when the
  // context never changed while the send was in flight; A->B and
  // A->B->A both advance the epoch, so a stale restore cannot
  // re-arm bounded read-only in a context the user moved through.
  const boundedContextEpochRef = useRef(0);
  useEffect(() => {
    boundedContextEpochRef.current += 1;
    setBoundedDeepSeekReadNext(false);
    setBoundedError(null);
  }, [sessionId, modelProvider, modelName, runtimeMode,
    sessionSecuritySummary?.policyLabel, sessionSecuritySummary?.safeMode,
    sessionSecuritySummary?.yoloActive]);
  const actionsDisabled = composerBlocked;
  const isCanvasStatus =
    typeof statusMessage === "string"
    && /canvas/i.test(statusMessage)
    && /(result|результат|сформирован|открыт)/i.test(statusMessage);
  const visibleStatusMessage = isCanvasStatus ? null : statusMessage;
  const isEmptyChat = displayMessages.length === 0 && !workflowPanel && !decisionState.shouldRender;

  const toComposerAttachments = (
    items: Array<{ name: string; mime: string; content: string }> | undefined,
  ): Array<CanvasComposerAttachment & { id: string }> => {
    if (!items || items.length === 0) {
      return [];
    }
    return items.map((item, index) => ({
      id: `composer-${Date.now()}-${index}`,
      name: item.name,
      mime: item.mime,
      content: item.content,
    }));
  };

  const buildMessageTextForCopy = (message: CanvasMessage): string => {
    const attachments = message.attachments ?? [];
    if (attachments.length === 0) {
      return message.content;
    }
    const lines: string[] = [];
    if (message.content.trim()) {
      lines.push(message.content.trim());
      lines.push("");
    }
    lines.push("[attachments]");
    attachments.forEach((attachment, index) => {
      lines.push(`#${index + 1} ${attachment.name} (${attachment.mime})`);
      lines.push(attachment.content);
      lines.push("---");
    });
    return lines.join("\n");
  };

  const insertTextIntoComposer = (rawText: string) => {
    const text = rawText.trim();
    if (!text) {
      return;
    }
    const textarea = textareaRef.current;
    const isActive =
      typeof document !== "undefined"
      && textarea !== null
      && document.activeElement === textarea;
    let nextCaret = 0;
    setInputValue((prev) => {
      const startBase = isActive
        ? textarea?.selectionStart ?? prev.length
        : prev.length;
      const endBase = isActive
        ? textarea?.selectionEnd ?? prev.length
        : prev.length;
      const start = Math.max(0, Math.min(startBase, prev.length));
      const end = Math.max(start, Math.min(endBase, prev.length));
      const prefix = prev.slice(0, start);
      const suffix = prev.slice(end);
      const spacerBefore = prefix.length > 0 && !/\s$/.test(prefix) ? " " : "";
      const spacerAfter = suffix.length > 0 && !/^\s/.test(suffix) ? " " : "";
      const insertion = `${spacerBefore}${text}${spacerAfter}`;
      nextCaret = prefix.length + insertion.length;
      return `${prefix}${insertion}${suffix}`;
    });
    if (isActive && textarea) {
      window.requestAnimationFrame(() => {
        textarea.focus();
        textarea.setSelectionRange(nextCaret, nextCaret);
        caretSelectionRef.current = { start: nextCaret, end: nextCaret };
      });
    }
  };

  const pushComposerAttachments = (attachments: CanvasComposerAttachment[]): boolean => {
    if (attachments.length === 0) {
      return true;
    }
    let appended = false;
    let truncated = false;
    setComposerAttachments((prev) => {
      const remaining = MAX_COMPOSER_ATTACHMENTS - prev.length;
      if (remaining <= 0) {
        truncated = true;
        return prev;
      }
      const nextItems = attachments.slice(0, remaining).map((attachment) => ({
        id: createComposerAttachmentId("canvas-attachment"),
        ...attachment,
      }));
      truncated = attachments.length > remaining;
      appended = nextItems.length > 0;
      return [...prev, ...nextItems];
    });
    if (truncated) {
      setSttError("Attachment limit reached for one message.");
    }
    return appended;
  };

  const appendFilesToComposer = async (files: File[]) => {
    if (files.length === 0) {
      return;
    }
    setSttError(null);
    try {
      const attachments = await Promise.all(files.map((file) => readComposerAttachmentFromFile(file)));
      pushComposerAttachments(attachments);
    } catch (error) {
      setSttError(error instanceof Error ? error.message : "Failed to prepare attachment.");
    }
  };

  const handleAttachFiles = async (event: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(event.target.files ?? []);
    event.target.value = "";
    await appendFilesToComposer(files);
  };

  const handleOpenFilePicker = () => {
    setActionsMenuOpen(false);
    fileInputRef.current?.click();
  };

  const handleToggleBoundedDeepSeekRead = () => {
    if (!boundedDeepSeekEligible) {
      return;
    }
    setBoundedError(null);
    setBoundedDeepSeekReadNext((prev) => !prev);
    setActionsMenuOpen(false);
  };

  const handleToggleWebSearch = () => {
    if (!webSearchAvailable || boundedDeepSeekActive) {
      return;
    }
    setWebSearchNext((prev) => !prev);
    setActionsMenuOpen(false);
  };

  const handleToggleCanvasNext = () => {
    if (boundedDeepSeekActive && !forceCanvasNext) {
      return;
    }
    onToggleForceCanvasNext?.();
    setActionsMenuOpen(false);
  };

  const handleSend = async () => {
    if (generationActive || isTranscribing) {
      return;
    }
    const trimmed = inputValue.trim();
    const attachmentsPayload: CanvasComposerAttachment[] = composerAttachments.map((item) => ({
      name: item.name,
      mime: item.mime,
      content: item.content,
    }));
    if (!trimmed && attachmentsPayload.length === 0) {
      return;
    }
    if (onModelSelectionRequired && (!sessionId || !modelProvider)) {
      onModelSelectionRequired();
      return;
    }
    if (boundedDeepSeekReadNext && !boundedDeepSeekEligible) {
      setBoundedDeepSeekReadNext(false);
      setBoundedError("Bounded read-only is unavailable for the current model, mode or access profile. Nothing was sent.");
      return;
    }
    if (boundedDeepSeekActive && trimmed.startsWith('/')) {
      // Slash commands keep their ordinary (unbounded) path; while
      // bounded read-only is selected they are refused locally
      // instead of silently dropping the flag or the command.
      setBoundedError("Bounded read-only cannot run slash commands. Remove the command or turn read-only off. Nothing was sent.");
      return;
    }
    if (boundedDeepSeekActive
      && (attachmentsPayload.length > 0 || webSearchNext || forceCanvasNext)) {
      setBoundedError("Bounded read-only cannot be combined with files, web search or Canvas. Remove them or turn read-only off. Nothing was sent.");
      return;
    }
    const previousInputValue = inputValue;
    const previousAttachments = composerAttachments;
    const previousPasteUndo = pasteUndo;
    const previousWebSearchNext = webSearchNext;
    const previousBoundedDeepSeekReadNext = boundedDeepSeekActive;
    const sendBoundedContextEpoch = boundedContextEpochRef.current;
    setInputValue("");
    setComposerAttachments([]);
    setPasteUndo(null);
    setSttError(null);
    setWebSearchNext(false);
    setBoundedDeepSeekReadNext(false);
    setBoundedError(null);
    setActionsMenuOpen(false);

    const sent = await onSendMessage?.({
      content: trimmed,
      attachments: attachmentsPayload.length > 0 ? attachmentsPayload : undefined,
      webSearch: previousWebSearchNext && webSearchAvailable ? true : undefined,
      boundedDeepSeekRead: previousBoundedDeepSeekReadNext ? true : undefined,
    });
    if (sent === false) {
      setInputValue((current) => (current.trim().length === 0 ? previousInputValue : current));
      setComposerAttachments((current) => (current.length === 0 ? previousAttachments : current));
      setPasteUndo((current) => current ?? previousPasteUndo);
      setWebSearchNext(previousWebSearchNext);
      if (boundedContextEpochRef.current === sendBoundedContextEpoch) {
        setBoundedDeepSeekReadNext(previousBoundedDeepSeekReadNext);
      }
      return;
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleSend();
    }
  };

  const handleCopyMessage = async (message: CanvasMessage) => {
    try {
      await navigator.clipboard.writeText(buildMessageTextForCopy(message));
      setCopiedMessageId(message.messageId);
      window.setTimeout(() => {
        setCopiedMessageId((prev) => (prev === message.messageId ? null : prev));
      }, 1200);
    } catch {
      setCopiedMessageId(null);
    }
  };

  const handleEditMessage = (message: CanvasMessage) => {
    setInputValue(message.content);
    setComposerAttachments(toComposerAttachments(message.attachments));
    textareaRef.current?.focus();
  };

  const handleRefreshMessage = (message: CanvasMessage) => {
    if (boundedDeepSeekActive) {
      setBoundedError("Bounded read-only applies to the next message only and cannot regenerate a previous answer. Nothing was sent.");
      return;
    }
    if (!message.parentUserMessageId) {
      return;
    }
    const source = messages.find(
      (entry) =>
        entry.role === "user"
        && entry.messageId === message.parentUserMessageId
        && !entry.transient
        && (entry.content.trim().length > 0 || (entry.attachments?.length ?? 0) > 0),
    );
    if (!source) {
      return;
    }
    if (onModelSelectionRequired && (!sessionId || !modelProvider)) {
      onModelSelectionRequired();
      return;
    }
    void onSendMessage?.({
      content: source.content.trim(),
      attachments: source.attachments ?? [],
      regenerateLast: true,
      regenerationTargetId: message.messageId,
    });
  };

  const handleFeedback = async (message: CanvasMessage, rating: "good" | "bad") => {
    const interactionId = typeof message.traceId === "string" ? message.traceId.trim() : "";
    if (!interactionId || !onSendFeedback) {
      return;
    }
    const previous = feedbackByMessageId[message.messageId] ?? null;
    if (previous === rating) {
      return;
    }
    setFeedbackBusyMessageId(message.messageId);
    setFeedbackByMessageId((prev) => ({ ...prev, [message.messageId]: rating }));
    const ok = await onSendFeedback(interactionId, rating);
    if (!ok) {
      setFeedbackByMessageId((prev) => {
        const next = { ...prev };
        if (previous === null) {
          delete next[message.messageId];
        } else {
          next[message.messageId] = previous;
        }
        return next;
      });
    }
    setFeedbackBusyMessageId((prev) => (prev === message.messageId ? null : prev));
  };

  const transcribeAudio = async (blob: Blob) => {
    setIsTranscribing(true);
    setSttError(null);
    try {
      const extension = blob.type.includes("ogg") ? "ogg" : "webm";
      const file = new File([blob], `recording.${extension}`, { type: blob.type || "audio/webm" });
      const body = new FormData();
      body.append("audio", file);
      body.append("language", "ru");
      const response = await fetch("/ui/api/stt/transcribe", {
        method: "POST",
        body,
      });
      const text = await readSttTranscription(response);
      deliverTranscription(text, insertTextIntoComposer);
    } catch (error) {
      setSttError(error instanceof Error ? error.message : "STT failed.");
    } finally {
      setIsTranscribing(false);
    }
  };

  const handleToggleRecording = async () => {
    if (!canUseMediaRecorder || isTranscribing) {
      return;
    }
    if (isRecording) {
      const recorder = mediaRecorderRef.current;
      if (recorder && recorder.state !== "inactive") {
        recorder.stop();
      }
      setIsRecording(false);
      return;
    }

    try {
      const stream = await window.navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeCandidates = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/ogg;codecs=opus",
        "audio/ogg",
      ];
      const selectedMime = mimeCandidates.find((candidate) => {
        if (typeof window.MediaRecorder.isTypeSupported !== "function") {
          return false;
        }
        return window.MediaRecorder.isTypeSupported(candidate);
      });
      const recorder = selectedMime
        ? new window.MediaRecorder(stream, { mimeType: selectedMime })
        : new window.MediaRecorder(stream);
      audioChunksRef.current = [];
      mediaStreamRef.current = stream;
      mediaRecorderRef.current = recorder;
      recorder.ondataavailable = (event: BlobEvent) => {
        if (event.data && event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };
      recorder.onerror = () => {
        setSttError("Failed to record audio.");
        setIsRecording(false);
      };
      recorder.onstop = () => {
        setIsRecording(false);
        const chunks = audioChunksRef.current;
        audioChunksRef.current = [];
        if (mediaStreamRef.current) {
          mediaStreamRef.current.getTracks().forEach((track) => track.stop());
          mediaStreamRef.current = null;
        }
        mediaRecorderRef.current = null;
        if (chunks.length === 0) {
          return;
        }
        const audioBlob = new Blob(chunks, {
          type: recorder.mimeType || "audio/webm",
        });
        void transcribeAudio(audioBlob);
      };
      recorder.start();
      setSttError(null);
      setIsRecording(true);
    } catch {
      setSttError("Microphone unavailable.");
      setIsRecording(false);
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((track) => track.stop());
        mediaStreamRef.current = null;
      }
    }
  };

  const handlePaste = (event: ClipboardEvent<HTMLTextAreaElement>) => {
    const imageFiles = Array.from(event.clipboardData.items ?? [])
      .filter((item) => item.kind === "file" && item.type.startsWith("image/"))
      .map((item) => item.getAsFile())
      .filter((file): file is File => file instanceof File);
    if (imageFiles.length > 0) {
      event.preventDefault();
      void appendFilesToComposer(imageFiles);
      return;
    }
    const text = event.clipboardData.getData("text/plain");
    if (!longPasteToFileEnabled || !text || text.length <= effectiveLongPasteThreshold) {
      return;
    }
    if (composerAttachments.length >= MAX_COMPOSER_ATTACHMENTS) {
      setSttError("Attachment limit reached for one message.");
      return;
    }
    event.preventDefault();
    const attachmentId = createComposerAttachmentId("paste");
    const attachment = buildPastedTextAttachment(text);
    setComposerAttachments((prev) => [...prev, { id: attachmentId, ...attachment }]);
    setPasteUndo({ attachmentId, originalText: text });
  };

  const handleUndoPaste = () => {
    if (!pasteUndo) {
      return;
    }
    const targetId = pasteUndo.attachmentId;
    const text = pasteUndo.originalText;
    setComposerAttachments((prev) => prev.filter((item) => item.id !== targetId));
    setPasteUndo(null);
    insertTextIntoComposer(text);
  };

  const handleRemoveComposerAttachment = (attachmentId: string) => {
    setComposerAttachments((prev) => prev.filter((item) => item.id !== attachmentId));
    setPasteUndo((prev) => (prev?.attachmentId === attachmentId ? null : prev));
  };

  // This is the last verified session profile, not an execution or approval promise.
  const accessLabel = !sessionId ? "status unavailable"
    : sessionSecuritySummary?.safeMode === true && !sessionSecuritySummary.yoloActive
      ? sessionSecuritySummary.policyLabel === "Sandbox" ? "Restricted"
        : sessionSecuritySummary.policyLabel === "Index" ? "Project access" : "status unavailable"
      : sessionSecuritySummary?.safeMode === false && sessionSecuritySummary.yoloActive
        && sessionSecuritySummary.policyLabel === "YOLO" ? "Unrestricted (dangerous)" : "status unavailable";
  const accessTitle = `${t("Chat access")}: ${t(accessLabel)}`;

  const composerBlock = (
      <div className="w-full px-4 py-3">
        <div className="mx-auto w-full max-w-3xl">
          {visibleStatusMessage ? (
            <div className="mb-2 rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-[12px] text-zinc-300">
              {visibleStatusMessage}
            </div>
          ) : null}
          {sttError ? (
            <div className="mb-2 rounded-lg border border-rose-700/40 bg-rose-900/20 px-3 py-2 text-[12px] text-rose-200">
              {t(sttError)}
            </div>
          ) : null}
          {boundedError ? (
            <div role="alert" className="mb-2 rounded-lg border border-amber-700/40 bg-amber-900/20 px-3 py-2 text-[12px] text-amber-200">
              {t(boundedError)}
            </div>
          ) : null}
          {pasteUndo ? (
            <div className="mb-2 flex items-center justify-between gap-2 rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-[12px] text-zinc-300">
              <span>{t("Long pasted text was saved as a file.")}</span>
              <button
                type="button"
                onClick={handleUndoPaste}
                className="rounded border border-zinc-800 px-2 py-0.5 text-[11px] text-zinc-200 hover:bg-zinc-800"
              >
                {t("Undo")}
              </button>
            </div>
          ) : null}
          <input
            ref={fileInputRef}
            type="file"
            className="hidden"
            multiple
            accept="image/*,.txt,.md,.markdown,.json,.yaml,.yml,.toml,.csv,.log,.py,.ts,.tsx,.js,.jsx,.css,.scss,.html,.xml,.sh,.bash,.zsh,.ini,.cfg,.conf,.sql,.env"
            onChange={(event) => {
              void handleAttachFiles(event);
            }}
          />
          <div data-testid="chat-composer-card" className="flex flex-col gap-2 rounded-[24px] bg-zinc-900 ring-1 ring-zinc-800 focus-within:ring-zinc-700 transition-shadow duration-150 px-3 py-3">
          {composerAttachments.length > 0 ? (
            <div className="flex flex-wrap gap-1.5 px-1 pt-1">
              {composerAttachments.map((attachment) => (
                <div
                  key={attachment.id}
                  className="inline-flex items-center gap-2 rounded-full bg-zinc-800 px-2.5 py-1 text-[12px] text-zinc-300"
                >
                  <FileText className="h-3.5 w-3.5 text-zinc-400" />
                  <span className="max-w-[260px] truncate">{attachment.name}</span>
                  <button
                    type="button"
                    onClick={() => handleRemoveComposerAttachment(attachment.id)}
                    className="rounded p-0.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-300"
                    title={t("Remove attachment")}
                    aria-label={t("Remove attachment")}
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          ) : null}
            {(webSearchNext && webSearchAvailable) || forceCanvasNext || boundedDeepSeekActive ? (
              <div className="flex flex-wrap gap-1.5 px-1 pt-1">
                {webSearchNext && webSearchAvailable ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-zinc-800 px-2.5 py-1 text-[12px] text-zinc-200">
                    <Globe2 className="h-3.5 w-3.5 text-zinc-400" />
                    {t("Web search")}
                    <button
                      type="button"
                      onClick={handleToggleWebSearch}
                      className="rounded-full p-0.5 text-zinc-400 transition-colors duration-150 hover:bg-zinc-700 hover:text-zinc-200"
                      title={t("Web search")}
                      aria-label={t("Web search")}
                      aria-pressed={true}
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </span>
                ) : null}
                {boundedDeepSeekActive ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-zinc-800 px-2.5 py-1 text-[12px] text-zinc-200">
                    <Shield className="h-3.5 w-3.5 text-zinc-400" />
                    {t("Read-only · up to 4 API requests")}
                    <button
                      type="button"
                      onClick={handleToggleBoundedDeepSeekRead}
                      className="rounded-full p-0.5 text-zinc-400 transition-colors duration-150 hover:bg-zinc-700 hover:text-zinc-200"
                      title={t("Bounded read-only")}
                      aria-label={t("Bounded read-only")}
                      aria-pressed={true}
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </span>
                ) : null}
                {forceCanvasNext ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-zinc-800 px-2.5 py-1 text-[12px] text-zinc-200">
                    <PanelRight className="h-3.5 w-3.5 text-zinc-400" />
                    {t("Canvas")}
                    <button
                      type="button"
                      onClick={handleToggleCanvasNext}
                      className="rounded-full p-0.5 text-zinc-400 transition-colors duration-150 hover:bg-zinc-700 hover:text-zinc-200"
                      title={t("Canvas")}
                      aria-label={t("Canvas")}
                      aria-pressed={true}
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </span>
                ) : null}
              </div>
            ) : null}
            <div className="flex items-end gap-2 px-1">
            {/* Composer actions */}
            <div className="relative flex-shrink-0 pb-0.5">
              {actionsMenuOpen ? (
                <div className="absolute bottom-8 left-0 z-20 min-w-[160px] rounded-xl border border-zinc-800 bg-zinc-900 py-1 shadow-xl shadow-black/40">
                  <button
                    type="button"
                    onClick={handleOpenFilePicker}
                    className="flex w-full items-center gap-2 px-3 py-2 text-left text-[13px] text-zinc-300 transition-colors hover:bg-zinc-800"
                    title={t("Add file")}
                  >
                    <Paperclip className="h-4 w-4 text-zinc-400" />
                    <span>{t("Add file")}</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleToggleWebSearch}
                    disabled={!webSearchAvailable || boundedDeepSeekActive}
                    className={`flex w-full items-center gap-2 px-3 py-2 text-left text-[13px] transition-colors disabled:cursor-not-allowed disabled:text-zinc-500 ${
                      webSearchNext && webSearchAvailable
                        ? "bg-zinc-800 text-zinc-100"
                        : "text-zinc-300 hover:bg-zinc-800"
                    }`}
                    title={t("Web search")}
                    aria-pressed={webSearchNext && webSearchAvailable}
                  >
                    <Globe2 className="h-4 w-4 text-current" />
                    <span>{t("Web search")}</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleToggleCanvasNext}
                    className={`flex w-full items-center gap-2 px-3 py-2 text-left text-[13px] transition-colors ${
                      forceCanvasNext
                        ? "bg-zinc-800 text-zinc-100"
                        : "text-zinc-300 hover:bg-zinc-800"
                    }`}
                    title={t("Canvas")}
                    aria-pressed={forceCanvasNext}
                  >
                    <PanelRight className="h-4 w-4 text-current" />
                    <span>{t("Canvas")}</span>
                  </button>
                  {boundedDeepSeekEligible ? (
                    <button
                      type="button"
                      onClick={handleToggleBoundedDeepSeekRead}
                      className={`flex w-full items-start gap-2 px-3 py-2 text-left text-[13px] transition-colors ${
                        boundedDeepSeekActive
                          ? "bg-zinc-800 text-zinc-100"
                          : "text-zinc-300 hover:bg-zinc-800"
                      }`}
                      title={t("Bounded read-only")}
                      aria-pressed={boundedDeepSeekActive}
                    >
                      <Shield className="mt-0.5 h-4 w-4 shrink-0 text-current" />
                      <span>
                        {t("Bounded read-only")}
                        <span className="block text-[11px] text-zinc-500">
                          {t("Next message only · up to 4 API requests · uses API credit")}
                        </span>
                      </span>
                    </button>
                  ) : null}
                </div>
              ) : null}
              <button
                type="button"
                onClick={() => setActionsMenuOpen((prev) => !prev)}
                disabled={actionsDisabled}
                className="flex h-8 w-8 items-center justify-center rounded-full text-zinc-400 transition-colors duration-150 hover:bg-zinc-800 hover:text-zinc-200 cursor-pointer disabled:cursor-not-allowed disabled:text-zinc-600"
                title={t("Actions")}
                aria-label={t("Actions")}
                aria-expanded={actionsMenuOpen}
              >
                <Plus className="h-4.5 w-4.5" />
              </button>
            </div>

            {/* Textarea */}
            <textarea
              ref={textareaRef}
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              onSelect={() => {
                const textarea = textareaRef.current;
                if (!textarea) {
                  return;
                }
                caretSelectionRef.current = {
                  start: textarea.selectionStart ?? 0,
                  end: textarea.selectionEnd ?? 0,
                };
              }}
              onClick={() => {
                const textarea = textareaRef.current;
                if (!textarea) {
                  return;
                }
                caretSelectionRef.current = {
                  start: textarea.selectionStart ?? 0,
                  end: textarea.selectionEnd ?? 0,
                };
              }}
              onKeyUp={() => {
                const textarea = textareaRef.current;
                if (!textarea) {
                  return;
                }
                caretSelectionRef.current = {
                  start: textarea.selectionStart ?? 0,
                  end: textarea.selectionEnd ?? 0,
                };
              }}
              onPaste={handlePaste}
              onKeyDown={handleKeyDown}
              placeholder={
                composerBlocked
                  ? t("Resolve the approval request before sending.")
                  : language === "ru"
                    ? "Спросите что-нибудь"
                    : "Ask anything"
              }
              rows={1}
              className="composer-textarea min-w-0 flex-1 bg-transparent py-1 text-base text-zinc-100 placeholder-zinc-500 resize-none outline-none min-h-[24px] max-h-[120px]"
              style={{ lineHeight: "24px" }}
              disabled={composerBlocked}
              data-scrollbar="always"
            />

            {/* Mic button */}
            <button
              type="button"
              onClick={() => {
                void handleToggleRecording();
              }}
              disabled={!canUseMediaRecorder || isTranscribing || composerBlocked}
              className={`relative flex h-8 w-8 shrink-0 items-center justify-center rounded-full transition-colors duration-150 hover:bg-zinc-800 cursor-pointer ${
                !canUseMediaRecorder
                  ? "text-zinc-600"
                  : isRecording
                    ? "text-rose-300"
                    : isTranscribing
                      ? "text-zinc-300"
                      : "text-zinc-500 hover:text-zinc-400"
              }`}
              title={t(
                !canUseMediaRecorder
                  ? "Microphone unavailable"
                : isRecording
                  ? "Stop recording"
                  : isTranscribing
                    ? "Transcribing..."
                    : "Start recording",
              )}
            >
              {isTranscribing ? (
                <LoaderCircle className="w-4.5 h-4.5 animate-spin" />
              ) : (
                <span className="relative inline-flex items-center justify-center">
                  {isRecording ? <span className="stt-mic-recording" aria-hidden="true" /> : null}
                  <Mic className="relative z-10 w-4.5 h-4.5" />
                </span>
              )}
            </button>

            {/* Send button */}
            <button
              onClick={() => {
                if (generationActive) {
                  void onCancelSend?.();
                  return;
                }
                void handleSend();
              }}
              disabled={
                generationActive
                  ? !canCancelGeneration || !onCancelSend
                  : (!inputValue.trim() && composerAttachments.length === 0)
                    || isTranscribing
                    || composerBlocked
              }
              className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full transition-colors duration-150 cursor-pointer disabled:cursor-not-allowed ${
                generationActive
                  ? canCancelGeneration
                    ? "bg-zinc-800 text-rose-300 ring-1 ring-zinc-700 hover:bg-zinc-700"
                    : "bg-zinc-800 text-zinc-500"
                  : (inputValue.trim() || composerAttachments.length > 0)
                    && !isTranscribing
                    && !composerBlocked
                    ? "bg-zinc-100 hover:bg-white text-zinc-900"
                    : "bg-zinc-800 text-zinc-500"
              }`}
              title={t(generationActive
                ? generationCancelling
                  ? canCancelGeneration
                    ? "Stopping... click to retry stop"
                    : "Stopping..."
                  : "Stop generation"
                : "Send")}
              aria-label={t(generationActive
                ? generationCancelling
                  ? canCancelGeneration
                    ? "Retry stop generation"
                    : "Stopping generation"
                  : "Stop generation"
                : "Send")}
            >
              {generationActive ? (
                generationCancelling ? (
                  <LoaderCircle className="w-4 h-4 animate-spin" />
                ) : (
                  <Square className="w-4 h-4 fill-current" />
                )
              ) : (
                <ArrowUp className="h-4 w-4" strokeWidth={2.5} />
              )}
            </button>
            </div>
            {composerControls || onOpenSessionDrawer ? (
              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800/70 px-1 pt-2">
                {composerControls ? <div className="min-w-0 flex-1">{composerControls}</div> : null}
                {onOpenSessionDrawer ? (
                  <button type="button" onClick={onOpenSessionDrawer} disabled={!sessionId}
                    aria-label={accessTitle} title={`${accessTitle}. ${t("Last reported session profile; actions still follow access rules and approvals.")}`} aria-haspopup="dialog" aria-expanded={sessionDrawerOpen}
                    className={`inline-flex max-w-full shrink-0 items-center gap-1.5 rounded-full bg-zinc-800/60 px-2.5 py-1 text-xs font-medium hover:bg-zinc-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-500 disabled:opacity-50 ${accessLabel === "Unrestricted (dangerous)" ? "text-amber-200" : "text-zinc-300"}`}>
                    <Shield aria-hidden="true" className="h-3.5 w-3.5 shrink-0" />
                    <span className="truncate">{t(accessLabel)}</span>
                  </button>
                ) : null}
              </div>
            ) : null}
          </div>
          {composerDetails ? <div className="mt-1 px-2">{composerDetails}</div> : null}
        </div>
      </div>
  );

  return (
    <div
      className={`flex h-full min-h-0 flex-col bg-transparent ${className}`}
    >
      {/* Chat header */}
      <div className="flex items-center justify-between gap-3 px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2.5">
          {onOpenMobileSidebar ? (
            <button
              type="button"
              onClick={onOpenMobileSidebar}
              aria-label={t("Open navigation")}
              aria-controls="chat-navigation-panel"
              aria-haspopup="dialog"
              title={t("Open navigation")}
              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-zinc-300 transition-colors duration-150 hover:bg-zinc-800 md:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
          ) : null}
          <div className="flex min-w-0 flex-col">
            <span className="truncate text-sm font-medium text-zinc-200">
              {sessionTitle || "SlavikAI"}
            </span>
            {onOpenMobileSidebar && !mobileSidebarOpen ? (
              <span role="status" aria-live="polite" className="truncate text-xs text-zinc-400 md:hidden">
                {slavikAvatarStatusLabel(avatarState, language)}
              </span>
            ) : null}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {sessionId ? <OriginalHistoryControl key={sessionId} sessionId={sessionId} /> : null}
          {onOpenArtifactPanel ? (
            <button
              type="button"
              onClick={onOpenArtifactPanel}
              title={t("Open Artifacts")}
              aria-label={t("Open Artifacts")}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-xs text-zinc-400 transition-colors duration-150 hover:bg-zinc-800 hover:text-zinc-100 cursor-pointer"
            >
              <PanelRight className="h-3.5 w-3.5 text-zinc-400" />
              {artifactsCount > 0 ? <span>{artifactsCount}</span> : null}
            </button>
          ) : null}

        </div>
      </div>

      {isEmptyChat ? (
        <div className="flex min-h-0 flex-1 flex-col items-center justify-center">
          <h1 className="px-4 pb-6 text-center text-[28px] font-normal leading-tight text-zinc-100">
            {language === "ru" ? "Чем могу помочь?" : "How can I help?"}
          </h1>
          {generationActive ? (
            <div className="px-4 pb-4">
              <GenerationPlaceholder avatarState={avatarState} />
            </div>
          ) : null}
          {composerBlock}
        </div>
      ) : (
        <>
      {/* Messages area */}
      <div className="relative flex min-h-0 flex-1 flex-col">
        <div
          ref={scrollContainerRef}
          onScroll={handleMessagesScroll}
          className="min-h-0 flex-1 overflow-y-auto"
          data-scrollbar="auto"
        >
          {workflowPanel && !workflowPanelDocked ? (
            <div className="mx-auto w-full max-w-3xl px-4 pt-4">{workflowPanel}</div>
          ) : null}
          <div className="mx-auto w-full max-w-3xl px-4 py-6 space-y-6">
            {displayMessages.map((msg) => {
            const isSavedMessage = !msg.transient;
            const canFeedback =
              !!onSendFeedback
              && msg.role === "assistant"
              && typeof msg.traceId === "string"
              && msg.traceId.trim().length > 0;
            const feedbackRating = feedbackByMessageId[msg.messageId] ?? null;
            return (
              <div key={msg.id} className="group/message">
                <MessageBubble
                  message={msg}
                />
                {isSavedMessage ? (
                  <MessageActions
                    message={msg}
                    copied={copiedMessageId === msg.messageId}
                    speaking={
                      ttsPlayer.state.activeMessageId === msg.messageId
                      && ttsPlayer.state.status === "playing"
                    }
                    feedbackRating={feedbackRating}
                    feedbackBusy={feedbackBusyMessageId === msg.messageId}
                    generationActive={generationActive}
                    canRefresh={
                      msg.role === "assistant"
                      && !!msg.parentUserMessageId
                      && msg.messageId === latestAssistantMessageId
                    }
                    canFeedback={canFeedback}
                    onCopy={() => {
                      void handleCopyMessage(msg);
                    }}
                    onEdit={() => handleEditMessage(msg)}
                    onRefresh={() => handleRefreshMessage(msg)}
                    onListenToggle={() => {
                      void ttsPlayer.toggle(msg.messageId, msg.content);
                    }}
                    onLike={() => {
                      void handleFeedback(msg, "good");
                    }}
                    onDislike={() => {
                      void handleFeedback(msg, "bad");
                    }}
                  />
                ) : null}
                {msg.role === "assistant" && ttsPlayer.state.activeMessageId === msg.messageId ? (
                  <div>
                  <TtsAudioPlayer
                    playback={ttsPlayer.state}
                    onPlayPause={() => {
                      void ttsPlayer.toggle(msg.messageId, msg.content);
                    }}
                    onSeek={ttsPlayer.seek}
                    onStop={ttsPlayer.stop}
                  />
                  </div>
                ) : null}
              </div>
              );
            })}
            {generationActive && !streamingAssistantMessage ? (
              <GenerationPlaceholder avatarState={avatarState} />
            ) : null}
            <div ref={messagesEndRef} />
          </div>
        </div>
        {showScrollDown ? (
          <button
            type="button"
            onClick={scrollToBottom}
            aria-label={language === "ru" ? "Вниз" : "Scroll to bottom"}
            title={language === "ru" ? "Вниз" : "Scroll to bottom"}
            className="absolute bottom-3 left-1/2 flex h-8 w-8 -translate-x-1/2 items-center justify-center rounded-full border border-zinc-700 bg-zinc-800 text-zinc-200 shadow-lg shadow-black/40 transition-colors duration-150 hover:bg-zinc-700 cursor-pointer"
          >
            <ArrowDown className="h-4 w-4" />
          </button>
        ) : null}
      </div>

      {workflowPanel && workflowPanelDocked ? (
        <div data-workflow-dock className="mx-auto w-full max-w-3xl shrink-0 max-h-[35vh] overflow-y-auto px-4">
          {workflowPanel}
        </div>
      ) : null}

      {decisionState.shouldRender && decisionState.decision ? (
        <DecisionPanel
          decision={decisionState.decision}
          busy={decisionState.busy}
          error={decisionState.error}
          onRespond={(choice, editedAction) => {
            if (!onDecisionRespond) {
              return;
            }
            void onDecisionRespond(choice, editedAction);
          }}
        />
      ) : null}

          {composerBlock}
        </>
      )}
    </div>
  );
}
