import type { Artifact } from './components/artifacts-sidebar';
import type { CanvasMessage } from './components/canvas';
import { isSessionMode } from './types';
import type {
  AutoState,
  ChatAttachment,
  ChatMessage,
  DecisionOptionRisk,
  FolderSummary,
  MessageLane,
  MessageRuntimeMeta,
  KnownSessionMode,
  ModePresentation,
  ModeTransitionReasonCode,
  ModeTransitionsContract,
  MwvReportUi,
  PlanEnvelope,
  PlanStepStatus,
  ProviderModels,
  LastUsage,
  ReasoningEffort,
  RouteOptions,
  RouteOptionsState,
  RouteOptionState,
  SelectedModel,
  TypedProviderErrorCode,
  TypedProviderErrorInfo,
  SessionMode,
  SessionSummary,
  SkillRunReportUi,
  TaskExecutionState,
  UiDecision,
} from './types';

export type ComposerUiSettings = {
  longPasteToFileEnabled: boolean;
  longPasteThresholdChars: number;
};

export type UiTheme = 'default' | 'oled' | 'warm';

export const DEFAULT_UI_THEME: UiTheme = 'default';

// Legacy named tones remain supported. Validated RGB values are also stored directly.
export type PresetUserMessageColor = 'graphite' | 'brown' | 'warm-gray' | 'olive' | 'burgundy';
export type UserMessageColor = PresetUserMessageColor | `#${string}`;

export const USER_MESSAGE_COLOR_HEX: Record<PresetUserMessageColor, string> = {
  graphite: '#303030',
  brown: '#3A2A20',
  'warm-gray': '#2E2A26',
  olive: '#2A2E22',
  burgundy: '#352227',
};

export const DEFAULT_USER_MESSAGE_COLOR: UserMessageColor = 'graphite';

export const isUserMessageColor = (value: unknown): value is UserMessageColor =>
  typeof value === 'string' && (Object.prototype.hasOwnProperty.call(USER_MESSAGE_COLOR_HEX, value)
    || (value.length === 7 && /^#[0-9a-f]{6}$/i.test(value)));

export const resolveUserMessageColor = (value: UserMessageColor): string =>
  value.startsWith('#') ? value : USER_MESSAGE_COLOR_HEX[value as PresetUserMessageColor];

// Choose the higher contrast ratio against the exact opaque sRGB background.
// With black or white this guarantees at least 4.5:1 for every RGB value.
export const userMessageForeground = (value: UserMessageColor): string => {
  const hex = resolveUserMessageColor(value);
  const channel = (offset: number) => {
    const srgb = parseInt(hex.slice(offset, offset + 2), 16) / 255;
    return srgb <= 0.04045 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4;
  };
  const luminance = 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
  return (luminance + 0.05) / 0.05 >= 1.05 / (luminance + 0.05) ? '#000000' : '#FFFFFF';
};

export type SessionArtifactRecord = {
  id: string;
  // Monotonic per id, hub-assigned; legacy records without a version
  // parse as known 1. A present but unreadable version is unknown:
  // version then carries only a placeholder and merge comparisons
  // must not prove stale/fresh from it. contentDigest identifies
  // the delivered payload: same id+digest is the same delivery,
  // never a second artifact.
  version: number;
  versionKnown: boolean;
  contentDigest: string | null;
  kind: 'output';
  title: string;
  content: string;
  createdAt: string | null;
  displayTarget: 'chat' | 'canvas';
  artifactKind: 'text' | 'file';
  fileName: string | null;
  fileExt: string | null;
  language: string | null;
  fileContent: string | null;
};

export type DisplayDecision = {
  target: 'chat' | 'canvas';
  artifactId: string | null;
  forced: boolean;
};

export type ChatStreamState = {
  streamId: string;
  content: string;
};

export type PendingUserMessage = {
  content: string;
  attachments: ChatAttachment[];
  lane: MessageLane;
};

export const DEFAULT_LONG_PASTE_THRESHOLD_CHARS = 12000;

export const DEFAULT_COMPOSER_SETTINGS: ComposerUiSettings = {
  longPasteToFileEnabled: true,
  longPasteThresholdChars: DEFAULT_LONG_PASTE_THRESHOLD_CHARS,
};

export const extractErrorMessage = (payload: unknown, fallback: string): string => {
  if (!payload || typeof payload !== 'object') {
    return fallback;
  }
  const body = payload as { error?: { message?: unknown } };
  if (body.error && typeof body.error.message === 'string' && body.error.message.trim()) {
    return body.error.message;
  }
  return fallback;
};

// Freshness label for a status the server reported at `updated_at`.
// An unparseable timestamp yields no label rather than an invented time.
export const formatUpdatedAtLabel = (value: unknown): string | null => {
  if (typeof value !== 'string' || !value.trim()) {
    return null;
  }
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) {
    return null;
  }
  const pad = (part: number) => String(part).padStart(2, '0');
  return `обновлено ${pad(parsed.getHours())}:${pad(parsed.getMinutes())}:${pad(parsed.getSeconds())}`;
};

export type HostStopState =
  | 'settled'
  | 'unconfirmed'
  | 'not_attempted'
  | 'unknown'
  | 'absent';

export const UNCONFIRMED_HOST_STOP_MESSAGE =
  'Генерация остановлена, но остановка процессов на компьютере не подтверждена: они могут ещё работать.';

// Fail-closed reading of the server's typed host-stop settlement
// (run_stop). Absent means the payload carries no fact at all (older
// server); a present but unreadable fact is unknown, never settled.
// Only attempted + settled:true + unconfirmed:false is a confirmed
// stop of the host processes; attempted:false claims nothing.
export const classifyHostStop = (runStop: unknown): HostStopState => {
  if (runStop === undefined) {
    return 'absent';
  }
  if (!runStop || typeof runStop !== 'object' || Array.isArray(runStop)) {
    return 'unknown';
  }
  const body = runStop as {
    attempted?: unknown;
    settled?: unknown;
    unconfirmed?: unknown;
    covers?: unknown;
    local_desktop_cleanup?: unknown;
  };
  // Local Desktop settlement covers owned resources and tracked unverified
  // launches only; missing or contradictory local proof is never settled.
  if (body.covers === 'local_desktop_cleanup') return 'unknown';
  if (Array.isArray(body.covers) && body.covers.includes('local_desktop_cleanup')) {
    const local = body.local_desktop_cleanup;
    if (body.covers.length !== 1 || !local || typeof local !== 'object' || Array.isArray(local)) {
      return 'unknown';
    }
    const receipt = local as { state?: unknown; resources?: unknown; rollback?: unknown };
    if (receipt.state === 'not_started' && receipt.resources === 'not_attempted'
      && receipt.rollback === 'not_applicable' && body.attempted === false
      && body.settled === false && body.unconfirmed === false) return 'not_attempted';
    if (receipt.state !== 'confirmed' || receipt.resources !== 'confirmed'
      || (receipt.rollback !== 'confirmed' && receipt.rollback !== 'not_applicable')) {
      return body.attempted === true && body.unconfirmed === true ? 'unconfirmed' : 'unknown';
    }
  }
  if (typeof body.attempted !== 'boolean') {
    return 'unknown';
  }
  if (!body.attempted) {
    return 'not_attempted';
  }
  if (body.unconfirmed === true) {
    return 'unconfirmed';
  }
  if (body.settled === true && body.unconfirmed === false) {
    return 'settled';
  }
  return 'unknown';
};

// The generation a run_stop fact belongs to. The server records the
// stopped stream's id inside the fact so a tab that restores the
// warning from workflow/resync can bind it to that generation and
// drop it when a truly newer stream is observed. Facts recorded
// before the field existed carry no id: null, never invented.
export const parseRunStopStreamId = (runStop: unknown): string | null => {
  if (!runStop || typeof runStop !== 'object' || Array.isArray(runStop)) {
    return null;
  }
  const streamId = (runStop as { stream_id?: unknown }).stream_id;
  return typeof streamId === 'string' && streamId.trim() ? streamId.trim() : null;
};

export type PlanCancelState =
  | 'settled'
  | 'unconfirmed'
  | 'not_attempted'
  | 'unknown';

export type PlanCancelFact = {
  state: PlanCancelState;
  planId: string | null;
  taskId: string | null;
  // The server bounds an oversize plan/task id in the fact to its
  // domain-separated SHA-256 and marks that identity explicitly.
  // A hashed id cannot be literal-compared with the raw workflow
  // id in the client; the flags carry that distinction so the
  // consumer can fail closed instead of hiding the warning.
  planIdHashed: boolean;
  taskIdHashed: boolean;
  reasonCode: string | null;
};

export const UNCONFIRMED_PLAN_CANCEL_MESSAGE =
  'Остановка плана не подтверждена: выполнение может ещё продолжаться.';

// Fail-closed reading of the server's typed plan-cancel settlement
// (plan_cancel). Absent/null means no fact (older server, or a new
// plan/task superseded it) and parses to null; a present but
// unreadable fact is unknown, never settled. Only settled:true +
// unconfirmed:false is a confirmed stop; unconfirmed:true keeps the
// plan running and must stay visible. The fact names its plan/task
// so the panel can bind the warning to the execution it belongs to.
export const parsePlanCancel = (planCancel: unknown): PlanCancelFact | null => {
  if (planCancel === undefined || planCancel === null) {
    return null;
  }
  const unknown: PlanCancelFact = {
    state: 'unknown', planId: null, taskId: null,
    planIdHashed: false, taskIdHashed: false, reasonCode: null,
  };
  if (typeof planCancel !== 'object' || Array.isArray(planCancel)) {
    return unknown;
  }
  const body = planCancel as {
    attempted?: unknown;
    settled?: unknown;
    unconfirmed?: unknown;
    plan_id?: unknown;
    plan_id_hashed?: unknown;
    task_id?: unknown;
    task_id_hashed?: unknown;
    reason_code?: unknown;
  };
  const text = (value: unknown): string | null => (
    typeof value === 'string' && value.trim() ? value.trim() : null
  );
  // A hashed identity is claimed only by the exact marker beside
  // the canonical hashed form; anything else is a literal id.
  const hashed = (id: string | null, marker: unknown): boolean => (
    marker === true && id !== null && /^sha256:[0-9a-f]{64}$/.test(id)
  );
  const planId = text(body.plan_id);
  const taskId = text(body.task_id);
  const fact: PlanCancelFact = {
    state: 'unknown',
    planId,
    taskId,
    planIdHashed: hashed(planId, body.plan_id_hashed),
    taskIdHashed: hashed(taskId, body.task_id_hashed),
    reasonCode: text(body.reason_code),
  };
  if (typeof body.attempted !== 'boolean'
    || typeof body.settled !== 'boolean'
    || typeof body.unconfirmed !== 'boolean') {
    return fact;
  }
  if (body.unconfirmed) {
    fact.state = body.attempted && !body.settled ? 'unconfirmed' : 'unknown';
    return fact;
  }
  if (body.settled) {
    fact.state = 'settled';
    return fact;
  }
  fact.state = body.attempted ? 'unknown' : 'not_attempted';
  return fact;
};

export type ActiveGenerationFact =
  | { kind: 'active'; streamId: string; cancelling: boolean }
  | { kind: 'none' }
  | { kind: 'unknown' }
  | { kind: 'absent' };

// Fail-closed reading of the resync snapshot's active_generation.
// Absent means the payload carries no fact at all (older server) and
// claims nothing; explicit null is the server saying no generation
// is live; a present but unreadable fact is unknown and must not be
// turned into either an invented generation or a confirmed idle.
export const parseActiveGeneration = (value: unknown): ActiveGenerationFact => {
  if (value === undefined) {
    return { kind: 'absent' };
  }
  if (value === null) {
    return { kind: 'none' };
  }
  if (typeof value !== 'object' || Array.isArray(value)) {
    return { kind: 'unknown' };
  }
  const body = value as { stream_id?: unknown; cancelling?: unknown };
  if (typeof body.stream_id !== 'string' || !body.stream_id.trim()
    || typeof body.cancelling !== 'boolean') {
    return { kind: 'unknown' };
  }
  return {
    kind: 'active',
    streamId: body.stream_id.trim(),
    cancelling: body.cancelling,
  };
};

export type ChatCancelOutcome =
  | {
    kind: 'confirmed'; sessionId: string | null;
    streamId: string | null; hostStop: HostStopState;
  }
  | {
    kind: 'unconfirmed'; sessionId: string | null;
    streamId: string | null; hostStop: HostStopState;
  }
  | {
    // The generation on screen was not the server's generation:
    // nothing was cancelled. activeGeneration is the server's
    // current snapshot fact for refreshing what is shown; the
    // answer carries no run_stop, so it claims nothing about
    // host processes and must not raise or clear a warning.
    kind: 'mismatch'; sessionId: string | null;
    streamId: string | null; hostStop: HostStopState;
    activeGeneration: Extract<ActiveGenerationFact, { kind: 'active' | 'none' }>;
  };

// Only an explicit `cancelled: true` confirms the stop. HTTP success with
// `cancelled: false` (or no confirmation field) means the generation may
// still be running and must not be presented as stopped. The generation
// settlement and the host-process settlement are separate facts: a
// confirmed generation stop can still carry an unconfirmed host stop.
// sessionId/streamId identify the generation the answer belongs to, so a
// late response can be refused after a chat switch or a newer stream.
export const parseChatCancelOutcome = (payload: unknown): ChatCancelOutcome => {
  const body = payload && typeof payload === 'object'
    ? (payload as {
      cancelled?: unknown; session_id?: unknown;
      stream_id?: unknown; run_stop?: unknown;
      reason_code?: unknown; active_generation?: unknown;
    })
    : {};
  const sessionId = typeof body.session_id === 'string' && body.session_id.trim()
    ? body.session_id.trim()
    : null;
  const streamId = typeof body.stream_id === 'string' && body.stream_id.trim()
    ? body.stream_id.trim()
    : null;
  const hostStop = classifyHostStop(body.run_stop);
  if (body.cancelled === true) {
    return { kind: 'confirmed', sessionId, streamId, hostStop };
  }
  // A mismatch is only as good as its snapshot: a generation_mismatch
  // answer whose active_generation is absent/unreadable claims
  // nothing refreshable and stays unconfirmed, never an invented
  // idle or an invented live generation.
  if (body.cancelled === false && body.reason_code === 'generation_mismatch') {
    const activeGeneration = parseActiveGeneration(body.active_generation);
    if (activeGeneration.kind === 'active' || activeGeneration.kind === 'none') {
      return {
        kind: 'mismatch', sessionId, streamId, hostStop, activeGeneration,
      };
    }
  }
  return { kind: 'unconfirmed', sessionId, streamId, hostStop };
};

export const compactProviderError = (value: string): string => {
  const normalized = value.replace(/\s+/g, ' ').trim();
  if (normalized.length <= 64) {
    return normalized;
  }
  return `${normalized.slice(0, 61)}...`;
};

export const parseChatAttachments = (value: unknown): ChatAttachment[] => {
  if (!Array.isArray(value)) {
    return [];
  }
  const normalized: ChatAttachment[] = [];
  for (const item of value) {
    if (!item || typeof item !== 'object') {
      continue;
    }
    const candidate = item as { name?: unknown; mime?: unknown; content?: unknown };
    if (
      typeof candidate.name !== 'string'
      || !candidate.name.trim()
      || typeof candidate.mime !== 'string'
      || !candidate.mime.trim()
      || typeof candidate.content !== 'string'
    ) {
      continue;
    }
    normalized.push({
      name: candidate.name.trim(),
      mime: candidate.mime.trim(),
      content: candidate.content,
    });
  }
  return normalized;
};

const isChatMessage = (value: unknown): value is ChatMessage => {
  if (!value || typeof value !== 'object') {
    return false;
  }
  const candidate = value as {
    message_id?: unknown;
    role?: unknown;
    lane?: unknown;
    content?: unknown;
    created_at?: unknown;
    trace_id?: unknown;
    parent_user_message_id?: unknown;
    attachments?: unknown;
  };
  if (typeof candidate.message_id !== 'string' || !candidate.message_id.trim()) {
    return false;
  }
  if (candidate.role !== 'user' && candidate.role !== 'assistant' && candidate.role !== 'system') {
    return false;
  }
  if (candidate.lane !== undefined && candidate.lane !== 'chat' && candidate.lane !== 'workspace') {
    return false;
  }
  if (typeof candidate.content !== 'string') {
    return false;
  }
  if (typeof candidate.created_at !== 'string' || !candidate.created_at.trim()) {
    return false;
  }
  if (candidate.trace_id !== null && typeof candidate.trace_id !== 'string') {
    return false;
  }
  if (
    candidate.parent_user_message_id !== null
    && typeof candidate.parent_user_message_id !== 'string'
  ) {
    return false;
  }
  if (candidate.attachments !== undefined && !Array.isArray(candidate.attachments)) {
    return false;
  }
  return true;
};

export const parseMessages = (value: unknown): ChatMessage[] => {
  if (!Array.isArray(value)) {
    return [];
  }
  return value.filter(isChatMessage).map((message) => ({
    ...message,
    lane: (message as { lane?: unknown }).lane === 'workspace' ? 'workspace' : 'chat',
    attachments: parseChatAttachments((message as { attachments?: unknown }).attachments),
  }));
};

export const parseComposerSettings = (value: unknown): ComposerUiSettings => {
  if (!value || typeof value !== 'object') {
    return DEFAULT_COMPOSER_SETTINGS;
  }
  const settings = (value as { settings?: unknown }).settings;
  if (!settings || typeof settings !== 'object') {
    return DEFAULT_COMPOSER_SETTINGS;
  }
  const composer = (settings as { composer?: unknown }).composer;
  if (!composer || typeof composer !== 'object') {
    return DEFAULT_COMPOSER_SETTINGS;
  }
  const candidate = composer as {
    long_paste_to_file_enabled?: unknown;
    long_paste_threshold_chars?: unknown;
  };
  const enabled =
    typeof candidate.long_paste_to_file_enabled === 'boolean'
      ? candidate.long_paste_to_file_enabled
      : DEFAULT_COMPOSER_SETTINGS.longPasteToFileEnabled;
  const threshold =
    typeof candidate.long_paste_threshold_chars === 'number'
      && Number.isFinite(candidate.long_paste_threshold_chars)
      && candidate.long_paste_threshold_chars > 0
      ? Math.floor(candidate.long_paste_threshold_chars)
      : DEFAULT_COMPOSER_SETTINGS.longPasteThresholdChars;
  return {
    longPasteToFileEnabled: enabled,
    longPasteThresholdChars: threshold,
  };
};

export const parseUiTheme = (value: unknown): UiTheme => {
  if (!value || typeof value !== 'object') {
    return DEFAULT_UI_THEME;
  }
  const settings = (value as { settings?: unknown }).settings;
  if (!settings || typeof settings !== 'object') {
    return DEFAULT_UI_THEME;
  }
  const appearance = (settings as { appearance?: unknown }).appearance;
  if (!appearance || typeof appearance !== 'object') {
    return DEFAULT_UI_THEME;
  }
  const theme = (appearance as { theme?: unknown }).theme;
  return theme === 'oled' || theme === 'warm' ? theme : DEFAULT_UI_THEME;
};

export const parseUserMessageColor = (value: unknown): UserMessageColor => {
  if (!value || typeof value !== 'object') {
    return DEFAULT_USER_MESSAGE_COLOR;
  }
  const settings = (value as { settings?: unknown }).settings;
  if (!settings || typeof settings !== 'object') {
    return DEFAULT_USER_MESSAGE_COLOR;
  }
  const appearance = (settings as { appearance?: unknown }).appearance;
  if (!appearance || typeof appearance !== 'object') {
    return DEFAULT_USER_MESSAGE_COLOR;
  }
  const color = (appearance as { user_message_color?: unknown }).user_message_color;
  return isUserMessageColor(color) ? color : DEFAULT_USER_MESSAGE_COLOR;
};

export const parseSelectedModel = (value: unknown): SelectedModel | null => {
  if (!value || typeof value !== 'object') {
    return null;
  }
  const candidate = value as { provider?: unknown; model?: unknown };
  if (typeof candidate.provider !== 'string' || typeof candidate.model !== 'string') {
    return null;
  }
  return { provider: candidate.provider, model: candidate.model };
};

const REASONING_EFFORTS: readonly string[] = ['instant', 'low', 'medium', 'high', 'max'];
const ROUTE_OPTION_STATES: readonly string[] = ['sent', 'prompt_injected', 'not_sent', 'unknown'];

const parseEffort = (value: unknown): ReasoningEffort | null =>
  typeof value === 'string' && REASONING_EFFORTS.includes(value)
    ? (value as ReasoningEffort) : null;

const parseOptionState = (value: unknown): RouteOptionState =>
  typeof value === 'string' && ROUTE_OPTION_STATES.includes(value)
    ? (value as RouteOptionState) : 'unknown';

const parseNullableBool = (value: unknown): boolean | null =>
  typeof value === 'boolean' ? value : null;

export const parseRouteOptions = (value: unknown): RouteOptions | null => {
  if (!value || typeof value !== 'object') return null;
  const candidate = value as Record<string, unknown>;
  const options: RouteOptions = {
    reasoning_effort: parseEffort(candidate.reasoning_effort),
    thinking_enabled: parseNullableBool(candidate.thinking_enabled),
    reasoning_summary: parseNullableBool(candidate.reasoning_summary),
  };
  return options.reasoning_effort === null
    && options.thinking_enabled === null
    && options.reasoning_summary === null ? null : options;
};

export const parseRouteOptionsState = (value: unknown): RouteOptionsState | null => {
  if (!value || typeof value !== 'object') return null;
  const body = value as Record<string, unknown>;
  const effective = (body.effective ?? {}) as Record<string, unknown>;
  const capabilities = (body.capabilities ?? {}) as Record<string, unknown>;
  const usage = (body.usage ?? {}) as Record<string, unknown>;
  const fallback = (body.fallback ?? {}) as Record<string, unknown>;
  const routes = Array.isArray(fallback.routes)
    ? fallback.routes.flatMap((item) => {
      if (!item || typeof item !== 'object') return [];
      const route = item as Record<string, unknown>;
      return typeof route.provider === 'string' && typeof route.model === 'string'
        ? [{ provider: route.provider, model: route.model }] : [];
    })
    : [];
  return {
    provider: typeof body.provider === 'string' ? body.provider : null,
    model: typeof body.model === 'string' ? body.model : null,
    requested: parseRouteOptions(body.requested),
    effective: {
      reasoning_effort: parseEffort(effective.reasoning_effort),
      thinking: parseOptionState(effective.thinking),
      thinking_enabled: parseNullableBool(effective.thinking_enabled),
      reasoning_summary: parseNullableBool(effective.reasoning_summary),
    },
    capabilities: {
      effort: parseOptionState(capabilities.effort),
      thinking: parseOptionState(capabilities.thinking),
      summary: parseOptionState(capabilities.summary),
      effort_default: parseEffort(capabilities.effort_default),
      effort_levels: Array.isArray(capabilities.effort_levels)
        ? capabilities.effort_levels.map(parseEffort).filter((value): value is ReasoningEffort => value !== null)
        : undefined,
      summary_default: parseNullableBool(capabilities.summary_default),
    },
    discrepancies: Array.isArray(body.discrepancies)
      ? body.discrepancies.filter((item): item is string => typeof item === 'string')
      : [],
    matchesRequest: body.matches_request === true,
    quota: typeof usage.quota === 'string' ? usage.quota : 'unknown',
    planQuotaLocked: body.plan_quota_locked === true,
    fallbackEnabled: fallback.enabled === true,
    fallbackRoutes: routes,
  };
};

const TYPED_PROVIDER_ERROR_CODES: readonly string[] = [
  'quota_exhausted', 'rate_limited', 'auth_failed', 'context_too_long',
  'provider_unavailable', 'outcome_unknown', 'provider_error',
];

// Only a code the producer already typed counts; message text is
// never classified on the frontend.
export const parseTypedProviderError = (value: unknown): TypedProviderErrorInfo | null => {
  if (!value || typeof value !== 'object') return null;
  const body = value as Record<string, unknown>;
  const nested = body.typed_error;
  const source = nested && typeof nested === 'object'
    ? (nested as Record<string, unknown>) : body;
  const code = source.code;
  if (typeof code !== 'string' || !TYPED_PROVIDER_ERROR_CODES.includes(code)) return null;
  return {
    code: code as TypedProviderErrorCode,
    provider: typeof source.provider === 'string' ? source.provider : undefined,
    retryable: typeof source.retryable === 'boolean' ? source.retryable : undefined,
    retryAfterSeconds: typeof source.retry_after_seconds === 'number'
      ? source.retry_after_seconds : undefined,
    statusCode: typeof source.status_code === 'number' ? source.status_code : undefined,
  };
};

export const TYPED_ERROR_LABELS: Record<TypedProviderErrorCode, string> = {
  quota_exhausted: 'Provider quota exhausted.',
  rate_limited: 'Provider rate limit reached.',
  auth_failed: 'Provider authentication failed.',
  context_too_long: 'Context is too long for this model.',
  provider_unavailable: 'Provider is unavailable.',
  outcome_unknown: 'Generation outcome is unknown; it may have completed. Do not resend blindly.',
  provider_error: 'Provider rejected the request.',
};

export const formatTypedProviderError = (
  info: TypedProviderErrorInfo,
  t: (text: string) => string,
  message?: string | null,
): string => {
  const parts = [t(TYPED_ERROR_LABELS[info.code])];
  if (info.retryAfterSeconds !== undefined) {
    parts.push(`${t('Retry after')} ${Math.ceil(info.retryAfterSeconds)} ${t('seconds')}.`);
  } else if (info.retryable === true) {
    parts.push(t('You can retry.'));
  } else if (info.retryable === false && info.code !== 'outcome_unknown') {
    parts.push(t('Retrying unchanged will not help.'));
  }
  const detail = message?.trim();
  if (detail && !parts.join(' ').includes(detail)) parts.push(detail);
  return parts.join(' ');
};

export const parseLastUsage = (value: unknown): LastUsage | null => {
  if (!value || typeof value !== 'object') return null;
  const body = value as Record<string, unknown>;
  const num = (item: unknown): number | null =>
    typeof item === 'number' && Number.isFinite(item) ? item : null;
  const usage: LastUsage = {
    promptTokens: num(body.prompt_tokens),
    completionTokens: num(body.completion_tokens),
    totalTokens: num(body.total_tokens),
  };
  return usage.promptTokens === null && usage.completionTokens === null
    && usage.totalTokens === null ? null : usage;
};

export const parseWorkspaceRoot = (value: unknown): string => {
  if (typeof value !== 'string') {
    return '';
  }
  return value.trim();
};

export const parseDecisionResumeWorkspaceRoot = (value: unknown): string | null => {
  if (!value || typeof value !== 'object') {
    return null;
  }
  const candidate = value as {
    source_endpoint?: unknown;
    data?: unknown;
  };
  if (!candidate.data || typeof candidate.data !== 'object') {
    return null;
  }
  if (candidate.source_endpoint === 'workspace.root_select') {
    const rootPath = (candidate.data as { root_path?: unknown }).root_path;
    const normalized = parseWorkspaceRoot(rootPath);
    return normalized || null;
  }
  if (candidate.source_endpoint === 'project.command') {
    const rootApplied = (candidate.data as { root_applied?: unknown }).root_applied;
    const normalized = parseWorkspaceRoot(rootApplied);
    return normalized || null;
  }
  return null;
};

export const parseProviderModels = (value: unknown): ProviderModels[] => {
  if (!Array.isArray(value)) {
    return [];
  }
  const providers: ProviderModels[] = [];
  for (const item of value) {
    if (!item || typeof item !== 'object') {
      continue;
    }
    const candidate = item as {
      provider?: unknown; display_name?: unknown; models?: unknown;
      model_display_names?: unknown; error?: unknown; status?: unknown;
      quota_locked?: unknown;
    };
    if (typeof candidate.provider !== 'string' || !Array.isArray(candidate.models)) {
      continue;
    }
    const displayNames = candidate.model_display_names;
    const modelDisplayNames = displayNames && typeof displayNames === 'object' && !Array.isArray(displayNames)
      ? new Map(Object.entries(displayNames).filter((entry): entry is [string, string] =>
        typeof entry[1] === 'string' && Boolean(entry[1].trim())))
      : undefined;
    providers.push({
      provider: candidate.provider,
      displayName: typeof candidate.display_name === 'string' ? candidate.display_name : undefined,
      models: candidate.models.filter((entry): entry is string => typeof entry === 'string'),
      ...(modelDisplayNames && { modelDisplayNames }),
      error:
        typeof candidate.error === 'string' || candidate.error === null ? candidate.error : null,
      status: typeof candidate.status === 'string' ? candidate.status : null,
      quotaLocked: candidate.quota_locked === true,
    });
  }
  return providers;
};

export const isChatGptPlanProvider = (provider: string | null): boolean =>
  provider !== null && /^chatgpt-plan-[0-9a-f]{32}$/.test(provider);

const isCustomProvider = (provider: string | null): boolean =>
  provider !== null && /^custom-[0-9a-f]{32}$/.test(provider);

const STANDARD_PROVIDER_LABELS: Record<string, string> = {
  local: 'Local',
  xai: 'xAI',
  inception: 'Inception',
  deepseek: 'DeepSeek',
  openrouter: 'OpenRouter',
};

const stripEmailsFromLabel = (value: string): string =>
  value
    .replace(/\b[^\s@]+@[^\s@]+\.[^\s@]+\b/g, '')
    .replace(/\(\s*\)/g, '')
    .replace(/\s*[·•\-–—|,/]+\s*$/g, '')
    .replace(/^\s*[·•\-–—|,/]+\s*/g, '')
    .replace(/\s{2,}/g, ' ')
    .trim();

// The provider list is reordered by catalog refreshes. Use the same
// deterministic order as the picker, not the current array position.
// Ordinals are display-only and can change when the account set changes.
export const chatGptPlanOrdinal = (
  provider: string,
  providerModels: ProviderModels[],
): number | null => {
  const ids = [...new Set(providerModels
    .filter((item) => isChatGptPlanProvider(item.provider))
    .map((item) => item.provider))].sort((a, b) => a.localeCompare(b));
  const index = ids.indexOf(provider);
  return ids.length > 1 && index >= 0 ? index + 1 : null;
};

const extractChatGptAccountTag = (
  provider: ProviderModels,
  ordinal: number,
): string => {
  const raw = provider.displayName?.trim() ?? '';
  const withoutPrefix = raw
    .replace(/^(?:Подписка\s+ChatGPT|ChatGPT\s+subscription|ChatGPT)\s*[·•\-–—:]?\s*/i, '')
    .trim();
  const clean = stripEmailsFromLabel(withoutPrefix);
  // Even two identical cleaned labels need distinct, selectable identities.
  return clean ? `${clean} #${ordinal}` : `#${ordinal}`;
};

export const formatCompactModelLabel = (
  selectedModel: { provider: string; model: string } | null,
  providerModels: ProviderModels[],
  emptyLabel = 'Model not selected',
): string => {
  if (!selectedModel) {
    return emptyLabel;
  }
  const selectedProvider = providerModels.find((item) => item.provider === selectedModel.provider);
  const rawModelLabel = selectedProvider?.modelDisplayNames?.get(selectedModel.model) ?? selectedModel.model;

  if (isChatGptPlanProvider(selectedModel.provider)) {
    const ordinal = chatGptPlanOrdinal(selectedModel.provider, providerModels);
    if (ordinal !== null && selectedProvider) {
      const accountTag = extractChatGptAccountTag(selectedProvider, ordinal);
      return `${rawModelLabel} · ${accountTag}`;
    }
    return rawModelLabel;
  }

  if (isCustomProvider(selectedModel.provider)) {
    const cleanName = selectedProvider?.displayName ? stripEmailsFromLabel(selectedProvider.displayName) : '';
    return cleanName ? `${cleanName} · ${rawModelLabel}` : rawModelLabel;
  }

  // The initial summary deliberately has empty model catalogs. The label
  // must identify the selected provider independently of lazy catalog loads.
  const providerLabel = STANDARD_PROVIDER_LABELS[selectedModel.provider]
    || selectedProvider?.displayName?.trim() || selectedModel.provider;
  const normalizedLabel = rawModelLabel.toLowerCase();
  const normalizedProvider = providerLabel.toLowerCase();
  const alreadyQualified = normalizedLabel === normalizedProvider
    || ['-', '/', ':', '.', '_', ' '].some((separator) =>
      normalizedLabel.startsWith(normalizedProvider + separator));
  return alreadyQualified ? rawModelLabel : `${providerLabel} · ${rawModelLabel}`;
};

export const sortSessionsByUpdated = (value: SessionSummary[]): SessionSummary[] => {
  return [...value].sort((a, b) => {
    const aTime = Date.parse(a.updated_at);
    const bTime = Date.parse(b.updated_at);
    const aValue = Number.isNaN(aTime) ? 0 : aTime;
    const bValue = Number.isNaN(bTime) ? 0 : bTime;
    return bValue - aValue;
  });
};

export const parseSessions = (value: unknown): SessionSummary[] => {
  if (!Array.isArray(value)) {
    return [];
  }
  const sessions: SessionSummary[] = [];
  for (const item of value) {
    if (!item || typeof item !== 'object') {
      continue;
    }
    const candidate = item as {
      session_id?: unknown;
      title?: unknown;
      created_at?: unknown;
      updated_at?: unknown;
      message_count?: unknown;
      chat_message_count?: unknown;
      workspace_message_count?: unknown;
      last_message_lane?: unknown;
      title_override?: unknown;
      folder_id?: unknown;
    };
    if (
      typeof candidate.session_id !== 'string'
      || typeof candidate.created_at !== 'string'
      || typeof candidate.updated_at !== 'string'
      || typeof candidate.message_count !== 'number'
    ) {
      continue;
    }
    const title =
      typeof candidate.title === 'string' && candidate.title.trim()
        ? candidate.title.trim()
        : candidate.session_id.slice(0, 8);
    sessions.push({
      session_id: candidate.session_id,
      title,
      created_at: candidate.created_at,
      updated_at: candidate.updated_at,
      message_count: candidate.message_count,
      chat_message_count:
        typeof candidate.chat_message_count === 'number'
          ? candidate.chat_message_count
          : candidate.message_count,
      workspace_message_count:
        typeof candidate.workspace_message_count === 'number'
          ? candidate.workspace_message_count
          : 0,
      last_message_lane:
        candidate.last_message_lane === 'workspace' || candidate.last_message_lane === 'chat'
          ? candidate.last_message_lane
          : null,
      title_override: typeof candidate.title_override === 'string' ? candidate.title_override : null,
      folder_id: typeof candidate.folder_id === 'string' ? candidate.folder_id : null,
    });
  }
  return sessions;
};

export const parseFolders = (value: unknown): FolderSummary[] => {
  if (!Array.isArray(value)) {
    return [];
  }
  const folders: FolderSummary[] = [];
  for (const item of value) {
    if (!item || typeof item !== 'object') {
      continue;
    }
    const candidate = item as {
      folder_id?: unknown;
      name?: unknown;
      created_at?: unknown;
      updated_at?: unknown;
    };
    if (
      typeof candidate.folder_id !== 'string'
      || typeof candidate.name !== 'string'
      || typeof candidate.created_at !== 'string'
      || typeof candidate.updated_at !== 'string'
    ) {
      continue;
    }
    folders.push({
      folder_id: candidate.folder_id,
      name: candidate.name,
      created_at: candidate.created_at,
      updated_at: candidate.updated_at,
    });
  }
  return folders;
};

export const parseSessionOutput = (value: unknown): { content: string | null; updatedAt: string | null } => {
  if (!value || typeof value !== 'object') {
    return { content: null, updatedAt: null };
  }
  const candidate = value as { content?: unknown; updated_at?: unknown };
  const content = typeof candidate.content === 'string' ? candidate.content : null;
  const updatedAt = typeof candidate.updated_at === 'string' ? candidate.updated_at : null;
  return { content, updatedAt };
};

export const parseSessionFiles = (value: unknown): string[] => {
  if (!Array.isArray(value)) {
    return [];
  }
  return value.filter((item): item is string => typeof item === 'string' && item.trim().length > 0);
};

// Retention mirror of the server bound (MAX_ARTIFACTS_PER_SESSION in
// server/artifact_records.py): the newest records win, on snapshot
// parse and on live merge alike, so a tab cannot grow artifacts the
// server has already trimmed.
export const MAX_SESSION_ARTIFACTS = 100;

const parseSessionArtifact = (item: unknown): SessionArtifactRecord | null => {
  if (!item || typeof item !== 'object') {
    return null;
  }
  const candidate = item as {
    id?: unknown;
    kind?: unknown;
    title?: unknown;
    content?: unknown;
    created_at?: unknown;
    display_target?: unknown;
    artifact_kind?: unknown;
    file_name?: unknown;
    file_ext?: unknown;
    language?: unknown;
    file_content?: unknown;
    version?: unknown;
    content_digest?: unknown;
  };
  if (typeof candidate.id !== 'string' || !candidate.id.trim()) {
    return null;
  }
  if (candidate.kind !== 'output') {
    return null;
  }
  if (typeof candidate.content !== 'string' || !candidate.content.trim()) {
    return null;
  }
  const title =
    typeof candidate.title === 'string' && candidate.title.trim()
      ? candidate.title.trim()
      : candidate.content.split('\n').find((line) => line.trim())?.trim().slice(0, 80) || 'Result';
  const versionKnown = (candidate as { versionKnown?: unknown }).versionKnown !== false
    && (candidate.version === undefined
      || (typeof candidate.version === 'number'
        && Number.isSafeInteger(candidate.version)
        && candidate.version >= 1));
  return {
    id: candidate.id.trim(),
    version: versionKnown && typeof candidate.version === 'number'
      ? candidate.version
      : 1,
    versionKnown,
    contentDigest:
      typeof candidate.content_digest === 'string' && candidate.content_digest
        ? candidate.content_digest
        : null,
    kind: 'output',
    title,
    content: candidate.content,
    createdAt: typeof candidate.created_at === 'string' ? candidate.created_at : null,
    displayTarget: candidate.display_target === 'canvas' ? 'canvas' : 'chat',
    artifactKind: candidate.artifact_kind === 'file' ? 'file' : 'text',
    fileName: typeof candidate.file_name === 'string' ? candidate.file_name : null,
    fileExt: typeof candidate.file_ext === 'string' ? candidate.file_ext : null,
    language: typeof candidate.language === 'string' ? candidate.language : null,
    fileContent: typeof candidate.file_content === 'string' ? candidate.file_content : null,
  };
};

// One artifact identity appears once: the highest version wins, a stale
// lower-version replay never rolls the record back, and an equal-version
// redelivery of the same digest is the same delivery (no duplicate, no
// reorder). A changed record moves to the newest position so retention
// keeps what was delivered last.
export const mergeSessionArtifact = (
  artifacts: SessionArtifactRecord[],
  incoming: SessionArtifactRecord,
): SessionArtifactRecord[] => {
  const existing = artifacts.find((item) => item.id === incoming.id);
  if (existing) {
    // Versions compare only when both are known facts. An unknown
    // incoming version proves neither stale nor fresh, so the known
    // record stays; a proven version replaces an unproven record.
    if (incoming.versionKnown && existing.versionKnown
        && incoming.version < existing.version) {
      return artifacts;
    }
    if (!incoming.versionKnown && existing.versionKnown) {
      return artifacts;
    }
    if (
      incoming.versionKnown === existing.versionKnown
      && incoming.version === existing.version
      && incoming.contentDigest !== null
      && incoming.contentDigest === existing.contentDigest
    ) {
      return artifacts;
    }
    if (incoming.versionKnown === existing.versionKnown
        && incoming.version === existing.version
        && incoming.content === existing.content) {
      return artifacts;
    }
  }
  const next = [...artifacts.filter((item) => item.id !== incoming.id), incoming];
  return next.length > MAX_SESSION_ARTIFACTS
    ? next.slice(next.length - MAX_SESSION_ARTIFACTS)
    : next;
};

export const removeSessionArtifactsById = (
  artifacts: SessionArtifactRecord[],
  artifactIds: ReadonlySet<string>,
): SessionArtifactRecord[] => (
  artifactIds.size === 0
    ? artifacts
    : artifacts.filter((item) => !artifactIds.has(item.id))
);

export const parseSessionArtifacts = (value: unknown): SessionArtifactRecord[] => {
  if (!Array.isArray(value)) {
    return [];
  }
  let artifacts: SessionArtifactRecord[] = [];
  for (const item of value) {
    const parsed = parseSessionArtifact(item);
    if (parsed) {
      artifacts = mergeSessionArtifact(artifacts, parsed);
    }
  }
  return artifacts;
};

export const parseDisplayDecision = (value: unknown): DisplayDecision | null => {
  if (!value || typeof value !== 'object') {
    return null;
  }
  const candidate = value as { target?: unknown; artifact_id?: unknown; forced?: unknown };
  if (candidate.target !== 'chat' && candidate.target !== 'canvas') {
    return null;
  }
  return {
    target: candidate.target,
    artifactId: typeof candidate.artifact_id === 'string' ? candidate.artifact_id : null,
    forced: candidate.forced === true,
  };
};

const unreadableUiDecision = (value: unknown): UiDecision => {
  const candidate = value && typeof value === 'object'
    ? (value as { id?: unknown; created_at?: unknown; updated_at?: unknown })
    : {};
  return {
    id: typeof candidate.id === 'string' ? candidate.id.trim() : '',
    kind: 'decision',
    decision_type: null,
    status: 'unknown',
    blocking: true,
    reason: 'Сервер ждёт решения, но его описание не удалось прочитать.',
    summary: 'Решение есть, но нечитаемо. Отправка заблокирована, пока сервер не пришлёт понятное состояние.',
    proposed_action: {},
    options: [],
    default_option_id: null,
    context: {},
    created_at: typeof candidate.created_at === 'string' ? candidate.created_at : '',
    updated_at: typeof candidate.updated_at === 'string' ? candidate.updated_at : '',
    resolved_at: null,
    unreadable: true,
  };
};

export const parseUiDecision = (value: unknown): UiDecision | null => {
  // Absent (null/undefined) is "no decision". Anything else present but
  // invalid is an unreadable decision: fail closed, never silently drop it.
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value !== 'object') {
    return unreadableUiDecision(value);
  }
  const candidate = value as {
    id?: unknown;
    kind?: unknown;
    decision_type?: unknown;
    status?: unknown;
    blocking?: unknown;
    reason?: unknown;
    summary?: unknown;
    proposed_action?: unknown;
    options?: unknown;
    default_option_id?: unknown;
    context?: unknown;
    created_at?: unknown;
    updated_at?: unknown;
    resolved_at?: unknown;
  };
  if (typeof candidate.id !== 'string' || !candidate.id.trim()) {
    return unreadableUiDecision(value);
  }
  if (candidate.kind !== 'approval' && candidate.kind !== 'decision') {
    return unreadableUiDecision(value);
  }
  if (
    candidate.status !== 'pending'
    && candidate.status !== 'approved'
    && candidate.status !== 'rejected'
    && candidate.status !== 'executing'
    && candidate.status !== 'resolved'
    && candidate.status !== 'expired'
  ) {
    return unreadableUiDecision(value);
  }
  if (typeof candidate.reason !== 'string' || typeof candidate.summary !== 'string') {
    return unreadableUiDecision(value);
  }
  // The blocking flag decides whether the composer stays locked; a missing or
  // non-boolean value must not silently become false (DOT P2 on #367).
  if (typeof candidate.blocking !== 'boolean') {
    return unreadableUiDecision(value);
  }
  if (typeof candidate.created_at !== 'string' || typeof candidate.updated_at !== 'string') {
    return unreadableUiDecision(value);
  }
  const optionsRaw = candidate.options;
  const usableOptions = Array.isArray(optionsRaw)
    ? optionsRaw.filter((item): item is { id: string; title: string; action: string; payload?: unknown; risk?: unknown } => {
        return (
          !!item
          && typeof item === 'object'
          && typeof (item as { id?: unknown }).id === 'string'
          && typeof (item as { title?: unknown }).title === 'string'
          && typeof (item as { action?: unknown }).action === 'string'
        );
      })
    : [];
  // Dropped options are not silently forgotten: the remaining choice may
  // be incomplete, so the panel fail-closes responding.
  const optionsUnreadable = !Array.isArray(optionsRaw)
    || usableOptions.length !== optionsRaw.length;
  const options = usableOptions.map((item) => ({
    id: item.id,
    title: item.title,
    action: item.action,
    payload: item.payload && typeof item.payload === 'object' ? (item.payload as Record<string, unknown>) : {},
    risk: (item.risk === 'low' || item.risk === 'medium' || item.risk === 'high'
      ? item.risk
      : 'unknown') as DecisionOptionRisk,
  }));
  const proposedAction =
    candidate.proposed_action && typeof candidate.proposed_action === 'object'
      ? (candidate.proposed_action as Record<string, unknown>)
      : {};
  const context =
    candidate.context && typeof candidate.context === 'object'
      ? (candidate.context as Record<string, unknown>)
      : {};
  return {
    id: candidate.id.trim(),
    kind: candidate.kind,
    decision_type:
      candidate.decision_type === 'tool_approval'
      || candidate.decision_type === 'plan_execute'
      || candidate.decision_type === 'agent_decision'
      || candidate.decision_type === 'memory_save'
      || candidate.decision_type === 'end_session'
      || candidate.decision_type === 'user_auth'
        ? candidate.decision_type
        : null,
    status: candidate.status,
    blocking: candidate.blocking,
    reason: candidate.reason,
    summary: candidate.summary,
    proposed_action: proposedAction,
    options,
    default_option_id:
      typeof candidate.default_option_id === 'string' ? candidate.default_option_id : null,
    context,
    created_at: candidate.created_at,
    updated_at: candidate.updated_at,
    resolved_at: typeof candidate.resolved_at === 'string' ? candidate.resolved_at : null,
    ...(optionsUnreadable ? { optionsUnreadable: true } : {}),
  };
};

export const parseSessionMode = (value: unknown): SessionMode => (
  isSessionMode(value) ? value : 'unknown'
);

const isModeTransitionReasonCode = (value: unknown): value is ModeTransitionReasonCode =>
  value === 'already_active'
  || value === 'mode_transition_not_allowed'
  || value === 'plan_not_approved'
  || value === 'auto_run_active';

const MODE_PRESENTATION_FALLBACK: Record<KnownSessionMode, ModePresentation> = {
  ask: { intent: 'discuss', target: 'chat' },
  plan: { intent: 'plan', target: 'chat' },
  act: { intent: 'execute_plan', target: 'chat' },
  auto: { intent: 'agent', target: 'chat' },
  desktop: { intent: 'computer', target: 'computer' },
};

// Server presentation is authoritative when present; an old payload without
// it (or with unknown values) falls back to the mode-derived projection.
const parseModePresentation = (value: unknown, mode: KnownSessionMode): ModePresentation => {
  if (value && typeof value === 'object') {
    const candidate = value as { intent?: unknown; target?: unknown };
    const intent = candidate.intent;
    const target = candidate.target;
    if (
      (intent === 'discuss' || intent === 'plan' || intent === 'execute_plan'
        || intent === 'agent' || intent === 'computer')
      && (target === 'chat' || target === 'computer')
    ) {
      return { intent, target };
    }
  }
  return MODE_PRESENTATION_FALLBACK[mode];
};

export const parseModeTransitions = (value: unknown): ModeTransitionsContract | null => {
  if (!value || typeof value !== 'object') {
    return null;
  }
  const candidate = value as { current_mode?: unknown; presentation?: unknown; targets?: unknown };
  // Transitions for an unrecognised current mode are not usable: inventing
  // a current mode would open transitions the server never granted.
  if (!isSessionMode(candidate.current_mode)) {
    return null;
  }
  const currentMode = candidate.current_mode;
  if (!candidate.targets || typeof candidate.targets !== 'object') {
    return null;
  }
  const parsedTargets = {} as ModeTransitionsContract['targets'];
  for (const mode of ['ask', 'plan', 'act', 'auto', 'desktop'] as const) {
    const item = (candidate.targets as Record<string, unknown>)[mode];
    if (!item || typeof item !== 'object') {
      return null;
    }
    const target = item as {
      allowed?: unknown;
      reason_code?: unknown;
      requires_confirm?: unknown;
      message?: unknown;
    };
    if (typeof target.allowed !== 'boolean' || typeof target.requires_confirm !== 'boolean') {
      return null;
    }
    const reasonCode = isModeTransitionReasonCode(target.reason_code) ? target.reason_code : null;
    const message = typeof target.message === 'string' ? target.message : null;
    parsedTargets[mode] = {
      allowed: target.allowed,
      reasonCode,
      requiresConfirm: target.requires_confirm,
      message,
    };
  }
  return {
    currentMode,
    presentation: parseModePresentation(candidate.presentation, currentMode),
    targets: parsedTargets,
  };
};

export const parseAutoState = (value: unknown): AutoState | null => {
  // Absent is "no auto run". A present payload with an unrecognised status
  // (or unreadable fields) is an explicit unknown state, never idle/absent:
  // the run may still be active on the server.
  if (value === null || value === undefined) {
    return null;
  }
  const candidate = (value && typeof value === 'object' ? value : {}) as {
    run_id?: unknown;
    status?: unknown;
    goal?: unknown;
    started_at?: unknown;
    updated_at?: unknown;
    planner?: unknown;
    plan?: unknown;
    coders?: unknown;
    merge?: unknown;
    verifier?: unknown;
    skill?: unknown;
    approval?: unknown;
    error?: unknown;
  };
  const status = candidate.status;
  const knownStatus =
    status === 'idle'
    || status === 'running'
    || status === 'planning'
    || status === 'coding'
    || status === 'merging'
    || status === 'verifying'
    || status === 'waiting_approval'
    || status === 'completed'
    || status === 'failed_conflict'
    || status === 'failed_verifier'
    || status === 'failed_worker'
    || status === 'failed_internal'
    || status === 'cancelled'
      ? status
      : 'unknown';
  return {
    run_id: typeof candidate.run_id === 'string' ? candidate.run_id : '',
    status: knownStatus,
    goal: typeof candidate.goal === 'string' ? candidate.goal : '',
    started_at: typeof candidate.started_at === 'string' ? candidate.started_at : '',
    updated_at: typeof candidate.updated_at === 'string' ? candidate.updated_at : '',
    planner: candidate.planner && typeof candidate.planner === 'object'
      ? (candidate.planner as Record<string, unknown>)
      : {},
    plan: candidate.plan && typeof candidate.plan === 'object'
      ? (candidate.plan as Record<string, unknown>)
      : null,
    coders: Array.isArray(candidate.coders)
      ? candidate.coders.filter((item): item is Record<string, unknown> => !!item && typeof item === 'object')
      : [],
    merge: candidate.merge && typeof candidate.merge === 'object'
      ? (candidate.merge as Record<string, unknown>)
      : {},
    verifier: candidate.verifier && typeof candidate.verifier === 'object'
      ? (candidate.verifier as Record<string, unknown>)
      : null,
    skill: parseSkillRunReport(candidate.skill),
    approval: candidate.approval && typeof candidate.approval === 'object'
      ? (candidate.approval as Record<string, unknown>)
      : null,
    error: typeof candidate.error === 'string' ? candidate.error : null,
  };
};

const parseSkillRunReport = (value: unknown): SkillRunReportUi | null => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return null;
  }
  const candidate = value as Record<string, unknown>;
  const status = candidate.status;
  if (status !== 'completed' && status !== 'failed' && status !== 'skipped') {
    return null;
  }
  const supportingSkills = Array.isArray(candidate.supporting_skills)
    ? candidate.supporting_skills.flatMap((entry) => {
        if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
          return [];
        }
        const supporting = entry as Record<string, unknown>;
        return typeof supporting.skill_id === 'string' && typeof supporting.version === 'string'
          ? [{ skill_id: supporting.skill_id, version: supporting.version }]
          : [];
      })
    : [];
  return {
    status,
    skill_id: typeof candidate.skill_id === 'string' ? candidate.skill_id : null,
    version: typeof candidate.version === 'string' ? candidate.version : null,
    supporting_skills: supportingSkills,
    ...(typeof candidate.reason === 'string' ? { reason: candidate.reason } : {}),
  };
};

// Send-path guard: an unknown revision carries only a placeholder, so
// approve/execute must refuse before any request is built with it.
// The panel disables the buttons too; this keeps the invariant even
// for a programmatic caller.
export const assertKnownPlanRevision = (plan: PlanEnvelope): void => {
  if (plan.plan_revision_known !== true) {
    throw new Error('Plan revision is unknown; approve/execute are unavailable.');
  }
};

export const parsePlanEnvelope = (value: unknown): PlanEnvelope | null => {
  // Absent is "no plan". A present payload with an unrecognised status is
  // an explicit unknown state, never an invented draft that could be
  // approved or executed.
  if (value === null || value === undefined) {
    return null;
  }
  const candidate = (value && typeof value === 'object' ? value : {}) as {
    plan_id?: unknown;
    plan_hash?: unknown;
    plan_revision?: unknown;
    status?: unknown;
    goal?: unknown;
    scope_in?: unknown;
    scope_out?: unknown;
    assumptions?: unknown;
    inputs_needed?: unknown;
    audit_log?: unknown;
    steps?: unknown;
    exit_criteria?: unknown;
    created_at?: unknown;
    updated_at?: unknown;
    approved_at?: unknown;
    approved_by?: unknown;
  };
  const status =
    candidate.status === 'draft'
    || candidate.status === 'approved'
    || candidate.status === 'running'
    || candidate.status === 'completed'
    || candidate.status === 'failed'
    || candidate.status === 'cancelled'
      ? candidate.status
      : 'unknown';
  // A plan revision is a binding identity fact: only a positive safe
  // integer is known. A fractional or unsafe value is never rounded
  // into a real-looking version (approve/execute fail closed on the
  // unknown flag; the placeholder below is never sent as a fact).
  const planRevisionKnown =
    (candidate as { plan_revision_known?: unknown }).plan_revision_known !== false
    && typeof candidate.plan_revision === 'number'
    && Number.isSafeInteger(candidate.plan_revision)
    && candidate.plan_revision > 0;
  const planRevision = planRevisionKnown
    ? (candidate.plan_revision as number)
    : 1;
  let contentUnreadable = typeof candidate.goal !== 'string' || !candidate.goal.trim();
  const normalizeStringList = (input: unknown): string[] => {
    if (!Array.isArray(input)) {
      if (input !== undefined) contentUnreadable = true;
      return [];
    }
    const strings = input.filter((item): item is string => typeof item === 'string');
    if (strings.length !== input.length) contentUnreadable = true;
    return strings;
  };
  if (!Array.isArray(candidate.steps)) contentUnreadable = true;
  const stepsRaw = Array.isArray(candidate.steps) ? candidate.steps : [];
  const objectSteps = stepsRaw.filter(
    (item): item is Record<string, unknown> => !!item && typeof item === 'object',
  );
  if (objectSteps.length !== stepsRaw.length) contentUnreadable = true;
  const steps = objectSteps
    .map((step) => {
      const rawStatus = step.status;
      const stepStatus: PlanStepStatus =
        rawStatus === 'todo'
        || rawStatus === 'doing'
        || rawStatus === 'waiting_approval'
        || rawStatus === 'blocked'
        || rawStatus === 'done'
        || rawStatus === 'failed'
          ? rawStatus
          : 'unknown';
      return {
        step_id: typeof step.step_id === 'string' ? step.step_id : '',
        title: typeof step.title === 'string' ? step.title : '',
        description: typeof step.description === 'string' ? step.description : '',
        allowed_tool_kinds: normalizeStringList(step.allowed_tool_kinds),
        acceptance_checks: normalizeStringList(step.acceptance_checks),
        status: stepStatus,
        details: typeof step.details === 'string' ? step.details : null,
      };
    })
    .filter((step) => step.step_id.trim().length > 0);
  if (steps.length !== objectSteps.length) contentUnreadable = true;
  if (!Array.isArray(candidate.audit_log) && candidate.audit_log !== undefined) {
    contentUnreadable = true;
  }
  const scopeIn = normalizeStringList(candidate.scope_in);
  const scopeOut = normalizeStringList(candidate.scope_out);
  const assumptions = normalizeStringList(candidate.assumptions);
  const inputsNeeded = normalizeStringList(candidate.inputs_needed);
  const exitCriteria = normalizeStringList(candidate.exit_criteria);
  return {
    plan_id: typeof candidate.plan_id === 'string' ? candidate.plan_id : '',
    plan_hash: typeof candidate.plan_hash === 'string' ? candidate.plan_hash : '',
    plan_revision: planRevision,
    plan_revision_known: planRevisionKnown,
    status,
    goal: typeof candidate.goal === 'string' ? candidate.goal : '',
    scope_in: scopeIn,
    scope_out: scopeOut,
    assumptions,
    inputs_needed: inputsNeeded,
    audit_log: Array.isArray(candidate.audit_log) ? candidate.audit_log : [],
    steps,
    exit_criteria: exitCriteria,
    ...(contentUnreadable ? { content_unreadable: true } : {}),
    created_at: typeof candidate.created_at === 'string' ? candidate.created_at : '',
    updated_at: typeof candidate.updated_at === 'string' ? candidate.updated_at : '',
    approved_at: typeof candidate.approved_at === 'string' ? candidate.approved_at : null,
    approved_by: typeof candidate.approved_by === 'string' ? candidate.approved_by : null,
  };
};

export const parseTaskExecution = (value: unknown): TaskExecutionState | null => {
  // Absent is "no task". A present payload with an unrecognised status is
  // an explicit unknown state, never an invented running task.
  if (value === null || value === undefined) {
    return null;
  }
  const candidate = (value && typeof value === 'object' ? value : {}) as {
    task_id?: unknown;
    plan_id?: unknown;
    plan_hash?: unknown;
    current_step_id?: unknown;
    current_step_id_known?: unknown;
    status?: unknown;
    started_at?: unknown;
    updated_at?: unknown;
  };
  const status =
    candidate.status === 'running'
    || candidate.status === 'completed'
    || candidate.status === 'failed'
    || candidate.status === 'cancelled'
      ? candidate.status
      : 'unknown';
  return {
    task_id: typeof candidate.task_id === 'string' ? candidate.task_id : '',
    plan_id: typeof candidate.plan_id === 'string' ? candidate.plan_id : '',
    plan_hash: typeof candidate.plan_hash === 'string' ? candidate.plan_hash : '',
    current_step_id: typeof candidate.current_step_id === 'string' ? candidate.current_step_id : null,
    // Preserve malformed/missing evidence when an already parsed task is
    // parsed again: its legacy null placeholder must never become known.
    current_step_id_known: (candidate.current_step_id_known === undefined || candidate.current_step_id_known === true)
      && Object.prototype.hasOwnProperty.call(candidate, 'current_step_id')
      && (candidate.current_step_id === null || typeof candidate.current_step_id === 'string'),
    status,
    started_at: typeof candidate.started_at === 'string' ? candidate.started_at : '',
    updated_at: typeof candidate.updated_at === 'string' ? candidate.updated_at : '',
  };
};

export const parseTraceId = (value: unknown): string | null => {
  if (typeof value !== 'string') {
    return null;
  }
  const normalized = value.trim();
  return normalized || null;
};

export const parseMwvReport = (value: unknown): MwvReportUi | null => {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return null;
  }
  const report = value as Record<string, unknown>;
  const normalized: MwvReportUi = {};

  if (typeof report.route === 'string') {
    normalized.route = report.route;
  }
  if (report.trace_id === null || typeof report.trace_id === 'string') {
    normalized.trace_id = report.trace_id;
  }
  if (typeof report.stop_reason_code === 'string') {
    normalized.stop_reason_code = report.stop_reason_code;
  }
  if (typeof report.plan_summary === 'string') {
    normalized.plan_summary = report.plan_summary;
  }
  if (typeof report.execution_summary === 'string') {
    normalized.execution_summary = report.execution_summary;
  }
  if (report.attempts && typeof report.attempts === 'object' && !Array.isArray(report.attempts)) {
    const attempts = report.attempts as { current?: unknown; max?: unknown };
    normalized.attempts = {
      current: typeof attempts.current === 'number' ? attempts.current : undefined,
      max: typeof attempts.max === 'number' ? attempts.max : undefined,
    };
  }
  if (report.verifier && typeof report.verifier === 'object' && !Array.isArray(report.verifier)) {
    normalized.verifier = report.verifier as { status?: string; duration_ms?: number | null; [k: string]: unknown };
  }
  const parsedSkill = parseSkillRunReport(report.skill);
  if (parsedSkill) {
    normalized.skill = parsedSkill;
  }

  for (const [key, entry] of Object.entries(report)) {
    if (key !== 'skill' && !(key in normalized)) {
      normalized[key] = entry;
    }
  }
  return normalized;
};

export const toMessageRuntimeMeta = (
  message: ChatMessage,
  lane: MessageLane,
  previous: MessageRuntimeMeta | null,
): MessageRuntimeMeta => {
  return {
    messageId: message.message_id,
    lane,
    traceId: previous?.traceId ?? message.trace_id ?? null,
    isFinal: true,
    mwvReport: previous?.mwvReport ?? null,
  };
};

export const groupSessionByDate = (value: string): 'today' | 'yesterday' | 'older' => {
  const parsed = Date.parse(value);
  if (Number.isNaN(parsed)) {
    return 'older';
  }
  const date = new Date(parsed);
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const startOfYesterday = new Date(startOfToday);
  startOfYesterday.setDate(startOfYesterday.getDate() - 1);
  if (date >= startOfToday) {
    return 'today';
  }
  if (date >= startOfYesterday) {
    return 'yesterday';
  }
  return 'older';
};

export const buildCanvasMessages = (
  messages: ChatMessage[],
  lane: MessageLane,
  runtimeMetaByMessageId: Record<string, MessageRuntimeMeta>,
): CanvasMessage[] => {
  return messages
    .filter(
      (message): message is ChatMessage & { role: 'user' | 'assistant' } =>
        message.role === 'user' || message.role === 'assistant',
    )
    .map((message) => ({
      id: message.message_id,
      messageId: message.message_id,
      role: message.role,
      content: message.content,
      createdAt: message.created_at,
      traceId: message.trace_id,
      parentUserMessageId: message.parent_user_message_id,
      attachments: message.attachments,
      transient: false,
      runtimeMeta: runtimeMetaByMessageId[message.message_id]
        ?? toMessageRuntimeMeta(message, lane, null),
    }));
};

const inferArtifactType = (content: string): Artifact['type'] => {
  if (content.includes('```')) {
    const match = content.match(/```\s*([a-zA-Z0-9_-]+)/);
    const lang = match ? match[1].toLowerCase() : '';
    if (lang === 'python' || lang === 'py') return 'PY';
    if (lang === 'javascript' || lang === 'js') return 'JS';
    if (lang === 'typescript' || lang === 'ts') return 'TS';
    if (lang === 'json') return 'JSON';
    if (lang === 'html') return 'HTML';
    if (lang === 'css') return 'CSS';
    if (lang === 'sh' || lang === 'shell' || lang === 'bash') return 'SH';
    return 'MD';
  }
  return 'TXT';
};

const inferArtifactTypeFromPath = (path: string): Artifact['type'] => {
  const normalized = path.trim().toLowerCase();
  if (normalized.endsWith('.py')) return 'PY';
  if (normalized.endsWith('.ts') || normalized.endsWith('.tsx')) return 'TS';
  if (normalized.endsWith('.js') || normalized.endsWith('.jsx')) return 'JS';
  if (normalized.endsWith('.json')) return 'JSON';
  if (normalized.endsWith('.html')) return 'HTML';
  if (normalized.endsWith('.css')) return 'CSS';
  if (normalized.endsWith('.sh')) return 'SH';
  if (normalized.endsWith('.md') || normalized.endsWith('.markdown')) return 'MD';
  return 'TXT';
};

const inferArtifactTypeFromLanguage = (languageRaw: string): Artifact['type'] => {
  const language = languageRaw.trim().toLowerCase();
  if (!language) {
    return 'TXT';
  }
  if (language === 'python' || language === 'py') return 'PY';
  if (language === 'typescript' || language === 'ts' || language === 'tsx') return 'TS';
  if (language === 'javascript' || language === 'js' || language === 'jsx') return 'JS';
  if (language === 'json') return 'JSON';
  if (language === 'html') return 'HTML';
  if (language === 'css') return 'CSS';
  if (language === 'shell' || language === 'bash' || language === 'sh') return 'SH';
  if (language === 'md' || language === 'markdown') return 'MD';
  return 'TXT';
};

const inferArtifactCategory = (type: Artifact['type']): Artifact['category'] => {
  if (type === 'TXT' || type === 'MD') return 'Document';
  if (type === 'JSON') return 'Config';
  if (type === 'SH') return 'Script';
  return 'Code';
};

export const buildArtifactsFromSources = (
  artifactsHistory: SessionArtifactRecord[],
  files: string[],
  streamingContentByArtifactId: Record<string, string>,
): Artifact[] => {
  const artifacts: Artifact[] = [];
  const seen = new Set<string>();
  const seenFileNames = new Set<string>();

  for (const item of artifactsHistory) {
    if (!item.content.trim()) {
      continue;
    }
    const id = `output-${item.id}`;
    const hasStreamOverride = Object.prototype.hasOwnProperty.call(streamingContentByArtifactId, id);
    const content = hasStreamOverride ? streamingContentByArtifactId[id] : item.content;
    let type: Artifact['type'];
    if (item.fileExt) {
      type = inferArtifactTypeFromPath(`file.${item.fileExt}`);
    } else if (item.fileName) {
      type = inferArtifactTypeFromPath(item.fileName);
    } else if (item.language) {
      type = inferArtifactTypeFromLanguage(item.language);
    } else {
      type = inferArtifactType(item.content);
    }
    if (seen.has(id)) {
      continue;
    }
    seen.add(id);
    const normalizedFileName = item.fileName?.trim().toLowerCase() ?? '';
    if (normalizedFileName) {
      seenFileNames.add(normalizedFileName);
    }
    artifacts.push({
      id,
      name: item.fileName || item.title,
      type,
      category: inferArtifactCategory(type),
      content,
      artifactKind: item.artifactKind,
      sourceArtifactId: item.id,
      fileName: item.fileName,
      fileExt: item.fileExt,
      language: item.language,
      fileContent: item.fileContent,
    });
  }

  for (const rawPath of files) {
    const path = rawPath.trim();
    const fileId = `file-${path}`;
    if (!path || seen.has(fileId)) {
      continue;
    }
    const pathBaseName = path.split('/').pop()?.toLowerCase() ?? '';
    if (pathBaseName && seenFileNames.has(pathBaseName)) {
      continue;
    }
    seen.add(fileId);
    const type = inferArtifactTypeFromPath(path);
    artifacts.push({
      id: fileId,
      name: path,
      type,
      category: inferArtifactCategory(type),
      content: `File path: ${path}`,
      artifactKind: 'file',
      sessionFilePath: path,
      fileName: path.split('/').pop() ?? path,
    });
  }

  return artifacts;
};

export const extractFilenameFromDisposition = (
  disposition: string | null,
  fallbackName: string,
): string => {
  if (!disposition) {
    return fallbackName;
  }
  const utf8Match = disposition.match(/filename\*=UTF-8''([^;]+)/i);
  if (utf8Match && utf8Match[1]) {
    try {
      const decoded = decodeURIComponent(utf8Match[1].trim());
      return decoded || fallbackName;
    } catch {
      return utf8Match[1].trim() || fallbackName;
    }
  }
  const basicMatch = disposition.match(/filename="?([^";]+)"?/i);
  if (basicMatch && basicMatch[1]) {
    return basicMatch[1].trim() || fallbackName;
  }
  return fallbackName;
};

export const triggerBrowserDownload = (blob: Blob, filename: string): void => {
  const url = window.URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.URL.revokeObjectURL(url);
};

export const extractSessionIdFromPayload = (payload: unknown): string | null => {
  if (!payload || typeof payload !== 'object') {
    return null;
  }
  const maybeSession = payload as {
    session_id?: unknown;
    session?: { session_id?: unknown };
  };
  if (typeof maybeSession.session_id === 'string' && maybeSession.session_id.trim()) {
    return maybeSession.session_id.trim();
  }
  const nested = maybeSession.session;
  if (nested && typeof nested === 'object' && typeof nested.session_id === 'string') {
    return nested.session_id.trim() || null;
  }
  return null;
};
