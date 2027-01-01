export type ChatRole = 'user' | 'assistant' | 'system';
export type MessageLane = 'chat' | 'workspace';

export type ComputerActivityEvent = {
  call_id?: string;
  kind: string;
  tool: string;
  ts: number;
  ok?: boolean;
  path?: string;
  command?: string;
  error?: string;
  duration_ms?: number;
};

export type MwvReportUi = {
  route?: string;
  trace_id?: string | null;
  stop_reason_code?: string;
  plan_summary?: string;
  execution_summary?: string;
  attempts?: { current?: number; max?: number };
  verifier?: { status?: string; duration_ms?: number | null; [k: string]: unknown };
  skill?: SkillRunReportUi;
  [k: string]: unknown;
};

export type SkillRunReportUi = {
  status: 'completed' | 'failed' | 'skipped';
  skill_id: string | null;
  version: string | null;
  supporting_skills: Array<{ skill_id: string; version: string }>;
  reason?: string;
};

export type MessageRuntimeMeta = {
  messageId: string;
  lane: MessageLane;
  traceId: string | null;
  isFinal: boolean;
  mwvReport: MwvReportUi | null;
};

export type ChatAttachment = {
  name: string;
  mime: string;
  content: string;
};

export type ChatMessage = {
  message_id: string;
  role: ChatRole;
  lane: MessageLane;
  content: string;
  created_at: string;
  trace_id: string | null;
  parent_user_message_id: string | null;
  attachments: ChatAttachment[];
};

export type UiDecisionStatus =
  | 'unknown'
  | 'pending'
  | 'approved'
  | 'rejected'
  | 'executing'
  | 'resolved'
  | 'expired';

export type DecisionOptionRisk = 'low' | 'medium' | 'high' | 'unknown';

export type UiDecisionOption = {
  id: string;
  title: string;
  action: string;
  payload: Record<string, unknown>;
  // 'unknown' when the server sent no recognisable risk: an absent risk
  // must never be presented as the invented default 'low'.
  risk: DecisionOptionRisk;
};

export type DecisionRespondChoice =
  | 'approve_once'
  | 'approve_session'
  | 'always_allow'
  | 'edit_and_approve'
  | 'edit_plan'
  | 'reject'
  | 'ask_user'
  | 'proceed_safe'
  | 'retry'
  | 'abort'
  | 'select_skill'
  | 'adjust_threshold'
  | 'create_candidate'
  | 'confirm'
  | 'edit_and_confirm';

export type UiDecision = {
  id: string;
  kind: 'approval' | 'decision';
  decision_type:
    | 'tool_approval'
    | 'plan_execute'
    | 'agent_decision'
    | 'memory_save'
    | 'end_session'
    | 'user_auth'
    | null;
  status: UiDecisionStatus;
  blocking: boolean;
  reason: string;
  summary: string;
  proposed_action: Record<string, unknown>;
  options: UiDecisionOption[];
  default_option_id: string | null;
  context: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  resolved_at: string | null;
  // Present on the server but not parseable by this client: the decision
  // exists and may be blocking, so the UI must fail closed instead of
  // pretending there is no decision.
  unreadable?: boolean;
  // Some answer options were present but not parseable (or options was
  // not a list): the usable options may be incomplete, so responding is
  // fail-closed instead of silently offering a partial choice.
  optionsUnreadable?: boolean;
};

export const SESSION_MODE_VALUES = ['ask', 'plan', 'act', 'auto', 'desktop'] as const;

export type KnownSessionMode = (typeof SESSION_MODE_VALUES)[number];

// 'unknown' is an explicit display state for a mode value this client does
// not recognise (or has not received yet); it must never be presented or
// acted on as a known mode.
export type SessionMode = KnownSessionMode | 'unknown';

export const SESSION_MODE_LABELS: Record<SessionMode, string> = {
  ask: 'Обсудить',
  plan: 'План',
  act: 'Выполнение плана',
  auto: 'Агент',
  desktop: 'Этот компьютер',
  unknown: 'Статус неизвестен',
};

export const isSessionMode = (value: unknown): value is KnownSessionMode =>
  typeof value === 'string' && SESSION_MODE_VALUES.some((mode) => mode === value);

export type ModeTransitionReasonCode =
  | 'already_active'
  | 'mode_transition_not_allowed'
  | 'plan_not_approved'
  | 'auto_run_active';

export type ModeTransitionTarget = {
  allowed: boolean;
  reasonCode: ModeTransitionReasonCode | null;
  requiresConfirm: boolean;
  message: string | null;
};

export type ModeIntent = 'discuss' | 'plan' | 'execute_plan' | 'agent' | 'computer';
export type ModeTarget = 'chat' | 'computer';

export type ModePresentation = {
  intent: ModeIntent;
  target: ModeTarget;
};

export type ModeTransitionsContract = {
  currentMode: KnownSessionMode;
  presentation: ModePresentation;
  targets: Record<KnownSessionMode, ModeTransitionTarget>;
};

export type AutoRunStatus =
  | 'unknown'
  | 'idle'
  | 'running'
  | 'planning'
  | 'coding'
  | 'merging'
  | 'verifying'
  | 'waiting_approval'
  | 'completed'
  | 'failed_conflict'
  | 'failed_verifier'
  | 'failed_worker'
  | 'failed_internal'
  | 'cancelled';

export type AutoState = {
  run_id: string;
  status: AutoRunStatus;
  goal: string;
  started_at: string;
  updated_at: string;
  planner: Record<string, unknown>;
  plan: Record<string, unknown> | null;
  coders: Array<Record<string, unknown>>;
  merge: Record<string, unknown>;
  verifier: Record<string, unknown> | null;
  skill: SkillRunReportUi | null;
  approval: Record<string, unknown> | null;
  error: string | null;
};

export type PlanStepStatus = 'unknown' | 'todo' | 'doing' | 'waiting_approval' | 'blocked' | 'done' | 'failed';

export type PlanStatus = 'unknown' | 'draft' | 'approved' | 'running' | 'completed' | 'failed' | 'cancelled';

export type TaskStatus = 'unknown' | 'running' | 'completed' | 'failed' | 'cancelled';

export type PlanStep = {
  step_id: string;
  title: string;
  description: string;
  allowed_tool_kinds: string[];
  acceptance_checks: string[];
  status: PlanStepStatus;
  details: string | null;
};

export type PlanEnvelope = {
  plan_id: string;
  plan_hash: string;
  plan_revision: number;
  // False when the server sent no readable revision: plan_revision then
  // carries no fact, the version is shown as unknown and approve/execute
  // binding is fail-closed.
  plan_revision_known?: boolean;
  // True when part of the plan content was present but not parseable
  // (dropped steps/list items, non-array sections, empty goal): the
  // displayed plan may be narrower than the server plan, so
  // approve/execute are fail-closed.
  content_unreadable?: boolean;
  status: PlanStatus;
  goal: string;
  scope_in: string[];
  scope_out: string[];
  assumptions: string[];
  inputs_needed: string[];
  audit_log: unknown[];
  steps: PlanStep[];
  exit_criteria: string[];
  created_at: string;
  updated_at: string;
  approved_at: string | null;
  approved_by: string | null;
};

export type TaskExecutionState = {
  task_id: string;
  plan_id: string;
  plan_hash: string;
  current_step_id: string | null;
  // The null fallback remains for legacy consumers; only a known explicit
  // null/string may support the compact reported-progress projection.
  current_step_id_known?: boolean;
  status: TaskStatus;
  started_at: string;
  updated_at: string;
};

export type SessionSummary = {
  session_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
  chat_message_count: number;
  workspace_message_count: number;
  last_message_lane: MessageLane | null;
  title_override?: string | null;
  folder_id?: string | null;
};

export type FolderSummary = {
  folder_id: string;
  name: string;
  created_at: string;
  updated_at: string;
};

export type SelectedModel = {
  provider: string;
  model: string;
};

export type ReasoningEffort = 'instant' | 'low' | 'medium' | 'high' | 'max';

export type RouteOptions = {
  reasoning_effort: ReasoningEffort | null;
  thinking_enabled: boolean | null;
  reasoning_summary: boolean | null;
};

export type RouteOptionState = 'sent' | 'prompt_injected' | 'not_sent' | 'unknown';

export type RouteOptionsState = {
  provider: string | null;
  model: string | null;
  requested: RouteOptions | null;
  effective: {
    reasoning_effort: ReasoningEffort | null;
    thinking: RouteOptionState;
    thinking_enabled?: boolean | null;
    reasoning_summary: boolean | null;
  };
  capabilities: {
    effort: RouteOptionState;
    thinking: RouteOptionState;
    summary: RouteOptionState;
    effort_default: ReasoningEffort | null;
    effort_levels?: ReasoningEffort[];
    summary_default: boolean | null;
  };
  discrepancies: string[];
  matchesRequest: boolean;
  quota: string;
  planQuotaLocked?: boolean;
  fallbackEnabled: boolean;
  fallbackRoutes: Array<{ provider: string; model: string }>;
};

export type TypedProviderErrorCode =
  | 'quota_exhausted'
  | 'rate_limited'
  | 'auth_failed'
  | 'context_too_long'
  | 'provider_unavailable'
  | 'outcome_unknown'
  | 'provider_error';

export type TypedProviderErrorInfo = {
  code: TypedProviderErrorCode;
  provider?: string;
  retryable?: boolean;
  retryAfterSeconds?: number;
  statusCode?: number;
};

export type LastUsage = {
  promptTokens: number | null;
  completionTokens: number | null;
  totalTokens: number | null;
};

export type ProviderModels = {
  provider: string;
  displayName?: string;
  models: string[];
  modelDisplayNames?: ReadonlyMap<string, string>;
  error: string | null;
  status?: string | null;
  quotaLocked?: boolean;
};

export type UploadPreviewType = 'text' | 'image' | 'binary';

export type UploadHistoryItem = {
  id: string;
  name: string;
  size: number;
  type: string;
  preview: string;
  previewType: UploadPreviewType;
  previewUrl: string | null;
  createdAt: string;
};
