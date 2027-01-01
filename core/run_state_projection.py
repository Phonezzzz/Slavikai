"""K-7 v1. Execution отдаёт потребителю только его снимок, без store и права resume.

Снимок относится к одному чтению. Перед зависимым действием нужно запросить новый.
Ревизии годятся только для сравнения на равенство в том же scope. Ссылка на факт
не разрешает исполнение и не заменяет проверки Gateway. Цель — приватный ввод
пользователя. Текст и сведения об ошибке недоверенного ProducerReport не выдаются.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass
from datetime import datetime
from hashlib import blake2b
from typing import Literal, get_args

from core.postconditions import PostconditionKind, postcondition_from_record
from core.run_outcome import (
    Disposition,
    RunPhase,
    TerminalReason,
    VerificationOutcome,
    run_outcome_from_state,
)
from shared.ordinary_ask import OrdinaryAskPublicationClaim
from shared.task_run import (
    RunContinuationState,
    RunOperatingState,
    RunPolicyState,
    RunPostconditionRecord,
    RunScope,
    RunState,
    RunStateCorruptError,
    RunSubmission,
    RunTransition,
    TaskRun,
    canonical_json,
)
from tools.tool_registry import ExecutionMode, ExecutionTarget

MAX_TRANSITIONS = 50


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    """Ссылка на намерение. Отсутствие наблюдения оставляет исход неизвестным."""

    operation_id: str
    tool_attempt_id: str
    result_id: str | None


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    scope: RunScope
    task_run_id: str
    attempt_id: str
    state: RunState
    version: int
    goal: str
    submission_id: str | None
    evidence: tuple[EvidenceRef, ...]
    evidence_truncated: bool
    revision: str
    goal_source: Literal["ui_reference"] | None = None
    ordinary_publication: Literal["claimed", "accepted"] | None = None


@dataclass(frozen=True, slots=True)
class ApprovalFact:
    subject_ref: str
    decision: str
    recorded_at: str


@dataclass(frozen=True, slots=True)
class ProcessStatus:
    """Ссылка в RunState доказывает регистрацию ссылки, но не состояние процесса."""

    ref: str
    status: Literal["unknown"] = "unknown"


@dataclass(frozen=True, slots=True)
class OutcomeFact:
    phase: RunPhase
    terminal_reason: TerminalReason | None
    disposition: Disposition
    verification: VerificationOutcome
    state_changing: bool


@dataclass(frozen=True, slots=True)
class InteractionProjection:
    run: RunSnapshot
    waiting_for: Literal["approval", "user_auth", "user_input"] | None
    last_approval: ApprovalFact | None
    outcome: OutcomeFact | None
    processes: tuple[ProcessStatus, ...]
    transitions: tuple[RunTransition, ...]
    next_cursor: int | None


@dataclass(frozen=True, slots=True)
class PolicyConstraints:
    mode: str
    execution_target: str
    enforce_plan_guard: bool
    has_active_plan: bool
    has_active_task: bool
    revision: str


@dataclass(frozen=True, slots=True)
class ReportedUsage:
    started_calls: int
    reported_calls: int
    unknown_calls: int
    reported_prompt_tokens: int
    reported_completion_tokens: int
    reported_total_tokens: int


@dataclass(frozen=True, slots=True)
class PauseBudget:
    """Сохранённые показатели на момент паузы. Не дают права расходовать бюджет."""

    iteration: int
    max_iterations: int
    tool_calls_used: int
    max_tool_calls: int | None
    max_model_tokens: int | None
    max_files_touched: int | None
    files_touched: int | None
    deadline_seconds: int | None
    model_usage: ReportedUsage | None


@dataclass(frozen=True, slots=True)
class PostconditionRef:
    """Сохранённый критерий без содержимого, команд и идентичности хоста."""

    kind: PostconditionKind
    criterion_ref: str
    params: tuple[tuple[str, str | int], ...]


@dataclass(frozen=True, slots=True)
class IntelligenceProjection:
    run: RunSnapshot
    policy: PolicyConstraints | None
    budget: PauseBudget | None
    postconditions: tuple[PostconditionRef, ...]
    postconditions_declared: int | None
    approvals: tuple[ApprovalFact, ...]


def _ref(run: TaskRun, domain: str, *parts: object) -> str:
    data = canonical_json(
        (
            "K-7/v1",
            domain,
            run.scope.principal_id,
            run.scope.session_id,
            run.task_run_id,
            run.attempt_id,
            parts,
        )
    )
    return blake2b(data.encode(), digest_size=16).hexdigest()


def _policy(run: TaskRun, policy: RunPolicyState | None) -> PolicyConstraints | None:
    if policy is None:
        return None
    data = policy.projection
    mode, target = data.get("mode"), data.get("execution_target")
    guard = data.get("enforce_plan_guard")
    plan, task = data.get("active_plan"), data.get("active_task")
    if (
        not isinstance(mode, str)
        or mode not in get_args(ExecutionMode)
        or not isinstance(target, str)
        or target not in get_args(ExecutionTarget)
        or type(guard) is not bool
        or (plan is not None and not isinstance(plan, dict))
        or (task is not None and not isinstance(task, dict))
    ):
        raise RunStateCorruptError("K-7: повреждена политика")
    return PolicyConstraints(
        mode, target, guard, plan is not None, task is not None, _ref(run, "policy", policy.sha256)
    )


def _condition(run: TaskRun, record: RunPostconditionRecord) -> PostconditionRef:
    # Старые записи могут содержать argv и ожидаемый текст. Даже после проверки
    # критерия отдаём лишь перечислимые параметры и ссылку на точное условие.
    check = postcondition_from_record(record.check)
    params = check.params.to_json()
    safe = []
    for key in ("expected_exit_code", "scope", "expected_active_state", "kind", "has_before"):
        value = params.get(key)
        if isinstance(value, str | int):
            safe.append((key, value))
    return PostconditionRef(check.kind, _ref(run, "criterion", record.revision), tuple(safe))


def _budget(pause: RunContinuationState) -> PauseBudget:
    usage = None
    if pause.model_usage is not None:
        usage = ReportedUsage(*pause.model_usage)
        if usage.started_calls != usage.reported_calls + usage.unknown_calls or (
            not usage.reported_calls and any(pause.model_usage[3:])
        ):
            raise RunStateCorruptError("K-7: противоречивый расход модели")
    return PauseBudget(
        pause.iteration,
        pause.max_iterations,
        pause.tool_calls_used,
        pause.max_tool_calls,
        pause.max_model_tokens,
        pause.max_files_touched,
        len(pause.touched_paths) if pause.file_effects_complete else None,
        pause.deadline_seconds,
        usage,
    )


def _project(
    run: TaskRun,
    goal: str,
    state: RunOperatingState,
    records: tuple[tuple[str, int, str], ...],
    submission: RunSubmission | OrdinaryAskPublicationClaim | None,
    evidence: tuple[EvidenceRef, ...],
    truncated: bool,
    history: tuple[RunTransition, ...],
    after: int,
    limit: int,
    *,
    goal_source: Literal["ui_reference"] | None = None,
    ordinary_publication: Literal["claimed", "accepted"] | None = None,
) -> tuple[InteractionProjection, IntelligenceProjection]:
    """Обе формы строятся из одной ревизии. Курсор не меняет ревизию Run."""
    pause = state.continuation
    if pause is not None and pause.history_only:
        pause = None
    if pause is not None and pause.goal is not None:
        goal = pause.goal
    revision = _ref(
        run,
        "snapshot",
        run.state,
        run.version,
        goal,
        records,
        [astuple(event) for event in history],
        submission.content_digest if submission else None,
        [(ref.operation_id, ref.tool_attempt_id, ref.result_id) for ref in evidence],
        truncated,
    )
    if goal_source is not None:
        revision = _ref(run, "ordinary_ask_snapshot", revision, goal_source, ordinary_publication)
    snapshot = RunSnapshot(
        RunScope(run.scope.principal_id, run.scope.session_id),
        run.task_run_id,
        run.attempt_id,
        run.state,
        run.version,
        goal,
        submission.submission_id if submission else None,
        evidence,
        truncated,
        revision,
        goal_source,
        ordinary_publication,
    )
    approvals = tuple(
        ApprovalFact(
            _ref(run, "approval", fact.subject.to_payload()),
            fact.decision,
            datetime.fromisoformat(fact.recorded_at).isoformat(),
        )
        for fact in state.approvals
    )
    outcome = None
    if state.outcome is not None:
        value = run_outcome_from_state(state.outcome)
        outcome = OutcomeFact(
            value.phase,
            value.terminal_reason,
            value.disposition,
            value.verification.outcome,
            value.state_changing,
        )

    waiting: Literal["approval", "user_auth", "user_input"] | None = None
    if run.state in (RunState.RUNNING, RunState.RECOVERY_REQUIRED) and (
        outcome is None or outcome.phase != RunPhase.TERMINAL
    ):
        if (
            pause is not None
            and not pause.claimed
            and pause.pending_subject is not None
            and state.approvals
            and state.approvals[-1].subject == pause.pending_subject
            and state.approvals[-1].decision == "pending"
        ):
            if pause.pending_subject.kind == "user_auth":
                waiting = "user_auth"
            elif pause.pending_subject.kind == "approval":
                waiting = "approval"
        elif outcome is not None and outcome.phase == RunPhase.WAITING_USER_INPUT:
            waiting = "user_input"

    transitions = history[after + 1 : after + 1 + limit]
    next_cursor = (
        transitions[-1].version if transitions and transitions[-1].version < run.version else None
    )
    interaction = InteractionProjection(
        snapshot,
        waiting,
        approvals[-1] if approvals else None,
        outcome,
        tuple(ProcessStatus(_ref(run, "process", p.to_payload())) for p in state.processes),
        transitions,
        next_cursor,
    )
    intelligence = IntelligenceProjection(
        snapshot,
        _policy(run, state.policy),
        _budget(pause) if pause else None,
        tuple(_condition(run, record) for record in state.postconditions),
        pause.postconditions_declared if pause else None,
        approvals,
    )
    return interaction, intelligence
