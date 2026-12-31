from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class RunState(StrEnum):
    ADMITTED = "admitted"
    RUNNING = "running"
    RESULT_SUBMITTED = "result_submitted"
    ACCEPTED = "accepted"
    COMPLETED = "completed"
    RECOVERY_REQUIRED = "recovery_required"
    ABORTED = "aborted"


class TransitionAuthority(StrEnum):
    RUNTIME = "runtime"
    ACCEPTANCE = "acceptance"
    RECOVERY = "recovery"
    USER = "user"


@dataclass(frozen=True)
class RunScope:
    principal_id: str
    session_id: str

    def __post_init__(self) -> None:
        for value in (self.principal_id, self.session_id):
            if not value or value != value.strip():
                raise ValueError("Scope identities must be non-empty and normalized")


@dataclass(frozen=True)
class TaskRun:
    task_id: str
    task_revision: int
    task_run_id: str
    attempt_id: str
    scope: RunScope
    state: RunState
    version: int
    created_at: str
    terminal_at: str | None


@dataclass(frozen=True)
class RunTransition:
    version: int
    prior_state: RunState | None
    state: RunState
    authority: TransitionAuthority
    reason_code: str
    occurred_at: str
    submission_id: str | None = None


class ProducerKind(StrEnum):
    MODEL = "model"
    NATIVE_LOOP = "native_loop"
    AUTO = "auto"
    # Исторический вид: новые submission его не создают (E01-T08 удалил
    # MWV-путь); оставлен, чтобы чтение старых stored submissions не падало.
    MWV = "mwv"
    DESKTOP = "desktop"
    LOCAL = "local"


@dataclass(frozen=True)
class ProducerReport:
    """Untrusted producer text, not canonical tool evidence or acceptance."""

    kind: ProducerKind
    text: str
    failure_code: str | None = None
    failure_message: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ProducerKind) or not isinstance(self.text, str):
            raise ValueError("Typed producer report required")
        if (self.failure_code is None) != (self.failure_message is None):
            raise ValueError("Incomplete response failure")
        if self.failure_code is not None and (
            not isinstance(self.failure_code, str) or not isinstance(self.failure_message, str)
        ):
            raise ValueError("Invalid response failure")


@dataclass(frozen=True)
class RunSubmission:
    submission_id: str
    task_id: str
    task_revision: int
    task_run_id: str
    attempt_id: str
    scope: RunScope
    version: int
    created_at: str
    report: ProducerReport
    content_digest: str


RUN_STATE_SCHEMA_VERSION = 1
MAX_RUN_STATE_PAYLOAD_BYTES = 64 * 1024
MAX_RUN_STATE_REFS = 256
# Continuation payload version. v1 kept references only, so a restarted process
# could not rebuild the pending operation; v2 records the operation itself and
# the approval it waits on. A v1 record is refused, not read as "nothing to do".
CONTINUATION_SCHEMA_VERSION = 2
# The exact approval subject ({"name","args"}) the gateway compares at
# ``call_approved_once``. Bounded: a bigger subject cannot be replayed, so it is
# withheld and recovery refuses instead of dispatching a guessed one.
MAX_PENDING_SUBJECT_BYTES = 8192

RUN_STATE_KINDS = (
    "policy",
    "continuation",
    "postconditions",
    "approvals",
    "processes",
    "outcome",
    "task_state",
)


class RunStateKind(StrEnum):
    """Durable operating-state records of one run (E05-T04)."""

    POLICY = "policy"
    CONTINUATION = "continuation"
    POSTCONDITIONS = "postconditions"
    APPROVALS = "approvals"
    PROCESSES = "processes"
    OUTCOME = "outcome"
    TASK_STATE = "task_state"


class RunStateCorruptError(ValueError):
    """Fail-closed refusal: a stored operating-state record is invalid.

    Raised instead of returning a partially filled state: a corrupted,
    unknown-version or hash-mismatching record must not degrade into an
    empty record that could be read as "nothing was recorded".
    """


def canonical_json(payload: object) -> str:
    """Deterministic JSON used for digests and policy hashing."""

    import json

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_hex(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_text(value: object, where: str, *, limit: int = 256) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise RunStateCorruptError(f"{where}: ожидалась непустая нормализованная строка")
    if len(value) > limit:
        raise RunStateCorruptError(f"{where}: строка длиннее {limit} символов")
    return value


def _record_digest(value: object, where: str) -> str:
    text = _record_text(value, where, limit=64)
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise RunStateCorruptError(f"{where}: ожидался 64-hex digest")
    return text


def _record_ids(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise RunStateCorruptError(f"{where}: ожидался список идентификаторов")
    if len(value) > MAX_RUN_STATE_REFS:
        raise RunStateCorruptError(f"{where}: больше {MAX_RUN_STATE_REFS} ссылок")
    return tuple(_record_text(item, where, limit=128) for item in value)


def _record_mapping(value: object, where: str, keys: set[str]) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        raise RunStateCorruptError(f"{where}: ожидались ключи {sorted(keys)}")
    return dict(value)


def _record_bounded(payload: dict[str, object]) -> None:
    if len(canonical_json(payload).encode("utf-8")) > MAX_RUN_STATE_PAYLOAD_BYTES:
        raise RunStateCorruptError(f"запись RunState больше {MAX_RUN_STATE_PAYLOAD_BYTES} байт")


def _parse_record_time(value: str, label: str) -> None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RunStateCorruptError(f"{label}: ожидался ISO timestamp") from exc
    if parsed.tzinfo is None:
        raise RunStateCorruptError(f"{label}: timestamp без timezone")


@dataclass(frozen=True)
class PendingSubject:
    """Exact binding of a pending step or approval to its durable subject."""

    kind: str
    subject_id: str
    digest: str

    def __post_init__(self) -> None:
        _record_text(self.kind, "pending_subject.kind", limit=64)
        _record_text(self.subject_id, "pending_subject.subject_id")
        _record_digest(self.digest, "pending_subject.digest")

    def to_payload(self) -> dict[str, object]:
        return {"kind": self.kind, "subject_id": self.subject_id, "digest": self.digest}

    @classmethod
    def from_payload(cls, payload: object) -> PendingSubject:
        data = _record_mapping(payload, "pending_subject", {"kind", "subject_id", "digest"})
        return cls(
            kind=_record_text(data["kind"], "pending_subject.kind", limit=64),
            subject_id=_record_text(data["subject_id"], "pending_subject.subject_id"),
            digest=_record_digest(data["digest"], "pending_subject.digest"),
        )


@dataclass(frozen=True)
class RunPolicyState:
    """Saved policy hash together with the projection it was computed over."""

    projection: dict[str, object]
    sha256: str

    def __post_init__(self) -> None:
        _record_digest(self.sha256, "policy.sha256")
        _record_bounded(self.to_payload())
        if sha256_hex(canonical_json(self.projection)) != self.sha256:
            raise RunStateCorruptError(
                "policy.sha256 не совпадает с сохранённой проекцией политики"
            )

    def to_payload(self) -> dict[str, object]:
        return {"projection": self.projection, "sha256": self.sha256}

    @classmethod
    def from_payload(cls, payload: object) -> RunPolicyState:
        data = _record_mapping(payload, "policy", {"projection", "sha256"})
        projection = data["projection"]
        if not isinstance(projection, dict):
            raise RunStateCorruptError("policy.projection: ожидался объект")
        return cls(
            projection=dict(projection),
            sha256=_record_digest(data["sha256"], "policy.sha256"),
        )


@dataclass(frozen=True)
class PausedCallFacts:
    """The pending operation and the approval it waits on, made durable.

    ``request_json`` is the exact subject the gateway re-checks when the call is
    dispatched after a restart. ``None`` means the subject was withheld — the
    arguments looked sensitive, or they exceeded the bound — and recovery must
    refuse rather than dispatch a different subject.
    """

    call_id: str
    tool: str
    request_json: str | None
    request_sha256: str
    required_categories: tuple[str, ...]
    session_id: str | None
    category: str | None
    user_auth_attempt_id: str | None
    prompt_what: str = ""
    prompt_why: str = ""
    prompt_risk: str = ""

    def __post_init__(self) -> None:
        _record_text(self.call_id, "paused_call.call_id")
        _record_text(self.tool, "paused_call.tool")
        _record_digest(self.request_sha256, "paused_call.request_sha256")
        if not isinstance(self.required_categories, tuple):
            raise RunStateCorruptError("paused_call.required_categories: ожидался tuple")
        if len(self.required_categories) > MAX_RUN_STATE_REFS:
            raise RunStateCorruptError("paused_call.required_categories: слишком много")
        for category in self.required_categories:
            _record_text(category, "paused_call.required_categories", limit=64)
        for optional_text in (self.session_id, self.category, self.user_auth_attempt_id):
            if optional_text is not None:
                _record_text(optional_text, "paused_call", limit=256)
        for prompt_text in (self.prompt_what, self.prompt_why, self.prompt_risk):
            if not isinstance(prompt_text, str) or len(prompt_text) > 4096:
                raise RunStateCorruptError("paused_call.prompt: ожидалась строка до 4096")
        if self.request_json is not None:
            if not isinstance(self.request_json, str) or not self.request_json:
                raise RunStateCorruptError("paused_call.request_json: ожидалась строка")
            if len(self.request_json.encode("utf-8")) > MAX_PENDING_SUBJECT_BYTES:
                raise RunStateCorruptError("paused_call.request_json: subject больше предела")
            if sha256_hex(self.request_json) != self.request_sha256:
                raise RunStateCorruptError(
                    "paused_call.request_sha256 не совпадает с сохранённым subject"
                )
        _record_bounded(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "call_id": self.call_id,
            "tool": self.tool,
            "request_json": self.request_json,
            "request_sha256": self.request_sha256,
            "required_categories": list(self.required_categories),
            "session_id": self.session_id,
            "category": self.category,
            "user_auth_attempt_id": self.user_auth_attempt_id,
            "prompt_what": self.prompt_what,
            "prompt_why": self.prompt_why,
            "prompt_risk": self.prompt_risk,
        }

    @classmethod
    def from_payload(cls, payload: object) -> PausedCallFacts:
        data = _record_mapping(
            payload,
            "paused_call",
            {
                "call_id",
                "tool",
                "request_json",
                "request_sha256",
                "required_categories",
                "session_id",
                "category",
                "user_auth_attempt_id",
                "prompt_what",
                "prompt_why",
                "prompt_risk",
            },
        )
        request_json = data["request_json"]
        if request_json is not None and not isinstance(request_json, str):
            raise RunStateCorruptError("paused_call.request_json: ожидалась строка или null")
        categories = data["required_categories"]
        if not isinstance(categories, list):
            raise RunStateCorruptError("paused_call.required_categories: ожидался список")
        prompt: dict[str, str] = {}
        for prompt_key in ("prompt_what", "prompt_why", "prompt_risk"):
            prompt_value = data[prompt_key]
            if not isinstance(prompt_value, str):
                raise RunStateCorruptError(f"paused_call.{prompt_key}: ожидалась строка")
            prompt[prompt_key] = prompt_value
        optional: dict[str, str | None] = {}
        for key in ("session_id", "category", "user_auth_attempt_id"):
            value: object = data[key]
            if value is not None and not isinstance(value, str):
                raise RunStateCorruptError(f"paused_call.{key}: ожидалась строка или null")
            optional[key] = value
        return cls(
            call_id=_record_text(data["call_id"], "paused_call.call_id"),
            tool=_record_text(data["tool"], "paused_call.tool"),
            request_json=request_json,
            request_sha256=_record_digest(data["request_sha256"], "paused_call.request_sha256"),
            required_categories=tuple(
                _record_text(item, "paused_call.required_categories", limit=64)
                for item in categories
            ),
            session_id=optional["session_id"],
            category=optional["category"],
            user_auth_attempt_id=optional["user_auth_attempt_id"],
            prompt_what=prompt["prompt_what"],
            prompt_why=prompt["prompt_why"],
            prompt_risk=prompt["prompt_risk"],
        )


@dataclass(frozen=True)
class RunContinuationState:
    """Versioned continuation record: the pending operation and its approval.

    v2 carries what a restarted process needs in order to continue a paused run
    without the process that paused it: the goal, the pending call with its exact
    approval subject, the loop position, and the frame facts the run started
    with. Model message history and executed-call payloads stay out of the
    record: the resumed loop rebuilds its history from the goal and the pending
    call, and reports only what it can prove.
    """

    schema_version: int
    pending_subject: PendingSubject | None
    operation_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]
    next_step: int
    goal: str | None = None
    run_id: str | None = None
    runtime_root: str | None = None
    started_at: str | None = None
    iteration: int = 1
    max_iterations: int = 8
    max_tool_calls: int | None = None
    max_model_tokens: int | None = None
    model_usage: tuple[int, int, int, int, int, int] | None = None
    prior_effects: bool = False
    verifier_criterion_sha256: str | None = None
    repo_verification_required: bool = False
    verifier_criterion_rejected: bool = False
    # Tool calls the run already executed before it paused: the resumed loop
    # continues the same budget instead of starting a fresh one.
    tool_calls_used: int = 0
    # A resume claims the pause before it dispatches: the claiming process writes
    # a record with no pending call, so a crash after dispatch cannot make the
    # same operation run a second time.
    claimed: bool = False
    # Calls the model had already emitted after the paused one. They cannot be
    # replayed faithfully, so recovery refuses a pause that has any.
    pending_calls_remaining: int = 0
    # File budget as it stood at the pause: the limit, the paths already touched
    # and whether that set is complete.
    max_files_touched: int | None = None
    touched_paths: tuple[str, ...] = ()
    file_effects_complete: bool = True
    # The run's wall-clock runtime budget, so a restart keeps the original
    # deadline instead of granting a fresh one.
    deadline_seconds: int | None = None
    # How many postconditions the run had bound: fewer records than this means
    # the bar was not written, and the pause cannot be re-verified honestly.
    postconditions_declared: int = 0
    # What the calls executed before the pause did: a read-only prefix keeps the
    # run informational, a state-changing one must still be verified, and a
    # failed one fails the run closed even when the resumed suffix succeeds.
    prior_state_changing: bool = False
    prior_tool_failure: bool = False
    paused_call: PausedCallFacts | None = None
    # A record from the version that kept references only. It is read as history
    # (policy, outcome, the run's own past) and never replayed as a pause.
    history_only: bool = False

    def __post_init__(self) -> None:
        if self.schema_version == 1:
            if not self.history_only:  # pragma: no cover - defensive
                raise RunStateCorruptError("continuation: v1 читается только как история")
        elif self.schema_version != CONTINUATION_SCHEMA_VERSION:
            raise RunStateCorruptError("continuation.schema_version: неизвестная версия")
        if type(self.next_step) is not int or self.next_step < 0:
            raise RunStateCorruptError("continuation.next_step: ожидалось целое >= 0")
        if type(self.iteration) is not int or self.iteration < 1:
            raise RunStateCorruptError("continuation.iteration: ожидалось целое >= 1")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise RunStateCorruptError("continuation.max_iterations: ожидалось целое >= 1")
        for budget in (self.max_tool_calls, self.max_model_tokens):
            if budget is not None and (type(budget) is not int or budget < 1):
                raise RunStateCorruptError("continuation: предел бюджета должен быть целым >= 1")
        if self.model_usage is not None:
            if len(self.model_usage) != 6 or any(
                type(item) is not int or item < 0 for item in self.model_usage
            ):
                raise RunStateCorruptError("continuation.model_usage: ожидались 6 неотрицательных")
            if self.model_usage[5] < self.model_usage[3] + self.model_usage[4]:
                raise RunStateCorruptError("continuation.model_usage: total < prompt+completion")
        if type(self.prior_effects) is not bool:
            raise RunStateCorruptError("continuation.prior_effects: ожидалось bool")
        if type(self.tool_calls_used) is not int or self.tool_calls_used < 0:
            raise RunStateCorruptError("continuation.tool_calls_used: ожидалось целое >= 0")
        if type(self.claimed) is not bool:
            raise RunStateCorruptError("continuation.claimed: ожидалось bool")
        for count in (
            self.pending_calls_remaining,
            self.postconditions_declared,
            self.max_files_touched if self.max_files_touched is not None else 0,
        ):
            if type(count) is not int or count < 0:
                raise RunStateCorruptError("continuation: счётчик должен быть целым >= 0")
        if type(self.file_effects_complete) is not bool:
            raise RunStateCorruptError("continuation.file_effects_complete: ожидалось bool")
        if self.deadline_seconds is not None and (
            type(self.deadline_seconds) is not int or self.deadline_seconds < 1
        ):
            raise RunStateCorruptError("continuation.deadline_seconds: ожидалось целое >= 1")
        for flag in (self.prior_state_changing, self.prior_tool_failure):
            if type(flag) is not bool:
                raise RunStateCorruptError("continuation: ожидался bool")
        if len(self.touched_paths) > MAX_RUN_STATE_REFS:
            raise RunStateCorruptError("continuation.touched_paths: слишком много путей")
        for touched in self.touched_paths:
            _record_text(touched, "continuation.touched_paths", limit=4096)
        for text in (self.goal, self.run_id, self.runtime_root, self.started_at):
            if text is not None:
                _record_text(text, "continuation", limit=16384)
        if self.verifier_criterion_sha256 is not None:
            _record_digest(self.verifier_criterion_sha256, "continuation.verifier_criterion_sha256")
        if len(self.operation_ids) > MAX_RUN_STATE_REFS:
            raise RunStateCorruptError("continuation.operation_ids: слишком много ссылок")
        if len(self.observation_ids) > MAX_RUN_STATE_REFS:
            raise RunStateCorruptError("continuation.observation_ids: слишком много ссылок")
        _record_bounded(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "pending_subject": (
                self.pending_subject.to_payload() if self.pending_subject is not None else None
            ),
            "operation_ids": list(self.operation_ids),
            "observation_ids": list(self.observation_ids),
            "next_step": self.next_step,
            "goal": self.goal,
            "run_id": self.run_id,
            "runtime_root": self.runtime_root,
            "started_at": self.started_at,
            "iteration": self.iteration,
            "max_iterations": self.max_iterations,
            "max_tool_calls": self.max_tool_calls,
            "max_model_tokens": self.max_model_tokens,
            "model_usage": list(self.model_usage) if self.model_usage is not None else None,
            "prior_effects": self.prior_effects,
            "verifier_criterion_sha256": self.verifier_criterion_sha256,
            "repo_verification_required": self.repo_verification_required,
            "verifier_criterion_rejected": self.verifier_criterion_rejected,
            "tool_calls_used": self.tool_calls_used,
            "claimed": self.claimed,
            "pending_calls_remaining": self.pending_calls_remaining,
            "max_files_touched": self.max_files_touched,
            "touched_paths": list(self.touched_paths),
            "file_effects_complete": self.file_effects_complete,
            "deadline_seconds": self.deadline_seconds,
            "postconditions_declared": self.postconditions_declared,
            "prior_state_changing": self.prior_state_changing,
            "prior_tool_failure": self.prior_tool_failure,
            "paused_call": self.paused_call.to_payload() if self.paused_call is not None else None,
        }

    @classmethod
    def from_payload(cls, payload: object) -> RunContinuationState:
        if isinstance(payload, dict) and payload.get("schema_version") == 1:
            # v1 kept references only. It stays readable as history — the policy
            # and outcome of a terminal run must not become unreadable — but it
            # holds no pending operation, so it is never replayed as a pause.
            v1 = _record_mapping(
                payload,
                "continuation",
                {
                    "schema_version",
                    "pending_subject",
                    "operation_ids",
                    "observation_ids",
                    "next_step",
                },
            )
            return cls(
                schema_version=1,
                pending_subject=None,
                operation_ids=_record_ids(v1["operation_ids"], "continuation.operation_ids"),
                observation_ids=_record_ids(v1["observation_ids"], "continuation.observation_ids"),
                next_step=v1["next_step"] if type(v1["next_step"]) is int else -1,
                history_only=True,
            )
        if not isinstance(payload, dict) or payload.get("schema_version") != (
            CONTINUATION_SCHEMA_VERSION
        ):
            raise RunStateCorruptError(
                "continuation: неизвестная версия записи — читать её нельзя (fail-closed)"
            )
        data = _record_mapping(
            payload,
            "continuation",
            {
                "schema_version",
                "pending_subject",
                "operation_ids",
                "observation_ids",
                "next_step",
                "goal",
                "run_id",
                "runtime_root",
                "started_at",
                "iteration",
                "max_iterations",
                "max_tool_calls",
                "max_model_tokens",
                "model_usage",
                "prior_effects",
                "verifier_criterion_sha256",
                "repo_verification_required",
                "verifier_criterion_rejected",
                "tool_calls_used",
                "claimed",
                "pending_calls_remaining",
                "max_files_touched",
                "touched_paths",
                "file_effects_complete",
                "deadline_seconds",
                "postconditions_declared",
                "prior_state_changing",
                "prior_tool_failure",
                "paused_call",
            },
        )
        pending = data["pending_subject"]
        paused_call = data["paused_call"]
        raw_usage = data["model_usage"]
        usage: tuple[int, int, int, int, int, int] | None = None
        if raw_usage is not None:
            if not isinstance(raw_usage, list) or not all(type(item) is int for item in raw_usage):
                raise RunStateCorruptError("continuation.model_usage: ожидался список целых")
            items = tuple(int(item) for item in raw_usage)
            if len(items) != 6:
                raise RunStateCorruptError("continuation.model_usage: ожидалось 6 значений")
            usage = (items[0], items[1], items[2], items[3], items[4], items[5])
            # Compatibility for records written before #475. Before
            # parse_reported_usage rejected inconsistent raw usage, a
            # provider-reported total could be lower than prompt+completion.
            # Type, length and non-negative checks stay strict; for a
            # non-negative historical tuple raise total to the conservative
            # lower bound prompt+completion (never lower any counter). New
            # RunContinuationState instances still reject the inconsistent
            # tuple in __post_init__; the strict LLMUsage invariant is kept.
            if all(item >= 0 for item in usage) and usage[5] < usage[3] + usage[4]:
                usage = (usage[0], usage[1], usage[2], usage[3], usage[4], usage[3] + usage[4])
        texts: dict[str, str | None] = {}
        for key in ("goal", "run_id", "runtime_root", "started_at"):
            text_value = data[key]
            if text_value is not None and not isinstance(text_value, str):
                raise RunStateCorruptError(f"continuation.{key}: ожидалась строка или null")
            texts[key] = text_value
        raw_criterion = data["verifier_criterion_sha256"]
        if raw_criterion is not None and not isinstance(raw_criterion, str):
            raise RunStateCorruptError("continuation.verifier_criterion_sha256: ожидалась строка")
        flags: dict[str, bool] = {}
        for key in (
            "prior_effects",
            "repo_verification_required",
            "verifier_criterion_rejected",
            # These three decide whether a pause may continue: a damaged value is
            # a refusal, never a quiet default in either direction.
            "claimed",
            "file_effects_complete",
            "prior_state_changing",
            "prior_tool_failure",
        ):
            flag = data[key]
            if type(flag) is not bool:
                raise RunStateCorruptError(f"continuation.{key}: ожидалось bool")
            flags[key] = flag
        budgets: dict[str, int | None] = {}
        for key in ("max_tool_calls", "max_model_tokens"):
            limit_value = data[key]
            if limit_value is None:
                budgets[key] = None
            elif type(limit_value) is int:
                budgets[key] = int(limit_value)
            else:
                raise RunStateCorruptError(f"continuation.{key}: ожидалось целое или null")
        return cls(
            schema_version=CONTINUATION_SCHEMA_VERSION,
            pending_subject=None if pending is None else PendingSubject.from_payload(pending),
            operation_ids=_record_ids(data["operation_ids"], "continuation.operation_ids"),
            observation_ids=_record_ids(data["observation_ids"], "continuation.observation_ids"),
            next_step=data["next_step"] if type(data["next_step"]) is int else -1,
            goal=texts["goal"],
            run_id=texts["run_id"],
            runtime_root=texts["runtime_root"],
            started_at=texts["started_at"],
            iteration=data["iteration"] if type(data["iteration"]) is int else 0,
            max_iterations=data["max_iterations"] if type(data["max_iterations"]) is int else 0,
            max_tool_calls=budgets["max_tool_calls"],
            max_model_tokens=budgets["max_model_tokens"],
            model_usage=usage,
            prior_effects=flags["prior_effects"],
            verifier_criterion_sha256=raw_criterion,
            repo_verification_required=flags["repo_verification_required"],
            verifier_criterion_rejected=flags["verifier_criterion_rejected"],
            tool_calls_used=data["tool_calls_used"] if type(data["tool_calls_used"]) is int else -1,
            claimed=flags["claimed"],
            pending_calls_remaining=data["pending_calls_remaining"]
            if type(data["pending_calls_remaining"]) is int
            else -1,
            max_files_touched=data["max_files_touched"]
            if type(data["max_files_touched"]) is int
            else None,
            touched_paths=_record_ids(data["touched_paths"], "continuation.touched_paths"),
            file_effects_complete=flags["file_effects_complete"],
            deadline_seconds=data["deadline_seconds"]
            if type(data["deadline_seconds"]) is int
            else None,
            postconditions_declared=data["postconditions_declared"]
            if type(data["postconditions_declared"]) is int
            else -1,
            prior_state_changing=flags["prior_state_changing"],
            prior_tool_failure=flags["prior_tool_failure"],
            paused_call=None if paused_call is None else PausedCallFacts.from_payload(paused_call),
        )


@dataclass(frozen=True)
class RunPostconditionRecord:
    """One declared postcondition, stored so it can be read and resolved later.

    The whole criterion (kind + params) is kept, not just its name: a reference
    that cannot be resolved back to what was checked would force the recovery
    slice to invent the criterion again. ``revision`` is the hash of the stored
    criterion, so the record verifies itself.
    """

    check: dict[str, object]
    revision: str

    def __post_init__(self) -> None:
        if not isinstance(self.check, dict) or not {"kind", "params"} <= set(self.check):
            raise RunStateCorruptError("postcondition.check: ожидались kind и params")
        _record_text(self.check["kind"], "postcondition.check.kind", limit=64)
        if not isinstance(self.check["params"], dict):
            raise RunStateCorruptError("postcondition.check.params: ожидался объект")
        _record_digest(self.revision, "postcondition.revision")
        if (
            sha256_hex(canonical_json({"kind": self.check["kind"], "params": self.check["params"]}))
            != self.revision
        ):
            raise RunStateCorruptError(
                "postcondition.revision не совпадает с сохранённым критерием"
            )

    def to_payload(self) -> dict[str, object]:
        return {"check": self.check, "revision": self.revision}

    @classmethod
    def from_payload(cls, payload: object) -> RunPostconditionRecord:
        data = _record_mapping(payload, "postcondition", {"check", "revision"})
        check = data["check"]
        if not isinstance(check, dict):
            raise RunStateCorruptError("postcondition.check: ожидался объект")
        return cls(
            check=dict(check),
            revision=_record_digest(data["revision"], "postcondition.revision"),
        )


@dataclass(frozen=True)
class RunApprovalState:
    """Approval fact with its exact subject binding (full recovery — E05-T06)."""

    subject: PendingSubject
    decision: str
    recorded_at: str

    DECISIONS = ("pending", "approved", "rejected")

    def __post_init__(self) -> None:
        if self.decision not in self.DECISIONS:
            raise RunStateCorruptError(f"approval.decision: ожидалось одно из {self.DECISIONS}")
        _record_text(self.recorded_at, "approval.recorded_at", limit=64)

    def to_payload(self) -> dict[str, object]:
        return {
            "subject": self.subject.to_payload(),
            "decision": self.decision,
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_payload(cls, payload: object) -> RunApprovalState:
        data = _record_mapping(payload, "approval", {"subject", "decision", "recorded_at"})
        return cls(
            subject=PendingSubject.from_payload(data["subject"]),
            decision=_record_text(data["decision"], "approval.decision", limit=16),
            recorded_at=_record_text(data["recorded_at"], "approval.recorded_at", limit=64),
        )


@dataclass(frozen=True)
class ApprovalGrant:
    """A single-use, expiring grant for one exact paused operation.

    The row is owned by the canonical approval store, not by the process that
    showed the decision: it survives a restart and is the only authority a
    resume may consume. ``continuation_version`` binds the grant to the pause
    revision the user was asked about; ``policy_sha256`` and the required
    categories bind the permission scope.
    """

    grant_id: str
    task_run_id: str
    attempt_id: str
    call_id: str
    tool: str
    subject_digest: str
    request_sha256: str
    continuation_version: int
    policy_sha256: str
    required_categories: tuple[str, ...]
    issued_at: str
    expires_at: str
    consumed_at: str | None = None
    revoked_at: str | None = None

    def __post_init__(self) -> None:
        for value, label in (
            (self.grant_id, "approval_grant.grant_id"),
            (self.task_run_id, "approval_grant.task_run_id"),
            (self.attempt_id, "approval_grant.attempt_id"),
            (self.call_id, "approval_grant.call_id"),
            (self.tool, "approval_grant.tool"),
        ):
            _record_text(value, label)
        _record_digest(self.subject_digest, "approval_grant.subject_digest")
        _record_digest(self.request_sha256, "approval_grant.request_sha256")
        _record_digest(self.policy_sha256, "approval_grant.policy_sha256")
        if type(self.continuation_version) is not int or self.continuation_version < 1:
            raise RunStateCorruptError("approval_grant.continuation_version: ожидалось целое >= 1")
        if not isinstance(self.required_categories, tuple):
            raise RunStateCorruptError("approval_grant.required_categories: ожидался tuple")
        for category in self.required_categories:
            _record_text(category, "approval_grant.required_categories", limit=64)
        for value, label in (
            (self.issued_at, "approval_grant.issued_at"),
            (self.expires_at, "approval_grant.expires_at"),
        ):
            _record_text(value, label, limit=64)
            _parse_record_time(value, label)
        for optional_value, optional_label in (
            (self.consumed_at, "approval_grant.consumed_at"),
            (self.revoked_at, "approval_grant.revoked_at"),
        ):
            if optional_value is not None:
                _record_text(optional_value, optional_label, limit=64)
                _parse_record_time(optional_value, optional_label)
        if self.consumed_at is not None and self.revoked_at is not None:
            raise RunStateCorruptError("approval_grant: consumption и revocation взаимоисключимы")


@dataclass(frozen=True)
class ApprovalGrantExpectation:
    """The exact pause facts a consume must match.

    Built from the pause record just proved, never from the grant itself: an
    equality check between two copies of one row proves nothing.
    """

    continuation_version: int
    attempt_id: str
    call_id: str
    tool: str
    subject_digest: str
    request_sha256: str
    policy_sha256: str
    required_categories: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.continuation_version) is not int or self.continuation_version < 1:
            raise ValueError("approval expectation version must be positive")
        for value in (self.attempt_id, self.call_id, self.tool):
            if not isinstance(value, str) or not value:
                raise ValueError("approval expectation identity must be text")
        for value in (self.subject_digest, self.request_sha256, self.policy_sha256):
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError("approval expectation digest must be sha256")
        if not isinstance(self.required_categories, tuple):
            raise ValueError("approval expectation categories must be a tuple")


APPROVAL_GRANT_TTL_SECONDS = 15 * 60


@dataclass(frozen=True)
class RunProcessRef:
    """Reference to a process owned elsewhere; the registry itself is E04-T05.

    ``handle_id`` and ``generation`` bind the reference to one broker-side
    handle incarnation (E03-T11 §5.2). They are optional so records written
    before the restart reconciliation slice stay readable; a reference without
    the binding cannot be reconciled after a restart and blocks resume.
    """

    process_id: str
    owner: str
    started_at: str
    handle_id: str | None = None
    generation: int | None = None

    def __post_init__(self) -> None:
        _record_text(self.process_id, "process.process_id")
        _record_text(self.owner, "process.owner", limit=64)
        _record_text(self.started_at, "process.started_at", limit=64)
        if (self.handle_id is None) != (self.generation is None):
            raise RunStateCorruptError("process: handle_id и generation задаются вместе")
        if self.handle_id is not None:
            _record_text(self.handle_id, "process.handle_id", limit=128)
        if self.generation is not None and (
            type(self.generation) is not int or self.generation < 1
        ):
            raise RunStateCorruptError("process.generation: ожидалось положительное целое")

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "process_id": self.process_id,
            "owner": self.owner,
            "started_at": self.started_at,
        }
        if self.handle_id is not None and self.generation is not None:
            payload["handle_id"] = self.handle_id
            payload["generation"] = self.generation
        return payload

    @classmethod
    def from_payload(cls, payload: object) -> RunProcessRef:
        if not isinstance(payload, dict):
            raise RunStateCorruptError("process: ожидался объект записи")
        keys = set(payload)
        base = {"process_id", "owner", "started_at"}
        bound = base | {"handle_id", "generation"}
        if keys != base and keys != bound:
            raise RunStateCorruptError(
                f"process: ожидались ключи {sorted(base)} или {sorted(bound)}"
            )
        handle_id = payload.get("handle_id")
        generation = payload.get("generation")
        if handle_id is not None and not isinstance(handle_id, str):
            raise RunStateCorruptError("process.handle_id: ожидалась строка")
        if generation is not None and (type(generation) is not int or generation < 1):
            raise RunStateCorruptError("process.generation: ожидалось положительное целое")
        return cls(
            process_id=_record_text(payload["process_id"], "process.process_id"),
            owner=_record_text(payload["owner"], "process.owner", limit=64),
            started_at=_record_text(payload["started_at"], "process.started_at", limit=64),
            handle_id=(
                None
                if handle_id is None
                else _record_text(handle_id, "process.handle_id", limit=128)
            ),
            generation=generation,
        )


@dataclass(frozen=True)
class RunOutcomeState:
    """Structured outcome facts of a finished run (D1: no derived label).

    ``ui_label`` is not part of the record: it is a projection of these facts
    computed by the reading side (``core.run_outcome``). ``UNVERIFIED`` therefore
    cannot be stored as a state and ``BLOCKED`` is never substituted for it.
    """

    phase: str
    terminal_reason: str | None
    disposition: str
    verification_outcome: str
    verification_source: str
    state_changing: bool
    accepted_by: str | None

    PHASES = ("running", "blocked", "waiting_user_input", "waiting_approval", "terminal")
    TERMINAL_REASONS = ("completed", "failed", "cancelled", "aborted")
    DISPOSITIONS = ("full", "accepted_partial", "none")
    VERIFICATIONS = ("passed", "failed", "unknown", "not_applicable")

    def __post_init__(self) -> None:
        if self.phase not in self.PHASES:
            raise RunStateCorruptError(f"outcome.phase: ожидалось одно из {self.PHASES}")
        if self.terminal_reason is not None and self.terminal_reason not in self.TERMINAL_REASONS:
            raise RunStateCorruptError("outcome.terminal_reason: неизвестная причина")
        if (self.phase == "terminal") != (self.terminal_reason is not None):
            raise RunStateCorruptError("outcome: terminal-фаза и terminal_reason обязаны совпадать")
        if self.disposition not in self.DISPOSITIONS:
            raise RunStateCorruptError("outcome.disposition: неизвестное значение")
        if self.verification_outcome not in self.VERIFICATIONS:
            raise RunStateCorruptError("outcome.verification: неизвестный результат")
        if type(self.state_changing) is not bool:
            raise RunStateCorruptError("outcome.state_changing: ожидался bool")
        if self.accepted_by is not None:
            _record_text(self.accepted_by, "outcome.accepted_by")

    def to_payload(self) -> dict[str, object]:
        return {
            "phase": self.phase,
            "terminal_reason": self.terminal_reason,
            "disposition": self.disposition,
            "verification": {
                "outcome": self.verification_outcome,
                "source": self.verification_source,
            },
            "state_changing": self.state_changing,
            "accepted_by": self.accepted_by,
        }

    @classmethod
    def from_payload(cls, payload: object) -> RunOutcomeState:
        data = _record_mapping(
            payload,
            "outcome",
            {
                "phase",
                "terminal_reason",
                "disposition",
                "verification",
                "state_changing",
                "accepted_by",
            },
        )
        verification = _record_mapping(
            data["verification"], "outcome.verification", {"outcome", "source"}
        )
        source = verification["source"]
        if not isinstance(source, str):
            raise RunStateCorruptError("outcome.verification.source: ожидалась строка")
        accepted_by = data["accepted_by"]
        if accepted_by is not None and not isinstance(accepted_by, str):
            raise RunStateCorruptError("outcome.accepted_by: ожидалась строка или null")
        return cls(
            phase=_record_text(data["phase"], "outcome.phase", limit=32),
            terminal_reason=(
                None
                if data["terminal_reason"] is None
                else _record_text(data["terminal_reason"], "outcome.terminal_reason", limit=16)
            ),
            disposition=_record_text(data["disposition"], "outcome.disposition", limit=32),
            verification_outcome=_record_text(
                verification["outcome"], "outcome.verification.outcome", limit=32
            ),
            verification_source=source,
            state_changing=data["state_changing"],  # type: ignore[arg-type]
            accepted_by=accepted_by,
        )


TASK_STATE_SCHEMA_VERSION = 2
MAX_TASK_STATE_GOAL_CHARS = 2048
MAX_TASK_STATE_ITEM_CHARS = 512
MAX_TASK_STATE_STAGES = 64


class TaskStageStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (TaskStageStatus.COMPLETED, TaskStageStatus.CANCELLED)


class TaskGoalSource(StrEnum):
    """What kind of revision the projected short goal describes.

    ``TASK_REVISION`` points to the canonical admitted task revision.
    ``CONFIRMED_REVISION`` means the projection describes a later confirmed
    contract revision and must carry a ``confirmed_ref`` to a real task
    revision row. Storing this value grants no rights by itself.
    """

    TASK_REVISION = "task_revision"
    CONFIRMED_REVISION = "confirmed_revision"


class TaskUpdateSource(StrEnum):
    """Who produced a plan/runtime task-state update.

    Plan and runtime updates may change only stages. The task contract fields
    (goal summary, criteria, constraints, source, original and confirmed
    references) stay unchanged; a confirmed change is a separate new revision.
    """

    RUNTIME = "runtime"
    PLAN = "plan"


class TaskStateProjectionStatus(StrEnum):
    """Whether the run has an active durable goal projection.

    ``UNAVAILABLE`` covers a refused or failed projection write: the projection
    is not active and the canonical task revision stays authoritative and
    unchanged. It never carries invented criteria, constraints or goal text.
    """

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


def task_original_ref(task_id: str, task_revision: int) -> str:
    """Canonical reference to the source task revision that owns the original."""

    if not isinstance(task_id, str) or not task_id or task_id != task_id.strip():
        raise ValueError("task_original_ref: invalid task_id")
    if type(task_revision) is not int or task_revision < 1:
        raise ValueError("task_original_ref: invalid task_revision")
    return f"task:{task_id}@{task_revision}"


def parse_task_ref(ref: str) -> tuple[str, int]:
    """Parse a canonical ``task:<task_id>@<revision>`` reference."""

    if not isinstance(ref, str) or not ref or ref != ref.strip():
        raise ValueError("parse_task_ref: invalid reference")
    prefix, separator, rest = ref.partition(":")
    if separator != ":" or prefix != "task":
        raise ValueError("parse_task_ref: expected task:<task_id>@<revision>")
    task_id, at, revision_text = rest.rpartition("@")
    if at != "@" or not task_id or not revision_text.isascii() or not revision_text.isdigit():
        raise ValueError("parse_task_ref: expected task:<task_id>@<revision>")
    revision = int(revision_text)
    if revision < 1 or task_original_ref(task_id, revision) != ref:
        raise ValueError("parse_task_ref: non-canonical reference")
    return task_id, revision


@dataclass(frozen=True)
class TaskStage:
    """One current stage of the projected task plan."""

    stage_id: str
    title: str
    status: TaskStageStatus

    def __post_init__(self) -> None:
        _record_text(self.stage_id, "task_state.stage.stage_id", limit=128)
        _record_text(self.title, "task_state.stage.title", limit=MAX_TASK_STATE_ITEM_CHARS)
        if not isinstance(self.status, TaskStageStatus):
            raise RunStateCorruptError("task_state.stage.status: неизвестный статус")

    def to_payload(self) -> dict[str, object]:
        return {"stage_id": self.stage_id, "title": self.title, "status": self.status.value}

    @classmethod
    def from_payload(cls, payload: object) -> TaskStage:
        data = _record_mapping(payload, "task_state.stage", {"stage_id", "title", "status"})
        status = _record_text(data["status"], "task_state.stage.status", limit=32)
        try:
            parsed_status = TaskStageStatus(status)
        except ValueError as exc:
            raise RunStateCorruptError("task_state.stage.status: неизвестный статус") from exc
        return cls(
            stage_id=_record_text(data["stage_id"], "task_state.stage.stage_id", limit=128),
            title=_record_text(
                data["title"], "task_state.stage.title", limit=MAX_TASK_STATE_ITEM_CHARS
            ),
            status=parsed_status,
        )


def _record_task_state_items(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or len(value) > MAX_RUN_STATE_REFS:
        raise RunStateCorruptError(f"{where}: ожидался список не длиннее {MAX_RUN_STATE_REFS}")
    return tuple(
        _record_text(item, where, limit=MAX_TASK_STATE_ITEM_CHARS) for item in value
    )


def _record_task_ref(value: object, where: str) -> str:
    text = _record_text(value, where, limit=MAX_TASK_STATE_ITEM_CHARS)
    try:
        parse_task_ref(text)
    except ValueError as exc:
        raise RunStateCorruptError(
            f"{where}: ожидалась каноническая ссылка task:<id>@<revision>"
        ) from exc
    return text


_TASK_STATE_V1_KEYS = frozenset(
    {
        "schema_version",
        "revision",
        "goal",
        "goal_source",
        "criteria",
        "constraints",
        "stages",
        "original_ref",
        "confirmed_ref",
    }
)
_TASK_STATE_V2_KEYS = _TASK_STATE_V1_KEYS | {"goal_is_excerpt"}


@dataclass(frozen=True)
class TaskStateProjection:
    """Durable compact projection of a TaskRun: goal, bounds, stages and origin.

    It lives in the existing append-only ``run_state_records`` as kind
    ``task_state``. ``revision`` is monotone: each accepted update is exactly
    ``expected_revision + 1``. The admitted task revision is never rewritten;
    ``original_ref`` must equal ``task_original_ref(task_id, task_revision)``.
    ``goal`` is a bounded short summary, not a copy of the original: the full
    original stays in the canonical task revision and keeps its authority.
    When the writer builds the field as a bounded slice of the canonical
    revision goal, ``goal_is_excerpt`` is true and the exact full text stays
    in ``task_revisions`` reachable by ``original_ref``. Empty ``criteria``
    and ``constraints`` mean "not extracted", never "there are none".
    A confirmed contract change also names ``confirmed_ref``, a real task
    revision row; the enum alone is not proof of a decision.
    """

    revision: int
    goal: str
    goal_source: TaskGoalSource
    criteria: tuple[str, ...]
    constraints: tuple[str, ...]
    stages: tuple[TaskStage, ...]
    original_ref: str
    confirmed_ref: str | None = None
    goal_is_excerpt: bool = False
    schema_version: int = TASK_STATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version not in (
            1,
            TASK_STATE_SCHEMA_VERSION,
        ):
            raise RunStateCorruptError("task_state.schema_version: неизвестная версия")
        if type(self.revision) is not int or self.revision < 1:
            raise RunStateCorruptError("task_state.revision: ожидалось целое >= 1")
        if not isinstance(self.goal_source, TaskGoalSource):
            raise RunStateCorruptError("task_state.goal_source: неизвестный источник")
        _record_text(self.goal, "task_state.goal", limit=MAX_TASK_STATE_GOAL_CHARS)
        if type(self.goal_is_excerpt) is not bool:
            raise RunStateCorruptError("task_state.goal_is_excerpt: ожидался bool")
        if self.schema_version == 1 and self.goal_is_excerpt:
            raise RunStateCorruptError("task_state.goal_is_excerpt: недопустим для схемы v1")
        _record_task_ref(self.original_ref, "task_state.original_ref")
        if self.goal_source is TaskGoalSource.CONFIRMED_REVISION:
            if self.confirmed_ref is None:
                raise RunStateCorruptError(
                    "task_state.confirmed_ref: требуется каноническая ревизия"
                )
            _record_task_ref(self.confirmed_ref, "task_state.confirmed_ref")
        elif self.confirmed_ref is not None:
            raise RunStateCorruptError(
                "task_state.confirmed_ref: недопустим для исходной ревизии"
            )
        if not isinstance(self.criteria, tuple):
            raise RunStateCorruptError("task_state.criteria: ожидался tuple")
        if not isinstance(self.constraints, tuple):
            raise RunStateCorruptError("task_state.constraints: ожидался tuple")
        _record_task_state_items(self.criteria, "task_state.criteria")
        _record_task_state_items(self.constraints, "task_state.constraints")
        if not isinstance(self.stages, tuple):
            raise RunStateCorruptError("task_state.stages: ожидался tuple")
        if len(self.stages) > MAX_TASK_STATE_STAGES:
            raise RunStateCorruptError(
                f"task_state.stages: больше {MAX_TASK_STATE_STAGES} этапов"
            )
        seen: set[str] = set()
        for stage in self.stages:
            if not isinstance(stage, TaskStage):
                raise RunStateCorruptError("task_state.stages: ожидался TaskStage")
            if stage.stage_id in seen:
                raise RunStateCorruptError("task_state.stages: повторяющийся stage_id")
            seen.add(stage.stage_id)
        _record_bounded(self.to_payload())

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "goal": self.goal,
            "goal_source": self.goal_source.value,
            "criteria": list(self.criteria),
            "constraints": list(self.constraints),
            "stages": [stage.to_payload() for stage in self.stages],
            "original_ref": self.original_ref,
            "confirmed_ref": self.confirmed_ref,
        }
        # A v1 projection was written before the excerpt flag existed: keep its
        # exact payload shape so a stage append stays a valid v1 record.
        if self.schema_version != 1:
            payload["goal_is_excerpt"] = self.goal_is_excerpt
        return payload

    @classmethod
    def from_payload(cls, payload: object) -> TaskStateProjection:
        if not isinstance(payload, dict):
            raise RunStateCorruptError("task_state: ожидался объект")
        raw_schema = payload.get("schema_version")
        if type(raw_schema) is not int:
            raise RunStateCorruptError("task_state.schema_version: ожидалось целое")
        if raw_schema == 1:
            # Pre-writer v1 rows have no goal_is_excerpt field. They stay valid
            # v1 reads: absent means "not an excerpt", never an error or rewrite.
            data = _record_mapping(payload, "task_state", set(_TASK_STATE_V1_KEYS))
            goal_is_excerpt = False
        elif raw_schema == TASK_STATE_SCHEMA_VERSION:
            data = _record_mapping(payload, "task_state", set(_TASK_STATE_V2_KEYS))
            if type(data["goal_is_excerpt"]) is not bool:
                raise RunStateCorruptError("task_state.goal_is_excerpt: ожидался bool")
            goal_is_excerpt = data["goal_is_excerpt"]
        else:
            raise RunStateCorruptError("task_state.schema_version: неизвестная версия")
        source = _record_text(data["goal_source"], "task_state.goal_source", limit=32)
        try:
            goal_source = TaskGoalSource(source)
        except ValueError as exc:
            raise RunStateCorruptError("task_state.goal_source: неизвестный источник") from exc
        raw_stages = data["stages"]
        if not isinstance(raw_stages, list):
            raise RunStateCorruptError("task_state.stages: ожидался список")
        raw_confirmed = data["confirmed_ref"]
        confirmed_ref = (
            None
            if raw_confirmed is None
            else _record_task_ref(raw_confirmed, "task_state.confirmed_ref")
        )
        return cls(
            schema_version=raw_schema,
            revision=data["revision"],  # type: ignore[arg-type]
            goal=_record_text(data["goal"], "task_state.goal", limit=MAX_TASK_STATE_GOAL_CHARS),
            goal_source=goal_source,
            criteria=_record_task_state_items(data["criteria"], "task_state.criteria"),
            constraints=_record_task_state_items(data["constraints"], "task_state.constraints"),
            stages=tuple(TaskStage.from_payload(item) for item in raw_stages),
            original_ref=_record_task_ref(data["original_ref"], "task_state.original_ref"),
            confirmed_ref=confirmed_ref,
            goal_is_excerpt=goal_is_excerpt,
        )

@dataclass(frozen=True)
class RunOperatingState:
    """Operating state of one run as read after a restart."""

    policy: RunPolicyState | None = None
    continuation: RunContinuationState | None = None
    # Version of the continuation record that was read: a claim is a compare-and-
    # swap on exactly this revision, so two processes cannot both claim a pause.
    continuation_version: int = 0
    postconditions: tuple[RunPostconditionRecord, ...] = ()
    approvals: tuple[RunApprovalState, ...] = ()
    processes: tuple[RunProcessRef, ...] = ()
    outcome: RunOutcomeState | None = None
    task_state: TaskStateProjection | None = None
