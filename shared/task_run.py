from __future__ import annotations

from dataclasses import dataclass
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

RUN_STATE_KINDS = (
    "policy",
    "continuation",
    "postconditions",
    "approvals",
    "processes",
    "outcome",
)


class RunStateKind(StrEnum):
    """Durable operating-state records of one run (E05-T04)."""

    POLICY = "policy"
    CONTINUATION = "continuation"
    POSTCONDITIONS = "postconditions"
    APPROVALS = "approvals"
    PROCESSES = "processes"
    OUTCOME = "outcome"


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
class RunContinuationState:
    """Versioned continuation record: references only, no objects or secrets."""

    schema_version: int
    pending_subject: PendingSubject | None
    operation_ids: tuple[str, ...]
    observation_ids: tuple[str, ...]
    next_step: int

    def __post_init__(self) -> None:
        if self.schema_version != RUN_STATE_SCHEMA_VERSION:
            raise RunStateCorruptError("continuation.schema_version: неизвестная версия")
        if type(self.next_step) is not int or self.next_step < 0:
            raise RunStateCorruptError("continuation.next_step: ожидалось целое >= 0")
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
        }

    @classmethod
    def from_payload(cls, payload: object) -> RunContinuationState:
        data = _record_mapping(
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
        pending = data["pending_subject"]
        next_step = data["next_step"]
        if type(next_step) is not int:
            raise RunStateCorruptError("continuation.next_step: ожидалось целое")
        return cls(
            schema_version=data["schema_version"] if type(data["schema_version"]) is int else -1,
            pending_subject=None if pending is None else PendingSubject.from_payload(pending),
            operation_ids=_record_ids(data["operation_ids"], "continuation.operation_ids"),
            observation_ids=_record_ids(data["observation_ids"], "continuation.observation_ids"),
            next_step=next_step,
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
class RunProcessRef:
    """Reference to a process owned elsewhere; the registry itself is E04-T05."""

    process_id: str
    owner: str
    started_at: str

    def __post_init__(self) -> None:
        _record_text(self.process_id, "process.process_id")
        _record_text(self.owner, "process.owner", limit=64)
        _record_text(self.started_at, "process.started_at", limit=64)

    def to_payload(self) -> dict[str, object]:
        return {
            "process_id": self.process_id,
            "owner": self.owner,
            "started_at": self.started_at,
        }

    @classmethod
    def from_payload(cls, payload: object) -> RunProcessRef:
        data = _record_mapping(payload, "process", {"process_id", "owner", "started_at"})
        return cls(
            process_id=_record_text(data["process_id"], "process.process_id"),
            owner=_record_text(data["owner"], "process.owner", limit=64),
            started_at=_record_text(data["started_at"], "process.started_at", limit=64),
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


@dataclass(frozen=True)
class RunOperatingState:
    """Operating state of one run as read after a restart."""

    policy: RunPolicyState | None = None
    continuation: RunContinuationState | None = None
    postconditions: tuple[RunPostconditionRecord, ...] = ()
    approvals: tuple[RunApprovalState, ...] = ()
    processes: tuple[RunProcessRef, ...] = ()
    outcome: RunOutcomeState | None = None
