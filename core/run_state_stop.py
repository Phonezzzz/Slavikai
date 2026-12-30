"""Unified STOP semantics (K-12 / E05-T07), Execution slice.

The durable record is keyed by ``(principal_id, run_id, target)`` and stores the
target state (``unconfirmed`` or ``confirmed``) together with bounded evidence.
It lives in ``TaskRunStore`` (``run_stop_requests`` / ``run_stop_records``), so
it survives a restart: an unconfirmed kill stays unconfirmed, the dispatch ban
stays active and a repeat STOP can re-probe and append the confirmed evidence.

Invariants:

- STOP is idempotent and monotone: a confirmed target keeps its evidence; an
  unconfirmed target may become confirmed only with non-empty evidence. A
  "confirmed" report without evidence is recorded as unconfirmed.
- Missing evidence never yields ``stopped: true``. Settlement needs an explicit
  full census of expected targets fixed by an authoritative Run decision; STOP
  never infers the census from the reports it receives. Without a census the
  result is always ``stopped: false`` + ``unconfirmed``, regardless of reports.
  A partial target write stays unconfirmed; a repeat STOP with a conflicting
  census raises ``RunStopCensusConflictError``.
- The dispatch ban is permanent: once STOP opens, no tool call or retry is
  admitted, even after settlement confirms that every target stopped. Settlement
  records completion; it never lifts the ban.
- There is no TTL, no timer and no eviction. Target outcome records are bounded;
  exceeding the cap raises ``RunStopCapacityError`` (fail-closed) without
  evicting live risk. The lightweight STOP fence marker is always persisted, so
  a capacity refusal still leaves dispatch closed.
- A foreign principal cannot stop or confirm another principal's run: the store
  checks the run owner when the run is a TaskRunStore run.
- ``UnifiedStop.dispatch_denied`` is the ToolGateway fence: any open STOP admits
  no tool call or retry, regardless of settlement.

Interaction wiring remains separate: the server cancel path and the target
adapters (host bridge process/desktop, browser) must call ``UnifiedStop.stop``
with their per-target evidence and bind the same ``(principal_id, run_id)``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence as _Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, cast

from shared.task_run import RunScope

MAX_STOP_ID_LENGTH = 256
MAX_STOP_TARGET_LENGTH = 64
MAX_STOP_EVIDENCE_LENGTH = 512
# Лимит записей целей на один Run. Маркер STOP не расходует эту ёмкость.
MAX_STOP_RECORDS = 256

_TARGET_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")


class RunStopError(RuntimeError):
    """Typed STOP failure; ``code`` is stable for machine callers."""

    code = "run_stop_error"

    def __init__(self, code: str | None = None) -> None:
        effective = code or type(self).code
        self.code = effective
        super().__init__(effective)


class RunStopForeignScopeError(RunStopError):
    """A caller tried to read or change a run owned by another principal."""

    code = "run_stop_foreign_scope"


class RunStopCapacityError(RunStopError):
    """Durable fence capacity is exhausted; existing records stay intact."""

    code = "run_stop_capacity_exceeded"


class RunStopCorruptError(RunStopError):
    """A stored STOP record failed validation; reads fail closed."""

    code = "run_stop_corrupt"


class RunStopCensusConflictError(RunStopError):
    """A repeat STOP supplied a census that contradicts the fixed one."""

    code = "run_stop_census_conflict"


RUN_STOP_FENCE_ACTIVE = "run_stop_fence_active"
RUN_STOP_FENCE_UNAVAILABLE = "run_stop_fence_unavailable"
RUN_STOP_FENCE_SCOPE_MISSING = "run_stop_fence_scope_missing"
RUN_DISPATCH_UNRESOLVED = "run_dispatch_unresolved"

STOP_REASON_NOT_REQUESTED = "not_requested"
STOP_REASON_NO_TARGETS = "no_targets"


class StopSettlement(StrEnum):
    """Исход STOP для одной ожидаемой цели или всего Run."""

    SETTLED = "settled"
    UNCONFIRMED = "unconfirmed"


STOP_REASON_UNCONFIRMED = StopSettlement.UNCONFIRMED.value
STOP_REASON_SETTLED = StopSettlement.SETTLED.value


def validate_stop_scope(principal_id: object, run_id: object) -> tuple[str, str]:
    """Validate the ownership binding ``(principal_id, run_id)``."""

    values: list[str] = []
    for value, where in ((principal_id, "principal_id"), (run_id, "run_id")):
        if (
            not isinstance(value, str)
            or not value
            or value != value.strip()
            or len(value) > MAX_STOP_ID_LENGTH
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
        ):
            raise RunStopError(f"run_stop_invalid_{where}")
        values.append(value)
    return values[0], values[1]


def validate_stop_target(target: object) -> str:
    if not isinstance(target, str) or _TARGET_PATTERN.fullmatch(target) is None:
        raise RunStopError("run_stop_invalid_target")
    return target


def validate_stop_evidence(evidence: object) -> str:
    if (
        not isinstance(evidence, str)
        or not evidence
        or evidence != evidence.strip()
        or len(evidence) > MAX_STOP_EVIDENCE_LENGTH
        or any(ord(char) < 32 or ord(char) == 127 for char in evidence)
    ):
        raise RunStopError("run_stop_invalid_evidence")
    return evidence


class StopTargetState(StrEnum):
    UNCONFIRMED = "unconfirmed"
    CONFIRMED = "confirmed"


@dataclass(frozen=True)
class StopTargetReport:
    """One target outcome reported by a STOP adapter.

    ``confirmed`` without non-empty evidence is valid input and is recorded as
    unconfirmed by ``UnifiedStop``: no evidence never proves settlement.
    """

    target: str
    state: StopTargetState
    evidence: str | None = None

    def __post_init__(self) -> None:
        validate_stop_target(self.target)
        if not isinstance(self.state, StopTargetState):
            raise RunStopError("run_stop_invalid_state")
        if self.evidence is not None:
            if not isinstance(self.evidence, str) or len(self.evidence) > MAX_STOP_EVIDENCE_LENGTH:
                raise RunStopError("run_stop_invalid_evidence")
            if any(ord(char) < 32 or ord(char) == 127 for char in self.evidence):
                raise RunStopError("run_stop_invalid_evidence")


@dataclass(frozen=True)
class StopTargetRecord:
    """Durable state of one STOP target."""

    target: str
    state: StopTargetState
    evidence: str
    version: int
    updated_at: str

    def __post_init__(self) -> None:
        try:
            validate_stop_target(self.target)
        except RunStopError as exc:
            raise RunStopCorruptError("run_stop_corrupt") from exc
        if not isinstance(self.state, StopTargetState):
            raise RunStopCorruptError("run_stop_corrupt")
        try:
            validate_stop_evidence(self.evidence)
        except RunStopError as exc:
            raise RunStopCorruptError("run_stop_corrupt") from exc
        if type(self.version) is not int or self.version < 1:
            raise RunStopCorruptError("run_stop_corrupt")
        if (
            not isinstance(self.updated_at, str)
            or not self.updated_at
            or self.updated_at != self.updated_at.strip()
            or len(self.updated_at) > 64
        ):
            raise RunStopCorruptError("run_stop_corrupt")

    def to_payload(self) -> dict[str, object]:
        return {
            "target": self.target,
            "state": self.state.value,
            "evidence": self.evidence,
            "version": self.version,
            "updated_at": self.updated_at,
        }


def _target_outcomes(
    expected_targets: tuple[str, ...], records: tuple[StopTargetRecord, ...]
) -> dict[str, StopSettlement]:
    # Отсутствие записи не создаёт доказательства и не исключает цель из результата.
    outcomes = dict.fromkeys(expected_targets, StopSettlement.UNCONFIRMED)
    seen: set[str] = set()
    for record in records:
        if record.target not in outcomes or record.target in seen:
            raise RunStopCorruptError()
        seen.add(record.target)
        if record.state is StopTargetState.CONFIRMED:
            outcomes[record.target] = StopSettlement.SETTLED
    return outcomes


def _stop_summary(
    requested: bool,
    expected_targets: tuple[str, ...],
    records: tuple[StopTargetRecord, ...],
    pending_dispatches: int = 0,
    pending_provider_attempts: int = 0,
) -> tuple[bool, bool, str]:
    if not requested:
        if expected_targets or records:
            raise RunStopCorruptError()
        return False, False, STOP_REASON_NOT_REQUESTED
    outcomes = _target_outcomes(expected_targets, records)
    if pending_dispatches or pending_provider_attempts:
        return False, True, STOP_REASON_UNCONFIRMED
    if not outcomes:
        return False, True, STOP_REASON_NO_TARGETS
    if all(outcome is StopSettlement.SETTLED for outcome in outcomes.values()):
        return True, False, STOP_REASON_SETTLED
    return False, True, STOP_REASON_UNCONFIRMED


@dataclass(frozen=True)
class RunStopResult:
    """Typed settlement of a run STOP across all recorded targets."""

    principal_id: str
    run_id: str
    requested: bool
    stopped: bool
    unconfirmed: bool
    reason_code: str
    expected_targets: tuple[str, ...]
    targets: tuple[StopTargetRecord, ...]
    pending_dispatches: int = 0
    pending_provider_attempts: int = 0

    def __post_init__(self) -> None:
        try:
            validate_stop_scope(self.principal_id, self.run_id)
        except RunStopError as exc:
            raise RunStopCorruptError("run_stop_corrupt") from exc
        for flag in (self.requested, self.stopped, self.unconfirmed):
            if type(flag) is not bool:
                raise RunStopCorruptError("run_stop_corrupt")
        for pending in (self.pending_dispatches, self.pending_provider_attempts):
            if type(pending) is not int or pending not in (0, 1):
                raise RunStopCorruptError()
        if not isinstance(self.expected_targets, tuple) or not isinstance(self.targets, tuple):
            raise RunStopCorruptError("run_stop_corrupt")
        try:
            validated_expected = tuple(
                validate_stop_target(target) for target in self.expected_targets
            )
        except RunStopError as exc:
            raise RunStopCorruptError("run_stop_corrupt") from exc
        if tuple(sorted(set(validated_expected))) != validated_expected:
            raise RunStopCorruptError("run_stop_corrupt")
        if not all(isinstance(record, StopTargetRecord) for record in self.targets):
            raise RunStopCorruptError()
        if (self.stopped, self.unconfirmed, self.reason_code) != _stop_summary(
            self.requested,
            self.expected_targets,
            self.targets,
            self.pending_dispatches,
            self.pending_provider_attempts,
        ):
            raise RunStopCorruptError()

    @property
    def outcome(self) -> StopSettlement | None:
        """До запроса STOP факта settlement нет."""
        if not self.requested:
            return None
        return StopSettlement.SETTLED if self.stopped else StopSettlement.UNCONFIRMED

    @property
    def target_outcomes(self) -> dict[str, StopSettlement]:
        return _target_outcomes(self.expected_targets, self.targets)

    def to_payload(self) -> dict[str, object]:
        return {
            "principal_id": self.principal_id,
            "run_id": self.run_id,
            "requested": self.requested,
            "outcome": self.outcome.value if self.outcome is not None else None,
            "target_outcomes": {
                target: outcome.value for target, outcome in self.target_outcomes.items()
            },
            "stopped": self.stopped,
            "unconfirmed": self.unconfirmed,
            "reason_code": self.reason_code,
            "expected_targets": list(self.expected_targets),
            "targets": [record.to_payload() for record in self.targets],
            "pending_dispatches": self.pending_dispatches,
            "pending_provider_attempts": self.pending_provider_attempts,
        }


def build_run_stop_result(
    principal_id: str,
    run_id: str,
    *,
    requested: bool,
    expected_targets: _Sequence[str],
    records: _Sequence[StopTargetRecord],
    pending_dispatches: int = 0,
    pending_provider_attempts: int = 0,
) -> RunStopResult:
    """Derive the typed result from durable facts; never invents success."""

    validate_stop_scope(principal_id, run_id)
    try:
        validated_expected = tuple(
            sorted({validate_stop_target(target) for target in expected_targets})
        )
    except RunStopError as exc:
        raise RunStopCorruptError("run_stop_corrupt") from exc
    ordered = tuple(sorted(records, key=lambda record: record.target))
    stopped, unconfirmed, reason_code = _stop_summary(
        requested, validated_expected, ordered, pending_dispatches, pending_provider_attempts
    )
    return RunStopResult(
        principal_id=principal_id,
        run_id=run_id,
        requested=requested,
        stopped=stopped,
        unconfirmed=unconfirmed,
        reason_code=reason_code,
        expected_targets=validated_expected,
        targets=ordered,
        pending_dispatches=pending_dispatches,
        pending_provider_attempts=pending_provider_attempts,
    )


class StopStore(Protocol):
    """Durable storage contract used by ``UnifiedStop`` (TaskRunStore implements it)."""

    def request_run_stop(
        self,
        principal_id: str,
        run_id: str,
        expected_targets: _Sequence[str] = (),
    ) -> bool: ...

    def record_run_stop(
        self,
        principal_id: str,
        run_id: str,
        target: str,
        state: StopTargetState,
        evidence: str,
    ) -> StopTargetRecord: ...

    def run_stop_requested(self, principal_id: str, run_id: str) -> bool: ...

    def run_stop_records(self, principal_id: str, run_id: str) -> tuple[StopTargetRecord, ...]: ...

    def run_stop_status(self, principal_id: str, run_id: str) -> RunStopResult: ...

    def reserve_provider_attempt(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        route_digest: str,
        token_cap: int,
        reserved_tokens: int,
    ) -> str: ...

    def finish_provider_attempt(
        self, scope: RunScope, task_run_id: str, attempt_id: str, *, reported_tokens: int | None
    ) -> None: ...

    def admit_tool_dispatch(
        self,
        principal_id: str,
        run_id: str,
        tool: str,
        subject_digest: str,
        *,
        session_id: str | None = None,
    ) -> str | None: ...

    def finish_tool_dispatch(
        self, principal_id: str, run_id: str, dispatch_id: str, result_digest: str
    ) -> None: ...


class UnifiedStop:
    """Run-level STOP over the durable per-target fence."""

    def __init__(self, store: StopStore) -> None:
        self._store = store

    def stop(
        self,
        principal_id: str,
        run_id: str,
        reports: _Sequence[StopTargetReport] = (),
        *,
        expected_targets: _Sequence[str] = (),
    ) -> RunStopResult:
        """Block new dispatch first, then record each target outcome.

        The expected-target census comes only from ``expected_targets`` (an
        explicit authoritative Run decision); reports never infer it. Without
        a fixed census the result stays ``stopped: false`` + ``unconfirmed``
        while the dispatch ban is still durable. Repeating the call is
        idempotent for the same census; a conflicting census is a typed
        ``RunStopCensusConflictError`` and returns no prior success.
        """
        principal, run = validate_stop_scope(principal_id, run_id)
        explicit_expected = tuple(
            sorted({validate_stop_target(target) for target in expected_targets})
        )
        normalized: list[tuple[str, StopTargetState, str]] = []
        seen_targets: set[str] = set()
        for report in reports:
            if not isinstance(report, StopTargetReport):
                raise RunStopError("run_stop_invalid_report")
            target = validate_stop_target(report.target)
            if target in seen_targets:
                raise RunStopError("run_stop_duplicate_target")
            seen_targets.add(target)
            raw_evidence = report.evidence.strip() if isinstance(report.evidence, str) else ""
            if report.state == StopTargetState.CONFIRMED and raw_evidence:
                state = StopTargetState.CONFIRMED
                evidence = validate_stop_evidence(raw_evidence)
            elif report.state == StopTargetState.CONFIRMED:
                # A claimed confirmation without evidence is not proof: record
                # it as an unconfirmed target instead of dropping the risk.
                state = StopTargetState.UNCONFIRMED
                evidence = "confirmation_without_evidence"
            else:
                state = StopTargetState.UNCONFIRMED
                evidence = validate_stop_evidence(raw_evidence) if raw_evidence else "unconfirmed"
            normalized.append((target, state, evidence))
        report_targets = tuple(sorted(seen_targets))
        if explicit_expected and any(target not in explicit_expected for target in report_targets):
            raise RunStopError("run_stop_unexpected_target")
        # The fence is durable before any target outcome is recorded: even a
        # crash, a capacity refusal or a later target write failure leaves the
        # dispatch ban permanently in force. Reports never create a census.
        self._store.request_run_stop(principal, run, explicit_expected)
        status = self._store.run_stop_status(principal, run)
        # A previous dispatch can still create an effect/target. The store
        # defers the fixed target census when a dispatch is outstanding at
        # fence creation. Never reuse a pre-completion report.
        if status.pending_dispatches or not status.expected_targets:
            return status
        if any(target not in status.expected_targets for target in report_targets):
            raise RunStopError("run_stop_unexpected_target")
        if not normalized:
            return status
        for target, state, evidence in normalized:
            self._store.record_run_stop(principal, run, target, state, evidence)
        return self._store.run_stop_status(principal, run)

    def status(self, principal_id: str, run_id: str) -> RunStopResult:
        principal, run = validate_stop_scope(principal_id, run_id)
        return self._store.run_stop_status(principal, run)

    def admit_dispatch(
        self,
        principal_id: str,
        run_id: str,
        tool: str,
        subject_digest: str,
        *,
        session_id: str | None = None,
    ) -> str | None:
        """Linearize tool admission with opening the durable STOP fence."""
        principal, run = validate_stop_scope(principal_id, run_id)
        return self._store.admit_tool_dispatch(
            principal, run, tool, subject_digest, session_id=session_id
        )

    def finish_dispatch(
        self, principal_id: str, run_id: str, dispatch_id: str, result_digest: str
    ) -> None:
        principal, run = validate_stop_scope(principal_id, run_id)
        self._store.finish_tool_dispatch(principal, run, dispatch_id, result_digest)

    def reserve_provider_attempt(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        route_digest: str,
        token_cap: int,
        reserved_tokens: int,
    ) -> str:
        return self._store.reserve_provider_attempt(
            scope,
            task_run_id,
            route_digest=route_digest,
            token_cap=token_cap,
            reserved_tokens=reserved_tokens,
        )

    def finish_provider_attempt(
        self, scope: RunScope, task_run_id: str, attempt_id: str, *, reported_tokens: int | None
    ) -> None:
        self._store.finish_provider_attempt(
            scope, task_run_id, attempt_id, reported_tokens=reported_tokens
        )

    def dispatch_denied(self, principal_id: str, run_id: str) -> bool:
        """True whenever STOP was requested; settlement never lifts the ban."""

        return self.status(principal_id, run_id).requested


_STOP_STORE_METHODS = (
    "request_run_stop",
    "record_run_stop",
    "run_stop_requested",
    "run_stop_records",
    "run_stop_status",
    "admit_tool_dispatch",
    "finish_tool_dispatch",
)


def is_stop_store(store: object) -> bool:
    """Whether ``store`` implements the durable STOP contract."""

    return store is not None and all(
        callable(getattr(store, name, None)) for name in _STOP_STORE_METHODS
    )


def stop_fence_for(store: object) -> UnifiedStop | None:
    """Build the fence from a store; an explicit wrong store fails closed."""

    if store is None:
        return None
    if not is_stop_store(store):
        raise TypeError("stop_store does not implement the durable STOP contract")
    return UnifiedStop(cast(StopStore, store))
