"""Restart reconciliation of run process targets (E05-T05 / K-7, Execution).

After a worker restart the broker may still hold live children of the previous
incarnation (E03-T11 §5.2). A handle generation protects an old handle from a
stale STOP, but it does not restore the owner: ``(principal_id, run_id)`` comes
only from the durable RunState record of the run, never from the live handle
list. The broker is an observation, not a second Run authority.

Rules:

- a live handle is restored only when its ``(handle_id, generation)`` matches
  a durable ``RunProcessRef`` stored under a run scope; the restored owner
  comes from that durable record;
- anything else — no binding, another generation, a reported owner that
  contradicts RunState, malformed or duplicate entries — is terminated
  confirmedly or stays ``unconfirmed`` and blocks new operations;
- the settlement is recorded separately from the STOP request and records and
  is monotone: ``unconfirmed`` may become ``terminated_confirmed`` with
  non-empty evidence, a final resolution never changes;
- every reconciliation is appended to an immutable history, while the current
  settlement row keeps the binding history (including a past ``restored``);
  a past ``restored`` row alone never authorizes resume: the gate requires the
  latest reconciliation for every durable reference to be ``restored`` or a
  final ``terminated_confirmed`` settlement;
- a run with recorded target references is not resumable until every reference
  passes that gate, and a reference without a handle binding cannot be proven
  reconciled.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from shared.task_run import RunProcessRef, RunScope

MAX_TARGET_EVIDENCE_LENGTH = 512

_HANDLE_FIELDS = frozenset(
    {
        "handle_id",
        "generation",
        "principal_id",
        "session_id",
        "run_id",
        "kind",
        "unit_name",
        "spawned_at",
    }
)


class RunTargetError(RuntimeError):
    """Typed restart-reconciliation refusal; ``code`` is stable."""

    code = "run_target_error"

    def __init__(self, code: str | None = None, message: str | None = None) -> None:
        effective = code or type(self).code
        self.code = effective
        super().__init__(f"{effective}: {message}" if message else effective)


class RunTargetSettlementConflictError(RunTargetError):
    """A repeat settlement contradicts a final recorded resolution."""

    code = "target_settlement_conflict"


class ReconcileAction(StrEnum):
    RESTORE = "restore"
    TERMINATE = "terminate"


class TargetResolution(StrEnum):
    RESTORED = "restored"
    TERMINATED_CONFIRMED = "terminated_confirmed"
    UNCONFIRMED = "unconfirmed"


@dataclass(frozen=True)
class AuthoritativeProcessBinding:
    """One durable run-owned target binding, the single authority for owner."""

    scope: RunScope
    task_run_id: str
    ref: RunProcessRef

    @property
    def binding_key(self) -> tuple[str, int] | None:
        if self.ref.handle_id is None or self.ref.generation is None:
            return None
        return (self.ref.handle_id, self.ref.generation)


@dataclass(frozen=True)
class ObservedLiveHandle:
    """One live handle reported by the broker/worker observation."""

    handle_id: str
    generation: int
    reported_principal_id: str | None = None
    reported_session_id: str | None = None
    reported_run_id: str | None = None


@dataclass(frozen=True)
class TargetReconcileAction:
    handle_id: str
    generation: int
    action: ReconcileAction
    process_id: str | None
    principal_id: str | None
    session_id: str | None
    task_run_id: str | None
    reason: str


@dataclass(frozen=True)
class TargetSettlement:
    """Separate settlement of one reconciled target (never inferred from STOP)."""

    handle_id: str
    generation: int
    action: ReconcileAction
    resolution: TargetResolution
    evidence: str
    process_id: str | None
    principal_id: str | None
    session_id: str | None
    task_run_id: str | None
    recorded_at: str


def _invalid(message: str) -> RunTargetError:
    return RunTargetError("malformed_handle", message)


def validate_target_evidence(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > MAX_TARGET_EVIDENCE_LENGTH
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise RunTargetError("target_settlement_invalid_evidence")
    return value


def _parse_handle(entry: object) -> ObservedLiveHandle:
    if not isinstance(entry, Mapping):
        raise _invalid("live handle entry is not an object")
    unknown = set(entry) - _HANDLE_FIELDS
    if unknown:
        raise _invalid(
            "live handle entry has unknown field(s): "
            + ", ".join(sorted(str(name)[:64] for name in unknown)[:8])
        )
    handle_id = entry.get("handle_id")
    generation = entry.get("generation")
    if not isinstance(handle_id, str) or not handle_id or len(handle_id) > 128:
        raise _invalid("live handle entry has no valid handle_id")
    if type(generation) is not int or generation < 1:
        raise _invalid("live handle entry has no valid generation")
    reported: dict[str, str | None] = {}
    for field in ("principal_id", "session_id", "run_id"):
        value = entry.get(field)
        if value is not None and (not isinstance(value, str) or not value or len(value) > 256):
            raise _invalid(f"live handle {field} is invalid")
        reported[field] = value
    return ObservedLiveHandle(
        handle_id=handle_id,
        generation=generation,
        reported_principal_id=reported["principal_id"],
        reported_session_id=reported["session_id"],
        reported_run_id=reported["run_id"],
    )


def plan_restart_targets(
    live_handles: Iterable[object],
    bindings: Sequence[AuthoritativeProcessBinding],
) -> tuple[TargetReconcileAction, ...]:
    """Decide restore/terminate for every observed handle.

    ``bindings`` are durable RunState facts and the only authority for owner.
    The live observation can never name an owner: a handle without a matching
    durable binding is terminated (or stays unconfirmed until evidence), and a
    reported owner that contradicts RunState also forbids restoring it.
    """
    authoritative: dict[tuple[str, int], AuthoritativeProcessBinding] = {}
    known_generations: dict[str, set[int]] = {}
    for binding in bindings:
        key = binding.binding_key
        if key is None:
            continue
        if key in authoritative:
            raise RunTargetError(
                "ambiguous_binding",
                "two durable run references claim the same handle generation",
            )
        authoritative[key] = binding
        known_generations.setdefault(key[0], set()).add(key[1])

    parsed: list[ObservedLiveHandle] = []
    seen: set[str] = set()
    for entry in live_handles:
        handle = _parse_handle(entry)
        if handle.handle_id in seen:
            raise _invalid(f"duplicate live handle observation: {handle.handle_id[:64]}")
        seen.add(handle.handle_id)
        parsed.append(handle)

    actions: list[TargetReconcileAction] = []
    observed_keys: set[tuple[str, int]] = set()
    for handle in parsed:
        key = (handle.handle_id, handle.generation)
        observed_keys.add(key)
        bound = authoritative.get(key)
        if bound is None:
            reason = (
                "stale_generation" if handle.handle_id in known_generations else "unknown_binding"
            )
            actions.append(
                TargetReconcileAction(
                    handle_id=handle.handle_id,
                    generation=handle.generation,
                    action=ReconcileAction.TERMINATE,
                    process_id=None,
                    principal_id=None,
                    session_id=None,
                    task_run_id=None,
                    reason=reason,
                )
            )
            continue
        # The broker-reported owner is ignored for ownership; if it contradicts
        # the durable RunState fact, the observation cannot be trusted.
        if (
            (
                handle.reported_principal_id is not None
                and handle.reported_principal_id != binding.scope.principal_id
            )
            or (
                handle.reported_session_id is not None
                and handle.reported_session_id != binding.scope.session_id
            )
            or (
                handle.reported_run_id is not None and handle.reported_run_id != binding.task_run_id
            )
        ):
            actions.append(
                TargetReconcileAction(
                    handle_id=handle.handle_id,
                    generation=handle.generation,
                    action=ReconcileAction.TERMINATE,
                    process_id=binding.ref.process_id,
                    principal_id=binding.scope.principal_id,
                    session_id=binding.scope.session_id,
                    task_run_id=binding.task_run_id,
                    reason="reported_binding_conflicts_with_run_state",
                )
            )
            continue
        actions.append(
            TargetReconcileAction(
                handle_id=handle.handle_id,
                generation=handle.generation,
                action=ReconcileAction.RESTORE,
                process_id=binding.ref.process_id,
                principal_id=binding.scope.principal_id,
                session_id=binding.scope.session_id,
                task_run_id=binding.task_run_id,
                reason="authoritative_run_state_binding",
            )
        )
    # A durable target that is no longer observed is not proven terminated by
    # its absence: it must be confirmed separately before the run can continue.
    for key, binding in authoritative.items():
        if key in observed_keys:
            continue
        actions.append(
            TargetReconcileAction(
                handle_id=binding.ref.handle_id or "",
                generation=binding.ref.generation or 0,
                action=ReconcileAction.TERMINATE,
                process_id=binding.ref.process_id,
                principal_id=binding.scope.principal_id,
                session_id=binding.scope.session_id,
                task_run_id=binding.task_run_id,
                reason="no_live_handle",
            )
        )
    return tuple(actions)


__all__ = [
    "MAX_TARGET_EVIDENCE_LENGTH",
    "AuthoritativeProcessBinding",
    "ObservedLiveHandle",
    "ReconcileAction",
    "RunTargetError",
    "RunTargetSettlementConflictError",
    "TargetReconcileAction",
    "TargetResolution",
    "TargetSettlement",
    "plan_restart_targets",
    "validate_target_evidence",
]
