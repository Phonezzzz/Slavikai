"""Operating-state recording on the real run path (E05-T04).

The store (``core/task_run_storage.py``) owns the durable facts; this module is
the small adapter the run loop uses to write them while the run is happening:

- ``policy`` once per run, hashed from the canonical ``RunPolicy`` projection of
  the gateway that actually executes the run;
- ``postconditions`` — the bound bar the run was started with, criterion and all;
- ``continuation`` + ``approval`` when the run pauses for an approval;
- ``outcome`` — the canonical outcome's facts once the loop is terminal.

Recording is best-effort by contract: a missing, unreachable or failing store
degrades the durable state, it never raises into the run. A run that cannot be
recorded still runs; what may be missing is the record, not the effect.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, cast

from core.run_contract import run_policy_state
from core.run_outcome import RunOutcome, run_outcome_state
from shared.task_run import (
    RUN_STATE_SCHEMA_VERSION,
    PendingSubject,
    RunApprovalState,
    RunContinuationState,
    RunOutcomeState,
    RunPolicyState,
    RunPostconditionRecord,
    RunScope,
    canonical_json,
    sha256_hex,
)

if TYPE_CHECKING:
    from collections.abc import Sequence as _Sequence

    from core.approval_policy import ApprovalRequest
    from core.postconditions import Postcondition
    from core.run_contract import RunPolicy
    from core.tool_loop import ToolLoopContinuation
    from shared.tool_capture import CaptureBinding

_log = logging.getLogger(__name__)

# The writes a durable store must expose to be recordable. A capture-only store
# is not one: the run then records nothing instead of failing mid-run.
_REQUIRED_WRITES = (
    "record_policy",
    "record_continuation",
    "record_postconditions",
    "record_approvals",
    "record_outcome",
)


class OperatingStateStore(Protocol):
    """The writes this recorder needs; ``TaskRunStore`` implements them.

    A capture store is passed in as ``CaptureBinding.store``, whose protocol
    only promises capture methods, so the recorder names what it uses instead
    of pretending every capture store is a full ``TaskRunStore``.
    """

    def record_policy(self, scope: RunScope, task_run_id: str, state: RunPolicyState) -> int: ...

    def record_continuation(
        self, scope: RunScope, task_run_id: str, state: RunContinuationState
    ) -> int: ...

    def record_postconditions(
        self, scope: RunScope, task_run_id: str, records: _Sequence[RunPostconditionRecord]
    ) -> int: ...

    def record_approvals(
        self, scope: RunScope, task_run_id: str, approvals: _Sequence[RunApprovalState]
    ) -> int: ...

    def record_outcome(self, scope: RunScope, task_run_id: str, state: RunOutcomeState) -> int: ...


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _pending_subject(pending: object) -> PendingSubject:
    """Bind a pause to its exact subject: the tool and the arguments asked about.

    The digest covers what the user is being asked to approve, so recovery can
    tell two pauses apart without trusting prose.
    """
    from core.approval_policy import ApprovalRequest
    from core.user_auth import UserAuthRequest

    if isinstance(pending, ApprovalRequest):
        digest = sha256_hex(
            canonical_json(
                {
                    "tool": pending.tool,
                    "details": pending.details,
                    "categories": list(pending.required_categories),
                }
            )
        )
        return PendingSubject(kind="approval", subject_id=pending.tool, digest=digest)
    if isinstance(pending, UserAuthRequest):
        digest = sha256_hex(
            canonical_json(
                {
                    "tool": pending.tool,
                    "page_id": pending.page_id,
                    "url": pending.url,
                }
            )
        )
        return PendingSubject(kind="user_auth", subject_id=pending.attempt_id, digest=digest)
    raise ValueError(f"unsupported pause subject: {type(pending).__name__}")


class RunOperatingStateRecorder:
    """Writes one run's operating state; never raises into the run."""

    def __init__(
        self,
        store: OperatingStateStore,
        scope: RunScope,
        run_id: str,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._store = store
        self._scope = scope
        self._run_id = run_id
        self._log = logger or _log
        self._policy_recorded = False
        self._outcome_recorded = False

    @classmethod
    def from_binding(cls, binding: CaptureBinding | None) -> RunOperatingStateRecorder | None:
        """The recorder of a durable run, or ``None`` for a run without one."""
        if binding is None:
            return None
        store = binding.store
        if not all(hasattr(store, name) for name in _REQUIRED_WRITES):
            return None
        return cls(
            cast("OperatingStateStore", store),
            binding.run.scope,
            binding.run.task_run_id,
        )

    def record_policy(self, policy: RunPolicy | None) -> None:
        """Fix the policy hash of the run that is starting (once per run)."""
        if self._policy_recorded or policy is None:
            return
        # Marked before the write: a store that fails must not make every later
        # gateway construction another attempt.
        self._policy_recorded = True
        self._write(
            "policy",
            lambda: self._store.record_policy(self._scope, self._run_id, run_policy_state(policy)),
        )

    def record_postconditions(self, postconditions: Sequence[Postcondition]) -> None:
        """Store the bound bar itself, not a name that recovery cannot resolve."""
        from core.postconditions import postcondition_record

        records = tuple(postcondition_record(check) for check in postconditions)
        self._write(
            "postconditions",
            lambda: self._store.record_postconditions(self._scope, self._run_id, records),
        )

    def record_pause(self, continuation: ToolLoopContinuation, request: ApprovalRequest) -> None:
        """Record a pause: the continuation facts and the pending approval.

        Two independent writes: one failing does not drop the other fact.
        """
        try:
            state = RunContinuationState(
                schema_version=RUN_STATE_SCHEMA_VERSION,
                pending_subject=_pending_subject(continuation.approval),
                # Capture ids live in the capture store, keyed by this run; the
                # continuation record binds the pause, it does not copy them.
                operation_ids=(),
                observation_ids=(),
                next_step=continuation.iteration,
            )
        except Exception as exc:  # noqa: BLE001 - recording never stops a run
            self._log.warning("run state not recorded (continuation): %s", exc)
        else:
            self._write(
                "continuation",
                lambda: self._store.record_continuation(self._scope, self._run_id, state),
            )
        try:
            approval = RunApprovalState(
                subject=_pending_subject(request),
                decision="pending",
                recorded_at=_now(),
            )
        except Exception as exc:  # noqa: BLE001 - recording never stops a run
            self._log.warning("run state not recorded (approval): %s", exc)
        else:
            self._write(
                "approval",
                lambda: self._store.record_approvals(self._scope, self._run_id, (approval,)),
            )

    def record_outcome(self, outcome: RunOutcome) -> None:
        """Store the terminal facts (once); the UI label is derived on read."""
        if self._outcome_recorded:
            return
        self._outcome_recorded = True
        self._write(
            "outcome",
            lambda: self._store.record_outcome(
                self._scope, self._run_id, run_outcome_state(outcome)
            ),
        )

    def _write(self, what: str, action: Callable[[], object]) -> None:
        try:
            action()
        except Exception as exc:  # noqa: BLE001 - recording never stops a run; the fact is logged
            self._log.warning("run state not recorded (%s): %s", what, exc)
