"""Reading a durable pause before a run continues (E05-T04 / E05-T05 edge).

The recovery slice (E05-T05) owns replay and reconstruction. What exists here is
the check every resume must pass first: the durable record of the paused run is
read, verified and compared with the policy the resume would actually run under.
A foreign, corrupt or policy-mismatched pause is refused *before* any effect —
resume is the one place where a wrong record would execute tools.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from core.run_contract import run_policy_state
from shared.task_run import RunOperatingState, RunStateCorruptError

if TYPE_CHECKING:
    from core.run_contract import RunPolicy
    from shared.task_run import RunScope
    from shared.tool_capture import CaptureBinding


class DurablePauseRefused(Exception):
    """The saved pause cannot be trusted, so the run must not continue."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def read_durable_pause(
    binding: CaptureBinding | None,
    *,
    run_id: str,
    current_policy: RunPolicy | None,
) -> RunOperatingState | None:
    """The verified durable state of a paused run, or a refusal.

    ``None`` means the run has no durable record at all (no store, or a run
    admitted without one): nothing to compare against, the caller keeps its
    in-process behaviour. A record that exists must prove itself: the scope is
    checked by the store (a foreign run is unreadable), the payload digests are
    re-computed, and the recorded start policy must equal the policy this resume
    would run under.
    """
    if binding is None:
        return None
    store = binding.store
    scope: RunScope = binding.run.scope
    reader = getattr(store, "run_state", None)
    if reader is None:
        # A capture-only store keeps no operating state: nothing to verify here.
        return None
    try:
        state = cast("RunOperatingState", reader(scope, run_id))
    except LookupError as exc:
        raise DurablePauseRefused("auto_continuation_unavailable") from exc
    except RunStateCorruptError as exc:
        raise DurablePauseRefused("run_state_corrupt") from exc
    if state.continuation is None:
        raise DurablePauseRefused("auto_continuation_unavailable")
    if state.policy is None:
        # The start policy was never recorded (its write failed): nothing proves
        # which policy the pause belongs to, so a resume could run under a
        # different one. Fail closed instead of resuming unproven.
        raise DurablePauseRefused("policy_unrecorded")
    if current_policy is not None:
        current = run_policy_state(current_policy)
        if current.sha256 != state.policy.sha256:
            raise DurablePauseRefused("policy_mismatch")
    return state
