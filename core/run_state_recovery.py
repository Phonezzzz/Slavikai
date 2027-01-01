"""Reading a durable pause before a run continues (E05-T04 / E05-T05 edge).

The recovery slice (E05-T05) owns replay and reconstruction. What exists here is
the check every resume must pass first: the durable record of the paused run is
read, verified and compared with the policy the resume would actually run under.
A foreign, corrupt or policy-mismatched pause is refused *before* any effect —
resume is the one place where a wrong record would execute tools.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, cast

from core.approval_policy import ApprovalCategory, ApprovalPrompt, ApprovalRequest
from core.run_contract import run_policy_state
from shared.task_run import (
    CONTINUATION_SCHEMA_VERSION,
    REFERENCE_CONTINUATION_SCHEMA_VERSION,
    AutoGoalReference,
    ResolvedAutoGoal,
    RunOperatingState,
    RunStateCorruptError,
)

if TYPE_CHECKING:
    from core.postconditions import Postcondition
    from core.run_contract import RunPolicy
    from shared.task_run import RunContinuationState, RunScope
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
    except Exception as exc:  # noqa: BLE001 - an unreadable store proves nothing
        # A store that cannot be read at this moment cannot prove the pause, and
        # a resume without the proof would dispatch an unchecked operation.
        raise DurablePauseRefused("resume_pause_not_claimed") from exc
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


@dataclass(frozen=True)
class RestoredPause:
    """A paused run rebuilt from durable facts, ready to continue.

    Only what the run itself recorded: the goal and frame facts it started with,
    and the pending operation with its approval. Nothing here is guessed, and a
    fact the record does not hold is a refusal, not a default.
    """

    goal: str
    run_id: str
    runtime_root: str | None
    started_at: str | None
    call_id: str
    tool: str
    arguments: dict[str, object]
    approval: ApprovalRequest
    iteration: int
    max_iterations: int
    max_tool_calls: int | None
    max_model_tokens: int | None
    model_usage: tuple[int, int, int, int, int, int] | None
    prior_effects: bool
    verifier_criterion_sha256: str | None
    repo_verification_required: bool
    verifier_criterion_rejected: bool
    tool_calls_used: int
    touched_paths: tuple[str, ...]
    file_effects_complete: bool
    max_files_touched: int | None
    deadline_seconds: int | None
    prior_state_changing: bool
    prior_tool_failure: bool
    postconditions: tuple[Postcondition, ...]
    goal_reference: AutoGoalReference | None = None


def _restored_postconditions(state: RunOperatingState) -> tuple[Postcondition, ...]:
    """The bar the run declared, read back from the criterion it stored.

    Rebuilding it here, not after the claim, keeps a record this version cannot
    re-evaluate a preflight refusal: the run's state, version and history stay
    exactly as they were read.
    """
    from core.postconditions import postcondition_from_record

    restored: list[Postcondition] = []
    for record in state.postconditions or ():
        try:
            restored.append(postcondition_from_record(record.check))
        except (KeyError, ValueError, TypeError):
            # A record this version cannot rebuild means the run's bar cannot be
            # re-evaluated: refuse rather than verify against a smaller one.
            raise DurablePauseRefused("run_state_corrupt") from None
    return tuple(check.with_revision() for check in restored)


def restore_pause(
    state: RunOperatingState, *, goal_proof: ResolvedAutoGoal | None = None
) -> RestoredPause:
    """Rebuild the pending operation and its approval, or refuse.

    The loop continues a pause by dispatching ``pending_calls[0]`` through
    ``gateway.call_approved_once``, which re-checks the exact approval subject.
    That subject is durable only when the pause could be recorded faithfully
    (see ``RunOperatingStateRecorder.record_pause``); everything else is refused
    here, before a single tool runs.
    """
    continuation: RunContinuationState | None = state.continuation
    if continuation is None:
        raise DurablePauseRefused("auto_continuation_unavailable")
    if (
        continuation.schema_version
        not in (CONTINUATION_SCHEMA_VERSION, REFERENCE_CONTINUATION_SCHEMA_VERSION)
        or continuation.history_only
    ):
        # A record from the version that kept references only is history: it can
        # describe the run but cannot name an operation to dispatch.
        raise DurablePauseRefused("resume_version_unsupported")
    goal: str | None
    if continuation.schema_version == REFERENCE_CONTINUATION_SCHEMA_VERSION:
        if (
            type(goal_proof) is not ResolvedAutoGoal
            or goal_proof.reference != continuation.goal_reference
        ):
            raise DurablePauseRefused("auto_goal_source_unavailable")
        goal = goal_proof.text
    else:
        goal = continuation.goal
    if goal is None or continuation.run_id is None:
        raise DurablePauseRefused("auto_continuation_unavailable")
    if len(state.postconditions) < continuation.postconditions_declared:
        # The run bound conditions it could not store: verifying against the
        # records that happen to be there would silently shrink its bar.
        raise DurablePauseRefused("resume_postconditions_unavailable")
    postconditions = _restored_postconditions(state)
    if continuation.started_at is None or continuation.deadline_seconds is None:
        # Without both facts the run's original runtime budget cannot be rebuilt,
        # and a fresh one would grant it time it never had. This is a preflight
        # refusal: it happens before the run is transitioned out of recovery.
        raise DurablePauseRefused("resume_deadline_unprovable")
    try:
        datetime.fromisoformat(continuation.started_at)
    except ValueError as exc:
        raise DurablePauseRefused("resume_deadline_unprovable") from exc
    if continuation.claimed:
        # A previous resume claimed this pause before dispatching. The operation it
        # would replay may already have run, so it is never dispatched twice.
        raise DurablePauseRefused("resume_already_claimed")
    if continuation.pending_calls_remaining > 0:
        # The model emitted more calls after the paused one; they were not kept,
        # so continuing would silently drop part of the batch.
        raise DurablePauseRefused("resume_batch_unavailable")
    call = continuation.paused_call
    if call is None:
        raise DurablePauseRefused("resume_subject_unavailable")
    if call.request_json is None:
        # Withheld on purpose (credential-shaped arguments, a live workspace
        # binding, or an oversized subject): dispatching anything else would be
        # a different operation than the one the human was asked to approve.
        raise DurablePauseRefused("resume_subject_unavailable")
    if state.approvals and state.approvals[-1].decision != "pending":
        raise DurablePauseRefused("resume_approval_not_pending")
    try:
        subject = json.loads(call.request_json)
    except json.JSONDecodeError as exc:
        raise DurablePauseRefused("run_state_corrupt") from exc
    if not isinstance(subject, dict) or set(subject) != {"name", "args"}:
        raise DurablePauseRefused("run_state_corrupt")
    if subject["name"] != call.tool or not isinstance(subject["args"], dict):
        raise DurablePauseRefused("run_state_corrupt")
    if call.category is None:
        raise DurablePauseRefused("resume_subject_unavailable")
    try:
        approval = ApprovalRequest(
            category=cast("ApprovalCategory", call.category),
            required_categories=[
                cast("ApprovalCategory", item) for item in call.required_categories
            ],
            prompt=ApprovalPrompt(
                what=call.prompt_what,
                why=call.prompt_why,
                risk=call.prompt_risk,
                changes=[],
            ),
            tool=call.tool,
            details={},
            session_id=call.session_id,
            request_json=call.request_json,
            user_auth_attempt_id=call.user_auth_attempt_id,
        )
    except Exception as exc:  # noqa: BLE001 - a malformed category is a refusal
        raise DurablePauseRefused("run_state_corrupt") from exc
    return RestoredPause(
        goal=goal,
        goal_reference=continuation.goal_reference,
        run_id=continuation.run_id,
        runtime_root=continuation.runtime_root,
        started_at=continuation.started_at,
        call_id=call.call_id,
        tool=call.tool,
        arguments=dict(cast("dict[str, object]", subject["args"])),
        approval=approval,
        iteration=continuation.iteration,
        max_iterations=continuation.max_iterations,
        max_tool_calls=continuation.max_tool_calls,
        max_model_tokens=continuation.max_model_tokens,
        model_usage=continuation.model_usage,
        prior_effects=continuation.prior_effects,
        verifier_criterion_sha256=continuation.verifier_criterion_sha256,
        repo_verification_required=continuation.repo_verification_required,
        verifier_criterion_rejected=continuation.verifier_criterion_rejected,
        tool_calls_used=continuation.tool_calls_used,
        touched_paths=continuation.touched_paths,
        file_effects_complete=continuation.file_effects_complete,
        max_files_touched=continuation.max_files_touched,
        deadline_seconds=continuation.deadline_seconds,
        prior_state_changing=continuation.prior_state_changing,
        prior_tool_failure=continuation.prior_tool_failure,
        postconditions=postconditions,
    )
