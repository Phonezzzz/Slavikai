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

import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Protocol, cast
from uuid import uuid4

from core.run_contract import run_policy_state
from core.run_outcome import RunOutcome, run_outcome_state
from core.task_run_storage import TaskStateContractChangeRefusedError
from shared.task_run import (
    APPROVAL_GRANT_TTL_SECONDS,
    CONTINUATION_SCHEMA_VERSION,
    MAX_PENDING_SUBJECT_BYTES,
    MAX_TASK_STATE_GOAL_CHARS,
    ApprovalGrant,
    PausedCallFacts,
    PendingSubject,
    RunApprovalState,
    RunContinuationState,
    RunOutcomeState,
    RunPolicyState,
    RunPostconditionRecord,
    RunScope,
    TaskGoalSource,
    TaskStage,
    TaskStateProjection,
    TaskStateProjectionStatus,
    TaskUpdateSource,
    canonical_json,
    sha256_hex,
    task_original_ref,
)

if TYPE_CHECKING:
    from collections.abc import Sequence as _Sequence

    from core.approval_policy import ApprovalRequest
    from core.postconditions import Postcondition
    from core.run_contract import RunPolicy
    from core.tool_loop import ToolLoopContinuation
    from shared.tool_capture import CaptureBinding
    from shared.workspace_binding import WorkspaceBinding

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


def _pending_subject(pending: object, *, call: object | None = None) -> PendingSubject:
    """Bind a pause to its exact subject: the tool and the arguments asked about.

    The digest covers what the user is being asked to approve. Approval
    ``details`` are a summary (a path, a category) and two different calls of
    the same tool can share them, so the trusted pending call's arguments are
    hashed when the loop carried them; otherwise the request's own JSON is.
    Only the hash is stored — arguments never enter the record.
    """
    from core.approval_policy import ApprovalRequest
    from core.user_auth import UserAuthRequest

    if isinstance(pending, ApprovalRequest):
        payload: dict[str, object] = {
            "tool": pending.tool,
            "categories": list(pending.required_categories),
        }
        if call is not None:
            payload["call"] = {
                "name": getattr(call, "name", ""),
                "arguments": getattr(call, "arguments", {}),
            }
        elif pending.request_json is not None:
            payload["request"] = pending.request_json
        else:
            payload["details"] = pending.details
        digest = sha256_hex(canonical_json(payload))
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


_MAX_ARGUMENT_CHARS = 256
# A stored argument must be one token: paths, ids, names and bare URLs pass, while
# a command line with its switches, quoting and redirections does not. The keys
# below are refused whatever their value.
_COMMAND_ARGUMENT_KEYS = frozenset(
    {"command", "commands", "cmd", "argv", "script", "shell", "code", "source", "snippet"}
)
_ARGUMENT_TOKEN = re.compile(r"[\w./:@+~-]{1,256}")
# What this record is allowed to keep, as a reviewed policy rather than a guess
# about a tool's schema: a string argument is storable only when its name is on
# this list and its value is one bounded token. Numbers and booleans are storable
# when the tool declares them. Everything else is kept as a digest only.
_DURABLE_ARGUMENT_NAMES = frozenset({"path", "file", "name", "id"})
_CONTENT_ARGUMENT_KEYS = frozenset(
    {"content", "patch", "text", "data", "body", "new_text", "old_text"}
)
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)\b[a-z0-9_]*"
    r"(?:password|passwd|secret|token|api[_-]?key|private[_-]?key)"
    r"[a-z0-9_]*\s*[:=]\s*\S"
)
_SENSITIVE_ARGUMENT_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "cookie",
        "credentials",
        "password",
        "passwd",
        "private_key",
        "secret",
        "token",
    }
)


def _looks_sensitive(arguments: object) -> bool:
    """Whether the call's arguments must not be written to the record.

    Key-based and deliberately narrow: the record is readable by anything that
    can read the store, so an argument that names a credential is withheld and
    the paused run then refuses replay instead of leaking it.
    """
    stack: list[object] = [arguments]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                if isinstance(key, str):
                    normalised = key.strip().lower()
                    if normalised in _SENSITIVE_ARGUMENT_KEYS:
                        return True
                    if normalised in _CONTENT_ARGUMENT_KEYS and value not in (None, "", (), [], {}):
                        # Free-form file content is not a credential by name and
                        # can hold one anyway: the record keeps metadata only.
                        return True
                stack.append(value)
        elif isinstance(item, list | tuple):
            stack.extend(item)
        elif isinstance(item, str) and (
            item.startswith("Bearer ") or _CREDENTIAL_ASSIGNMENT.search(item)
        ):
            return True
    return False


def _project_arguments(arguments: object, schema: object) -> dict[str, object] | None:
    """The call's arguments if they can be stored verbatim, else ``None``.

    A projection that drops anything cannot be dispatched faithfully, so the only
    durable subject is the exact one: every argument must be declared by the
    tool's own schema and be a bounded scalar, and no argument may name or carry
    a credential, file content or a command line. Anything else is withheld and
    the pause refuses replay instead of storing it.
    """
    if arguments is None or arguments == {}:
        return {}
    if not isinstance(arguments, dict):
        return None
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict):
        return None
    projected: dict[str, object] = {}
    for key, value in arguments.items():
        if not isinstance(key, str) or key not in properties:
            return None
        normalised = key.strip().lower()
        if normalised in _SENSITIVE_ARGUMENT_KEYS | _CONTENT_ARGUMENT_KEYS | _COMMAND_ARGUMENT_KEYS:
            return None
        if isinstance(value, str):
            # A string is stored only under the reviewed storage policy: an
            # allowed name, one bounded token, no shell syntax and no assignment.
            if normalised not in _DURABLE_ARGUMENT_NAMES:
                return None
            if _ARGUMENT_TOKEN.fullmatch(value) is None or "=" in value:
                return None
        elif type(value) not in (int, float, bool):
            return None
        projected[key] = value
    return projected


def _paused_call_facts(
    request: ApprovalRequest,
    call: object | None,
    *,
    schema: object = None,
    connected_binding: WorkspaceBinding | None = None,
) -> PausedCallFacts | None:
    """The pending operation as durable facts, or the facts of its refusal.

    ``request_json`` is stored only when the call can be re-dispatched after a
    restart: the exact subject, small enough to keep, free of credential-shaped
    arguments and not bound to a live workspace binding. Otherwise the digest
    and the categories stay durable and recovery refuses — the pause is still
    recorded, it is just not replayable.
    """
    subject = request.request_json
    if subject is None:
        from core.approval_policy import ApprovalRequest as _ApprovalRequest

        if not isinstance(request, _ApprovalRequest):  # pragma: no cover - typed above
            return None
        details = request.details
        subject = canonical_json({"name": request.tool, "args": details.get("arguments", details)})
    if call is None:
        call_id = str(request.request_json or "")
        tool = request.tool
        arguments: object = None
    else:
        call_id = str(getattr(call, "id", "") or "")
        tool = str(getattr(call, "name", request.tool) or request.tool)
        arguments = getattr(call, "arguments", None)
    projected = _project_arguments(arguments, schema if schema is not None else None)
    # What is stored is exactly the projection that was checked, serialized the
    # way the gateway compares approvals. A stored string that differs from the
    # approved snapshot is not replayable: the record keeps only its digest.
    stored_subject = (
        json.dumps({"name": tool, "args": projected}, sort_keys=True, allow_nan=False)
        if projected is not None
        else None
    )
    replayable = (
        bool(call_id)
        and (
            request.workspace_binding is None
            or (connected_binding is not None and request.workspace_binding == connected_binding)
        )
        and projected is not None
        and projected == (arguments or {})
        and stored_subject == subject
        and len(stored_subject.encode("utf-8")) <= MAX_PENDING_SUBJECT_BYTES
        and not _looks_sensitive(projected)
    )
    return PausedCallFacts(
        call_id=call_id or tool,
        tool=tool,
        request_json=stored_subject if replayable else None,
        request_sha256=sha256_hex(stored_subject if replayable and stored_subject else "null"),
        required_categories=tuple(str(item) for item in request.required_categories),
        session_id=request.session_id,
        category=str(request.category) if request.category is not None else None,
        user_auth_attempt_id=request.user_auth_attempt_id,
        # The prompt is free text built from the call and may quote its
        # arguments; the record keeps only the typed facts it is rebuilt from.
        prompt_what="",
        prompt_why="",
        prompt_risk="",
    )


class RunOperatingStateRecorder:
    """Writes one run's operating state; never raises into the run."""

    def __init__(
        self,
        store: OperatingStateStore,
        scope: RunScope,
        run_id: str,
        *,
        run_attempt_id: str = "",
        task_id: str | None = None,
        task_revision: int | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._store = store
        self._scope = scope
        self._run_id = run_id
        self._run_attempt_id = run_attempt_id
        self._task_id = task_id
        self._task_revision = task_revision
        self._log = logger or _log
        self._policy_recorded = False
        self._policy_sha256: str | None = None
        self._outcome_recorded = False
        self._task_projection_status: TaskStateProjectionStatus | None = None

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
            run_attempt_id=binding.run.attempt_id,
            task_id=binding.run.task_id,
            task_revision=binding.run.task_revision,
        )

    def record_policy(self, policy: RunPolicy | None) -> bool:
        """Fix the policy hash of the run that is starting (once per run).

        Returns ``True`` only when the fact is recorded (or was already), so a
        caller can pin the hash it actually stored and retry after a failure.
        """
        if self._policy_recorded or policy is None:
            return self._policy_recorded
        # An unrecorded policy stays unrecorded so a later frame can retry;
        # only a write that landed pins the hash the caller keeps. The hash is
        # also the scope a later approval grant is bound to.
        policy_state = run_policy_state(policy)
        self._policy_recorded = self._write(
            "policy",
            lambda: self._store.record_policy(self._scope, self._run_id, policy_state),
        )
        if self._policy_recorded:
            self._policy_sha256 = policy_state.sha256
        return self._policy_recorded

    def record_postconditions(self, postconditions: Sequence[Postcondition]) -> None:
        """Store the bound bar itself, not a name that recovery cannot resolve.

        Only the checks that can be kept without forbidden data are stored
        (§9-N3): a check whose criterion cannot be projected safely (a
        non-canonical command line, expected file content) is withheld here
        and the run continues — recording never stops a run. The bar is then
        short, and resume refuses it (``resume_postconditions_unavailable``)
        instead of verifying against a smaller one.
        """
        from core.postconditions import UnstorablePostconditionError, postcondition_record

        records: list[RunPostconditionRecord] = []
        for check in postconditions:
            try:
                records.append(postcondition_record(check))
            except UnstorablePostconditionError as exc:
                self._log.warning(
                    "postcondition withheld from RunState (%s): %s",
                    check.kind.value,
                    exc,
                )
        self._write(
            "postconditions",
            lambda: self._store.record_postconditions(self._scope, self._run_id, tuple(records)),
        )

    @property
    def task_projection_status(self) -> TaskStateProjectionStatus | None:
        """Availability of the durable goal projection after the last attempt.

        ``None`` means no attempt was made. A failed or refused write is never
        reported as an active projection; the canonical task revision stays
        authoritative and unchanged.
        """
        return self._task_projection_status

    def _task_state_identity(self) -> tuple[str, int] | None:
        if self._task_id is None or self._task_revision is None:
            return None
        return self._task_id, self._task_revision

    @staticmethod
    def _goal_excerpt(goal: str) -> str:
        """Bounded honest excerpt; the full original stays in task_revisions."""
        excerpt = goal.strip()[:MAX_TASK_STATE_GOAL_CHARS].rstrip()
        if not excerpt:
            raise TaskStateContractChangeRefusedError("task_state: canonical goal excerpt is empty")
        return excerpt

    def record_task_projection(self) -> bool:
        """Record the first projection from the scoped canonical task revision.

        Goal text is read through the store's narrow scoped revision API, never
        from a frame local or a model summary. Criteria and constraints stay
        empty because they are not extracted yet. A stored projection from a
        different canonical revision is refused with a typed error instead of
        substituting a stale goal. Returns ``True`` only when a row was written.
        A failed or refused write is reported through ``task_projection_status``
        as unavailable; the canonical task revision is only read, never changed.
        """
        writer = getattr(self._store, "record_task_state", None)
        goal_reader = getattr(self._store, "task_revision_goal", None)
        state_reader = getattr(self._store, "run_state", None)
        if not callable(writer) or not callable(goal_reader) or not callable(state_reader):
            self._task_projection_status = TaskStateProjectionStatus.UNAVAILABLE
            self._log.warning(
                "task state projection not recorded: store has no task_state reader/writer"
            )
            return False
        identity = self._task_state_identity()
        if identity is None:
            self._task_projection_status = TaskStateProjectionStatus.UNAVAILABLE
            raise TaskStateContractChangeRefusedError(
                "task_state: task identity is required to record the projection"
            )
        task_id, task_revision = identity
        try:
            goal = goal_reader(self._scope, task_id, task_revision)
            original_ref = task_original_ref(task_id, task_revision)
            existing = state_reader(self._scope, self._run_id).task_state
            if existing is not None:
                if existing.original_ref != original_ref:
                    raise TaskStateContractChangeRefusedError(
                        "task_state: stored projection belongs to another task revision"
                    )
                self._task_projection_status = TaskStateProjectionStatus.AVAILABLE
                return False
            projection = TaskStateProjection(
                revision=1,
                goal=self._goal_excerpt(goal),
                goal_source=TaskGoalSource.TASK_REVISION,
                criteria=(),
                constraints=(),
                stages=(),
                original_ref=original_ref,
                goal_is_excerpt=True,
            )
            writer(
                self._scope,
                self._run_id,
                projection,
                expected_revision=0,
                update_source=TaskUpdateSource.RUNTIME,
            )
        except Exception:
            self._task_projection_status = TaskStateProjectionStatus.UNAVAILABLE
            raise
        self._task_projection_status = TaskStateProjectionStatus.AVAILABLE
        return True

    def record_task_stages(self, stages: Sequence[TaskStage]) -> int:
        """Change only stages of the current projection through the CAS path.

        Contract fields are copied from the stored projection unchanged; there
        is no parameter to set goal, criteria, constraints or references. The
        store enforces the expected revision and keeps terminal stages closed.
        """
        writer = getattr(self._store, "record_task_state", None)
        state_reader = getattr(self._store, "run_state", None)
        if not callable(writer) or not callable(state_reader):
            raise TaskStateContractChangeRefusedError("task_state: store has no task_state writer")
        current = state_reader(self._scope, self._run_id).task_state
        if current is None:
            raise TaskStateContractChangeRefusedError(
                "task_state: projection must exist before a stage update"
            )
        identity = self._task_state_identity()
        if identity is not None and current.original_ref != task_original_ref(*identity):
            raise TaskStateContractChangeRefusedError(
                "task_state: stored projection belongs to another task revision"
            )
        projection = replace(current, revision=current.revision + 1, stages=tuple(stages))
        return int(
            writer(
                self._scope,
                self._run_id,
                projection,
                expected_revision=current.revision,
                update_source=TaskUpdateSource.RUNTIME,
            )
        )

    def record_pause(
        self,
        continuation: ToolLoopContinuation,
        request: ApprovalRequest,
        *,
        goal: str | None = None,
        run_id: str | None = None,
        runtime_root: str | None = None,
        started_at: str | None = None,
        prior_effects: bool = False,
        verifier_criterion_sha256: str | None = None,
        repo_verification_required: bool = False,
        verifier_criterion_rejected: bool = False,
        tool_calls_used: int = 0,
        pending_calls_remaining: int = 0,
        max_files_touched: int | None = None,
        touched_paths: tuple[str, ...] = (),
        file_effects_complete: bool = True,
        deadline_seconds: int | None = None,
        postconditions_declared: int = 0,
        prior_state_changing: bool = False,
        prior_tool_failure: bool = False,
        arguments_schema: object = None,
        connected_binding: WorkspaceBinding | None = None,
    ) -> None:
        """Record a pause: the continuation facts and the pending approval.

        v2 carries the pending operation itself (its exact approval subject when
        it is safe to keep) plus the frame facts the run started with, so a
        restarted process can rebuild the pause without the process that made
        it. With a full store the continuation, pending approval and grant are
        one transaction; without a grant the replayable call is withheld.
        """
        from core.approval_policy import ApprovalRequest as _ApprovalRequest

        pending_call = continuation.pending_calls[0] if continuation.pending_calls else None
        subject: PendingSubject | None = None
        paused_call: PausedCallFacts | None = None
        try:
            subject = _pending_subject(continuation.approval, call=pending_call)
            # Only an approval pause is replayable: a manual user-auth pause
            # continues through its own attempt, not through a tool dispatch.
            paused_call = (
                _paused_call_facts(
                    request,
                    pending_call,
                    schema=arguments_schema,
                    connected_binding=connected_binding,
                )
                if isinstance(request, _ApprovalRequest)
                else None
            )
            usage = continuation.model_usage
            state = RunContinuationState(
                schema_version=CONTINUATION_SCHEMA_VERSION,
                pending_subject=subject,
                # Capture ids live in the capture store, keyed by this run; the
                # continuation record binds the pause, it does not copy them.
                operation_ids=(),
                observation_ids=(),
                next_step=continuation.iteration,
                goal=goal,
                run_id=run_id,
                runtime_root=runtime_root,
                started_at=started_at,
                iteration=max(continuation.iteration, 1),
                max_iterations=max(continuation.max_iterations, 1),
                max_tool_calls=continuation.max_tool_calls,
                max_model_tokens=continuation.max_model_tokens,
                model_usage=(
                    (
                        usage.started_calls,
                        usage.reported_calls,
                        usage.unknown_calls,
                        usage.reported_sum.prompt_tokens,
                        usage.reported_sum.completion_tokens,
                        usage.reported_sum.total_tokens,
                    )
                    if usage is not None
                    else None
                ),
                prior_effects=prior_effects or bool(continuation.executed),
                verifier_criterion_sha256=verifier_criterion_sha256,
                repo_verification_required=repo_verification_required,
                verifier_criterion_rejected=verifier_criterion_rejected,
                tool_calls_used=tool_calls_used,
                pending_calls_remaining=pending_calls_remaining,
                max_files_touched=max_files_touched,
                touched_paths=touched_paths,
                file_effects_complete=file_effects_complete,
                deadline_seconds=deadline_seconds,
                postconditions_declared=postconditions_declared,
                prior_state_changing=prior_state_changing,
                prior_tool_failure=prior_tool_failure,
                paused_call=paused_call,
            )
        except Exception as exc:  # noqa: BLE001 - recording never stops a run
            self._log.warning("run state not recorded (continuation): %s", exc)
            return

        try:
            if subject is None:
                subject = _pending_subject(request, call=pending_call)
            approval = RunApprovalState(
                subject=subject,
                decision="pending",
                recorded_at=_now(),
            )
        except Exception as exc:  # noqa: BLE001 - recording never stops a run
            self._log.warning("run state not recorded (approval): %s", exc)
            return

        policy_sha256 = self._policy_sha256
        if policy_sha256 is None:
            # A restarted process records a new pause without replaying the
            # start policy write. The run's own durable policy is the same
            # authority the resume will compare against.
            reader = getattr(self._store, "run_state", None)
            if callable(reader):
                try:
                    durable = reader(self._scope, self._run_id)
                except Exception as exc:  # noqa: BLE001 - no proof, no grant
                    self._log.warning("approval grant policy unavailable: %s", exc)
                else:
                    if durable is not None and durable.policy is not None:
                        policy_sha256 = durable.policy.sha256

        grant: ApprovalGrant | None = None
        if isinstance(request, _ApprovalRequest):
            if paused_call is not None and policy_sha256 is not None and self._run_attempt_id:
                issued_at = datetime.now(UTC)
                try:
                    grant = ApprovalGrant(
                        grant_id=uuid4().hex,
                        task_run_id=self._run_id,
                        attempt_id=self._run_attempt_id,
                        call_id=paused_call.call_id,
                        tool=paused_call.tool,
                        subject_digest=approval.subject.digest,
                        request_sha256=paused_call.request_sha256,
                        # The store assigns the revision in the same transaction
                        # that writes the continuation.
                        continuation_version=1,
                        policy_sha256=policy_sha256,
                        required_categories=paused_call.required_categories,
                        issued_at=issued_at.isoformat(),
                        expires_at=(
                            issued_at + timedelta(seconds=APPROVAL_GRANT_TTL_SECONDS)
                        ).isoformat(),
                    )
                except Exception as exc:  # noqa: BLE001 - recording never stops a run
                    self._log.warning("run state not recorded (approval grant): %s", exc)
                    return
            else:
                # No grant means no safe replay. Keep the human pause visible,
                # but withhold the operation so a restart refuses it instead of
                # presenting a pause that can never be authorized.
                state = replace(state, paused_call=None)

        atomic_writer = getattr(self._store, "record_pause_with_grant", None)
        if callable(atomic_writer):
            self._write(
                "pause",
                lambda: atomic_writer(
                    self._scope,
                    self._run_id,
                    continuation=state,
                    approval=approval,
                    grant=grant,
                ),
            )
            return

        # Capture-only stores have no transactional pause writer. They are not
        # the production durable store; keep the best-effort writes, but never
        # make an approval pause replayable without a grant.
        continuation_version: int | None = None
        try:
            continuation_version = self._store.record_continuation(self._scope, self._run_id, state)
        except Exception as exc:  # noqa: BLE001 - recording never stops a run
            self._log.warning("run state not recorded (continuation): %s", exc)
        if continuation_version is None:
            return
        self._write(
            "approval",
            lambda: self._store.record_approvals(self._scope, self._run_id, (approval,)),
        )
        grant_writer = getattr(self._store, "record_approval_grant", None)
        if grant is not None and callable(grant_writer):
            stored_grant = replace(grant, continuation_version=continuation_version)
            self._write(
                "approval grant",
                lambda: grant_writer(self._scope, self._run_id, stored_grant),
            )

    def note_policy_change(self, *, pinned: str, current: str) -> None:
        """A resumed frame runs under a different policy than it started with.

        The pinned hash stays the run's recorded policy: replacing it would
        claim the run always ran this way, and enforcing the mismatch is the
        recovery slice (E05-T05), not a silent rewrite here.
        """
        self._log.warning(
            "run %s resumed under a changed policy (pinned=%s current=%s)",
            self._run_id,
            pinned,
            current,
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

    def _write(self, what: str, action: Callable[[], object]) -> bool:
        try:
            action()
        except Exception as exc:  # noqa: BLE001 - recording never stops a run; the fact is logged
            self._log.warning("run state not recorded (%s): %s", what, exc)
            return False
        return True
