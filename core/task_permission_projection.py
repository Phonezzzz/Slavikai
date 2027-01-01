"""Read-only projection of task-bound permission facts (P0.2).

The only durable, task-bound permission authority in the current
runtime is ``ApprovalGrant`` (``run_approval_grants``): a single-use,
expiring grant for one exact paused operation, bound to
principal/session/task_run/attempt/call/tool/categories and carrying
``consumed_at``/``revoked_at``.  This module projects that fact into
safe, typed display data for a future RunStatusStrip connection.

It deliberately does not project session approval categories or
desktop rules as task permissions: those live in
``SessionApprovalStore`` / the persistent desktop-rules file, are
bound to principal+session (or principal alone), have no expiry and
no task_run binding.  Presenting them as permissions of a specific
task would be a false claim.  For the same reason the projection
reports the broader task permission set as ``unknown``: no unified
task-bound permission set (scope/expiry/revoke for the whole task)
is recorded anywhere; a plan or general settings are not a
permission source.

The projection grants nothing, consumes nothing and carries no raw
arguments, digests, grant/call identifiers or secrets.  A grant
naming a different task or attempt is not projected at all: the
result is ``unknown`` with no leaked fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from shared.task_run import ApprovalGrant, RunState

TaskPermissionStatus = Literal[
    "active",
    "expired",
    "consumed",
    "revoked",
    "terminal",
    "unknown",
]

_TERMINAL_RUN_STATES = frozenset(
    {
        RunState.RESULT_SUBMITTED,
        RunState.ACCEPTED,
        RunState.COMPLETED,
        RunState.ABORTED,
    }
)


@dataclass(frozen=True, slots=True)
class TaskPermissionFact:
    """One safe task-bound permission fact, without subject identity."""

    tool: str
    required_categories: tuple[str, ...]
    single_use: bool
    issued_at: str
    expires_at: str
    consumed_at: str | None
    revoked_at: str | None


@dataclass(frozen=True, slots=True)
class TaskPermissionsProjection:
    """Display facts for one task run; never an authority to execute."""

    task_run_id: str
    status: TaskPermissionStatus
    fact: TaskPermissionFact | None
    # No unified task-bound permission set is recorded; session and
    # desktop approvals must not be relabelled as task permissions.
    broader_task_permissions: Literal["unknown"] = "unknown"

    @property
    def active(self) -> bool:
        return self.status == "active"

    def to_dict(self) -> dict[str, object]:
        fact = self.fact
        return {
            "task_run_id": self.task_run_id,
            "status": self.status,
            "active": self.active,
            "broader_task_permissions": self.broader_task_permissions,
            "fact": None
            if fact is None
            else {
                "tool": fact.tool,
                "required_categories": list(fact.required_categories),
                "single_use": fact.single_use,
                "issued_at": fact.issued_at,
                "expires_at": fact.expires_at,
                "consumed_at": fact.consumed_at,
                "revoked_at": fact.revoked_at,
            },
        }


def _parse_time(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed


def project_task_permissions(
    grant: ApprovalGrant | None,
    *,
    task_run_id: str,
    attempt_id: str,
    run_state: RunState,
    now: datetime | None = None,
) -> TaskPermissionsProjection:
    """Project the grant read for this exact run, or honest unknown.

    ``grant`` must come from the canonical store read in the run's
    own principal/session scope (``TaskRunStore.approval_grant``);
    this function re-checks the task/attempt binding and refuses to
    project a foreign grant.  Absence of a grant is ``unknown``, not
    "no permissions": a run may need no paused-operation grant, and
    session/desktop approvals are outside this projection.
    """
    if grant is None:
        return TaskPermissionsProjection(task_run_id, "unknown", None)
    if grant.task_run_id != task_run_id or grant.attempt_id != attempt_id:
        return TaskPermissionsProjection(task_run_id, "unknown", None)

    fact = TaskPermissionFact(
        tool=grant.tool,
        required_categories=tuple(grant.required_categories),
        single_use=True,
        issued_at=grant.issued_at,
        expires_at=grant.expires_at,
        consumed_at=grant.consumed_at,
        revoked_at=grant.revoked_at,
    )
    if grant.consumed_at is not None:
        status: TaskPermissionStatus = "consumed"
    elif grant.revoked_at is not None:
        status = "revoked"
    elif run_state in _TERMINAL_RUN_STATES:
        status = "terminal"
    else:
        expires_at = _parse_time(grant.expires_at)
        moment = now if now is not None else datetime.now(UTC)
        if expires_at is None or moment.tzinfo is None:
            # A timestamp we cannot prove is not an active permission.
            return TaskPermissionsProjection(task_run_id, "unknown", None)
        status = "expired" if moment >= expires_at else "active"
    return TaskPermissionsProjection(task_run_id, status, fact)
