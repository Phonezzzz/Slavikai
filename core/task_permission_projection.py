"""Read-only operation-approval fact for the current Auto pause (P0.2).

The durable ``ApprovalGrant`` row is created together with
``decision=pending``: it is the request that *may* be approved, not an
already issued permission.  This projection therefore never reports
``active``.  It reports only the exact current operation's state --
pending owner decision, expired, revoked, consumed, STOP requested,
or honest ``unknown`` -- after the caller has matched the grant
against the current pause (owner/session scope is enforced by the
store query; run/attempt/continuation version/call/tool/subject/
request/policy/categories are re-checked here).

No raw identifiers, digests, arguments or secrets are projected, and
the broader whole-task permission set stays ``unknown``: no unified
task-bound grant exists, and session/desktop approvals must not be
relabelled as task permissions.  The projection grants, consumes and
replays nothing; Gateway/STOP authority is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from shared.task_run import ApprovalGrant

OperationApprovalStatus = Literal[
    "pending",
    "expired",
    "revoked",
    "consumed",
    "stop_requested",
    "unknown",
]


@dataclass(frozen=True, slots=True)
class OperationApprovalProjection:
    """Safe display fact for one exact paused operation; never authority."""

    status: OperationApprovalStatus
    tool: str | None = None
    required_categories: tuple[str, ...] = ()
    expires_at: str | None = None
    broader_task_permissions: Literal["unknown"] = "unknown"

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "tool": self.tool,
            "required_categories": list(self.required_categories),
            "single_use": True,
            "expires_at": self.expires_at,
            "broader_task_permissions": self.broader_task_permissions,
        }


_UNKNOWN = OperationApprovalProjection("unknown")


def _parse_time(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def project_operation_approval(
    grant: ApprovalGrant | None,
    *,
    task_run_id: str,
    attempt_id: str,
    continuation_version: int,
    call_id: str,
    tool: str,
    subject_digest: str,
    request_sha256: str,
    policy_sha256: str,
    required_categories: tuple[str, ...],
    decision: str,
    stop_requested: bool,
    now: datetime | None = None,
) -> OperationApprovalProjection:
    """Project the grant only if it names this exact current pause.

    Any mismatch (foreign/replaced pause, changed request/policy/
    categories, a decision that is not the pending request) is
    ``unknown`` with no leaked fields.  A matching unconsumed,
    unexpired grant with ``decision=pending`` is ``pending`` -- the
    owner has not approved yet -- never ``active``.
    """
    if grant is None or decision != "pending":
        return _UNKNOWN
    if (
        grant.task_run_id != task_run_id
        or grant.attempt_id != attempt_id
        or grant.continuation_version != continuation_version
        or grant.call_id != call_id
        or grant.tool != tool
        or grant.subject_digest != subject_digest
        or grant.request_sha256 != request_sha256
        or grant.policy_sha256 != policy_sha256
        or tuple(grant.required_categories) != tuple(required_categories)
    ):
        return _UNKNOWN

    def projection(status: OperationApprovalStatus) -> OperationApprovalProjection:
        return OperationApprovalProjection(
            status,
            tool=grant.tool,
            required_categories=tuple(grant.required_categories),
            expires_at=grant.expires_at,
        )

    if grant.consumed_at is not None:
        return projection("consumed")
    if grant.revoked_at is not None:
        return projection("revoked")
    if stop_requested:
        return projection("stop_requested")
    expires_at = _parse_time(grant.expires_at)
    moment = now if now is not None else datetime.now(UTC)
    if expires_at is None or moment.tzinfo is None:
        return _UNKNOWN
    status: OperationApprovalStatus = "expired" if moment >= expires_at else "pending"
    return projection(status)
