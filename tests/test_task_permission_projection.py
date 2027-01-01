"""P0.2: operation-approval fact, never an active permission.

The grant row exists from ``decision=pending``; projecting it as
active before the owner approves would be a false claim.  Synthetic
fixtures only; no raw identifiers/digests may leak.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime

from core.task_permission_projection import project_operation_approval
from shared.task_run import ApprovalGrant

NOW = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
DIGEST = "a" * 64


def _grant(**overrides: object) -> ApprovalGrant:
    grant = ApprovalGrant(
        grant_id="grant-secret-id",
        task_run_id="run-1",
        attempt_id="attempt-1",
        call_id="call-secret-id",
        tool="workspace_write",
        subject_digest=DIGEST,
        request_sha256="b" * 64,
        continuation_version=3,
        policy_sha256="c" * 64,
        required_categories=("FS_OUTSIDE_WORKSPACE",),
        issued_at="2027-01-01T11:50:00+00:00",
        expires_at="2027-01-01T12:05:00+00:00",
    )
    return replace(grant, **overrides)  # type: ignore[arg-type]


def _project(grant: ApprovalGrant | None, **overrides: object):
    kwargs: dict[str, object] = {
        "task_run_id": "run-1",
        "attempt_id": "attempt-1",
        "continuation_version": 3,
        "call_id": "call-secret-id",
        "tool": "workspace_write",
        "subject_digest": DIGEST,
        "request_sha256": "b" * 64,
        "policy_sha256": "c" * 64,
        "required_categories": ("FS_OUTSIDE_WORKSPACE",),
        "decision": "pending",
        "stop_requested": False,
        "now": NOW,
    }
    kwargs.update(overrides)
    return project_operation_approval(grant, **kwargs)  # type: ignore[arg-type]


def test_pending_grant_is_a_request_not_an_active_permission() -> None:
    projection = _project(_grant())
    assert projection.status == "pending"
    assert projection.tool == "workspace_write"
    assert projection.expires_at == "2027-01-01T12:05:00+00:00"
    assert projection.broader_task_permissions == "unknown"
    rendered = json.dumps(projection.to_dict())
    assert "active" not in rendered
    for secret in ("grant-secret-id", "call-secret-id", DIGEST, "b" * 64, "c" * 64):
        assert secret not in rendered


def test_expired_revoked_consumed_and_stop_states() -> None:
    assert _project(_grant(expires_at="2027-01-01T12:00:00+00:00")).status == "expired"
    assert _project(_grant(revoked_at="2027-01-01T11:55:00+00:00")).status == "revoked"
    assert _project(_grant(consumed_at="2027-01-01T11:55:00+00:00")).status == "consumed"
    assert _project(_grant(), stop_requested=True).status == "stop_requested"


def test_foreign_replaced_or_decided_grant_projects_unknown_without_leaks() -> None:
    cases = [
        _project(_grant(task_run_id="run-2")),
        _project(_grant(attempt_id="attempt-2")),
        _project(_grant(continuation_version=2)),
        _project(_grant(call_id="other-call")),
        _project(_grant(request_sha256="d" * 64)),
        _project(_grant(policy_sha256="d" * 64)),
        _project(_grant(required_categories=("OTHER",))),
        _project(_grant(), decision="approved"),
        _project(_grant(), decision="rejected"),
        _project(None),
    ]
    for projection in cases:
        assert projection.status == "unknown" and projection.tool is None
        assert "workspace_write" not in json.dumps(projection.to_dict())
