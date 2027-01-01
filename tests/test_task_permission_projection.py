"""P0.2: task-bound permission projection from the canonical grant.

Synthetic fixtures only.  The projection must show scope/expiry/
one-time/consumed/revoked honestly, leak no subject identity, and
never relabel session approvals as task permissions.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime

from core.task_permission_projection import project_task_permissions
from shared.task_run import ApprovalGrant, RunState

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
        "run_state": RunState.RUNNING,
        "now": NOW,
    }
    kwargs.update(overrides)
    return project_task_permissions(grant, **kwargs)  # type: ignore[arg-type]


def test_active_grant_projects_safe_task_scoped_fact() -> None:
    projection = _project(_grant())
    assert projection.status == "active" and projection.active
    assert projection.fact is not None
    assert projection.fact.tool == "workspace_write"
    assert projection.fact.required_categories == ("FS_OUTSIDE_WORKSPACE",)
    assert projection.fact.single_use is True
    assert projection.fact.expires_at == "2027-01-01T12:05:00+00:00"
    assert projection.broader_task_permissions == "unknown"
    rendered = json.dumps(projection.to_dict())
    for secret in ("grant-secret-id", "call-secret-id", DIGEST, "b" * 64, "c" * 64):
        assert secret not in rendered


def test_expired_grant_is_not_active() -> None:
    projection = _project(_grant(expires_at="2027-01-01T12:00:00+00:00"))
    assert projection.status == "expired" and not projection.active


def test_consumed_and_revoked_grants_are_not_active() -> None:
    consumed = _project(_grant(consumed_at="2027-01-01T11:55:00+00:00"))
    assert consumed.status == "consumed" and not consumed.active
    revoked = _project(_grant(revoked_at="2027-01-01T11:55:00+00:00"))
    assert revoked.status == "revoked" and not revoked.active


def test_terminal_run_grant_is_not_active() -> None:
    for state in (RunState.COMPLETED, RunState.ABORTED, RunState.ACCEPTED):
        projection = _project(_grant(), run_state=state)
        assert projection.status == "terminal" and not projection.active


def test_foreign_task_or_attempt_grant_projects_nothing() -> None:
    for grant in (_grant(task_run_id="run-2"), _grant(attempt_id="attempt-2")):
        projection = _project(grant)
        assert projection.status == "unknown" and projection.fact is None
        assert "workspace_write" not in json.dumps(projection.to_dict())


def test_absent_grant_is_unknown_not_no_permissions() -> None:
    projection = _project(None)
    assert projection.status == "unknown" and projection.fact is None
    assert projection.broader_task_permissions == "unknown"
