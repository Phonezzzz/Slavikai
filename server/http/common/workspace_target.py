"""Client-observed target CAS; a target is a precondition, never authority."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiohttp import web

from core.managed_workspace import ManagedWorkspacePool, WorkspaceAccess
from server.http.common.responses import error_response
from shared.models import JSONValue
from shared.workspace_binding import WorkspaceBinding, WorkspaceConflict, WorkspaceUnavailable


@dataclass(frozen=True)
class ExpectedWorkspaceTarget:
    root_path: str
    incarnation: str
    selection_revision: str
    security_revision: str
    mode: str
    workspace_id: str | None
    revision: str | None
    environment_revision: str | None
    snapshot_sha256: str | None = None

    @property
    def selection(self) -> tuple[str, str, str, str]:
        return (self.incarnation, self.selection_revision, self.security_revision, self.mode)

    def binding(self, principal: str, session: str) -> WorkspaceBinding | None:
        if self.workspace_id is None or self.revision is None:
            return None
        return WorkspaceBinding(
            self.workspace_id, principal, session, self.revision, self.environment_revision
        )

    def to_payload(self) -> dict[str, JSONValue]:
        return {
            "root_path": self.root_path,
            "incarnation": self.incarnation,
            "selection_revision": self.selection_revision,
            "security_revision": self.security_revision,
            "mode": self.mode,
            "workspace_id": self.workspace_id,
            "revision": self.revision,
            "environment_revision": self.environment_revision,
            "snapshot_sha256": self.snapshot_sha256,
        }

    @classmethod
    def parse(cls, raw: object) -> ExpectedWorkspaceTarget:
        keys = {
            "root_path",
            "incarnation",
            "selection_revision",
            "security_revision",
            "mode",
            "workspace_id",
            "revision",
            "environment_revision",
            "snapshot_sha256",
        }
        if not isinstance(raw, dict) or set(raw) != keys:
            raise ValueError("Invalid expected_target fields.")
        for key in ("root_path", "incarnation", "selection_revision", "security_revision", "mode"):
            if not isinstance(raw[key], str) or not raw[key] or len(raw[key]) > 4096:
                raise ValueError("Invalid expected_target field.")
        for key in ("workspace_id", "revision", "environment_revision", "snapshot_sha256"):
            if raw[key] is not None and (
                not isinstance(raw[key], str) or not raw[key] or len(raw[key]) > 128
            ):
                raise ValueError("Invalid expected_target field.")
        if (raw["workspace_id"] is None) != (raw["revision"] is None):
            raise ValueError("Incomplete managed workspace binding.")
        if raw["workspace_id"] is None and (
            raw["environment_revision"] is not None or raw["snapshot_sha256"] is not None
        ):
            raise ValueError("Unexpected unmanaged workspace revision.")
        digest = raw["snapshot_sha256"]
        if digest is not None and (
            len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Invalid workspace snapshot digest.")
        return cls(**raw)


def parse_expected_target(payload: dict[str, Any]) -> ExpectedWorkspaceTarget | None:
    if "expected_target" not in payload:
        return None
    return ExpectedWorkspaceTarget.parse(payload["expected_target"])


def target_refusal() -> web.Response:
    return error_response(
        status=409,
        message="Workspace target changed; refresh and confirm the operation again.",
        error_type="invalid_request_error",
        code="workspace_target_changed",
    )


def current_target(
    request: web.Request,
    root: Path,
    principal: str,
    session: str,
    selection: tuple[str, str, str, str],
    *,
    observed_binding: WorkspaceBinding | None = None,
    snapshot_sha256: str | None = None,
) -> ExpectedWorkspaceTarget:
    pool = request.app.get("managed_workspace_pool")
    binding = None
    if isinstance(pool, ManagedWorkspacePool) and root == pool.expected_root(principal):
        owner = pool.for_principal(principal, create=False)
        if owner.root != root or not pool.owns(principal, owner):
            raise WorkspaceUnavailable("selected managed workspace unavailable")
        staging_pool = request.app.get("workspace_target_staging_pool")
        environment_revision = staging_pool.execution_revision if staging_pool is not None else None
        binding = WorkspaceAccess(owner, principal, session, environment_revision).bind()
    if observed_binding is not None and binding != observed_binding:
        raise WorkspaceConflict("observed workspace revision changed")
    return ExpectedWorkspaceTarget(
        str(root),
        *selection,
        binding.workspace_id if binding is not None else None,
        binding.revision if binding is not None else None,
        binding.environment_revision if binding is not None else None,
        snapshot_sha256,
    )


def verify_target(
    request: web.Request,
    expected: ExpectedWorkspaceTarget,
    root: Path,
    principal: str,
    session: str,
    selection: tuple[str, str, str, str] | None,
) -> bool:
    if selection is None:
        return False
    try:
        # The digest is independently validated on the same captured Git
        # snapshot by GitMutationService, not against mutable UI status.
        return expected == current_target(
            request,
            root,
            principal,
            session,
            selection,
            snapshot_sha256=expected.snapshot_sha256,
        )
    except (OSError, WorkspaceUnavailable):
        return False
