from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from aiohttp import web

from config.ui_embeddings_settings import UIEmbeddingsSettings
from server.http.common import workspace_index, workspace_paths, workspace_runtime
from server.http.common.key_delegation import KeyAccessContext
from server.ui_hub import UIHub
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.workspace_binding import WorkspaceUnavailable
from tools.workspace_tools import workspace_root_context


@dataclass(frozen=True)
class WorkspaceRuntimeBindings:
    workspace_root_getter: Callable[[], Path]
    load_embeddings_settings_fn: Callable[[], UIEmbeddingsSettings]
    resolve_provider_api_key_fn: Callable[..., str | None]
    index_enabled_env: str
    workspace_index_ignored_dirs: set[str]
    workspace_index_allowed_extensions: set[str]
    workspace_index_max_file_bytes: int
    plan_audit_timeout_seconds: int
    plan_audit_max_total_bytes: int
    plan_audit_max_read_files: int

    def _workspace_root(self) -> Path:
        return self.workspace_root_getter()

    async def workspace_root_for_session(
        self,
        hub: UIHub,
        session_id: str,
        *,
        principal_id: str | None = None,
        target_mode: str | None = None,
    ) -> Path:
        try:
            return await workspace_paths.workspace_root_for_session(
                hub=hub,
                session_id=session_id,
                fallback_root=self._workspace_root(),
                principal_id=principal_id,
                owner_principal_id=hub.legacy_principal_id,
                target_mode=target_mode,
            )
        except WorkspaceUnavailable as exc:
            raise web.HTTPConflict(
                text=json.dumps(
                    {
                        "error": {
                            "code": exc.reason_code,
                            "message": "Workspace недоступен для текущего principal.",
                        }
                    }
                ),
                content_type="application/json",
            ) from exc

    def resolve_workspace_root_candidate(
        self,
        path_raw: str,
        *,
        policy_profile: str,
        workspace_root: Path | None = None,
    ) -> Path:
        return workspace_paths.resolve_workspace_root_candidate(
            path_raw,
            policy_profile=policy_profile,
            workspace_root=workspace_root or self._workspace_root(),
        )

    def index_workspace_root(
        self,
        root: Path,
        *,
        vectors_db_path: Path,
        access: KeyAccessContext,
    ) -> dict[str, JSONValue]:
        return workspace_index.index_workspace_root(
            root=root,
            vectors_db_path=vectors_db_path,
            load_embeddings_settings=self.load_embeddings_settings_fn,
            resolve_provider_api_key=self.resolve_provider_api_key_fn,
            access=access,
            index_enabled_env=self.index_enabled_env,
            ignored_dirs=self.workspace_index_ignored_dirs,
            allowed_extensions=self.workspace_index_allowed_extensions,
            max_file_bytes=self.workspace_index_max_file_bytes,
        )

    def workspace_git_diff(self, root: Path) -> tuple[str, str | None]:
        return workspace_index.workspace_git_diff(root)

    def run_plan_readonly_audit(
        self,
        *,
        root: Path,
        call_tool: Callable[[ToolRequest], ToolResult],
    ) -> tuple[list[dict[str, JSONValue]], dict[str, int]]:
        with workspace_root_context(root):
            return workspace_runtime._run_plan_readonly_audit(
                call_tool=call_tool,
                plan_audit_timeout_seconds=self.plan_audit_timeout_seconds,
                plan_audit_max_total_bytes=self.plan_audit_max_total_bytes,
                plan_audit_max_read_files=self.plan_audit_max_read_files,
            )
