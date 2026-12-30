"""Typed seam between the single ToolGateway and a pinned connected executor.

This is not a second authority; the Gateway performs its existing policy,
exact approval and durable admission before invoking dispatch. Neither
project selection nor operation IDs are model-supplied.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from shared.models import JSONValue, ToolRequest, ToolResult
from shared.task_context import ConnectedTaskAnchor
from shared.workspace_binding import WorkspaceBinding


class ConnectedGatewayDispatch(Protocol):
    def workspace_binding(self, session_id: str) -> WorkspaceBinding: ...

    def supports(self, tool_name: str) -> bool: ...

    def allows_local(self, tool_name: str) -> bool: ...

    def criterion_sha256(self) -> str | None: ...

    def prove_resume_anchor(
        self,
        anchor: ConnectedTaskAnchor,
        run_id: str,
        receipts: Sequence[dict[str, JSONValue]],
    ) -> WorkspaceBinding: ...

    def dispatch(self, request: ToolRequest, *, run_id: str, operation_id: str) -> ToolResult: ...
