"""Bind synchronous Gateway workers to the application-owned executor loop.

No local tool implementation is used as a fallback; a stale selection or
unqualified device never grants authority. The model cannot select this
adapter, its binding, or its stable operation id.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Protocol

from shared.executor_protocol import ExecutorBinding, refused, unknown
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.project_pin import ProjectPin
from shared.workspace_binding import WorkspaceBinding, WorkspaceUnavailable


class ExecutorRouter(Protocol):
    def binding(self, principal_id: str, project_id: str) -> ExecutorBinding | None: ...

    def supports(self, binding: ExecutorBinding, name: str) -> bool: ...

    def criterion_sha256(self, binding: ExecutorBinding) -> str | None: ...

    async def dispatch(
        self,
        binding: ExecutorBinding,
        run_id: str,
        operation_id: str,
        name: str,
        args: dict[str, JSONValue],
        *,
        file_limit: int | None = None,
    ) -> ToolResult: ...


class ConnectedSessionDispatch:
    def __init__(
        self,
        *,
        principal_id: str,
        session_id: str,
        pin: ProjectPin | None,
        router: ExecutorRouter | None,
        loop: asyncio.AbstractEventLoop,
        current_pin: Callable[[], ProjectPin | None],
    ) -> None:
        self.principal_id = principal_id
        self.session_id = session_id
        self.pin = pin
        self._router = router
        self._loop = loop
        self._current_pin = current_pin

    def _binding(self) -> ExecutorBinding | None:
        if self.pin is None or self._router is None:
            return None
        binding = self._router.binding(self.principal_id, self.pin.project_id)
        if binding is None or binding.digest != self.pin.binding_id:
            return None
        return binding

    def workspace_binding(self, session_id: str) -> WorkspaceBinding:
        if session_id != self.session_id or (binding := self._binding()) is None:
            raise WorkspaceUnavailable("Connected project binding is unavailable")
        return WorkspaceBinding(
            workspace_id=binding.digest,
            principal_id=self.principal_id,
            session_id=self.session_id,
            revision=binding.digest,
            environment_revision=binding.generation,
        )

    def supports(self, tool_name: str) -> bool:
        # Publication/availability hint; authoritative dispatch repeats it on
        # the loop with the current pin. An absent capability is never local.
        binding = self._binding()
        return (
            binding is not None
            and self._router is not None
            and self._router.supports(binding, tool_name)
        )

    def criterion_sha256(self) -> str | None:
        binding = self._binding()
        return (
            self._router.criterion_sha256(binding)
            if self._router is not None and binding is not None
            else None
        )

    def allows_local(self, tool_name: str) -> bool:
        # The packaged documentation catalogue is not an execution lane.
        return tool_name == "capability_lookup"

    async def _invoke(self, request: ToolRequest, run_id: str, operation_id: str) -> ToolResult:
        binding = self._binding()
        router = self._router
        if (
            binding is None
            or router is None
            or self.pin is None
            or self._current_pin() != self.pin
            or not router.supports(binding, request.name)
        ):
            return refused("connected_project_unavailable")
        if request.workspace_binding != self.workspace_binding(self.session_id):
            return refused("connected_project_binding_mismatch")
        budget = request.workspace_file_budget
        return await router.dispatch(
            binding,
            run_id,
            operation_id,
            request.name,
            request.args,
            file_limit=budget.limit if budget is not None else None,
        )

    def dispatch(self, request: ToolRequest, *, run_id: str, operation_id: str) -> ToolResult:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        # A synchronous worker must never block the application event loop.
        if running is self._loop or not self._loop.is_running():
            return refused("connected_dispatch_wrong_thread")
        if not run_id or not operation_id:
            return refused("connected_dispatch_admission_missing")
        coro = self._invoke(request, run_id, operation_id)
        try:
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        except RuntimeError:
            coro.close()
            return refused("connected_dispatch_unavailable")
        try:
            return future.result(timeout=45)
        except Exception:  # uncertain once it was scheduled; never replay
            return unknown()
