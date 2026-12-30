"""Bind synchronous Gateway workers to the application-owned executor loop.

No local tool implementation is used as a fallback; a stale selection or
unqualified device never grants authority. The model cannot select this
adapter, its binding, or its stable operation id.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from shared.executor_protocol import OPERATIONS, ExecutorBinding, refused, result_wire, unknown
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.project_pin import ProjectPin
from shared.task_context import ConnectedTaskAnchor
from shared.task_run import canonical_json, sha256_hex
from shared.workspace_binding import WorkspaceBinding, WorkspaceUnavailable


class ExecutorRouter(Protocol):
    def binding(self, principal_id: str, project_id: str) -> ExecutorBinding | None: ...

    def supports(self, binding: ExecutorBinding, name: str) -> bool: ...

    def criterion_sha256(self, binding: ExecutorBinding) -> str | None: ...

    async def lookup_receipt(
        self,
        binding: ExecutorBinding,
        run_id: str,
        operation_id: str,
    ) -> ToolResult: ...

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

    async def _prove_resume_anchor(
        self,
        anchor: ConnectedTaskAnchor,
        run_id: str,
        receipts: Sequence[dict[str, JSONValue]],
    ) -> WorkspaceBinding:
        binding = self._binding()
        router = self._router
        if (
            router is None
            or binding is None
            or self.pin != anchor.pin
            or self._current_pin() != anchor.pin
            or router.criterion_sha256(binding) != anchor.criterion_sha256
            or not router.supports(binding, "executor_verify")
        ):
            raise WorkspaceUnavailable("Connected task binding or verification criterion changed")
        # Only the trusted durable receipt IDs are queried. No operation args
        # are reconstructed and lookup_receipt is never an execute message.
        for item in receipts:
            if item.get("status") != "observed":
                raise WorkspaceUnavailable("Connected run receipt is unconfirmed")
            name = item.get("tool")
            if name == "capability_lookup":
                # Packaged local docs, no remote effect or receipt.
                continue
            dispatch_id, expected = item.get("dispatch_id"), item.get("result_digest")
            if (
                name not in OPERATIONS
                or not isinstance(dispatch_id, str)
                or not isinstance(expected, str)
            ):
                raise WorkspaceUnavailable("Connected run receipt identity unavailable")
            if self._current_pin() != anchor.pin:
                raise WorkspaceUnavailable("Connected task binding changed")
            result = await router.lookup_receipt(binding, run_id, dispatch_id)
            if (result.meta or {}).get("execution_started", True) is None or sha256_hex(
                canonical_json(result_wire(result))
            ) != expected:
                raise WorkspaceUnavailable("Connected run receipt hash not confirmed")
        if self._current_pin() != anchor.pin or not router.supports(binding, "executor_verify"):
            raise WorkspaceUnavailable("Connected task unavailable after receipt review")
        return self.workspace_binding(self.session_id)

    def prove_resume_anchor(
        self,
        anchor: ConnectedTaskAnchor,
        run_id: str,
        receipts: Sequence[dict[str, JSONValue]],
    ) -> WorkspaceBinding:
        """Prove the persisted anchor on the owning loop with query-only receipts."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop or not self._loop.is_running() or len(receipts) > 256:
            raise WorkspaceUnavailable("Connected recovery proof unavailable")
        coro = self._prove_resume_anchor(anchor, run_id, receipts)
        try:
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        except RuntimeError as exc:
            coro.close()
            raise WorkspaceUnavailable("Connected recovery proof unavailable") from exc
        try:
            return future.result(timeout=45)
        except Exception as exc:
            future.cancel()  # query-only; no execution is cancelled or replayed
            raise WorkspaceUnavailable("Connected recovery proof unavailable") from exc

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

    async def _invoke_with_receipt_wait(
        self,
        request: ToolRequest,
        run_id: str,
        operation_id: str,
        *,
        deadline: float,
        aborted: Callable[[], bool],
    ) -> ToolResult:
        binding = self._binding()
        router = self._router
        # Production router supplies an app-owned, exact one-shot future.
        begin = getattr(router, "begin_receipt_wait", None)
        end = getattr(router, "end_receipt_wait", None)
        if binding is None or router is None or not callable(begin) or not callable(end):
            return await self._invoke(request, run_id, operation_id)
        future: asyncio.Future[ToolResult] | None = begin(
            binding, self.session_id, run_id, operation_id
        )
        if future is None:
            return await self._invoke(request, run_id, operation_id)
        criterion = self.criterion_sha256()
        try:
            if await asyncio.to_thread(aborted) or time.monotonic() >= deadline:
                return refused("executor_run_deadline_or_stop")
            result = await self._invoke(request, run_id, operation_id)
            if (result.meta or {}).get("execution_started", True) is not None:
                return result
            # No query or execute here. Only the explicit owner reconciliation
            # endpoint can deliver a receipt. Bound the live worker by its
            # original deadline as well as a short acknowledgement wait.
            until = min(deadline, time.monotonic() + 120)
            while time.monotonic() < until:
                if (
                    self._current_pin() != self.pin
                    or self._binding() != binding
                    or self.criterion_sha256() != criterion
                    or await asyncio.to_thread(aborted)
                ):
                    return unknown()
                try:
                    receipt = await asyncio.wait_for(
                        asyncio.shield(future), min(0.2, max(0.001, until - time.monotonic()))
                    )
                except TimeoutError:
                    continue
                if (
                    time.monotonic() >= until
                    or self._current_pin() != self.pin
                    or self._binding() != binding
                    or self.criterion_sha256() != criterion
                    or await asyncio.to_thread(aborted)
                ):
                    return unknown()
                # Exact operation identity was verified by authenticated
                # receipt lookup; independently require complete artifact
                # evidence before treating this as a successful continuation.
                metadata = receipt.meta or {}
                if (
                    not receipt.ok
                    or metadata.get("execution_started") is not True
                    or metadata.get("execution_review_required") is True
                    or metadata.get("workspace_changed_paths") != [request.args.get("output_path")]
                    or receipt.data.get("publication") != "artifact_only"
                    or receipt.data.get("profile_sha256") != request.args.get("profile_sha256")
                    or receipt.data.get("command") != request.args.get("command")
                    or receipt.data.get("input_path") != request.args.get("input_path")
                    or receipt.data.get("input_sha256") != request.args.get("expected_input_sha256")
                    or receipt.data.get("output_path") != request.args.get("output_path")
                ):
                    return unknown()
                output = receipt.data.get("output")
                if (
                    not isinstance(output, str)
                    or len(output.encode("utf-8")) > 4096
                    or sha256_hex(output) != receipt.data.get("output_sha256")
                ):
                    return unknown()
                return receipt
            return unknown()
        finally:
            end(binding, self.session_id, run_id, operation_id, future)

    def dispatch_with_receipt_wait(
        self,
        request: ToolRequest,
        *,
        run_id: str,
        operation_id: str,
        deadline: float,
        aborted: Callable[[], bool],
    ) -> ToolResult:
        if request.name != "executor_artifact_run":
            return self.dispatch(request, run_id=run_id, operation_id=operation_id)
        if time.monotonic() >= deadline:
            return refused("executor_run_deadline_expired")
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop or not self._loop.is_running():
            return refused("connected_dispatch_wrong_thread")
        coro = self._invoke_with_receipt_wait(
            request, run_id, operation_id, deadline=deadline, aborted=aborted
        )
        try:
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        except RuntimeError:
            coro.close()
            return unknown()
        try:
            return future.result(timeout=min(195, max(1, deadline - time.monotonic()) + 1))
        except Exception:
            future.cancel()
            return unknown()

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
            return future.result(timeout=75 if request.name == "executor_artifact_run" else 45)
        except Exception:  # uncertain once it was scheduled; never replay
            return unknown()
