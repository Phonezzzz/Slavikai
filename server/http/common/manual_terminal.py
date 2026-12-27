"""One owner-initiated Desktop terminal command using the normal typed tool.

The manual command holds the same physical-Desktop lease as agent runs and
registers a cancellable generation, rather than starting an untracked host
process from an HTTP handler. This is not a Sandbox executor or a Host Bridge.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from aiohttp import web

from core.desktop_policy import DesktopApprovalRule
from core.desktop_runtime import DesktopExecutionControl, DesktopRunCoordinator
from server.http.common.chat_cancellation import ChatGenerationAlreadyActive
from server.ui_hub import SessionReplacedError
from shared.models import JSONValue, ToolResult
from shared.workspace_binding import WorkspaceBinding, WorkspaceConflict


async def _run_manual_terminal(
    request: web.Request,
    agent: Any,
    *,
    session_id: str,
    principal_id: str,
    incarnation: str,
    args: dict[str, JSONValue],
    desktop_rules: list[DesktopApprovalRule] | None = None,
    expected_selection: tuple[str, str, str, str] | None = None,
    expected_binding: WorkspaceBinding | None = None,
) -> ToolResult:
    desktop = desktop_rules is not None
    coordinator = request.app["desktop_run_coordinator"] if desktop else None
    control = getattr(agent, "desktop_execution_control", None) if desktop else None
    if desktop:
        if not isinstance(coordinator, DesktopRunCoordinator) or not isinstance(
            control, DesktopExecutionControl
        ):
            return ToolResult.failure("Desktop execution control unavailable.")
        if not coordinator.try_acquire():
            return ToolResult.failure("Desktop is busy with another operation.")
    registry = request.app["chat_cancellation_registry"]
    hub = request.app["ui_hub"]
    generation = None
    try:
        try:
            generation = await hub.run_if_incarnation_current(
                session_id,
                principal_id,
                incarnation,
                lambda: registry.start_now(
                    session_id=session_id, stream_id=uuid.uuid4().hex, manual_terminal=True
                ),
                expected_workspace_selection=expected_selection,
            )
        except WorkspaceConflict:
            return ToolResult.failure(
                "Workspace target changed.", meta={"reason_code": "workspace_conflict"}
            )
        except (SessionReplacedError, KeyError, ChatGenerationAlreadyActive):
            return ToolResult.failure("Session changed or already has an active operation.")
        try:
            await hub.publish_generation_snapshot(
                session_id, principal_id=principal_id, expected_incarnation=incarnation
            )
        except (SessionReplacedError, KeyError):
            return ToolResult.failure("Session changed before terminal dispatch.")

        # Publication above awaits. Recheck and commit dispatch under the
        # incarnation lock: a replacement during publication cannot start
        # the worker. The caller still owns its scoped Agent lock, excluding
        # same-incarnation mode, root and session-security changes.
        def admit_worker() -> asyncio.Task[ToolResult]:
            if control is not None:
                control.bind(generation.token)

            def call() -> ToolResult:
                if generation.token.is_set():
                    return ToolResult.failure("Terminal command cancelled before execution.")
                if not desktop:
                    if expected_binding is not None:
                        owner_result: ToolResult = agent.call_owner_terminal(
                            args=args,
                            cancelled=generation.token.is_set,
                            expected_binding=expected_binding,
                        )
                    else:
                        owner_result = agent.call_owner_terminal(
                            args=args, cancelled=generation.token.is_set
                        )
                    return owner_result
                # Refresh persistent Desktop policy in the worker itself,
                # immediately before Gateway dispatch, so a revocation while
                # the worker was queued is not bypassed by a stale snapshot.
                # Session/once rules belong only to the scoped locked call.
                agent.set_desktop_policy_context(desktop_rules, principal_id)
                if generation.token.is_set():
                    return ToolResult.failure("Desktop command cancelled before execution.")
                result: ToolResult = agent.call_tool(
                    "desktop_shell", args=args, raw_input="ui:desktop_shell"
                )
                return result

            return asyncio.create_task(asyncio.to_thread(call))

        try:
            worker = await hub.run_if_incarnation_current(
                session_id,
                principal_id,
                incarnation,
                admit_worker,
                expected_workspace_selection=expected_selection,
            )
        except WorkspaceConflict:
            return ToolResult.failure(
                "Workspace target changed.", meta={"reason_code": "workspace_conflict"}
            )
        except (SessionReplacedError, KeyError):
            return ToolResult.failure("Session changed before terminal dispatch.")
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            generation.token.set()
            # Even repeated cancellation/disconnect must not release the
            # physical host lease before the blocking worker has settled.
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    generation.token.set()
                except Exception:
                    break
            if not worker.cancelled():
                # Consume the worker exception if it settled with one.
                worker.exception()
            raise
    finally:
        if control is not None:
            control.clear()
        try:
            if generation is not None:
                await registry.finish(generation)
                try:
                    drain = getattr(agent, "drain_computer_events", None)
                    if callable(drain):
                        await hub.append_computer_events(
                            session_id,
                            drain(),
                            principal_id=principal_id,
                            expected_incarnation=incarnation,
                        )
                    await hub.publish_generation_snapshot(
                        session_id, principal_id=principal_id, expected_incarnation=incarnation
                    )
                except (SessionReplacedError, KeyError):
                    pass
        finally:
            if coordinator is not None:
                coordinator.release()


async def run_manual_desktop_terminal(
    request: web.Request,
    agent: Any,
    *,
    session_id: str,
    principal_id: str,
    incarnation: str,
    args: dict[str, JSONValue],
    desktop_rules: list[DesktopApprovalRule],
    expected_selection: tuple[str, str, str, str] | None = None,
) -> ToolResult:
    return await _run_manual_terminal(
        request,
        agent,
        session_id=session_id,
        principal_id=principal_id,
        incarnation=incarnation,
        args=args,
        desktop_rules=desktop_rules,
        expected_selection=expected_selection,
    )


async def run_manual_owner_sandbox_terminal(
    request: web.Request,
    agent: Any,
    *,
    session_id: str,
    principal_id: str,
    incarnation: str,
    args: dict[str, JSONValue],
    expected_selection: tuple[str, str, str, str] | None = None,
    expected_binding: WorkspaceBinding | None = None,
) -> ToolResult:
    """The authenticated Owner + YOLO gate is checked by the HTTP caller and Agent."""
    return await _run_manual_terminal(
        request,
        agent,
        session_id=session_id,
        principal_id=principal_id,
        incarnation=incarnation,
        args=args,
        expected_selection=expected_selection,
        expected_binding=expected_binding,
    )
