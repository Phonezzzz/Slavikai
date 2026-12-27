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

from core.desktop_runtime import DesktopExecutionControl, DesktopRunCoordinator
from server.http.common.chat_cancellation import ChatGenerationAlreadyActive
from server.ui_hub import SessionReplacedError
from shared.models import JSONValue, ToolResult


async def run_manual_desktop_terminal(
    request: web.Request,
    agent: Any,
    *,
    session_id: str,
    principal_id: str,
    incarnation: str,
    args: dict[str, JSONValue],
) -> ToolResult:
    coordinator = request.app["desktop_run_coordinator"]
    control = getattr(agent, "desktop_execution_control", None)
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
                lambda: registry.start_now(session_id=session_id, stream_id=uuid.uuid4().hex),
            )
        except (SessionReplacedError, KeyError, ChatGenerationAlreadyActive):
            return ToolResult.failure("Session changed or already has an active operation.")
        try:
            await hub.publish_generation_snapshot(
                session_id, principal_id=principal_id, expected_incarnation=incarnation
            )
        except (SessionReplacedError, KeyError):
            return ToolResult.failure("Session changed before terminal dispatch.")
        control.bind(generation.token)
        worker = asyncio.create_task(
            asyncio.to_thread(
                agent.call_tool, "desktop_shell", args=args, raw_input="ui:desktop_shell"
            )
        )
        try:
            # Do not release the physical host lease on client disconnect
            # while the thread might still be running a process.
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            generation.token.set()
            try:
                await asyncio.shield(worker)
            except Exception:
                pass  # The cancelled HTTP request cannot deliver a ToolResult.
            raise
    finally:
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
            coordinator.release()
