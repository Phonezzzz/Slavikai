"""Authenticated project selection for the explicitly configured executor lane."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiohttp import web

from server.connected_executor import ConnectedExecutorRouter
from server.http.common.auth import _request_principal_id
from server.http.common.responses import error_response, json_response
from server.ui_hub import SessionCapacityError, UIHub
from shared.models import JSONValue
from shared.project_pin import ProjectPin


def _refused(status: int, code: str, message: str) -> web.Response:
    return error_response(
        status=status, code=code, message=message, error_type="configuration_error"
    )


@web.middleware
async def connected_only_gate(
    request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
) -> web.StreamResponse:
    if request.app.get("connected_only") is True:
        path = request.path
        # These legacy surfaces resolve physical basement paths or launch local
        # processes. Until a particular route is routed to the device under its
        # own full contract, refuse it rather than substitute the server.
        if (
            path.startswith(
                ("/ui/api/workspace/", "/ui/api/terminal", "/ui/api/desktop/", "/ui/api/plan/")
            )
            or (path.startswith("/ui/api/sessions/") and path.endswith("/files/download"))
            or path
            in {
                "/ui/api/tools/project",
                "/ui/api/settings/chats/import",
                "/ui/api/local/ollama/start",
                "/ui/api/runtime/init",
                "/v1/chat/completions",
            }
        ):
            return _refused(
                409,
                "connected_surface_unavailable",
                "Use the pinned connected project; server-local execution is disabled.",
            )
        if request.method == "DELETE" and path.startswith("/ui/api/sessions/"):
            # Until durable run-target archive/STOP exists, never destroy the
            # only pin that identifies a possibly still-running operation.
            session_id = request.match_info.get("session_id", "")
            principal = _request_principal_id(request)
            hub: UIHub = request.app["ui_hub"]
            if principal and hub.connected_project_pin_now(principal, session_id) is not None:
                return _refused(
                    409,
                    "connected_session_archive_required",
                    "Preserve the project binding until its run is reconciled.",
                )
    return await handler(request)


async def projects(request: web.Request) -> web.Response:
    principal = _request_principal_id(request)
    if not principal:
        return _refused(401, "unauthorized", "Unauthorized.")
    router = request.app.get("connected_executor")
    if not isinstance(router, ConnectedExecutorRouter):
        return json_response(
            {
                "configured": False,
                "connected_only": request.app.get("connected_only") is True,
                "projects": [],
            }
        )
    cards: list[JSONValue] = []
    for binding in router.projects(principal):
        cards.append(
            {
                "project_id": binding.project_id,
                "machine_id": binding.machine_id,
                "binding_id": binding.digest,
                "environment": "local",
                "state": "online" if router.available(binding) else "offline",
                "capabilities": sorted(router.capabilities(binding)),
            }
        )
    return json_response({"configured": True, "connected_only": True, "projects": cards})


async def create_project_session(request: web.Request) -> web.Response:
    principal = _request_principal_id(request)
    if not principal:
        return _refused(401, "unauthorized", "Unauthorized.")
    router = request.app.get("connected_executor")
    if not isinstance(router, ConnectedExecutorRouter):
        return _refused(
            409, "connected_executor_not_configured", "No connected project is configured."
        )
    binding = router.binding(principal, request.match_info.get("project_id", ""))
    if binding is None:
        return _refused(404, "connected_project_not_found", "Connected project not found.")
    hub: UIHub = request.app["ui_hub"]
    try:
        session_id = await hub.create_session(
            principal, connected_pin=ProjectPin(binding.project_id, binding.digest)
        )
    except SessionCapacityError:
        return _refused(503, "session_capacity_exceeded", "Session capacity exceeded.")
    session = await hub.get_session(session_id)
    if session is None:
        return _refused(500, "session_create_failed", "Session creation not confirmed.")
    session["workspace_root"] = None
    response = json_response({"session": session})
    response.headers["X-Slavik-Session"] = session_id
    return response


async def reconcile_run(request: web.Request) -> web.Response:
    from server.connected_run_recovery import reconcile_connected_run

    principal = _request_principal_id(request)
    if not principal:
        return _refused(401, "unauthorized", "Unauthorized.")
    session_id = request.match_info.get("session_id", "")
    run_id = request.match_info.get("run_id", "")
    hub: UIHub = request.app["ui_hub"]
    if hub.connected_project_pin_now(principal, session_id) is None:
        return _refused(404, "connected_project_not_found", "Connected session not found.")
    result = await reconcile_connected_run(
        request.app["task_run_store"],
        hub,
        request.app.get("connected_executor"),
        principal_id=principal,
        session_id=session_id,
        run_id=run_id,
    )
    if result["status"] == "run_unavailable":
        return _refused(404, "run_not_found", "Run not found.")
    return json_response(result, status=409 if result["status"] == "receipt_unconfirmed" else 200)


async def stop_run(request: web.Request) -> web.Response:
    """Explicit scope-bound durable STOP, including after server restart."""
    from server.connected_run_stop import stop_connected_run

    principal = _request_principal_id(request)
    if not principal:
        return _refused(401, "unauthorized", "Unauthorized.")
    session_id = request.match_info.get("session_id", "")
    run_id = request.match_info.get("run_id", "")
    hub: UIHub = request.app["ui_hub"]
    if hub.connected_project_pin_now(principal, session_id) is None:
        return _refused(404, "connected_project_not_found", "Connected session not found.")
    result = await stop_connected_run(
        request.app["task_run_store"],
        hub,
        request.app.get("connected_executor"),
        principal_id=principal,
        session_id=session_id,
        run_id=run_id,
    )
    if result.reason == "connected_run_scope_unavailable":
        return _refused(404, "run_not_found", "Run not found.")
    return json_response({"session_id": session_id, "run_stop": result.to_payload()})
