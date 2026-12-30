"""Capture the server-owned immutable connected project at durable admission."""

from aiohttp import web

from server.ui_hub import UIHub
from shared.task_context import ConnectedTaskAnchor
from shared.task_run import RunScope


def connected_task_anchor(request: web.Request, scope: RunScope) -> ConnectedTaskAnchor | None:
    if request.app.get("connected_only") is not True:
        return None
    hub: UIHub = request.app["ui_hub"]
    pin = hub.connected_project_pin_now(scope.principal_id, scope.session_id)
    router = request.app.get("connected_executor")
    if pin is None or router is None:
        return None
    binding = router.binding(scope.principal_id, pin.project_id)
    if binding is None or binding.digest != pin.binding_id:
        return None
    criterion = router.criterion_sha256(binding)
    if criterion is None:
        return None
    return ConnectedTaskAnchor(pin, criterion)
