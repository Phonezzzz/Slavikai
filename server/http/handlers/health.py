from __future__ import annotations

from pathlib import Path

from aiohttp import web

from server.http.common.responses import json_response
from server.version import VERSION, build_sha

_WORKSPACE_EXECUTION_FIELDS = ("state", "step", "reason_code")


def _public_workspace_execution(startup: object) -> dict[str, str]:
    """The public view of the startup fact: no raw messages, no paths."""
    if not isinstance(startup, dict):
        return {"state": "not_configured"}
    return {
        key: str(startup[key])
        for key in _WORKSPACE_EXECUTION_FIELDS
        if isinstance(startup.get(key), str)
    } or {"state": "not_configured"}


async def handle_health(request: web.Request) -> web.Response:
    dist_path: Path = request.app["ui_dist_path"]
    return json_response(
        {
            "status": "ok",
            "version": VERSION,
            "build_sha": build_sha(),
            "ui_built": (dist_path / "index.html").is_file(),
            # E04-T04: why isolated execution is missing. Only stable fields:
            # this route needs no application auth, so no exception text.
            "workspace_execution": _public_workspace_execution(
                request.app.get("workspace_execution_startup")
            ),
        }
    )
