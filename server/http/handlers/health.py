from __future__ import annotations

import re
from pathlib import Path

from aiohttp import web

from server.http.common.responses import json_response
from server.version import VERSION, build_sha

_WORKSPACE_STATES = frozenset({"available", "unavailable", "not_configured"})
_CODE_PATTERN = re.compile(r"^[a-z0-9_]{1,64}$")
_SHA_PATTERN = re.compile(r"^[0-9a-fA-F]{7,64}$")


def _public_workspace_execution(startup: object) -> dict[str, str]:
    """The public view of the startup fact: stable codes only.

    /healthz needs no application auth, so nothing free-form leaves the
    process: the state must be a known enum value and step/reason_code
    must be stable machine codes, never messages or paths. An
    unrecognized startup fact is reported as ``unknown`` rather than
    silently treated as healthy.
    """
    # scope=startup is explicit: this is the fact recorded when the
    # process started, not a live probe of the workspace backend.
    # Current readiness is not claimed here; a later backend loss is
    # not visible in /healthz until an authenticated diagnostics
    # surface exists (no expensive probe per public request).
    if not isinstance(startup, dict):
        return {"state": "not_configured", "scope": "startup"}
    state = startup.get("state")
    if not isinstance(state, str) or state not in _WORKSPACE_STATES:
        return {"state": "unknown", "scope": "startup"}
    public = {"state": state, "scope": "startup"}
    for key in ("step", "reason_code"):
        value = startup.get(key)
        if isinstance(value, str) and _CODE_PATTERN.match(value):
            public[key] = value
    return public


def _public_build_sha() -> str | None:
    """Only a hex commit id is published; arbitrary env text is not."""
    raw = build_sha()
    if raw is not None and _SHA_PATTERN.match(raw):
        return raw
    return None


async def handle_health(request: web.Request) -> web.Response:
    """Liveness plus honest readiness in one unauthenticated surface.

    The HTTP status stays 200 while the process serves requests, so
    startup wait loops keep working; the payload ``status`` is ``ok``
    only when every configured component is ready and ``degraded``
    otherwise (UI not built, isolated workspace execution unavailable
    or its startup fact unrecognized). ``not_configured`` workspace
    execution is a legitimate deployment choice, not a failure.
    The workspace component is a startup qualification only
    (``workspace_execution.scope == "startup"``): /healthz does not
    re-probe the backend, so ``status=ok`` does not claim current
    workspace readiness. Consumers that gate a deployment (smoke
    check) read ``status`` with that scope in mind.
    """
    dist_path: Path = request.app["ui_dist_path"]
    ui_built = (dist_path / "index.html").is_file()
    workspace = _public_workspace_execution(request.app.get("workspace_execution_startup"))
    degraded = not ui_built or workspace["state"] in {"unavailable", "unknown"}
    response = json_response(
        {
            "status": "degraded" if degraded else "ok",
            "version": VERSION,
            "build_sha": _public_build_sha(),
            "ui_built": ui_built,
            "checks": {
                "ui": "ok" if ui_built else "unavailable",
                "workspace_execution": workspace["state"],
            },
            "workspace_execution": workspace,
        }
    )
    response.headers["Cache-Control"] = "no-store"
    return response
