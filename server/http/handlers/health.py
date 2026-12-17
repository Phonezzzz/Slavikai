from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from aiohttp import web

from server.http.common.auth import _require_verified_owner
from server.http.common.browser_state import (
    REASON_UNAVAILABLE,
    BrowserStateReader,
    unknown_browser_state,
)
from server.http.common.desktop_health import (
    DesktopHealthReader,
    not_configured,
)
from server.http.common.desktop_health import (
    effects_disabled as desktop_effects_disabled,
)
from server.http.common.host_diag import HostDiagReader
from server.http.common.host_diag import (
    effects_disabled as host_diag_effects_disabled,
)
from server.http.common.host_diag import (
    not_configured as host_diag_not_configured,
)
from server.http.common.host_processes import HostProcessesReader
from server.http.common.host_processes import (
    effects_disabled as host_processes_effects_disabled,
)
from server.http.common.host_processes import (
    not_configured as host_processes_not_configured,
)
from server.http.common.request_identity import RequestIdentity
from server.http.common.responses import json_response
from server.metrics import increment_metric, metrics_snapshot
from server.observability import log_event
from server.version import VERSION, build_sha
from shared.models import JSONValue

logger = logging.getLogger("SlavikAI.HttpAPI")

_WORKSPACE_STATES = frozenset({"available", "unavailable", "not_configured", "unknown"})
_CODE_PATTERN = re.compile(r"^[a-z0-9_]{1,64}$")
_SHA_PATTERN = re.compile(r"^[0-9a-fA-F]{7,64}$")


def _public_workspace_execution(startup: object, *, scope: str = "startup") -> dict[str, str]:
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
    # not visible in /healthz (no expensive probe per public
    # request) - the owner diagnostics surface probes current state.
    if not isinstance(startup, dict):
        return {"state": "not_configured", "scope": scope}
    state = startup.get("state")
    if not isinstance(state, str) or state not in _WORKSPACE_STATES:
        return {"state": "unknown", "scope": scope}
    public = {"state": state, "scope": scope}
    for key in ("step", "reason_code"):
        value = startup.get(key)
        if isinstance(value, str) and _CODE_PATTERN.match(value):
            public[key] = value
    return public


def _sanitized_build_sha() -> str | None:
    """Only a hex commit id is reported; arbitrary env text is not.

    Diagnostics-only: the unauthenticated /healthz payload carries
    neither version nor build_sha, so an anonymous caller cannot
    fingerprint the deployed build.
    """
    raw = build_sha()
    if raw is not None and _SHA_PATTERN.match(raw):
        return raw
    return None


_PROBE_TIMEOUT_SECONDS = 50.0


def _log_probe_unknown(reason_code: str, *, exc_info: bool = False) -> None:
    log_event(
        logger,
        logging.WARNING,
        "diagnostics.probe_unknown",
        "Current workspace readiness probe did not produce a fact",
        component="workspace_execution",
        state="unknown",
        reason_code=reason_code,
        exc_info=exc_info,
    )


async def _current_workspace_execution(request: web.Request) -> dict[str, str]:
    """Run the app-registered current-readiness probe, fail-closed.

    The probe re-qualifies the workspace backend at request time; it
    is registered by app construction (``workspace_execution_probe``)
    because only construction knows the configured state root,
    profile and staging pool. Absent probe, probe failure and probe
    timeout all report ``unknown`` with a stable reason code; raw
    exception text never leaves the process.
    """
    probe = request.app.get("workspace_execution_probe")
    if not callable(probe):
        _log_probe_unknown("probe_unavailable")
        return {"state": "unknown", "scope": "current", "reason_code": "probe_unavailable"}
    # Single-flight before the executor: concurrent diagnostics
    # requests share one in-flight probe task instead of each
    # occupying a worker thread waiting on the probe lock (DOT P2
    # 2026-12-14). Waiters bound their own wait; a timed-out waiter
    # reports unknown and does not publish the unfinished result.
    task = request.app.get("_workspace_execution_probe_task")
    if not isinstance(task, asyncio.Task) or task.done():
        task = asyncio.ensure_future(asyncio.to_thread(cast("Callable[[], object]", probe)))
        request.app["_workspace_execution_probe_task"] = task
    try:
        result = await asyncio.wait_for(
            asyncio.shield(task),
            timeout=_PROBE_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        _log_probe_unknown("probe_timeout")
        return {"state": "unknown", "scope": "current", "reason_code": "probe_timeout"}
    except Exception:  # noqa: BLE001 - diagnostics must fail closed, not 500
        _log_probe_unknown("probe_failed", exc_info=True)
        return {"state": "unknown", "scope": "current", "reason_code": "probe_failed"}
    if not isinstance(result, dict):
        _log_probe_unknown("probe_failed")
        return {"state": "unknown", "scope": "current", "reason_code": "probe_failed"}
    return _public_workspace_execution(result, scope="current")


def _effects_state(request: web.Request) -> dict[str, str]:
    """Stable effects-mode code for health/diagnostics (E08).

    Only the mode itself leaves the process: no env value, no path,
    no principal. ``disabled`` is the restored-state verification
    boot; anything else is the normal ``enabled`` boot.
    """
    return {"state": "disabled" if request.app.get("effects_disabled") else "enabled"}


async def _desktop_bridge_health(
    request: web.Request, identity: RequestIdentity
) -> dict[str, JSONValue]:
    """Desktop-bridge health for the authenticated diagnostics surface.

    ``host_bridge.desktop.unconfirmed_stop_count`` is how many desktop
    kills the daemon still holds as possibly-live trees. It is
    observability only: no gate, no status change. The reader sends one
    ``host.desktop.health`` call through the effect-journal client, and
    every unreadable answer stays ``unknown`` with a null counter — a
    lost answer or a malformed field is never reported as 0.
    """
    if request.app.get("effects_disabled"):
        # The bridge is not called in the verification boot; the
        # counter is unknown, never reported as clean.
        return desktop_effects_disabled().to_payload()
    reader = request.app.get("desktop_health_reader")
    if not isinstance(reader, DesktopHealthReader):
        return not_configured().to_payload()
    outcome = await reader.read(principal_id=identity.principal_id)
    return outcome.to_payload()


async def _host_processes(request: web.Request, identity: RequestIdentity) -> dict[str, JSONValue]:
    """Principal-scoped host-process summary for diagnostics.

    The server-side consumer of ``host.diag.process_list`` (E03-T11
    residual): the envelope principal is the calling verified owner,
    ``scope="all"`` is never sent and no run_id is given, so the
    daemon answers exactly the caller's records. Only counters leave
    the process (total, truncated flag, per-state counts); an
    unreadable answer is ``unknown`` with null counters, never 0.
    Observability only: no status, check or decision reads it.
    """
    if request.app.get("effects_disabled"):
        # The bridge is not called in the verification boot; the
        # summary is unknown, never reported as empty.
        return host_processes_effects_disabled().to_payload()
    reader = request.app.get("host_processes_reader")
    if not isinstance(reader, HostProcessesReader):
        return host_processes_not_configured().to_payload()
    outcome = await reader.read(principal_id=identity.principal_id)
    return outcome.to_payload()


async def _host_diag(
    request: web.Request, identity: RequestIdentity
) -> dict[str, dict[str, JSONValue]]:
    """Service/disk/host summaries for diagnostics (E03-T11 residual).

    The server-side consumer of the remaining ``host.diag.*``
    capabilities: allowlist summaries only (stable codes, counters
    and measurements; no hostname, pid, unit name, root id, path or
    principal id), each section independently ``unknown`` with null
    values when its answer is unreadable. Observability only: no
    status, check or decision reads them.
    """
    if request.app.get("effects_disabled"):
        # The bridge is not called in the verification boot; the
        # summaries are unknown, never reported as empty.
        return host_diag_effects_disabled()
    reader = request.app.get("host_diag_reader")
    if not isinstance(reader, HostDiagReader):
        return host_diag_not_configured()
    return await reader.read(principal_id=identity.principal_id)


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
    effects = _effects_state(request)
    # An effects-disabled verification boot is live but not ready
    # for normal traffic: degraded, so deployment gates do not
    # mistake it for a serving instance.
    degraded = (
        not ui_built
        or workspace["state"] in {"unavailable", "unknown"}
        or effects["state"] == "disabled"
    )
    increment_metric("health_observations_total", status="degraded" if degraded else "ok")
    # No version/build_sha here: this surface is unauthenticated and
    # must not fingerprint the deployed build. Both fields live on
    # the owner-only diagnostics surface below.
    response = json_response(
        {
            "status": "degraded" if degraded else "ok",
            "ui_built": ui_built,
            "checks": {
                "ui": "ok" if ui_built else "unavailable",
                "workspace_execution": workspace["state"],
                "effects": effects["state"],
            },
            "workspace_execution": workspace,
            "effects": effects,
        }
    )
    response.headers["Cache-Control"] = "no-store"
    return response


async def handle_ui_diagnostics(request: web.Request) -> web.Response:
    """Authenticated detailed diagnostics: current workspace readiness.

    Owner-only and verified-identity-only: the local bypass is not a
    verified identity, so it does not unlock this surface even though
    it carries the owner role elsewhere. Unlike /healthz, the
    workspace component here is probed at request time
    (``scope == "current"``) alongside the startup fact, so a backend
    lost after startup is visible. Only stable codes leave the
    process: no paths, messages, argv, env, principal ids or emails.
    A probe that is absent, fails or times out is ``unknown``, never
    a silent ok.
    """
    identity, denial = _require_verified_owner(request)
    if denial is not None:
        return denial
    assert identity is not None
    dist_path: Path = request.app["ui_dist_path"]
    ui_built = (dist_path / "index.html").is_file()
    startup = _public_workspace_execution(request.app.get("workspace_execution_startup"))
    effects = _effects_state(request)
    if effects["state"] == "disabled":
        # No qualification subprocess in the verification boot:
        # current readiness is unknown with the stable mode code.
        current = {
            "state": "unknown",
            "scope": "current",
            "step": "effects_disabled",
            "reason_code": "effects_disabled",
        }
    else:
        current = await _current_workspace_execution(request)
    _count_diagnostics_outcome(current)
    degraded = (
        not ui_built
        or current["state"] in {"unavailable", "unknown"}
        or effects["state"] == "disabled"
    )
    response = json_response(
        {
            "status": "degraded" if degraded else "ok",
            "version": VERSION,
            "build_sha": _sanitized_build_sha(),
            "ui_built": ui_built,
            "checks": {
                "ui": "ok" if ui_built else "unavailable",
                "workspace_execution": current["state"],
                "effects": effects["state"],
            },
            "effects": effects,
            "workspace_execution": {
                "startup": startup,
                "current": current,
            },
            # Observability only: this field never changes status or
            # checks. It is read at request time, like the probe, and
            # an unreadable counter is unknown with a null value.
            "host_bridge": {
                "desktop": await _desktop_bridge_health(request, identity),
                "host_processes": await _host_processes(request, identity),
                **await _host_diag(request, identity),
            },
            "auth": {"role": identity.role, "method": identity.auth_method},
        }
    )
    response.headers["Cache-Control"] = "no-store"
    return response


def _browser_state(request: web.Request, identity: RequestIdentity) -> dict[str, JSONValue]:
    """Browser session/lease fact for the caller's own profile.

    Read-only projection merged from the live ``BrowserService``
    instances (``BrowserStateReader``): the read creates no session,
    takes no lease and launches no browser, and it is scoped to the
    caller's principal, so a foreign session is indistinguishable
    from an absent one. An absent reader is explicit unknown, never
    an invented clean state.
    """
    reader = request.app.get("browser_state_reader")
    if not isinstance(reader, BrowserStateReader):
        return unknown_browser_state(profile_class=identity.role, reason=REASON_UNAVAILABLE)
    return reader.read(principal_id=identity.principal_id, profile_class=identity.role)


async def handle_ui_target_state(request: web.Request) -> web.Response:
    """Honest browser/bridge target state for the computer environment.

    Verified-owner-only, the same boundary as diagnostics: the facts
    describe the owner host and the owner's browser profile, and the
    local bypass is not a verified identity, so it does not unlock
    this surface even though it carries the owner role elsewhere.
    Members and automation get an explicit denial and the UI asserts
    nothing for them; the denial happens before any bridge or
    browser read. The bridge part is the existing read-only
    stop-registry read (``DesktopHealthReader``, no doctor, no
    spawn) stamped with the server read time so the UI can show
    freshness and mark the fact stale instead of presenting an old
    answer as current. A known read proves the daemon answered that
    registry read; it does not prove desktop control readiness or
    capabilities, and the UI wording must not claim more.

    The browser part is the read-only session/lease projection for
    the caller's own profile (seam:
    ``docs/refinement/interaction-e06-browser-state-seam.md``):
    present/absent/unknown session and lease state, scoped to this
    process — the profile flock is never probed by a read.
    """
    identity, denial = _require_verified_owner(request)
    if denial is not None:
        return denial
    assert identity is not None
    bridge = await _desktop_bridge_health(request, identity)
    bridge["read_at"] = datetime.now(UTC).isoformat()
    browser = _browser_state(request, identity)
    response = json_response({"ok": True, "bridge": bridge, "browser": browser})
    response.headers["Cache-Control"] = "no-store"
    return response


def _count_diagnostics_outcome(current: dict[str, str]) -> None:
    """Count one diagnostics request outcome (waiters included).

    The outcome label is derived only from the already-sanitized
    public state/reason_code pair, so cardinality stays closed.
    """
    state = current["state"]
    if state == "unknown":
        reason = current.get("reason_code")
        outcome = f"unknown_{reason}" if reason else "unknown"
    else:
        outcome = state
    increment_metric("diagnostics_outcomes_total", outcome=outcome)


async def handle_ui_metrics(request: web.Request) -> web.Response:
    """Bounded process metrics behind the diagnostics boundary.

    Same owner + verified-identity gate as /ui/api/diagnostics:
    counters describe auth denials and readiness outcomes, which is
    operator information, not public. The payload is the closed
    registry snapshot (stable names/labels only, no principal, run
    or session identifiers) with explicit process scope: counters
    reset on restart and are not durable totals.
    """
    _identity, denial = _require_verified_owner(request)
    if denial is not None:
        return denial
    response = json_response(metrics_snapshot())
    response.headers["Cache-Control"] = "no-store"
    return response
