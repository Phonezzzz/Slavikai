"""Effects-disabled boot gate (E08): one classification boundary.

With ``SLAVIK_EFFECTS_DISABLED=true`` the server boots for restored
state verification: read surfaces serve, every mutation/effect route
is refused with a typed ``503 effects_disabled`` before any handler
runs -- no state write, no provider egress, no subprocess/bridge/
browser spawn can start from a refused request.

The classification is explicit and closed: every registered route
must appear in exactly one of ``READ_ROUTES`` / ``EFFECT_ROUTES``
(the route-inventory guard test fails otherwise, so a new route
cannot silently inherit either behaviour). A matched route missing
from the registry is refused fail-closed; an unmatched path keeps
the router's 404/405 (no handler exists to produce an effect).

Classification is by observed handler behaviour, not by HTTP verb
alone: a few GET routes are effects (provider catalog egress probe,
Agent/memory-store construction) and are refused, while the GET
routes that auto-create a UI session in normal mode stay reads
because the read-only UI hub refuses creation/pruning in this mode
(see ``UIHub(read_only=True)``). There are no WebSocket routes; the
SSE streams are reads over already-restored state.

Auth runs before this gate (middleware order in ``create_app``), so
the mode never widens an auth boundary: unauthenticated callers get
the same 401 as in a normal boot, members/local bypass gain no new
surface, and diagnostics/metrics keep their verified-owner gate.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiohttp import web

from server.http.common.responses import error_response
from server.metrics import increment_metric

EFFECTS_DISABLED_CODE = "effects_disabled"

# (method, canonical path) pairs that only read already-restored
# state: no write, no egress, no spawn. HEAD mirrors GET (aiohttp
# registers both for add_get) and is derived below.
_READ_GET_ROUTES: frozenset[str] = frozenset(
    {
        "/healthz",
        "/ui/api/auth/status",
        "/v1/models",
        "/slavik/trace/{trace_id}",
        "/slavik/tool-calls/{trace_id}",
        "/",
        "/workspace",
        "/ui",
        "/ui/",
        "/ui/workspace",
        "/ui/assets",
        "/ui/api/status",
        "/ui/api/diagnostics",
        "/ui/api/target-state",
        "/ui/api/metrics",
        "/ui/api/bridge/effects",
        "/ui/api/trace/{trace_id}",
        "/ui/api/tool-calls/{trace_id}",
        "/ui/api/state",
        "/ui/api/settings",
        "/ui/api/embeddings/status",
        "/ui/api/settings/chats/export",
        "/ui/api/sessions/{session_id}/model/capabilities",
        "/ui/api/sessions/{session_id}/route-options",
        "/ui/api/folders",
        "/ui/api/sessions",
        "/ui/api/connected/projects",
        "/ui/api/connected/sessions/{session_id}/runs/{run_id}/clarify",
        "/ui/api/sessions/{session_id}/runs/recovery",
        "/ui/api/sessions/{session_id}/runs/by-request",
        "/ui/api/sessions/{session_id}/runs/{run_id}/recovery-evidence",
        "/ui/api/sessions/{session_id}/runs/{run_id}/projection",
        "/ui/api/sessions/{session_id}",
        "/ui/api/sessions/{session_id}/history",
        "/ui/api/sessions/{session_id}/output",
        "/ui/api/sessions/{session_id}/files",
        "/ui/api/desktop/approvals",
        "/ui/api/sessions/{session_id}/files/download",
        "/ui/api/sessions/{session_id}/artifacts/download-all",
        "/ui/api/sessions/{session_id}/artifacts/{artifact_id}/download",
        "/ui/api/session/paused-model-request",
        "/ui/api/session/security",
        "/ui/api/workspace/root",
        "/ui/api/workspace/git-diff",
        "/ui/api/workspace/browse",
        "/ui/api/workspace/git/status",
        "/ui/api/workspace/tree",
        "/ui/api/workspace/file",
        "/ui/api/terminal",
        "/ui/api/terminal/stream",
        "/ui/api/chat/events/{session_id}",
    }
)

# GET routes that are effects despite the verb: provider catalog
# egress probing, Agent construction (memory DB/tool wiring), memory
# store construction, and the ChatGPT-plan account surface (the plan
# object is not even constructed in this mode).
_EFFECT_GET_ROUTES: frozenset[str] = frozenset(
    {
        "/ui/api/chatgpt-plan",
        "/ui/api/models",
        "/ui/api/memory/items",
        "/ui/api/memory/conflicts",
        "/ui/api/memory/pinned",
    }
)

# Every non-GET route is a mutation/effect: chat send/cancel, plan
# and decision flow, settings/provider writes, session/folder
# create/delete/import, workspace git/file writes and command runs,
# terminal control, desktop approval writes, memory writes, TTS/STT
# egress, embeddings download, auth cookie login/logout, and the
# /v1 + /slavik/* automation mutations.
_EFFECT_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/ui/api/auth/login"),
        ("POST", "/ui/api/auth/logout"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/slavik/feedback"),
        ("POST", "/slavik/approve-session"),
        ("POST", "/slavik/admin/settings/security"),
        ("POST", "/ui/api/feedback"),
        ("POST", "/ui/api/mode"),
        ("POST", "/ui/api/runtime/init"),
        ("POST", "/ui/api/plan/draft"),
        ("POST", "/ui/api/plan/approve"),
        ("POST", "/ui/api/plan/edit"),
        ("POST", "/ui/api/plan/execute"),
        ("POST", "/ui/api/plan/cancel"),
        ("POST", "/ui/api/settings"),
        ("POST", "/ui/api/chatgpt-plan/authorize"),
        ("POST", "/ui/api/chatgpt-plan/disconnect"),
        ("POST", "/ui/api/provider-instances/probe"),
        ("POST", "/ui/api/provider-instances"),
        ("POST", "/ui/api/embeddings/download"),
        ("POST", "/ui/api/memory/delete/preview"),
        ("POST", "/ui/api/memory/edit/confirm"),
        ("POST", "/ui/api/memory/delete/confirm"),
        ("POST", "/ui/api/memory/pin"),
        ("POST", "/ui/api/memory/unpin"),
        ("POST", "/ui/api/memory/conflicts/resolve"),
        ("POST", "/ui/api/memory/triage/preview"),
        ("POST", "/ui/api/memory/triage/apply"),
        ("POST", "/ui/api/memory/triage/undo"),
        ("POST", "/ui/api/tts/speak"),
        ("POST", "/ui/api/stt/transcribe"),
        ("POST", "/ui/api/settings/chats/import"),
        ("POST", "/ui/api/sessions/{session_id}/model/qualify"),
        ("POST", "/ui/api/local/ollama/start"),
        ("POST", "/ui/api/folders"),
        ("PATCH", "/ui/api/folders/{folder_id}"),
        ("DELETE", "/ui/api/folders/{folder_id}"),
        ("POST", "/ui/api/sessions"),
        ("POST", "/ui/api/connected/projects/{project_id}/sessions"),
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/reconcile"),
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/stop"),
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/clarify"),
        ("DELETE", "/ui/api/sessions/{session_id}/messages/last"),
        ("POST", "/ui/api/decision/respond"),
        ("POST", "/ui/api/desktop/approvals"),
        ("POST", "/ui/api/desktop/approvals/reset-invalid"),
        ("PATCH", "/ui/api/desktop/approvals/{rule_id}"),
        ("DELETE", "/ui/api/desktop/approvals/{rule_id}"),
        ("DELETE", "/ui/api/sessions/{session_id}"),
        ("PATCH", "/ui/api/sessions/{session_id}/title"),
        ("PUT", "/ui/api/sessions/{session_id}/folder"),
        ("POST", "/ui/api/session-model"),
        ("POST", "/ui/api/plan-quota-lock/clear"),
        ("POST", "/ui/api/session/security"),
        ("POST", "/ui/api/workspace/root/select"),
        ("POST", "/ui/api/workspace/index"),
        ("POST", "/ui/api/workspace/git/stage"),
        ("POST", "/ui/api/workspace/git/unstage"),
        ("POST", "/ui/api/workspace/git/commit"),
        ("PUT", "/ui/api/workspace/file"),
        ("POST", "/ui/api/workspace/file/create"),
        ("POST", "/ui/api/workspace/file/rename"),
        ("POST", "/ui/api/workspace/file/move"),
        ("DELETE", "/ui/api/workspace/file"),
        ("POST", "/ui/api/workspace/patch"),
        ("POST", "/ui/api/workspace/run"),
        ("POST", "/ui/api/workspace/terminal/run"),
        ("POST", "/ui/api/terminal"),
        ("POST", "/ui/api/terminal/input"),
        ("POST", "/ui/api/terminal/resize"),
        ("POST", "/ui/api/terminal/close"),
        ("POST", "/ui/api/chat/send"),
        ("POST", "/ui/api/chat/cancel"),
        ("POST", "/ui/api/tools/project"),
    }
)


def _with_head(paths: frozenset[str]) -> frozenset[tuple[str, str]]:
    return frozenset((method, path) for path in paths for method in ("GET", "HEAD"))


READ_ROUTES: frozenset[tuple[str, str]] = _with_head(_READ_GET_ROUTES)
EFFECT_ROUTES: frozenset[tuple[str, str]] = _EFFECT_ROUTES | _with_head(_EFFECT_GET_ROUTES)


def classify_route(method: str, canonical_path: str) -> str | None:
    """``"read"``, ``"effect"``, or None when unclassified."""
    key = (method.upper(), canonical_path)
    if key in READ_ROUTES:
        return "read"
    if key in EFFECT_ROUTES:
        return "effect"
    return None


def _surface(path: str) -> str:
    if path.startswith("/ui/api/"):
        return "ui_api"
    if path.startswith(("/v1/", "/slavik/")):
        return "automation"
    return "other"


@web.middleware
async def effects_disabled_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Refuse effect routes before the handler when effects are off.

    Runs after the auth gate: identity is resolved (and refused)
    exactly as in a normal boot, and only an authenticated mutation
    reaches this refusal. Unmatched paths pass through to the
    router's 404/405; a matched but unclassified route fails closed.
    """
    if not request.app.get("effects_disabled"):
        return await handler(request)
    route = request.match_info.route
    resource = route.resource if route is not None else None
    if resource is None:
        return await handler(request)
    if classify_route(request.method, resource.canonical) == "read":
        return await handler(request)
    increment_metric("effects_disabled_denials_total", surface=_surface(request.path))
    return error_response(
        status=503,
        message=(
            "Effects are disabled for restored-state verification; "
            "this operation is refused and nothing was changed."
        ),
        error_type="configuration_error",
        code=EFFECTS_DISABLED_CODE,
    )
