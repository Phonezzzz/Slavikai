"""Bounded admission for long handlers after a complete body (E08).

Slices 43-45 bounded each request (head/body deadlines), the
aggregate transport (256 connections, pipelined queue, head bytes)
and the SSE subscriber count.  The handler itself stayed unbounded:
generation (``chat/send``, ``/v1/chat/completions``, plan
draft/execute, decision resume) awaits inline and holds its
connection for the whole run, provider egress (TTS/STT, catalog and
probe calls, model qualification), subprocess/tool runs (workspace
run/terminal-run/index, project commands, git commit hooks) and
whole-file downloads do the same.  One principal may hold 200
sessions, so one principal could occupy most of the 256 connection
slots with long handlers and starve every other surface; the
connection bound does not close this class.

The contract is one admission point, a middleware after the auth
gate and every other gate, so 401/403, the router's typed 404/405,
the effects-disabled 503 and the gate 400s keep their precedence
and codes.  Classification is explicit and closed, mirroring the
effects gate: every registered route is either a long handler
(``LONG_HANDLER_ROUTES``) or it is not (``OTHER_ROUTES``), and the
route-inventory guard test fails on a new unclassified route, so a
new long handler cannot silently inherit the unbounded behaviour.

Budgets mirror the session/folder/subscriber caps: per-principal
16 and instance-wide 64 concurrent long handlers.  The deployment
is a closed owner/member group: a browser holds about six
connections per host, so 16 covers several tabs running parallel
generations plus TTS/STT/probe calls with room, and 64 is a quarter
of the 256 connection bound, leaving the rest for SSE subscribers,
cheap reads, health and static assets even when the long-handler
budget is exhausted.  Refusal is a typed 503
``handler_capacity_exceeded`` before the handler runs -- before any
generation, egress, subprocess or file read starts.  Live handlers
are never evicted and never cut by a deadline: this bounds
concurrency, not duration, and Run/Execution semantics are
untouched.  The slot is released in ``finally``, so completion, an
exception and a client disconnect (cancellation of the handler
task) all free it; the bound is on concurrency, not a quota.

Deliberately outside the class: the SSE streams (bounded by slice
45, not duplicated here), the cancel/STOP routes (``chat/cancel``,
``plan/cancel``, connected recovery STOP -- refusing a cancel at a full budget would trap
the very generations the budget counts), health/diagnostics and
the cheap reads/writes whose work is bounded by the body and
session caps already. The dedicated executor WebSocket has its own
unauthenticated handshake and configured-device limits; it is not
charged for its whole connected lifetime against long handlers.
Handler-level refusals (validation,
missing/foreign session) are answered by the handler when it is
admitted; under an exhausted budget the capacity refusal answers
first, as with the other gates, and reveals nothing about the
resource.  The unconditional owner-only long routes are the one
exception: their 403 is checked before admission, exactly as the
handler's first step would, so ``owner_required`` keeps priority.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiohttp import web

from server.http.common.auth import _require_owner
from server.http.common.responses import error_response
from server.metrics import increment_metric

HANDLER_CAPACITY_CODE = "handler_capacity_exceeded"

# Concurrent long handlers per principal / per serving instance.
# See the module docstring for the sizing against the closed
# owner/member group and the 256-connection bound of slice 44.
MAX_LONG_HANDLERS_PER_PRINCIPAL = 16
MAX_LONG_HANDLERS_TOTAL = 64

# GET routes whose handler does long/expensive work after the head:
# provider catalog egress, the ChatGPT-plan account surface, and
# downloads/export that read or build the whole payload in memory.
# HEAD mirrors GET (aiohttp registers both for add_get).
_LONG_GET_PATHS: frozenset[str] = frozenset(
    {
        "/ui/api/models",
        "/ui/api/chatgpt-plan",
        "/ui/api/sessions/{session_id}/files/download",
        "/ui/api/sessions/{session_id}/artifacts/{artifact_id}/download",
        "/ui/api/sessions/{session_id}/artifacts/download-all",
        "/ui/api/settings/chats/export",
    }
)

# Non-GET long handlers: generation and resume, provider egress and
# host-process starts, tool/subprocess runs, chat import and
# runtime init (which may wait on the agent scope lock).
_LONG_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/v1/chat/completions"),
        ("POST", "/ui/api/chat/send"),
        ("POST", "/ui/api/plan/draft"),
        ("POST", "/ui/api/plan/execute"),
        ("POST", "/ui/api/decision/respond"),
        # Remote receipt lookup can hold the request until the device deadline.
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/reconcile"),
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/clarify"),
        ("POST", "/ui/api/tts/speak"),
        ("POST", "/ui/api/stt/transcribe"),
        ("POST", "/ui/api/provider-instances/probe"),
        ("POST", "/ui/api/provider-instances"),
        ("POST", "/ui/api/session-model"),
        ("POST", "/ui/api/sessions/{session_id}/model/qualify"),
        ("POST", "/ui/api/local/ollama/start"),
        ("POST", "/ui/api/embeddings/download"),
        ("POST", "/ui/api/chatgpt-plan/authorize"),
        ("POST", "/ui/api/chatgpt-plan/disconnect"),
        ("POST", "/ui/api/workspace/run"),
        ("POST", "/ui/api/workspace/terminal/run"),
        ("POST", "/ui/api/workspace/index"),
        ("POST", "/ui/api/tools/project"),
        ("POST", "/ui/api/workspace/git/commit"),
        ("POST", "/ui/api/settings/chats/import"),
        ("POST", "/ui/api/runtime/init"),
    }
)

# Every other GET route: document/static, health and diagnostics,
# the SSE streams (slice 45), and reads bounded by the session/body
# caps.  ``/ui/assets`` exists only when the UI is built.
_OTHER_GET_PATHS: frozenset[str] = frozenset(
    {
        "/",
        "/healthz",
        "/slavik/tool-calls/{trace_id}",
        "/slavik/trace/{trace_id}",
        "/ui",
        "/ui/",
        "/ui/api/auth/status",
        "/ui/api/bridge/effects",
        "/ui/api/chat/events/{session_id}",
        "/ui/api/connected/projects",
        "/ui/api/connected/sessions/{session_id}/runs/{run_id}/clarify",
        "/ui/api/desktop/approvals",
        "/ui/api/diagnostics",
        "/ui/api/embeddings/status",
        "/ui/api/folders",
        "/ui/api/memory/conflicts",
        "/ui/api/memory/items",
        "/ui/api/memory/pinned",
        "/ui/api/metrics",
        "/ui/api/session/paused-model-request",
        "/ui/api/session/security",
        "/ui/api/sessions",
        "/ui/api/sessions/{session_id}",
        "/ui/api/sessions/{session_id}/files",
        "/ui/api/sessions/{session_id}/history",
        "/ui/api/sessions/{session_id}/model/capabilities",
        "/ui/api/sessions/{session_id}/route-options",
        "/ui/api/sessions/{session_id}/output",
        "/ui/api/sessions/{session_id}/runs/recovery",
        "/ui/api/sessions/{session_id}/runs/by-request",
        "/ui/api/sessions/{session_id}/runs/{run_id}/projection",
        "/ui/api/sessions/{session_id}/runs/{run_id}/recovery-evidence",
        "/ui/api/settings",
        "/ui/api/state",
        "/ui/api/status",
        "/ui/api/target-state",
        "/ui/api/terminal",
        "/ui/api/terminal/stream",
        "/ui/api/tool-calls/{trace_id}",
        "/ui/api/trace/{trace_id}",
        "/ui/api/workspace/browse",
        "/ui/api/workspace/file",
        "/ui/api/workspace/git-diff",
        "/ui/api/workspace/git/status",
        "/ui/api/workspace/root",
        "/ui/api/workspace/tree",
        "/ui/assets",
        "/ui/workspace",
        "/v1/models",
        "/workspace",
        # Optional dedicated transport: its handshake and link caps are separate.
        "/executor/v1/connect",
    }
)

# Every other non-GET route: bounded writes, terminal control, and
# the cancel/STOP routes, which must stay admissible at a full
# long-handler budget.
_OTHER_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("DELETE", "/ui/api/desktop/approvals/{rule_id}"),
        ("DELETE", "/ui/api/folders/{folder_id}"),
        ("DELETE", "/ui/api/sessions/{session_id}"),
        ("DELETE", "/ui/api/sessions/{session_id}/messages/last"),
        ("DELETE", "/ui/api/workspace/file"),
        ("PATCH", "/ui/api/desktop/approvals/{rule_id}"),
        ("PATCH", "/ui/api/folders/{folder_id}"),
        ("PATCH", "/ui/api/sessions/{session_id}/title"),
        ("POST", "/slavik/admin/settings/security"),
        ("POST", "/slavik/approve-session"),
        ("POST", "/slavik/feedback"),
        ("POST", "/ui/api/auth/login"),
        ("POST", "/ui/api/auth/logout"),
        ("POST", "/ui/api/chat/cancel"),
        ("POST", "/ui/api/connected/projects/{project_id}/sessions"),
        # A durable STOP fence remains admissible even at a full handler budget.
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/stop"),
        ("POST", "/ui/api/desktop/approvals"),
        ("POST", "/ui/api/desktop/approvals/reset-invalid"),
        ("POST", "/ui/api/feedback"),
        ("POST", "/ui/api/folders"),
        ("POST", "/ui/api/memory/conflicts/resolve"),
        ("POST", "/ui/api/memory/edit/confirm"),
        ("POST", "/ui/api/memory/delete/confirm"),
        ("POST", "/ui/api/memory/delete/preview"),
        ("POST", "/ui/api/memory/pin"),
        ("POST", "/ui/api/memory/triage/apply"),
        ("POST", "/ui/api/memory/triage/preview"),
        ("POST", "/ui/api/memory/triage/undo"),
        ("POST", "/ui/api/memory/unpin"),
        ("POST", "/ui/api/mode"),
        ("POST", "/ui/api/plan/approve"),
        ("POST", "/ui/api/plan/cancel"),
        ("POST", "/ui/api/plan-quota-lock/clear"),
        ("POST", "/ui/api/plan/edit"),
        ("POST", "/ui/api/session/security"),
        ("POST", "/ui/api/sessions"),
        ("POST", "/ui/api/settings"),
        ("POST", "/ui/api/terminal"),
        ("POST", "/ui/api/terminal/close"),
        ("POST", "/ui/api/terminal/input"),
        ("POST", "/ui/api/terminal/resize"),
        ("POST", "/ui/api/workspace/file/create"),
        ("POST", "/ui/api/workspace/file/move"),
        ("POST", "/ui/api/workspace/file/rename"),
        ("POST", "/ui/api/workspace/git/stage"),
        ("POST", "/ui/api/workspace/git/unstage"),
        ("POST", "/ui/api/workspace/patch"),
        ("POST", "/ui/api/workspace/root/select"),
        ("PUT", "/ui/api/sessions/{session_id}/folder"),
        ("PUT", "/ui/api/workspace/file"),
    }
)


def _with_head(paths: frozenset[str]) -> frozenset[tuple[str, str]]:
    return frozenset((method, path) for path in paths for method in ("GET", "HEAD"))


LONG_HANDLER_ROUTES: frozenset[tuple[str, str]] = _LONG_ROUTES | _with_head(_LONG_GET_PATHS)
OTHER_ROUTES: frozenset[tuple[str, str]] = _OTHER_ROUTES | _with_head(_OTHER_GET_PATHS)

# Long routes whose handler unconditionally requires the owner as
# its first step.  The same check runs before admission so a member
# keeps the 403 ``owner_required`` instead of a capacity refusal;
# when admitted, the handler's own check passes unchanged.
OWNER_ONLY_LONG_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/ui/api/tts/speak"),
        ("POST", "/ui/api/stt/transcribe"),
        ("POST", "/ui/api/provider-instances/probe"),
        ("POST", "/ui/api/provider-instances"),
        ("POST", "/ui/api/sessions/{session_id}/model/qualify"),
        ("POST", "/ui/api/local/ollama/start"),
        ("POST", "/ui/api/embeddings/download"),
    }
)


class HandlerAdmission:
    """Concurrency budgets for long handlers, per principal and total.

    ``try_acquire``/``release`` are synchronous and run on the event
    loop (the middleware), so the check-and-increment cannot race
    another admission: there is no await between judging the budget
    and taking the slot, the same atomicity the subscriber hub gets
    from its lock.
    """

    def __init__(
        self,
        *,
        max_per_principal: int = MAX_LONG_HANDLERS_PER_PRINCIPAL,
        max_total: int = MAX_LONG_HANDLERS_TOTAL,
    ) -> None:
        self._max_per_principal = (
            max_per_principal if max_per_principal > 0 else MAX_LONG_HANDLERS_PER_PRINCIPAL
        )
        self._max_total = max_total if max_total > 0 else MAX_LONG_HANDLERS_TOTAL
        self._per_principal: dict[str, int] = {}
        self._total = 0

    @property
    def total(self) -> int:
        return self._total

    def held_by(self, principal_id: str) -> int:
        return self._per_principal.get(principal_id, 0)

    def try_acquire(self, principal_id: str) -> bool:
        if self._total >= self._max_total:
            return False
        if self._per_principal.get(principal_id, 0) >= self._max_per_principal:
            return False
        self._per_principal[principal_id] = self._per_principal.get(principal_id, 0) + 1
        self._total += 1
        return True

    def release(self, principal_id: str) -> None:
        held = self._per_principal.get(principal_id, 0)
        if held <= 0:
            # Releasing a slot never taken is a programmer error at
            # the call site; fail loudly instead of silently
            # widening the budget for everyone else.
            raise RuntimeError("long-handler slot released without admission")
        if held == 1:
            del self._per_principal[principal_id]
        else:
            self._per_principal[principal_id] = held - 1
        self._total -= 1


@web.middleware
async def handler_admission_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Admit long handlers under the budgets; everything else passes.

    Runs last in the middleware chain (after auth, the
    effects-disabled gate and the declared-contract gates), so every
    earlier refusal keeps its status and code, and an unmatched path
    keeps the router's 404/405.  A principal-less request (the local
    bypass shares ``local_unauth``; anything else reaching a long
    route without an identity) counts against one shared bucket, so
    the bound holds even then.
    """
    route = request.match_info.route
    resource = route.resource if route is not None else None
    if resource is None:
        return await handler(request)
    key = (request.method.upper(), resource.canonical)
    if key not in LONG_HANDLER_ROUTES:
        return await handler(request)
    if key in OWNER_ONLY_LONG_ROUTES:
        owner_error = _require_owner(request)
        if owner_error is not None:
            return owner_error
    admission = request.app.get("handler_admission")
    if not isinstance(admission, HandlerAdmission):
        admission = HandlerAdmission()
        request.app["handler_admission"] = admission
    principal_raw = request.get("principal_id")
    principal_id = principal_raw.strip() if isinstance(principal_raw, str) else ""
    if not admission.try_acquire(principal_id):
        increment_metric("request_resource_denials_total", reason="handler_limit")
        return error_response(
            status=503,
            message="Handler capacity exceeded.",
            error_type="configuration_error",
            code=HANDLER_CAPACITY_CODE,
        )
    try:
        return await handler(request)
    finally:
        # Completion, exception and disconnect-cancellation all land
        # here; the slot frees exactly once per admission.
        admission.release(principal_id)
