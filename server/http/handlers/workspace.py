from __future__ import annotations

import asyncio
import hashlib
import logging
import shlex
from pathlib import Path

from aiohttp import web

from config.tools_config import DEFAULT_TOOLS_STATE
from core.approval_policy import ApprovalCategory, ApprovalRequired
from core.managed_workspace import ManagedWorkspacePool
from server import http_api as api
from server.http.common.auth import (
    _key_access_for_request,
    _owner_principal_id,
    _request_identity,
    _request_principal_id,
    _require_owner,
)
from server.http.common.json_body import json_object_or_error
from server.http.common.json_numbers import is_json_int
from server.http.common.manual_terminal import (
    run_manual_desktop_terminal,
    run_manual_owner_sandbox_terminal,
)
from server.http.common.query_params import (
    parse_bool_query_param,
    parse_int_query_param,
    single_query_value,
)
from server.http.common.responses import error_response, json_response
from server.http.common.runtime_contract import (
    AgentProtocol,
    _resolve_runtime_main_for_session,
    _set_model_bound_decision,
)
from server.http.common.singleton_headers import (
    AmbiguousHeaderError,
    single_header,
)
from server.http.common.workflow_runtime import derive_safe_mode_from_policy_profile
from server.http.common.workspace_git import (
    GitMutationService,
    git_commit,
    git_stage,
    git_status,
    git_unstage,
    parse_git_operation_paths,
)
from server.http.common.workspace_paths import browse_directories
from server.http.common.workspace_target import (
    ExpectedWorkspaceTarget,
    current_target,
    parse_expected_target,
    target_refusal,
    verify_target,
)
from server.http_api import (
    POLICY_PROFILES,
    UI_SESSION_HEADER,
    _agent_scope,
    _build_effective_tools_state,
    _build_ui_approval_decision,
    _decision_workflow_context,
    _index_workspace_root,
    _load_effective_session_security,
    _normalize_mode_value,
    _normalize_plan_payload,
    _normalize_policy_profile,
    _normalize_task_payload,
    _normalize_tools_state_payload,
    _normalize_ui_decision,
    _resolve_ui_session_id_for_principal,
    _resolve_workspace_root_candidate,
    _session_not_found_response,
    _set_current_plan_step_status,
    _workspace_git_diff,
    _workspace_root_for_session,
)
from server.observability import correlation_fields, log_event
from server.principal_storage import is_foreign_principal_workspace, principal_storage_paths
from server.ui_hub import (
    MAX_WORKSPACE_ROOT_CHARS,
    SessionReplacedError,
    SessionSecuritySnapshot,
    UIHub,
    WorkspaceRootTooLongError,
)
from shared.command_safety import is_hard_unsafe_command
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.workspace_binding import WorkspaceBinding, WorkspaceConflict, WorkspaceUnavailable
from tools.workspace_tools import (
    ListFilesTool,
    ReadFileTool,
)
from tools.workspace_tools import (
    set_workspace_root as set_runtime_workspace_root,
)


async def handle_ui_redirect(request: web.Request) -> web.StreamResponse:
    raise web.HTTPFound("/ui/")


async def handle_ui_index(request: web.Request) -> web.FileResponse:
    dist_path: Path = request.app["ui_dist_path"]
    index_path = dist_path / "index.html"
    return web.FileResponse(path=index_path)


async def handle_workspace_index(request: web.Request) -> web.FileResponse:
    return await handle_ui_index(request)


def _resolve_owned_root_candidate(
    request: web.Request, session_id: str, path_raw: str, *, policy_profile: str
) -> Path:
    pool = request.app.get("managed_workspace_pool")
    principal = _agent_scope(request, session_id).principal_id
    owner = _owner_principal_id(request.app["auth_config"])
    if isinstance(pool, ManagedWorkspacePool):
        candidate = pool.resolve_root(principal, Path(path_raw).expanduser())
        if candidate == pool.expected_root(principal) or candidate in pool.readonly_roots(
            principal
        ):
            return candidate
    else:
        candidate = Path(path_raw).expanduser().resolve()
        if any(
            candidate.is_relative_to(root) or root.is_relative_to(candidate)
            for root in request.app.get("remembered_workspace_states", ())
        ):
            raise WorkspaceUnavailable("Workspace overlaps protected managed namespace")
    # Sandbox candidates must stay inside the caller's own fallback
    # root (owner: legacy sandbox/project; member: its hashed
    # sandbox-principals root), not the shared legacy root and not a
    # foreign member tree.
    principal_root = api._principal_workspace_root(
        principal,
        owner,
    )
    if is_foreign_principal_workspace(
        candidate,
        principal_id=principal,
        owner_principal_id=owner,
        legacy_workspace_root=api.WORKSPACE_ROOT,
    ):
        raise WorkspaceUnavailable("Workspace belongs to another principal")
    if principal != owner and not candidate.is_relative_to(principal_root.resolve()):
        raise WorkspaceUnavailable("Member workspace must be principal-owned")
    return _resolve_workspace_root_candidate(
        path_raw, policy_profile=policy_profile, workspace_root=principal_root
    )


def _session_replaced_response() -> web.Response:
    return error_response(
        status=409,
        message="Session was replaced by a newer incarnation.",
        error_type="invalid_request_error",
        code="session_replaced",
    )


async def _capture_workspace_incarnation(
    request: web.Request, hub: UIHub, session_id: str
) -> tuple[str, str] | web.Response:
    """Capture the owned incarnation admission verified.

    A session id alone does not name an incarnation: import
    replace/merge-overwrite takes no agent lock and can install a
    successor under the same id in any await window. Workspace
    mutations bind to the incarnation captured here, right after
    resolve and before snapshot reads or the body await; a
    foreign/absent id captures nothing and reads 404 (no oracle).
    """
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return _session_not_found_response()
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if incarnation is None:
        return _session_not_found_response()
    return principal_id, incarnation


async def _incarnation_refusal(
    hub: UIHub, session_id: str, principal_id: str, incarnation: str
) -> web.Response | None:
    """Typed refusal when the captured incarnation moved on.

    Same-principal successor: 409 session_replaced. Foreign or
    absent successor: 404 session_not_found, identical to a
    never-existing id, with no successor root/decision lent to
    the answer.
    """
    current = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if current is None:
        return _session_not_found_response()
    if current != incarnation:
        return _session_replaced_response()
    return None


async def _committed_refusal(
    hub: UIHub, session_id: str, principal_id: str, incarnation: str
) -> web.Response | None:
    """Final-write check after an effect committed on the
    captured incarnation: an own successor is told the committed
    result from predecessor snapshots (no duplicate invitation),
    a foreign/absent successor answers 404."""
    current = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if current is None:
        return _session_not_found_response()
    return None


async def handle_ui_workspace_root_select(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_store = request.app["session_store"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    captured = await _capture_workspace_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    expected_model = await _resolve_runtime_main_for_session(request, session_id)
    workflow = await hub.get_session_workflow(session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    if _normalize_mode_value(workflow.get("mode"), default="ask") == "plan":
        return error_response(
            status=409,
            message="PLAN_READ_ONLY_BLOCK: plan-режим допускает только read-only действия.",
            error_type="invalid_request_error",
            code="PLAN_READ_ONLY_BLOCK",
        )
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    path_raw = payload.get("root_path")
    if not isinstance(path_raw, str) or not path_raw.strip():
        return error_response(
            status=400,
            message="root_path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if len(path_raw.strip()) > MAX_WORKSPACE_ROOT_CHARS:
        # Before candidate resolution: an oversize path cannot name
        # a real directory and resolve would fail with
        # ENAMETOOLONG instead of a typed refusal.
        return error_response(
            status=400,
            message="Путь workspace root слишком длинный.",
            error_type="invalid_request_error",
            code="workspace_root_too_long",
        )
    _, effective_policy = await _load_effective_session_security(hub=hub, session_id=session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    profile_raw = effective_policy.get("profile")
    profile = _normalize_policy_profile(profile_raw)
    try:
        target_root = _resolve_owned_root_candidate(
            request, session_id, path_raw.strip(), policy_profile=profile
        )
    except WorkspaceUnavailable as exc:
        return error_response(
            status=409,
            message=(
                "Root недоступен: область managed workspace "
                "принадлежит другому scope либо защищена."
            ),
            error_type="invalid_request_error",
            code=exc.reason_code,
        )
    except ValueError as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    pool = request.app.get("managed_workspace_pool")
    if (
        _normalize_mode_value(workflow.get("mode"), default="ask") == "desktop"
        and isinstance(pool, ManagedWorkspacePool)
        and any(target_root.is_relative_to(protected) for protected in pool.protected_roots)
    ):
        return error_response(
            status=409,
            message="Managed workspace is protected from Desktop. Switch to Agent mode first.",
            error_type="invalid_request_error",
            code="workspace_unavailable",
        )
    current_root = await _workspace_root_for_session(hub, session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    if current_root == target_root:
        response = json_response(
            {
                "session_id": session_id,
                "root_path": str(current_root),
                "applied": True,
            }
        )
        response.headers[UI_SESSION_HEADER] = session_id
        return response

    require_approval = profile == "yolo"
    required_category = "FS_OUTSIDE_WORKSPACE"
    approved = await session_store.get_categories(_agent_scope(request, session_id))
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    if not require_approval or required_category in approved:
        async with api._agent_lock_for_request(request, session_id):
            try:
                await hub.set_workspace_root(
                    session_id,
                    str(target_root),
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
            except SessionReplacedError:
                return _session_replaced_response()
            except KeyError:
                return _session_not_found_response()
            except WorkspaceRootTooLongError:
                return error_response(
                    status=400,
                    message="Путь workspace root слишком длинный.",
                    error_type="invalid_request_error",
                    code="workspace_root_too_long",
                )
            except ValueError:
                # Policy returned no candidate: typed 400, never a
                # 500, and no echo of the refused path.
                return error_response(
                    status=400,
                    message="Путь workspace root отклонён политикой.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
        response = json_response(
            {
                "session_id": session_id,
                "root_path": str(target_root),
                "applied": True,
            }
        )
        response.headers[UI_SESSION_HEADER] = session_id
        return response

    approval_request: dict[str, JSONValue] = {
        "category": required_category,
        "required_categories": [required_category],
        "tool": "workspace_root_select",
        "prompt": {
            "what": "Сменить Workspace Root",
            "why": "Требуется подтверждение смены рабочей директории.",
            "risk": "Доступ к другой директории проекта.",
            "changes": [str(target_root)],
        },
        "details": {
            "root_path": str(target_root),
            "policy_profile": profile,
        },
    }
    workflow = await hub.get_session_workflow(session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    mode = _normalize_mode_value(workflow.get("mode"), default="ask")
    active_plan = _normalize_plan_payload(workflow.get("active_plan"))
    active_task = _normalize_task_payload(workflow.get("active_task"))
    decision = _build_ui_approval_decision(
        approval_request=approval_request,
        session_id=session_id,
        source_endpoint="workspace.root_select",
        resume_payload={
            "root_path": str(target_root),
            "session_id": session_id,
        },
        workflow_context=_decision_workflow_context(
            mode=mode,
            active_plan=active_plan,
            active_task=active_task,
        ),
    )
    decision_error = await _set_model_bound_decision(
        request,
        session_id,
        decision,
        expected_model,
        principal_id=principal_id,
        expected_incarnation=incarnation,
    )
    if decision_error is not None:
        return decision_error
    if refusal := await _committed_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            "decision": _normalize_ui_decision(decision, session_id=session_id),
        },
        status=202,
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


def _expected_workspace_target(
    payload: dict[str, JSONValue],
) -> ExpectedWorkspaceTarget | None | web.Response:
    try:
        return parse_expected_target(dict(payload))
    except ValueError as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_request_error",
        )


async def _verify_expected_workspace_target(
    request: web.Request,
    hub: UIHub,
    session_id: str,
    principal_id: str,
    incarnation: str,
    root: Path,
    expected: ExpectedWorkspaceTarget,
) -> web.Response | None:
    selection = await hub.capture_owned_workspace_selection(session_id, principal_id)
    if selection is None:
        return _session_not_found_response()
    if selection[0] != incarnation:
        return _session_replaced_response()
    if not verify_target(request, expected, root, principal_id, session_id, selection):
        return target_refusal()
    return None


async def handle_ui_workspace_index_run(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    captured = await _capture_workspace_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    expected: ExpectedWorkspaceTarget | None = None
    if request.can_read_body:
        payload, payload_error = await json_object_or_error(request)
        if payload_error is not None:
            return payload_error
        assert payload is not None
        if set(payload) != {"expected_target"}:
            return error_response(
                status=400,
                message="Only expected_target is accepted in the index request body.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        parsed = _expected_workspace_target(payload)
        if isinstance(parsed, web.Response):
            return parsed
        expected = parsed
    if expected is not None:
        if owner_error := _require_owner(request):
            return owner_error
        if expected.snapshot_sha256 is not None:
            return target_refusal()
    workflow = await hub.get_session_workflow(session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    if _normalize_mode_value(workflow.get("mode"), default="ask") == "plan":
        return error_response(
            status=409,
            message="PLAN_READ_ONLY_BLOCK: plan-режим допускает только read-only действия.",
            error_type="invalid_request_error",
            code="PLAN_READ_ONLY_BLOCK",
        )
    root_path = await _workspace_root_for_session(hub, session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    if expected is not None:
        if refusal := await _verify_expected_workspace_target(
            request, hub, session_id, principal_id, incarnation, root_path, expected
        ):
            return refusal
    agent_scope = _agent_scope(request, session_id)
    storage = principal_storage_paths(
        principal_id=agent_scope.principal_id,
        owner_principal_id=_owner_principal_id(request.app["auth_config"]),
        memory_root=api.PROJECT_ROOT / "memory",
    )
    index_started = False
    try:
        binding = expected.binding(principal_id, session_id) if expected is not None else None
        if binding is not None:
            pool = request.app.get("managed_workspace_pool")
            if not isinstance(pool, ManagedWorkspacePool):
                return target_refusal()
            owner = pool.for_principal(principal_id, create=False)
            if owner.root != root_path or not pool.owns(principal_id, owner):
                return target_refusal()
            # Hold the managed inspection revision across the synchronous
            # index effect; a different session cannot publish meanwhile.
            with owner.inspection(binding):
                index_started = True
                stats = _index_workspace_root(
                    root_path,
                    vectors_db_path=storage.vectors_db,
                    access=_key_access_for_request(request),
                )
        else:
            index_started = True
            stats = _index_workspace_root(
                root_path,
                vectors_db_path=storage.vectors_db,
                access=_key_access_for_request(request),
            )
    except (WorkspaceUnavailable, OSError) as exc:
        if expected is None:
            raise
        if not index_started and isinstance(exc, WorkspaceUnavailable):
            return target_refusal()
        # Admission is separate from index execution: an I/O failure once
        # indexing has started can follow an embedding call or committed
        # vector upsert. Never describe that uncertainty as a stale target
        # which the client should refresh and submit again.
        return error_response(
            status=500,
            message=(
                "Index operation failed; effects may have occurred. "
                "Inspect index state before retry."
                if index_started
                else "Workspace inspection failed; index operation did not start."
            ),
            error_type="internal_error",
            code="workspace_index_failed",
        )
    except ValueError as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="workspace_index_failed",
        )
    except RuntimeError as exc:
        return error_response(
            status=500,
            message=str(exc),
            error_type="internal_error",
            code="workspace_index_failed",
        )
    if refusal := await _committed_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            **stats,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_git_diff(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    scope = await _resolve_workspace_read_scope(request)
    if isinstance(scope, web.Response):
        return scope
    session_id, principal_id, incarnation = scope
    root_path = await _workspace_read_root(hub, session_id, principal_id, incarnation)
    if isinstance(root_path, web.Response):
        return root_path
    observer = request.app.get("workspace_git_observer")
    if observer is None:
        diff, error = _workspace_git_diff(root_path)
    else:
        observation = await asyncio.to_thread(observer, root_path, principal_id, session_id)
        diff_raw, error_raw = observation.get("diff"), observation.get("error")
        diff = diff_raw if isinstance(diff_raw, str) else ""
        error = error_raw if isinstance(error_raw, str) else None
        if observation.get("ok") is not True:
            error = error or "Git observation unavailable."
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            "root_path": str(root_path),
            "diff": diff,
            "error": error,
            "ok": error is None,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_browse(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    scope = await _resolve_workspace_read_scope(request)
    if isinstance(scope, web.Response):
        return scope
    session_id, principal_id, incarnation = scope
    try:
        path_raw = single_query_value(request.query, "path") or ""
    except ValueError:
        return error_response(
            status=400,
            message="path должен быть один.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    _, effective_policy = await _load_effective_session_security(hub=hub, session_id=session_id)
    profile = _normalize_policy_profile(effective_policy.get("profile"))
    workspace_root = await _workspace_read_root(hub, session_id, principal_id, incarnation)
    if isinstance(workspace_root, web.Response):
        return workspace_root
    principal = principal_id
    owner = _owner_principal_id(request.app["auth_config"])
    pool = request.app.get("managed_workspace_pool")
    protected = set(request.app.get("remembered_workspace_states", ()))
    if isinstance(pool, ManagedWorkspacePool):
        protected.update(pool.protected_roots)
    if principal != owner:
        profile = "sandbox"

    def browse_allowed(path: Path) -> bool:
        if path.is_relative_to(workspace_root) and (
            principal != owner
            or isinstance(pool, ManagedWorkspacePool)
            and workspace_root in (pool.expected_root(principal), *pool.readonly_roots(principal))
        ):
            return True
        if is_foreign_principal_workspace(
            path,
            principal_id=principal,
            owner_principal_id=owner,
            legacy_workspace_root=api.WORKSPACE_ROOT,
        ):
            return False
        return not any(path.is_relative_to(root) for root in protected)

    try:
        result = browse_directories(
            path_raw,
            policy_profile=profile,
            workspace_root=workspace_root,
            allowed_path=browse_allowed,
        )
    except ValueError as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            **result,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_git_status(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    scope = await _resolve_workspace_read_scope(request)
    if isinstance(scope, web.Response):
        return scope
    session_id, principal_id, incarnation = scope
    selection = await hub.capture_owned_workspace_selection(session_id, principal_id)
    root_path = await _workspace_read_root(hub, session_id, principal_id, incarnation)
    if isinstance(root_path, web.Response):
        return root_path
    observer = request.app.get("workspace_git_observer")
    result = (
        await asyncio.to_thread(observer, root_path, principal_id, session_id)
        if observer is not None
        else git_status(root_path)
    )
    if result.get("write_available") is True:
        identity = _request_identity(request)
        result["write_available"] = (
            identity is not None
            and identity.role == "owner"
            and await hub.allows_manual_git_mutation(
                session_id, principal_id, incarnation, root_path
            )
        )
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    target: dict[str, JSONValue] | None = None
    observed = result.pop("observed_binding", None)
    digest = result.pop("snapshot_sha256", None)
    if (
        selection is not None
        and selection == await hub.capture_owned_workspace_selection(session_id, principal_id)
        and isinstance(observed, dict)
        and isinstance(digest, str)
        and result.get("write_available") is True
    ):
        try:
            binding = WorkspaceBinding(**observed)
            target = current_target(
                request,
                root_path,
                principal_id,
                session_id,
                selection,
                observed_binding=binding,
                snapshot_sha256=digest,
            ).to_payload()
        except (OSError, WorkspaceUnavailable, TypeError):
            result["write_available"] = False
    # A qualified observation whose selection/revision no longer matches is
    # still an observation, but cannot advertise a current writable target.
    if observed is not None and target is None:
        result["write_available"] = False
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            "root_path": str(root_path),
            **result,
            "target": target,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


def _normalize_git_paths(paths_raw: object, all_raw: object) -> tuple[list[str] | None, bool]:
    """Shared strict contract for stage/unstage payloads (see workspace_git)."""
    return parse_git_operation_paths(paths_raw, all_raw)


async def _prepare_git_mutation(
    request: web.Request,
    hub: UIHub,
    session_id: str,
    principal_id: str,
    incarnation: str,
    operation: str,
    *,
    paths: list[str] | None = None,
    all_files: bool = False,
    message: str | None = None,
    expected: ExpectedWorkspaceTarget | None = None,
) -> str | None | web.Response:
    service = request.app.get("workspace_git_mutations")
    if not isinstance(service, GitMutationService):
        return target_refusal() if expected is not None else None
    root = await _workspace_read_root(hub, session_id, principal_id, incarnation)
    if isinstance(root, web.Response):
        return root
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    if not await hub.allows_manual_git_mutation(session_id, principal_id, incarnation, root):
        return error_response(
            status=409,
            message="Manual Git mutation requires owned YOLO workspace outside Plan.",
            error_type="invalid_request_error",
            code="git_write_policy_denied",
        )
    if expected is not None:
        if expected.snapshot_sha256 is None or expected.binding(principal_id, session_id) is None:
            return target_refusal()
        if refusal := await _verify_expected_workspace_target(
            request, hub, session_id, principal_id, incarnation, root, expected
        ):
            return refusal
    try:
        # Capture before forming the approval packet. The ticket is issued
        # only for this owned incarnation, root, revision and exact operation.
        return service.prepare(
            root,
            principal_id,
            session_id,
            incarnation,
            operation,
            paths=paths,
            all_files=all_files,
            message=message,
            expected_binding=expected.binding(principal_id, session_id) if expected else None,
            expected_snapshot_sha256=expected.snapshot_sha256 if expected else None,
        )
    except WorkspaceConflict:
        return target_refusal()
    except (OSError, WorkspaceUnavailable, ValueError):
        return error_response(
            status=409,
            message="Qualified Git workspace or operation unavailable.",
            error_type="invalid_request_error",
            code="git_mutation_unavailable",
        )


async def _check_git_write_approval(
    request: web.Request,
    hub: UIHub,
    session_id: str,
    operation: str,
    resume_payload: dict[str, JSONValue],
    *,
    principal_id: str,
    incarnation: str,
) -> web.Response | None:
    from core.approval_policy import ApprovalPrompt, ApprovalRequest

    expected_model = await _resolve_runtime_main_for_session(request, session_id)
    session_store = request.app["session_store"]
    approved_categories = await session_store.get_categories(_agent_scope(request, session_id))
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    required: list[ApprovalCategory] = ["EXEC_ARBITRARY"]
    missing = [c for c in required if c not in approved_categories]
    if not missing:
        return None

    approval_request = ApprovalRequest(
        category="EXEC_ARBITRARY",
        required_categories=missing,
        prompt=ApprovalPrompt(
            what=f"Git {operation}",
            why="Операция с Git требует прав на изменение файлов.",
            risk="Модификация рабочей директории и git индекса.",
            changes=["git index modification"],
        ),
        tool=f"workspace_git_{operation}",
        details={
            "operation": operation,
            **{key: value for key, value in resume_payload.items() if key != "git_ticket"},
        },
        session_id=session_id,
    )
    approval_payload = api._serialize_approval_request(approval_request)
    resume: dict[str, JSONValue] = {"operation": operation, **resume_payload}
    decision = _build_ui_approval_decision(
        approval_request=approval_payload or {},
        session_id=session_id,
        source_endpoint="workspace.git",
        resume_payload=resume,
    )
    if isinstance(resume_payload.get("git_ticket"), str):
        options = decision.get("options")
        if isinstance(options, list):
            decision["options"] = [
                option
                for option in options
                if isinstance(option, dict) and option.get("id") in {"approve_once", "reject"}
            ]
    decision_error = await _set_model_bound_decision(
        request,
        session_id,
        decision,
        expected_model,
        principal_id=principal_id,
        expected_incarnation=incarnation,
    )
    if decision_error is not None:
        return decision_error
    if refusal := await _committed_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    return json_response(
        {
            "session_id": session_id,
            "pending_approval": True,
            "decision": decision,
        },
        status=202,
    )


async def handle_ui_workspace_git_stage(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    captured = await _capture_workspace_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    if request.can_read_body:
        payload, payload_error = await json_object_or_error(request)
        if payload_error is not None:
            return payload_error
        assert payload is not None
    else:
        payload = {}
    paths_raw = payload.get("paths") if isinstance(payload, dict) else None
    all_raw = payload.get("all") if isinstance(payload, dict) else None
    try:
        paths, all_files = _normalize_git_paths(paths_raw, all_raw)
    except ValueError as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    expected = _expected_workspace_target(payload)
    if isinstance(expected, web.Response):
        return expected
    ticket = await _prepare_git_mutation(
        request,
        hub,
        session_id,
        principal_id,
        incarnation,
        "stage",
        paths=paths,
        all_files=all_files,
        expected=expected,
    )
    if isinstance(ticket, web.Response):
        return ticket
    approval_response = await _check_git_write_approval(
        request,
        hub,
        session_id,
        "stage",
        {
            "paths": paths,
            "all": all_files,
            "git_ticket": ticket,
            **({"expected_target": expected.to_payload()} if expected is not None else {}),
        },
        principal_id=principal_id,
        incarnation=incarnation,
    )
    if approval_response is not None:
        return approval_response
    root_path = await _workspace_root_for_session(hub, session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    service = request.app.get("workspace_git_mutations")
    if isinstance(service, GitMutationService) and ticket is not None:
        if not await hub.allows_manual_git_mutation(
            session_id, principal_id, incarnation, root_path
        ):
            return error_response(
                status=409,
                message="Manual Git policy or selected workspace changed.",
                error_type="invalid_request_error",
                code="git_write_policy_denied",
            )
        if expected is not None:
            if refusal := await _verify_expected_workspace_target(
                request, hub, session_id, principal_id, incarnation, root_path, expected
            ):
                return refusal
        # No await between ownership recheck and publication: session
        # replacement cannot interleave with this bounded manual command.
        ok, msg = service.execute(
            ticket,
            root_path,
            principal_id,
            session_id,
            incarnation,
            "stage",
            paths=paths,
            all_files=all_files,
        )
    else:
        ok, msg = git_stage(root_path, paths, all_files=all_files)
    if refusal := await _committed_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            "root_path": str(root_path),
            "ok": ok,
            "message": msg,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_git_unstage(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    captured = await _capture_workspace_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    if request.can_read_body:
        payload, payload_error = await json_object_or_error(request)
        if payload_error is not None:
            return payload_error
        assert payload is not None
    else:
        payload = {}
    paths_raw = payload.get("paths") if isinstance(payload, dict) else None
    all_raw = payload.get("all") if isinstance(payload, dict) else None
    try:
        paths, all_files = _normalize_git_paths(paths_raw, all_raw)
    except ValueError as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    expected = _expected_workspace_target(payload)
    if isinstance(expected, web.Response):
        return expected
    ticket = await _prepare_git_mutation(
        request,
        hub,
        session_id,
        principal_id,
        incarnation,
        "unstage",
        paths=paths,
        all_files=all_files,
        expected=expected,
    )
    if isinstance(ticket, web.Response):
        return ticket
    approval_response = await _check_git_write_approval(
        request,
        hub,
        session_id,
        "unstage",
        {
            "paths": paths,
            "all": all_files,
            "git_ticket": ticket,
            **({"expected_target": expected.to_payload()} if expected is not None else {}),
        },
        principal_id=principal_id,
        incarnation=incarnation,
    )
    if approval_response is not None:
        return approval_response
    root_path = await _workspace_root_for_session(hub, session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    service = request.app.get("workspace_git_mutations")
    if isinstance(service, GitMutationService) and ticket is not None:
        if not await hub.allows_manual_git_mutation(
            session_id, principal_id, incarnation, root_path
        ):
            return error_response(
                status=409,
                message="Manual Git policy or selected workspace changed.",
                error_type="invalid_request_error",
                code="git_write_policy_denied",
            )
        if expected is not None:
            if refusal := await _verify_expected_workspace_target(
                request, hub, session_id, principal_id, incarnation, root_path, expected
            ):
                return refusal
        # No await between ownership recheck and publication: session
        # replacement cannot interleave with this bounded manual command.
        ok, msg = service.execute(
            ticket,
            root_path,
            principal_id,
            session_id,
            incarnation,
            "unstage",
            paths=paths,
            all_files=all_files,
        )
    else:
        ok, msg = git_unstage(root_path, paths, all_files=all_files)
    if refusal := await _committed_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            "root_path": str(root_path),
            "ok": ok,
            "message": msg,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_git_commit(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    captured = await _capture_workspace_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    if request.can_read_body:
        payload, payload_error = await json_object_or_error(request)
        if payload_error is not None:
            return payload_error
        assert payload is not None
    else:
        payload = {}
    message = payload.get("message") if isinstance(payload, dict) else ""
    if not isinstance(message, str) or not message.strip():
        return error_response(
            status=400,
            message="commit message required",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    expected = _expected_workspace_target(payload)
    if isinstance(expected, web.Response):
        return expected
    ticket = await _prepare_git_mutation(
        request,
        hub,
        session_id,
        principal_id,
        incarnation,
        "commit",
        message=message.strip(),
        expected=expected,
    )
    if isinstance(ticket, web.Response):
        return ticket
    approval_response = await _check_git_write_approval(
        request,
        hub,
        session_id,
        "commit",
        {
            "message": message.strip(),
            "git_ticket": ticket,
            **({"expected_target": expected.to_payload()} if expected is not None else {}),
        },
        principal_id=principal_id,
        incarnation=incarnation,
    )
    if approval_response is not None:
        return approval_response
    root_path = await _workspace_root_for_session(hub, session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    service = request.app.get("workspace_git_mutations")
    if isinstance(service, GitMutationService) and ticket is not None:
        if not await hub.allows_manual_git_mutation(
            session_id, principal_id, incarnation, root_path
        ):
            return error_response(
                status=409,
                message="Manual Git policy or selected workspace changed.",
                error_type="invalid_request_error",
                code="git_write_policy_denied",
            )
        if expected is not None:
            if refusal := await _verify_expected_workspace_target(
                request, hub, session_id, principal_id, incarnation, root_path, expected
            ):
                return refusal
        # No await between ownership recheck and publication: session
        # replacement cannot interleave with this bounded manual command.
        ok, msg = service.execute(
            ticket,
            root_path,
            principal_id,
            session_id,
            incarnation,
            "commit",
            message=message.strip(),
        )
    else:
        ok, msg = git_commit(root_path, message.strip())
    if refusal := await _committed_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            "root_path": str(root_path),
            "ok": ok,
            "message": msg if ok else f"commit failed: {msg}",
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def _resolve_workspace_session(
    request: web.Request,
) -> tuple[
    AgentProtocol | None,
    str | None,
    set[ApprovalCategory],
    str,
    str,
    web.Response | None,
]:
    hub: UIHub = request.app["ui_hub"]
    session_store = request.app["session_store"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return None, None, set(), "", "", session_error
    if session_id is None:
        return None, None, set(), "", "", _session_not_found_response()
    captured = await _capture_workspace_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return None, None, set(), "", "", captured
    principal_id, incarnation = captured
    agent = await api._resolve_agent(request, session_id)
    approved_categories = await session_store.get_categories(_agent_scope(request, session_id))
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return None, None, set(), "", "", refusal
    return agent, session_id, approved_categories, principal_id, incarnation, None


async def _resolve_workspace_read_scope(
    request: web.Request,
) -> tuple[str, str, str] | web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    captured = await _capture_workspace_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    return session_id, principal_id, incarnation


async def _workspace_read_root(
    hub: UIHub, session_id: str, principal_id: str, incarnation: str
) -> Path | web.Response:
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    root = await _workspace_root_for_session(hub, session_id, principal_id=principal_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    return root


def _workspace_content_version(content: str) -> str:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _workspace_read_tool(tool_name: str) -> ListFilesTool | ReadFileTool:
    if tool_name == "workspace_list":
        return ListFilesTool()
    if tool_name == "workspace_read":
        return ReadFileTool()
    raise ValueError(f"unsupported workspace read tool: {tool_name}")


async def _call_workspace_read_tool(
    *,
    request: web.Request,
    session_id: str,
    tool_name: str,
    args: dict[str, JSONValue] | None = None,
    principal_id: str | None = None,
    incarnation: str | None = None,
    root_path: Path | None = None,
) -> ToolResult | web.Response:
    hub: UIHub = request.app["ui_hub"]

    async def refusal() -> web.Response | None:
        if principal_id is None or incarnation is None:
            return None
        return await _incarnation_refusal(hub, session_id, principal_id, incarnation)

    if refused := await refusal():
        return refused
    session_root = root_path or await _workspace_root_for_session(hub, session_id)
    if refused := await refusal():
        return refused
    set_runtime_workspace_root(session_root)
    try:
        tool = _workspace_read_tool(tool_name)
        result = tool.handle(ToolRequest(name=tool_name, args=args or {}))
    finally:
        set_runtime_workspace_root(None)
    # The read fed a mutation decision (version check): a
    # successor landing during it must not lend its file content
    # or version to the refusal details.
    if refused := await refusal():
        return refused
    return result


async def _call_workspace_tool(
    *,
    request: web.Request,
    agent: AgentProtocol,
    session_id: str,
    approved_categories: set[ApprovalCategory],
    tool_name: str,
    args: dict[str, JSONValue] | None = None,
    raw_input: str,
    principal_id: str,
    incarnation: str,
    expected: ExpectedWorkspaceTarget | None = None,
) -> tuple[ToolResult | web.Response, str]:
    """Run a workspace mutation tool bound to the incarnation.

    Returns the result (or refusal/approval response) and the
    predecessor root snapshot the effect ran in, so callers never
    re-read the root by id after the effect and lend a
    successor's root to the answer.
    """
    hub: UIHub = request.app["ui_hub"]
    agent_lock = api._agent_lock_for_request(request, session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal, ""
    async with agent_lock:
        if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
            return refusal, ""
        session_root = await _workspace_root_for_session(hub, session_id)
        if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
            return refusal, ""
        if expected is not None:
            if refusal := await _verify_expected_workspace_target(
                request, hub, session_id, principal_id, incarnation, session_root, expected
            ):
                return refusal, ""
        set_runtime_workspace_root(session_root)
        try:
            try:
                security_snapshot = await api._load_effective_session_security(
                    hub=hub, session_id=session_id
                )
                mode, _, _, _ = await api._apply_agent_runtime_state(
                    agent=agent,
                    hub=hub,
                    session_id=session_id,
                    security_snapshot=security_snapshot,
                    workspace_root_snapshot=session_root,
                )
                if tool_name == "workspace_terminal_run" and mode in {"ask", "plan"}:
                    return error_response(
                        status=409,
                        message=(
                            "Режим обсуждения/плана не выполняет команды. "
                            "Выберите Act, Auto или Desktop."
                        ),
                        error_type="invalid_request_error",
                        code="terminal_mode_read_only",
                    ), ""
                if tool_name == "workspace_terminal_run" and mode in {"act", "auto"}:
                    general_owner_terminal = (
                        security_snapshot[1].get("profile") == "yolo"
                        and _require_owner(request) is None
                        and callable(getattr(agent, "call_owner_terminal", None))
                    )
                    if not general_owner_terminal:
                        from tools.workspace_tools import TERMINAL_DIAGNOSTIC_PROFILE

                        try:
                            terminal_argv = tuple(
                                shlex.split(str((args or {}).get("command") or ""))
                            )
                        except ValueError:
                            terminal_argv = ()
                        if not TERMINAL_DIAGNOSTIC_PROFILE.permits(terminal_argv):
                            return error_response(
                                status=409,
                                message=(
                                    "В этом режиме доступны только pwd, ls, ls -la. "
                                    "Произвольные команды требуют разрешённого командного режима."
                                ),
                                error_type="invalid_request_error",
                                code="terminal_command_not_available",
                            ), ""
                agent.set_session_context(session_id, approved_categories)
                if tool_name == "workspace_terminal_run" and mode == "desktop":
                    # A manual terminal command in an explicitly selected
                    # Desktop run is a typed Desktop shell action. Never
                    # switch a Sandbox run to the host on an execution error.
                    if not security_snapshot[0].get("workspace_run", True):
                        return ToolResult.failure("Workspace execution is disabled."), str(
                            session_root
                        )
                    owner_error = _require_owner(request)
                    if owner_error is not None:
                        return owner_error, ""
                    command = str((args or {}).get("command") or "")
                    if is_hard_unsafe_command(command):
                        return ToolResult.failure("Dangerous command denied by policy."), str(
                            session_root
                        )
                    if (args or {}).get("cwd_mode") != "session_root":
                        return ToolResult.failure(
                            "Desktop terminal requires the selected workspace root."
                        ), str(session_root)
                    try:
                        argv = shlex.split(command)
                    except ValueError:
                        return ToolResult.failure("Invalid command syntax."), str(session_root)
                    if argv and is_hard_unsafe_command(shlex.join([Path(argv[0]).name, *argv[1:]])):
                        return ToolResult.failure("Dangerous command denied by policy."), str(
                            session_root
                        )
                    if not argv:
                        return ToolResult.failure("Command is empty."), str(session_root)
                    tool_name = "desktop_shell"
                    args = {"argv": argv, "cwd": str(session_root)}
                    # Preserve the typed command (and cwd) when approval is
                    # required; never recalculate from an editable raw string.
                    raw_input = "ui:desktop_shell"
                    set_policy = getattr(agent, "set_desktop_policy_context", None)
                    if not callable(set_policy):
                        raise RuntimeError("Desktop policy context unavailable")
                    scope = _agent_scope(request, session_id)
                    rules = await request.app["session_store"].get_desktop_rules(scope)
            except Exception:  # noqa: BLE001
                log_event(
                    api.logger,
                    logging.WARNING,
                    "session.context_failed",
                    "Failed to set session context for workspace tool call",
                    component="workspace_tool",
                    state="failed",
                    reason_code="session_context_failed",
                    exc_info=True,
                    **correlation_fields(session_id=session_id),
                )
                return error_response(
                    status=503,
                    message="Workspace execution context unavailable.",
                    error_type="configuration_error",
                    code="workspace_execution_context_unavailable",
                ), ""
            # Runtime state was read by id: a successor landing
            # during that read must not lend its mode/plan/root
            # to this dispatch.
            if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
                return refusal, ""
            if expected is not None:
                if refusal := await _verify_expected_workspace_target(
                    request, hub, session_id, principal_id, incarnation, session_root, expected
                ):
                    return refusal, ""
            try:
                if tool_name == "desktop_shell":
                    result = await run_manual_desktop_terminal(
                        request,
                        agent,
                        session_id=session_id,
                        principal_id=principal_id,
                        incarnation=incarnation,
                        args=args or {},
                        desktop_rules=rules,
                        expected_selection=expected.selection if expected else None,
                    )
                elif (
                    tool_name == "workspace_terminal_run"
                    and mode in {"act", "auto"}
                    and security_snapshot[1].get("profile") == "yolo"
                    and _require_owner(request) is None
                    and callable(getattr(agent, "call_owner_terminal", None))
                ):
                    result = await run_manual_owner_sandbox_terminal(
                        request,
                        agent,
                        session_id=session_id,
                        principal_id=principal_id,
                        incarnation=incarnation,
                        args=args or {},
                        expected_selection=expected.selection if expected else None,
                        expected_binding=expected.binding(principal_id, session_id)
                        if expected
                        else None,
                    )
                else:
                    # In the existing synchronous read-only diagnostic lane,
                    # lock the expected managed revision across Gateway bind
                    # and the read. No general Owner authority is added here.
                    binding = expected.binding(principal_id, session_id) if expected else None
                    if binding is not None:
                        pool = request.app.get("managed_workspace_pool")
                        if not isinstance(pool, ManagedWorkspacePool):
                            return target_refusal(), ""
                        try:
                            owner = pool.for_principal(principal_id, create=False)
                            if owner.root != session_root or not pool.owns(principal_id, owner):
                                return target_refusal(), ""
                            with owner.inspection(binding):
                                result = agent.call_tool(
                                    tool_name, args=args or {}, raw_input=raw_input
                                )
                        except (OSError, WorkspaceUnavailable):
                            return target_refusal(), ""
                    else:
                        result = agent.call_tool(
                            tool_name,
                            args=args or {},
                            raw_input=raw_input,
                        )
            except ApprovalRequired as exc:
                # The tool did not execute; publishing the
                # approval decision is the mutation, and it binds
                # to the captured incarnation.
                if refusal := await _incarnation_refusal(
                    hub, session_id, principal_id, incarnation
                ):
                    return refusal, ""
                approval_payload = api._serialize_approval_request(exc.request)
                workflow = await hub.get_session_workflow(session_id)
                if refusal := await _incarnation_refusal(
                    hub, session_id, principal_id, incarnation
                ):
                    return refusal, ""
                mode = _normalize_mode_value(workflow.get("mode"), default="ask")
                active_plan = _normalize_plan_payload(workflow.get("active_plan"))
                active_task = _normalize_task_payload(workflow.get("active_task"))
                approval_request_payload: dict[str, JSONValue] = approval_payload or {}
                decision = _build_ui_approval_decision(
                    approval_request=approval_request_payload,
                    session_id=session_id,
                    source_endpoint="workspace.tool",
                    resume_payload={
                        "tool_name": tool_name,
                        "args": dict(args or {}),
                        "raw_input": raw_input,
                        "session_id": session_id,
                        **(
                            {"expected_target": expected.to_payload()}
                            if expected is not None
                            else {}
                        ),
                    },
                    workflow_context=_decision_workflow_context(
                        mode=mode,
                        active_plan=active_plan,
                        active_task=active_task,
                    ),
                )
                if expected is not None and tool_name == "workspace_terminal_run":
                    # The target-bound diagnostic packet is one-call only;
                    # never turn a stale target into a broad session category.
                    options = decision.get("options")
                    if isinstance(options, list):
                        decision["options"] = [
                            option
                            for option in options
                            if isinstance(option, dict)
                            and option.get("id") in {"approve_once", "reject"}
                        ]
                await _set_current_plan_step_status(
                    hub=hub,
                    session_id=session_id,
                    status="waiting_approval",
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
                try:
                    await hub.set_session_decision(
                        session_id,
                        decision,
                        principal_id=principal_id,
                        expected_incarnation=incarnation,
                    )
                except SessionReplacedError:
                    return _session_replaced_response(), ""
                except KeyError:
                    return _session_not_found_response(), ""
                if refusal := await _committed_refusal(hub, session_id, principal_id, incarnation):
                    return refusal, ""
                normalized_decision = _normalize_ui_decision(decision, session_id=session_id)
                response = json_response(
                    {
                        "session_id": session_id,
                        "decision": normalized_decision,
                        "approval_request": approval_payload,
                    },
                    status=202,
                )
                response.headers[UI_SESSION_HEADER] = session_id
                return response, str(session_root)
            if refusal := await _committed_refusal(hub, session_id, principal_id, incarnation):
                return refusal, ""
            return result, str(session_root)
        finally:
            if tool_name == "desktop_shell":
                drain = getattr(agent, "drain_consumed_desktop_rule_ids", None)
                clear = getattr(agent, "clear_desktop_policy_context", None)
                try:
                    if callable(drain):
                        consumed = set(drain())
                        if consumed:
                            await request.app["session_store"].remove_desktop_rules(
                                _agent_scope(request, session_id), consumed
                            )
                finally:
                    if callable(clear):
                        clear()
            set_runtime_workspace_root(None)


async def handle_ui_workspace_tree(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    scope = await _resolve_workspace_read_scope(request)
    if isinstance(scope, web.Response):
        return scope
    session_id, principal_id, incarnation = scope
    try:
        path_raw = single_query_value(request.query, "path")
        recursive = parse_bool_query_param(request.query, "recursive")
    except ValueError:
        return error_response(
            status=400,
            message="path должен быть один, recursive — 1/true/0/false.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    args: dict[str, JSONValue] = {"recursive": recursive}
    if isinstance(path_raw, str) and path_raw.strip():
        args["path"] = path_raw.strip()
    try:
        # Existing contract clamps into 0..12; the spelling must
        # still be canonical and the parameter present at most once.
        max_depth = parse_int_query_param(
            request.query,
            "max_depth",
            default=12,
            minimum=0,
            maximum=12,
            clamp=True,
            empty_is_default=True,
        )
    except ValueError:
        return error_response(
            status=400,
            message="max_depth должен быть int.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    assert max_depth is not None
    args["max_depth"] = max_depth
    root_path = await _workspace_read_root(hub, session_id, principal_id, incarnation)
    if isinstance(root_path, web.Response):
        return root_path
    tool_result = await _call_workspace_read_tool(
        request=request,
        session_id=session_id,
        principal_id=principal_id,
        incarnation=incarnation,
        root_path=root_path,
        tool_name="workspace_list",
        args=args,
    )
    if isinstance(tool_result, web.Response):
        return tool_result
    if not tool_result.ok:
        return error_response(
            status=400,
            message=tool_result.error or "Не удалось получить структуру workspace.",
            error_type="invalid_request_error",
            code="workspace_list_failed",
        )
    tree_raw = tool_result.data.get("tree")
    tree: list[JSONValue] = tree_raw if isinstance(tree_raw, list) else []
    listed_path_raw = tool_result.data.get("path")
    listed_path = listed_path_raw if isinstance(listed_path_raw, str) else ""
    tree_meta_raw = tool_result.data.get("tree_meta")
    tree_meta: dict[str, JSONValue]
    if isinstance(tree_meta_raw, dict):
        tree_meta = {
            "returned_entries": int(tree_meta_raw.get("returned_entries", 0)),
            "returned_dirs": int(tree_meta_raw.get("returned_dirs", 0)),
            "returned_files": int(tree_meta_raw.get("returned_files", 0)),
            "truncated": bool(tree_meta_raw.get("truncated", False)),
            "truncated_reasons": tree_meta_raw.get("truncated_reasons")
            if isinstance(tree_meta_raw.get("truncated_reasons"), list)
            else [],
            "max_depth_applied": int(tree_meta_raw.get("max_depth_applied", 0)),
            "max_entries": int(tree_meta_raw.get("max_entries", 0)),
            "max_dirs": int(tree_meta_raw.get("max_dirs", 0)),
            "max_files": int(tree_meta_raw.get("max_files", 0)),
            "max_children_per_dir": int(tree_meta_raw.get("max_children_per_dir", 0)),
        }
    else:
        tree_meta = {
            "returned_entries": 0,
            "returned_dirs": 0,
            "returned_files": 0,
            "truncated": False,
            "truncated_reasons": [],
            "max_depth_applied": max_depth if bool(args.get("recursive")) else 0,
            "max_entries": 0,
            "max_dirs": 0,
            "max_files": 0,
            "max_children_per_dir": 0,
        }
    if tree_meta.get("truncated") is True:
        # listed_path is a workspace path and tree_meta carries entry
        # counts: neither enters the log, only the truncation fact.
        log_event(
            api.logger,
            logging.INFO,
            "workspace.tree_truncated",
            "Workspace tree truncated",
            component="workspace_tree",
            state="truncated",
            reason_code="tree_truncated",
            **correlation_fields(session_id=session_id),
        )
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            "tree": tree,
            "root_path": str(root_path),
            "path": listed_path,
            "tree_meta": tree_meta,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_file_get(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    scope = await _resolve_workspace_read_scope(request)
    if isinstance(scope, web.Response):
        return scope
    session_id, principal_id, incarnation = scope
    try:
        path_raw = single_query_value(request.query, "path") or ""
    except ValueError:
        return error_response(
            status=400,
            message="path должен быть один.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    path_value = path_raw.strip()
    if not path_value:
        return error_response(
            status=400,
            message="path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    root_path = await _workspace_read_root(hub, session_id, principal_id, incarnation)
    if isinstance(root_path, web.Response):
        return root_path
    tool_result = await _call_workspace_read_tool(
        request=request,
        session_id=session_id,
        principal_id=principal_id,
        incarnation=incarnation,
        root_path=root_path,
        tool_name="workspace_read",
        args={"path": path_value},
    )
    if isinstance(tool_result, web.Response):
        return tool_result
    if not tool_result.ok:
        return error_response(
            status=400,
            message=tool_result.error or "Не удалось прочитать файл.",
            error_type="invalid_request_error",
            code="workspace_read_failed",
        )
    content_raw = tool_result.data.get("output")
    if not isinstance(content_raw, str):
        content_raw = ""
    version = _workspace_content_version(content_raw)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            "path": path_value,
            "content": content_raw,
            "version": version,
            "root_path": str(root_path),
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_file_put(request: web.Request) -> web.Response:
    (
        agent,
        session_id,
        approved_categories,
        principal_id,
        incarnation,
        session_error,
    ) = await _resolve_workspace_session(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    if agent is None:
        return api._model_not_selected_response()
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    path_raw = payload.get("path")
    content_raw = payload.get("content")
    expected_version_raw = payload.get("version")
    if not isinstance(path_raw, str) or not path_raw.strip():
        return error_response(
            status=400,
            message="path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(content_raw, str):
        return error_response(
            status=400,
            message="content должен быть строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    expected_version: str | None = None
    if expected_version_raw is not None:
        if not isinstance(expected_version_raw, str) or not expected_version_raw.strip():
            return error_response(
                status=400,
                message="version должен быть непустой строкой.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        expected_version = expected_version_raw.strip()
    path_value = path_raw.strip()
    if expected_version is not None:
        current_read = await _call_workspace_read_tool(
            request=request,
            session_id=session_id,
            tool_name="workspace_read",
            args={"path": path_value},
            principal_id=principal_id,
            incarnation=incarnation,
        )
        if isinstance(current_read, web.Response):
            return current_read
        if not current_read.ok:
            return error_response(
                status=409,
                message="Конфликт версии: файл был изменён или удалён перед сохранением.",
                error_type="conflict_error",
                code="workspace_version_conflict",
                details={"path": path_value, "expected_version": expected_version},
            )
        current_content_raw = current_read.data.get("output")
        current_content = current_content_raw if isinstance(current_content_raw, str) else ""
        current_version = _workspace_content_version(current_content)
        if current_version != expected_version:
            return error_response(
                status=409,
                message="Конфликт версии: файл был изменён в другой вкладке или процессе.",
                error_type="conflict_error",
                code="workspace_version_conflict",
                details={
                    "path": path_value,
                    "expected_version": expected_version,
                    "current_version": current_version,
                },
            )
    tool_result_or_error, root_path = await _call_workspace_tool(
        request=request,
        agent=agent,
        session_id=session_id,
        approved_categories=approved_categories,
        tool_name="workspace_write",
        args={"path": path_value, "content": content_raw},
        raw_input=f"ui:workspace_write {path_value}",
        principal_id=principal_id,
        incarnation=incarnation,
    )
    if isinstance(tool_result_or_error, web.Response):
        return tool_result_or_error
    tool_result = tool_result_or_error
    if not tool_result.ok:
        return error_response(
            status=400,
            message=tool_result.error or "Не удалось сохранить файл.",
            error_type="invalid_request_error",
            code="workspace_write_failed",
        )
    response = json_response(
        {
            "session_id": session_id,
            "path": path_value,
            "saved": True,
            "version": _workspace_content_version(content_raw),
            "root_path": root_path,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_file_create(request: web.Request) -> web.Response:
    (
        agent,
        session_id,
        approved_categories,
        principal_id,
        incarnation,
        session_error,
    ) = await _resolve_workspace_session(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    if agent is None:
        return api._model_not_selected_response()
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    path_raw = payload.get("path")
    content_raw = payload.get("content", "")
    overwrite_raw = payload.get("overwrite", False)
    if not isinstance(path_raw, str) or not path_raw.strip():
        return error_response(
            status=400,
            message="path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(content_raw, str):
        return error_response(
            status=400,
            message="content должен быть строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(overwrite_raw, bool):
        return error_response(
            status=400,
            message="overwrite должен быть bool.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    path_value = path_raw.strip()
    tool_result_or_error, root_path = await _call_workspace_tool(
        request=request,
        agent=agent,
        session_id=session_id,
        approved_categories=approved_categories,
        tool_name="workspace_create",
        args={"path": path_value, "content": content_raw, "overwrite": overwrite_raw},
        raw_input=f"ui:workspace_create {path_value}",
        principal_id=principal_id,
        incarnation=incarnation,
    )
    if isinstance(tool_result_or_error, web.Response):
        return tool_result_or_error
    tool_result = tool_result_or_error
    if not tool_result.ok:
        return error_response(
            status=400,
            message=tool_result.error or "Не удалось создать файл.",
            error_type="invalid_request_error",
            code="workspace_create_failed",
        )
    response = json_response(
        {
            "session_id": session_id,
            "path": path_value,
            "created": True,
            "version": _workspace_content_version(content_raw),
            "root_path": root_path,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_file_rename(request: web.Request) -> web.Response:
    (
        agent,
        session_id,
        approved_categories,
        principal_id,
        incarnation,
        session_error,
    ) = await _resolve_workspace_session(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    if agent is None:
        return api._model_not_selected_response()
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    old_path_raw = payload.get("old_path")
    new_path_raw = payload.get("new_path")
    if not isinstance(old_path_raw, str) or not old_path_raw.strip():
        return error_response(
            status=400,
            message="old_path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(new_path_raw, str) or not new_path_raw.strip():
        return error_response(
            status=400,
            message="new_path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    old_path = old_path_raw.strip()
    new_path = new_path_raw.strip()
    tool_result_or_error, root_path = await _call_workspace_tool(
        request=request,
        agent=agent,
        session_id=session_id,
        approved_categories=approved_categories,
        tool_name="workspace_rename",
        args={"old_path": old_path, "new_path": new_path},
        raw_input=f"ui:workspace_rename {old_path} -> {new_path}",
        principal_id=principal_id,
        incarnation=incarnation,
    )
    if isinstance(tool_result_or_error, web.Response):
        return tool_result_or_error
    tool_result = tool_result_or_error
    if not tool_result.ok:
        return error_response(
            status=400,
            message=tool_result.error or "Не удалось переименовать файл.",
            error_type="invalid_request_error",
            code="workspace_rename_failed",
        )
    response = json_response(
        {
            "session_id": session_id,
            "old_path": old_path,
            "new_path": new_path,
            "renamed": True,
            "root_path": root_path,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_file_move(request: web.Request) -> web.Response:
    (
        agent,
        session_id,
        approved_categories,
        principal_id,
        incarnation,
        session_error,
    ) = await _resolve_workspace_session(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    if agent is None:
        return api._model_not_selected_response()
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    from_path_raw = payload.get("from_path")
    to_path_raw = payload.get("to_path")
    if not isinstance(from_path_raw, str) or not from_path_raw.strip():
        return error_response(
            status=400,
            message="from_path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(to_path_raw, str) or not to_path_raw.strip():
        return error_response(
            status=400,
            message="to_path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    from_path = from_path_raw.strip()
    to_path = to_path_raw.strip()
    tool_result_or_error, root_path = await _call_workspace_tool(
        request=request,
        agent=agent,
        session_id=session_id,
        approved_categories=approved_categories,
        tool_name="workspace_move",
        args={"from_path": from_path, "to_path": to_path},
        raw_input=f"ui:workspace_move {from_path} -> {to_path}",
        principal_id=principal_id,
        incarnation=incarnation,
    )
    if isinstance(tool_result_or_error, web.Response):
        return tool_result_or_error
    tool_result = tool_result_or_error
    if not tool_result.ok:
        return error_response(
            status=400,
            message=tool_result.error or "Не удалось переместить файл.",
            error_type="invalid_request_error",
            code="workspace_move_failed",
        )
    response = json_response(
        {
            "session_id": session_id,
            "from_path": from_path,
            "to_path": to_path,
            "moved": True,
            "root_path": root_path,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_file_delete(request: web.Request) -> web.Response:
    (
        agent,
        session_id,
        approved_categories,
        principal_id,
        incarnation,
        session_error,
    ) = await _resolve_workspace_session(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    if agent is None:
        return api._model_not_selected_response()
    payload: dict[str, object] = {}
    if request.can_read_body:
        payload_raw, payload_error = await json_object_or_error(request, allow_null=True)
        if payload_error is not None:
            return payload_error
        assert payload_raw is not None
        payload = dict(payload_raw)

    try:
        path_candidate = single_query_value(request.query, "path")
    except ValueError:
        return error_response(
            status=400,
            message="path должен быть один.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(path_candidate, str) or not path_candidate.strip():
        payload_path = payload.get("path")
        path_candidate = payload_path if isinstance(payload_path, str) else ""
    if not path_candidate.strip():
        return error_response(
            status=400,
            message="path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    recursive_raw = payload.get("recursive", False)
    if not isinstance(recursive_raw, bool):
        return error_response(
            status=400,
            message="recursive должен быть bool.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    path_value = path_candidate.strip()
    tool_result_or_error, root_path = await _call_workspace_tool(
        request=request,
        agent=agent,
        session_id=session_id,
        approved_categories=approved_categories,
        tool_name="workspace_delete",
        args={"path": path_value, "recursive": recursive_raw},
        raw_input=f"ui:workspace_delete {path_value}",
        principal_id=principal_id,
        incarnation=incarnation,
    )
    if isinstance(tool_result_or_error, web.Response):
        return tool_result_or_error
    tool_result = tool_result_or_error
    if not tool_result.ok:
        return error_response(
            status=400,
            message=tool_result.error or "Не удалось удалить путь.",
            error_type="invalid_request_error",
            code="workspace_delete_failed",
        )
    response = json_response(
        {
            "session_id": session_id,
            "path": path_value,
            "deleted": True,
            "root_path": root_path,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_patch(request: web.Request) -> web.Response:
    (
        agent,
        session_id,
        approved_categories,
        principal_id,
        incarnation,
        session_error,
    ) = await _resolve_workspace_session(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    if agent is None:
        return api._model_not_selected_response()
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    path_raw = payload.get("path")
    patch_raw = payload.get("patch")
    dry_run_raw = payload.get("dry_run", False)
    if not isinstance(path_raw, str) or not path_raw.strip():
        return error_response(
            status=400,
            message="path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(patch_raw, str) or not patch_raw.strip():
        return error_response(
            status=400,
            message="patch обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(dry_run_raw, bool):
        return error_response(
            status=400,
            message="dry_run должен быть bool.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    path_value = path_raw.strip()
    tool_result_or_error, root_path = await _call_workspace_tool(
        request=request,
        agent=agent,
        session_id=session_id,
        approved_categories=approved_categories,
        tool_name="workspace_patch",
        args={"path": path_value, "patch": patch_raw, "dry_run": dry_run_raw},
        raw_input=f"ui:workspace_patch {path_value}",
        principal_id=principal_id,
        incarnation=incarnation,
    )
    if isinstance(tool_result_or_error, web.Response):
        return tool_result_or_error
    tool_result = tool_result_or_error
    if not tool_result.ok:
        return error_response(
            status=400,
            message=tool_result.error or "Не удалось применить patch.",
            error_type="invalid_request_error",
            code="workspace_patch_failed",
        )
    output_raw = tool_result.data.get("output")
    output = output_raw if isinstance(output_raw, str) else ""
    response = json_response(
        {
            "session_id": session_id,
            "path": path_value,
            "dry_run": dry_run_raw,
            "output": output,
            "root_path": root_path,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_run(request: web.Request) -> web.Response:
    (
        agent,
        session_id,
        approved_categories,
        principal_id,
        incarnation,
        session_error,
    ) = await _resolve_workspace_session(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    if agent is None:
        return api._model_not_selected_response()
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    path_raw = payload.get("path")
    if not isinstance(path_raw, str) or not path_raw.strip():
        return error_response(
            status=400,
            message="path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    path_value = path_raw.strip()
    tool_result_or_error, root_path = await _call_workspace_tool(
        request=request,
        agent=agent,
        session_id=session_id,
        approved_categories=approved_categories,
        tool_name="workspace_run",
        args={"path": path_value},
        raw_input=f"ui:workspace_run {path_value}",
        principal_id=principal_id,
        incarnation=incarnation,
    )
    if isinstance(tool_result_or_error, web.Response):
        return tool_result_or_error
    tool_result = tool_result_or_error
    if not tool_result.ok and type(tool_result.data.get("exit_code")) is not int:
        return error_response(
            status=400,
            message=tool_result.error or "Не удалось выполнить файл.",
            error_type="invalid_request_error",
            code="workspace_run_failed",
        )
    stdout_raw = tool_result.data.get("output")
    stderr_raw = tool_result.data.get("stderr")
    exit_code_raw = tool_result.data.get("exit_code")
    stdout = stdout_raw if isinstance(stdout_raw, str) else ""
    stderr = stderr_raw if isinstance(stderr_raw, str) else ""
    exit_code = exit_code_raw if is_json_int(exit_code_raw) else 0
    response = json_response(
        {
            "session_id": session_id,
            "ok": tool_result.ok,
            "error": tool_result.error,
            "path": path_value,
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "root_path": root_path,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_terminal_run(request: web.Request) -> web.Response:
    (
        agent,
        session_id,
        approved_categories,
        principal_id,
        incarnation,
        session_error,
    ) = await _resolve_workspace_session(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    if agent is None:
        return api._model_not_selected_response()
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    command_raw = payload.get("command")
    cwd_mode_raw = payload.get("cwd_mode", "session_root")
    if not isinstance(command_raw, str) or not command_raw.strip():
        return error_response(
            status=400,
            message="command обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(cwd_mode_raw, str) or cwd_mode_raw.strip() not in {"session_root", "sandbox"}:
        return error_response(
            status=400,
            message="cwd_mode должен быть session_root|sandbox.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    expected = _expected_workspace_target(payload)
    if isinstance(expected, web.Response):
        return expected
    if expected is not None:
        if owner_error := _require_owner(request):
            return owner_error
        if expected.snapshot_sha256 is not None:
            return target_refusal()
        if expected.mode != "desktop" and expected.binding(principal_id, session_id) is None:
            return target_refusal()
    command = command_raw.strip()
    cwd_mode = cwd_mode_raw.strip()
    tool_result_or_error, root_path = await _call_workspace_tool(
        request=request,
        agent=agent,
        session_id=session_id,
        approved_categories=approved_categories,
        tool_name="workspace_terminal_run",
        args={"command": command, "cwd_mode": cwd_mode},
        raw_input=f"ui:workspace_terminal_run {command}",
        principal_id=principal_id,
        incarnation=incarnation,
        expected=expected,
    )
    if isinstance(tool_result_or_error, web.Response):
        return tool_result_or_error
    tool_result = tool_result_or_error
    meta = tool_result.meta or {}
    if (
        expected is not None
        and not tool_result.ok
        and meta.get("reason_code") == "workspace_conflict"
        and meta.get("execution_started") is False
        and tool_result.data.get("publication") in (None, "none")
    ):
        return target_refusal()
    if (
        not tool_result.ok
        and type(tool_result.data.get("exit_code")) is not int
        and not isinstance(tool_result.data.get("publication"), str)
    ):
        reason = (tool_result.meta or {}).get("reason_code")
        if expected is not None and reason == "workspace_conflict":
            return target_refusal()
        return error_response(
            status=503 if reason == "sandbox_execution_unavailable" else 400,
            message=tool_result.error or "Не удалось выполнить команду command runner.",
            error_type="invalid_request_error",
            code=(
                "sandbox_execution_unavailable"
                if reason == "sandbox_execution_unavailable"
                else "workspace_terminal_run_failed"
            ),
        )
    stdout_raw = tool_result.data.get("output")
    stderr_raw = tool_result.data.get("stderr")
    exit_code_raw = tool_result.data.get("exit_code")
    cwd_raw = tool_result.data.get("cwd")
    mode_raw = tool_result.data.get("cwd_mode")
    response = json_response(
        {
            "session_id": session_id,
            "ok": tool_result.ok,
            "error": tool_result.error,
            "stdout": stdout_raw if isinstance(stdout_raw, str) else "",
            "stderr": stderr_raw if isinstance(stderr_raw, str) else "",
            "exit_code": exit_code_raw if is_json_int(exit_code_raw) else None,
            "cwd": cwd_raw if isinstance(cwd_raw, str) else "",
            "cwd_mode": mode_raw if isinstance(mode_raw, str) else cwd_mode,
            "publication": tool_result.data.get("publication"),
            "reason_code": tool_result.data.get("reason_code"),
            "execution_review_required": tool_result.data.get("execution_review_required", False),
            "changed_paths": tool_result.data.get("changed_paths"),
            "root_path": root_path,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_workspace_root_get(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    scope = await _resolve_workspace_read_scope(request)
    if isinstance(scope, web.Response):
        return scope
    session_id, principal_id, incarnation = scope
    selection = await hub.capture_owned_workspace_selection(session_id, principal_id)
    root_path = await _workspace_read_root(hub, session_id, principal_id, incarnation)
    if isinstance(root_path, web.Response):
        return root_path
    workflow = await hub.get_session_workflow(session_id)
    desktop_mode = _normalize_mode_value(workflow.get("mode"), default="ask") == "desktop"
    managed_root: Path | None = None
    readonly_root: Path | None = None
    pool = request.app.get("managed_workspace_pool")
    if isinstance(pool, ManagedWorkspacePool) and not desktop_mode:
        try:
            managed_root = pool.for_principal(principal_id).root
            readonly_root = pool.readonly_root(principal_id)
        except (WorkspaceUnavailable, OSError):
            pass
    _, policy = await _load_effective_session_security(hub=hub, session_id=session_id)
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    target: dict[str, JSONValue] | None = None
    if selection is not None and selection == await hub.capture_owned_workspace_selection(
        session_id, principal_id
    ):
        try:
            target = current_target(
                request, root_path, principal_id, session_id, selection
            ).to_payload()
        except (OSError, WorkspaceUnavailable):
            pass
    if refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation):
        return refusal
    response = json_response(
        {
            "session_id": session_id,
            "root_path": str(root_path),
            "target": target,
            "policy": policy,
            "managed_root_path": str(managed_root) if managed_root is not None else None,
            "readonly_root_path": str(readonly_root) if readonly_root is not None else None,
            "workspace_migration_required": (
                request.app.get("workspace_execution_startup", {}).get("reason_code")
                == "workspace_migration_required"
            ),
            "file_operations": (
                "desktop"
                if desktop_mode
                else "managed"
                if root_path == managed_root
                else "legacy_read_only"
            ),
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


def _session_security_response(
    session_id: str, snapshot: SessionSecuritySnapshot, workspace_root: Path
) -> web.Response:
    profile, overrides = snapshot.profile, snapshot.tools_state
    effective_tools = _build_effective_tools_state(session_override=overrides)
    effective_tools["safe_mode"] = derive_safe_mode_from_policy_profile(profile)
    sources: dict[str, JSONValue] = {
        key: "session_override"
        if overrides is not None and key in overrides
        else "installation_configuration"
        for key in DEFAULT_TOOLS_STATE
        if key != "safe_mode"
    }
    response = json_response(
        {
            "session_id": session_id,
            "security_revision": snapshot.revision,
            "tools_state": effective_tools,
            "tool_sources": {"basis": "configuration_at_refresh", "fields": sources},
            "policy": {"profile": profile},
            "workspace_root": str(workspace_root),
        }
    )
    response.headers["ETag"] = f'"{snapshot.revision}"'
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Cookie, Cf-Access-Jwt-Assertion, Authorization"
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_session_security_get(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    principal_id = _request_principal_id(request)
    if session_id is None or principal_id is None:
        return _session_not_found_response()
    snapshot = await hub.get_session_security_snapshot(session_id, principal_id=principal_id)
    if snapshot is None:
        return _session_not_found_response()
    workspace_root = await _workspace_root_for_session(hub, session_id)
    return _session_security_response(session_id, snapshot, workspace_root)


async def handle_ui_session_security_post(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    if "If-Match" not in request.headers:
        return error_response(
            status=428,
            message="Для сохранения требуется revision прочитанной конфигурации чата.",
            error_type="invalid_request_error",
            code="session_security_precondition_required",
        )
    try:
        expected_etag = (single_header(request, "If-Match") or "").strip()
    except AmbiguousHeaderError:
        expected_etag = ""
    if (
        len(expected_etag) != 34
        or expected_etag[0] != '"'
        or expected_etag[-1] != '"'
        or any(char not in "0123456789abcdef" for char in expected_etag[1:-1])
    ):
        return error_response(
            status=400,
            message="If-Match должен содержать точную revision конфигурации чата.",
            error_type="invalid_request_error",
            code="invalid_session_security_precondition",
        )
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return _session_not_found_response()
    # Bind the policy/tools switch to the incarnation whose
    # ownership was verified, before the body await and the agent
    # lock: import replace/merge-overwrite takes no agent lock
    # and can install a successor under the same id in either
    # window. The security-revision CAS already refused a
    # successor mutation, but as a revision conflict; the
    # incarnation binding makes a same-principal successor read
    # typed session_replaced and a foreign/absent one 404, like
    # the other incarnation-bound mutations.
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if incarnation is None:
        return _session_not_found_response()
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    invalid_top_keys = sorted(
        {str(key).strip() for key in payload if str(key).strip() not in {"tools", "policy"}}
    )
    if invalid_top_keys:
        return error_response(
            status=400,
            message=f"Неподдерживаемые поля: {', '.join(invalid_top_keys)}.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )

    async def incarnation_refusal() -> web.Response | None:
        current = await hub.capture_owned_session_incarnation(session_id, principal_id)
        if current is None:
            return _session_not_found_response()
        if current != incarnation:
            return error_response(
                status=409,
                message="Session was replaced by a newer incarnation.",
                error_type="invalid_request_error",
                code="session_replaced",
            )
        return None

    async with api._agent_lock_for_request(request, session_id):
        # Refuse before reading session state by id: a successor
        # installed during the body await must not lend its
        # workspace root or policy to this request's validation
        # or error details. The CAS below stays the atomic gate
        # for a successor installed after this recheck.
        if (refusal := await incarnation_refusal()) is not None:
            return refusal
        profile: str | None = None
        normalized_tools: dict[str, bool] | None = None
        if "policy" in payload:
            policy_raw = payload.get("policy")
            if not isinstance(policy_raw, dict):
                return error_response(
                    status=400,
                    message="policy должен быть объектом.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            if "profile" in policy_raw:
                profile_raw = policy_raw.get("profile")
                if (
                    not isinstance(profile_raw, str)
                    or profile_raw.strip().lower() not in POLICY_PROFILES
                ):
                    return error_response(
                        status=400,
                        message="policy.profile должен быть sandbox|index|yolo.",
                        error_type="invalid_request_error",
                        code="invalid_request_error",
                    )
                profile = profile_raw.strip().lower()

            if "yolo_armed" in policy_raw:
                return error_response(
                    status=400,
                    message=(
                        "policy.yolo_armed больше не поддерживается; "
                        "используйте только policy.profile."
                    ),
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            if "yolo_armed_at" in policy_raw:
                return error_response(
                    status=400,
                    message="policy.yolo_armed_at больше не поддерживается.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )

            if profile == "yolo":
                # Yolo removes safe mode on the host: raising a session
                # to yolo is owner-only. Members may still lower the
                # profile or choose sandbox/index.
                owner_error = _require_owner(request)
                if owner_error is not None:
                    return owner_error
                confirm_raw = policy_raw.get("yolo_confirm")
                confirm_text_raw = policy_raw.get("yolo_confirm_text")
                confirm_ok = (
                    confirm_raw is True
                    and isinstance(confirm_text_raw, str)
                    and confirm_text_raw.strip().upper() == "YOLO"
                )
                if not confirm_ok:
                    return error_response(
                        status=400,
                        message=(
                            "Для включения YOLO требуется подтверждение "
                            "(yolo_confirm=true, yolo_confirm_text='YOLO')."
                        ),
                        error_type="invalid_request_error",
                        code="yolo_confirmation_required",
                    )

            workspace_root = await _workspace_root_for_session(hub, session_id)
            current_policy = await hub.get_session_policy(session_id)
            current_profile = _normalize_policy_profile(current_policy.get("profile"))
            target_profile = profile or current_profile
            try:
                _resolve_owned_root_candidate(
                    request,
                    session_id,
                    str(workspace_root),
                    policy_profile=target_profile,
                )
            except ValueError as exc:
                # The root was read by id; if a successor landed
                # during that read, its root must not leave in
                # this error's details.
                if (refusal := await incarnation_refusal()) is not None:
                    return refusal
                return error_response(
                    status=409,
                    message=str(exc),
                    error_type="invalid_request_error",
                    code="policy_root_incompatible",
                    details={
                        "session_id": session_id,
                        "workspace_root": str(workspace_root),
                        "policy_profile": target_profile,
                    },
                )

        if "tools" in payload:
            tools_raw = payload.get("tools")
            if not isinstance(tools_raw, dict):
                return error_response(
                    status=400,
                    message="tools должен быть объектом.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            state_raw = tools_raw.get("state")
            if not isinstance(state_raw, dict):
                return error_response(
                    status=400,
                    message="tools.state должен быть объектом.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            if "safe_mode" in state_raw:
                return error_response(
                    status=400,
                    message=(
                        "tools.state.safe_mode больше не поддерживается; "
                        "safe mode определяется через policy.profile."
                    ),
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            unknown_tools = sorted(
                {
                    str(key).strip()
                    for key in state_raw
                    if str(key).strip() not in DEFAULT_TOOLS_STATE
                }
            )
            if unknown_tools:
                return error_response(
                    status=400,
                    message=f"Неизвестные tools ключи: {', '.join(unknown_tools)}.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            normalized_tools = _normalize_tools_state_payload(state_raw)
            if len(normalized_tools) != len(state_raw):
                return error_response(
                    status=400,
                    message="tools.state должен быть bool map.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
        # Все части payload проверены до единой CAS-записи.
        # The root is read before the CAS, not refetched by id
        # after it: a successor installed after the commit must
        # not lend its workspace root to this response.
        workspace_root = await _workspace_root_for_session(hub, session_id)
        try:
            snapshot = await hub.compare_and_set_session_security(
                session_id,
                principal_id=principal_id,
                expected_revision=expected_etag[1:-1],
                profile=profile,
                tools_state=normalized_tools,
                expected_incarnation=incarnation,
            )
        except PermissionError:
            return _session_not_found_response()
        except SessionReplacedError:
            return error_response(
                status=409,
                message="Session was replaced by a newer incarnation.",
                error_type="invalid_request_error",
                code="session_replaced",
            )
        except ValueError:
            return error_response(
                status=409,
                message="Конфигурация чата изменилась. Прочитайте её заново перед сохранением.",
                error_type="invalid_request_error",
                code="session_security_revision_conflict",
            )
        return _session_security_response(session_id, snapshot, workspace_root)
