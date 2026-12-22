from __future__ import annotations

from aiohttp import web

from core.desktop_policy import (
    DesktopApprovalCapacityError,
    DesktopApprovalRule,
    DesktopApprovalScope,
    DesktopPolicyStore,
    PolicyEffect,
)
from server.http.common.auth import _request_principal_id, _require_owner
from server.http.common.desktop_approval_read_view import project_saved_desktop_rule
from server.http.common.json_body import json_object_or_error
from server.http.common.query_params import parse_enum_query_param, single_query_value
from server.http.common.responses import error_response, json_response
from server.metrics import increment_metric
from shared.identity import principal_subject


async def handle_desktop_approval_rules_list(request: web.Request) -> web.Response:
    try:
        view_present = single_query_value(request.query, "view") is not None
    except ValueError:
        # Duplicated view: route to the read view, which refuses it
        # with the typed error after the owner check.
        view_present = True
    if view_present:
        return _settings_read_view(request)
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    principal_id = _request_principal_id(request)
    if principal_id is None:
        raise RuntimeError("Owner request has no principal")
    store: DesktopPolicyStore = request.app["desktop_policy_store"]
    try:
        rules = store.list_rules(subject_principal_id=principal_id)
    except (OSError, ValueError) as exc:
        return error_response(
            status=409,
            message=f"Не удалось прочитать Desktop approval rules: {exc}",
            error_type="invalid_request_error",
            code="desktop_approval_store_invalid",
            details={
                "path": str(store.path),
                "load_errors": store.list_load_errors(),
                "recovery_endpoint": "/ui/api/desktop/approvals/reset-invalid",
            },
        )
    return json_response(
        {
            "ok": True,
            "rules": [rule.to_dict() for rule in rules],
            "load_warnings": store.list_load_errors(),
        }
    )


def _settings_read_view(request: web.Request) -> web.Response:
    def private(response: web.Response) -> web.Response:
        response.headers["Cache-Control"] = "no-store"
        response.headers["Vary"] = "Cookie, Cf-Access-Jwt-Assertion, Authorization"
        return response

    owner_error = _require_owner(request)
    if owner_error is not None:
        return private(owner_error)
    try:
        view = parse_enum_query_param(request.query, "view", allowed=("settings",), default=None)
    except ValueError:
        view = None
    if view != "settings":
        return private(
            error_response(
                status=400,
                message="Unknown Desktop rules view.",
                error_type="invalid_request_error",
                code="invalid_desktop_rules_view",
            )
        )
    principal = _request_principal_id(request)
    if principal is None:
        raise RuntimeError("Owner request has no principal")
    store: DesktopPolicyStore = request.app["desktop_policy_store"]
    try:
        rules = store.inspect_rules(subject_principal_id=principal)
    except (OSError, ValueError):
        return private(
            error_response(
                status=409,
                message="Saved Desktop rules are unavailable.",
                error_type="invalid_request_error",
                code="desktop_approval_store_invalid",
            )
        )
    return private(
        json_response(
            {
                "basis": "saved_desktop_rules_at_refresh",
                "preferences_subject": principal_subject(principal),
                "rules": [project_saved_desktop_rule(rule) for rule in rules],
            }
        )
    )


async def handle_desktop_approval_rule_create(request: web.Request) -> web.Response:
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    principal_id = _request_principal_id(request)
    if principal_id is None:
        raise RuntimeError("Owner request has no principal")
    payload, error = await _json_object(request)
    if error is not None:
        return error
    if payload is None:
        raise RuntimeError("JSON helper returned no payload and no error")
    try:
        effect = _effect(payload.get("effect"))
        scope = DesktopApprovalScope.from_dict(payload.get("scope"))
        description_raw = payload.get("description")
        rule = DesktopApprovalRule.create(
            effect=effect,
            scope=scope,
            source="persistent",
            description=description_raw if isinstance(description_raw, str) else "",
            subject_principal_id=principal_id,
        )
        store: DesktopPolicyStore = request.app["desktop_policy_store"]
        rule = store.add_rule(rule)
    except DesktopApprovalCapacityError:
        increment_metric("request_resource_denials_total", reason="approval_limit")
        return error_response(
            status=503,
            message="Desktop approval rule capacity exceeded.",
            error_type="server_error",
            code="desktop_approval_capacity_exceeded",
        )
    except (OSError, ValueError) as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_desktop_approval_rule",
        )
    return json_response({"ok": True, "rule": rule.to_dict()}, status=201)


async def handle_desktop_approval_rule_update(request: web.Request) -> web.Response:
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    payload, error = await _json_object(request)
    if error is not None:
        return error
    if payload is None:
        raise RuntimeError("JSON helper returned no payload and no error")
    rule_id = request.match_info.get("rule_id", "").strip()
    try:
        effect = _effect(payload.get("effect")) if "effect" in payload else None
        scope = DesktopApprovalScope.from_dict(payload.get("scope")) if "scope" in payload else None
        description_raw = payload.get("description")
        description = description_raw if isinstance(description_raw, str) else None
        store: DesktopPolicyStore = request.app["desktop_policy_store"]
        updated = store.update_rule(
            rule_id,
            effect=effect,
            scope=scope,
            description=description,
        )
    except (OSError, ValueError) as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_desktop_approval_rule",
        )
    if updated is None:
        return error_response(
            status=404,
            message="Desktop approval rule не найден.",
            error_type="invalid_request_error",
            code="desktop_approval_rule_not_found",
        )
    return json_response({"ok": True, "rule": updated.to_dict()})


async def handle_desktop_approval_rule_delete(request: web.Request) -> web.Response:
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    rule_id = request.match_info.get("rule_id", "").strip()
    store: DesktopPolicyStore = request.app["desktop_policy_store"]
    try:
        removed = store.remove_rule(rule_id)
    except (OSError, ValueError) as exc:
        return error_response(
            status=500,
            message=f"Не удалось удалить Desktop approval rule: {exc}",
            error_type="internal_error",
            code="desktop_approval_store_error",
        )
    if not removed:
        return error_response(
            status=404,
            message="Desktop approval rule не найден.",
            error_type="invalid_request_error",
            code="desktop_approval_rule_not_found",
        )
    return json_response({"ok": True, "removed_rule_id": rule_id})


async def handle_desktop_approval_rules_reset_invalid(request: web.Request) -> web.Response:
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    payload, error = await _json_object(request)
    if error is not None:
        return error
    if payload is None:
        raise RuntimeError("JSON helper returned no payload and no error")
    if payload.get("confirm") is not True:
        return error_response(
            status=400,
            message="Для reset повреждённого Desktop approval store требуется confirm=true.",
            error_type="invalid_request_error",
            code="desktop_approval_reset_confirmation_required",
        )
    store: DesktopPolicyStore = request.app["desktop_policy_store"]
    try:
        discarded_errors = store.reset_invalid_store()
    except (OSError, ValueError) as exc:
        return error_response(
            status=409,
            message=str(exc),
            error_type="invalid_request_error",
            code="desktop_approval_store_not_invalid",
        )
    return json_response(
        {
            "ok": True,
            "rules": [],
            "discarded_load_errors": discarded_errors,
        }
    )


async def _json_object(
    request: web.Request,
) -> tuple[dict[str, object] | None, web.Response | None]:
    payload, error = await json_object_or_error(request)
    if error is not None:
        return None, error
    assert payload is not None
    return {str(key): value for key, value in payload.items()}, None


def _effect(value: object) -> PolicyEffect:
    if value == "allow":
        return "allow"
    if value == "ask":
        return "ask"
    if value == "deny":
        return "deny"
    raise ValueError("effect должен быть allow|ask|deny")
