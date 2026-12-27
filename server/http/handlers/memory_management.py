from __future__ import annotations

import asyncio
import sqlite3
from typing import Literal, cast

from aiohttp import web

from config.http_server_config import HttpAuthConfig
from memory.management import MemoryManagement
from server import http_api as api
from server.http.common.auth import _owner_principal_id, _request_principal_id
from server.http.common.json_body import (
    StrictJsonError,
    has_json_content_type,
    note_unsupported_media_type,
    read_json_object,
)
from server.http.common.query_params import parse_int_query_param, single_query_value
from server.http.common.responses import error_response, json_response
from server.http.common.singleton_headers import (
    AmbiguousHeaderError,
    single_header,
)
from server.principal_storage import principal_storage_paths
from shared.identity import principal_subject
from shared.models import JSONValue

_STATUS = {
    "memory_item_not_found": 404,
    "memory_revision_conflict": 409,
    "memory_delete_not_found": 404,
    "memory_delete_conflict": 409,
    "memory_delete_expired": 410,
    "memory_storage_unavailable": 503,
}


def _error(code: str, status: int = 400) -> web.Response:
    return error_response(
        status=_STATUS.get(code, status),
        message="Операция Memory не выполнена.",
        error_type="invalid_request_error",
        code=code,
    )


async def _handle(
    request: web.Request, action: Literal["list", "preview", "confirm", "edit"]
) -> web.Response:
    principal = _request_principal_id(request)
    if principal is None:
        return _error("unauthorized", 401)
    auth = cast(HttpAuthConfig, request.app["auth_config"])
    paths = principal_storage_paths(
        principal_id=principal,
        owner_principal_id=_owner_principal_id(auth),
        memory_root=api.PROJECT_ROOT / "memory",
    )
    payload: object = None
    if action != "list":
        try:
            fetch_site = single_header(request, "Sec-Fetch-Site")
        except AmbiguousHeaderError:
            fetch_site = "ambiguous"
        if fetch_site in {"cross-site", "ambiguous"}:
            return _error("memory_cross_site_forbidden", 403)
        if not has_json_content_type(request):
            note_unsupported_media_type(request)
            return _error("memory_json_required", 415)
        try:
            payload = await read_json_object(request)
        except StrictJsonError:
            return _error("memory_payload_invalid")
    if action == "preview":
        if (
            not isinstance(payload, dict)
            or set(payload) != {"atom_id", "revision"}
            or not all(isinstance(payload[k], str) and payload[k] for k in ("atom_id", "revision"))
        ):
            return _error("memory_payload_invalid")
    elif action == "edit":
        if (
            not isinstance(payload, dict)
            or set(payload) != {"atom_id", "revision", "value_json", "summary_text", "confirm"}
            or payload["confirm"] is not True
            or not all(
                isinstance(payload[k], str) and payload[k] and len(payload[k]) <= 128
                for k in ("atom_id", "revision")
            )
            or not isinstance(payload["summary_text"], str)
            or not payload["summary_text"].strip()
            or len(payload["summary_text"]) > 500
        ):
            return _error("memory_confirmation_required")
    elif action == "confirm":
        if (
            not isinstance(payload, dict)
            or set(payload) != {"operation_id", "confirm"}
            or payload["confirm"] is not True
            or not isinstance(payload["operation_id"], str)
            or not payload["operation_id"]
            or len(payload["operation_id"]) > 128
        ):
            return _error("memory_confirmation_required")
    try:
        # Same 1..100 bound the store enforces, checked canonically
        # here so a non-canonical or duplicated limit never reaches it.
        limit = parse_int_query_param(request.query, "limit", default=50, minimum=1, maximum=100)
    except ValueError:
        return _error("memory_page_limit_invalid")
    assert limit is not None
    try:
        cursor = single_query_value(request.query, "cursor")
    except ValueError:
        return _error("memory_page_cursor_invalid")

    def run() -> dict[str, JSONValue]:
        service = MemoryManagement(
            canonical_path=paths.canonical_atoms_db,
            vectors_path=paths.vectors_db,
            principal_id=principal,
        )
        try:
            if action == "list":
                return service.list_items(cursor=cursor, limit=limit)
            if not isinstance(payload, dict):
                raise ValueError("memory_payload_invalid")
            if action == "preview":
                atom_id, revision = payload["atom_id"], payload["revision"]
                if not isinstance(atom_id, str) or not isinstance(revision, str):
                    raise ValueError("memory_payload_invalid")
                return service.preview(atom_id, revision)
            if action == "edit":
                result = service.edit(
                    atom_id=cast(str, payload["atom_id"]),
                    revision=cast(str, payload["revision"]),
                    value_json=cast(JSONValue, payload["value_json"]),
                    summary_text=cast(str, payload["summary_text"]),
                )
                if result.ok:
                    return {**result.data, "subject": service.subject}
                code = result.meta.get("code") if isinstance(result.meta, dict) else None
                if code in {"memory_item_not_found", "memory_revision_conflict"}:
                    raise ValueError(str(code))
                raise ValueError("memory_storage_unavailable")
            operation_id = payload["operation_id"]
            if not isinstance(operation_id, str):
                raise ValueError("memory_payload_invalid")
            result = service.confirm(operation_id)
            status = result.data.get("status")
            if result.ok and status == "deleted":
                return {"status": "deleted", "subject": service.subject}
            if isinstance(status, str) and status in {"not_found", "conflict", "expired"}:
                raise ValueError("memory_delete_" + status)
            raise ValueError("memory_storage_unavailable")
        finally:
            service.close()

    try:
        data = await asyncio.to_thread(run)
    except ValueError as exc:
        code = str(exc)
        return _error(
            code if code.startswith("memory_") else "memory_storage_unavailable",
            400 if code.startswith("memory_") else 503,
        )
    except (sqlite3.Error, OSError):
        return _error("memory_storage_unavailable", 503)
    data["preferences_subject"] = principal_subject(principal)
    return json_response(data)


async def _private_response(
    request: web.Request, action: Literal["list", "preview", "confirm", "edit"]
) -> web.Response:
    response = await _handle(request, action)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Cf-Access-Jwt-Assertion, Cookie"
    return response


async def handle_memory_items(request: web.Request) -> web.Response:
    return await _private_response(request, "list")


async def handle_memory_delete_preview(request: web.Request) -> web.Response:
    return await _private_response(request, "preview")


async def handle_memory_delete_confirm(request: web.Request) -> web.Response:
    return await _private_response(request, "confirm")


async def handle_memory_edit_confirm(request: web.Request) -> web.Response:
    return await _private_response(request, "edit")
