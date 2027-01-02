from __future__ import annotations

import asyncio
import io
import os
import re
import shlex
import subprocess
import time
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

from aiohttp import web

from llm.chatgpt_plan import ChatGPTPlanError
from llm.types import is_chatgpt_plan_provider
from server import http_api as api
from server.agent_provider import ScopedAgentProvider
from server.http.common import ui_settings
from server.http.common.auth import (
    _key_access_for_request,
    _request_identity,
    _require_owner,
    _single_session_header,
)
from server.http.common.chat_cancellation import ChatCancellationRegistry
from server.http.common.history_cursor import (
    HistoryCursor,
    HistoryCursorStaleError,
    decode_history_cursor,
    encode_history_cursor,
)
from server.http.common.json_body import json_object_or_error
from server.http.common.key_delegation import KeyAccessContext, ProviderKeyDelegationRequired
from server.http.common.mode_transitions import auto_run_active, build_mode_transitions
from server.http.common.model_config_snapshot import build_model_config_snapshot
from server.http.common.plan_cancellation import PlanCancellationRegistry
from server.http.common.query_params import (
    parse_bool_query_param,
    parse_enum_query_param,
    parse_int_query_param,
    single_query_value,
)
from server.http.common.responses import download_response, error_response, json_response
from server.http.common.route_options import (
    InvalidRouteOptionsError,
    config_for_route_identity,
    options_from_dict,
    options_to_dict,
    parse_route_options_payload,
    route_options_payload,
)
from server.http.common.runtime_contract import (
    AgentProtocol,
    RuntimeModelStateProtocol,
    _agent_scope,
    _resolve_runtime_main_for_session,
)
from server.http.common.singleton_headers import (
    AmbiguousHeaderError,
    single_header,
)
from server.http.common.ui_settings import _load_provider_instance, _load_provider_instances
from server.http.handlers.chatgpt_plan import (
    chatgpt_plan_context,
    chatgpt_plan_error,
    chatgpt_plan_forbidden,
    check_chatgpt_plan_origin,
    require_chatgpt_plan,
)
from server.http_api import (
    SUPPORTED_MODEL_PROVIDERS,
    UI_SESSION_HEADER,
    _agent_lock_for_request,
    _artifact_file_payload,
    _artifact_mime_from_ext,
    _closest_model_suggestion,
    _decision_with_status,
    _ensure_session_owned,
    _normalize_provider,
    _normalize_ui_decision,
    _parse_imported_session,
    _read_workspace_file_bytes,
    _request_principal_id,
    _resolve_ui_session_id_for_principal,
    _safe_zip_entry_name,
    _sanitize_download_filename,
    _serialize_persisted_session,
    _session_not_found_response,
    _utc_iso,
    _workspace_root_for_session,
)
from server.ui_hub import (
    MAX_FOLDER_NAME_LENGTH,
    MAX_SESSION_ID_LENGTH,
    MAX_SESSION_MODEL_ID_LENGTH,
    MAX_SESSION_TITLE_LENGTH,
    DurableHistoryUnavailableError,
    FolderCapacityError,
    FolderNameConflictError,
    FolderNameTooLongError,
    MessageHistoryConflictError,
    SessionCapacityError,
    SessionIdTooLongError,
    SessionModelIdTooLongError,
    SessionReplacedError,
    SessionTitleTooLongError,
    UIHub,
)
from server.ui_session_storage import (
    MAX_ORIGINAL_HISTORY_PAGE,
    OriginalHistoryPageTooLargeError,
    OriginalHistorySequenceError,
    PersistedSession,
    PrimarySessionConflictError,
    PrimarySessionUnavailableError,
    TranscriptExportChangedError,
    TranscriptExportIncompleteError,
)
from shared.models import JSONValue
from tools.terminal_tool import TerminalTool

OLLAMA_STARTUP_TIMEOUT_SECONDS = 8.0
OLLAMA_STARTUP_POLL_SECONDS = 0.35
OLLAMA_LOG_PATH = Path(".run") / "ollama.log"


async def handle_ui_chats_export(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    try:
        sessions = await hub.export_sessions(principal_id)
    except TranscriptExportIncompleteError:
        return error_response(
            status=409,
            message="Export paused: saved chat history includes older messages that this "
            "export format cannot include. Originals remain stored; no partial export was created.",
            error_type="invalid_request_error",
            code="transcript_export_incomplete",
        )
    except TranscriptExportChangedError:
        return error_response(
            status=409,
            message="Chat history changed; no export was created.",
            error_type="invalid_request_error",
            code="transcript_export_changed",
        )
    payload_sessions = [_serialize_persisted_session(item) for item in sessions]
    return json_response(
        {
            "exported_at": _utc_iso(),
            "count": len(payload_sessions),
            "sessions": payload_sessions,
        },
    )


async def handle_ui_chats_import(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    sessions_raw = payload.get("sessions")
    if not isinstance(sessions_raw, list):
        return error_response(
            status=400,
            message="sessions должен быть списком.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    mode: Literal["replace", "merge"] = "replace"
    raw_mode = payload.get("mode")
    if isinstance(raw_mode, str):
        normalized_mode = raw_mode.strip().lower()
        if normalized_mode in {"replace", "merge"}:
            mode = cast(Literal["replace", "merge"], normalized_mode)
        else:
            return error_response(
                status=400,
                message="mode должен быть replace или merge.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )

    sessions: list[PersistedSession] = []
    sanitization_report: dict[str, int] = {}
    for index, item in enumerate(sessions_raw):
        parsed = _parse_imported_session(
            item,
            principal_id=principal_id,
            sanitization_report=sanitization_report,
        )
        if parsed is None:
            return error_response(
                status=400,
                message=f"sessions[{index}] имеет некорректный формат.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        sessions.append(parsed)
    try:
        imported = await hub.import_sessions(sessions, principal_id=principal_id, mode=mode)
    except SessionIdTooLongError:
        return error_response(
            status=400,
            message="session_id в импорте слишком длинный; существующие сессии не изменены.",
            error_type="invalid_request_error",
            code="session_id_too_long",
        )
    except SessionCapacityError:
        return error_response(
            status=409,
            message="Import exceeds session capacity; existing sessions are unchanged.",
            error_type="invalid_request_error",
            code="session_capacity_exceeded",
        )
    return json_response(
        {
            "imported": imported,
            "mode": mode,
            # Import never grants host privileges; report what was
            # stripped or downgraded so the client can say so honestly.
            "sanitized": sanitization_report,
        },
    )


async def handle_ui_models(request: web.Request) -> web.Response:
    identity = _request_identity(request)
    owner = identity is not None and identity.role == "owner"
    try:
        provider_query = (single_query_value(request.query, "provider") or "").strip().lower()
        summary_only = parse_bool_query_param(request.query, "summary")
        strict = parse_bool_query_param(request.query, "strict")
        discovery_only = parse_bool_query_param(request.query, "discovery_only")
        skip_custom_probe = parse_bool_query_param(request.query, "skip_custom_probe")
    except ValueError:
        return error_response(
            status=400,
            message="Query-параметры provider/summary/strict/discovery_only/"
            "skip_custom_probe должны быть каноническими и без дублей.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if is_chatgpt_plan_provider(provider_query):
        return await _chatgpt_plan_model_catalog(request, provider_query)
    providers: list[str]
    if provider_query:
        normalized = _normalize_provider(provider_query)
        if normalized is None:
            return error_response(
                status=400,
                message=f"Неизвестный провайдер: {provider_query}",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        providers = [normalized]
    else:
        providers = sorted(SUPPORTED_MODEL_PROVIDERS | _load_provider_instances().keys())
    if any(_load_provider_instance(provider) is not None for provider in providers):
        owner_error = _require_owner(request)
        if owner_error is not None:
            if provider_query:
                return owner_error
            providers = [
                provider for provider in providers if _load_provider_instance(provider) is None
            ]
    payload_items: list[dict[str, JSONValue]] = []
    if summary_only and not provider_query:
        for provider in providers:
            instance = _load_provider_instance(provider)
            payload_items.append(
                {
                    "provider": provider,
                    "display_name": instance["display_name"] if instance else provider,
                    "models": [],
                    "model_capabilities": {},
                    "error": None,
                    "catalog_source": "not_checked",
                }
            )
        return await _provider_list_response(request, payload_items, include_plan=True)
    for provider in providers:
        instance = _load_provider_instance(provider)
        if instance is not None and skip_custom_probe and not provider_query:
            # Initial diagnostics must not network-probe saved custom
            # endpoints (one unreachable endpoint stalls Settings open by
            # ~20s); explicit ?provider=custom-... discovery still probes.
            payload_items.append(
                {
                    "provider": provider,
                    "display_name": instance["display_name"],
                    "models": [],
                    "model_capabilities": {},
                    "error": None,
                    "catalog_source": "not_checked",
                }
            )
            continue
        catalog_status: str | None = None
        model_capabilities: dict[str, dict[str, JSONValue]] = {}
        if instance is not None:
            try:
                key = api._resolve_provider_api_key(
                    provider, access=_key_access_for_request(request), purpose="catalog"
                )
            except ProviderKeyDelegationRequired:
                key = None
            if key:
                models, catalog_status, error_text = await asyncio.to_thread(
                    ui_settings._probe_openai_models,
                    instance["base_url"],
                    key,
                    discovery_only=discovery_only,
                )
            else:
                models, catalog_status, error_text = (
                    [],
                    "invalid_api_key",
                    "Для провайдера не сохранён API-ключ.",
                )
        else:
            if strict or discovery_only:
                models, model_capabilities, error_text = await asyncio.to_thread(
                    api._fetch_provider_catalog,
                    provider,
                    access=_key_access_for_request(request),
                    allow_local_fallback=False,
                    discovery_only=discovery_only,
                )
            else:
                models, model_capabilities, error_text = await asyncio.to_thread(
                    api._fetch_provider_catalog,
                    provider,
                    access=_key_access_for_request(request),
                )
        catalog_source = "unverified"
        if provider == "inception" and not discovery_only:
            catalog_source = "documented"
        elif (strict or discovery_only or instance is not None) and error_text is None:
            catalog_source = "endpoint"
        if error_text is not None and not owner:
            # Raw catalog fetch errors can carry endpoint details of
            # the installation configuration; a member only needs to
            # know the catalog is unavailable.
            error_text = "Каталог провайдера недоступен."
        payload_items.append(
            {
                "provider": provider,
                "display_name": instance["display_name"] if instance else provider,
                "models": models,
                "model_capabilities": model_capabilities,
                "error": error_text,
                "status": catalog_status,
                "catalog_source": catalog_source,
            }
        )
    return await _provider_list_response(request, payload_items, include_plan=not provider_query)


def _plan_catalog_row(
    provider: str,
    label: str,
    models: dict[str, str] | None = None,
    *,
    quota_locked: bool = False,
) -> dict[str, JSONValue]:
    return {
        "provider": provider,
        "display_name": f"Подписка ChatGPT · {label}",
        "models": list(models) if models is not None else [],
        "model_display_names": dict[str, JSONValue](models or {}),
        "error": None,
        "catalog_source": "endpoint" if models is not None else "not_checked",
        # Producer-proven quota lock for this principal+account;
        # no remainder/reset is known or claimed.
        "quota_locked": quota_locked,
    }


async def _provider_list_response(
    request: web.Request, items: list[dict[str, JSONValue]], *, include_plan: bool
) -> web.Response:
    context = chatgpt_plan_context(request) if include_plan else None
    if context is not None:
        plan, principal = context
        try:
            accounts = await asyncio.to_thread(plan.accounts, principal)
        except ChatGPTPlanError:
            # The owner can inspect the account status in Settings.
            accounts = []
        for account in accounts:
            provider, label = account.get("provider"), account.get("label")
            if (
                isinstance(provider, str)
                and is_chatgpt_plan_provider(provider)
                and isinstance(label, str)
            ):
                hub: UIHub = request.app["ui_hub"]
                principal_id = _request_principal_id(request) or ""
                locked = await hub.get_plan_quota_lock(principal_id, provider) is not None
                items.append(_plan_catalog_row(provider, label, quota_locked=locked))
    response = json_response({"providers": items})
    if include_plan:
        response.headers["Cache-Control"] = "no-store"
    return response


async def _chatgpt_plan_model_catalog(request: web.Request, provider: str) -> web.Response:
    try:
        plan, principal = require_chatgpt_plan(request)
        accounts = await asyncio.to_thread(plan.accounts, principal)
        label = next(
            (account.get("label") for account in accounts if account.get("provider") == provider),
            None,
        )
        if not isinstance(label, str):
            raise ChatGPTPlanError(
                "chatgpt_plan_grant_unavailable",
                "Выбранное подключение ChatGPT больше недоступно.",
                status=409,
            )
        models = await asyncio.to_thread(plan.catalog, principal, provider)
    except PermissionError:
        return chatgpt_plan_forbidden()
    except ChatGPTPlanError as exc:
        return chatgpt_plan_error(exc)
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request) or ""
    locked = await hub.get_plan_quota_lock(principal_id, provider) is not None
    response = json_response(
        {"providers": [_plan_catalog_row(provider, label, models, quota_locked=locked)]}
    )
    response.headers["Cache-Control"] = "no-store"
    return response


def _fetch_local_ollama_models(
    access: KeyAccessContext,
) -> tuple[list[str], str | None]:
    return api._fetch_provider_models("local", access=access, allow_local_fallback=False)


def _start_ollama_process() -> None:
    command_raw = os.getenv("OLLAMA_BIN", "ollama").strip() or "ollama"
    command = shlex.split(command_raw)
    if not command:
        command = ["ollama"]
    log_path = OLLAMA_LOG_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("ab")
    try:
        subprocess.Popen(  # noqa: S603
            [*command, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except Exception:
        log_file.close()
        raise
    log_file.close()


def _wait_for_local_ollama(
    access: KeyAccessContext,
    *,
    fetch_models: Callable[
        [KeyAccessContext], tuple[list[str], str | None]
    ] = _fetch_local_ollama_models,
) -> tuple[list[str], str | None]:
    deadline = time.monotonic() + OLLAMA_STARTUP_TIMEOUT_SECONDS
    last_error: str | None = None
    while time.monotonic() < deadline:
        models, error_text = fetch_models(access)
        if error_text is None:
            return models, None
        last_error = error_text
        time.sleep(OLLAMA_STARTUP_POLL_SECONDS)
    return [], last_error or "Ollama не ответил до истечения таймаута запуска."


def _start_local_ollama_runtime(access: KeyAccessContext) -> dict[str, JSONValue]:
    models, error_text = _fetch_local_ollama_models(access)
    if error_text is None:
        return {"status": "already_running", "models": models}
    try:
        _start_ollama_process()
    except FileNotFoundError:
        return {
            "status": "error",
            "models": [],
            "error": "Команда ollama не найдена. Установите Ollama или задайте OLLAMA_BIN.",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "error",
            "models": [],
            "error": f"Не удалось запустить Ollama: {exc}",
        }
    models, wait_error = _wait_for_local_ollama(access)
    if wait_error is not None:
        return {"status": "error", "models": [], "error": wait_error}
    return {"status": "started", "models": models}


async def handle_ui_local_ollama_start(request: web.Request) -> web.Response:
    # Starting a host process is an owner-only global side effect,
    # like the TTS and embeddings-download gates.
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    result = await asyncio.to_thread(_start_local_ollama_runtime, _key_access_for_request(request))
    if result.get("status") == "error":
        error_raw = result.get("error")
        message = error_raw if isinstance(error_raw, str) else "Не удалось запустить Ollama."
        return error_response(
            status=502,
            message=message,
            error_type="provider_error",
            code="local_ollama_unavailable",
            details={"models": result.get("models", [])},
        )
    return json_response({"provider": "local", **result})


async def _confirmed_selected_model_details(
    request: web.Request,
    hub: UIHub,
    *,
    session_id: str,
    principal_id: str,
    incarnation: str,
    expected_revision: int | None = None,
) -> dict[str, JSONValue]:
    """Refusal detail naming the current selection, or nothing.

    The runtime resolver is scoped by session id alone, so its
    answer is only shown when the owned incarnation, the persisted
    selection, the session revision and the override/global sources
    are all unchanged across the resolution (and, inside the agent
    lock, still match the revision the switch CAS captured). Any
    doubt -- a successor incarnation, a concurrent switch, a
    changed default -- omits the detail instead of showing a
    cached, unconfirmed or foreign selection; the refusal itself
    and its code are unaffected.
    """
    try:
        state_before = await hub.get_session_model_and_options(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except SessionReplacedError:
        return {}
    if state_before is None:
        return {}
    runtime_model_state = cast(RuntimeModelStateProtocol, request.app["runtime_model_state"])
    revision_before = await runtime_model_state.get_session_revision(session_id)
    if expected_revision is not None and revision_before != expected_revision:
        return {}
    override_before = await runtime_model_state.get_session_override(session_id)
    global_before = await runtime_model_state.get_global_main()
    resolved = await _resolve_runtime_main_for_session(request, session_id)
    if await hub.capture_owned_session_incarnation(session_id, principal_id) != incarnation:
        return {}
    try:
        state_after = await hub.get_session_model_and_options(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except SessionReplacedError:
        return {}
    if state_after is None or state_after != state_before:
        return {}
    revision_after = await runtime_model_state.get_session_revision(session_id)
    if revision_after != revision_before:
        return {}
    if expected_revision is not None and revision_after != expected_revision:
        return {}
    if await runtime_model_state.get_session_override(session_id) != override_before:
        return {}
    if await runtime_model_state.get_global_main() != global_before:
        return {}
    # The resolved route must agree with the confirmed sources in
    # resolver precedence order; a disagreement is unconfirmed.
    persisted = state_before[0]
    if override_before is not None:
        if resolved != override_before:
            return {}
    elif persisted is not None:
        if resolved is not None and (
            resolved.provider != persisted["provider"] or resolved.model != persisted["model"]
        ):
            return {}
    elif resolved != global_before:
        return {}
    selected: JSONValue = (
        {"provider": resolved.provider, "model": resolved.model}
        if resolved is not None
        else persisted
    )
    return {"selected_model": selected}


async def handle_ui_session_model(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    options_present = "options" in payload
    try:
        requested_options = (
            parse_route_options_payload(payload.get("options")) if options_present else None
        )
    except InvalidRouteOptionsError as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_route_options",
        )
    provider_raw = str(payload.get("provider") or "").strip()
    model_raw = str(payload.get("model") or "").strip()
    if not provider_raw or not model_raw:
        return error_response(
            status=400,
            message="Нужны provider и model.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if len(model_raw) > MAX_SESSION_MODEL_ID_LENGTH:
        return error_response(
            status=400,
            message=f"model должен быть не длиннее {MAX_SESSION_MODEL_ID_LENGTH} символов.",
            error_type="invalid_request_error",
            code="model_id_too_long",
        )
    plan_provider = is_chatgpt_plan_provider(provider_raw)
    provider = provider_raw if plan_provider else _normalize_provider(provider_raw)
    if provider is None:
        return error_response(
            status=400,
            message=f"Неизвестный провайдер: {provider_raw}",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    instance = _load_provider_instance(provider)
    if instance is not None:
        owner_error = _require_owner(request)
        if owner_error is not None:
            return owner_error
    plan_context = None
    if plan_provider:
        try:
            plan_context = require_chatgpt_plan(request)
        except PermissionError:
            return chatgpt_plan_forbidden()
        except ChatGPTPlanError as exc:
            return chatgpt_plan_error(exc)
        if (origin_error := check_chatgpt_plan_origin(request)) is not None:
            return origin_error
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None or session_id is None:
        return session_error or _session_not_found_response()
    # Bind the switch to the incarnation whose ownership was just
    # verified. The catalog fetch below and the awaits inside the
    # agent lock are windows in which import replace/merge-
    # overwrite (which takes no agent lock) can install a
    # successor under the same id -- including a foreign
    # principal's session. An id-only switch applied the stale
    # model and runtime override to that successor, and recreated
    # a legacy session for an absent id.
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    if plan_provider and await hub.get_plan_quota_lock(principal_id, provider) is not None:
        # Server-side pause: bypassing the picker does not select a
        # quota-locked plan model. Other providers stay selectable;
        # no Instant lane is promised or auto-switched to.
        return error_response(
            status=409,
            message=(
                "Лимит ChatGPT plan исчерпан. Остаток и время сброса "
                "провайдер не сообщает; проверьте ChatGPT Usage и "
                "снимите блокировку вручную."
            ),
            error_type="conflict_error",
            code="chatgpt_plan_quota_locked",
            details={
                "provider": provider,
                "typed_error": {"code": "quota_exhausted", "provider": provider},
            },
        )
    try:
        existing_state = await hub.get_session_model_and_options(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except SessionReplacedError:
        return _session_replaced_response()
    if existing_state is None:
        return _session_not_found_response()
    effective_options = (
        requested_options if options_present else options_from_dict(existing_state[1])
    )
    model_lock = _agent_lock_for_request(request, session_id)
    generations = cast(ChatCancellationRegistry, request.app["chat_cancellation_registry"])
    plans = cast(PlanCancellationRegistry, request.app["plan_cancellation_registry"])
    scope = _agent_scope(request, session_id)
    if model_lock.locked() or await generations.is_active(session_id) or plans.is_active(scope):
        return error_response(
            status=409,
            message="Сессия выполняет запрос. Дождитесь завершения или отмените его.",
            error_type="conflict_error",
            code="model_change_busy",
            details=await _confirmed_selected_model_details(
                request,
                hub,
                session_id=session_id,
                principal_id=principal_id,
                incarnation=incarnation,
            ),
        )
    runtime_model_state = cast(RuntimeModelStateProtocol, request.app["runtime_model_state"])
    expected_revision = await runtime_model_state.get_session_revision(session_id)
    catalog_capabilities: dict[str, dict[str, JSONValue]] = {}
    if plan_context is not None:
        plan, principal = plan_context
        try:
            catalog = await asyncio.to_thread(plan.catalog, principal, provider)
        except ChatGPTPlanError as exc:
            return chatgpt_plan_error(exc)
        models, fetch_error = list(catalog), None
    elif instance is not None:
        try:
            key = api._resolve_provider_api_key(
                provider, access=_key_access_for_request(request), purpose="catalog"
            )
        except ProviderKeyDelegationRequired as exc:
            return error_response(
                status=403,
                message=str(exc),
                error_type="invalid_request_error",
                code=ProviderKeyDelegationRequired.code,
                details={"provider": exc.provider, "purpose": exc.purpose},
            )
        if not key:
            return error_response(
                status=400,
                message="Для провайдера не сохранён API-ключ.",
                error_type="invalid_request_error",
                code="invalid_api_key",
            )
        models, catalog_status, fetch_error = await asyncio.to_thread(
            ui_settings._probe_openai_models, instance["base_url"], key
        )
        if catalog_status == "invalid_api_key":
            return error_response(
                status=400,
                message=fetch_error or "API-ключ отклонён.",
                error_type="invalid_request_error",
                code="invalid_api_key",
            )
    else:
        models, catalog_capabilities, fetch_error = await asyncio.to_thread(
            api._fetch_provider_catalog,
            provider,
            access=_key_access_for_request(request),
        )
    if fetch_error and _load_provider_instance(provider) is None:
        # Raw catalog fetch errors can carry endpoint details of the
        # installation configuration; a member only needs to know
        # the catalog is unavailable (same rule as GET /ui/api/models).
        identity = _request_identity(request)
        owner = identity is not None and identity.role == "owner"
        return error_response(
            status=502,
            message=fetch_error if owner else "Каталог провайдера недоступен.",
            error_type="provider_error",
            code="provider_models_unavailable",
        )
    if model_raw not in models and (instance is None or catalog_status == "ready"):
        suggestion = _closest_model_suggestion(model_raw, models)
        details: dict[str, JSONValue] = {
            "provider": provider,
            "model": model_raw,
            "suggestion": suggestion,
            "available_count": len(models),
            **await _confirmed_selected_model_details(
                request,
                hub,
                session_id=session_id,
                principal_id=principal_id,
                incarnation=incarnation,
                expected_revision=expected_revision,
            ),
        }
        message = (
            f"Модель '{model_raw}' не найдена у провайдера '{provider}'. "
            f"Выберите модель из списка доступных."
        )
        if suggestion:
            message = f"{message} Возможно, вы имели в виду '{suggestion}'."
        return error_response(
            status=404,
            message=message,
            error_type="invalid_request_error",
            code="model_not_found",
            details=details,
        )
    model_config = config_for_route_identity(
        provider=provider,
        model=model_raw,
        configured=await runtime_model_state.get_global_main(),
        build_config=lambda p, m: api._build_model_config(
            p, m, catalog_capabilities=catalog_capabilities if p == provider else None
        ),
        options=effective_options,
    )
    model_config = ui_settings._apply_fresh_catalog_context(
        model_config, catalog_capabilities if provider == "deepseek" else None
    )
    if model_lock.locked():
        return error_response(
            status=409,
            message="Сессия выполняет запрос. Дождитесь завершения или отмените его.",
            error_type="conflict_error",
            code="model_change_busy",
            details=await _confirmed_selected_model_details(
                request,
                hub,
                session_id=session_id,
                principal_id=principal_id,
                incarnation=incarnation,
                expected_revision=expected_revision,
            ),
        )
    async with model_lock:
        current_incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
        if current_incarnation is None:
            return _session_not_found_response()
        if current_incarnation != incarnation:
            return _session_replaced_response()
        if await runtime_model_state.get_session_revision(session_id) != expected_revision:
            return error_response(
                status=409,
                message="Модель сессии уже изменилась. Повторите выбор.",
                error_type="conflict_error",
                code="session_model_changed",
            )
        if await generations.is_active(session_id) or plans.is_active(scope):
            return error_response(
                status=409,
                message="Дождитесь завершения запроса или его отмены.",
                error_type="conflict_error",
                code="model_change_busy",
                details=await _confirmed_selected_model_details(
                    request,
                    hub,
                    session_id=session_id,
                    principal_id=principal_id,
                    incarnation=incarnation,
                    expected_revision=expected_revision,
                ),
            )
        decision = await hub.get_session_decision(session_id)
        workflow = await hub.get_session_workflow(session_id)
        auto = workflow.get("auto_state")
        task = workflow.get("active_task")
        if (
            (
                isinstance(decision, dict)
                and decision.get("blocking") is True
                and decision.get("status") in {"pending", "executing"}
            )
            or auto_run_active(auto if isinstance(auto, dict) else None)
            or (
                isinstance(task, dict)
                and task.get("status") in {"running", "queued", "waiting_approval"}
            )
        ):
            return error_response(
                status=409,
                message="Сначала завершите выполнение или ожидающее решение в этой сессии.",
                error_type="conflict_error",
                code="model_change_pending_execution",
                details=await _confirmed_selected_model_details(
                    request,
                    hub,
                    session_id=session_id,
                    principal_id=principal_id,
                    incarnation=incarnation,
                    expected_revision=expected_revision,
                ),
            )
        agents = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
        selected = await _resolve_runtime_main_for_session(request, session_id)
        existing = None
        if not agents.is_static and selected != model_config:
            existing = await agents.get_existing_for_current_task(_agent_scope(request, session_id))
            if existing is not None and existing.last_approval_request is not None:
                return error_response(
                    status=409,
                    message="Сначала завершите ожидающее подтверждение.",
                    error_type="conflict_error",
                    code="model_change_pending_approval",
                    details=await _confirmed_selected_model_details(
                        request,
                        hub,
                        session_id=session_id,
                        principal_id=principal_id,
                        incarnation=incarnation,
                        expected_revision=expected_revision,
                    ),
                )
        if plan_context is not None:
            plan, principal = plan_context
            try:
                await asyncio.to_thread(plan.validate_grant, principal, provider)
            except ChatGPTPlanError as exc:
                return chatgpt_plan_error(exc)
        # Atomic point of the switch: the incarnation check, the
        # hub model write and the runtime override commit are one
        # hub-lock section, so a successor installed in any await
        # above refuses typed and keeps its model, override and
        # agent state; an absent id is not recreated. The agent
        # qualification is cleared only after the commit, on the
        # agent object captured for this incarnation.
        try:
            commit_kwargs: dict[str, object] = {}
            if options_present:
                commit_kwargs["route_options"] = options_to_dict(requested_options)
            committed = await hub.set_session_model(
                session_id,
                provider,
                model_raw,
                principal_id=principal_id,
                expected_incarnation=incarnation,
                on_commit=lambda: runtime_model_state.set_session_override_now(
                    session_id, model_config
                ),
                **commit_kwargs,
            )
        except SessionReplacedError:
            return _session_replaced_response()
        except SessionModelIdTooLongError:
            return error_response(
                status=400,
                message=(f"model должен быть не длиннее {MAX_SESSION_MODEL_ID_LENGTH} символов."),
                error_type="invalid_request_error",
                code="model_id_too_long",
            )
        if not committed:
            return _session_not_found_response()
        if existing is not None:
            existing.set_native_tool_qualification(None)
    response = json_response(
        {
            "session_id": session_id,
            "selected_model": {"provider": provider, "model": model_raw},
            "route_options": options_to_dict(effective_options),
            "route": route_options_payload(
                session_id=session_id, config=model_config, options=effective_options
            ),
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_session_route_options(request: web.Request) -> web.Response:
    """Requested vs effective route options for one owned session.

    Ownership is the session's, not owner-only: a member reads (and
    via session-model writes) options for their own session. Foreign
    and absent sessions refuse identically (404, no oracle).
    """
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    try:
        state = await hub.get_session_model_and_options(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except SessionReplacedError:
        return _session_replaced_response()
    if state is None:
        return _session_not_found_response()
    selected, options_dict = state
    options = options_from_dict(options_dict)
    config = None
    if selected is not None:
        try:
            store = cast(RuntimeModelStateProtocol, request.app["runtime_model_state"])
            config = config_for_route_identity(
                provider=selected["provider"],
                model=selected["model"],
                configured=await store.get_global_main(),
                build_config=api._build_model_config,
            )
        except ValueError:
            config = None
    if config is None:
        # No selected model: the runtime default (if any) is the
        # route generation would take, options applied on top.
        config = await _resolve_runtime_main_for_session(request, session_id)
        refusal = await _incarnation_refusal(hub, session_id, principal_id, incarnation)
        if refusal is not None:
            return refusal
    quota_locked = bool(
        config is not None
        and is_chatgpt_plan_provider(config.provider)
        and await hub.get_plan_quota_lock(principal_id, config.provider) is not None
    )
    refusal = await _incarnation_refusal(hub, session_id, principal_id, incarnation)
    if refusal is not None:
        return refusal
    payload = route_options_payload(
        session_id=session_id, config=config, options=options, quota_locked=quota_locked
    )
    payload["selected_model"] = selected
    return json_response(payload)


async def handle_ui_plan_quota_lock_clear(request: web.Request) -> web.Response:
    """Manual unlock after the user checks ChatGPT Usage.

    The provider reports no remainder/reset, so nothing here
    claims the quota is back: this only records the user's
    explicit decision to try the plan route again. Principal- and
    provider-scoped; other principals/accounts stay locked.
    """
    hub: UIHub = request.app["ui_hub"]
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    provider = str(payload.get("provider") or "").strip()
    if not is_chatgpt_plan_provider(provider):
        return error_response(
            status=400,
            message="provider должен быть ChatGPT plan подключением.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    try:
        require_chatgpt_plan(request)
    except PermissionError:
        return chatgpt_plan_forbidden()
    except ChatGPTPlanError as exc:
        return chatgpt_plan_error(exc)
    if (origin_error := check_chatgpt_plan_origin(request)) is not None:
        return origin_error
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    await hub.clear_plan_quota_lock(principal_id, provider)
    still_locked = await hub.get_plan_quota_lock(principal_id, provider) is not None
    return json_response({"provider": provider, "quota_locked": still_locked})


async def handle_ui_sessions_list(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    sessions = await hub.list_sessions(principal_id)
    serialized_sessions: list[dict[str, JSONValue]] = [
        {
            "session_id": item["session_id"],
            "title": item["title"],
            "created_at": item["created_at"],
            "updated_at": item["updated_at"],
            "message_count": item["message_count"],
            "chat_message_count": item["chat_message_count"],
            "workspace_message_count": item["workspace_message_count"],
            "last_message_lane": item["last_message_lane"],
            "title_override": item["title_override"],
            "folder_id": item["folder_id"],
        }
        for item in sessions
    ]
    return json_response({"sessions": serialized_sessions})


async def handle_ui_folders_list(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    folders = await hub.list_folders(principal_id)
    return json_response({"folders": folders})


async def handle_ui_folders_create(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    name_raw = payload.get("name")
    if not isinstance(name_raw, str) or not name_raw.strip():
        return error_response(
            status=400,
            message="name должен быть непустой строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    try:
        folder = await hub.create_folder(name_raw, principal_id)
    except FolderCapacityError:
        return error_response(
            status=503,
            message="Folder capacity exceeded.",
            error_type="configuration_error",
            code="folder_capacity_exceeded",
        )
    except FolderNameTooLongError:
        return error_response(
            status=400,
            message=f"name должен быть не длиннее {MAX_FOLDER_NAME_LENGTH} символов.",
            error_type="invalid_request_error",
            code="folder_name_too_long",
        )
    except ValueError:
        return error_response(
            status=400,
            message="name должен быть непустой строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    return json_response({"folder": folder})


def _folder_not_found_response() -> web.Response:
    # One answer for a foreign, missing and already-deleted folder:
    # the rename/delete endpoints are not an existence oracle.
    return error_response(
        status=404,
        message="Folder not found.",
        error_type="invalid_request_error",
        code="folder_not_found",
    )


async def handle_ui_folder_rename(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    folder_id = request.match_info.get("folder_id", "").strip()
    if not folder_id:
        return _folder_not_found_response()
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    name_raw = payload.get("name")
    if not isinstance(name_raw, str) or not name_raw.strip():
        return error_response(
            status=400,
            message="name должен быть непустой строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    try:
        folder = await hub.rename_folder(folder_id, name_raw, principal_id)
    except KeyError:
        return _folder_not_found_response()
    except FolderNameConflictError:
        return error_response(
            status=409,
            message="Папка с таким именем уже существует.",
            error_type="invalid_request_error",
            code="folder_name_conflict",
        )
    except FolderNameTooLongError:
        return error_response(
            status=400,
            message=f"name должен быть не длиннее {MAX_FOLDER_NAME_LENGTH} символов.",
            error_type="invalid_request_error",
            code="folder_name_too_long",
        )
    except ValueError:
        return error_response(
            status=400,
            message="name должен быть непустой строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    return json_response({"folder": folder})


async def handle_ui_folder_delete(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    folder_id = request.match_info.get("folder_id", "").strip()
    if not folder_id:
        return _folder_not_found_response()
    try:
        result = await hub.delete_folder(folder_id, principal_id)
    except KeyError:
        return _folder_not_found_response()
    return json_response(result)


async def handle_ui_sessions_create(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    try:
        session_id = await hub.create_session(principal_id)
    except SessionCapacityError:
        return error_response(
            status=503,
            message="Session capacity exceeded.",
            error_type="configuration_error",
            code="session_capacity_exceeded",
        )
    session = await hub.get_session(session_id)
    if session is None:
        return error_response(
            status=500,
            message="Failed to create session.",
            error_type="internal_error",
            code="session_create_failed",
        )
    session["workspace_root"] = str(await _workspace_root_for_session(hub, session_id))
    response = json_response({"session": session})
    response.headers[UI_SESSION_HEADER] = session_id
    return response


def _decision_deadline_passed(decision: dict[str, JSONValue]) -> bool:
    """Истёк ли ``expires_at`` decision (зеркало проверки в decision respond)."""
    expires_at_raw = decision.get("expires_at")
    if not isinstance(expires_at_raw, str) or not expires_at_raw.strip():
        return False
    try:
        expires_at = datetime.fromisoformat(expires_at_raw.replace("Z", "+00:00"))
    except ValueError:
        return False
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    else:
        expires_at = expires_at.astimezone(UTC)
    return datetime.now(UTC) >= expires_at


async def handle_ui_session_get(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    try:
        session = await hub.get_session(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except SessionReplacedError:
        return _session_replaced_response()
    if session is None:
        return _session_not_found_response()
    session["workspace_root"] = str(await _workspace_root_for_session(hub, session_id))
    # The root was read by id after the bound snapshot: a
    # successor installed meanwhile must not lend its root (or
    # have its decision expired below) to this stale read.
    if (
        refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
    ) is not None:
        return refusal
    raw_decision = session.get("decision")
    if (
        isinstance(raw_decision, dict)
        and raw_decision.get("status") == "pending"
        and _decision_deadline_passed(raw_decision)
    ):
        # E02-T04: run отменён по второму дедлайну (попытка + окно retry) —
        # decision переходит в expired, чтобы отмена была видна в API и UI
        # без нажатия кнопки.
        decision_id_raw = raw_decision.get("id")
        if isinstance(decision_id_raw, str) and decision_id_raw:
            expired = _decision_with_status(raw_decision, status="expired", resolved=True)
            try:
                _, latest = await hub.transition_session_decision(
                    session_id,
                    expected_id=decision_id_raw,
                    expected_status="pending",
                    next_decision=expired,
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
            except SessionReplacedError:
                return _session_replaced_response()
            if latest is None:
                # Foreign/absent successor: the bound transition
                # wrote nothing and leaked no successor decision.
                return _session_not_found_response()
            raw_decision = latest
    session["decision"] = _normalize_ui_decision(raw_decision, session_id=session_id)
    current_mode = api._normalize_mode_value(session.get("mode"), default="ask")
    active_plan = api._normalize_plan_payload(session.get("active_plan"))
    active_task = api._normalize_task_payload(session.get("active_task"))
    auto_state = api._normalize_auto_state(session.get("auto_state"))
    session["mode_transitions"] = build_mode_transitions(
        current_mode=current_mode,
        active_plan=active_plan,
        active_task=active_task,
        auto_state=auto_state,
    )
    response = json_response({"session": session})
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_session_history_get(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    try:
        lane = parse_enum_query_param(
            request.query, "lane", allowed=("chat", "workspace"), default="chat"
        )
    except ValueError:
        return error_response(
            status=400,
            message="lane должен быть chat|workspace.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    assert lane is not None
    try:
        messages = await hub.get_session_history(
            session_id,
            lane=cast(Literal["chat", "workspace"], lane),
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except SessionReplacedError:
        return _session_replaced_response()
    if messages is None:
        return _session_not_found_response()
    return json_response(
        {
            "session_id": session_id,
            "lane": lane,
            "messages": list(messages),
            "history_revision": messages.revision,
        }
    )


async def handle_ui_primary_session_get(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    try:
        pointer = await hub.get_primary_session(principal_id)
    except PrimarySessionUnavailableError:
        return error_response(
            status=503,
            message="Primary session unavailable.",
            error_type="configuration_error",
            code="primary_session_unavailable",
        )
    return json_response({"session_id": pointer.session_id, "revision": pointer.revision})


async def handle_ui_primary_session_put(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    session_id, revision = payload.get("session_id"), payload.get("expected_revision")
    target_revision = payload.get("expected_target_history_revision")
    if (
        set(payload) != {"session_id", "expected_revision", "expected_target_history_revision"}
        or (session_id is None and target_revision is not None)
        or (
            session_id is not None
            and (
                not isinstance(target_revision, str)
                or re.fullmatch(r"[0-9a-f]{32}", target_revision) is None
            )
        )
        or (
            session_id is not None
            and (
                not isinstance(session_id, str)
                or not 1 <= len(session_id) <= MAX_SESSION_ID_LENGTH
                or session_id.strip() != session_id
            )
        )
        or (
            revision is not None
            and (not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{32}", revision) is None)
        )
    ):
        return error_response(
            status=400,
            message="Invalid primary session designation.",
            error_type="invalid_request_error",
            code="primary_session_invalid",
        )
    try:
        pointer = await hub.set_primary_session(
            principal_id,
            session_id,
            expected_revision=revision,
            expected_target_history_revision=cast(str | None, target_revision),
        )
    except PermissionError:
        return _session_not_found_response()
    except PrimarySessionConflictError:
        return error_response(
            status=409,
            message="Primary session changed; refresh the selection.",
            error_type="conflict_error",
            code="primary_session_conflict",
        )
    except PrimarySessionUnavailableError:
        return error_response(
            status=503,
            message="Primary session unavailable.",
            error_type="configuration_error",
            code="primary_session_unavailable",
        )
    return json_response({"session_id": pointer.session_id, "revision": pointer.revision})


async def handle_ui_session_original_history_get(request: web.Request) -> web.Response:
    """Read only one bounded page of original (not model-context) history."""
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id is required.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    try:
        lane = parse_enum_query_param(
            request.query, "lane", allowed=("chat", "workspace"), default="chat"
        )
        limit = parse_int_query_param(
            request.query, "limit", default=50, minimum=1, maximum=MAX_ORIGINAL_HISTORY_PAGE
        )
        assert lane is not None and limit is not None
        raw_cursor = single_query_value(request.query, "cursor")
        cursor = (
            decode_history_cursor(
                raw_cursor,
                principal_id=principal_id,
                session_id=session_id,
                lane=lane,
                expected_incarnation=incarnation,
            )
            if raw_cursor is not None
            else None
        )
    except HistoryCursorStaleError:
        return _session_replaced_response()
    except ValueError:
        return error_response(
            status=400,
            message="Invalid original history page parameters.",
            error_type="invalid_request_error",
            code="history_cursor_invalid",
        )
    try:
        page = await hub.get_original_history_page(
            session_id,
            principal_id=principal_id,
            expected_incarnation=incarnation,
            lane=cast(Literal["chat", "workspace"], lane),
            after_seq=cursor.after_seq if cursor is not None else 0,
            limit=limit,
            continuation_revision=cursor.revision if cursor is not None else None,
        )
    except SessionReplacedError:
        return _session_replaced_response()
    except MessageHistoryConflictError:
        return error_response(
            status=409,
            message="History changed; restart from the first page.",
            error_type="conflict_error",
            code="history_cursor_stale",
        )
    except OriginalHistoryPageTooLargeError:
        return error_response(
            status=413,
            message="An original exceeds the history page byte limit.",
            error_type="invalid_request_error",
            code="history_original_too_large",
        )
    except (OriginalHistorySequenceError, DurableHistoryUnavailableError):
        return error_response(
            status=503,
            message="Original history is unavailable.",
            error_type="configuration_error",
            code="history_original_unavailable",
        )
    if page is None:
        return _session_not_found_response()
    next_cursor = None
    if page.next_after_seq is not None:
        try:
            next_cursor = encode_history_cursor(
                principal_id=principal_id,
                session_id=session_id,
                lane=lane,
                cursor=HistoryCursor(incarnation, page.revision, page.next_after_seq),
            )
        except ValueError:
            return error_response(
                status=503,
                message="Original history continuation is unavailable.",
                error_type="configuration_error",
                code="history_original_unavailable",
            )
    messages: list[JSONValue] = []
    for item in page.messages:
        message = dict(item)
        message.pop("seq", None)
        messages.append(message)
    return json_response(
        {
            "session_id": session_id,
            "lane": lane,
            "messages": messages,
            "next_cursor": next_cursor,
        }
    )


async def _capture_owned_incarnation(
    request: web.Request,
    hub: UIHub,
    session_id: str,
) -> tuple[str, str] | web.Response:
    """Bind a mutation to the incarnation verified as owned.

    Ownership alone names no incarnation: the handler awaits
    (request body, hub lock) before mutating by id, and import
    replace/merge-overwrite can install a successor under the
    same id in that window -- including a foreign principal's
    session, which a stale id-only mutation would then modify.
    Capturing the incarnation first and passing it to the hub
    mutation makes the check atomic under the hub lock.
    Missing and foreign sessions refuse identically (404, no
    existence oracle), exactly like ``_ensure_session_owned``.
    """
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if incarnation is None:
        return _session_not_found_response()
    return principal_id, incarnation


def _session_replaced_response() -> web.Response:
    return error_response(
        status=409,
        message="Session was replaced by a newer incarnation.",
        error_type="invalid_request_error",
        code="session_replaced",
    )


async def _incarnation_refusal(
    hub: UIHub, session_id: str, principal_id: str, incarnation: str
) -> web.Response | None:
    """Sandwich recheck after an await that read by session id.

    A successor installed during that await must not have its
    state (workspace root, decision, file bytes) served or
    mutated by the stale caller: own successor 409
    session_replaced, foreign/absent 404 session_not_found.
    """
    current = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if current is None:
        return _session_not_found_response()
    if current != incarnation:
        return _session_replaced_response()
    return None


async def handle_ui_session_messages_last_delete(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    try:
        expected_id = single_header(request, "If-Match")
    except AmbiguousHeaderError:
        expected_id = None
    try:
        removed, messages = await hub.delete_last_message_pair(
            session_id,
            lane="chat",
            expected_assistant_message_id=expected_id,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except SessionReplacedError:
        return _session_replaced_response()
    except ValueError:
        return error_response(
            status=409,
            message="Целевая пара сообщений уже не последняя.",
            error_type="invalid_request_error",
            code="regeneration_target_changed",
        )
    if removed is None:
        return error_response(
            status=404,
            message="Session not found.",
            error_type="invalid_request_error",
            code="session_not_found",
        )
    if not removed and expected_id is None:
        return error_response(
            status=409,
            message="Последняя пара user+assistant не найдена.",
            error_type="invalid_request_error",
            code="last_message_pair_not_found",
        )
    # ``messages`` is the hub snapshot from the same lock
    # section as the removal; refetching by id here could read
    # a successor incarnation installed after the delete.
    response = json_response(
        {
            "session_id": session_id,
            "lane": "chat",
            "removed_message_ids": [item.get("message_id") for item in removed],
            "messages": messages,
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_session_output_get(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    try:
        output = await hub.get_session_output(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except SessionReplacedError:
        return _session_replaced_response()
    if output is None:
        return _session_not_found_response()
    return json_response({"session_id": session_id, "output": output})


async def handle_ui_session_files_get(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    try:
        files = await hub.get_session_files(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except SessionReplacedError:
        return _session_replaced_response()
    if files is None:
        return _session_not_found_response()
    return json_response({"session_id": session_id, "files": files})


async def handle_ui_session_file_download(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    try:
        files = await hub.get_session_files(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except SessionReplacedError:
        return _session_replaced_response()
    if files is None:
        return _session_not_found_response()
    try:
        path_raw = (single_query_value(request.query, "path") or "").strip()
    except ValueError:
        return error_response(
            status=400,
            message="path должен быть один.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not path_raw:
        return error_response(
            status=400,
            message="path обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if path_raw not in files:
        return error_response(
            status=404,
            message="File not found in session.",
            error_type="invalid_request_error",
            code="session_file_not_found",
        )
    workspace_root = await _workspace_root_for_session(hub, session_id)
    # The root was read by id after the bound file list: a
    # successor installed meanwhile must not lend its root, so
    # bytes are never read from the successor's tree. No await
    # separates this recheck from the synchronous read below.
    if (
        refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
    ) is not None:
        return refusal
    try:
        # Session files live under the session principal's own
        # workspace root, not the shared legacy owner root.
        content = _read_workspace_file_bytes(
            path_raw,
            workspace_root=workspace_root,
        )
    except FileNotFoundError:
        return error_response(
            status=404,
            message="File not found.",
            error_type="invalid_request_error",
            code="session_file_not_found",
        )
    except ValueError as exc:
        return error_response(
            status=400,
            message=f"Invalid path: {exc}",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )

    safe_name = _sanitize_download_filename(path_raw)
    ext = safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    mime = _artifact_mime_from_ext(ext)
    response = download_response(request, body=content, content_type=mime, filename=safe_name)
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_session_artifact_download(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    artifact_id = request.match_info.get("artifact_id", "").strip()
    if not session_id or not artifact_id:
        return error_response(
            status=400,
            message="session_id и artifact_id обязательны.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    try:
        artifacts = await hub.get_session_artifacts(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except SessionReplacedError:
        return _session_replaced_response()
    if artifacts is None:
        return _session_not_found_response()
    target = next(
        (
            artifact
            for artifact in artifacts
            if isinstance(artifact.get("id"), str) and str(artifact.get("id")) == artifact_id
        ),
        None,
    )
    if target is None:
        return error_response(
            status=404,
            message="Artifact not found.",
            error_type="invalid_request_error",
            code="artifact_not_found",
        )
    try:
        file_name, file_content, mime = _artifact_file_payload(target)
    except ValueError as exc:
        return error_response(
            status=400,
            message=f"Artifact is not downloadable file: {exc}",
            error_type="invalid_request_error",
            code="artifact_not_file",
        )

    response = download_response(
        request, body=file_content.encode("utf-8"), content_type=mime, filename=file_name
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_session_artifacts_download_all(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    try:
        artifacts = await hub.get_session_artifacts(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except SessionReplacedError:
        return _session_replaced_response()
    if artifacts is None:
        return _session_not_found_response()

    file_items: list[tuple[str, str, str]] = []
    for artifact in artifacts:
        try:
            file_items.append(_artifact_file_payload(artifact))
        except ValueError:
            continue
    if not file_items:
        return error_response(
            status=404,
            message="No file artifacts for download.",
            error_type="invalid_request_error",
            code="artifact_not_file",
        )

    try:
        format_query = parse_enum_query_param(
            request.query, "format", allowed=("zip",), default=None
        )
    except ValueError:
        return error_response(
            status=400,
            message="format должен быть zip.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    force_zip = format_query == "zip"
    if len(file_items) == 1 and not force_zip:
        file_name, file_content, mime = file_items[0]
        response = download_response(
            request, body=file_content.encode("utf-8"), content_type=mime, filename=file_name
        )
        response.headers[UI_SESSION_HEADER] = session_id
        return response

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        used_names: set[str] = set()
        for file_name, file_content, _ in file_items:
            entry_name = _safe_zip_entry_name(file_name)
            base_name = entry_name
            suffix = 1
            while entry_name in used_names:
                stem, dot, ext = base_name.partition(".")
                if dot:
                    entry_name = f"{stem}_{suffix}.{ext}"
                else:
                    entry_name = f"{base_name}_{suffix}"
                suffix += 1
            used_names.add(entry_name)
            info = zipfile.ZipInfo(entry_name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, file_content)
    zip_bytes = zip_buffer.getvalue()
    response = download_response(
        request, body=zip_bytes, content_type="application/zip", filename="artifacts.zip"
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_session_title_update(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    title_raw = payload.get("title")
    if not isinstance(title_raw, str) or not title_raw.strip():
        return error_response(
            status=400,
            message="title должен быть непустой строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    try:
        result = await hub.set_session_title(
            session_id,
            title_raw,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except SessionReplacedError:
        return _session_replaced_response()
    except KeyError:
        return error_response(
            status=404,
            message="Session not found.",
            error_type="invalid_request_error",
            code="session_not_found",
        )
    except SessionTitleTooLongError:
        return error_response(
            status=400,
            message=f"title должен быть не длиннее {MAX_SESSION_TITLE_LENGTH} символов.",
            error_type="invalid_request_error",
            code="session_title_too_long",
        )
    except ValueError:
        return error_response(
            status=400,
            message="title должен быть непустой строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    return json_response(result)


async def handle_ui_session_folder_update(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    folder_raw = payload.get("folder_id")
    folder_id: str | None
    if folder_raw is None:
        folder_id = None
    elif isinstance(folder_raw, str):
        folder_id = folder_raw.strip() or None
    else:
        return error_response(
            status=400,
            message="folder_id должен быть строкой или null.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    try:
        result = await hub.assign_session_folder(
            session_id,
            folder_id,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except SessionReplacedError:
        return _session_replaced_response()
    except KeyError as exc:
        if "folder" in str(exc).lower():
            return error_response(
                status=404,
                message="Folder not found.",
                error_type="invalid_request_error",
                code="folder_not_found",
            )
        return error_response(
            status=404,
            message="Session not found.",
            error_type="invalid_request_error",
            code="session_not_found",
        )
    return json_response(result)


async def handle_ui_session_delete(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id = request.match_info.get("session_id", "").strip()
    if not session_id:
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    ownership_error = await _ensure_session_owned(request, hub, session_id)
    if ownership_error is not None:
        return ownership_error
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    async with _agent_lock_for_request(request, session_id):
        # Bind the delete to the incarnation whose ownership is
        # verified here. The terminal cleanup below awaits, and
        # import replace/merge-overwrite (which does not take the
        # agent lock) can install a successor under the same id
        # in that window; an id-only delete would then drop the
        # successor and report success for a session the caller
        # never asked to delete.
        incarnation = await hub.capture_owned_session_incarnation(
            session_id,
            principal_id,
        )
        if incarnation is None:
            return error_response(
                status=404,
                message="Session not found.",
                error_type="invalid_request_error",
                code="session_not_found",
            )
        terminal_manager = cast(TerminalTool, request.app["terminal_manager"])
        terminal_state = terminal_manager.capture_session_state(session_id)
        await terminal_manager.delete_captured_session_state(
            session_id,
            terminal_state,
        )
        outcome = await hub.delete_owned_session_incarnation(
            session_id,
            principal_id,
            incarnation,
        )
        if outcome == "replaced":
            # The caller's own successor is live under this id.
            # Refuse typed instead of deleting it; a fresh delete
            # after refetch targets the successor deliberately.
            return error_response(
                status=409,
                message="Session was replaced by a newer incarnation.",
                error_type="invalid_request_error",
                code="session_replaced",
            )
        if outcome != "deleted":
            return error_response(
                status=404,
                message="Session not found.",
                error_type="invalid_request_error",
                code="session_not_found",
            )
        # Per-session in-memory state (agent, approvals, model
        # override, terminal, plan checkpoints) is cleared by the
        # hub drop callback synchronously, in the same lock section
        # that drops the session. Repeating those clears here as
        # identity-less async operations would wipe the state of a
        # successor session recreated under the same id between the
        # drop and this handler resuming.
    return json_response({"session_id": session_id, "deleted": True})


async def handle_ui_paused_model_request(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    try:
        session_id = _single_session_header(request)
    except ValueError:
        return error_response(
            status=400,
            message="Все переданные session_id должны совпадать.",
            error_type="invalid_request_error",
            code="session_scope_mismatch",
        )
    if not session_id:
        return error_response(
            status=400,
            message="Session header is required.",
            error_type="invalid_request_error",
            code="session_required",
        )
    captured = await _capture_owned_incarnation(request, hub, session_id)
    if isinstance(captured, web.Response):
        return captured
    principal_id, incarnation = captured
    payload: dict[str, JSONValue] = {
        "session_id": session_id,
        "decision_id": None,
        "basis": "paused_approval_model_request_at_refresh",
        "state": "unavailable",
    }
    async with _agent_lock_for_request(request, session_id):
        provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
        agent = await provider.get_existing_for_current_task(_agent_scope(request, session_id))
        try:
            decision = await hub.get_session_decision(
                session_id, principal_id=principal_id, expected_incarnation=incarnation
            )
        except SessionReplacedError:
            return _session_replaced_response()
        if agent is not None and decision is not None:
            context = decision.get("context")
            if (
                decision.get("decision_type") == "tool_approval"
                and decision.get("status") == "pending"
                and decision.get("blocking") is True
                and isinstance(decision.get("id"), str)
                and isinstance(context, dict)
                and context.get("session_id") == session_id
                and context.get("source_endpoint") == "chat.tool_continue"
            ):
                resume = context.get("resume_payload")
                identity = resume.get("continuation_id") if isinstance(resume, dict) else None
                mode = resume.get("execution_mode") if isinstance(resume, dict) else None
                if (
                    isinstance(identity, str)
                    and identity
                    and isinstance(mode, str)
                    and mode in {"ask", "auto", "desktop"}
                ):
                    config = agent.paused_chat_model_config(identity, session_id, mode)
                    if config is not None:
                        snapshot = build_model_config_snapshot(config)
                        payload.update(
                            {
                                "decision_id": decision["id"],
                                "state": "available",
                                "identity": snapshot["identity"],
                                "values": snapshot["values"],
                                "unavailable_fields": snapshot["unavailable_fields"],
                            }
                        )
    # A successor installed during the agent/decision reads must
    # not be answered as the bound incarnation (bound decision
    # ``None`` alone cannot tell absent from no-decision).
    if (
        refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
    ) is not None:
        return refusal
    response = json_response(payload)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Cookie, Cf-Access-Jwt-Assertion, Authorization"
    response.headers[UI_SESSION_HEADER] = session_id
    return response
