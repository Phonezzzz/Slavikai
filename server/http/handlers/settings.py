from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Literal, cast

from aiohttp import web
from aiohttp.multipart import BodyPartReader
from aiohttp.web_protocol import RequestPayloadError

from config.memory_config import MemoryConfig
from config.ui_embeddings_settings import UIEmbeddingsSettings
from llm.speech_upstream import (
    SpeechUpstreamCode,
    SpeechUpstreamError,
    classify_speech_response,
    content_type_from_headers,
    validate_speech_endpoint,
)
from server import http_api as api
from server.agent_provider import AgentApplyFailure, AgentScope, ScopedAgentProvider
from server.http.common import ui_settings
from server.http.common.auth import (
    _is_admin_bearer,
    _key_access_for_request,
    _owner_principal_id,
    _request_identity,
    _request_principal_id,
    _require_owner,
    _resolve_ui_session_id_for_principal,
    _session_not_found_response,
)
from server.http.common.json_body import (
    BODY_READ_TIMEOUT_CODE,
    BODY_READ_TIMEOUT_SECONDS,
    UNSUPPORTED_MEDIA_TYPE_CODE,
    StrictJsonError,
    has_multipart_content_type,
    json_object_or_error,
    note_unsupported_media_type,
    read_json_object,
)
from server.http.common.json_numbers import is_json_int
from server.http.common.key_delegation import (
    KeyAccessContext,
)
from server.http.common.model_config_snapshot import apply_generation_options
from server.http.common.outbound_response import read_bounded_body, read_bounded_json
from server.http.common.responses import content_disposition, error_response, json_response
from server.http.common.runtime_contract import (
    RuntimeModelStateProtocol,
    _resolve_agent,
)
from server.http.common.singleton_headers import (
    AmbiguousHeaderError,
    single_header,
)
from server.http.conditional_gate import conditional_refusal
from server.http.handlers.chatgpt_plan import chatgpt_plan_context
from server.metrics import increment_metric
from server.observability import correlation_fields, log_event
from server.preferences_store import PERSONAL_FIELDS, PreferencesConflictError, PreferencesStore
from server.ui_hub import MAX_SESSION_MODEL_ID_LENGTH, UIHub
from shared.models import JSONValue, ToolRequest, ToolResult
from tools.audio_storage import read_audio_bytes
from tools.http_client import HttpClient, HttpConfig
from tools.tts_tool import TtsTool

logger = logging.getLogger("SlavikAI.HttpAPI")
#: Legacy owner audio area, used only when the resolved Agent carries
#: no per-principal sandbox root (static/direct owner construction).
#: Deliberately not resolve()d: resolving a symlinked ``sandbox/audio``
#: at import would hand the fd opener the foreign target directory
#: itself, defeating its O_NOFOLLOW root check.
_SANDBOX_AUDIO_ROOT = Path("sandbox/audio")


def _agent_audio_root(agent: object) -> Path:
    """Audio root of the Agent that produced the TTS file.

    A scoped Agent binds TTS/STT to ``<fallback_sandbox_root>/audio``
    (owner ``sandbox/audio``, member ``sandbox-principals/<hash>/audio``
    outside the owner's tool area, managed pool ``<managed>/audio``),
    so the readback must validate against that same root — never the
    shared legacy root, which would both reject a managed owner's
    file and accept a path the caller's tool could not have written.
    The root is not resolve()d here: the fd-based read below refuses
    a symlinked audio directory instead of following it.
    """
    sandbox_root = getattr(agent, "fallback_sandbox_root", None)
    if isinstance(sandbox_root, (str, Path)) and str(sandbox_root).strip():
        return Path(sandbox_root) / "audio"
    return _SANDBOX_AUDIO_ROOT


async def handle_ui_provider_probe(request: web.Request) -> web.Response:
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    try:
        body: dict[str, JSONValue] | None = await read_json_object(request)
    except StrictJsonError:
        body = None
    if body is None:
        return error_response(
            status=400,
            message="Нужен JSON-объект.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    base_raw, key_raw = body.get("base_url"), body.get("api_key")
    if not isinstance(base_raw, str) or not isinstance(key_raw, str) or not key_raw.strip():
        return error_response(
            status=400,
            message="Нужны Base URL и API key.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if len(base_raw.strip()) > ui_settings.MAX_PROVIDER_BASE_URL_CHARS:
        return error_response(
            status=400,
            message=(
                "Base URL не должен быть длиннее "
                f"{ui_settings.MAX_PROVIDER_BASE_URL_CHARS} символов."
            ),
            error_type="invalid_request_error",
            code="invalid_base_url",
        )
    try:
        base_url = ui_settings._normalize_openai_base_url(base_raw)
    except ValueError as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_base_url",
        )
    if len(base_url) > ui_settings.MAX_PROVIDER_BASE_URL_CHARS:
        return error_response(
            status=400,
            message=(
                "Base URL не должен быть длиннее "
                f"{ui_settings.MAX_PROVIDER_BASE_URL_CHARS} символов."
            ),
            error_type="invalid_request_error",
            code="invalid_base_url",
        )
    models, status, message = await asyncio.to_thread(
        ui_settings._probe_openai_models, base_url, key_raw.strip()
    )
    return json_response(
        {"base_url": base_url, "models": models, "status": status, "message": message}
    )


async def handle_ui_provider_create(request: web.Request) -> web.Response:
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    try:
        body: dict[str, JSONValue] | None = await read_json_object(request)
    except StrictJsonError:
        body = None
    if body is None:
        return error_response(
            status=400,
            message="Нужен JSON-объект.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if "model" in body:
        return error_response(
            status=400,
            message="Model ID выбирается в chat model picker.",
            error_type="invalid_request_error",
            code="model_selection_in_chat",
        )
    name_raw, base_raw = body.get("display_name"), body.get("base_url")
    key_raw = body.get("api_key")
    if not all(isinstance(value, str) and value.strip() for value in (name_raw, base_raw, key_raw)):
        return error_response(
            status=400,
            message="Нужны Display name, Base URL и API key.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    assert isinstance(name_raw, str) and isinstance(base_raw, str)
    assert isinstance(key_raw, str)
    if len(name_raw.strip()) > ui_settings.MAX_PROVIDER_DISPLAY_NAME_CHARS:
        return error_response(
            status=400,
            message=(
                "display_name должен быть не длиннее "
                f"{ui_settings.MAX_PROVIDER_DISPLAY_NAME_CHARS} символов."
            ),
            error_type="invalid_request_error",
            code="provider_display_name_too_long",
        )
    if len(base_raw.strip()) > ui_settings.MAX_PROVIDER_BASE_URL_CHARS:
        return error_response(
            status=400,
            message=(
                "Base URL не должен быть длиннее "
                f"{ui_settings.MAX_PROVIDER_BASE_URL_CHARS} символов."
            ),
            error_type="invalid_request_error",
            code="invalid_base_url",
        )
    try:
        base_url = ui_settings._normalize_openai_base_url(base_raw)
    except ValueError as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_base_url",
        )
    if len(base_url) > ui_settings.MAX_PROVIDER_BASE_URL_CHARS:
        return error_response(
            status=400,
            message=(
                "Base URL не должен быть длиннее "
                f"{ui_settings.MAX_PROVIDER_BASE_URL_CHARS} символов."
            ),
            error_type="invalid_request_error",
            code="invalid_base_url",
        )
    if len(ui_settings._load_provider_instances()) >= ui_settings.MAX_CUSTOM_PROVIDER_INSTANCES:
        increment_metric("request_resource_denials_total", reason="provider_limit")
        return error_response(
            status=503,
            message="Custom provider instance capacity exceeded.",
            error_type="configuration_error",
            code="provider_capacity_exceeded",
        )
    models, status, message = await asyncio.to_thread(
        ui_settings._probe_openai_models, base_url, key_raw.strip()
    )
    if status == "invalid_api_key":
        return error_response(
            status=400,
            message=message or "API-ключ отклонён.",
            error_type="invalid_request_error",
            code="invalid_api_key",
        )
    try:
        keys = api._load_provider_api_keys()
        provider_id = ui_settings._save_provider_instance(
            display_name=name_raw.strip(), base_url=base_url
        )
        keys[provider_id] = key_raw.strip()
        try:
            api._save_provider_api_keys(keys)
        except Exception:
            ui_settings._delete_provider_instance(provider_id)
            raise
    except ui_settings.ProviderInstanceCapacityError:
        increment_metric("request_resource_denials_total", reason="provider_limit")
        return error_response(
            status=503,
            message="Custom provider instance capacity exceeded.",
            error_type="configuration_error",
            code="provider_capacity_exceeded",
        )
    except Exception:  # noqa: BLE001
        return error_response(
            status=500,
            message="Не удалось сохранить provider и API-ключ.",
            error_type="internal_error",
            code="provider_save_failed",
        )
    return json_response(
        {
            "provider": provider_id,
            "display_name": name_raw.strip(),
            "base_url": base_url,
            "models": models,
            "status": status,
            "message": message,
        }
    )


# STT upstream bounds: the transcript answer and the error body are
# remote input; a legitimate transcript of a bounded audio upload is
# far below the ceiling.
STT_RESPONSE_MAX_BYTES = 4 * 1024 * 1024
STT_ERROR_MAX_BYTES = 64 * 1024
STT_ERROR_MESSAGE_MAX_CHARS = 500


def _log_agent_apply_failures(
    operation: str,
    failures: tuple[AgentApplyFailure, ...],
) -> None:
    for failure in failures:
        scope = failure.scope
        # principal_id never enters the log; operation is an internal
        # literal, whitelisted into reason_code.
        log_event(
            logger,
            logging.WARNING,
            "settings.agent_apply_failed",
            "Persisted settings could not be applied to an existing Agent",
            component="settings",
            state="failed",
            reason_code=(
                f"{operation}_apply_failed"
                if operation in {"embeddings", "tools"}
                else "settings_apply_failed"
            ),
            exc=failure.error,
            **correlation_fields(session_id=scope.session_id if scope is not None else None),
        )


def _openai_error_message(body: bytes | object) -> str | None:
    # Accepts the already-read bounded body (STT handler classifies
    # it first) or a streaming response read here under the error
    # ceiling; either way an oversize/unparseable body yields None.
    try:
        if isinstance(body, (bytes, bytearray)):
            import json

            if len(body) > STT_ERROR_MAX_BYTES:
                return None
            payload = json.loads(bytes(body).decode("utf-8"))
        else:
            payload = read_bounded_json(body, max_bytes=STT_ERROR_MAX_BYTES)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(payload, dict):
        return None
    error_raw = payload.get("error")
    if not isinstance(error_raw, dict):
        return None
    message_raw = error_raw.get("message")
    if not isinstance(message_raw, str):
        return None
    normalized = message_raw.strip()
    return normalized[:STT_ERROR_MESSAGE_MAX_CHARS] or None


def _tts_error_response(message: str) -> web.Response:
    normalized = message.strip() or "OpenAI TTS request failed."
    # Typed speech contract failures keep their stable code instead
    # of collapsing into tts_failed: the UI/operator diagnosis is
    # the code (HTML login page, invalid endpoint, HTTP error).
    speech_code, separator, _ = normalized.partition(":")
    if separator and speech_code.startswith(("speech_upstream_", "speech_endpoint_")):
        return error_response(
            status=502,
            message=normalized,
            error_type="upstream_error",
            code=speech_code,
        )
    lowered = normalized.lower()
    status = 502
    error_type = "upstream_error"
    code = "tts_failed"
    if (
        "пуст" in lowered
        or "format" in lowered
        or "формат" in lowered
        or "voice" in lowered
        or "превышает лимит" in lowered
        or "4096" in lowered
    ):
        status = 400
        error_type = "invalid_request_error"
        code = "invalid_request_error"
    elif (
        "api key" in lowered
        or "отключ" in lowered
        or "safe mode" in lowered
        or "подтвержден" in lowered
        or "approval" in lowered
    ):
        status = 409
        error_type = "configuration_error"
        code = "tts_unavailable"
    return error_response(
        status=status,
        message=normalized,
        error_type=error_type,
        code=code,
    )


def _session_replaced_response() -> web.Response:
    return error_response(
        status=409,
        message="Session was replaced by a newer incarnation.",
        error_type="invalid_request_error",
        code="session_replaced",
    )


async def _tts_incarnation_refusal(
    hub: UIHub,
    session_id: str,
    principal_id: str,
    incarnation: str,
) -> web.Response | None:
    """Typed refusal if the captured incarnation was replaced.

    A same-principal successor reads as replaced; a foreign or
    absent one reads as missing, so the refusal is not an
    existence oracle across principals.
    """
    current = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if current is None:
        return _session_not_found_response()
    if current != incarnation:
        return _session_replaced_response()
    return None


def _settings_response(request: web.Request) -> web.Response:
    principal = _request_principal_id(request)
    if principal is None:
        raise RuntimeError("Request principal is unavailable")
    owner = _require_owner(request) is None
    # The admin Bearer lane manages the installation through
    # /slavik/admin/settings/security and reads the same payload
    # back; it is not a member and keeps installation visibility.
    installation = owner or _is_admin_bearer(request)
    payload = api._build_settings_payload(
        include_installation_config=installation,
        include_custom_providers=owner,
        include_context_budget=owner,
        include_model_config=owner,
        include_attachment_limits=owner,
        include_runtime_context_limits=owner,
        include_search_backend_defaults=owner,
        include_speech_tool_defaults=owner,
        include_shell_numeric_defaults=owner,
    )
    settings = cast(dict[str, JSONValue], payload["settings"])
    snapshot = cast(PreferencesStore, request.app["preferences_store"]).get(principal)
    settings.update(snapshot.value.to_dict())
    settings["preferences_etag"] = snapshot.etag
    settings["preferences_subject"] = snapshot.subject
    settings["can_manage_installation"] = owner
    if owner:
        available = chatgpt_plan_context(request) is not None
        settings["chatgpt_plan_available"] = available
        if not available:
            identity = _request_identity(request)
            settings["chatgpt_plan_unavailable_reason"] = (
                "local_mode"
                if identity is not None and identity.auth_method == "local"
                else "disabled"
            )
    response = json_response(payload)
    response.headers["Cache-Control"] = "no-store"
    return response


async def handle_ui_settings(request: web.Request) -> web.Response:
    try:
        return _settings_response(request)
    except Exception:  # noqa: BLE001
        return error_response(
            status=500,
            message="Не удалось загрузить settings.",
            error_type="internal_error",
            code="settings_load_failed",
        )


async def handle_ui_settings_update(request: web.Request) -> web.Response:
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    if "manual_speech" in payload:
        owner_error = _require_owner(request)
        if owner_error is not None:
            return owner_error
    if set(payload) & PERSONAL_FIELDS:
        if set(payload) - PERSONAL_FIELDS:
            owner_error = _require_owner(request)
            if owner_error is not None:
                return owner_error
            return error_response(
                status=400,
                message="Личные и installation settings сохраняются отдельно.",
                error_type="invalid_request_error",
                code="mixed_settings_scopes",
            )
        principal = _request_principal_id(request)
        if principal is None:
            return error_response(
                status=401,
                message="Unauthorized.",
                error_type="invalid_request_error",
                code="unauthorized",
            )
        try:
            expected = single_header(request, "If-Match")
        except AmbiguousHeaderError:
            expected = None
        if expected is None:
            return error_response(
                status=428,
                message="Сначала загрузите личные настройки.",
                error_type="invalid_request_error",
                code="preferences_precondition_required",
            )
        try:
            store = cast(PreferencesStore, request.app["preferences_store"])
            await asyncio.to_thread(
                store.update, principal, expected_etag=expected, payload=payload
            )
        except PreferencesConflictError as exc:
            return error_response(
                status=409, message=str(exc), error_type="conflict", code="preferences_conflict"
            )
        except ValueError as exc:
            return error_response(
                status=400,
                message=str(exc),
                error_type="invalid_request_error",
                code="invalid_preferences",
            )
        return _settings_response(request)
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    # Installation settings evaluate no precondition: an If-Match
    # here was silently ignored while the write ran (E08
    # conditional-request contract).  The personal branch above is
    # the CAS consumer; this branch refuses the declaration.
    if "If-Match" in request.headers:
        return conditional_refusal("/ui/api/settings", reason="unsupported_precondition")
    memory_input = payload.get("memory")
    if set(payload) & {"context_budget_snapshot", "context_budget"} or (
        isinstance(memory_input, dict) and "context_budget" in memory_input
    ):
        return error_response(
            status=400,
            message="Бюджеты контекста доступны только для чтения.",
            error_type="invalid_request_error",
            code="context_budget_read_only",
        )
    forbidden_key = api._user_plane_forbidden_settings_key(payload)
    if forbidden_key is not None:
        return error_response(
            status=403,
            message=f"Control-plane поле запрещено в user-plane: {forbidden_key}",
            error_type="forbidden",
            code="security_fields_forbidden",
        )
    model_input = payload.get("model")
    if isinstance(model_input, dict) and "generation_options" in model_input:
        # A sampling edit is one exact saved-route patch, not a model switch or
        # a mixed settings transaction. Validate before any unrelated writes.
        if set(payload) != {"model"} or set(model_input) != {
            "provider",
            "model",
            "generation_options",
        }:
            return error_response(
                status=400,
                message="Generation options must be saved separately for an exact model.",
                error_type="invalid_request_error",
                code="invalid_generation_options",
            )
        runtime_model_state = cast(RuntimeModelStateProtocol, request.app["runtime_model_state"])
        active_default = await runtime_model_state.get_global_main()
        persisted_model = api._load_default_model()
        if (
            persisted_model is None
            or (model_input["provider"], model_input["model"])
            != (persisted_model.provider, persisted_model.model)
            or active_default != persisted_model
        ):
            return error_response(
                status=409,
                message="Saved default model changed. Refresh Settings before editing.",
                error_type="conflict_error",
                code="default_model_changed",
            )
        try:
            updated_model = apply_generation_options(
                persisted_model, model_input["generation_options"]
            )
        except ValueError as exc:
            return error_response(
                status=400,
                message=str(exc),
                error_type="invalid_request_error",
                code="invalid_generation_options",
            )
        if updated_model != persisted_model:
            # Keep the existing default persistence path and runtime store.
            # Immutable configs already captured by runs and explicit session
            # overrides are not reconfigured; inherited defaults may change
            # only at the next resolution for the same route identity.
            try:
                api._save_default_model(updated_model)
            except (OSError, ValueError):
                return error_response(
                    status=500,
                    message="Could not save generation options.",
                    error_type="internal_error",
                    code="settings_update_failed",
                )
            await runtime_model_state.set_global_main(updated_model)
        return _settings_response(request)

    try:
        api._drop_legacy_provider_api_keys()
    except Exception as exc:  # noqa: BLE001
        return error_response(
            status=500,
            message=f"Не удалось очистить legacy providers API keys: {exc}",
            error_type="internal_error",
            code="settings_update_failed",
        )

    next_embeddings_settings: UIEmbeddingsSettings | None = None

    memory_raw = payload.get("memory")
    if memory_raw is not None:
        if not isinstance(memory_raw, dict):
            return error_response(
                status=400,
                message="memory должен быть объектом.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        current_memory = api._load_memory_config_runtime()
        inbox_max_items = current_memory.inbox_max_items
        inbox_ttl_days = current_memory.inbox_ttl_days
        inbox_writes_per_minute = current_memory.inbox_writes_per_minute
        embeddings_settings = api._load_embeddings_settings()
        if "auto_save_dialogue" in memory_raw:
            return error_response(
                status=400,
                message=(
                    "memory.auto_save_dialogue больше не поддерживается: "
                    "запись Memory требует отдельного подтверждения."
                ),
                error_type="invalid_request_error",
                code="memory_confirmation_required",
            )
        if "inbox_max_items" in memory_raw:
            raw_value = memory_raw.get("inbox_max_items")
            if not is_json_int(raw_value) or raw_value <= 0:
                return error_response(
                    status=400,
                    message="memory.inbox_max_items должен быть положительным int.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            inbox_max_items = raw_value
        if "inbox_ttl_days" in memory_raw:
            raw_value = memory_raw.get("inbox_ttl_days")
            if not is_json_int(raw_value) or raw_value <= 0:
                return error_response(
                    status=400,
                    message="memory.inbox_ttl_days должен быть положительным int.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            inbox_ttl_days = raw_value
        if "inbox_writes_per_minute" in memory_raw:
            raw_value = memory_raw.get("inbox_writes_per_minute")
            if not is_json_int(raw_value) or raw_value <= 0:
                return error_response(
                    status=400,
                    message="memory.inbox_writes_per_minute должен быть положительным int.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            inbox_writes_per_minute = raw_value
        if "embeddings" in memory_raw:
            embeddings_raw = memory_raw.get("embeddings")
            if not isinstance(embeddings_raw, dict):
                return error_response(
                    status=400,
                    message="memory.embeddings должен быть объектом.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            provider = embeddings_settings.provider
            local_model = embeddings_settings.local_model
            openai_model = embeddings_settings.openai_model

            if "provider" in embeddings_raw:
                provider_raw = embeddings_raw.get("provider")
                if not isinstance(provider_raw, str):
                    return error_response(
                        status=400,
                        message="memory.embeddings.provider должен быть строкой.",
                        error_type="invalid_request_error",
                        code="invalid_request_error",
                    )
                normalized_provider = provider_raw.strip().lower()
                if normalized_provider not in {"local", "openai"}:
                    return error_response(
                        status=400,
                        message="memory.embeddings.provider должен быть local|openai.",
                        error_type="invalid_request_error",
                        code="invalid_request_error",
                    )
                provider = cast(Literal["local", "openai"], normalized_provider)

            if "local_model" in embeddings_raw:
                local_model_raw = embeddings_raw.get("local_model")
                if not isinstance(local_model_raw, str):
                    return error_response(
                        status=400,
                        message="memory.embeddings.local_model должен быть строкой.",
                        error_type="invalid_request_error",
                        code="invalid_request_error",
                    )
                normalized_local = local_model_raw.strip()
                if not normalized_local:
                    return error_response(
                        status=400,
                        message="memory.embeddings.local_model не должен быть пустым.",
                        error_type="invalid_request_error",
                        code="invalid_request_error",
                    )
                local_model = normalized_local

            if "openai_model" in embeddings_raw:
                openai_model_raw = embeddings_raw.get("openai_model")
                if not isinstance(openai_model_raw, str):
                    return error_response(
                        status=400,
                        message="memory.embeddings.openai_model должен быть строкой.",
                        error_type="invalid_request_error",
                        code="invalid_request_error",
                    )
                normalized_openai = openai_model_raw.strip()
                if not normalized_openai:
                    return error_response(
                        status=400,
                        message="memory.embeddings.openai_model не должен быть пустым.",
                        error_type="invalid_request_error",
                        code="invalid_request_error",
                    )
                openai_model = normalized_openai

            embeddings_settings = UIEmbeddingsSettings(
                provider=provider,
                local_model=local_model,
                openai_model=openai_model,
            )
            api._save_embeddings_settings(embeddings_settings)
            next_embeddings_settings = embeddings_settings

        if "embeddings_model" in memory_raw:
            raw_model = memory_raw.get("embeddings_model")
            if not isinstance(raw_model, str):
                return error_response(
                    status=400,
                    message="memory.embeddings_model должен быть строкой.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            normalized_model = raw_model.strip()
            if not normalized_model:
                return error_response(
                    status=400,
                    message="memory.embeddings_model не должен быть пустым.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            embeddings_settings = UIEmbeddingsSettings(
                provider="local",
                local_model=normalized_model,
                openai_model=embeddings_settings.openai_model,
            )
            api._save_embeddings_settings(embeddings_settings)
            next_embeddings_settings = embeddings_settings
        api._save_memory_config_runtime(
            MemoryConfig(
                inbox_max_items=inbox_max_items,
                inbox_ttl_days=inbox_ttl_days,
                inbox_writes_per_minute=inbox_writes_per_minute,
                context_budget=current_memory.context_budget,
            ),
        )

    providers_raw = payload.get("providers")
    if providers_raw is not None:
        if not isinstance(providers_raw, dict):
            return error_response(
                status=400,
                message="providers должен быть объектом.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        try:
            next_api_keys = api._load_provider_api_keys()
        except Exception as exc:  # noqa: BLE001
            return error_response(
                status=500,
                message=f"Не удалось прочитать API-ключи: {exc}",
                error_type="internal_error",
                code="api_key_store_error",
            )
        changed_providers: set[str] = set()
        for provider_name, provider_payload in providers_raw.items():
            if provider_name not in api.API_KEY_SETTINGS_PROVIDERS:
                return error_response(
                    status=400,
                    message=f"Неизвестный provider: {provider_name}",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            api_key_raw: object | None
            if provider_payload is None:
                api_key_raw = None
            elif isinstance(provider_payload, str):
                api_key_raw = provider_payload
            elif isinstance(provider_payload, dict):
                unexpected = sorted(str(key) for key in provider_payload if key != "api_key")
                if unexpected:
                    return error_response(
                        status=400,
                        message=(
                            f"providers.{provider_name} содержит неподдерживаемые поля: "
                            f"{', '.join(unexpected)}."
                        ),
                        error_type="invalid_request_error",
                        code="invalid_request_error",
                    )
                api_key_raw = provider_payload.get("api_key")
            else:
                return error_response(
                    status=400,
                    message=(f"providers.{provider_name} должен быть объектом, строкой или null."),
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            if api_key_raw is None:
                next_api_keys.pop(provider_name, None)
                changed_providers.add(provider_name)
                continue
            if not isinstance(api_key_raw, str):
                return error_response(
                    status=400,
                    message=(f"providers.{provider_name}.api_key должен быть строкой или null."),
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            normalized_key = api_key_raw.strip()
            if not normalized_key:
                next_api_keys.pop(provider_name, None)
                changed_providers.add(provider_name)
                continue
            validation_error = api._validate_provider_api_key(provider_name, normalized_key)
            if validation_error is not None:
                return error_response(
                    status=400,
                    message=validation_error,
                    error_type="invalid_request_error",
                    code="invalid_api_key",
                    details={"provider": provider_name},
                )
            next_api_keys[provider_name] = normalized_key
            changed_providers.add(provider_name)
        try:
            api._save_provider_api_keys(next_api_keys)
        except Exception as exc:  # noqa: BLE001
            return error_response(
                status=500,
                message=f"Не удалось сохранить API-ключи: {exc}",
                error_type="internal_error",
                code="api_key_store_error",
            )
        if changed_providers:
            next_runtime_checks = api._load_provider_runtime_checks()
            checked_at = api._utc_now_iso()
            for checked_provider in changed_providers:
                key_is_saved = bool(next_api_keys.get(checked_provider, "").strip())
                next_runtime_checks[checked_provider] = {
                    "api_key_valid": True if key_is_saved else None,
                    "last_check_error": None,
                    "last_checked_at": checked_at,
                }
            api._save_provider_runtime_checks(next_runtime_checks)

    model_raw = payload.get("model")
    if model_raw is not None:
        if not isinstance(model_raw, dict):
            return error_response(
                status=400,
                message="model должен быть объектом.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        unexpected = sorted(str(key) for key in model_raw if key not in {"provider", "model"})
        if unexpected:
            return error_response(
                status=400,
                message=f"model содержит неподдерживаемые поля: {', '.join(unexpected)}.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        provider_raw = model_raw.get("provider")
        model_id_raw = model_raw.get("model")
        if not isinstance(provider_raw, str) or not isinstance(model_id_raw, str):
            return error_response(
                status=400,
                message="model.provider и model.model должны быть строками.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        model_provider = api._normalize_provider(provider_raw)
        model_id = model_id_raw.strip()
        if model_provider is None or not model_id:
            return error_response(
                status=400,
                message="Нужны корректные model.provider и model.model.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        if len(model_id) > MAX_SESSION_MODEL_ID_LENGTH:
            return error_response(
                status=400,
                message=(
                    f"model.model должен быть не длиннее {MAX_SESSION_MODEL_ID_LENGTH} символов."
                ),
                error_type="invalid_request_error",
                code="model_id_too_long",
            )
        if ui_settings._load_provider_instance(model_provider) is not None:
            return error_response(
                status=400,
                message="Custom provider model выбирается в chat session model picker.",
                error_type="invalid_request_error",
                code="custom_model_session_only",
            )
        persisted_model = api._load_default_model()
        model_changed = (
            persisted_model is None
            or persisted_model.provider != model_provider
            or persisted_model.model != model_id
        )
        if model_changed:
            models, catalog_capabilities, fetch_error = api._fetch_provider_catalog(
                model_provider,
                access=_key_access_for_request(request),
                allow_local_fallback=False,
            )
            if (
                fetch_error is not None
                and ui_settings._load_provider_instance(model_provider) is None
            ):
                return error_response(
                    status=502,
                    message=fetch_error,
                    error_type="provider_error",
                    code="provider_models_unavailable",
                )
            if (
                model_id not in models
                and ui_settings._load_provider_instance(model_provider) is None
            ):
                return error_response(
                    status=404,
                    message=f"Модель '{model_id}' не найдена у провайдера '{model_provider}'.",
                    error_type="invalid_request_error",
                    code="model_not_found",
                )
            default_model = api._build_model_config(
                model_provider, model_id, catalog_capabilities=catalog_capabilities
            )
            api._save_default_model(default_model)
            runtime_model_state = cast(
                RuntimeModelStateProtocol, request.app["runtime_model_state"]
            )
            await runtime_model_state.set_global_main(default_model)

    if next_embeddings_settings is not None:
        agent_provider = cast(ScopedAgentProvider[api.AgentProtocol], request.app["agent_provider"])

        def _apply_embeddings(agent: api.AgentProtocol, scope: AgentScope) -> None:
            # Bounded handle for this agent's principal only: a member
            # agent without an embeddings delegation gets a handle
            # whose use fails explicitly, never the owner's raw key
            # broadcast from an owner settings change; expiry and
            # revocation stop the existing Agent at the next request.
            embeddings_key_handle = (
                api._provider_key_handle(
                    "openai",
                    access=KeyAccessContext(
                        principal_id=scope.principal_id,
                        owner_principal_id=_owner_principal_id(request.app["auth_config"]),
                        delegations=lambda: request.app.get("provider_key_delegations", ()),
                    ),
                    purpose="embeddings",
                )
                if next_embeddings_settings.provider == "openai"
                else None
            )
            embeddings_model_for_agent = (
                next_embeddings_settings.local_model
                if next_embeddings_settings.provider == "local"
                else next_embeddings_settings.openai_model
            )
            set_embeddings_config = getattr(agent, "set_embeddings_config", None)
            set_embeddings_model = getattr(agent, "set_embeddings_model", None)
            if callable(set_embeddings_config):
                set_embeddings_config(
                    provider=next_embeddings_settings.provider,
                    local_model=next_embeddings_settings.local_model,
                    openai_model=next_embeddings_settings.openai_model,
                    openai_api_key=embeddings_key_handle,
                )
            elif callable(set_embeddings_model):
                set_embeddings_model(embeddings_model_for_agent)

        failures = await agent_provider.apply_to_existing_scoped(_apply_embeddings)
        _log_agent_apply_failures("embeddings", failures)

    return _settings_response(request)


async def handle_admin_security_settings_update(request: web.Request) -> web.Response:
    admin_error = api._require_admin_bearer(request)
    if admin_error is not None:
        return admin_error
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    invalid_keys = sorted(
        {
            str(key).strip()
            for key in payload
            if str(key).strip() not in api.UI_SETTINGS_ADMIN_ALLOWED_TOP_LEVEL_KEYS
        }
    )
    if invalid_keys:
        return error_response(
            status=400,
            message=f"Неподдерживаемые control-plane поля: {', '.join(invalid_keys)}.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not payload:
        return error_response(
            status=400,
            message="Нужно передать control-plane изменения (tools и/или policy).",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )

    next_policy_profile: str | None = None
    policy_raw = payload.get("policy")
    if policy_raw is not None:
        if not isinstance(policy_raw, dict):
            return error_response(
                status=400,
                message="policy должен быть объектом.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        profile, yolo_armed, yolo_armed_at = api._load_policy_settings()
        if "profile" in policy_raw:
            profile = api._normalize_policy_profile(policy_raw.get("profile"))
        if "yolo_armed" in policy_raw:
            yolo_armed_raw = policy_raw.get("yolo_armed")
            if not isinstance(yolo_armed_raw, bool):
                return error_response(
                    status=400,
                    message="policy.yolo_armed должен быть bool.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            yolo_armed = yolo_armed_raw
        if profile == "yolo" or yolo_armed:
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
        if yolo_armed:
            yolo_armed_at = api._utc_now_iso()
        else:
            yolo_armed_at = None
        api._save_policy_settings(
            profile=profile,
            yolo_armed=yolo_armed,
            yolo_armed_at=yolo_armed_at,
        )
        next_policy_profile = profile

    next_tools_state: dict[str, bool] | None = None
    if next_policy_profile is not None:
        profile_base = api._tools_state_for_profile(next_policy_profile, api._load_tools_state())
        api._save_tools_state(profile_base)
        next_tools_state = dict(profile_base)

    tools_raw = payload.get("tools")
    if tools_raw is not None:
        if not isinstance(tools_raw, dict):
            return error_response(
                status=400,
                message="tools должен быть объектом.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        state_raw = tools_raw.get("state", tools_raw)
        if not isinstance(state_raw, dict):
            return error_response(
                status=400,
                message="tools.state должен быть объектом.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        current_state = (
            next_tools_state if next_tools_state is not None else api._load_tools_state()
        )
        known_tool_keys = set(current_state.keys())
        next_state = dict(current_state)
        for key, raw_value in state_raw.items():
            if not isinstance(key, str) or key not in known_tool_keys:
                return error_response(
                    status=400,
                    message=f"Неизвестный tools ключ: {key}",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            if not isinstance(raw_value, bool):
                return error_response(
                    status=400,
                    message=f"tools.{key} должен быть bool.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                )
            next_state[key] = raw_value
        api._save_tools_state(next_state)
        next_tools_state = dict(next_state)

    if next_tools_state is not None:
        agent_provider = cast(ScopedAgentProvider[api.AgentProtocol], request.app["agent_provider"])

        def _apply_tools(agent: api.AgentProtocol) -> None:
            update_tools_enabled = getattr(agent, "update_tools_enabled", None)
            if callable(update_tools_enabled):
                update_tools_enabled(next_tools_state)

        failures = await agent_provider.apply_to_existing(_apply_tools)
        _log_agent_apply_failures("tools", failures)

    return _settings_response(request)


def _manual_tts_synthesize(
    request: web.Request, agent: object, args: dict[str, JSONValue]
) -> ToolResult:
    """Owner-requested speech only. No model-controlled gateway or session grants."""
    access = _key_access_for_request(request)
    service = TtsTool(
        HttpClient(HttpConfig(max_bytes=20_000_000)),
        api_key_provider=lambda: api._resolve_provider_api_key(
            "openai", access=access, purpose="tts"
        ),
        audio_root_getter=lambda: _agent_audio_root(agent),
    )
    return service.handle(ToolRequest(name="tts", args=args))


async def handle_ui_tts_speak(request: web.Request) -> web.Response:
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None

    text_raw = payload.get("text")
    if not isinstance(text_raw, str) or not text_raw.strip():
        return error_response(
            status=400,
            message="text должен быть непустой строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    voice_id_raw = payload.get("voice_id")
    if voice_id_raw is not None and not isinstance(voice_id_raw, str):
        return error_response(
            status=400,
            message="voice_id должен быть строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    voice_raw = payload.get("voice")
    if voice_raw is not None and not isinstance(voice_raw, str):
        return error_response(
            status=400,
            message="voice должен быть строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    format_raw = payload.get("format")
    if format_raw is not None and not isinstance(format_raw, str):
        return error_response(
            status=400,
            message="format должен быть строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )

    hub = cast(UIHub, request.app["ui_hub"])
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_id is None:
        return session_error or error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    # Bind to the incarnation resolve just verified, before any
    # further await. A session created by resolve for a
    # client-supplied id binds the incarnation creation
    # established; a foreign successor in this window captures
    # None and reads as absent. Acting by session id alone would
    # resolve the successor's model, use its scoped audio
    # root, and spend the
    # provider TTS call for a session the caller no longer owns
    # (or that no longer exists).
    principal_id = _request_principal_id(request) or ""
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if incarnation is None:
        return _session_not_found_response()
    agent = await _resolve_agent(request, session_id)
    # The resolved agent/model may already be a successor's:
    # refuse typed before a model_not_found answer can oracle it.
    refusal = await _tts_incarnation_refusal(hub, session_id, principal_id, incarnation)
    if refusal is not None:
        return refusal
    if agent is None:
        return error_response(
            status=400,
            message="Модель сессии не выбрана.",
            error_type="configuration_error",
            code="model_not_found",
        )
    # Recheck the owning incarnation immediately before the effect.
    refusal = await _tts_incarnation_refusal(hub, session_id, principal_id, incarnation)
    if refusal is not None:
        return refusal
    preferences = cast(PreferencesStore, request.app["preferences_store"])
    speech_preferences = preferences.get(principal_id).value
    if not speech_preferences.manual_listen_enabled:
        return error_response(
            status=409,
            message="Включите ручную озвучку в Settings → Models and connections.",
            error_type="configuration_error",
            code="speech_disabled",
        )

    args: dict[str, JSONValue] = {"text": text_raw.strip()}
    voice_value = (
        voice_raw.strip()
        if isinstance(voice_raw, str) and voice_raw.strip()
        else voice_id_raw.strip()
        if isinstance(voice_id_raw, str) and voice_id_raw.strip()
        else speech_preferences.manual_voice
    )
    if voice_value is not None:
        args["voice"] = voice_value
        args["voice_id"] = voice_value
    if isinstance(format_raw, str) and format_raw.strip():
        args["format"] = format_raw.strip().lower()

    result = _manual_tts_synthesize(request, agent, args)
    if not result.ok:
        return _tts_error_response(result.error or "TTS tool failed.")

    file_path_raw = result.data.get("file_path")
    format_value = str(result.data.get("format") or args.get("format") or "mp3").strip().lower()
    if format_value not in {"mp3", "wav"}:
        format_value = "mp3"
    if not isinstance(file_path_raw, str) or not file_path_raw.strip():
        return error_response(
            status=502,
            message="TTS tool не вернул путь к аудиофайлу.",
            error_type="upstream_error",
            code="tts_failed",
        )

    audio_root = _agent_audio_root(agent)
    candidate = Path(file_path_raw.strip())
    try:
        audio_rel = candidate.relative_to(audio_root)
    except ValueError:
        # The legacy TtsTool returns a path relative to the server
        # working directory (sandbox/audio/tts_….mp3); resolve it
        # against the working directory first, as the pre-SEC-04 code
        # did. The fd-based read below re-validates the result, so
        # resolve() here only maps the name, it grants nothing. A
        # scoped tool returns its own principal root, so a foreign
        # principal's audio path never maps into this root.
        try:
            audio_rel = candidate.resolve().relative_to(audio_root.resolve())
        except (ValueError, OSError, RuntimeError):
            # resolve() can also fail on a symlink loop (RuntimeError)
            # or an unreadable component (OSError): same controlled
            # 502 as a foreign path, never an unhandled 500.
            return error_response(
                status=502,
                message="TTS tool вернул недопустимый путь аудиофайла.",
                error_type="upstream_error",
                code="tts_failed",
            )
    if len(audio_rel.parts) != 1:
        # TTS writes a single basename into the audio root; anything
        # nested is not a file this tool produced.
        return error_response(
            status=502,
            message="TTS tool вернул недопустимый путь аудиофайла.",
            error_type="upstream_error",
            code="tts_failed",
        )
    try:
        # Same fd-based audio opener as STT: the root itself and the
        # file are opened O_NOFOLLOW and pinned by fd, so a symlinked
        # audio root (or one swapped in after the path mapping above)
        # fails closed as a missing file instead of redirecting the
        # readback into another principal's tree. No separate
        # is_symlink() pathname check: it would validate one object
        # and read another. The byte cap is enforced on the bytes
        # actually read from the pinned fd.
        audio_bytes = read_audio_bytes(
            audio_root,
            audio_rel.name,
            max_bytes=api.MAX_TTS_AUDIO_BYTES,
        )
    except FileNotFoundError:
        return error_response(
            status=502,
            message="Аудиофайл TTS не найден.",
            error_type="upstream_error",
            code="tts_failed",
        )
    except ValueError as exc:
        return error_response(
            status=502,
            message=f"TTS tool вернул недопустимый путь аудиофайла: {exc}",
            error_type="upstream_error",
            code="tts_failed",
        )
    except OSError:
        # System error (EMFILE/EIO) from the fd opener, propagated
        # instead of masked as not-found: same controlled 502.
        return error_response(
            status=502,
            message="Не удалось прочитать аудиофайл TTS.",
            error_type="upstream_error",
            code="tts_failed",
        )

    response = web.Response(
        body=audio_bytes,
        content_type=f"audio/{format_value}",
        headers={"Cache-Control": "no-store"},
    )
    response.headers["Content-Disposition"] = content_disposition("inline", audio_rel.name)
    return response


async def handle_ui_stt_transcribe(request: web.Request) -> web.Response:
    # STT spends the owner's provider key: owner-only, like TTS.
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    if not has_multipart_content_type(request):
        note_unsupported_media_type(request)
        return error_response(
            status=415,
            message="Ожидался multipart/form-data с полем audio.",
            error_type="invalid_request_error",
            code=UNSUPPORTED_MEDIA_TYPE_CODE,
        )
    try:
        stt_endpoint = validate_speech_endpoint(api.OPENAI_STT_ENDPOINT, kind="stt")
    except SpeechUpstreamError as exc:
        return error_response(
            status=502,
            message=str(exc),
            error_type="configuration_error",
            code=exc.code.value,
        )
    api_key = api._resolve_provider_api_key(
        "openai", access=_key_access_for_request(request), purpose="stt"
    )
    if not api_key:
        return error_response(
            status=409,
            message="Не задан OpenAI API key для STT (env или Settings → API Keys).",
            error_type="configuration_error",
            code="stt_api_key_missing",
        )

    body_deadline = asyncio.get_running_loop().time() + BODY_READ_TIMEOUT_SECONDS
    try:
        async with asyncio.timeout_at(body_deadline):
            reader = await request.multipart()
    except TimeoutError:
        increment_metric("request_resource_denials_total", reason="body_timeout")
        refusal = error_response(
            status=408,
            message="Тело запроса не поступило в срок.",
            error_type="invalid_request_error",
            code=BODY_READ_TIMEOUT_CODE,
        )
        refusal.force_close()
        return refusal
    except Exception:  # noqa: BLE001
        return error_response(
            status=400,
            message="Ожидался multipart/form-data с полем audio.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )

    audio_bytes: bytes | None = None
    audio_filename = "recording.webm"
    audio_content_type = "application/octet-stream"
    language = "ru"
    try:
        while True:
            async with asyncio.timeout_at(body_deadline):
                part = await reader.next()
            if part is None:
                break
            if not isinstance(part, BodyPartReader):
                continue
            name = str(getattr(part, "name", "") or "").strip()
            if not name:
                continue
            if name == "language":
                try:
                    async with asyncio.timeout_at(body_deadline):
                        language_raw = await part.text()
                except TimeoutError:
                    raise
                except Exception:  # noqa: BLE001
                    language_raw = ""
                normalized_language = language_raw.strip()
                if normalized_language:
                    language = normalized_language
                continue
            if name != "audio":
                continue
            audio_filename_raw = getattr(part, "filename", None)
            if isinstance(audio_filename_raw, str) and audio_filename_raw.strip():
                audio_filename = audio_filename_raw.strip()
            part_content_types = part.headers.getall("Content-Type", [])
            part_content_type = part_content_types[0] if len(part_content_types) == 1 else None
            if isinstance(part_content_type, str) and part_content_type.strip():
                audio_content_type = part_content_type.strip()
            chunks: list[bytes] = []
            total_size = 0
            while True:
                async with asyncio.timeout_at(body_deadline):
                    chunk = await part.read_chunk()
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > api.MAX_STT_AUDIO_BYTES:
                    return error_response(
                        status=413,
                        message="Аудиофайл слишком большой.",
                        error_type="invalid_request_error",
                        code="payload_too_large",
                    )
                chunks.append(chunk)
            if chunks:
                audio_bytes = b"".join(chunks)

    except TimeoutError:
        increment_metric("request_resource_denials_total", reason="body_timeout")
        refusal = error_response(
            status=408,
            message="Тело запроса не поступило в срок.",
            error_type="invalid_request_error",
            code=BODY_READ_TIMEOUT_CODE,
        )
        refusal.force_close()
        return refusal
    except (web.HTTPException, RequestPayloadError):
        # A declared gzip/deflate body that does not decode raises
        # the transport payload error mid-multipart; keep the
        # refusal typed instead of leaking bare text/plain.
        return error_response(
            status=400,
            message="Ожидался multipart/form-data с полем audio.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )

    if audio_bytes is None:
        return error_response(
            status=400,
            message="Поле audio обязательно.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )

    try:
        requests_module = api._requests_module()
        response = requests_module.post(
            stt_endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            data={
                "model": "whisper-1",
                "language": language,
                "response_format": "json",
            },
            files={"file": (audio_filename, audio_bytes, audio_content_type)},
            timeout=api.MODEL_FETCH_TIMEOUT,
            stream=True,
        )
    except Exception:  # noqa: BLE001
        return error_response(
            status=502,
            message="Не удалось связаться с STT-провайдером.",
            error_type="upstream_error",
            code="upstream_error",
        )

    # Read the bounded raw body and classify it before parsing:
    # HTML from a login page/proxy, a non-JSON body and a non-2xx
    # status are typed speech_upstream_* errors with status and
    # content-type, never a bare "unexpected response" (and the UI
    # never has to guess from invalid JSON).
    try:
        upstream_body = read_bounded_body(response, max_bytes=STT_RESPONSE_MAX_BYTES)
    except Exception:  # noqa: BLE001
        return error_response(
            status=502,
            message="STT-провайдер вернул неожиданный ответ.",
            error_type="upstream_error",
            code="upstream_error",
        )
    response_headers = getattr(response, "headers", None)
    speech_error = classify_speech_response(
        kind="stt",
        endpoint=stt_endpoint,
        status=response.status_code,
        content_type=content_type_from_headers(
            dict(response_headers) if response_headers else None
        ),
        body=upstream_body,
    )
    if speech_error is not None:
        if speech_error.code is SpeechUpstreamCode.HTTP_ERROR and response.status_code in {
            400,
            415,
            422,
        }:
            return error_response(
                status=400,
                message=_openai_error_message(upstream_body) or "Неподдерживаемый формат аудио.",
                error_type="invalid_request_error",
                code="unsupported_audio_format",
            )
        return error_response(
            status=502,
            message=str(speech_error),
            error_type="upstream_error",
            code=speech_error.code.value,
            details={
                "status": response.status_code,
                "content_type": speech_error.content_type,
            },
        )

    try:
        import json

        payload = json.loads(upstream_body.decode("utf-8"))
    except Exception:  # noqa: BLE001
        payload = None
    if not isinstance(payload, dict):
        return error_response(
            status=502,
            message="STT-провайдер вернул неожиданный ответ.",
            error_type="upstream_error",
            code="upstream_error",
        )
    text_raw = payload.get("text")
    if not isinstance(text_raw, str) or not text_raw.strip():
        return error_response(
            status=502,
            message="STT-провайдер не вернул текст распознавания.",
            error_type="upstream_error",
            code="upstream_error",
        )
    return json_response(
        {
            "text": text_raw.strip(),
            "model": "whisper-1",
            "language": language,
        }
    )
