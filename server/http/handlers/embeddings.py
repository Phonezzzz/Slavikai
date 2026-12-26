from __future__ import annotations

from aiohttp import web

from memory.vector_index import VectorIndex
from server.embedding_download import EmbeddingDownloadManager
from server.http.common.auth import _request_identity, _require_owner
from server.http.common.json_body import json_object_or_error
from server.http.common.responses import error_response, json_response
from server.http_api import _load_embeddings_settings
from shared.models import JSONValue


async def handle_embeddings_status(request: web.Request) -> web.Response:
    manager: EmbeddingDownloadManager = request.app["embedding_download_manager"]
    settings = _load_embeddings_settings()
    snapshot = await manager.status(settings.local_model)
    identity = _request_identity(request)
    owner = identity is not None and identity.role == "owner"
    runtime_ready = VectorIndex.is_local_model_loaded(settings.local_model)
    payload: dict[str, JSONValue] = {
        **snapshot.to_dict(),
        "provider": settings.provider,
        "runtime_ready": runtime_ready,
        "can_activate": (
            owner
            and settings.provider == "local"
            and snapshot.state == "ready"
            and not runtime_ready
        ),
        "can_download": (
            owner
            and settings.provider == "local"
            and snapshot.state in {"missing", "error", "package_missing"}
        ),
    }
    if not owner:
        # The raw load error can carry local cache paths; a member
        # only needs the state to render the notice banner.
        payload["error"] = None
        payload["error_code"] = None
        payload["phase"] = "idle"
    return json_response(payload)


async def handle_embeddings_download(request: web.Request) -> web.Response:
    owner_error = _require_owner(request)
    if owner_error is not None:
        return owner_error
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    if payload.get("confirm") is not True:
        return error_response(
            status=400,
            message="Для загрузки embeddings требуется confirm=true.",
            error_type="invalid_request_error",
            code="confirm_required",
        )
    settings = _load_embeddings_settings()
    if settings.provider != "local":
        return error_response(
            status=409,
            message="Local embeddings provider is not selected in Settings.",
            error_type="configuration_error",
            code="embeddings_provider_not_local",
        )
    model_raw = payload.get("model", settings.local_model)
    if not isinstance(model_raw, str) or not model_raw.strip():
        return error_response(
            status=400,
            message="model должен быть непустой строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if model_raw.strip() != settings.local_model:
        return error_response(
            status=409,
            message="Сначала сохраните выбранную local embeddings model в Settings.",
            error_type="configuration_error",
            code="embeddings_model_not_saved",
        )
    manager: EmbeddingDownloadManager = request.app["embedding_download_manager"]
    snapshot, started = await manager.start(model_raw)
    if snapshot.state == "error":
        return error_response(
            status=503,
            message="Не удалось настроить локальную embeddings model.",
            error_type="configuration_error",
            code=snapshot.error_code or "embeddings_setup_failed",
            details=snapshot.to_dict(),
        )
    return json_response({**snapshot.to_dict(), "started": started}, status=202 if started else 200)
