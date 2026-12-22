from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Literal, cast

import requests
from aiohttp import web

from config.api_keys import ApiKeyStoreError
from llm.cancellation import GenerationCancelled, cancel_generation
from llm.capabilities import NativeToolQualification
from llm.local_http_brain import LocalHttpBrain
from llm.qualification import ProtocolQualificationError, run_inert_qualification
from llm.retry import ProviderRequestError
from llm.types import ModelConfig, is_custom_provider_id
from server import http_api as api
from server.agent_provider import ScopedAgentProvider
from server.http.common.auth import (
    _ensure_session_owned,
    _key_access_for_request,
    _request_principal_id,
    _require_owner,
    _session_not_found_response,
)
from server.http.common.json_body import StrictJsonError, read_json_object
from server.http.common.key_delegation import (
    KeyAccessContext,
    ProviderKeyDelegationRequired,
)
from server.http.common.responses import error_response, json_response
from server.http.common.runtime_contract import (
    AgentProtocol,
    _agent_scope,
    _require_scoped_provider_access,
    _resolve_runtime_main_for_session,
)
from server.http.common.ui_settings import _load_provider_instance
from server.ui_hub import UIHub
from shared.models import JSONValue

QUALIFICATION_TIMEOUT_SECONDS = 45.0


class _IncarnationRefusal(Exception):
    def __init__(self, response: web.Response) -> None:
        super().__init__("session incarnation replaced")
        self.response = response


def _session_replaced_response() -> web.Response:
    return error_response(
        status=409,
        message="Session was replaced by a newer incarnation.",
        error_type="invalid_request_error",
        code="session_replaced",
    )


class _QualificationBinding:
    """The session incarnation whose ownership was verified.

    A session id alone does not name an incarnation: import
    replace/merge-overwrite and delete+recreate install a
    successor under the same id without taking any handler lock,
    so every await after the ownership check (request body,
    config resolve, agent creation, the protocol probe itself)
    is a window in which the successor -- including a foreign
    principal's -- would otherwise receive the stale operation:
    its model config would answer capabilities, and a stale
    qualify would run the provider probe for the successor
    config and install the qualification on the scope agent.
    """

    def __init__(
        self,
        *,
        hub: UIHub,
        session_id: str,
        principal_id: str,
        incarnation: str,
    ) -> None:
        self._hub = hub
        self.session_id = session_id
        self._principal_id = principal_id
        self._incarnation = incarnation

    async def recheck(self) -> None:
        """Refuse typed if the captured incarnation was replaced."""
        current = await self._hub.capture_owned_session_incarnation(
            self.session_id,
            self._principal_id,
        )
        if current is None:
            raise _IncarnationRefusal(_session_not_found_response())
        if current != self._incarnation:
            raise _IncarnationRefusal(_session_replaced_response())


async def _capture_binding(
    request: web.Request,
    session_id: str,
) -> tuple[_QualificationBinding | None, web.Response | None]:
    hub = cast(UIHub, request.app["ui_hub"])
    denied = await _ensure_session_owned(request, hub, session_id)
    if denied is not None:
        return None, denied
    # Bind to the incarnation ownership just verified, before any
    # further await; a successor in this window captures None
    # (foreign/absent) or a different incarnation (own, refused
    # at the first recheck against the captured value only if it
    # was already the successor at capture -- then it is the
    # incarnation the caller addressed).
    principal_id = _request_principal_id(request) or ""
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if incarnation is None:
        return None, _session_not_found_response()
    binding = _QualificationBinding(
        hub=hub,
        session_id=session_id,
        principal_id=principal_id,
        incarnation=incarnation,
    )
    return binding, None


def _revision(path: Path) -> tuple[int, int, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def _context_validator(
    config: ModelConfig, key: str, access: KeyAccessContext
) -> Callable[[], bool]:
    # Замыкание не удерживает Request/Agent или raw secret. Проверка ревизий
    # не позволяет rotation away/back оживить старое proof.
    provider_id, endpoint = config.provider, config.base_url
    paths = (api.API_KEYS_PATH, api.UI_SETTINGS_PATH)
    revisions = tuple(_revision(path) for path in paths)
    digest = hashlib.sha256(key.encode()).digest()

    def current() -> bool:
        try:
            instance = _load_provider_instance(provider_id)
            current_key = api._resolve_provider_api_key(
                provider_id, access=access, purpose="qualification"
            )
            return (
                tuple(_revision(path) for path in paths) == revisions
                and instance is not None
                and endpoint == f"{instance['base_url']}/chat/completions"
                and current_key is not None
                and hashlib.sha256(current_key.encode()).digest() == digest
                and tuple(_revision(path) for path in paths) == revisions
            )
        except (
            OSError,
            ValueError,
            ApiKeyStoreError,
            ProviderKeyDelegationRequired,
        ):
            return False

    return current


async def _watch_disconnect(request: web.Request, token: asyncio.Event) -> None:
    while not token.is_set():
        if request.transport is None or request.transport.is_closing():
            cancel_generation(token)
            return
        await asyncio.sleep(0.1)


async def handle_model_capabilities(request: web.Request) -> web.Response:
    denied = _require_owner(request)
    if denied is not None:
        return denied
    session_id = request.match_info["session_id"]
    binding, denied = await _capture_binding(request, session_id)
    if denied is not None or binding is None:
        return denied or _session_not_found_response()
    try:
        return await _model_capabilities(request, session_id, binding)
    except _IncarnationRefusal as refusal:
        return refusal.response


async def _model_capabilities(
    request: web.Request,
    session_id: str,
    binding: _QualificationBinding,
) -> web.Response:
    config = await _resolve_runtime_main_for_session(request, session_id)
    # The resolved config may already be a successor's: refuse
    # typed before it can answer the stale request.
    await binding.recheck()
    if config is None or not is_custom_provider_id(config.provider):
        return json_response({"state": "unknown", "can_check": False})
    _require_scoped_provider_access(request, config.provider, config)
    provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
    scope = _agent_scope(request, session_id)
    lock = provider.lock_for(scope)
    agent = await provider.get_existing_for_current_task(scope)
    await binding.recheck()
    state = "unknown"
    source = "not_observed"
    if agent is not None and isinstance(agent.brain, LocalHttpBrain) and not lock.locked():
        evidence = agent.brain.native_tool_capability_for(config).model
        state, source = evidence.state, evidence.source
    return json_response(
        {
            "state": state,
            "source": source,
            "can_check": (
                not provider.is_static
                and not lock.locked()
                and bool(
                    api._resolve_provider_api_key(
                        config.provider,
                        access=_key_access_for_request(request),
                        purpose="qualification",
                    )
                )
                and (agent is None or agent.last_approval_request is None)
            ),
        }
    )


async def handle_model_qualify(request: web.Request) -> web.Response:
    denied = _require_owner(request)
    if denied is not None:
        return denied
    session_id = request.match_info["session_id"]
    binding, denied = await _capture_binding(request, session_id)
    if denied is not None or binding is None:
        return denied or _session_not_found_response()
    try:
        return await _model_qualify(request, session_id, binding)
    except _IncarnationRefusal as refusal:
        return refusal.response


async def _model_qualify(
    request: web.Request,
    session_id: str,
    binding: _QualificationBinding,
) -> web.Response:
    body: dict[str, JSONValue] | None
    try:
        body = await read_json_object(request)
    except StrictJsonError:
        body = None
    await binding.recheck()
    if body is None or set(body) != {"confirm"} or body["confirm"] is not True:
        return error_response(
            status=400,
            message="Нужен явный confirm=true.",
            error_type="invalid_request_error",
            code="confirmation_required",
        )
    provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
    lock = provider.lock_for(_agent_scope(request, session_id))
    if provider.is_static or lock.locked():
        return error_response(
            status=409,
            message="Модель занята или scope недоступен.",
            error_type="conflict_error",
            code="qualification_unavailable",
        )
    config = await _resolve_runtime_main_for_session(request, session_id)
    await binding.recheck()
    if config is None or not is_custom_provider_id(config.provider):
        return error_response(
            status=400,
            message="Нужна выбранная custom model.",
            error_type="invalid_request_error",
            code="custom_model_required",
        )
    _require_scoped_provider_access(request, config.provider, config)
    agent = await provider.get_for_current_task(_agent_scope(request, session_id), config)
    await binding.recheck()
    if lock.locked() or agent.last_approval_request is not None:
        return error_response(
            status=409,
            message="Сначала завершите выполнение или approval.",
            error_type="conflict_error",
            code="qualification_unavailable",
        )
    async with lock:
        if agent.last_approval_request is not None:
            return error_response(
                status=409,
                message="Сначала завершите approval.",
                error_type="conflict_error",
                code="qualification_unavailable",
            )
        await binding.recheck()
        agent.set_native_tool_qualification(None)
        resolved = await _resolve_runtime_main_for_session(request, session_id)
        await binding.recheck()
        if resolved != config:
            return error_response(
                status=409,
                message="Модель изменилась.",
                error_type="conflict_error",
                code="qualification_context_changed",
            )
        key_access = _key_access_for_request(request)
        key = api._resolve_provider_api_key(
            config.provider, access=key_access, purpose="qualification"
        )
        if not key:
            return error_response(
                status=400,
                message="Нет собственного API key выбранного route.",
                error_type="invalid_request_error",
                code="provider_key_missing",
            )
        key_handle = api._provider_key_handle(
            config.provider, access=key_access, purpose="qualification"
        )
        await binding.recheck()
        agent.reconfigure_models(
            config, main_api_key=None, persist=False, main_api_key_provider=key_handle
        )
        current = _context_validator(config, key, key_access)
        probe = LocalHttpBrain(config, api_key=None, api_key_provider=key_handle)
        if not isinstance(agent.brain, LocalHttpBrain) or (
            agent.brain.request_binding(config) != probe.request_binding(config)
        ):
            return error_response(
                status=409,
                message="Runtime credential context отличается от saved route.",
                error_type="conflict_error",
                code="qualification_context_changed",
            )
        token = asyncio.Event()
        worker = asyncio.create_task(
            asyncio.to_thread(run_inert_qualification, probe, config, token, current)
        )
        monitor = asyncio.create_task(_watch_disconnect(request, token))
        state: Literal["supported", "unsupported", "unknown"] = "supported"
        message = "Sync, stream и role=tool protocol проверены для текущей session."
        timed_out = False
        try:
            try:
                await asyncio.wait_for(
                    asyncio.shield(worker), timeout=QUALIFICATION_TIMEOUT_SECONDS
                )
            except ProtocolQualificationError as exc:
                state, message = "unsupported", str(exc)
            except TimeoutError:
                timed_out = True
                cancel_generation(token)
                state, message = "unknown", "Проверка превысила время; protocol не подтверждён."
            except GenerationCancelled:
                state, message = "unknown", "Проверка отменена."
            except (ProviderRequestError, requests.RequestException):
                state, message = "unknown", "Provider недоступен; protocol не подтверждён."
            final_config = await _resolve_runtime_main_for_session(request, session_id)
            # A successor installed during the probe (an identical
            # model copy passes the config compare) must not
            # receive the qualification or the result.
            await binding.recheck()
            if (
                (token.is_set() and not timed_out)
                or request.transport is None
                or request.transport.is_closing()
                or not current()
                or final_config != config
            ):
                return error_response(
                    status=409,
                    message="Контекст проверки изменился или отменён.",
                    error_type="conflict_error",
                    code="qualification_context_changed",
                )
            if state != "unknown":
                agent.set_native_tool_qualification(
                    NativeToolQualification(
                        binding=probe.request_binding(config),
                        is_current=current,
                        state=state,
                    )
                )
            return json_response(
                {
                    "state": state,
                    "source": "inert_protocol_v1" if state != "unknown" else "not_observed",
                    "message": message,
                    "can_check": True,
                }
            )
        finally:
            cancel_generation(token)
            await asyncio.gather(worker, return_exceptions=True)
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor
