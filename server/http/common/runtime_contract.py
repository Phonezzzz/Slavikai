from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from typing import Protocol, cast

import requests
from aiohttp import web

from core.agent_response import AgentResponse
from core.approval_policy import ApprovalCategory, ApprovalRequest
from core.desktop_policy import DesktopApprovalRule
from core.desktop_runtime import DesktopRunAdmission
from core.response_preferences import ResponsePreferences
from core.task_run_storage import TaskRunStore
from core.user_auth import UserAuthChoice, UserAuthRequest
from llm.capabilities import NativeToolQualification
from llm.stream_model import StreamEvent
from llm.types import ModelConfig, is_chatgpt_plan_provider
from server.agent_provider import AgentScope, ScopedAgentProvider
from server.http.common.approval_store import (
    MAX_APPROVAL_SCOPES as MAX_APPROVAL_SCOPES,
)
from server.http.common.approval_store import (
    MAX_SESSION_DESKTOP_RULES_PER_SCOPE as MAX_SESSION_DESKTOP_RULES_PER_SCOPE,
)
from server.http.common.approval_store import (
    MAX_TOTAL_SESSION_DESKTOP_RULES as MAX_TOTAL_SESSION_DESKTOP_RULES,
)
from server.http.common.approval_store import (
    ApprovalStoreCapacityError as ApprovalStoreCapacityError,
)
from server.http.common.approval_store import (
    SessionApprovalStore as SessionApprovalStore,
)
from server.http.common.auth import (
    _ensure_session_owned,
    _key_access_for_request,
    _request_identity,
    _request_principal_id,
)
from server.http.common.key_delegation import KeyAccessContext
from server.http.common.responses import error_response as _error_response
from server.http.common.route_options import config_for_route_identity
from server.http.common.ui_runtime import _set_current_plan_step_status
from server.http.common.ui_settings import (
    CUSTOM_PROVIDER_PREFIX,
    _build_model_config,
    _load_provider_instance,
    _provider_key_handle,
    _resolve_provider_api_key,
)
from server.http.handlers.chatgpt_plan import require_chatgpt_plan
from server.ui_hub import SessionReplacedError, UIHub, workflow_identity_matches
from shared.memory_companion_models import FeedbackLabel, FeedbackRating
from shared.models import JSONValue, LLMMessage, ToolResult
from shared.task_run import TaskRun
from shared.tool_capture import CaptureBinding
from tools.tool_registry import ExecutionMode


class TracerProtocol(Protocol):
    def log(
        self,
        event_type: str,
        message: str,
        meta: dict[str, JSONValue] | None = None,
    ) -> None: ...


class AgentProtocol(Protocol):
    def set_native_tool_qualification(self, proof: NativeToolQualification | None) -> None: ...

    response_preferences: ResponsePreferences
    brain: object
    tools_enabled: dict[str, bool]
    last_approval_request: ApprovalRequest | None
    last_user_auth_request: UserAuthRequest | None
    last_approval_resume_payload: dict[str, JSONValue] | None
    last_chat_interaction_id: str | None
    tracer: TracerProtocol

    def set_session_context(
        self,
        session_id: str | None,
        approved_categories: set[ApprovalCategory],
    ) -> None: ...

    def reconfigure_models(
        self,
        main_config: ModelConfig,
        main_api_key: str | None = None,
        *,
        persist: bool = True,
        main_api_key_provider: Callable[[], str | None] | None = None,
    ) -> None: ...

    def set_runtime_state(
        self,
        *,
        mode: str,
        active_plan: dict[str, JSONValue] | None,
        active_task: dict[str, JSONValue] | None,
        auto_state: dict[str, JSONValue] | None = None,
        enforce_plan_guard: bool,
    ) -> None: ...

    def respond(
        self,
        messages: list[LLMMessage],
        *,
        auto_capture: CaptureBinding | None = None,
        desktop_admission: DesktopRunAdmission | None = None,
    ) -> AgentResponse: ...

    def bind_chat_approval_run(
        self,
        identity: str,
        run: TaskRun,
        *,
        security_fingerprint: str,
        approved_categories: set[ApprovalCategory],
        session_incarnation: str | None = None,
    ) -> None: ...
    def validate_chat_approval_security(
        self, identity: str, security_fingerprint: str, approved_categories: set[ApprovalCategory]
    ) -> None: ...
    def validate_chat_approval_model(
        self, identity: str, main_config: ModelConfig, main_api_key: str | None
    ) -> None: ...
    def paused_chat_model_config(
        self, identity: str, session_id: str, mode: str
    ) -> ModelConfig | None: ...
    def chat_approval_run(
        self, identity: str, *, expected_incarnation: str | None = None
    ) -> TaskRun | None: ...
    def validate_chat_approval(self, identity: str) -> None: ...
    def cancel_chat_approval(self, identity: str) -> dict[str, JSONValue] | None: ...

    def add_chat_approval_rule(self, identity: str, rule: DesktopApprovalRule) -> None: ...
    def set_desktop_policy_context(
        self, rules: list[DesktopApprovalRule], principal_id: str
    ) -> None: ...
    def drain_consumed_desktop_rule_ids(self) -> list[str]: ...

    def resume_chat_approval(
        self, identity: str, *, cancellation_token: asyncio.Event | None = None
    ) -> AgentResponse: ...
    def chat_user_auth_request(self, identity: str) -> UserAuthRequest | None: ...
    def resume_chat_user_auth(
        self,
        identity: str,
        choice: UserAuthChoice,
        *,
        cancellation_token: asyncio.Event | None = None,
    ) -> AgentResponse: ...
    def resume_restarted_auto_run(
        self,
        run_id: str,
        *,
        store: TaskRunStore,
        cancellation_token: asyncio.Event | None = None,
    ) -> AgentResponse: ...

    def respond_stream(
        self,
        messages: list[LLMMessage],
        cancellation_token: asyncio.Event | None = None,
        *,
        auto_capture: CaptureBinding | None = None,
        desktop_admission: DesktopRunAdmission | None = None,
    ) -> Iterator[StreamEvent]: ...

    def update_tools_enabled(self, state: dict[str, bool]) -> None: ...
    def apply_runtime_tools_enabled(self, state: dict[str, bool]) -> None: ...
    def apply_runtime_workspace_root(self, workspace_root: str | None) -> None: ...
    def compile_plan_steps(
        self,
        goal: str,
        audit_log: list[dict[str, JSONValue]],
    ) -> list[dict[str, JSONValue]]: ...

    def call_tool(
        self,
        name: str,
        args: dict[str, JSONValue] | None = None,
        raw_input: str | None = None,
        *,
        confirmed_decision: bool = False,
        run_mode: ExecutionMode | None = None,
    ) -> ToolResult: ...

    def build_memory_save_preview(
        self,
        text: str,
        *,
        source_kind: str,
        source_id: str | None = None,
        lang_hint: str | None = None,
        deterministic_only: bool = False,
    ) -> dict[str, JSONValue]: ...

    def prepare_session_summary(
        self,
        messages: list[LLMMessage],
        *,
        cancellation_token: asyncio.Event | None = None,
    ) -> dict[str, JSONValue] | None: ...

    def close_session_context(self) -> None: ...

    def session_context_busy(self) -> bool: ...

    def apply_confirmed_memory_save(
        self,
        proposed_action: dict[str, JSONValue],
        *,
        source_kind: str,
        source_id: str | None = None,
    ) -> ToolResult: ...

    def record_feedback_event(
        self,
        *,
        interaction_id: str,
        rating: FeedbackRating,
        labels: list[FeedbackLabel],
        free_text: str | None,
    ) -> None: ...


class RequestsModuleProtocol(Protocol):
    def post(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = ...,
        data: dict[str, str] | None = ...,
        files: dict[str, tuple[str, bytes, str]] | None = ...,
        timeout: int | float | None = ...,
        stream: bool = ...,
    ) -> requests.Response: ...


class RuntimeModelStateProtocol(Protocol):
    async def get_global_main(self) -> ModelConfig | None: ...

    async def set_global_main(self, main: ModelConfig | None) -> None: ...

    async def get_session_override(self, session_id: str) -> ModelConfig | None: ...

    async def set_session_override(self, session_id: str, main: ModelConfig | None) -> None: ...

    def set_session_override_now(self, session_id: str, main: ModelConfig | None) -> None: ...

    async def get_session_revision(self, session_id: str) -> int: ...

    async def clear_session_override(self, session_id: str) -> None: ...


class RuntimeModelResolverProtocol(Protocol):
    async def resolve_main(self, session_id: str | None) -> ModelConfig | None: ...


def _model_not_selected_response() -> web.Response:
    return _error_response(
        status=409,
        message="Не выбрана модель. Выберите модель в UI и повторите.",
        error_type="configuration_error",
        code="model_not_selected",
    )


def _agent_scope(request: web.Request, session_id: str | None = None) -> AgentScope:
    principal_id = _request_principal_id(request)
    if principal_id is None:
        raise RuntimeError("Request principal is unavailable")
    normalized_session = session_id.strip() if isinstance(session_id, str) else ""
    return AgentScope(
        principal_id=principal_id,
        session_id=normalized_session or "__principal__",
    )


def _agent_lock_for_request(
    request: web.Request,
    session_id: str | None = None,
) -> asyncio.Lock:
    provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
    return provider.lock_for(_agent_scope(request, session_id))


async def _get_scoped_agent(
    *,
    provider: ScopedAgentProvider[AgentProtocol],
    scope: AgentScope,
    main_config: ModelConfig | None,
    access: KeyAccessContext,
) -> AgentProtocol:
    # Static-principal refusal keeps precedence; then the key is
    # resolved (ADR-0007 gate) before borrowing/reconfiguring, so a
    # revoked delegation refuses the request instead of leaving the
    # previously configured brain usable through this path.
    provider.assert_scope_allowed(scope)
    if main_config is not None:
        _resolve_provider_api_key(
            main_config.provider,
            access=access,
            purpose="chat",
            embedded_api_key=main_config.api_key,
        )
    agent = await provider.get_for_current_task(scope, main_config)
    if main_config is not None:
        async with provider.lock_for(scope):
            agent.reconfigure_models(
                main_config,
                # Raw key is not stored in the long-lived Agent; the
                # handle re-gates delegation on every provider request.
                main_api_key=None,
                persist=False,
                main_api_key_provider=_provider_key_handle(
                    main_config.provider,
                    access=access,
                    purpose="chat",
                    embedded_api_key=main_config.api_key,
                ),
            )
    return agent


async def _resolve_agent(
    request: web.Request,
    session_id: str | None = None,
) -> AgentProtocol | None:
    provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
    resolver = cast(RuntimeModelResolverProtocol, request.app["runtime_model_resolver"])
    main_config = await resolver.resolve_main(session_id)
    if main_config is None and not provider.is_static:
        return None
    if main_config is not None:
        _require_scoped_provider_access(request, main_config.provider, main_config)
    try:
        scope = _agent_scope(request, session_id)
        return await _get_scoped_agent(
            provider=provider,
            scope=scope,
            main_config=main_config,
            access=_key_access_for_request(request),
        )
    except RuntimeError as exc:
        if "Не выбрана модель" in str(exc):
            return None
        raise


async def _resolve_agent_for_base_http(
    request: web.Request,
    session_id: str | None = None,
) -> AgentProtocol | None:
    provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
    resolver = cast(RuntimeModelResolverProtocol, request.app["runtime_model_resolver"])
    main_config = await resolver.resolve_main(session_id)
    if main_config is None and not provider.is_static:
        return None
    if main_config is not None:
        _require_scoped_provider_access(request, main_config.provider, main_config)
    try:
        scope = _agent_scope(request, session_id)
        return await _get_scoped_agent(
            provider=provider,
            scope=scope,
            main_config=main_config,
            access=_key_access_for_request(request),
        )
    except RuntimeError as exc:
        if "Не выбрана модель" in str(exc):
            return None
        raise


def _selected_model_snapshot(main_config: ModelConfig) -> dict[str, str]:
    return {"provider": main_config.provider, "model": main_config.model}


def _require_scoped_provider_access(
    request: web.Request, provider: str, config: ModelConfig | None = None
) -> None:
    if is_chatgpt_plan_provider(provider):
        require_chatgpt_plan(request)
    if provider.startswith(CUSTOM_PROVIDER_PREFIX):
        identity = _request_identity(request)
        if identity is None or identity.role != "owner":
            raise PermissionError("Owner access required for custom provider.")
        instance = _load_provider_instance(provider)
        if instance is None:
            raise ValueError("Custom provider configuration unavailable.")
        if config is not None and config.base_url != f"{instance['base_url']}/chat/completions":
            raise ValueError("Custom provider endpoint differs from saved configuration.")


async def _validate_chatgpt_plan_grant(request: web.Request, provider: str) -> None:
    if is_chatgpt_plan_provider(provider):
        plan, principal = require_chatgpt_plan(request)
        await asyncio.to_thread(plan.access, principal, provider)


class SessionModelChangedError(RuntimeError):
    """The request model snapshot no longer belongs to the current session state."""


async def _sync_session_runtime_override(
    request: web.Request,
    session_id: str,
    selected_model: dict[str, str] | None,
    *,
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> ModelConfig | None:
    if not isinstance(selected_model, dict):
        return None
    provider = selected_model.get("provider")
    model_id = selected_model.get("model")
    if not isinstance(provider, str) or not isinstance(model_id, str):
        return None
    _require_scoped_provider_access(request, provider)
    store = cast(RuntimeModelStateProtocol, request.app["runtime_model_state"])
    hub = cast(UIHub, request.app["ui_hub"])
    if principal_id is None:
        principal_id = _request_principal_id(request)
    async with _agent_lock_for_request(request, session_id):
        if await hub.get_session_model(session_id) != selected_model:
            raise SessionModelChangedError("Модель сессии изменилась. Повторите запрос.")
        options_state = await hub.get_session_model_and_options(session_id)
        options = options_state[1] if options_state is not None else None
        global_main = await store.get_global_main()
        # The session override is server-owned state written by the
        # selector under the same incarnation/principal checks that
        # gate this sync; it carries the catalog proof the selector
        # validated in its own request. Rebuilding the selected route
        # from an unrelated or absent global default would silently
        # drop that proof (and any manual session limits) and refuse
        # the send as unproven, so the exact-route override is the
        # configured base then. When the global default IS this exact
        # route it stays authoritative for operator fields, and only
        # the verified context proof carries over -- never onto a
        # manual limit, a changed endpoint/headers/key, or another
        # route. No client evidence is accepted here.
        existing_override = await store.get_session_override(session_id)
        existing_exact = existing_override is not None and (
            existing_override.provider,
            existing_override.model,
        ) == (provider, model_id)
        global_exact = global_main is not None and (global_main.provider, global_main.model) == (
            provider,
            model_id,
        )
        if existing_exact and not global_exact:
            main_config = config_for_route_identity(
                provider=provider,
                model=model_id,
                configured=existing_override,
                build_config=_build_model_config,
                options=options,
            )
        else:
            main_config = config_for_route_identity(
                provider=provider,
                model=model_id,
                configured=global_main,
                build_config=_build_model_config,
                options=options,
            )
            if (
                existing_exact
                and existing_override is not None
                and existing_override.context_limit_source == "verified_capability"
                and type(existing_override.context_limit_tokens) is int
                and existing_override.context_limit_tokens > 0
                and main_config.context_limit_source is None
                and main_config.base_url == existing_override.base_url
                and dict(main_config.extra_headers) == dict(existing_override.extra_headers)
                and main_config.api_key == existing_override.api_key
            ):
                main_config = replace(
                    main_config,
                    context_limit_tokens=existing_override.context_limit_tokens,
                    context_limit_source="verified_capability",
                )
        # Commit the override bound to the incarnation that owns
        # the selected model now: a foreign or absent successor
        # (import takes no agent lock) must not receive an
        # override keyed by the shared session id, and the check
        # and the override write are one hub-lock section. The
        # model write itself is a no-op -- equality was just
        # verified -- it is the atomic incarnation gate.
        # A missing principal reads as the legacy principal,
        # exactly like the /v1 first-model persistence: the hub
        # normalizes "" to it, and a foreign successor still
        # captures None and refuses below.
        incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id or "")
        if incarnation is None:
            if expected_incarnation is not None:
                # The caller bound admission to an incarnation that
                # is now foreign/absent: typed missing, no oracle.
                raise KeyError("session not found")
            raise SessionModelChangedError("Модель сессии изменилась. Повторите запрос.")
        if expected_incarnation is not None and incarnation != expected_incarnation:
            # A same-principal successor carrying an identical
            # model copy must not receive the stale override sync.
            raise SessionReplacedError("session replaced by a newer incarnation")
        try:
            committed = await hub.set_session_model(
                session_id,
                provider,
                model_id,
                principal_id=principal_id or "",
                expected_incarnation=incarnation,
                on_commit=lambda: store.set_session_override_now(session_id, main_config),
            )
        except SessionReplacedError as exc:
            if expected_incarnation is not None:
                raise
            raise SessionModelChangedError("Модель сессии изменилась. Повторите запрос.") from exc
        except KeyError:
            if expected_incarnation is not None:
                raise
            raise SessionModelChangedError("Модель сессии изменилась. Повторите запрос.") from None
        if not committed:
            raise SessionModelChangedError("Модель сессии изменилась. Повторите запрос.")
    return main_config


async def _set_model_bound_decision(
    request: web.Request,
    session_id: str,
    decision: dict[str, JSONValue] | None,
    expected_model: ModelConfig | None,
    expected_workflow: Mapping[str, JSONValue] | None = None,
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> web.Response | None:
    """Публикует decision атомарно относительно scoped смены модели."""
    hub = cast(UIHub, request.app["ui_hub"])
    if expected_incarnation is not None and principal_id is None:
        # The incarnation token was captured for one principal;
        # without it the check must not fall back to the legacy
        # principal the hub normalizes "" to -- derive the
        # request principal the ownership check below verifies.
        principal_id = _request_principal_id(request) or ""
    async with _agent_lock_for_request(request, session_id):
        ownership_error = await _ensure_session_owned(request, hub, session_id)
        if ownership_error is not None:
            return ownership_error
        if expected_incarnation is not None:
            # Ownership alone passes a same-principal successor;
            # the workflow-identity CAS below would publish onto
            # an imported copy. Refuse typed before any snapshot
            # read lends the successor's workflow to the answer.
            current = await hub.capture_owned_session_incarnation(session_id, principal_id or "")
            if current is None:
                return _error_response(
                    status=404,
                    message="Session not found.",
                    error_type="invalid_request_error",
                    code="session_not_found",
                )
            if current != expected_incarnation:
                return _error_response(
                    status=409,
                    message="Session was replaced by a newer incarnation.",
                    error_type="invalid_request_error",
                    code="session_replaced",
                )
        if await _resolve_runtime_main_for_session(request, session_id) != expected_model:
            return _error_response(
                status=409,
                message="Модель сессии изменилась. Повторите запрос.",
                error_type="conflict_error",
                code="session_model_changed",
            )
        if expected_workflow is not None:
            workflow = await hub.get_session_workflow(session_id)
            raw_plan = workflow.get("active_plan")
            raw_task = workflow.get("active_task")
            if not workflow_identity_matches(
                expected_workflow,
                workflow.get("mode"),
                raw_plan if isinstance(raw_plan, dict) else None,
                raw_task if isinstance(raw_task, dict) else None,
            ):
                return _error_response(
                    status=409,
                    message="Состояние плана изменилось, повторите действие.",
                    error_type="invalid_request_error",
                    code="plan_state_conflict",
                    details={"workflow": workflow},
                )
        if expected_workflow is not None:
            # Atomic final gate under the hub lock: an execute that
            # commits after the pre-check above still refuses the
            # stale decision publication. The step-status projection
            # runs only after this commit and bound to the same
            # identity, so a refused publication leaves no
            # waiting_approval mark on the execution that replaced
            # the snapshot.
            try:
                published = await hub.set_session_decision_if_workflow_current(
                    session_id,
                    decision,
                    expected_workflow=expected_workflow,
                    principal_id=principal_id,
                    expected_incarnation=expected_incarnation,
                )
            except SessionReplacedError:
                return _error_response(
                    status=409,
                    message="Session was replaced by a newer incarnation.",
                    error_type="invalid_request_error",
                    code="session_replaced",
                )
            except KeyError:
                return _error_response(
                    status=404,
                    message="Session not found.",
                    error_type="invalid_request_error",
                    code="session_not_found",
                )
            if not published:
                return _error_response(
                    status=409,
                    message="Состояние плана изменилось, повторите действие.",
                    error_type="invalid_request_error",
                    code="plan_state_conflict",
                    details={"workflow": await hub.get_session_workflow(session_id)},
                )
            if isinstance(decision, dict) and decision.get("blocking") is True:
                await _set_current_plan_step_status(
                    hub=hub,
                    session_id=session_id,
                    status="waiting_approval",
                    expected_workflow=expected_workflow,
                    principal_id=principal_id,
                    expected_incarnation=expected_incarnation,
                )
        else:
            if isinstance(decision, dict) and decision.get("blocking") is True:
                await _set_current_plan_step_status(
                    hub=hub,
                    session_id=session_id,
                    status="waiting_approval",
                    principal_id=principal_id,
                    expected_incarnation=expected_incarnation,
                )
            try:
                await hub.set_session_decision(
                    session_id,
                    decision,
                    principal_id=principal_id,
                    expected_incarnation=expected_incarnation,
                )
            except SessionReplacedError:
                return _error_response(
                    status=409,
                    message="Session was replaced by a newer incarnation.",
                    error_type="invalid_request_error",
                    code="session_replaced",
                )
            except KeyError:
                return _error_response(
                    status=404,
                    message="Session not found.",
                    error_type="invalid_request_error",
                    code="session_not_found",
                )
    return None


async def _resolve_runtime_main_for_session(
    request: web.Request,
    session_id: str,
) -> ModelConfig | None:
    resolver = cast(RuntimeModelResolverProtocol, request.app["runtime_model_resolver"])
    return await resolver.resolve_main(session_id)


async def _resolve_agent_for_ui_session(
    request: web.Request,
    session_id: str,
) -> tuple[AgentProtocol | None, ModelConfig | None]:
    main_config = await _resolve_runtime_main_for_session(request, session_id)
    if main_config is None:
        return None, None
    _require_scoped_provider_access(request, main_config.provider, main_config)
    provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
    try:
        scope = _agent_scope(request, session_id)
        agent = await _get_scoped_agent(
            provider=provider,
            scope=scope,
            main_config=main_config,
            access=_key_access_for_request(request),
        )
        return agent, main_config
    except RuntimeError as exc:
        if "Не выбрана модель" in str(exc):
            return None, None
        raise
