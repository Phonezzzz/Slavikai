from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
import uuid
from collections.abc import AsyncIterator, Awaitable, Iterator
from dataclasses import asdict, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal, TypeVar, cast

from aiohttp import web

from core.agent_response import AgentResponse, ResponseFailure, ResponseProduced
from core.agent_tools import ChatApprovalUnavailable
from core.approval_policy import ApprovalCategory
from core.auto_preset import AutoRunOutcome, reject_stored_pause
from core.desktop_policy import (
    DesktopApprovalCapacityError,
    DesktopApprovalRule,
    DesktopApprovalScope,
    DesktopPolicyStore,
)
from core.desktop_runtime import DesktopRunAdmission
from core.managed_workspace import ManagedWorkspacePool, WorkspaceAccess
from core.response_preferences import ResponsePreferences
from core.run_outcome import TerminalReason
from core.run_state_stop import RunStopError
from core.skills.index import SkillIndex
from core.task_run_storage import RunAlreadyAdmittedError, RunConflictError, TaskRunStore
from core.user_auth import UserAuthChoice
from llm.chatgpt_plan import ChatGPTPlanError
from llm.diagnostic_deepseek_auto import (
    DiagnosticBinding,
    DiagnosticRefused,
    SyntheticDeepSeekAutoGate,
)
from llm.official_deepseek_auto_http import OfficialDeepSeekAutoGate
from llm.stream_model import Done, Error, StreamEvent, TextDelta
from llm.types import ModelConfig
from server.agent_provider import ScopedAgentProvider
from server.http.common.ask_approval_binding import ask_binding_payload, reject_bound_ask
from server.http.common.auth import (
    _extract_ui_session_id,
    _key_access_for_request,
    _owner_principal_id,
    _request_principal_id,
    _require_owner,
    _require_verified_owner,
)
from server.http.common.auto_rejection_settlement import (
    claimed_approval_rejection_response,
    finish_auto_rejection,
)
from server.http.common.bounded_auto_scope import BoundedAutoScopeProof, capture_bounded_auto_scope
from server.http.common.bounded_deepseek_product import (
    BoundedProductMetadata,
    bounded_execution_config,
    enroll_bounded_run,
    observe_bounded_metadata,
)
from server.http.common.chat_cancellation import (
    ActiveChatGeneration,
    ChatCancellationMismatch,
    ChatCancellationRegistry,
    ChatGenerationAlreadyActive,
)
from server.http.common.chat_payload import (
    _extract_decision_payload,
    _normalize_trace_id,
    _parse_ui_chat_attachments,
    _project_agent_response,
    _ui_messages_to_llm,
)
from server.http.common.idempotency import (
    IdempotencyStore,
    duplicate_idempotency_key_refusal,
    durable_ui_request_key,
    fingerprint_json_payload,
    idempotency_refusal,
    read_idempotency_key_header,
)
from server.http.common.json_body import (
    StrictJsonError,
    json_object_or_error,
    read_json_object,
)
from server.http.common.key_delegation import ProviderKeyDelegationRequired
from server.http.common.plan_quota import (
    PLAN_QUOTA_LOCKED_CODE,
    bounded_typed_error_payload,
    plan_quota_is_locked,
    plan_quota_locked_details,
    plan_quota_locked_response,
    proven_provider_success,
    record_plan_quota_outcome,
)
from server.http.common.responses import error_response, json_response
from server.http.common.run_stop import (
    REASON_NO_BOUND_RUN,
    REASON_NOT_CONFIGURED,
    RunStopCaller,
    RunStopOutcome,
    not_attempted,
)
from server.http.common.runtime_contract import (
    AgentProtocol,
    ApprovalStoreCapacityError,
    RuntimeModelResolverProtocol,
    SessionModelChangedError,
    _require_scoped_provider_access,
    _set_model_bound_decision,
    _validate_chatgpt_plan_grant,
)
from server.http.common.session_end import begin_session_end, pending_session_end
from server.http.common.singleton_headers import AmbiguousHeaderError
from server.http.common.ui_runtime import _decision_with_status
from server.http.handlers.chatgpt_plan import chatgpt_plan_error
from server.http_api import (
    MAX_CONTENT_CHARS,
    MAX_TOTAL_PAYLOAD_CHARS,
    UI_SESSION_HEADER,
    _agent_lock_for_request,
    _agent_scope,
    _apply_agent_runtime_state,
    _build_output_artifacts,
    _build_ui_approval_decision,
    _build_ui_user_auth_decision,
    _decision_is_pending_blocking,
    _decision_workflow_context,
    _extract_files_from_tool_calls,
    _extract_named_files_from_output,
    _load_effective_session_security,
    _model_not_selected_response,
    _normalize_auto_state,
    _normalize_mode_value,
    _normalize_plan_payload,
    _normalize_task_payload,
    _normalize_ui_decision,
    _provider_key_handle,
    _publish_agent_activity,
    _publish_canvas_stream,
    _publish_chat_protocol_event,
    _publish_chat_stream_delta,
    _publish_chat_stream_done,
    _publish_chat_stream_from_text,
    _publish_chat_stream_start,
    _resolve_agent_for_ui_session,
    _resolve_provider_api_key,
    _resolve_ui_session_id_for_principal,
    _selected_model_snapshot,
    _serialize_approval_request,
    _serialize_user_auth_request,
    _session_forbidden_response,
    _session_not_found_response,
    _set_current_plan_step_status,
    _should_render_result_in_canvas,
    _split_chat_stream_chunks,
    _stream_preview_ready_for_chat,
    _sync_session_runtime_override,
    _tool_calls_for_trace_id,
    _utc_now_iso,
    _workspace_root_for_session,
)
from server.metrics import increment_metric
from server.observability import correlation_fields, log_event
from server.preferences_store import PreferencesStore
from server.ui_hub import (
    MAX_MESSAGE_ID_CHARS,
    MessageHistoryConflictError,
    SessionReplacedError,
    UIHub,
)
from server.ui_session_storage import TranscriptMessageErasedError
from shared.auto_models import AutoRunStatus
from shared.desktop_cleanup import DesktopLocalSettlement
from shared.models import JSONValue, LLMMessage
from shared.task_run import ResolvedAutoGoal, RunScope, RunState, TaskRun, TransitionAuthority
from shared.tool_capture import CaptureBinding
from tools.workspace_tools import set_workspace_root as set_runtime_workspace_root
from tools.workspace_tools import workspace_root_context

logger = logging.getLogger("SlavikAI.HttpAPI")

MessageLane = Literal["chat", "workspace"]

_BoundResult = TypeVar("_BoundResult")

_STREAM_EXHAUSTED = object()


class _ChatGenerationCancelled(RuntimeError):
    pass


class _BoundedProductRefusal(RuntimeError):
    """Explicit bounded intent cannot continue; never enter legacy approval."""


class _BoundedSubmissionUnconfirmed(RuntimeError):
    """The protected transcript or separate Run settlement could not be confirmed."""


class _IncarnationRefusal(Exception):
    """Typed refusal: the captured incarnation was replaced.

    Carries the response to return (409 session_replaced for a
    same-principal successor, 404 session_not_found for a foreign
    or absent one). Raised at admission/recheck points before the
    send commits; after the agent effect commits, bound final
    writes are settled locally instead of raising, so a committed
    result is reported without inviting a duplicate send.
    """

    def __init__(self, response: web.Response) -> None:
        super().__init__("session incarnation replaced")
        self.response = response


def _next_stream_item(iterator: Iterator[object]) -> object:
    try:
        return next(iterator)
    except StopIteration:
        return _STREAM_EXHAUSTED


async def _iterate_stream_in_thread(
    iterator: Iterator[object],
    cancellation_token: asyncio.Event,
) -> AsyncIterator[object]:
    try:
        while True:
            worker = asyncio.create_task(asyncio.to_thread(_next_stream_item, iterator))
            try:
                item = await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancellation_token.set()
                while not worker.done():
                    try:
                        await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        continue
                    except Exception:  # noqa: BLE001
                        break
                worker_error = (
                    worker.exception() if worker.done() and not worker.cancelled() else None
                )
                if worker_error is not None:
                    log_event(
                        logger,
                        logging.WARNING,
                        "chat.stream_worker_failed",
                        "Stream worker failed during cancellation",
                        component="ui_chat",
                        state="failed",
                        reason_code="stream_worker_failed",
                        exc=worker_error,
                    )
                raise
            if item is _STREAM_EXHAUSTED:
                return
            if cancellation_token.is_set() and not isinstance(
                item, (ResponseProduced, Done, Error)
            ):
                continue
            yield item
            if cancellation_token.is_set() and isinstance(item, Done):
                return
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            await asyncio.to_thread(close)


async def _drain_auto_progress(
    *,
    hub: UIHub,
    session_id: str,
    agent: object,
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> None:
    drain = getattr(agent, "drain_auto_progress_events", None)
    if not callable(drain):
        return
    drained = drain()
    if isinstance(drained, list):
        for item in drained:
            normalized = _normalize_auto_state(item)
            if normalized is not None:
                try:
                    await hub.publish(
                        session_id,
                        {
                            "type": "auto.progress",
                            "payload": {
                                "session_id": session_id,
                                "auto_state": normalized,
                            },
                        },
                        principal_id=principal_id,
                        expected_incarnation=expected_incarnation,
                    )
                except (SessionReplacedError, KeyError):
                    # The incarnation this progress belongs to was
                    # replaced: publish nothing to the successor.
                    return


async def _drain_live_computer_events(
    *,
    hub: UIHub,
    session_id: str,
    agent: object,
    principal_id: str | None,
    expected_incarnation: str | None,
) -> None:
    """Drain actual Gateway observations while the producer runs."""
    try:
        drain = getattr(agent, "drain_computer_events", None)
        if not callable(drain):
            return
        raw_events = drain()
        if not isinstance(raw_events, list):
            return
        events: list[dict[str, JSONValue]] = [item for item in raw_events if isinstance(item, dict)]
        if not events:
            return
        appended = await hub.append_computer_events(
            session_id,
            events,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
        await hub.publish(
            session_id,
            {
                "type": "computer.activity",
                "payload": {
                    "session_id": session_id,
                    "computer_event_delta": appended,
                },
            },
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
    except (SessionReplacedError, KeyError):
        return
    except Exception:  # noqa: BLE001 - supplementary telemetry cannot change a committed effect
        log_event(
            logger,
            logging.WARNING,
            "chat.computer_activity_publish_failed",
            "Could not publish computer activity; execution result is unchanged",
            component="ui_chat",
            state="failed",
            reason_code="computer_activity_publish_failed",
        )


async def _publish_auto_progress_while(
    *,
    hub: UIHub,
    session_id: str,
    agent: object,
    stop_event: asyncio.Event,
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
    defer_auto_state: bool = False,
) -> None:
    """Публикует auto.progress в hub параллельно с выполнением auto-run."""
    while not stop_event.is_set():
        await _drain_live_computer_events(
            hub=hub,
            session_id=session_id,
            agent=agent,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
        if not defer_auto_state:
            await _drain_auto_progress(
                hub=hub,
                session_id=session_id,
                agent=agent,
                principal_id=principal_id,
                expected_incarnation=expected_incarnation,
            )
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=0.2)
        except TimeoutError:
            continue


def _normalize_message_lane(value: object, *, default: MessageLane = "chat") -> MessageLane:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "workspace":
            return "workspace"
        if normalized == "chat":
            return "chat"
    return default


def _generation_error_kind(code: str) -> str:
    if code == "provider_network_error":
        return "network"
    if code == "provider_timeout":
        return "timeout"
    return "model"


def _typed_error_payload(value: object) -> dict[str, JSONValue] | None:
    """Bounded typed-error block for generation_error, or None.

    Key allowlist, string-length and finite-number bounds live in
    plan_quota.bounded_typed_error_payload (shared with streaming).
    """
    return bounded_typed_error_payload(value)


def _verified_auto_typed_error(
    response: AgentResponse | None,
    provider: str,
    stream_typed: object = None,
) -> dict[str, JSONValue] | None:
    """Auto may publish/lock only its exact bound producer proof.

    The canonical Auto outcome and final response must agree; a stream
    error, generic family alias or stale selected account cannot create
    a quota proof independently.
    """
    if (
        response is None
        or not isinstance(response.runtime_result, AutoRunOutcome)
        or response.failure is None
    ):
        return None
    outcome = response.runtime_result
    proof = outcome.provider_failure
    if (
        proof is None
        or proof.provider != provider
        or outcome.status is not AutoRunStatus.FAILED_INTERNAL
        or outcome.canonical_outcome is None
        or outcome.canonical_outcome.terminal_reason is not TerminalReason.FAILED
        or response.failure.code != outcome.failure_code
        or response.failure.message != outcome.failure_message
        or (proof.code == "quota_exhausted" and proof.status_code != 429)
    ):
        return None
    expected = bounded_typed_error_payload(proof.to_ui_dict())
    if expected is None:
        return None

    def matches(value: object) -> bool:
        bounded = bounded_typed_error_payload(value)
        return (
            bounded is not None
            and bounded.keys() == expected.keys()
            and all(
                type(bounded[key]) is type(item) and bounded[key] == item
                for key, item in expected.items()
            )
        )

    if not matches(response.failure.typed_error) or (
        stream_typed is not None and not matches(stream_typed)
    ):
        return None
    return expected


def _inception_runtime_config_for_lane(config: ModelConfig, lane: MessageLane) -> ModelConfig:
    if config.provider != "inception":
        return config
    # Lane defaults fill only unset fields: an explicit session
    # route option (already applied to the config) wins over the
    # instant/summary hardcode; without one behaviour is unchanged.
    return replace(
        config,
        reasoning_effort=config.reasoning_effort or "instant",
        reasoning_summary=True if config.reasoning_summary is None else config.reasoning_summary,
        reasoning_summary_wait=False,
        diffusing=(lane == "workspace"),
    )


def _request_requires_root_gate(
    *,
    mode: str,
    content: str,
    llm_messages: list[LLMMessage],
    safe_mode: bool,
    skill_index: SkillIndex | None,
) -> bool:
    # E01-T08: root-gate больше не срабатывает. Его единственным триггером
    # был legacy classifier (classify_request): gate решал, пойдёт ли запрос
    # в MWV-исполнение. MWV удалён, а auto preset сам управляет бюджетами и
    # approval'ами; без classifier'а честно отличить chat-like запрос от
    # execution-like нельзя, поэтому гейт не решает ничего. Функция и call
    # site сохранены: gated-путь (202 + chat.run_root decision) остаётся
    # рабочим и покрыт тестами через monkeypatch; fingerprint-проверка при
    # root_context от этого флага не зависит.
    _ = (mode, content, llm_messages, safe_mode, skill_index)
    return False


def _auto_missing_paths(auto_state: dict[str, JSONValue] | None) -> list[str]:
    if not isinstance(auto_state, dict):
        return []
    status_raw = auto_state.get("status")
    error_code_raw = auto_state.get("error_code")
    if status_raw != "failed_worker" or error_code_raw != "missing_file":
        return []
    missing_raw = auto_state.get("missing_paths")
    if not isinstance(missing_raw, list):
        return []
    paths: list[str] = []
    for item in missing_raw:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                paths.append(cleaned)
    return paths


def _auto_missing_target_path_guidance(
    auto_state: dict[str, JSONValue] | None,
) -> str | None:
    if not isinstance(auto_state, dict):
        return None
    status_raw = auto_state.get("status")
    error_code_raw = auto_state.get("error_code")
    if status_raw != "failed_worker" or error_code_raw != "missing_target_path":
        return None
    return (
        "AUTO не может продолжить: для записи нужен явный путь к файлу в workspace. "
        "Укажи конкретный файл (например: `создай docs/raspberry-setup.md` "
        "или `обнови src/main.py`) и запусти ещё раз."
    )


def _build_missing_file_decision(
    *,
    session_id: str,
    missing_paths: list[str],
    root_path: str,
    mode: str,
    active_plan: dict[str, JSONValue] | None,
    active_task: dict[str, JSONValue] | None,
) -> dict[str, JSONValue]:
    now = _utc_now_iso()
    return {
        "id": f"decision-{uuid.uuid4().hex}",
        "kind": "decision",
        "decision_type": "tool_approval",
        "status": "pending",
        "blocking": True,
        "reason": "missing_file",
        "summary": "Auto-run остановлен: не найдены нужные файлы в текущем root.",
        "proposed_action": {
            "error_code": "missing_file",
            "missing_paths": list(missing_paths),
            "root_path": root_path,
        },
        "options": [
            {
                "id": "approve_once",
                "title": "Понял",
                "action": "approve_once",
                "payload": {},
                "risk": "low",
            },
            {
                "id": "reject",
                "title": "Закрыть",
                "action": "reject",
                "payload": {},
                "risk": "low",
            },
        ],
        "default_option_id": "approve_once",
        "context": {
            "session_id": session_id,
            "source_endpoint": "chat.run_missing_file",
            "resume_payload": {
                "missing_paths": list(missing_paths),
                "root_path": root_path,
            },
            **_decision_workflow_context(
                mode=mode,
                active_plan=active_plan,
                active_task=active_task,
            ),
        },
        "created_at": now,
        "updated_at": now,
        "resolved_at": None,
    }


def _normalize_agent_decision(
    decision: dict[str, JSONValue],
    *,
    content: str,
    force_canvas: bool,
    web_search: bool,
    lane: MessageLane,
    attachments: list[dict[str, str]],
    user_message_id: str | None,
    selected_model: dict[str, str],
) -> dict[str, JSONValue]:
    normalized = dict(decision)
    # A model's formatted text is not the authority for a canonical
    # run binding, even when it resembles a trusted tool approval.
    raw_context = normalized.get("context")
    if isinstance(raw_context, dict):
        context = dict(raw_context)
        raw_resume = context.get("resume_payload")
        if isinstance(raw_resume, dict):
            clean_resume = dict(raw_resume)
            clean_resume.pop("canonical_run_id", None)
            context["resume_payload"] = clean_resume
        normalized["context"] = context
    decision_type_raw = normalized.get("decision_type")
    decision_type = decision_type_raw.strip() if isinstance(decision_type_raw, str) else ""
    if decision_type in {"tool_approval", "plan_execute", "memory_save"}:
        return normalized
    normalized["decision_type"] = "agent_decision"

    context_raw = normalized.get("context")
    context = dict(context_raw) if isinstance(context_raw, dict) else {}
    source_endpoint_raw = context.get("source_endpoint")
    if not isinstance(source_endpoint_raw, str) or not source_endpoint_raw.strip():
        context["source_endpoint"] = f"{lane}.agent_decision"

    resume_payload_raw = context.get("resume_payload")
    resume_payload = dict(resume_payload_raw) if isinstance(resume_payload_raw, dict) else {}
    source_request_raw = resume_payload.get("source_request")
    source_request = dict(source_request_raw) if isinstance(source_request_raw, dict) else {}
    source_request["content"] = content
    source_request["force_canvas"] = force_canvas
    source_request["web_search"] = web_search
    source_request["lane"] = lane
    source_request["attachments"] = attachments
    resume_payload["source_request"] = source_request
    resume_payload["user_message_id"] = user_message_id
    resume_payload["selected_model_snapshot"] = {
        "provider": selected_model["provider"],
        "model": selected_model["model"],
    }
    context["resume_payload"] = resume_payload
    normalized["context"] = context
    return normalized


def _publish_ask_run_binding(
    payload: dict[str, JSONValue],
    agent: AgentProtocol,
    store: TaskRunStore,
    admitted_run: TaskRun,
    incarnation: str,
) -> None:
    """Publish only a genuine current live Ask pause, never restart authority."""
    identity = payload.get("continuation_id")
    if not isinstance(identity, str) or payload.get("execution_mode") != "ask":
        return
    try:
        if (
            admitted_run.state == RunState.RUNNING
            and agent.last_approval_request is not None
            and agent.chat_approval_run(identity, expected_incarnation=incarnation) == admitted_run
            and store.get(admitted_run.scope, admitted_run.task_run_id) == admitted_run
        ):
            payload["canonical_run_id"] = admitted_run.task_run_id
            # This field is a correlation ref only, not a durable resume key.
            payload.pop("durable_run_id", None)
    except (ChatApprovalUnavailable, LookupError):
        return


async def _handle_ui_send_impl(
    request: web.Request,
    *,
    payload: dict[str, JSONValue],
    lane: MessageLane,
    bypass_root_gate: bool = False,
    idempotency_enabled: bool = True,
    durable_request_key: str | None = None,
    root_context: tuple[str, dict[str, str], str] | None = None,
    expected_session_id: str | None = None,
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> web.Response:
    header_key: str | None = None
    header_legacy_key: str | None = None
    if idempotency_enabled:
        try:
            header_key, header_legacy_key = read_idempotency_key_header(request)
        except AmbiguousHeaderError:
            status, code, message = duplicate_idempotency_key_refusal()
            return error_response(
                status=status,
                message=message,
                error_type="invalid_request_error",
                code=code,
            )
    session_store = request.app["session_store"]
    hub: UIHub = request.app["ui_hub"]
    idempotency_store: IdempotencyStore = request.app["idempotency_store"]
    cancellation_registry: ChatCancellationRegistry = request.app["chat_cancellation_registry"]

    agent = None
    session_id: str | None = None
    status_opened = False
    error = False
    trace_id: str | None = None
    idempotency_key: str | None = None
    idempotency_fingerprint: str | None = None
    idempotency_active = False
    active_generation: ActiveChatGeneration | None = None
    admitted_run: TaskRun | None = None
    diagnostic_binding: DiagnosticBinding | None = None
    bounded_read = False
    bounded_scope_proof: BoundedAutoScopeProof | None = None
    bounded_metadata: BoundedProductMetadata | None = None
    bounded_dispatched = False
    bounded_context_refused = False
    bounded_final_refused = False
    bounded_pointer_captured = False
    desktop_dispatch_started = False
    regeneration: dict[str, str] | None = None
    regeneration_history: list[dict[str, JSONValue]] | None = None
    regeneration_dispatched = False
    # Incarnation admission binding, captured at resolve below
    # (or threaded in by the decision resume delegate, which
    # captured it at decision ownership): every hub mutation and
    # publication on this path verifies principal+incarnation
    # atomically under the hub lock, and external effects recheck
    # it at admission, so a successor installed in any await
    # window is never sent to, mutated or published on.
    incarnation: str | None = expected_incarnation
    bound_principal_id: str = principal_id or ""
    # Final bound writes after the agent effect commits settle
    # locally: own successor keeps the committed result,
    # foreign/absent answers 404 at the end instead of refusing
    # in a way that invites a duplicate send.
    replaced_foreign = False

    async def _complete_idempotency(payload: dict[str, JSONValue], *, status: int) -> None:
        if (
            not idempotency_active
            or idempotency_key is None
            or idempotency_fingerprint is None
            or session_id is None
        ):
            return
        await idempotency_store.complete(
            endpoint=idempotency_endpoint,
            session_id=session_id,
            key=idempotency_key,
            fingerprint=idempotency_fingerprint,
            status=status,
            payload=payload,
        )

    async def _abort_idempotency() -> None:
        if (
            not idempotency_active
            or idempotency_key is None
            or idempotency_fingerprint is None
            or session_id is None
        ):
            return
        await idempotency_store.abort(
            endpoint=idempotency_endpoint,
            session_id=session_id,
            key=idempotency_key,
            fingerprint=idempotency_fingerprint,
        )

    async def _complete_idempotency_error(
        *,
        status: int,
        message: str,
        error_type: str,
        code: str,
        trace: str | None = None,
        details: dict[str, JSONValue] | None = None,
    ) -> None:
        error_payload: dict[str, JSONValue] = {
            "error": {
                "message": message,
                "type": error_type,
                "code": code,
                "trace_id": trace,
                "details": details or {},
            }
        }
        await _complete_idempotency(error_payload, status=status)

    idempotency_endpoint = f"ui.{lane}.send"

    def _diagnostic_pending() -> bool:
        nonlocal admitted_run
        if diagnostic_binding is None or admitted_run is None:
            return False
        store = cast(TaskRunStore, request.app["task_run_store"])
        status = store.run_provider_budget_status(admitted_run.scope, admitted_run.task_run_id)
        if not status.get("pending_attempts"):
            return False
        current = store.get(admitted_run.scope, admitted_run.task_run_id)
        if current.state is RunState.RUNNING:
            current = store.transition(
                current.scope,
                current.task_run_id,
                expected_version=current.version,
                state=RunState.RECOVERY_REQUIRED,
                authority=TransitionAuthority.RECOVERY,
                reason_code="diagnostic_provider_outcome_unknown",
            )
        admitted_run = current
        return True

    def _settle_bounded_interrupted(*, user_cancelled: bool) -> None:
        nonlocal admitted_run
        if not bounded_read or not bounded_dispatched or admitted_run is None:
            return
        if _diagnostic_pending():
            return
        try:
            store = cast(TaskRunStore, request.app["task_run_store"])
            current_run = store.get(admitted_run.scope, admitted_run.task_run_id)
            if current_run.state is RunState.RUNNING:
                admitted_run = store.transition(
                    current_run.scope,
                    current_run.task_run_id,
                    expected_version=current_run.version,
                    state=RunState.ABORTED
                    if (user_cancelled or bounded_final_refused)
                    else RunState.RECOVERY_REQUIRED,
                    authority=TransitionAuthority.USER
                    if user_cancelled
                    else TransitionAuthority.RECOVERY,
                    reason_code="diagnostic_cancelled"
                    if user_cancelled
                    else (
                        "diagnostic_final_publication_refused"
                        if bounded_final_refused
                        else "diagnostic_context_unavailable"
                    ),
                )
        except (LookupError, RunConflictError, ValueError, RuntimeError, sqlite3.Error):
            # Never synthesize a receipt if the durable disposition is unknown.
            pass

    async def _recheck() -> None:
        """Refuse typed if the captured incarnation was replaced."""
        if incarnation is None or session_id is None:
            return
        current = await hub.capture_owned_session_incarnation(session_id, bound_principal_id)
        if current is None:
            raise _IncarnationRefusal(_session_not_found_response())
        if current != incarnation:
            raise _IncarnationRefusal(_session_replaced_response())

    async def _bound(awaitable: Awaitable[_BoundResult]) -> _BoundResult:
        """Await an incarnation-bound hub mutation, typed refusal."""
        try:
            return await awaitable
        except SessionReplacedError:
            raise _IncarnationRefusal(_session_replaced_response()) from None
        except KeyError:
            raise _IncarnationRefusal(_session_not_found_response()) from None

    async def _bound_committed(awaitable: Awaitable[object]) -> bool:
        """Bound final write after the effect committed.

        A successor refuses the write (nothing of it is mutated or
        published) but not the committed result: own successor is
        reported the result without successor state, foreign or
        absent answers 404 at the end. Returns True when written.
        """
        nonlocal replaced_foreign
        try:
            await awaitable
        except SessionReplacedError:
            return False
        except KeyError:
            replaced_foreign = True
            return False
        return True

    async def _sandwich(awaitable: Awaitable[_BoundResult]) -> _BoundResult:
        """Read sandwich-checked against replacement (no leak)."""
        try:
            await _recheck()
        except _IncarnationRefusal:
            close = getattr(awaitable, "close", None)
            if callable(close):
                close()
            raise
        value = await awaitable
        await _recheck()
        return value

    async def _committed_read(
        awaitable: Awaitable[_BoundResult], fallback: _BoundResult
    ) -> _BoundResult:
        """Post-commit read: successor state never lends itself.

        On replacement the local fallback (snapshots taken on the
        captured incarnation) is used and the own/foreign flag is
        recorded for the final answer shape.
        """
        nonlocal replaced_foreign
        try:
            return await _sandwich(awaitable)
        except _IncarnationRefusal as refusal:
            if refusal.response.status == 404:
                replaced_foreign = True
            return fallback

    async def _committed_model(fallback: dict[str, str]) -> dict[str, str]:
        """Post-commit selected-model read with predecessor fallback."""
        if session_id is None:
            return dict(fallback)
        model_fallback: dict[str, str] | None = dict(fallback)
        current = await _committed_read(hub.get_session_model(session_id), model_fallback)
        return current or dict(fallback)

    async def _activity(phase: str, detail: str | None = None) -> None:
        if session_id is None:
            return
        await _publish_agent_activity(
            hub,
            session_id=session_id,
            phase=phase,
            detail=detail,
            principal_id=bound_principal_id,
            expected_incarnation=incarnation,
        )

    async def _cancel_regeneration_pause() -> None:
        pending = getattr(agent, "last_approval_resume_payload", None)
        identity = pending.get("continuation_id") if isinstance(pending, dict) else None
        if isinstance(identity, str) and agent is not None:
            # This Ask pause was never bound to a durable approval or UI
            # decision. Revoke the local continuation rather than orphan it.
            await asyncio.to_thread(agent.cancel_chat_approval, identity)

    async def _capture_regeneration() -> list[dict[str, JSONValue]]:
        assert regeneration is not None and session_id is not None and incarnation is not None
        return await _bound(
            hub.capture_regeneration_history(
                session_id,
                principal_id=bound_principal_id,
                expected_incarnation=incarnation,
                expected_revision=regeneration["history_revision"],
                assistant_message_id=regeneration["assistant_message_id"],
                parent_user_message_id=regeneration["parent_user_message_id"],
            )
        )

    try:
        if not isinstance(payload, dict):
            return error_response(
                status=400,
                message="JSON должен быть объектом.",
                error_type="invalid_request_error",
                code="invalid_json",
            )

        if "regenerate" in payload:
            raw_target = payload["regenerate"]
            required = {"assistant_message_id", "parent_user_message_id", "history_revision"}
            if (
                lane != "chat"
                or not idempotency_enabled
                or not isinstance(raw_target, dict)
                or set(raw_target) != required
                or any(
                    not isinstance(value, str)
                    or not value
                    or value.strip() != value
                    or len(value) > MAX_MESSAGE_ID_CHARS
                    for value in raw_target.values()
                )
                or not isinstance(raw_target.get("history_revision"), str)
                or len(cast(str, raw_target["history_revision"])) != 32
                or any(
                    char not in "0123456789abcdef"
                    for char in cast(str, raw_target["history_revision"])
                )
                or header_key is None
            ):
                return error_response(
                    status=400,
                    message="Regeneration requires a target, history revision and Idempotency-Key.",
                    error_type="invalid_request_error",
                    code="invalid_regeneration_request",
                )
            regeneration = {key: cast(str, value) for key, value in raw_target.items()}
            # Never resolve/create a session on regeneration. The owning
            # handler had to capture this existing target before reading body.
            if expected_session_id is None or expected_incarnation is None:
                return _session_not_found_response()

        bounded_raw = payload.get("bounded_deepseek_read", False)
        if type(bounded_raw) is not bool:
            return error_response(
                status=400,
                message="bounded_deepseek_read must be boolean.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        bounded_read = bounded_raw
        bounded_identity = None
        if bounded_read:
            bounded_identity, owner_error = _require_verified_owner(request)
            if owner_error is not None:
                return owner_error
            if (
                lane != "chat"
                or header_key is None
                or not idempotency_enabled
                or regeneration is not None
                or bypass_root_gate
                or root_context is not None
                or _extract_ui_session_id(request) is None
            ):
                return error_response(
                    status=409,
                    message="Bounded read-only DeepSeek route unavailable.",
                    error_type="conflict_error",
                    code="diagnostic_route_unavailable",
                )

        content_raw = payload.get("content")
        if not isinstance(content_raw, str):
            return error_response(
                status=400,
                message="content должен быть строкой.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        if len(content_raw) > MAX_CONTENT_CHARS:
            return error_response(
                status=413,
                message="content слишком длинный.",
                error_type="invalid_request_error",
                code="payload_too_large",
            )
        force_canvas_raw = payload.get("force_canvas")
        if force_canvas_raw is None:
            force_canvas = False
        elif isinstance(force_canvas_raw, bool):
            force_canvas = force_canvas_raw
        else:
            return error_response(
                status=400,
                message="force_canvas должен быть boolean.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        if lane == "workspace":
            force_canvas = False
        web_search_raw = payload.get("web_search")
        if web_search_raw is None:
            web_search = False
        elif isinstance(web_search_raw, bool):
            web_search = web_search_raw and lane == "chat"
        else:
            return error_response(
                status=400,
                message="web_search должен быть boolean.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        attachments_raw = payload.get("attachments")
        try:
            attachments, attachments_chars = _parse_ui_chat_attachments(attachments_raw)
        except ValueError as exc:
            return error_response(
                status=400,
                message=str(exc),
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        except OverflowError as exc:
            return error_response(
                status=413,
                message=str(exc),
                error_type="invalid_request_error",
                code="payload_too_large",
            )
        if not content_raw.strip() and not attachments:
            return error_response(
                status=400,
                message="Нужно передать content или attachments.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        if bounded_read and (
            not content_raw.strip()
            or content_raw.strip().startswith("/")
            or attachments
            or force_canvas
            or web_search
        ):
            return error_response(
                status=409,
                message="Bounded read-only DeepSeek route unavailable.",
                error_type="conflict_error",
                code="diagnostic_route_unavailable",
            )
        total_payload_chars = len(content_raw) + attachments_chars
        if total_payload_chars > MAX_TOTAL_PAYLOAD_CHARS:
            return error_response(
                status=413,
                message="Запрос слишком большой.",
                error_type="invalid_request_error",
                code="payload_too_large",
            )

        if regeneration is not None and (
            content_raw.strip().startswith("/") or force_canvas or web_search
        ):
            return error_response(
                status=409,
                message=(
                    "Regeneration supports an ordinary Ask answer, not commands, "
                    "forced canvas or web search."
                ),
                error_type="invalid_request_error",
                code="regeneration_unsupported",
            )

        if expected_incarnation is not None and expected_session_id is not None:
            # Resume delegate: admission was bound by the decision
            # handler at ownership. Resolve must not create or
            # adopt a successor here -- the named session either
            # still is the captured incarnation or refuses typed.
            session_id = expected_session_id
            if not bound_principal_id:
                bound_principal_id = _request_principal_id(request) or ""
            await _recheck()
        else:
            resolved_session_id, session_error = await _resolve_ui_session_id_for_principal(
                request,
                hub,
            )
            if session_error is not None:
                return session_error
            if resolved_session_id is None:
                return _session_forbidden_response()
            session_id = resolved_session_id
            # Capture the owned incarnation resolve just verified,
            # before any further await: import replace/merge-
            # overwrite (which takes no agent lock) can install a
            # successor carrying an identical model/workflow/
            # history copy in every window below, and the context
            # checks alone would pass it.
            bound_principal_id = _request_principal_id(request) or ""
            incarnation = await hub.capture_owned_session_incarnation(
                session_id, bound_principal_id
            )
            if incarnation is None:
                return _session_not_found_response()
        if idempotency_enabled:
            idempotency_key = header_key
        if idempotency_key is not None:
            idempotency_fingerprint = fingerprint_json_payload(
                {
                    "session_id": session_id,
                    "content": content_raw,
                    "force_canvas": force_canvas,
                    "web_search": web_search,
                    "lane": lane,
                    "attachments": attachments,
                    "bypass_root_gate": bypass_root_gate,
                    **({"bounded_deepseek_read": True} if bounded_read else {}),
                    # Cached live receipts are bound to the originally
                    # admitted owner and incarnation for ordinary sends too.
                    "receipt_scope": {
                        "principal_id": bound_principal_id,
                        "incarnation": incarnation,
                    },
                    **(
                        {
                            "regenerate": regeneration,
                            "regeneration_scope": {
                                "principal_id": bound_principal_id,
                                "incarnation": incarnation,
                            },
                        }
                        if regeneration is not None
                        else {}
                    ),
                }
            )
            # Both ordinary sends and regeneration atomically claim the same
            # live idempotency key namespace. Some legacy modes do not admit a
            # durable TaskRun, so splitting the cache permits reuse of their
            # live key and even a race before either request reaches the Run
            # store. The additional fingerprint scope (not storage key) fences
            # regeneration receipts against a successor incarnation/principal.
            await _recheck()
            idempotency_state, replay = await idempotency_store.begin(
                endpoint=idempotency_endpoint,
                session_id=session_id,
                key=idempotency_key,
                fingerprint=idempotency_fingerprint,
            )
            try:
                # A successor installed around the begin receives
                # no replay of the predecessor result and no
                # in-progress/conflict signal for it; a just-created
                # entry is aborted so the refusal records nothing.
                await _recheck()
            except _IncarnationRefusal:
                if idempotency_state == "execute":
                    await idempotency_store.abort(
                        endpoint=idempotency_endpoint,
                        session_id=session_id,
                        key=idempotency_key,
                        fingerprint=idempotency_fingerprint,
                    )
                raise
            if idempotency_state == "replay" and replay is not None:
                # The stored payload is the old request's result, not a
                # current snapshot: its artifact list predates finals
                # delivered (and retention trims) since, and the client
                # replaces its list with whatever this response carries.
                # Refresh the list (and a display pointing into it) from
                # the current hub projection so a replay can neither
                # erase a newer artifact nor resurrect a trimmed one
                # (DOT P2 on #377). The stored result itself - messages,
                # decision, trace - is replayed unchanged.
                replay_payload = dict(replay.payload)
                if regeneration is not None and replay_payload.get("regeneration") is not None:
                    assert incarnation is not None
                    snapshot = await _bound(
                        hub.get_session(
                            session_id,
                            principal_id=bound_principal_id,
                            expected_incarnation=incarnation,
                        )
                    )
                    if snapshot is None:
                        return _session_not_found_response()
                    # The immutable receipt describes the earlier commit;
                    # all mutable presentation comes from one current cut.
                    for field in (
                        "messages",
                        "history_revision",
                        "workspace_messages",
                        "output",
                        "files",
                        "artifacts",
                        "decision",
                        "selected_model",
                        "mode",
                        "active_plan",
                        "active_task",
                        "auto_state",
                        "run_stop",
                        "plan_cancel",
                        "active_generation",
                        "generation_snapshot_seq",
                        "generation_snapshot_epoch",
                        "computer_events",
                    ):
                        replay_payload[field] = snapshot.get(field)
                    replay_payload["trace_id"] = None
                    replay_payload["approval_request"] = None
                    replay_payload["mwv_report"] = None
                if (
                    regeneration is None
                    and "artifacts" in replay_payload
                    and replay_payload.get("lane")
                    in (
                        None,
                        "chat",
                    )
                ):
                    current_artifacts = await _sandwich(hub.get_session_artifacts(session_id)) or []
                    replay_payload["artifacts"] = current_artifacts
                    display = replay_payload.get("display")
                    if isinstance(display, dict):
                        display_artifact_id = display.get("artifact_id")
                        if isinstance(display_artifact_id, str) and display_artifact_id not in {
                            item.get("id") for item in current_artifacts
                        }:
                            replay_payload["display"] = {
                                **display,
                                "target": "chat",
                                "artifact_id": None,
                            }
                if regeneration is None and incarnation is not None:
                    # An ordinary receipt is historical, not authority to
                    # re-display explicitly erased messages. Do not refresh
                    # the original attempt or retry it under a new ID.
                    replay_ids = {
                        value
                        for field in ("messages", "workspace_messages")
                        if isinstance(items := replay_payload.get(field), list)
                        for item in items
                        if isinstance(item, dict)
                        for key in ("message_id", "parent_user_message_id")
                        if isinstance(value := item.get(key), str) and value
                    }
                    await _bound(
                        hub.assert_replay_not_erased(
                            session_id,
                            replay_ids,
                            principal_id=bound_principal_id,
                            expected_incarnation=incarnation,
                        )
                    )
                response = json_response(replay_payload, status=replay.status)
                response.headers[UI_SESSION_HEADER] = session_id
                return response
            refusal = idempotency_refusal(idempotency_state)
            if refusal is not None:
                status, code, message = refusal
                return error_response(
                    status=status,
                    message=message,
                    error_type="invalid_request_error",
                    code=code,
                )
            idempotency_active = True
        # A run admitted before exact key identity carries the legacy
        # (truncated) identity of a long key; checked against the
        # durable store before admission below. A caller-supplied
        # durable key (decision resume) already is the stored identity
        # and needs no legacy lookup.
        legacy_durable_request_key: str | None = None
        if durable_request_key is None and idempotency_enabled:
            legacy_key = header_legacy_key
            if legacy_key is not None:
                legacy_durable_request_key = durable_ui_request_key(
                    idempotency_endpoint, session_id, legacy_key
                )
        durable_request_key = durable_request_key or durable_ui_request_key(
            idempotency_endpoint, session_id, idempotency_key or uuid.uuid4().hex
        )
        if bounded_read or regeneration is not None:
            existing_store: TaskRunStore = request.app["task_run_store"]
            existing_scope = RunScope(bound_principal_id, session_id)
            if existing_store.find_by_request(existing_scope, durable_request_key) is not None:
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message=(
                        "This send identity was already admitted; inspect history and Run, "
                        "do not replay."
                    ),
                    error_type="conflict_error",
                    code="task_run_continuation_unavailable",
                )
        if regeneration is not None:
            regeneration_history = await _capture_regeneration()
            original_user = regeneration_history[-2]
            if (
                original_user.get("content") != content_raw
                or original_user.get("attachments", []) != attachments
            ):
                raise MessageHistoryConflictError("Original user message does not match")
            current_workflow = await _sandwich(hub.get_session_workflow(session_id))
            existing_decision = _normalize_ui_decision(
                await _sandwich(hub.get_session_decision(session_id)), session_id=session_id
            )
            if _normalize_mode_value(
                current_workflow.get("mode"), default="ask"
            ) != "ask" or _decision_is_pending_blocking(existing_decision):
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message="Regeneration needs Ask mode without a pending decision.",
                    error_type="conflict_error",
                    code="regeneration_unsupported",
                )

        command = content_raw.strip().split()[0].lower() if content_raw.strip() else ""
        if command in {"/end-session", "/end_session"} and attachments:
            await _abort_idempotency()
            return error_response(
                status=400,
                message=(
                    "Отправьте /end-session без вложений. Вложения можно обсудить до завершения."
                ),
                error_type="invalid_request_error",
                code="end_session_attachments_not_supported",
            )
        if command in {"/end-session", "/end_session"}:
            await _recheck()
            try:
                result = await begin_session_end(
                    request,
                    session_id,
                    content_raw.strip(),
                    principal_id=bound_principal_id,
                    expected_incarnation=incarnation,
                )
            except SessionReplacedError:
                raise _IncarnationRefusal(_session_replaced_response()) from None
            except KeyError:
                raise _IncarnationRefusal(_session_not_found_response()) from None
            if "error" in result:
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message="Сначала завершите активное выполнение или текущий выбор.",
                    error_type="invalid_request_error",
                    code=str(result["error"]),
                )
            response_payload: dict[str, JSONValue] = {
                "session_id": session_id,
                "decision": result["decision"],
                "messages": await _sandwich(hub.get_messages(session_id, lane="chat")),
                "output": await _sandwich(hub.get_session_output(session_id)),
                "lane": "chat",
            }
            await _complete_idempotency(response_payload, status=200)
            response = json_response(response_payload)
            response.headers[UI_SESSION_HEADER] = session_id
            return response
        if pending_session_end(await _sandwich(hub.get_session_decision(session_id))):
            await _abort_idempotency()
            return error_response(
                status=409,
                message="Сначала ответьте на вопрос о завершении сессии.",
                error_type="invalid_request_error",
                code="decision_pending",
            )
        selected_model_metadata = await _sandwich(hub.get_session_model(session_id))
        # Select the trusted diagnostic path before borrowing or constructing
        # an Agent: the generic resolver materializes its ordinary credential.
        # The diagnostic uses only its dedicated deferred credential loader.
        diagnostic_app = request.app
        candidate = diagnostic_app.get("diagnostic_deepseek_auto_gate")
        diagnostic_gate: SyntheticDeepSeekAutoGate | None = None
        diagnostic_scope = RunScope(bound_principal_id, session_id)
        if (
            not bounded_read
            and type(candidate) in (SyntheticDeepSeekAutoGate, OfficialDeepSeekAutoGate)
            and candidate.scope == diagnostic_scope
            and _normalize_mode_value(
                (await _sandwich(hub.get_session_workflow(session_id))).get("mode"), default="ask"
            )
            == "auto"
        ):
            diagnostic_gate = candidate
            owner_error = _require_owner(request)
            if owner_error is not None:
                await _abort_idempotency()
                return owner_error
            root = await _sandwich(_workspace_root_for_session(hub, session_id))
            if (
                lane != "chat"
                or attachments
                or web_search
                or regeneration is not None
                or not content_raw.strip()
                or content_raw.strip().startswith("/")
                or incarnation is None
                or root is None
                or not diagnostic_gate.preflight()
                or selected_model_metadata
                != {
                    "provider": diagnostic_gate.config.provider,
                    "model": diagnostic_gate.config.model,
                }
                or not diagnostic_gate.eligible(
                    diagnostic_scope, incarnation, diagnostic_gate.config, Path(root).resolve()
                )
            ):
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message="Diagnostic route unavailable.",
                    error_type="conflict_error",
                    code="diagnostic_route_unavailable",
                )
        if bounded_read and (
            selected_model_metadata != {"provider": "deepseek", "model": "deepseek-flash"}
            or _normalize_mode_value(
                (await _sandwich(hub.get_session_workflow(session_id))).get("mode"), default="ask"
            )
            != "auto"
            or hub.connected_project_pin_now(bound_principal_id, session_id) is not None
            or _decision_is_pending_blocking(
                _normalize_ui_decision(
                    await _sandwich(hub.get_session_decision(session_id)), session_id=session_id
                )
            )
        ):
            await _abort_idempotency()
            return error_response(
                status=409,
                message="Bounded read-only DeepSeek route unavailable.",
                error_type="conflict_error",
                code="diagnostic_route_unavailable",
            )
        bounded_config: ModelConfig | None = None
        chat_stream_id = uuid.uuid4().hex

        async def _claim_generation() -> ActiveChatGeneration:
            assert incarnation is not None
            return await _bound(
                hub.run_if_incarnation_current(
                    session_id,
                    bound_principal_id,
                    incarnation,
                    lambda: cancellation_registry.start_now(
                        session_id=session_id, stream_id=chat_stream_id
                    ),
                )
            )

        try:
            await _sync_session_runtime_override(
                request,
                session_id,
                selected_model_metadata,
                principal_id=bound_principal_id,
                expected_incarnation=incarnation,
            )
            await _recheck()
            if bounded_read:
                selected_main_config = await cast(
                    RuntimeModelResolverProtocol, request.app["runtime_model_resolver"]
                ).resolve_main(session_id)
                bounded_config = bounded_execution_config(selected_main_config)
                _require_scoped_provider_access(request, bounded_config.provider, bounded_config)
                root = await _sandwich(_workspace_root_for_session(hub, session_id))
                if root is None:
                    raise DiagnosticRefused("diagnostic_route_unavailable")
                # Bind STOP before constructing the ephemeral instance. No
                # metadata or credential is read until postappend scope proof.
                active_generation = await _claim_generation()
                if active_generation.token.is_set():
                    raise DiagnosticRefused("diagnostic_route_unavailable")
                provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
                agent = await provider.get_credentialless_for_current_task(
                    _agent_scope(request, session_id), bounded_config, root=Path(root)
                )
            elif diagnostic_gate is None:
                agent, selected_main_config = await _resolve_agent_for_ui_session(
                    request, session_id
                )
                await _recheck()
                if selected_main_config is not None:
                    await _validate_chatgpt_plan_grant(request, selected_main_config.provider)
            else:
                selected_main_config = await cast(
                    RuntimeModelResolverProtocol, request.app["runtime_model_resolver"]
                ).resolve_main(session_id)
                if (
                    selected_main_config is None
                    or selected_main_config != diagnostic_gate.config
                    or diagnostic_app.get("diagnostic_deepseek_auto_gate") is not diagnostic_gate
                    or not diagnostic_gate.preflight()
                ):
                    raise DiagnosticRefused("diagnostic_route_unavailable")
                _require_scoped_provider_access(
                    request, selected_main_config.provider, selected_main_config
                )
                scoped_provider = cast(
                    ScopedAgentProvider[AgentProtocol], request.app["agent_provider"]
                )
                scoped_owner = _agent_scope(request, session_id)
                scoped_provider.assert_scope_allowed(scoped_owner)
                # The ordinary factory eagerly resolves credentials too.
                # A diagnostic must borrow an existing trusted Agent, never
                # instantiate the generic factory to recover a missing one.
                agent = await scoped_provider.get_existing_for_current_task(scoped_owner)
                if agent is None:
                    raise DiagnosticRefused("diagnostic_agent_unavailable")
            await _recheck()
        except _IncarnationRefusal:
            raise
        except SessionReplacedError:
            raise _IncarnationRefusal(_session_replaced_response()) from None
        except KeyError:
            raise _IncarnationRefusal(_session_not_found_response()) from None
        except ChatGenerationAlreadyActive:
            await _abort_idempotency()
            return error_response(
                status=409,
                message="Generation already active.",
                error_type="conflict_error",
                code="chat_generation_in_progress",
            )
        except SessionModelChangedError as exc:
            await _abort_idempotency()
            return error_response(
                status=409,
                message=str(exc),
                error_type="conflict_error",
                code="session_model_changed",
            )
        except ProviderKeyDelegationRequired as exc:
            await _abort_idempotency()
            return error_response(
                status=403,
                message=str(exc),
                error_type="invalid_request_error",
                code=ProviderKeyDelegationRequired.code,
                details={"provider": exc.provider, "purpose": exc.purpose},
            )
        except PermissionError:
            await _abort_idempotency()
            return error_response(
                status=403,
                message="Owner access required for this provider.",
                error_type="invalid_request_error",
                code="owner_required",
            )
        except ChatGPTPlanError as exc:
            await _abort_idempotency()
            return chatgpt_plan_error(exc)
        except DiagnosticRefused:
            await _abort_idempotency()
            return error_response(
                status=409,
                message="Diagnostic route unavailable.",
                error_type="conflict_error",
                code="diagnostic_route_unavailable",
            )
        except Exception as exc:  # noqa: BLE001
            await _abort_idempotency()
            if bounded_read:
                return error_response(
                    status=409,
                    message="Bounded read-only DeepSeek route unavailable.",
                    error_type="conflict_error",
                    code="diagnostic_route_unavailable",
                )
            return error_response(
                status=400,
                message=f"Не удалось применить модель сессии: {exc}",
                error_type="configuration_error",
                code="model_config_invalid",
            )
        if agent is None or selected_main_config is None:
            await _abort_idempotency()
            return _model_not_selected_response()
        agent_lock = _agent_lock_for_request(request, session_id)
        selected_model = _selected_model_snapshot(selected_main_config)
        if await plan_quota_is_locked(hub, bound_principal_id, selected_model["provider"]):
            await _abort_idempotency()
            return plan_quota_locked_response(selected_model["provider"])
        workflow = await _sandwich(hub.get_session_workflow(session_id))
        mode = _normalize_mode_value(workflow.get("mode"), default="ask")
        if regeneration is not None and mode != "ask":
            await _abort_idempotency()
            return error_response(
                status=409,
                message="Regeneration requires Ask mode.",
                error_type="conflict_error",
                code="regeneration_unsupported",
            )
        if root_context is not None and (mode, selected_model) != root_context[:2]:
            return error_response(
                status=409,
                message="Контекст root approval изменился.",
                error_type="invalid_request_error",
                code="task_run_context_changed",
            )
        active_plan = _normalize_plan_payload(workflow.get("active_plan"))
        active_task = _normalize_task_payload(workflow.get("active_task"))
        auto_state = _normalize_auto_state(workflow.get("auto_state"))
        session_root = await _sandwich(_workspace_root_for_session(hub, session_id))
        session_messages = await _sandwich(hub.get_messages(session_id, lane=lane))
        chat_messages_payload = await _sandwich(hub.get_messages(session_id, lane="chat"))
        workspace_messages_payload = await _sandwich(hub.get_messages(session_id, lane="workspace"))
        preflight_messages = _ui_messages_to_llm(session_messages)

        requires_root_gate = _request_requires_root_gate(
            mode=mode,
            content=content_raw,
            llm_messages=preflight_messages,
            safe_mode=bool(getattr(agent, "tools_enabled", {}).get("safe_mode", False)),
            skill_index=getattr(agent, "skill_index", None),
        )
        gate_fingerprint = None
        if requires_root_gate or root_context is not None:
            gate_security = await _sandwich(
                _load_effective_session_security(hub=hub, session_id=session_id)
            )
            gate_categories = await session_store.get_categories(_agent_scope(request, session_id))
            await _recheck()
            gate_fingerprint = fingerprint_json_payload(
                {
                    "tools": gate_security[0],
                    "policy": gate_security[1],
                    "approved_categories": sorted(gate_categories),
                }
            )
            if root_context is not None and root_context[2] != gate_fingerprint:
                return error_response(
                    status=409,
                    message="Security root approval изменилась.",
                    error_type="invalid_request_error",
                    code="task_run_context_changed",
                )
        if (diagnostic_gate is not None or bounded_read) and requires_root_gate:
            # This one-run read-only diagnostic has no root-decision
            # continuation path. Preserve the existing authorization gate,
            # without publishing a decision that could resume as legacy.
            await _abort_idempotency()
            return error_response(
                status=409,
                message="Diagnostic route requires an existing approved scope.",
                error_type="conflict_error",
                code="diagnostic_route_unavailable",
            )
        if regeneration is not None and requires_root_gate:
            await _abort_idempotency()
            return error_response(
                status=409,
                message="Regeneration cannot start a root approval.",
                error_type="conflict_error",
                code="regeneration_unsupported",
            )
        if requires_root_gate and not bypass_root_gate:
            existing_decision = _normalize_ui_decision(
                await _sandwich(hub.get_session_decision(session_id)),
                session_id=session_id,
            )
            if _decision_is_pending_blocking(existing_decision):
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message="Pending decision already exists for this session.",
                    error_type="invalid_request_error",
                    code="decision_pending",
                )
            root_gate_approval_request: dict[str, JSONValue] = {
                "category": "EXEC_ARBITRARY",
                "required_categories": ["EXEC_ARBITRARY"],
                "tool": "chat_run_root",
                "prompt": {
                    "what": "Подтвердить запуск из выбранного Workspace Root",
                    "why": "Для auto-запусков root подтверждается на каждый запуск.",
                    "risk": "Запуск может изменить файлы и/или выполнить команды в проекте.",
                    "changes": [str(session_root)],
                },
                "details": {
                    "root_path": str(session_root),
                    "mode": mode,
                },
            }
            root_gate_decision = _build_ui_approval_decision(
                approval_request=root_gate_approval_request,
                session_id=session_id,
                source_endpoint=f"{lane}.run_root",
                resume_payload={
                    "root_path": str(session_root),
                    "mode": mode,
                    "durable_request_key": durable_request_key,
                    "security_fingerprint": gate_fingerprint,
                    "source_request": {
                        "content": content_raw,
                        "force_canvas": force_canvas,
                        "web_search": web_search,
                        "lane": lane,
                        "attachments": attachments,
                    },
                    "user_message_id": None,
                    "selected_model_snapshot": dict(selected_model),
                },
                workflow_context=_decision_workflow_context(
                    mode=mode,
                    active_plan=active_plan,
                    active_task=active_task,
                ),
            )
            options_raw = root_gate_decision.get("options")
            if isinstance(options_raw, list):
                root_gate_decision["options"] = [
                    item
                    for item in options_raw
                    if isinstance(item, dict) and item.get("action") in {"approve_once", "reject"}
                ]
                root_gate_decision["default_option_id"] = "approve_once"
            await _recheck()
            decision_error = await _set_model_bound_decision(
                request,
                session_id,
                root_gate_decision,
                selected_main_config,
                principal_id=bound_principal_id,
                expected_incarnation=incarnation,
            )
            if decision_error is not None:
                await _abort_idempotency()
                return decision_error
            # Decision committed on the captured incarnation: a
            # successor now refuses only the response reads, which
            # fall back to predecessor snapshots (own) or 404
            # (foreign/absent) without lending successor state.
            await _activity("approval.required", f"{lane}.run_root")
            output_payload = await _committed_read(
                hub.get_session_output(session_id),
                {"content": None, "updated_at": None},
            )
            files_payload = await _committed_read(hub.get_session_files(session_id), [])
            artifacts_payload = (
                await _committed_read(hub.get_session_artifacts(session_id), [])
                if lane == "chat"
                else []
            )
            current_model = await _committed_model(selected_model)
            current_workflow = await _committed_read(hub.get_session_workflow(session_id), workflow)
            if replaced_foreign:
                await _complete_idempotency_error(
                    status=404,
                    message="Session not found.",
                    error_type="invalid_request_error",
                    code="session_not_found",
                )
                return _session_not_found_response()
            response_payload_root_gate: dict[str, JSONValue] = {
                "session_id": session_id,
                "lane": lane,
                "messages": chat_messages_payload,
                "workspace_messages": workspace_messages_payload,
                "output": output_payload,
                "files": files_payload or [],
                "artifacts": artifacts_payload or [],
                "display": {
                    "target": "chat",
                    "artifact_id": None,
                    "forced": force_canvas,
                },
                "decision": _normalize_ui_decision(root_gate_decision, session_id=session_id),
                "selected_model": current_model,
                "trace_id": None,
                "approval_request": None,
                "mwv_report": None,
                "mode": _normalize_mode_value(current_workflow.get("mode"), default="ask"),
                "active_plan": _normalize_plan_payload(current_workflow.get("active_plan")),
                "active_task": _normalize_task_payload(current_workflow.get("active_task")),
                "auto_state": _normalize_auto_state(current_workflow.get("auto_state")),
                "run_stop": current_workflow.get("run_stop"),
                "plan_cancel": current_workflow.get("plan_cancel"),
                "active_generation": current_workflow.get("active_generation"),
                "generation_snapshot_seq": current_workflow.get("generation_snapshot_seq"),
                "generation_snapshot_epoch": current_workflow.get("generation_snapshot_epoch"),
            }
            await _complete_idempotency(response_payload_root_gate, status=202)
            response = json_response(response_payload_root_gate, status=202)
            response.headers[UI_SESSION_HEADER] = session_id
            return response

        try:
            if active_generation is None:
                active_generation = await _claim_generation()
        except ChatGenerationAlreadyActive:
            await _abort_idempotency()
            return error_response(
                status=409,
                message="Для этой сессии уже выполняется генерация.",
                error_type="invalid_request_error",
                code="chat_generation_in_progress",
            )

        # #362 review P1: the run writes its desktop identity into THIS
        # generation's binding the moment it mints the id, so a cancel
        # never has to read the Agent's mutable field.
        attach_run_sink = getattr(agent, "attach_generation_run_sink", None)
        if callable(attach_run_sink) and not bounded_read:
            attach_run_sink(active_generation.run_binding)

        # A new generation supersedes the previous run's host-stop
        # settlement: the unconfirmed-stop warning must not outlive the
        # run it described. The claim also bars a late settlement of
        # the previous generation (its cancel may still be waiting on
        # the bridge) from being recorded as this generation's fact.
        # Publishes nothing when the fact is already absent.
        await _bound(
            hub.claim_run_stop_generation(
                session_id,
                active_generation.stream_id,
                principal_id=bound_principal_id,
                expected_incarnation=incarnation,
            )
        )

        await _bound(
            hub.set_session_status(
                session_id,
                "busy",
                principal_id=bound_principal_id,
                expected_incarnation=incarnation,
            )
        )
        status_opened = True
        await _activity("request.received", lane)

        approval_scope = _agent_scope(request, session_id)
        approved_categories = await session_store.get_categories(approval_scope)
        desktop_rules = await session_store.get_desktop_rules(approval_scope)
        await _recheck()
        user_message = hub.create_message(
            role="user",
            content=content_raw.strip(),
            lane=lane,
            attachments=attachments,
        )

        execution_model_config = (
            bounded_config
            if bounded_config is not None
            else _inception_runtime_config_for_lane(selected_main_config, lane)
        )
        if web_search:
            execution_model_config = replace(execution_model_config, web_search_enabled=True)
        key_access = _key_access_for_request(request)
        execution_api_key = (
            _resolve_provider_api_key(
                execution_model_config.provider,
                access=key_access,
                purpose="chat",
                embedded_api_key=execution_model_config.api_key,
            )
            if diagnostic_gate is None and not bounded_read
            else None
        )
        execution_security = await _sandwich(
            _load_effective_session_security(hub=hub, session_id=session_id)
        )
        if bounded_read and (
            mode != "auto"
            or approved_categories
            or desktop_rules
            or execution_security[0].get("safe_mode") is not True
            or execution_security[1].get("profile") != "sandbox"
            or active_plan is not None
            or active_task is not None
            or (
                callable(memory_request := getattr(agent, "is_explicit_memory_request", None))
                and memory_request(content_raw.strip())
            )
            or active_generation.token.is_set()
        ):
            await _abort_idempotency()
            return error_response(
                status=409,
                message="Bounded read-only DeepSeek route unavailable.",
                error_type="conflict_error",
                code="diagnostic_route_unavailable",
            )

        accepted_history: list[dict[str, JSONValue]] = []

        async def admission_context_current() -> bool:
            # Incarnation first: an identical successor copy passes
            # every context comparison below, so replacement is a
            # typed refusal, not a context change.
            await _recheck()
            current_workflow = await hub.get_session_workflow(session_id)
            if regeneration is not None:
                await _capture_regeneration()
                existing_decision = _normalize_ui_decision(
                    await _sandwich(hub.get_session_decision(session_id)), session_id=session_id
                )
                if _decision_is_pending_blocking(existing_decision):
                    return False
            bounded_current = (
                (
                    not active_generation.token.is_set()
                    and (bounded_scope_proof is None or await bounded_scope_proof.is_current())
                    and (
                        bounded_metadata is None
                        or (
                            bounded_metadata.observed.binding.current()
                            and datetime.now(UTC) < bounded_metadata.observed.expires_at
                        )
                    )
                )
                if bounded_read
                else False
            )
            current = (
                not pending_session_end(await hub.get_session_decision(session_id))
                and _normalize_mode_value(current_workflow.get("mode"), default="ask") == mode
                and await hub.get_session_model(session_id) == selected_model_metadata
                and await _workspace_root_for_session(hub, session_id) == session_root
                and await session_store.get_categories(approval_scope) == approved_categories
                and await request.app["runtime_model_resolver"].resolve_main(session_id)
                == selected_main_config
                and (
                    bounded_current
                    if bounded_read
                    else _resolve_provider_api_key(
                        selected_model["provider"],
                        access=key_access,
                        purpose="chat",
                        embedded_api_key=execution_model_config.api_key,
                    )
                    == execution_api_key
                    if diagnostic_gate is None
                    else diagnostic_app.get("diagnostic_deepseek_auto_gate") is diagnostic_gate
                    and (
                        diagnostic_binding.live()
                        if diagnostic_binding is not None
                        else diagnostic_gate.preflight()
                    )
                )
                and await _load_effective_session_security(hub=hub, session_id=session_id)
                == execution_security
            )
            await _recheck()
            return current

        run_store: TaskRunStore = request.app["task_run_store"]
        run_scope = RunScope(approval_scope.principal_id, session_id)
        if diagnostic_gate is not None:
            memory_request = getattr(agent, "is_explicit_memory_request", None)
            if (
                mode != "auto"
                or diagnostic_app.get("diagnostic_deepseek_auto_gate") is not diagnostic_gate
                or lane != "chat"
                or attachments
                or web_search
                or regeneration is not None
                or not content_raw.strip()
                or content_raw.strip().startswith("/")
                or (callable(memory_request) and memory_request(content_raw.strip()))
                or session_root is None
                or incarnation is None
                or not diagnostic_gate.preflight()
                or not diagnostic_gate.eligible(
                    run_scope, incarnation, execution_model_config, Path(session_root).resolve()
                )
            ):
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message="Diagnostic route unavailable.",
                    error_type="conflict_error",
                    code="diagnostic_route_unavailable",
                )
            owner_error = _require_owner(request)
            if owner_error is not None:
                await _abort_idempotency()
                return owner_error
        async with agent_lock:
            await _recheck()
            if root_context is not None and root_context[2] != fingerprint_json_payload(
                {
                    "tools": execution_security[0],
                    "policy": execution_security[1],
                    "approved_categories": sorted(approved_categories),
                }
            ):
                return error_response(
                    status=409,
                    message="Security root approval изменилась.",
                    error_type="invalid_request_error",
                    code="task_run_context_changed",
                )
            command_lane = content_raw.strip().startswith("/")
            memory_request = getattr(agent, "is_explicit_memory_request", None)
            canonical_desktop = (
                mode == "desktop"
                and not command_lane
                and not (callable(memory_request) and memory_request(content_raw.strip()))
            )
            if canonical_desktop:
                owner_error = _require_owner(request)
                if owner_error is not None:
                    return owner_error
                if (
                    lane != "chat"
                    or incarnation is None
                    or hub.connected_project_pin_now(bound_principal_id, session_id) is not None
                ):
                    return error_response(
                        status=409,
                        message="Local Desktop admission unavailable.",
                        error_type="invalid_request_error",
                        code="task_run_continuation_unavailable",
                    )
            if (
                mode in {"ask", "auto"} or canonical_desktop
            ) and not await admission_context_current():
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message="Контекст запроса изменился до admission.",
                    error_type="invalid_request_error",
                    code="task_run_context_changed",
                )
            if legacy_durable_request_key is not None and (
                run_store.find_by_request(run_scope, legacy_durable_request_key) is not None
            ):
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message="Idempotency-Key уже связан с принятым run.",
                    error_type="invalid_request_error",
                    code="idempotency_key_reused",
                )
            if (mode not in {"ask", "auto"} or command_lane) and idempotency_key is not None:
                if run_store.find_by_request(run_scope, durable_request_key) is not None:
                    await _abort_idempotency()
                    return error_response(
                        status=409,
                        message="Idempotency-Key уже связан с принятым run.",
                        error_type="invalid_request_error",
                        code="idempotency_key_reused",
                    )
            if (mode in {"ask", "auto"} or canonical_desktop) and not command_lane:
                if regeneration is not None:
                    accepted_history = await _capture_regeneration()
                    if getattr(agent, "last_approval_resume_payload", None) is not None:
                        await _abort_idempotency()
                        return error_response(
                            status=409,
                            message="Regeneration cannot supersede a pending continuation.",
                            error_type="conflict_error",
                            code="regeneration_unsupported",
                        )
                else:
                    accepted_history = await _sandwich(hub.get_messages(session_id, lane=lane))
                request_binding: dict[str, JSONValue] = {
                    "content": content_raw,
                    "attachments": attachments,
                    "force_canvas": force_canvas,
                    "web_search": web_search,
                    "mode": mode,
                    "model": selected_model,
                    "execution_config": asdict(execution_model_config),
                    "approved_categories": sorted(approved_categories),
                    "effective_tools": execution_security[0],
                    "effective_policy": execution_security[1],
                    "credential_hash": (
                        None
                        if bounded_read
                        else diagnostic_gate.authorization.credential_binding_digest
                        if type(diagnostic_gate) is OfficialDeepSeekAutoGate
                        else hashlib.sha256((execution_api_key or "").encode()).hexdigest()
                    ),
                    "workspace_root": str(session_root),
                    "endpoint": idempotency_endpoint,
                    **({"regenerate": regeneration} if regeneration is not None else {}),
                    **({"bounded_deepseek_read": True} if bounded_read else {}),
                }
                # Run admission is an external durable effect keyed
                # by principal+session: recheck immediately before
                # it, and again before the RUNNING claim, so a
                # successor copy never inherits a stale admitted run.
                await _recheck()
                try:
                    admitted_run = run_store.admit(
                        run_scope,
                        request_key=durable_request_key,
                        goal=content_raw
                        if content_raw.strip()
                        else json.dumps(attachments, ensure_ascii=False),
                        mode=mode,
                        request_fingerprint=fingerprint_json_payload(request_binding),
                        require_new=True,
                    )
                except RunAlreadyAdmittedError:
                    await _abort_idempotency()
                    return error_response(
                        status=409,
                        message="Повторный dispatch требует сохранённого execution context.",
                        error_type="invalid_request_error",
                        code="task_run_continuation_unavailable",
                    )
                except RunConflictError:
                    await _abort_idempotency()
                    return error_response(
                        status=409,
                        message="Idempotency-Key уже связан с другим принятым запросом.",
                        error_type="invalid_request_error",
                        code="idempotency_key_reused",
                    )
                if admitted_run.state != RunState.ADMITTED:
                    await _abort_idempotency()
                    return error_response(
                        status=409,
                        message="Сохранённый run нельзя автоматически выполнить повторно.",
                        error_type="invalid_request_error",
                        code="task_run_continuation_unavailable",
                    )
                await _recheck()
                try:
                    if diagnostic_gate is not None:
                        if (
                            active_generation.token.is_set()
                            or request.app.get("diagnostic_deepseek_auto_gate")
                            is not diagnostic_gate
                        ):
                            raise DiagnosticRefused("diagnostic_cancelled")
                        assert session_root is not None and incarnation is not None
                        diagnostic_binding = diagnostic_gate.enroll(
                            run_store,
                            admitted_run,
                            incarnation,
                            execution_model_config,
                            Path(session_root).resolve(),
                            current=lambda: diagnostic_app.get("diagnostic_deepseek_auto_gate")
                            is diagnostic_gate,
                        )
                    if canonical_desktop:
                        assert incarnation is not None
                        if active_generation.token.is_set():
                            raise RunConflictError("Desktop admission cancelled")
                        admitted_run = run_store.claim_desktop_run(
                            admitted_run, session_incarnation=incarnation
                        )
                        active_generation.run_binding.bind_desktop(
                            DesktopRunAdmission(run_store, admitted_run, incarnation)
                        )
                    elif not bounded_read:
                        admitted_run = run_store.transition(
                            run_scope,
                            admitted_run.task_run_id,
                            expected_version=admitted_run.version,
                            state=RunState.RUNNING,
                            authority=TransitionAuthority.RUNTIME,
                            reason_code="execution_claimed",
                        )
                except (RunConflictError, DiagnosticRefused, RunStopError):
                    await _abort_idempotency()
                    return error_response(
                        status=409,
                        message="Run уже передан другому execution owner.",
                        error_type="invalid_request_error",
                        code="task_run_continuation_unavailable",
                    )
            pending_payload = getattr(agent, "last_approval_resume_payload", None)
            if isinstance(pending_payload, dict):
                pending_identity = pending_payload.get("continuation_id")
                if isinstance(pending_identity, str):
                    await _recheck()
                    await asyncio.to_thread(agent.cancel_chat_approval, pending_identity)
                    if pending_payload.get("execution_mode") == "auto":
                        auto_state = _normalize_auto_state(getattr(agent, "last_auto_state", None))
                        if auto_state is not None:
                            await _bound(
                                hub.set_session_workflow(
                                    session_id,
                                    auto_state=auto_state,
                                    principal_id=bound_principal_id,
                                    expected_incarnation=incarnation,
                                )
                            )
                        await _drain_auto_progress(
                            hub=hub,
                            session_id=session_id,
                            agent=agent,
                            principal_id=bound_principal_id,
                            expected_incarnation=incarnation,
                        )
                    await _recheck()
                    await session_store.remove_desktop_rules(
                        approval_scope,
                        {rule.rule_id for rule in desktop_rules if rule.source == "once"},
                    )
                    desktop_rules = [rule for rule in desktop_rules if rule.source != "once"]
                    await _bound(
                        hub.set_session_decision(
                            session_id,
                            None,
                            principal_id=bound_principal_id,
                            expected_incarnation=incarnation,
                        )
                    )
            if regeneration is not None:
                # No append and no delete: use the original prompt/attachments
                # as the last model input, not the answer being regenerated.
                original_history = await _capture_regeneration()
                user_message = original_history[-2]
                dispatch_history = original_history[:-1]
            elif admitted_run is not None:
                try:
                    dispatch_history = await _bound(
                        hub.append_message_with_history(
                            session_id,
                            user_message,
                            lane=lane,
                            expected_history=accepted_history,
                            principal_id=bound_principal_id,
                            expected_incarnation=incarnation,
                        )
                    )
                except MessageHistoryConflictError:
                    await _abort_idempotency()
                    return error_response(
                        status=409,
                        message="История принятого запроса изменилась до dispatch.",
                        error_type="invalid_request_error",
                        code="task_run_context_changed",
                    )
            else:
                await _bound(
                    hub.append_message(
                        session_id,
                        user_message,
                        lane=lane,
                        principal_id=bound_principal_id,
                        expected_incarnation=incarnation,
                    )
                )
                dispatch_history = await _sandwich(hub.get_messages(session_id, lane=lane))
        user_message_id_raw = user_message.get("message_id")
        user_message_id = (
            user_message_id_raw
            if isinstance(user_message_id_raw, str) and user_message_id_raw
            else None
        )

        llm_messages = _ui_messages_to_llm(dispatch_history)
        await _activity("context.prepared", lane)

        mwv_report: dict[str, JSONValue] | None = None
        approval_request: dict[str, JSONValue] | None = None
        ui_decision: dict[str, JSONValue] | None = None
        latest_auto_state: dict[str, JSONValue] | None = auto_state
        auto_progress_states: list[dict[str, JSONValue]] = []
        generation_error: dict[str, JSONValue] | None = None
        auto_stream_proof_conflict = False
        live_stream_sent = False
        generation_cancelled = False
        bounded_assistant_message = None
        set_runtime_workspace_root(session_root)
        async with agent_lock:
            await _recheck()
            if admitted_run is not None and (
                not await admission_context_current()
                or await _sandwich(hub.get_messages(session_id, lane=lane))
                != (accepted_history if regeneration is not None else dispatch_history)
            ):
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message="Контекст принятого запроса изменился до dispatch.",
                    error_type="invalid_request_error",
                    code="task_run_context_changed",
                )
            previous_trace_id = _normalize_trace_id(
                getattr(agent, "last_chat_interaction_id", None)
            )
            await _recheck()
            try:
                agent.reconfigure_models(
                    execution_model_config,
                    main_api_key=None,
                    persist=False,
                    # Supplying an explicit no-credential handle prevents
                    # the legacy Brain env fallback or eager key fingerprint.
                    # Only DiagnosticDeepSeekBrain may load the bound key,
                    # after a durable pending reservation.
                    main_api_key_provider=(
                        _provider_key_handle(
                            execution_model_config.provider,
                            access=key_access,
                            purpose="chat",
                            embedded_api_key=execution_model_config.api_key,
                        )
                        if diagnostic_gate is None and not bounded_read
                        else lambda: None
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                error_payload: dict[str, JSONValue] = {
                    "error": {
                        "message": f"Не удалось применить модель сессии: {exc}",
                        "type": "configuration_error",
                        "code": "model_config_invalid",
                        "trace_id": None,
                        "details": {},
                    }
                }
                await _complete_idempotency(error_payload, status=400)
                return error_response(
                    status=400,
                    message=f"Не удалось применить модель сессии: {exc}",
                    error_type="configuration_error",
                    code="model_config_invalid",
                )
            # Durable-admitted modes fence the snapshots above via
            # admission_context_current. Without admission (plan/
            # act/desktop/command lane) nothing fences them: a
            # security/workflow/root change serialized through the
            # agent lock while this send was preparing must win
            # over the stale snapshot, so reload bound-fresh under
            # the lock -- the pre-binding behaviour loaded these
            # inside _apply_agent_runtime_state at this point.
            apply_security = execution_security
            apply_root = session_root
            apply_workflow = workflow
            if admitted_run is None:
                apply_security = await _sandwich(
                    _load_effective_session_security(hub=hub, session_id=session_id)
                )
                apply_root = await _sandwich(_workspace_root_for_session(hub, session_id))
                apply_workflow = await _sandwich(hub.get_session_workflow(session_id))
            try:
                await _apply_agent_runtime_state(
                    agent=agent,
                    hub=hub,
                    session_id=session_id,
                    security_snapshot=apply_security,
                    workspace_root_snapshot=apply_root,
                    workflow_snapshot=apply_workflow,
                )
                await _recheck()
                agent.set_session_context(session_id, approved_categories)
                set_desktop_policy_context = getattr(agent, "set_desktop_policy_context", None)
                clear_desktop_policy_context = getattr(agent, "clear_desktop_policy_context", None)
                if mode == "desktop":
                    if not callable(set_desktop_policy_context):
                        raise RuntimeError("Desktop policy context is unavailable")
                    principal_id = _request_principal_id(request)
                    if principal_id is None:
                        raise RuntimeError("Request principal is unavailable")
                    set_desktop_policy_context(desktop_rules, principal_id)
                elif callable(clear_desktop_policy_context):
                    clear_desktop_policy_context()
            except _IncarnationRefusal:
                raise
            except Exception:  # noqa: BLE001
                log_event(
                    logger,
                    logging.WARNING,
                    "session.context_failed",
                    "Failed to set session context for ui",
                    component="ui_chat",
                    state="failed",
                    reason_code="session_context_failed",
                    exc_info=True,
                    **correlation_fields(session_id=session_id),
                )
                if mode == "desktop" or admitted_run is not None:
                    set_runtime_workspace_root(None)
                    error_payload = {
                        "error": {
                            "message": "Принятый runtime context не удалось применить.",
                            "type": "configuration_error",
                            "code": "desktop_policy_context_failed"
                            if mode == "desktop"
                            else "runtime_context_apply_failed",
                            "trace_id": None,
                            "details": {},
                        }
                    }
                    await _complete_idempotency(error_payload, status=500)
                    return error_response(
                        status=500,
                        message="Принятый runtime context не удалось применить.",
                        error_type="configuration_error",
                        code="desktop_policy_context_failed"
                        if mode == "desktop"
                        else "runtime_context_apply_failed",
                    )
            # Source capture reads durable history and may yield to a model,
            # security, workspace or session change. Keep it before the
            # existing full final admission validation, never after it.
            auto_goal_reference = None
            if (
                mode == "auto"
                and lane == "chat"
                and admitted_run is not None
                and incarnation is not None
                and regeneration is None
                and not attachments
            ):
                auto_goal_reference = await _bound(
                    hub.capture_auto_goal_reference(
                        session_id,
                        bound_principal_id,
                        incarnation,
                        user_message,
                        (admitted_run.task_run_id, admitted_run.attempt_id),
                        stream_id=active_generation.stream_id,
                    )
                )
            if bounded_read:
                bounded_pointer_captured = auto_goal_reference is not None
                try:
                    workspace_pool = request.app.get("managed_workspace_pool")
                    workspace_access = getattr(agent, "bounded_diagnostic_workspace_access", None)
                    if (
                        admitted_run is None
                        or auto_goal_reference is None
                        or incarnation is None
                        or bounded_identity is None
                        or selected_main_config is None
                        or session_root is None
                        or type(workspace_pool) is not ManagedWorkspacePool
                        or type(workspace_access) is not WorkspaceAccess
                        or active_generation.token.is_set()
                    ):
                        raise DiagnosticRefused("diagnostic_authorization_unavailable")
                    bounded_scope_proof = await capture_bounded_auto_scope(
                        hub=hub,
                        registry=cancellation_registry,
                        identity=bounded_identity,
                        owner_principal=lambda: _owner_principal_id(request.app["auth_config"]),
                        scope=run_scope,
                        incarnation=incarnation,
                        generation=active_generation,
                        runtime_state=request.app["runtime_model_state"],
                        expected_config=selected_main_config,
                        approval_store=session_store,
                        workspace_pool=workspace_pool,
                        workspace_access=workspace_access,
                        load_effective_security=lambda: _load_effective_session_security(
                            hub=hub, session_id=session_id
                        ),
                        expected_security=execution_security,
                    )
                    if bounded_scope_proof is None:
                        raise DiagnosticRefused("diagnostic_authorization_unavailable")
                    bounded_metadata = await observe_bounded_metadata(bounded_scope_proof)
                    if (
                        not await bounded_scope_proof.is_current()
                        or active_generation.token.is_set()
                    ):
                        raise DiagnosticRefused("diagnostic_authorization_unavailable")
                    diagnostic_binding = await enroll_bounded_run(
                        proof=bounded_scope_proof,
                        metadata=bounded_metadata,
                        store=run_store,
                        run=admitted_run,
                        incarnation=incarnation,
                        config=execution_model_config,
                        root=Path(session_root),
                    )
                    if (
                        not await bounded_scope_proof.is_current()
                        or active_generation.token.is_set()
                    ):
                        raise DiagnosticRefused("diagnostic_authorization_unavailable")
                    admitted_run = run_store.transition(
                        run_scope,
                        admitted_run.task_run_id,
                        expected_version=admitted_run.version,
                        state=RunState.RUNNING,
                        authority=TransitionAuthority.RUNTIME,
                        reason_code="execution_claimed",
                    )
                except DiagnosticRefused:
                    raise _BoundedProductRefusal from None
            await _activity("agent.respond.start", lane)
            if admitted_run is not None and (
                not await admission_context_current()
                or await _sandwich(hub.get_messages(session_id, lane=lane))
                != (accepted_history if regeneration is not None else dispatch_history)
            ):
                if auto_goal_reference is not None and incarnation is not None:
                    await hub.clear_auto_current_pointer(
                        session_id,
                        bound_principal_id,
                        incarnation,
                        (admitted_run.task_run_id, admitted_run.attempt_id),
                        active_generation.stream_id,
                    )
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message="Контекст принятого запроса изменился перед вызовом Agent.",
                    error_type="invalid_request_error",
                    code="task_run_context_changed",
                )
            principal = _request_principal_id(request)
            if principal is None:
                raise RuntimeError("Request principal is unavailable")
            preferences = (
                cast(PreferencesStore, request.app["preferences_store"]).get(principal).value
            )
            agent.response_preferences = ResponsePreferences(
                tone=preferences.tone, instructions=preferences.system_prompt
            )
            # Final admission recheck before the agent effect: a
            # successor installed in any window above never has
            # the agent run for it by this stale send. From the
            # respond call on, the effect is committed on the
            # captured incarnation.
            await _recheck()
            if regeneration is not None:
                await _capture_regeneration()
                if active_generation.token.is_set():
                    raise _ChatGenerationCancelled
                regeneration_dispatched = True
            if diagnostic_binding is not None and (
                (
                    not bounded_read
                    and request.app.get("diagnostic_deepseek_auto_gate") is not diagnostic_gate
                )
                or auto_goal_reference is None
            ):
                await _abort_idempotency()
                return error_response(
                    status=409,
                    message="Diagnostic binding unavailable.",
                    error_type="conflict_error",
                    code="diagnostic_route_unavailable",
                )
            response_raw: str
            agent_response: AgentResponse | None = None
            auto_capture_args = (
                {
                    "auto_capture": CaptureBinding(
                        run_store, admitted_run, auto_goal_reference, diagnostic_binding
                    )
                }
                if mode == "auto" and admitted_run is not None
                else {}
            )
            desktop_admission_args = (
                {"desktop_admission": active_generation.run_binding.desktop_admission}
                if canonical_desktop
                else {}
            )
            respond_stream_method = getattr(agent, "respond_stream", None)
            if bounded_read and not callable(respond_stream_method):
                raise _BoundedProductRefusal
            if callable(respond_stream_method):
                stream_text = ""
                pending_chat_chunks: list[str] = []
                chat_stream_mode: Literal["pending", "chat"] = "pending"
                chat_content_stream_open = False
                stream_finished = asyncio.Event()
                auto_progress_task = asyncio.create_task(
                    _publish_auto_progress_while(
                        hub=hub,
                        session_id=session_id,
                        agent=agent,
                        stop_event=stream_finished,
                        principal_id=bound_principal_id,
                        expected_incarnation=incarnation,
                        # Persisting auto.progress rewrites the transcript CAS.
                        # Keep actual computer events live, but defer own Auto
                        # state until the bounded result is committed.
                        defer_auto_state=bounded_read,
                    )
                )
                try:
                    stream_error_message: str | None = None
                    stream_error_code: str | None = None
                    stream_typed_error: dict[str, JSONValue] | None = None
                    stream_done_received = False
                    desktop_dispatch_started = canonical_desktop
                    bounded_dispatched = bounded_read
                    stream_iterator = iter(
                        respond_stream_method(
                            llm_messages,
                            cancellation_token=active_generation.token,
                            **auto_capture_args,
                            **desktop_admission_args,
                        )
                    )
                    async for stream_item in _iterate_stream_in_thread(
                        stream_iterator,
                        active_generation.token,
                    ):
                        if bounded_read and (
                            bounded_scope_proof is None
                            or not await bounded_scope_proof.is_current()
                        ):
                            bounded_context_refused = (
                                not active_generation.token.is_set() or bounded_context_refused
                            )
                            active_generation.token.set()
                            generation_cancelled = True
                            continue
                        if regeneration is not None and stream_done_received:
                            raise RuntimeError("Regeneration stream emitted an event after Done")
                        if isinstance(stream_item, ResponseProduced):
                            if not isinstance(stream_item.response, AgentResponse):
                                raise TypeError("ResponseProduced requires AgentResponse")
                            if agent_response is not None:
                                raise RuntimeError("duplicate ResponseProduced event")
                            agent_response = stream_item.response
                            continue
                        if isinstance(stream_item, Done):
                            if stream_item.finish_reason == "cancelled":
                                generation_cancelled = True
                                active_generation.token.set()
                                continue
                            if regeneration is not None and (
                                stream_item.finish_reason not in {None, "stop"}
                                or agent_response is None
                            ):
                                raise RuntimeError(
                                    "Regeneration stream lacks a confirmed terminal result"
                                )
                            stream_done_received = True
                            continue
                        if isinstance(stream_item, Error):
                            stream_error_message = stream_item.message
                            stream_error_code = stream_item.code
                            stream_typed_error = _typed_error_payload(stream_item.typed_error)
                            if mode == "auto":
                                stream_typed_error = _verified_auto_typed_error(
                                    agent_response,
                                    selected_model["provider"],
                                    stream_item.typed_error,
                                )
                                if (
                                    stream_item.typed_error is not None
                                    and stream_typed_error is None
                                ):
                                    auto_stream_proof_conflict = True
                                stream_item = replace(stream_item, typed_error=stream_typed_error)
                        elif active_generation.token.is_set():
                            continue
                        if regeneration is not None or bounded_read:
                            continue
                        if isinstance(stream_item, StreamEvent) and not isinstance(
                            stream_item,
                            TextDelta,
                        ):
                            if not chat_content_stream_open:
                                chat_stream_mode = "chat"
                                await _publish_chat_stream_start(
                                    hub,
                                    session_id=session_id,
                                    stream_id=chat_stream_id,
                                    lane=lane,
                                    principal_id=bound_principal_id,
                                    expected_incarnation=incarnation,
                                )
                                chat_content_stream_open = True
                            await _publish_chat_protocol_event(
                                hub,
                                session_id=session_id,
                                stream_id=chat_stream_id,
                                event=stream_item,
                                lane=lane,
                                principal_id=bound_principal_id,
                                expected_incarnation=incarnation,
                            )
                            live_stream_sent = True
                            continue
                        if not isinstance(stream_item, TextDelta):
                            raise TypeError(
                                "respond_stream must yield StreamEvent instances, "
                                f"got {type(stream_item).__name__}"
                            )
                        delta = stream_item.text
                        delta_mode = stream_item.mode
                        if not delta:
                            continue
                        if delta_mode == "replace":
                            stream_text = delta
                        else:
                            stream_text = f"{stream_text}{delta}"
                        if chat_stream_mode == "chat":
                            if delta_mode == "replace":
                                await _publish_chat_stream_delta(
                                    hub,
                                    session_id=session_id,
                                    stream_id=chat_stream_id,
                                    delta=delta,
                                    mode="replace",
                                    lane=lane,
                                    principal_id=bound_principal_id,
                                    expected_incarnation=incarnation,
                                )
                                live_stream_sent = True
                            else:
                                for chunk in _split_chat_stream_chunks(delta):
                                    await _publish_chat_stream_delta(
                                        hub,
                                        session_id=session_id,
                                        stream_id=chat_stream_id,
                                        delta=chunk,
                                        mode="append",
                                        lane=lane,
                                        principal_id=bound_principal_id,
                                        expected_incarnation=incarnation,
                                    )
                                    live_stream_sent = True
                                    await asyncio.sleep(0.005)
                            continue
                        if lane == "workspace" and delta_mode == "replace":
                            chat_stream_mode = "chat"
                            await _publish_chat_stream_start(
                                hub,
                                session_id=session_id,
                                stream_id=chat_stream_id,
                                lane=lane,
                                principal_id=bound_principal_id,
                                expected_incarnation=incarnation,
                            )
                            chat_content_stream_open = True
                            await _publish_chat_stream_delta(
                                hub,
                                session_id=session_id,
                                stream_id=chat_stream_id,
                                delta=delta,
                                mode="replace",
                                lane=lane,
                                principal_id=bound_principal_id,
                                expected_incarnation=incarnation,
                            )
                            live_stream_sent = True
                            continue
                        if delta_mode == "replace":
                            pending_chat_chunks = [delta]
                            pending_preview = delta
                        else:
                            pending_chat_chunks.append(delta)
                            pending_preview = "".join(pending_chat_chunks)
                        if not _stream_preview_ready_for_chat(pending_preview):
                            continue
                        chat_stream_mode = "chat"
                        await _publish_chat_stream_start(
                            hub,
                            session_id=session_id,
                            stream_id=chat_stream_id,
                            lane=lane,
                            principal_id=bound_principal_id,
                            expected_incarnation=incarnation,
                        )
                        chat_content_stream_open = True
                        if delta_mode == "replace":
                            await _publish_chat_stream_delta(
                                hub,
                                session_id=session_id,
                                stream_id=chat_stream_id,
                                delta=pending_preview,
                                mode="replace",
                                lane=lane,
                                principal_id=bound_principal_id,
                                expected_incarnation=incarnation,
                            )
                            live_stream_sent = True
                        else:
                            for chunk in _split_chat_stream_chunks(pending_preview):
                                await _publish_chat_stream_delta(
                                    hub,
                                    session_id=session_id,
                                    stream_id=chat_stream_id,
                                    delta=chunk,
                                    mode="append",
                                    lane=lane,
                                    principal_id=bound_principal_id,
                                    expected_incarnation=incarnation,
                                )
                                live_stream_sent = True
                                await asyncio.sleep(0.005)
                        pending_chat_chunks = []
                    if (
                        active_generation.token.is_set()
                        and not stream_done_received
                        and stream_error_message is None
                    ):
                        generation_cancelled = True
                    if generation_cancelled:
                        raise _ChatGenerationCancelled
                    if stream_error_message is not None:
                        resolved_error_code = stream_error_code or "provider_model_error"
                        generation_error = {
                            "code": resolved_error_code,
                            "kind": _generation_error_kind(resolved_error_code),
                            "message": stream_error_message,
                        }
                        if stream_typed_error is not None:
                            generation_error["typed_error"] = stream_typed_error
                    if not stream_done_received:
                        raise RuntimeError("respond_stream ended without Done event")
                    pending_preview = "".join(pending_chat_chunks).strip()
                    if pending_preview and not chat_content_stream_open:
                        chat_stream_mode = "chat"
                        await _publish_chat_stream_start(
                            hub,
                            session_id=session_id,
                            stream_id=chat_stream_id,
                            lane=lane,
                            principal_id=bound_principal_id,
                            expected_incarnation=incarnation,
                        )
                        chat_content_stream_open = True
                        for chunk in _split_chat_stream_chunks(pending_preview):
                            await _publish_chat_stream_delta(
                                hub,
                                session_id=session_id,
                                stream_id=chat_stream_id,
                                delta=chunk,
                                mode="append",
                                lane=lane,
                                principal_id=bound_principal_id,
                                expected_incarnation=incarnation,
                            )
                            live_stream_sent = True
                            await asyncio.sleep(0.005)
                        pending_chat_chunks = []
                    if chat_content_stream_open:
                        await _publish_chat_stream_done(
                            hub,
                            session_id=session_id,
                            stream_id=chat_stream_id,
                            lane=lane,
                            principal_id=bound_principal_id,
                            expected_incarnation=incarnation,
                        )
                        chat_content_stream_open = False
                    if agent_response is not None:
                        response_raw = agent_response.text
                    elif stream_error_message is not None:
                        response_raw = f"[Ошибка ответа: {stream_error_message}]"
                    else:
                        raise RuntimeError("respond_stream ended without ResponseProduced event")
                except _ChatGenerationCancelled:
                    pending_chat_chunks = []
                    if chat_content_stream_open:
                        await _publish_chat_stream_done(
                            hub,
                            session_id=session_id,
                            stream_id=chat_stream_id,
                            lane=lane,
                            principal_id=bound_principal_id,
                            expected_incarnation=incarnation,
                        )
                        chat_content_stream_open = False
                    raise
                except Exception as exc:  # noqa: BLE001
                    log_event(
                        logger,
                        logging.WARNING,
                        "chat.live_stream_failed",
                        "Live stream failed",
                        component="ui_chat",
                        state="failed",
                        reason_code="live_stream_failed",
                        exc_info=True,
                        **correlation_fields(session_id=session_id),
                    )
                    stream_error = Error(message=str(exc), code="stream_contract_error")
                    generation_error = {
                        "code": stream_error.code,
                        "kind": "model",
                        "message": stream_error.message,
                    }
                    if not bounded_read:
                        if not chat_content_stream_open:
                            await _publish_chat_stream_start(
                                hub,
                                session_id=session_id,
                                stream_id=chat_stream_id,
                                lane=lane,
                                principal_id=bound_principal_id,
                                expected_incarnation=incarnation,
                            )
                            chat_content_stream_open = True
                        await _publish_chat_protocol_event(
                            hub,
                            session_id=session_id,
                            stream_id=chat_stream_id,
                            event=stream_error,
                            lane=lane,
                            principal_id=bound_principal_id,
                            expected_incarnation=incarnation,
                        )
                        live_stream_sent = True
                        if chat_content_stream_open:
                            await _publish_chat_stream_done(
                                hub,
                                session_id=session_id,
                                stream_id=chat_stream_id,
                                lane=lane,
                                principal_id=bound_principal_id,
                                expected_incarnation=incarnation,
                            )
                            chat_content_stream_open = False
                    response_raw = f"[Ошибка ответа: {exc}]"
                    agent_response = AgentResponse(
                        response_raw,
                        runtime_result=(
                            agent_response.runtime_result if agent_response is not None else None
                        ),
                        failure=ResponseFailure(stream_error.code, stream_error.message),
                    )
                finally:
                    stream_finished.set()
                    await asyncio.gather(auto_progress_task, return_exceptions=True)
                    await _drain_live_computer_events(
                        hub=hub,
                        session_id=session_id,
                        agent=agent,
                        principal_id=bound_principal_id,
                        expected_incarnation=incarnation,
                    )
            else:
                if canonical_desktop:
                    desktop_dispatch_started = True
                    agent_response = agent.respond(
                        llm_messages,
                        desktop_admission=active_generation.run_binding.desktop_admission,
                    )
                elif mode == "auto" and admitted_run is not None:
                    agent_response = agent.respond(
                        llm_messages,
                        auto_capture=CaptureBinding(
                            run_store, admitted_run, auto_goal_reference, diagnostic_binding
                        ),
                    )
                else:
                    agent_response = agent.respond(llm_messages)
                response_raw = agent_response.text
                if agent_response.failure is not None and generation_error is None:
                    generation_error = {
                        "code": agent_response.failure.code,
                        "kind": _generation_error_kind(agent_response.failure.code),
                        "message": agent_response.failure.message,
                    }
                    typed_payload = _typed_error_payload(agent_response.failure.typed_error)
                    if typed_payload is not None:
                        generation_error["typed_error"] = typed_payload
            if (
                isinstance(generation_error, dict)
                and "typed_error" not in generation_error
                and agent_response is not None
                and agent_response.failure is not None
            ):
                failure_typed = _typed_error_payload(agent_response.failure.typed_error)
                if failure_typed is not None:
                    generation_error["typed_error"] = failure_typed
            if mode == "auto" and agent_response is not None:
                if generation_error is None and agent_response.failure is not None:
                    generation_error = {
                        "code": agent_response.failure.code,
                        "kind": _generation_error_kind(agent_response.failure.code),
                        "message": agent_response.failure.message,
                    }
                if isinstance(generation_error, dict):
                    auto_typed = _verified_auto_typed_error(
                        agent_response,
                        selected_model["provider"],
                        generation_error.get("typed_error"),
                    )
                    generation_error.pop("typed_error", None)
                    if auto_typed is not None and not auto_stream_proof_conflict:
                        generation_error["typed_error"] = auto_typed
            # A producer-proven quota_exhausted on a ChatGPT-plan
            # route pauses that plan provider for this principal:
            # picker, set-model and every generation preflight refuse
            # it until the user clears the lock after checking
            # ChatGPT Usage, or a proven success on the same
            # principal+provider clears it. Bare 429 (rate_limited),
            # usage_unavailable (provider_unavailable),
            # outcome_unknown, a fallback provider's quota proof,
            # local answers and cancellations never set or clear it,
            # and no other provider is switched to implicitly.
            typed_block = (
                generation_error.get("typed_error") if isinstance(generation_error, dict) else None
            )
            await record_plan_quota_outcome(
                hub,
                bound_principal_id,
                selected_model["provider"],
                typed_error=(
                    None if mode == "auto" and active_generation.token.is_set() else typed_block
                ),
                proven_success=(
                    generation_error is None
                    and agent_response is not None
                    and proven_provider_success(
                        agent_response, cancelled=active_generation.token.is_set()
                    )
                ),
            )
            if (
                not bounded_read
                and admitted_run is not None
                and regeneration is None
                and getattr(agent, "last_approval_source_endpoint", None) == "chat.tool_continue"
            ):
                pending_payload = agent.last_approval_resume_payload
                if isinstance(pending_payload, dict):
                    identity = pending_payload.get("continuation_id")
                    if isinstance(identity, str):
                        agent.bind_chat_approval_run(
                            identity,
                            admitted_run,
                            approved_categories=approved_categories,
                            session_incarnation=incarnation if mode in {"ask", "desktop"} else None,
                            security_fingerprint=fingerprint_json_payload(
                                {"tools": execution_security[0], "policy": execution_security[1]}
                            ),
                        )
                        if canonical_desktop:
                            assert incarnation is not None
                            run_store.bind_desktop_decision(
                                admitted_run,
                                session_incarnation=incarnation,
                                identity=identity,
                                expected_previous=None,
                                expected_version=0,
                            )
            submitted_report = None
            if _diagnostic_pending():
                message = "Diagnostic provider outcome unconfirmed; do not replay."
                await _complete_idempotency_error(
                    status=409,
                    message=message,
                    error_type="conflict_error",
                    code="diagnostic_outcome_unknown",
                )
                return error_response(
                    status=409,
                    message=message,
                    error_type="conflict_error",
                    code="diagnostic_outcome_unknown",
                )
            if not bounded_read and admitted_run is not None and agent_response is not None:
                if agent_response.runtime_result is not None and (
                    not canonical_desktop
                    or (
                        incarnation is not None
                        and run_store.desktop_local_settlement(
                            admitted_run, session_incarnation=incarnation
                        ).state
                        == "confirmed"
                    )
                ):
                    submitted_report = agent_response.producer_report()
                    admitted_run = run_store.submit_result(
                        run_scope,
                        admitted_run.task_run_id,
                        expected_version=admitted_run.version,
                        report=submitted_report,
                        reason_code="runtime_result_submitted",
                    )
                    if mode == "auto" and incarnation is not None:
                        await hub.clear_auto_current_pointer(
                            session_id,
                            bound_principal_id,
                            incarnation,
                            (admitted_run.task_run_id, admitted_run.attempt_id),
                            active_generation.stream_id,
                        )
            drain_consumed_rules = getattr(agent, "drain_consumed_desktop_rule_ids", None)
            if callable(drain_consumed_rules):
                consumed_raw = drain_consumed_rules()
                consumed_rule_ids = (
                    {item for item in consumed_raw if isinstance(item, str) and item.strip()}
                    if isinstance(consumed_raw, list)
                    else set()
                )
                await session_store.remove_desktop_rules(approval_scope, consumed_rule_ids)
            if agent_response is None:
                agent_response = AgentResponse(response_raw)
            response_text, mwv_report = _project_agent_response(agent_response)
            await _activity("agent.respond.end", lane)
            decision = None if bounded_read else _extract_decision_payload(response_text)
            if isinstance(decision, dict):
                decision = _normalize_agent_decision(
                    decision,
                    content=content_raw,
                    force_canvas=force_canvas,
                    web_search=web_search,
                    lane=lane,
                    attachments=attachments,
                    user_message_id=user_message_id,
                    selected_model=selected_model,
                )
            trace_id = _normalize_trace_id(getattr(agent, "last_chat_interaction_id", None))
            if trace_id == previous_trace_id:
                # Не используем trace предыдущего ответа для вывода файлов текущего ответа.
                trace_id = None
            approval_request = _serialize_approval_request(
                getattr(agent, "last_approval_request", None),
            )
            if bounded_read and (
                approval_request is not None
                or getattr(agent, "last_approval_resume_payload", None) is not None
                or getattr(agent, "last_user_auth_request", None) is not None
            ):
                raise _BoundedProductRefusal
            if bounded_read:
                if (
                    admitted_run is None
                    or agent_response.runtime_result is None
                    or bounded_scope_proof is None
                ):
                    raise _BoundedProductRefusal
                if not await bounded_scope_proof.is_current():
                    bounded_final_refused = True
                    bounded_context_refused = not active_generation.token.is_set()
                    active_generation.token.set()
                    raise _ChatGenerationCancelled
                publication = bounded_scope_proof.final_publication()
                bounded_assistant_message = hub.create_message(
                    role="assistant",
                    content=response_text,
                    lane=lane,
                    trace_id=trace_id,
                    parent_user_message_id=user_message_id,
                )
                try:
                    bounded_report = agent_response.producer_report()
                except (TypeError, ValueError, RuntimeError):
                    raise _BoundedProductRefusal from None
                submitted_report = bounded_report

                def settle_protected_result() -> None:
                    nonlocal admitted_run
                    assert publication.committed and admitted_run is not None
                    try:
                        # Separate durable stores: result submission follows
                        # the proven protected transcript commit, never precedes
                        # it. A failure is an unresolved settlement, not replay.
                        admitted_run = run_store.submit_result(
                            run_scope,
                            admitted_run.task_run_id,
                            expected_version=admitted_run.version,
                            report=bounded_report,
                            reason_code="runtime_result_submitted",
                        )
                    except (LookupError, RunConflictError, ValueError, RuntimeError, sqlite3.Error):
                        raise _BoundedSubmissionUnconfirmed from None

                try:
                    await _bound(
                        hub.append_bounded_auto_result(
                            publication,
                            bounded_assistant_message,
                            expected_history=dispatch_history,
                        )
                    )
                except MessageHistoryConflictError:
                    bounded_final_refused = True
                    bounded_context_refused = not active_generation.token.is_set()
                    active_generation.token.set()
                    raise _ChatGenerationCancelled from None
                except asyncio.CancelledError:
                    if publication.committed:
                        try:
                            settle_protected_result()
                        except _BoundedSubmissionUnconfirmed:
                            _settle_bounded_interrupted(user_cancelled=False)
                    else:
                        # A cancelled storage await is not evidence that the
                        # durable transcript committed or was rolled back.
                        _settle_bounded_interrupted(user_cancelled=False)
                    raise
                except _IncarnationRefusal:
                    raise
                except Exception:  # noqa: BLE001 - separate storage outcome may be ambiguous
                    if publication.committed:
                        settle_protected_result()
                    raise _BoundedSubmissionUnconfirmed from None
                if not publication.committed:
                    raise _BoundedProductRefusal
                settle_protected_result()
                if incarnation is not None:
                    await hub.clear_auto_current_pointer(
                        session_id,
                        bound_principal_id,
                        incarnation,
                        (admitted_run.task_run_id, admitted_run.attempt_id),
                        active_generation.stream_id,
                    )
            if (
                mode == "ask"
                and regeneration is None
                and admitted_run is not None
                and submitted_report is not None
                and agent_response.ordinary_ask
                and agent_response.failure is None
                and generation_error is None
                and not active_generation.token.is_set()
                and decision is None
                and approval_request is None
                and not force_canvas
            ):
                admitted_run = run_store.accept_ordinary_ask(
                    run_scope,
                    admitted_run.task_run_id,
                    expected_version=admitted_run.version,
                    report=submitted_report,
                )
            if regeneration is not None:
                assert admitted_run is not None and incarnation is not None
                # A nonordinary result is not replacement evidence. The Ask
                # continuation is local, never bind it or publish its decision
                # on this unsupported path; explicitly cancel the exact pause.
                pending = getattr(agent, "last_approval_resume_payload", None)
                user_auth = _serialize_user_auth_request(
                    getattr(agent, "last_user_auth_request", None)
                )
                await _cancel_regeneration_pause()
                if active_generation.token.is_set():
                    raise _ChatGenerationCancelled
                if (
                    generation_error is not None
                    or agent_response.failure is not None
                    or not agent_response.ordinary_ask
                    or submitted_report is None
                    or not proven_provider_success(agent_response)
                    or not response_text.strip()
                    or decision is not None
                    or approval_request is not None
                    or user_auth is not None
                    or pending is not None
                ):
                    await _complete_idempotency_error(
                        status=409,
                        message="No confirmed ordinary answer; original conversation not replaced.",
                        error_type="conflict_error",
                        code="regeneration_not_confirmed",
                    )
                    return error_response(
                        status=409,
                        message="No confirmed ordinary answer; original conversation not replaced.",
                        error_type="conflict_error",
                        code="regeneration_not_confirmed",
                    )
                replacement = hub.create_message(
                    role="assistant",
                    content=response_text,
                    lane="chat",
                    trace_id=trace_id,
                    parent_user_message_id=regeneration["parent_user_message_id"],
                    message_id=f"regenerated-{admitted_run.task_run_id}",
                )
                try:
                    replaced_history = await hub.replace_regenerated_response(
                        session_id,
                        replacement,
                        principal_id=bound_principal_id,
                        expected_incarnation=incarnation,
                        expected_revision=regeneration["history_revision"],
                        assistant_message_id=regeneration["assistant_message_id"],
                        parent_user_message_id=regeneration["parent_user_message_id"],
                        cancellation_token=active_generation.token,
                    )
                except SessionReplacedError:
                    await _abort_idempotency()
                    return _session_replaced_response()
                except KeyError:
                    await _abort_idempotency()
                    return _session_not_found_response()
                if replaced_history is None:
                    raise _ChatGenerationCancelled
                # Only a persisted, CAS-bound replacement permits ordinary
                # acceptance. The durable run and replacement message identity
                # allow reconciliation after losing the HTTP response.
                run_completion_confirmed = False
                try:
                    admitted_run = run_store.accept_ordinary_ask(
                        run_scope,
                        admitted_run.task_run_id,
                        expected_version=admitted_run.version,
                        report=submitted_report,
                    )
                    run_completion_confirmed = admitted_run.state == RunState.COMPLETED
                except Exception:  # noqa: BLE001
                    # The history commit is already authoritative independent
                    # of the other database's lifecycle settlement.
                    log_event(
                        logger,
                        logging.WARNING,
                        "chat.regeneration_acceptance_unconfirmed",
                        "Regenerated answer persisted; Run acceptance unconfirmed",
                        component="ui_chat",
                        state="unconfirmed",
                        reason_code="run_acceptance_unconfirmed",
                        exc_info=True,
                        **correlation_fields(
                            session_id=session_id, run_id=admitted_run.task_run_id
                        ),
                    )
                response_regeneration: dict[str, JSONValue] = {
                    "status": "replaced",
                    "old_assistant_message_id": regeneration["assistant_message_id"],
                    "parent_user_message_id": regeneration["parent_user_message_id"],
                    "assistant_message_id": replacement["message_id"],
                    "task_run_id": admitted_run.task_run_id,
                    "run_completion_confirmed": run_completion_confirmed,
                    "history_revision": replaced_history.revision,
                }
                output = await _committed_read(
                    hub.get_session_output(session_id),
                    {"content": response_text, "updated_at": None},
                )
                artifacts = await _committed_read(hub.get_session_artifacts(session_id), [])
                files = await _committed_read(hub.get_session_files(session_id), [])
                workspace_messages = await _committed_read(
                    hub.get_messages(session_id, lane="workspace"), workspace_messages_payload
                )
                current_workflow = await _committed_read(
                    hub.get_session_workflow(session_id), workflow
                )
                model = await _committed_model(selected_model)
                if replaced_foreign:
                    return _session_not_found_response()
                response_payload_regeneration: dict[str, JSONValue] = {
                    "session_id": session_id,
                    "lane": "chat",
                    "messages": list(replaced_history),
                    "history_revision": replaced_history.revision,
                    "workspace_messages": workspace_messages,
                    "output": output,
                    "files": files or [],
                    "artifacts": artifacts or [],
                    "display": {"target": "chat", "artifact_id": None, "forced": False},
                    "decision": None,
                    "selected_model": model,
                    "trace_id": trace_id,
                    "approval_request": None,
                    "mwv_report": mwv_report,
                    "mode": _normalize_mode_value(current_workflow.get("mode"), default="ask"),
                    "active_plan": _normalize_plan_payload(current_workflow.get("active_plan")),
                    "active_task": _normalize_task_payload(current_workflow.get("active_task")),
                    "auto_state": _normalize_auto_state(current_workflow.get("auto_state")),
                    "run_stop": current_workflow.get("run_stop"),
                    "plan_cancel": current_workflow.get("plan_cancel"),
                    "active_generation": current_workflow.get("active_generation"),
                    "generation_snapshot_seq": current_workflow.get("generation_snapshot_seq"),
                    "generation_snapshot_epoch": current_workflow.get("generation_snapshot_epoch"),
                    "regeneration": response_regeneration,
                }
                await _complete_idempotency(response_payload_regeneration, status=200)
                response = json_response(response_payload_regeneration)
                response.headers[UI_SESSION_HEADER] = session_id
                return response
            latest_auto_state = _normalize_auto_state(getattr(agent, "last_auto_state", None))
            drain_auto_progress = getattr(agent, "drain_auto_progress_events", None)
            if callable(drain_auto_progress):
                drained = drain_auto_progress()
                if isinstance(drained, list):
                    for item in drained:
                        normalized_progress = _normalize_auto_state(item)
                        if normalized_progress is not None:
                            auto_progress_states.append(normalized_progress)
            drain_computer = getattr(agent, "drain_computer_events", None)
            if callable(drain_computer):
                raw_computer_events = drain_computer()
                if isinstance(raw_computer_events, list) and raw_computer_events:
                    drained_computer: list[dict[str, JSONValue]] = [
                        item for item in raw_computer_events if isinstance(item, dict)
                    ]
                    if drained_computer and session_id:
                        await _bound_committed(
                            hub.append_computer_events(
                                session_id,
                                drained_computer,
                                principal_id=bound_principal_id,
                                expected_incarnation=incarnation,
                            )
                        )
            ui_decision = _normalize_ui_decision(
                decision,
                session_id=session_id,
                trace_id=trace_id,
            )
            if approval_request is not None:
                approval_source_endpoint_raw = getattr(agent, "last_approval_source_endpoint", None)
                approval_source_endpoint = (
                    approval_source_endpoint_raw.strip()
                    if isinstance(approval_source_endpoint_raw, str)
                    and approval_source_endpoint_raw.strip()
                    else f"{lane}.send"
                )
                approval_resume_payload_raw = getattr(agent, "last_approval_resume_payload", None)
                approval_resume_payload = (
                    dict(approval_resume_payload_raw)
                    if isinstance(approval_resume_payload_raw, dict)
                    else {}
                )
                if not approval_resume_payload:
                    approval_resume_payload = {
                        "source_request": {
                            "content": content_raw,
                            "force_canvas": force_canvas,
                            "web_search": web_search,
                            "lane": lane,
                            "attachments": attachments,
                        },
                        "user_message_id": user_message_id,
                        "selected_model_snapshot": dict(selected_model),
                    }
                approval_resume_payload.pop("canonical_run_id", None)
                if (
                    mode == "ask"
                    and admitted_run is not None
                    and approval_source_endpoint == "chat.tool_continue"
                    and incarnation is not None
                ):
                    _publish_ask_run_binding(
                        approval_resume_payload, agent, run_store, admitted_run, incarnation
                    )
                if canonical_desktop and admitted_run is not None and incarnation is not None:
                    identity = approval_resume_payload.get("continuation_id")
                    if (
                        isinstance(identity, str)
                        and agent.chat_approval_run(identity, expected_incarnation=incarnation)
                        == admitted_run
                    ):
                        approval_resume_payload["desktop_run_id"] = admitted_run.task_run_id
                        approval_resume_payload["desktop_attempt_id"] = admitted_run.attempt_id
                        approval_resume_payload.pop("durable_run_id", None)
                approval_resume_payload["workspace_root_snapshot"] = str(session_root)
                approval_resume_payload["user_message_id"] = user_message_id
                approval_resume_payload["selected_model_snapshot"] = dict(selected_model)
                source_request_raw = approval_resume_payload.get("source_request")
                source_request = (
                    dict(source_request_raw) if isinstance(source_request_raw, dict) else {}
                )
                source_request["content"] = content_raw
                source_request["force_canvas"] = force_canvas
                source_request["web_search"] = web_search
                source_request["lane"] = lane
                source_request["attachments"] = attachments
                approval_resume_payload["source_request"] = source_request
                if mode == "auto":
                    approval_resume_payload.pop("auto_source_digest", None)
                if (
                    mode == "auto"
                    and lane == "chat"
                    and incarnation is not None
                    and admitted_run is not None
                ):
                    try:
                        captured_digest = await hub.capture_auto_approval_source(
                            session_id,
                            bound_principal_id,
                            incarnation,
                            user_message,
                            (admitted_run.task_run_id, admitted_run.attempt_id),
                        )
                        if (
                            auto_goal_reference is None
                            or captured_digest == auto_goal_reference.source_digest
                        ):
                            approval_resume_payload["auto_source_digest"] = captured_digest
                    except (MessageHistoryConflictError, SessionReplacedError, KeyError):
                        # An unproven original can remain visible as a decision,
                        # but cannot authorize a continuation.
                        pass
                ui_decision = _build_ui_approval_decision(
                    approval_request=approval_request,
                    session_id=session_id,
                    source_endpoint=approval_source_endpoint,
                    resume_payload=approval_resume_payload,
                    trace_id=trace_id,
                    workflow_context=_decision_workflow_context(
                        mode=mode,
                        active_plan=active_plan,
                        active_task=active_task,
                    ),
                )
            user_auth_request = _serialize_user_auth_request(
                getattr(agent, "last_user_auth_request", None)
            )
            user_auth_payload_raw = getattr(agent, "last_approval_resume_payload", None)
            if (
                user_auth_request is not None
                and approval_request is None
                and isinstance(user_auth_payload_raw, dict)
            ):
                # E02-T04: run ждёт ручного входа (WAITING_USER_INPUT / NEEDS_USER_AUTH).
                user_auth_payload = dict(user_auth_payload_raw)
                if canonical_desktop and admitted_run is not None and incarnation is not None:
                    identity = user_auth_payload.get("continuation_id")
                    if (
                        isinstance(identity, str)
                        and agent.chat_approval_run(identity, expected_incarnation=incarnation)
                        == admitted_run
                    ):
                        user_auth_payload["desktop_run_id"] = admitted_run.task_run_id
                        user_auth_payload["desktop_attempt_id"] = admitted_run.attempt_id
                user_auth_payload["workspace_root_snapshot"] = str(session_root)
                user_auth_payload["user_message_id"] = user_message_id
                user_auth_payload["selected_model_snapshot"] = dict(selected_model)
                user_auth_payload["source_request"] = {
                    "content": content_raw,
                    "force_canvas": force_canvas,
                    "web_search": web_search,
                    "lane": lane,
                    "attachments": attachments,
                }
                ui_decision = _build_ui_user_auth_decision(
                    user_auth_request=user_auth_request,
                    session_id=session_id,
                    resume_payload=user_auth_payload,
                    trace_id=trace_id,
                    workflow_context=_decision_workflow_context(
                        mode=mode,
                        active_plan=active_plan,
                        active_task=active_task,
                    ),
                )
        set_runtime_workspace_root(None)

        # Post-commit settlement: every write below is bound, a
        # successor refuses it without being mutated/published,
        # and the committed result is still reported (own) or
        # answered 404 (foreign/absent) at the end.
        if latest_auto_state is not None and not bounded_read:
            await _bound_committed(
                hub.set_session_workflow(
                    session_id,
                    auto_state=latest_auto_state,
                    principal_id=bound_principal_id,
                    expected_incarnation=incarnation,
                )
            )
        if not bounded_read:
            for progress_state in auto_progress_states:
                await _bound_committed(
                    hub.publish(
                        session_id,
                        {
                            "type": "auto.progress",
                            "payload": {
                                "session_id": session_id,
                                "auto_state": progress_state,
                            },
                        },
                        principal_id=bound_principal_id,
                        expected_incarnation=incarnation,
                    )
                )

        missing_paths = _auto_missing_paths(latest_auto_state)
        if not bounded_read and ui_decision is None and missing_paths:
            ui_decision = _build_missing_file_decision(
                session_id=session_id,
                missing_paths=missing_paths,
                root_path=str(session_root),
                mode=mode,
                active_plan=active_plan,
                active_task=active_task,
            )
        guidance = _auto_missing_target_path_guidance(latest_auto_state)
        if guidance and not bounded_read:
            trimmed = response_text.strip()
            response_text = f"{trimmed}\n\n{guidance}" if trimmed else guidance

        if mode == "desktop" and _decision_is_pending_blocking(ui_decision):
            latest_workflow = await _committed_read(hub.get_session_workflow(session_id), workflow)
            latest_mode = _normalize_mode_value(latest_workflow.get("mode"), default="ask")
            if latest_mode != "desktop":
                ui_decision = None
                approval_request = None
                response_text = "Desktop task cancelled because the execution mode changed."

        if bounded_read:
            if (
                bounded_assistant_message is None
                or ui_decision is not None
                or approval_request is not None
            ):
                raise _BoundedProductRefusal
            if latest_auto_state is not None:
                await _bound_committed(
                    hub.set_session_workflow(
                        session_id,
                        auto_state=latest_auto_state,
                        principal_id=bound_principal_id,
                        expected_incarnation=incarnation,
                    )
                )

            for progress_state in auto_progress_states:
                await _bound_committed(
                    hub.publish(
                        session_id,
                        {
                            "type": "auto.progress",
                            "payload": {
                                "session_id": session_id,
                                "auto_state": progress_state,
                            },
                        },
                        principal_id=bound_principal_id,
                        expected_incarnation=incarnation,
                    )
                )

        if _decision_is_pending_blocking(ui_decision):
            await _set_current_plan_step_status(
                hub=hub,
                session_id=session_id,
                status="waiting_approval",
                principal_id=bound_principal_id,
                expected_incarnation=incarnation,
            )
            await _bound_committed(
                hub.set_session_decision(
                    session_id,
                    ui_decision,
                    principal_id=bound_principal_id,
                    expected_incarnation=incarnation,
                )
            )
            await _activity("approval.required", lane)
            messages = await _committed_read(
                hub.get_messages(session_id, lane="chat"),
                dispatch_history if lane == "chat" else chat_messages_payload,
            )
            workspace_messages = await _committed_read(
                hub.get_messages(session_id, lane="workspace"),
                dispatch_history if lane == "workspace" else workspace_messages_payload,
            )
            output_payload = await _committed_read(
                hub.get_session_output(session_id),
                {"content": None, "updated_at": None},
            )
            files_payload = await _committed_read(hub.get_session_files(session_id), [])
            artifacts_payload = (
                await _committed_read(hub.get_session_artifacts(session_id), [])
                if lane == "chat"
                else []
            )
            current_decision = await _committed_read(
                hub.get_session_decision(session_id), ui_decision
            )
            current_model = await _committed_model(selected_model)
            current_workflow = await _committed_read(hub.get_session_workflow(session_id), workflow)
            computer_events_blocking = await _committed_read(
                hub.get_computer_events(session_id), []
            )
            if replaced_foreign:
                await _complete_idempotency_error(
                    status=404,
                    message="Session not found.",
                    error_type="invalid_request_error",
                    code="session_not_found",
                )
                return _session_not_found_response()
            response_payload_blocking_decision: dict[str, JSONValue] = {
                "session_id": session_id,
                "lane": lane,
                "messages": messages,
                "workspace_messages": workspace_messages,
                "output": output_payload,
                "files": files_payload or [],
                "artifacts": artifacts_payload or [],
                "display": {
                    "target": "chat",
                    "artifact_id": None,
                    "forced": force_canvas,
                },
                "decision": _normalize_ui_decision(current_decision, session_id=session_id),
                "selected_model": current_model,
                "trace_id": trace_id,
                "approval_request": approval_request,
                "mwv_report": mwv_report,
                "mode": _normalize_mode_value(current_workflow.get("mode"), default="ask"),
                "active_plan": _normalize_plan_payload(current_workflow.get("active_plan")),
                "active_task": _normalize_task_payload(current_workflow.get("active_task")),
                "auto_state": _normalize_auto_state(current_workflow.get("auto_state")),
                "run_stop": current_workflow.get("run_stop"),
                "plan_cancel": current_workflow.get("plan_cancel"),
                "active_generation": current_workflow.get("active_generation"),
                "generation_snapshot_seq": current_workflow.get("generation_snapshot_seq"),
                "generation_snapshot_epoch": current_workflow.get("generation_snapshot_epoch"),
                "computer_events": computer_events_blocking,
            }
            await _complete_idempotency(response_payload_blocking_decision, status=200)
            response = json_response(response_payload_blocking_decision)
            response.headers[UI_SESSION_HEADER] = session_id
            await _activity("response.ready", lane)
            return response

        if lane == "chat":
            await _bound_committed(
                hub.set_session_output(
                    session_id,
                    response_text,
                    principal_id=bound_principal_id,
                    expected_incarnation=incarnation,
                )
            )
        files_from_tools: list[str] = []
        if lane == "chat" and trace_id:
            agent_principal = getattr(agent, "user_id", None)
            agent_instance = getattr(agent, "trace_instance_id", None)
            # Files merge into the session only on exact producing-
            # instance binding: principal + time window cannot tell
            # parallel chats of the same principal apart, and without
            # an instance stamp nothing is merged by window alone.
            tool_calls = (
                _tool_calls_for_trace_id(
                    trace_id,
                    principal_id=(
                        agent_principal
                        if isinstance(agent_principal, str) and agent_principal
                        else _request_principal_id(request) or ""
                    ),
                    instance_id=(
                        agent_instance if isinstance(agent_instance, str) and agent_instance else ""
                    ),
                )
                or []
            )
            files_from_tools = _extract_files_from_tool_calls(tool_calls)
            if files_from_tools:
                await _bound_committed(
                    hub.merge_session_files(
                        session_id,
                        files_from_tools,
                        principal_id=bound_principal_id,
                        expected_incarnation=incarnation,
                    )
                )
        named_files_count = (
            len(_extract_named_files_from_output(response_text)) if lane == "chat" else 0
        )
        display_target: Literal["chat", "canvas"]
        if bounded_read or lane != "chat" or approval_request is not None:
            display_target = "chat"
        else:
            display_target = (
                "canvas"
                if _should_render_result_in_canvas(
                    response_text=response_text,
                    files_from_tools=files_from_tools,
                    named_files_count=named_files_count,
                    force_canvas=force_canvas,
                    user_input=content_raw,
                )
                else "chat"
            )
        artifact_payloads: list[dict[str, JSONValue]] = []
        if lane == "chat" and not bounded_read:
            artifact_payloads = _build_output_artifacts(
                response_text=response_text,
                display_target=display_target,
                files_from_tools=files_from_tools,
            )
            for artifact in artifact_payloads:
                await _bound_committed(
                    hub.append_session_artifact(
                        session_id,
                        artifact,
                        principal_id=bound_principal_id,
                        expected_incarnation=incarnation,
                    )
                )
        first_artifact = artifact_payloads[0] if artifact_payloads else None
        artifact_id_raw = first_artifact.get("id") if first_artifact is not None else None
        artifact_id = artifact_id_raw if isinstance(artifact_id_raw, str) else None
        if lane == "chat" and display_target == "canvas" and artifact_id is not None:
            stream_source_raw = (
                first_artifact.get("content") if first_artifact is not None else response_text
            )
            stream_source = (
                stream_source_raw if isinstance(stream_source_raw, str) else response_text
            )
            asyncio.create_task(
                _publish_canvas_stream(
                    hub,
                    session_id=session_id,
                    artifact_id=artifact_id,
                    content=stream_source,
                    principal_id=bound_principal_id,
                    expected_incarnation=incarnation,
                )
            )
        if display_target == "chat" and not live_stream_sent and not bounded_read:
            await _publish_chat_stream_from_text(
                hub,
                session_id=session_id,
                stream_id=chat_stream_id,
                content=response_text,
                lane=lane,
                principal_id=bound_principal_id,
                expected_incarnation=incarnation,
            )
        if lane == "chat":
            chat_summary = response_text
        else:
            chat_summary = response_text
        assistant_message = bounded_assistant_message or hub.create_message(
            role="assistant",
            content=chat_summary,
            lane=lane,
            trace_id=trace_id,
            parent_user_message_id=user_message_id,
        )
        if not bounded_read:
            await _bound_committed(
                hub.append_message(
                    session_id,
                    assistant_message,
                    lane=lane,
                    principal_id=bound_principal_id,
                    expected_incarnation=incarnation,
                )
            )
        await _bound_committed(
            hub.set_session_decision(
                session_id,
                ui_decision,
                principal_id=bound_principal_id,
                expected_incarnation=incarnation,
            )
        )
        final_history = [*dispatch_history, assistant_message]
        messages = await _committed_read(
            hub.get_messages(session_id, lane="chat"),
            final_history if lane == "chat" else chat_messages_payload,
        )
        workspace_messages = await _committed_read(
            hub.get_messages(session_id, lane="workspace"),
            final_history if lane == "workspace" else workspace_messages_payload,
        )
        output_payload = await _committed_read(
            hub.get_session_output(session_id),
            {
                "content": response_text if lane == "chat" else None,
                "updated_at": None,
            },
        )
        files_payload = await _committed_read(hub.get_session_files(session_id), files_from_tools)
        artifacts_payload = (
            await _committed_read(hub.get_session_artifacts(session_id), artifact_payloads)
            if lane == "chat"
            else []
        )
        current_decision = await _committed_read(hub.get_session_decision(session_id), ui_decision)
        current_model = await _committed_model(selected_model)
        current_workflow = await _committed_read(hub.get_session_workflow(session_id), workflow)
        computer_events_final = await _committed_read(hub.get_computer_events(session_id), [])
        if replaced_foreign:
            await _complete_idempotency_error(
                status=404,
                message="Session not found.",
                error_type="invalid_request_error",
                code="session_not_found",
            )
            return _session_not_found_response()
        response_payload_final: dict[str, JSONValue] = {
            "session_id": session_id,
            "lane": lane,
            "messages": messages,
            "workspace_messages": workspace_messages,
            "output": output_payload,
            "files": files_payload or [],
            "artifacts": artifacts_payload or [],
            "display": {
                "target": display_target,
                "artifact_id": artifact_id,
                "forced": force_canvas,
            },
            "decision": _normalize_ui_decision(current_decision, session_id=session_id),
            "selected_model": current_model,
            "trace_id": trace_id,
            "approval_request": approval_request,
            "mwv_report": mwv_report,
            "generation_error": generation_error,
            "mode": _normalize_mode_value(current_workflow.get("mode"), default="ask"),
            "active_plan": _normalize_plan_payload(current_workflow.get("active_plan")),
            "active_task": _normalize_task_payload(current_workflow.get("active_task")),
            "auto_state": _normalize_auto_state(current_workflow.get("auto_state")),
            "run_stop": current_workflow.get("run_stop"),
            "plan_cancel": current_workflow.get("plan_cancel"),
            "active_generation": current_workflow.get("active_generation"),
            "generation_snapshot_seq": current_workflow.get("generation_snapshot_seq"),
            "generation_snapshot_epoch": current_workflow.get("generation_snapshot_epoch"),
            "computer_events": computer_events_final,
        }
        await _complete_idempotency(response_payload_final, status=200)
        response = json_response(
            response_payload_final,
        )
        response.headers[UI_SESSION_HEADER] = session_id
        await _activity("response.ready", lane)
        return response
    except _ChatGenerationCancelled:
        if session_id is None:
            raise
        if _diagnostic_pending():
            message = "Diagnostic provider outcome unconfirmed; do not replay."
            await _complete_idempotency_error(
                status=409,
                message=message,
                error_type="conflict_error",
                code="diagnostic_outcome_unknown",
            )
            return error_response(
                status=409,
                message=message,
                error_type="conflict_error",
                code="diagnostic_outcome_unknown",
            )
        _settle_bounded_interrupted(user_cancelled=not bounded_context_refused)
        if (
            bounded_read
            and admitted_run is not None
            and admitted_run.state is RunState.ABORTED
            and incarnation is not None
        ):
            await hub.clear_terminal_auto_pointer(
                session_id, bound_principal_id, incarnation, admitted_run
            )
        if bounded_context_refused:
            await _complete_idempotency_error(
                status=409,
                message="Bounded scope changed; no continuation.",
                error_type="conflict_error",
                code="task_run_context_changed",
            )
            return error_response(
                status=409,
                message="Bounded scope changed; no continuation.",
                error_type="conflict_error",
                code="task_run_context_changed",
            )
        await _activity("agent.respond.cancelled", lane)
        messages = await _committed_read(
            hub.get_messages(session_id, lane="chat"),
            (regeneration_history if regeneration_history is not None else dispatch_history)
            if lane == "chat"
            else chat_messages_payload,
        )
        workspace_messages = await _committed_read(
            hub.get_messages(session_id, lane="workspace"),
            dispatch_history if lane == "workspace" else workspace_messages_payload,
        )
        output_payload = await _committed_read(
            hub.get_session_output(session_id),
            {"content": None, "updated_at": None},
        )
        files_payload = await _committed_read(hub.get_session_files(session_id), [])
        artifacts_payload = (
            await _committed_read(hub.get_session_artifacts(session_id), [])
            if lane == "chat"
            else []
        )
        current_decision = await _committed_read(hub.get_session_decision(session_id), None)
        current_model = await _committed_model(selected_model)
        current_workflow = await _committed_read(hub.get_session_workflow(session_id), workflow)
        if replaced_foreign:
            await _complete_idempotency_error(
                status=404,
                message="Session not found.",
                error_type="invalid_request_error",
                code="session_not_found",
            )
            return _session_not_found_response()
        response_payload_cancelled: dict[str, JSONValue] = {
            "session_id": session_id,
            "lane": lane,
            "cancelled": True,
            "messages": messages,
            "workspace_messages": workspace_messages,
            "output": output_payload,
            "files": files_payload or [],
            "artifacts": artifacts_payload or [],
            "display": {
                "target": "chat",
                "artifact_id": None,
                "forced": False,
            },
            "decision": _normalize_ui_decision(current_decision, session_id=session_id),
            "selected_model": current_model,
            "trace_id": None,
            "approval_request": None,
            "mwv_report": None,
            "mode": _normalize_mode_value(current_workflow.get("mode"), default="ask"),
            "active_plan": _normalize_plan_payload(current_workflow.get("active_plan")),
            "active_task": _normalize_task_payload(current_workflow.get("active_task")),
            "auto_state": _normalize_auto_state(current_workflow.get("auto_state")),
            "run_stop": current_workflow.get("run_stop"),
            "plan_cancel": current_workflow.get("plan_cancel"),
            "active_generation": current_workflow.get("active_generation"),
            "generation_snapshot_seq": current_workflow.get("generation_snapshot_seq"),
            "generation_snapshot_epoch": current_workflow.get("generation_snapshot_epoch"),
        }
        await _complete_idempotency(response_payload_cancelled, status=200)
        response = json_response(response_payload_cancelled)
        response.headers[UI_SESSION_HEADER] = session_id
        return response
    except _BoundedSubmissionUnconfirmed:
        _settle_bounded_interrupted(user_cancelled=False)
        await _complete_idempotency_error(
            status=409,
            message="Bounded result settlement unconfirmed; inspect history, do not replay.",
            error_type="conflict_error",
            code="diagnostic_result_commit_unconfirmed",
        )
        return error_response(
            status=409,
            message="Bounded result settlement unconfirmed; inspect history, do not replay.",
            error_type="conflict_error",
            code="diagnostic_result_commit_unconfirmed",
        )
    except _BoundedProductRefusal:
        if _diagnostic_pending():
            await _complete_idempotency_error(
                status=409,
                message="Diagnostic provider outcome unconfirmed; do not replay.",
                error_type="conflict_error",
                code="diagnostic_outcome_unknown",
            )
            return error_response(
                status=409,
                message="Diagnostic provider outcome unconfirmed; do not replay.",
                error_type="conflict_error",
                code="diagnostic_outcome_unknown",
            )
        _settle_bounded_interrupted(user_cancelled=False)
        await _abort_idempotency()
        return error_response(
            status=409,
            message="Bounded read-only DeepSeek authorization unavailable.",
            error_type="conflict_error",
            code="diagnostic_authorization_unavailable",
        )
    except TranscriptMessageErasedError:
        # Keep a completed receipt claimed; a stale attempt must not be
        # made executable by aborting its idempotency record.
        return error_response(
            status=409,
            message="This message was erased; refresh the conversation.",
            error_type="conflict_error",
            code="transcript_message_erased",
        )
    except MessageHistoryConflictError:
        await _abort_idempotency()
        if bounded_read:
            _settle_bounded_interrupted(user_cancelled=False)
            return error_response(
                status=409,
                message="Bounded scope changed; no continuation.",
                error_type="conflict_error",
                code="task_run_context_changed",
            )
        return error_response(
            status=409,
            message="Regeneration target/history changed; refresh the conversation.",
            error_type="conflict_error",
            code="regeneration_target_changed",
        )
    except _IncarnationRefusal as refusal:
        # Pre-commit refusal: nothing of the successor was started,
        # mutated or published, and the idempotency entry this
        # request created is aborted so the refusal itself records
        # nothing under the session id.
        if bounded_read and bounded_dispatched:
            _settle_bounded_interrupted(user_cancelled=False)
        elif admitted_run is not None and (
            active_generation is None or active_generation.run_binding.desktop_admission is None
        ):
            # The durable run was admitted (and claimed RUNNING) on
            # the captured incarnation, but the agent never
            # dispatched: the incarnation it belongs to is gone, so
            # it can never execute or be continued. Settle it
            # terminally instead of leaving a RUNNING record for
            # restart recovery and blocking a retry with the same
            # Idempotency-Key as already admitted.
            run_store = cast(TaskRunStore, request.app["task_run_store"])
            try:
                run_store.transition(
                    admitted_run.scope,
                    admitted_run.task_run_id,
                    expected_version=admitted_run.version,
                    state=RunState.ABORTED,
                    authority=TransitionAuthority.RECOVERY,
                    reason_code="session_replaced_before_dispatch",
                )
            except RunConflictError:
                # Already moved on (terminal or claimed elsewhere):
                # its recorded lifecycle stands.
                pass
        await _abort_idempotency()
        return refusal.response
    except Exception:  # noqa: BLE001
        error = True
        resolved_trace_id = trace_id or _normalize_trace_id(
            getattr(agent, "last_chat_interaction_id", None)
        )
        log_event(
            logger,
            logging.ERROR,
            "chat.send_failed",
            "UI chat send failed",
            component="ui_chat",
            state="failed",
            reason_code="send_failed",
            exc_info=True,
            **correlation_fields(session_id=session_id),
        )
        if status_opened and session_id is not None:
            await _activity("error", f"{lane}: internal_error")
            await _bound_committed(
                hub.set_session_status(
                    session_id,
                    "error",
                    principal_id=bound_principal_id,
                    expected_incarnation=incarnation,
                )
            )
        await _complete_idempotency_error(
            status=500,
            message="Внутренняя ошибка агента. См. trace_id.",
            error_type="internal_error",
            code="agent_error",
            trace=resolved_trace_id,
        )
        return error_response(
            status=500,
            message="Внутренняя ошибка агента. См. trace_id.",
            error_type="internal_error",
            code="agent_error",
            trace_id=resolved_trace_id,
        )
    finally:
        set_runtime_workspace_root(None)
        try:
            if bounded_read and admitted_run is not None and not bounded_dispatched:
                try:
                    bounded_store = cast(TaskRunStore, request.app["task_run_store"])
                    current_run = bounded_store.get(admitted_run.scope, admitted_run.task_run_id)
                    if current_run.state in {RunState.ADMITTED, RunState.RUNNING}:
                        bounded_store.transition(
                            current_run.scope,
                            current_run.task_run_id,
                            expected_version=current_run.version,
                            state=RunState.ABORTED,
                            authority=TransitionAuthority.RECOVERY,
                            reason_code="diagnostic_not_started",
                        )
                except (LookupError, RunConflictError, ValueError, RuntimeError, sqlite3.Error):
                    pass
                if (
                    bounded_pointer_captured
                    and active_generation is not None
                    and session_id is not None
                    and incarnation is not None
                ):
                    await hub.clear_auto_current_pointer(
                        session_id,
                        bound_principal_id,
                        incarnation,
                        (admitted_run.task_run_id, admitted_run.attempt_id),
                        active_generation.stream_id,
                    )
            if active_generation is not None and not desktop_dispatch_started:
                desktop = active_generation.run_binding.desktop_admission
                if desktop is not None:
                    try:
                        desktop.store.record_desktop_not_started(
                            desktop.run, session_incarnation=desktop.session_incarnation
                        )
                    except (LookupError, RunConflictError, ValueError, RuntimeError, sqlite3.Error):
                        # A missing/currently ambiguous proof must remain unresolved.
                        pass
            if regeneration_dispatched:
                # Also clean up on storage/projection errors before the normal
                # result branch could settle the Ask's local continuation.
                await _cancel_regeneration_pause()
            if status_opened and session_id is not None and not error:
                # Bound reset: a successor keeps its own status.
                await _bound_committed(
                    hub.set_session_status(
                        session_id,
                        "ok",
                        principal_id=bound_principal_id,
                        expected_incarnation=incarnation,
                    )
                )
        finally:
            if active_generation is not None:
                try:
                    detach_run_sink = getattr(agent, "detach_generation_run_sink", None)
                    if callable(detach_run_sink):
                        detach_run_sink()
                finally:
                    await cancellation_registry.finish(active_generation)
                    if session_id is not None:
                        # Early refusal before stream.start ends the
                        # generation with no stream event: publish
                        # the authoritative pair so tabs that
                        # adopted it drop Stop/composer block. Bound:
                        # a successor installed meanwhile receives
                        # no snapshot from this stale generation.
                        await _bound_committed(
                            hub.publish_generation_snapshot(
                                session_id,
                                principal_id=bound_principal_id,
                                expected_incarnation=incarnation,
                            )
                        )


async def _read_ui_send_payload(request: web.Request) -> dict[str, JSONValue] | web.Response:
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    return payload


def _validate_endpoint_lane(
    payload: dict[str, JSONValue],
    lane: MessageLane,
) -> web.Response | None:
    explicit_lane = payload.get("lane")
    if explicit_lane is not None and explicit_lane != lane:
        return error_response(
            status=400,
            message=f"Этот endpoint принимает только lane={lane}.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    return None


async def handle_ui_chat_send(request: web.Request) -> web.Response:
    # Capture the owned incarnation the request names before the
    # body await: a successor installed while the body streams in
    # must not receive this send. Read-only capture -- an absent,
    # foreign or unnamed session captures nothing and admission
    # resolves (and captures) as before, so no session is created
    # for an invalid body.
    hub: UIHub = request.app["ui_hub"]
    declared_session_id: str | None = None
    captured_incarnation: str | None = None
    capture_principal_id = _request_principal_id(request) or ""
    try:
        declared_session_id = _extract_ui_session_id(request)
    except ValueError:
        declared_session_id = None
    if declared_session_id is not None and capture_principal_id:
        captured_incarnation = await hub.capture_owned_session_incarnation(
            declared_session_id, capture_principal_id
        )
    payload_or_response = await _read_ui_send_payload(request)
    if isinstance(payload_or_response, web.Response):
        return payload_or_response
    payload = payload_or_response
    lane_error = _validate_endpoint_lane(payload, "chat")
    if lane_error is not None:
        return lane_error
    if captured_incarnation is not None and declared_session_id is not None:
        return await _handle_ui_send_impl(
            request,
            payload=payload,
            lane="chat",
            expected_session_id=declared_session_id,
            principal_id=capture_principal_id,
            expected_incarnation=captured_incarnation,
        )
    return await _handle_ui_send_impl(request, payload=payload, lane="chat")


def _desktop_local_stop_outcome(
    run_id: str | None, fact: DesktopLocalSettlement | None, *, attempted: bool = True
) -> RunStopOutcome:
    confirmed = fact is not None and fact.state == "confirmed"
    not_started = fact is not None and fact.state == "not_started"
    return RunStopOutcome(
        run_id=run_id,
        attempted=attempted and not not_started,
        settled=confirmed,
        unconfirmed=not confirmed and not not_started,
        reason="desktop_not_started" if not_started else "settled" if confirmed else "unconfirmed",
        covers=("local_desktop_cleanup",),
        local_desktop_cleanup={
            "state": fact.state if fact is not None else "unknown",
            "resources": fact.receipt.resources if fact is not None else "unknown",
            "rollback": fact.receipt.rollback if fact is not None else "unknown",
        },
    )


async def cancel_bound_local_desktop(
    request: web.Request,
    *,
    hub: UIHub,
    session_id: str,
    principal_id: str,
    incarnation: str,
    payload: dict[str, JSONValue],
) -> RunStopOutcome:
    """Only a current owned Desktop decision may fence its exact local attempt."""
    run_id, attempt, identity = (
        payload.get(key) for key in ("desktop_run_id", "desktop_attempt_id", "continuation_id")
    )
    if not isinstance(run_id, str) or not isinstance(attempt, str) or not isinstance(identity, str):
        return _desktop_local_stop_outcome(None, None, attempted=False)
    store = cast(TaskRunStore, request.app["task_run_store"])
    scope = RunScope(principal_id, session_id)
    if (
        _require_owner(request) is not None
        or _request_principal_id(request) != principal_id
        or await hub.capture_owned_session_incarnation(session_id, principal_id) != incarnation
    ):
        return _desktop_local_stop_outcome(run_id, None, attempted=False)
    attempted = False
    try:
        current, fact = store.desktop_local_fact_for_identity(
            scope, run_id, attempt, session_incarnation=incarnation
        )
        if fact.decision_identity != identity:
            return _desktop_local_stop_outcome(run_id, None, attempted=False)
        # Never settle a successor or recover a volatile browser from stored metadata.
        if current.state not in {RunState.RUNNING, RunState.RECOVERY_REQUIRED, RunState.ABORTED}:
            return _desktop_local_stop_outcome(run_id, None, attempted=False)
        store.request_run_stop(principal_id, run_id)
        attempted = True
        if fact.state == "pending" and current.state == RunState.RUNNING:
            provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
            agent = await provider.get_existing_for_current_task(_agent_scope(request, session_id))
            if (
                agent is not None
                and await hub.capture_owned_session_incarnation(session_id, principal_id)
                == incarnation
            ):
                try:
                    if (
                        agent.chat_approval_run(identity, expected_incarnation=incarnation)
                        == current
                    ):
                        await asyncio.to_thread(agent.cancel_chat_approval, identity)
                except ChatApprovalUnavailable:
                    pass
            current, fact = store.desktop_local_fact_for_identity(
                scope, run_id, attempt, session_incarnation=incarnation
            )
        if fact.state == "confirmed" and current.state in {
            RunState.RUNNING,
            RunState.RECOVERY_REQUIRED,
        }:
            store.transition(
                scope,
                run_id,
                expected_version=current.version,
                state=RunState.ABORTED,
                authority=TransitionAuthority.USER,
                reason_code="desktop_local_cancelled",
            )
        return _desktop_local_stop_outcome(run_id, fact)
    except (LookupError, RunConflictError, ValueError, RuntimeError, sqlite3.Error):
        return _desktop_local_stop_outcome(run_id, None, attempted=attempted)


async def _cancel_run_stop(
    request: web.Request,
    generation: ActiveChatGeneration,
) -> RunStopOutcome:
    """STOP the cancelled generation's host processes; report settlement.

    #358 seam item 4 (K-10): the daemon answers ``host.process.stop``
    with a typed settlement (``desktop.stopped`` / ``unconfirmed``), but
    the server had no caller, so that result never reached the cancel
    API.

    #362 review P1: the STOP target is the binding saved on THIS
    generation when its run minted the identity. The Agent's mutable
    field is never read here — by cancel time a newer generation may
    already own it. No saved binding means no STOP: ``attempted:
    False`` with a reason, never a substituted id.

    The settlement lists its scopes in ``covers``: Host Bridge trees
    (``host_bridge_processes``) and/or durable workspace processes
    (``workspace_processes``). Locally launched Desktop tools run
    outside the Host Bridge; their cleanup failure stays a run-level
    fact of the run's own outcome and must not be read as a confirmed
    Run stop here.
    """
    admission = generation.run_binding.desktop_admission
    if admission is not None:
        try:
            if admission.run.scope.principal_id != _request_principal_id(request):
                return _desktop_local_stop_outcome(admission.run.task_run_id, None)
            current, fact = admission.store.desktop_local_fact_for_identity(
                admission.run.scope,
                admission.run.task_run_id,
                admission.run.attempt_id,
                session_incarnation=admission.session_incarnation,
            )
            if fact.state == "confirmed" and current.state in {
                RunState.RUNNING,
                RunState.RESULT_SUBMITTED,
            }:
                admission.store.transition(
                    current.scope,
                    current.task_run_id,
                    expected_version=current.version,
                    state=RunState.ABORTED,
                    authority=TransitionAuthority.USER,
                    reason_code="desktop_local_cancelled",
                )
            return _desktop_local_stop_outcome(admission.run.task_run_id, fact)
        except (LookupError, RunConflictError, ValueError, RuntimeError, sqlite3.Error):
            return _desktop_local_stop_outcome(admission.run.task_run_id, None)
    caller: RunStopCaller | None = request.app.get("run_stop_caller")
    if caller is None:
        return not_attempted(None, REASON_NOT_CONFIGURED)
    run_id = generation.run_binding.run_id
    if not isinstance(run_id, str) or not run_id:
        return not_attempted(None, REASON_NO_BOUND_RUN)
    outcome = await caller.stop(
        principal_id=_request_principal_id(request),
        run_id=run_id,
    )
    if outcome.unconfirmed:
        log_event(
            logger,
            logging.WARNING,
            "chat.stop_unconfirmed",
            "Run STOP is unconfirmed during chat cancellation",
            component="ui_chat",
            state="unconfirmed",
            reason_code=(
                outcome.reason
                if outcome.reason
                in {"unconfirmed_stop", "stop_refused", "unknown_outcome", "malformed_result"}
                else "unconfirmed_stop"
            ),
            **correlation_fields(session_id=generation.session_id, run_id=run_id),
        )
    return outcome


async def _read_expected_stream_id(
    request: web.Request,
) -> tuple[str | None, web.Response | None]:
    """The generation the caller saw, from the optional JSON body.

    Absent body / absent field is the legacy unnamed cancel
    (older client, or a send whose stream was not observed yet).
    A present but unreadable ``expected_stream_id`` refuses
    fail-closed: degrading it to an unconditional cancel would
    stop whatever generation happens to be live, which is the
    exact failure the binding exists to prevent.
    """
    try:
        payload = await read_json_object(request, allow_empty=True)
    except StrictJsonError:
        # Present but unreadable body (including a duplicate
        # expected id) refuses fail-closed; only absent is legacy.
        return None, error_response(
            status=400,
            message="Тело запроса отмены должно быть JSON-объектом.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if payload is None:
        return None, None
    if "expected_stream_id" not in payload:
        return None, None
    expected = payload["expected_stream_id"]
    if not isinstance(expected, str) or not expected.strip():
        return None, error_response(
            status=400,
            message="expected_stream_id должен быть непустой строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    return expected.strip(), None


def _tool_continue_decision(
    decision: dict[str, JSONValue] | None,
) -> tuple[str, str, dict[str, JSONValue]] | None:
    """(decision_id, continuation_id, resume_payload) for a tool-approval
    decision, whatever its status; None for anything else."""
    if not isinstance(decision, dict):
        return None
    context = decision.get("context")
    context = context if isinstance(context, dict) else {}
    payload = context.get("resume_payload")
    payload = payload if isinstance(payload, dict) else {}
    identity = payload.get("continuation_id")
    decision_id = decision.get("id")
    if (
        context.get("source_endpoint") == "chat.tool_continue"
        and isinstance(identity, str)
        and isinstance(decision_id, str)
    ):
        return decision_id, identity, payload
    return None


def _durable_auto_payload(
    decision: dict[str, JSONValue] | None,
) -> tuple[dict[str, JSONValue], str] | None:
    """(resume_payload, durable_run_id) for a durable Auto pause.

    Presence of the reserved field is enough to forbid the legacy
    local-only cleanup: a malformed id yields an empty run id and the
    caller refuses typed instead of claiming a cancellation.
    """
    tool_decision = _tool_continue_decision(decision)
    if tool_decision is None:
        return None
    payload = tool_decision[2]
    if payload.get("execution_mode") != "auto" or "durable_run_id" not in payload:
        return None
    raw = payload.get("durable_run_id")
    return payload, raw.strip() if isinstance(raw, str) else ""


def _decision_cancel_response(session_id: str) -> web.Response:
    """The decision-branch cancel answer, first cancel and repeats alike.

    No generation ran, so no host STOP was attempted. The workflow
    fact is left untouched: a previous attempted settlement stays
    authoritative.
    """
    response = json_response(
        {
            "session_id": session_id,
            "stream_id": None,
            "cancelled": True,
            "run_stop": {
                **not_attempted(None, REASON_NO_BOUND_RUN).to_payload(),
                "stream_id": None,
            },
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


def _decision_cancel_cleanup_done(decision: dict[str, JSONValue]) -> bool:
    """True only when the cancel cleanup for this decision completed.

    ``rejected`` alone is not that proof: the transition lands in
    memory before persistence and is not rolled back on a persist
    failure (UIHub), and the approval cancel / auto drain run after
    it -- a failure anywhere there leaves a rejected decision whose
    pending approval was never cancelled. The marker is written
    only after the cleanup, so an idempotent repeat answer keyed on
    it never confirms a cancellation that did not happen.
    """
    context = decision.get("context")
    return isinstance(context, dict) and context.get("cancel_cleanup_completed") is True


async def _complete_decision_cancel_cleanup(
    request: web.Request,
    *,
    hub: UIHub,
    session_id: str,
    decision: dict[str, JSONValue],
    principal_id: str,
    incarnation: str,
) -> bool | web.Response:
    """Run (or finish) the tool-approval cancel cleanup; mark it done.

    Caller holds the provider lock for the session, so concurrent
    cancels and the decision endpoint serialize here. Returns True
    when the current decision is this same rejected decision with
    cleanup completed; False when the decision was replaced
    meanwhile (the caller then keeps its 409); a typed refusal
    response when the session incarnation was replaced meanwhile
    (the caller answers it verbatim instead of a misleading
    generation-not-active 409). A cleanup or marker
    failure propagates: the repeat cancel retries from the
    unmarked rejected decision instead of confirming a success
    that never happened. ``cancel_chat_approval`` is itself
    identity-bound and idempotent, so completing a half-done
    cleanup does not repeat an effect.
    """
    tool_decision = _tool_continue_decision(decision)
    if tool_decision is None:
        return False
    decision_id, identity, payload = tool_decision
    if payload.get("execution_mode") == "desktop":
        outcome = await cancel_bound_local_desktop(
            request,
            hub=hub,
            session_id=session_id,
            principal_id=principal_id,
            incarnation=incarnation,
            payload=payload,
        )
        response = json_response(
            {
                "session_id": session_id,
                "stream_id": None,
                "cancelled": outcome.settled,
                "run_stop": {**outcome.to_payload(), "stream_id": None},
            },
            status=200 if outcome.settled else 409,
        )
        response.headers[UI_SESSION_HEADER] = session_id
        return response
    if _decision_cancel_cleanup_done(decision):
        return True
    # A successor installed after admission must not lend its
    # agent/approval to this cleanup: an imported copy carries the
    # same decision/continuation identity, so identity alone does
    # not tell them apart. Refuse before touching the agent; the
    # bound writes below stay the atomic gate for a successor
    # installed during the cleanup itself.
    if (
        refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
    ) is not None:
        return refusal
    provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
    agent = await provider.get_existing_for_current_task(_agent_scope(request, session_id))
    if agent is not None:
        await asyncio.to_thread(agent.cancel_chat_approval, identity)
        if payload.get("execution_mode") == "auto":
            auto_state = _normalize_auto_state(getattr(agent, "last_auto_state", None))
            if auto_state is not None:
                try:
                    await hub.set_session_workflow(
                        session_id,
                        auto_state=auto_state,
                        principal_id=principal_id,
                        expected_incarnation=incarnation,
                    )
                except SessionReplacedError:
                    return _session_replaced_response()
                except KeyError:
                    return _session_forbidden_response()
            if await _incarnation_refusal(hub, session_id, principal_id, incarnation) is None:
                await _drain_auto_progress(hub=hub, session_id=session_id, agent=agent)
    context = decision.get("context")
    marked_context = dict(context) if isinstance(context, dict) else {}
    marked_context["cancel_cleanup_completed"] = True
    marked = {**decision, "context": marked_context}
    try:
        updated, _ = await hub.transition_session_decision(
            session_id,
            expected_id=decision_id,
            expected_status="rejected",
            next_decision=marked,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except SessionReplacedError:
        return _session_replaced_response()
    if updated:
        return True
    if (
        refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
    ) is not None:
        return refusal
    current = await hub.get_session_decision(session_id)
    current_tool = _tool_continue_decision(current)
    return (
        current is not None
        and current.get("status") == "rejected"
        and current_tool is not None
        and current_tool[0] == decision_id
        and _decision_cancel_cleanup_done(current)
    )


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
    current = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if current is None:
        return _session_forbidden_response()
    if current != incarnation:
        return _session_replaced_response()
    return None


async def handle_ui_chat_cancel(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    resolved_session_id, session_error = await _resolve_ui_session_id_for_principal(
        request,
        hub,
    )
    if session_error is not None:
        return session_error
    if resolved_session_id is None:
        return _session_forbidden_response()
    # Bind to the incarnation resolve verified, before the body
    # await: a successor installed meanwhile (import takes no
    # agent lock) must not have its generation -- or its pending
    # decision below -- cancelled by this stale request, including
    # a foreign principal's successor. The token commit runs
    # inside the shared hub/registry lock section with the
    # incarnation check, so the signal itself is atomic too.
    principal_id = _request_principal_id(request) or ""
    incarnation = await hub.capture_owned_session_incarnation(resolved_session_id, principal_id)
    if incarnation is None:
        return _session_forbidden_response()
    expected_stream_id, body_error = await _read_expected_stream_id(request)
    if body_error is not None:
        return body_error

    registry: ChatCancellationRegistry = request.app["chat_cancellation_registry"]
    try:
        outcome = await hub.run_if_incarnation_current(
            resolved_session_id,
            principal_id,
            incarnation,
            lambda: registry.request_cancel_now(
                resolved_session_id,
                expected_stream_id=expected_stream_id,
            ),
        )
    except SessionReplacedError:
        return _session_replaced_response()
    except KeyError:
        return _session_forbidden_response()
    if isinstance(outcome, ActiveChatGeneration):
        # Token already committed under the lock; this closes the
        # generation's resources (idempotent via the retained
        # entry, named by the stream this request just cancelled).
        result = await registry.request_cancel(
            resolved_session_id,
            expected_stream_id=outcome.stream_id,
        )
    else:
        result = outcome
    if isinstance(result, ChatCancellationMismatch):
        # The generation on screen is not the one the server
        # holds: nothing was cancelled -- not the live generation,
        # not a pending decision, and no run_stop fact is recorded
        # or overwritten. The typed answer carries the current
        # active_generation snapshot so the tab refreshes what it
        # shows; a repeat Stop then names the generation now on
        # screen. No run_stop field: this answer claims nothing
        # about host processes.
        snapshot = result.active_generation
        response = json_response(
            {
                "session_id": resolved_session_id,
                "stream_id": None,
                "expected_stream_id": expected_stream_id,
                "cancelled": False,
                "reason_code": "generation_mismatch",
                "active_generation": (
                    {
                        "stream_id": str(snapshot["stream_id"]),
                        "cancelling": bool(snapshot["cancelling"]),
                    }
                    if snapshot is not None
                    else None
                ),
            }
        )
        response.headers[UI_SESSION_HEADER] = resolved_session_id
        return response
    if result is None:
        # Decision branch (unnamed cancel only: a named generation
        # that is gone answers mismatch above and never lands here).
        # A pending tool-approval decision is rejected and its
        # cleanup completed; a repeat cancel while that rejected
        # decision is still the current one answers the same
        # idempotent result -- the analogue of the registry's
        # retained settlement and of terminal plan cancel -- but
        # only once the cleanup is proven complete (marker on the
        # decision): a rejected decision whose cleanup never ran
        # (persist failure after the transition, decision-endpoint
        # reject) completes it here first, so the answer never
        # confirms a cancellation that did not happen, and a
        # completed cleanup is never repeated. The boundary is
        # "still current": a newer generation is answered by the
        # registry first (live, or its retained settlement), and a
        # completed newer send replaces the decision, so this
        # answer never claims a newer generation was cancelled.
        # Resolved/expired decisions were not cancelled here and
        # keep the 409 below.
        if (
            refusal := await _incarnation_refusal(
                hub, resolved_session_id, principal_id, incarnation
            )
        ) is not None:
            return refusal
        decision = await hub.get_session_decision(resolved_session_id)
        # Successor installed during the decision read itself: the
        # decision may already be the successor's (or gone), so
        # refuse before acting on it.
        if (
            refusal := await _incarnation_refusal(
                hub, resolved_session_id, principal_id, incarnation
            )
        ) is not None:
            return refusal
        tool_decision = _tool_continue_decision(decision)
        if tool_decision is not None and decision is not None:
            decision_id = tool_decision[0]
            if (
                decision.get("status") == "rejected"
                and ask_binding_payload(decision) is None
                and _durable_auto_payload(decision) is None
                and _decision_cancel_cleanup_done(decision)
                and tool_decision[2].get("execution_mode") != "desktop"
            ):
                return _decision_cancel_response(resolved_session_id)
            if decision.get("status") in {"pending", "rejected"}:
                provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
                scope = _agent_scope(request, resolved_session_id)
                async with provider.lock_for(scope):
                    if (
                        refusal := await _incarnation_refusal(
                            hub, resolved_session_id, principal_id, incarnation
                        )
                    ) is not None:
                        return refusal
                    current = await hub.get_session_decision(resolved_session_id)
                    current_tool = _tool_continue_decision(current)
                    if (
                        current is not None
                        and current_tool is not None
                        and current_tool[0] == decision_id
                    ):
                        if ask_binding_payload(current) is not None:
                            settled = await reject_bound_ask(
                                request,
                                hub=hub,
                                scope=RunScope(principal_id, resolved_session_id),
                                incarnation=incarnation,
                                decision=current,
                            )
                            if isinstance(settled, web.Response):
                                return settled
                            return _decision_cancel_response(resolved_session_id)
                        if current.get("status") == "pending":
                            rejected = _decision_with_status(
                                current, status="rejected", resolved=True
                            )
                            try:
                                updated, _ = await hub.transition_session_decision(
                                    resolved_session_id,
                                    expected_id=decision_id,
                                    expected_status="pending",
                                    next_decision=rejected,
                                    principal_id=principal_id,
                                    expected_incarnation=incarnation,
                                )
                            except SessionReplacedError:
                                return _session_replaced_response()
                            if updated:
                                current = rejected
                            else:
                                # Lost the race: a concurrent cancel
                                # (or a decision answer) transitioned
                                # first; fall through to the rejected
                                # handling below on the fresh state.
                                current = await hub.get_session_decision(resolved_session_id)
                                current_tool = _tool_continue_decision(current)
                        if (
                            current is not None
                            and current.get("status") == "rejected"
                            and current_tool is not None
                            and current_tool[0] == decision_id
                        ):
                            durable_auto = _durable_auto_payload(current)
                            if durable_auto is not None:
                                # Durable Auto: local cleanup alone is a
                                # false terminal. Revoke/record the
                                # rejection and settle the exact Run
                                # (claimed/STOP/unsettled stay typed
                                # 409) before any cancelled answer;
                                # no Agent is required after restart.
                                payload, durable_run_id = durable_auto
                                store = request.app.get("task_run_store")
                                if not durable_run_id or store is None:
                                    return error_response(
                                        status=409,
                                        message="Не удалось подтвердить остановку запуска.",
                                        error_type="server_error",
                                        code="approval_rejection_failed",
                                    )
                                try:
                                    rejection = await asyncio.to_thread(
                                        reject_stored_pause,
                                        store,
                                        RunScope(principal_id, resolved_session_id),
                                        durable_run_id,
                                    )
                                except Exception:  # noqa: BLE001 - never claim cancelled
                                    return error_response(
                                        status=409,
                                        message="Не удалось подтвердить остановку запуска.",
                                        error_type="server_error",
                                        code="approval_rejection_failed",
                                    )
                                if rejection == "claimed":
                                    return claimed_approval_rejection_response(durable_run_id)
                                refusal = await finish_auto_rejection(
                                    request,
                                    hub=hub,
                                    session_id=resolved_session_id,
                                    principal_id=principal_id,
                                    incarnation=incarnation,
                                    decision_id=decision_id,
                                    store=store,
                                    run_id=durable_run_id,
                                    payload=payload,
                                )
                                if refusal is not None:
                                    return refusal
                            cleanup = await _complete_decision_cancel_cleanup(
                                request,
                                hub=hub,
                                session_id=resolved_session_id,
                                decision=current,
                                principal_id=principal_id,
                                incarnation=incarnation,
                            )
                            if isinstance(cleanup, web.Response):
                                return cleanup
                            if cleanup:
                                return _decision_cancel_response(resolved_session_id)
    if result is None:
        return error_response(
            status=409,
            message="В этой сессии нет активной генерации.",
            error_type="invalid_request_error",
            code="chat_generation_not_active",
        )
    admission = result.generation.run_binding.desktop_admission
    if admission is not None:
        if (
            admission.run.scope != RunScope(principal_id, resolved_session_id)
            or admission.session_incarnation != incarnation
        ):
            return _session_replaced_response()
        try:
            admission.store.request_run_stop(principal_id, admission.run.task_run_id)
        except (ValueError, RuntimeError, sqlite3.Error):
            return error_response(
                status=409,
                message="Local Desktop STOP unavailable.",
                error_type="server_error",
                code="desktop_stop_unconfirmed",
            )
    for _close_error in result.close_errors:
        log_event(
            logger,
            logging.WARNING,
            "chat.provider_close_failed",
            "Provider resource close failed during chat cancellation",
            component="ui_chat",
            state="failed",
            reason_code="provider_close_failed",
            **correlation_fields(session_id=resolved_session_id),
        )
    try:
        await asyncio.wait_for(result.generation.finished.wait(), timeout=10)
    except TimeoutError:
        return error_response(
            status=504,
            message="Генерация не подтвердила остановку вовремя.",
            error_type="timeout_error",
            code="chat_cancellation_timeout",
        )

    # The generation is settled; the run's host processes are a separate
    # fact. Their typed settlement rides beside ``cancelled`` so an
    # unconfirmed kill is visible to the caller instead of being
    # replaced by an unconditional success.
    run_stop = await _cancel_run_stop(request, result.generation)
    # The fact names its generation inside the payload too: a tab
    # restoring the warning from workflow/resync binds it to this
    # stream and drops it when a truly newer stream is observed,
    # even when the newer claim published no workflow reset.
    run_stop_payload = {
        **run_stop.to_payload(),
        "stream_id": result.generation.stream_id,
    }
    if run_stop.attempted:
        # Record the typed settlement as session workflow state so
        # resync and a second tab restore it (SSE session.workflow);
        # a not-attempted answer must not erase a previous fact. The
        # bridge answer can arrive after a newer generation started
        # (this generation settled and freed the session first): then
        # the settlement is this cancel's answer only and must not
        # become the newer generation's workflow fact.
        try:
            recorded = await hub.record_run_stop(
                resolved_session_id,
                generation_id=result.generation.stream_id,
                run_stop=run_stop_payload,
                principal_id=principal_id,
                expected_incarnation=incarnation,
            )
        except (SessionReplacedError, KeyError):
            # A successor owns the id now: this generation's
            # settlement is the answer only, never the successor's
            # workflow fact (an imported copy could carry the same
            # run_stop generation claim).
            recorded = False
        if not recorded:
            log_event(
                logger,
                logging.INFO,
                "chat.stop_settlement_late",
                "Late run STOP settlement for a superseded generation "
                "not recorded as current workflow state",
                component="ui_chat",
                state="superseded",
                reason_code="late_settlement",
                **correlation_fields(session_id=resolved_session_id, run_id=run_stop.run_id),
            )
    response = json_response(
        {
            "session_id": resolved_session_id,
            "stream_id": result.generation.stream_id,
            "cancelled": True,
            "run_stop": run_stop_payload,
        }
    )
    response.headers[UI_SESSION_HEADER] = resolved_session_id
    return response


async def handle_ui_send_resume(
    request: web.Request,
    *,
    payload: dict[str, JSONValue],
    lane: MessageLane,
    bypass_root_gate: bool,
    durable_request_key: str | None = None,
    root_context: tuple[str, dict[str, str], str] | None = None,
    expected_session_id: str | None = None,
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> web.Response:
    return await _handle_ui_send_impl(
        request,
        payload=dict(payload),
        lane=lane,
        bypass_root_gate=bypass_root_gate,
        idempotency_enabled=False,
        durable_request_key=durable_request_key,
        root_context=root_context,
        expected_session_id=expected_session_id,
        principal_id=principal_id,
        expected_incarnation=expected_incarnation,
    )


async def handle_ui_approval_continue(
    request: web.Request,
    *,
    session_id: str,
    resume_payload: dict[str, object],
    desktop_scope: DesktopApprovalScope | None = None,
    choice: str = "approve_once",
    request_cancellation: asyncio.Event | None = None,
    user_auth_choice: UserAuthChoice | None = None,
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> dict[str, JSONValue]:
    """Continue a paused approval, bound to the answered incarnation.

    The decision handler captures the owned incarnation at
    ownership and threads it in explicitly: the session id alone
    does not name an incarnation, and import replace/merge-
    overwrite (which takes no agent lock) can install a successor
    carrying an identical mode/model/messages/decision copy in
    any await window of this delegate. Every hub mutation and
    publication below therefore verifies principal+incarnation
    atomically under the hub lock, snapshot reads are sandwich-
    checked, and external effects (agent creation, grants, rules,
    the resume itself) recheck it at admission. A pre-commit
    refusal starts, mutates and publishes nothing of the
    successor and recreates no absent id; it answers through the
    decision handler's final bound transition as 409
    session_replaced for an own successor and 404
    session_not_found for a foreign or absent one. An effect
    already committed on the captured incarnation is reported
    without successor state and without inviting a duplicate
    answer; a foreign/absent successor at the final writes
    answers 404 there.
    """
    try:
        return await _handle_ui_approval_continue_impl(
            request,
            session_id=session_id,
            resume_payload=resume_payload,
            desktop_scope=desktop_scope,
            choice=choice,
            request_cancellation=request_cancellation,
            user_auth_choice=user_auth_choice,
            principal_id=principal_id,
            expected_incarnation=expected_incarnation,
        )
    except _IncarnationRefusal as refusal:
        return {
            "ok": False,
            "error": (
                "session_replaced" if refusal.response.status == 409 else "session_not_found"
            ),
            "resume_started": False,
        }


async def _handle_ui_approval_continue_impl(
    request: web.Request,
    *,
    session_id: str,
    resume_payload: dict[str, object],
    desktop_scope: DesktopApprovalScope | None = None,
    choice: str = "approve_once",
    request_cancellation: asyncio.Event | None = None,
    user_auth_choice: UserAuthChoice | None = None,
    principal_id: str | None = None,
    expected_incarnation: str | None = None,
) -> dict[str, JSONValue]:
    def not_started(code: str, details: dict[str, JSONValue] | None = None) -> dict[str, JSONValue]:
        result: dict[str, JSONValue] = {
            "ok": False,
            "error": code,
            "resume_started": False,
        }
        if details is not None:
            result["details"] = details
        return result

    identity = resume_payload.get("continuation_id")
    parent = resume_payload.get("user_message_id")
    if not isinstance(identity, str) or not isinstance(parent, str):
        return not_started("approval_continuation_unavailable")
    hub: UIHub = request.app["ui_hub"]
    bound_principal_id = principal_id or _request_principal_id(request) or ""

    async def _recheck() -> None:
        """Refuse typed if the captured incarnation was replaced."""
        if expected_incarnation is None:
            return
        current = await hub.capture_owned_session_incarnation(session_id, bound_principal_id)
        if current is None:
            raise _IncarnationRefusal(_session_not_found_response())
        if current != expected_incarnation:
            raise _IncarnationRefusal(_session_replaced_response())

    async def _bound(awaitable: Awaitable[_BoundResult]) -> _BoundResult:
        """Await an incarnation-bound hub mutation, typed refusal."""
        try:
            return await awaitable
        except SessionReplacedError:
            raise _IncarnationRefusal(_session_replaced_response()) from None
        except KeyError:
            raise _IncarnationRefusal(_session_not_found_response()) from None

    async def _bound_committed(awaitable: Awaitable[object]) -> bool:
        """Bound final write after the resume effect committed.

        A successor refuses the write (nothing of it is mutated
        or published, an absent id is not recreated) but not the
        committed result: the decision handler reports it to an
        own successor and answers a foreign/absent one 404 at
        its final bound transition.
        """
        try:
            await awaitable
        except (SessionReplacedError, KeyError):
            return False
        return True

    async def _sandwich(awaitable: Awaitable[_BoundResult]) -> _BoundResult:
        """Read sandwich-checked against replacement (no leak)."""
        try:
            await _recheck()
        except _IncarnationRefusal:
            close = getattr(awaitable, "close", None)
            if callable(close):
                close()
            raise
        value = await awaitable
        await _recheck()
        return value

    # Admission: the delegate was entered for the incarnation the
    # decision handler captured at ownership; a successor already
    # installed refuses before any snapshot lends itself.
    await _recheck()
    workflow = await _sandwich(hub.get_session_workflow(session_id))
    mode = resume_payload.get("execution_mode", "ask")
    if mode not in {"ask", "desktop", "auto"} or workflow.get("mode") != mode:
        return not_started("approval_continuation_unavailable")
    if mode == "auto":
        # A diagnostic grant is process-local and this narrow Web capability
        # does not support approval continuation. Do not recover its enrolled
        # run through a generic factory or resolve ambient credentials first.
        run_id = resume_payload.get("durable_run_id")
        if isinstance(run_id, str):
            store = cast(TaskRunStore, request.app["task_run_store"])
            try:
                status = store.run_provider_budget_status(
                    RunScope(bound_principal_id, session_id), run_id
                )
            except (LookupError, RunConflictError, RunStopError):
                return not_started("approval_continuation_unavailable")
            if status.get("status") != "not_enrolled":
                return not_started("diagnostic_binding_unavailable")
    canonical_desktop = mode == "desktop"
    if canonical_desktop and (
        _require_owner(request) is not None
        or expected_incarnation is None
        or not isinstance(resume_payload.get("desktop_run_id"), str)
        or not isinstance(resume_payload.get("desktop_attempt_id"), str)
        or "durable_run_id" in resume_payload
        or hub.connected_project_pin_now(bound_principal_id, session_id) is not None
    ):
        return not_started("approval_continuation_unavailable")
    selected = await _sandwich(hub.get_session_model(session_id))
    if selected != resume_payload.get("selected_model_snapshot"):
        return not_started("approval_continuation_unavailable")
    selected_provider = selected.get("provider") if isinstance(selected, dict) else None
    if isinstance(selected_provider, str) and await plan_quota_is_locked(
        hub, bound_principal_id, selected_provider
    ):
        return not_started(
            PLAN_QUOTA_LOCKED_CODE,
            details=plan_quota_locked_details(selected_provider),
        )
    messages = await _sandwich(hub.get_messages(session_id, lane="chat"))
    if not any(
        message.get("message_id") == parent and message.get("role") == "user"
        for message in messages
    ):
        return not_started("approval_continuation_unavailable")
    session_root = await _sandwich(_workspace_root_for_session(hub, session_id))
    if str(session_root) != resume_payload.get("workspace_root_snapshot"):
        return not_started("approval_continuation_unavailable")
    provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
    agent = await _sandwich(
        provider.get_existing_for_current_task(_agent_scope(request, session_id))
    )
    if agent is None:
        # After a real restart no Agent exists for this session yet. The decision
        # names a durable run, which is what it continues, so the scoped Agent is
        # created for it rather than the resume being refused outright.
        durable_run_id = resume_payload.get("durable_run_id")
        if mode != "auto" or not isinstance(durable_run_id, str):
            return not_started("approval_continuation_unavailable")
        restart_config = await _sandwich(
            cast(RuntimeModelResolverProtocol, request.app["runtime_model_resolver"]).resolve_main(
                session_id
            )
        )
        if restart_config is None:
            return not_started("approval_continuation_unavailable")
        # Creating the scoped Agent is an external effect of the
        # stale answer: admit it only on the captured incarnation,
        # and refuse if a successor landed while it was created.
        await _recheck()
        agent = await provider.get_for_current_task(
            _agent_scope(request, session_id), restart_config
        )
        await _recheck()
    lock = _agent_lock_for_request(request, session_id)
    if lock.locked():
        return not_started("chat_generation_in_progress")
    registry: ChatCancellationRegistry = request.app["chat_cancellation_registry"]
    stream_id = uuid.uuid4().hex
    worker: asyncio.Task[AgentResponse] | None = None
    created_rule: DesktopApprovalRule | None = None
    started = False
    scope = _agent_scope(request, session_id)
    session_store = request.app["session_store"]
    persistent_store: DesktopPolicyStore = request.app["desktop_policy_store"]
    try:
        if expected_incarnation is None:
            generation = await registry.start(session_id=session_id, stream_id=stream_id)
        else:
            # Registration bound to the captured incarnation
            # atomically under the shared hub/registry lock: a
            # successor installed meanwhile gets no generation
            # registered under its id by this stale continue.
            generation = await _bound(
                hub.run_if_incarnation_current(
                    session_id,
                    bound_principal_id,
                    expected_incarnation,
                    lambda: registry.start_now(session_id=session_id, stream_id=stream_id),
                )
            )
    except ChatGenerationAlreadyActive:
        return not_started("chat_generation_in_progress")
    # The try opens immediately after start: attach and the run-stop
    # claim below can both fail (e.g. a SQLite write error while
    # clearing the previous settlement), and no failure after start
    # may leave the generation registered — the session would stay
    # busy forever and cancel would never see ``finished`` set.
    try:
        # Review #362 P2 (Codex): a continuation is its own generation. It
        # needs the same run binding as a normal send — the paused run's
        # identity is resumed, and the original send already detached its
        # sink — otherwise cancel answers no_bound_run and never stops it.
        await _recheck()
        attach_run_sink = getattr(agent, "attach_generation_run_sink", None)
        if callable(attach_run_sink):
            attach_run_sink(generation.run_binding)
        # Same supersede rule as a fresh send: this generation replaces the
        # previous run-stop settlement in the session workflow and bars a
        # late settlement of the previous generation from recording.
        await _bound(
            hub.claim_run_stop_generation(
                session_id,
                generation.stream_id,
                principal_id=bound_principal_id,
                expected_incarnation=expected_incarnation,
            )
        )
        async with lock:
            current_workflow = await _sandwich(hub.get_session_workflow(session_id))
            current_model = await _sandwich(hub.get_session_model(session_id))
            current_root = await _sandwich(_workspace_root_for_session(hub, session_id))
            current_messages = await _sandwich(hub.get_messages(session_id, lane="chat"))
            current_users = [m for m in current_messages if m.get("role") == "user"]
            if (
                current_workflow.get("mode") != mode
                or current_model != selected
                or current_root != session_root
                or not current_users
                or current_users[-1].get("message_id") != parent
                or generation.token.is_set()
                or (request_cancellation is not None and request_cancellation.is_set())
            ):
                return not_started("approval_continuation_unavailable")
            # E05-T05: the process that paused the run may be gone. When it is,
            # the pause is named by its durable run id and everything else comes
            # from the run's own record — no in-memory continuation is consulted.
            run_store: TaskRunStore = request.app["task_run_store"]
            run_scope = RunScope(scope.principal_id, session_id)
            restart_run_id: str | None = None
            restart_expected = mode == "auto" and agent.last_approval_request is None
            if restart_expected:
                candidate = resume_payload.get("durable_run_id")
                restart_run_id = candidate if isinstance(candidate, str) else None
                if restart_run_id is None:
                    return not_started("approval_continuation_unavailable")
            resolver = cast(RuntimeModelResolverProtocol, request.app["runtime_model_resolver"])
            selected_config = await _sandwich(resolver.resolve_main(session_id))
            if selected_config is None:
                return not_started("approval_continuation_unavailable")
            source = resume_payload.get("source_request")
            source_web_search = (
                source.get("web_search")
                if isinstance(source, dict)
                else resume_payload.get("execution_web_search")
            ) is True
            expected_config = _inception_runtime_config_for_lane(selected_config, "chat")
            if source_web_search:
                expected_config = replace(expected_config, web_search_enabled=True)
            await _recheck()
            try:
                _require_scoped_provider_access(request, selected_config.provider, selected_config)
                await _validate_chatgpt_plan_grant(request, selected_config.provider)
                await _recheck()
                if restart_run_id is None:
                    agent.validate_chat_approval_model(
                        identity,
                        expected_config,
                        _resolve_provider_api_key(
                            selected_config.provider,
                            access=_key_access_for_request(request),
                            purpose="chat",
                            embedded_api_key=selected_config.api_key,
                        ),
                    )
            except ProviderKeyDelegationRequired:
                # Retryable once delegation is restored; the decision
                # layer restores pending for this code.
                return not_started(ProviderKeyDelegationRequired.code)
            except (ChatApprovalUnavailable, ChatGPTPlanError, ValueError, PermissionError):
                return not_started("approval_continuation_unavailable")
            resume_security = None
            accepted_categories = await _sandwich(session_store.get_categories(scope))
            if mode in {"ask", "auto"} or canonical_desktop:
                resume_security = await _sandwich(
                    _load_effective_session_security(hub=hub, session_id=session_id)
                )
                try:
                    if restart_run_id is None:
                        agent.validate_chat_approval_security(
                            identity,
                            fingerprint_json_payload(
                                {"tools": resume_security[0], "policy": resume_security[1]}
                            ),
                            accepted_categories,
                        )
                except ChatApprovalUnavailable as exc:
                    return not_started(str(exc))
            # Apply only snapshots read on the captured
            # incarnation: refetching workflow/root/security by id
            # here could lend a successor's state to this agent.
            apply_security = resume_security
            if apply_security is None:
                apply_security = await _sandwich(
                    _load_effective_session_security(hub=hub, session_id=session_id)
                )
            await _recheck()
            await _apply_agent_runtime_state(
                agent=agent,
                hub=hub,
                session_id=session_id,
                security_snapshot=apply_security,
                workspace_root_snapshot=session_root,
                workflow_snapshot=current_workflow,
            )
            await _recheck()
            accepted_run: TaskRun | None = None
            desktop_decision_version: int | None = None
            if restart_run_id is not None:
                # The run is named by its durable record; the store enforces
                # ownership, so a run of another principal or session is
                # unreadable and the resume never starts.
                try:
                    accepted_run = run_store.get(run_scope, restart_run_id)
                except LookupError:
                    return not_started("approval_continuation_unavailable")
                # A restarted run is in recovery until its pause is proven and
                # claimed by the resume itself; refusing that state would refuse
                # every real restart.
                if (
                    accepted_run.state not in {RunState.RUNNING, RunState.RECOVERY_REQUIRED}
                    or accepted_run.scope != run_scope
                ):
                    return not_started("approval_continuation_unavailable")
            elif canonical_desktop:
                try:
                    assert expected_incarnation is not None
                    accepted_run = agent.chat_approval_run(
                        identity, expected_incarnation=expected_incarnation
                    )
                    if (
                        accepted_run is None
                        or accepted_run.scope != run_scope
                        or accepted_run.state != RunState.RUNNING
                        or resume_payload.get("desktop_run_id") != accepted_run.task_run_id
                        or resume_payload.get("desktop_attempt_id") != accepted_run.attempt_id
                        or run_store.get(run_scope, accepted_run.task_run_id) != accepted_run
                        or run_store.run_stop_requested(
                            run_scope.principal_id, accepted_run.task_run_id
                        )
                        or not run_store.desktop_live_run_ready(
                            accepted_run, session_incarnation=expected_incarnation
                        )
                        or run_store.desktop_local_settlement(
                            accepted_run, session_incarnation=expected_incarnation
                        ).state
                        != "pending"
                    ):
                        return not_started("approval_continuation_unavailable")
                    fact = run_store.desktop_local_settlement(
                        accepted_run, session_incarnation=expected_incarnation
                    )
                    if fact.decision_identity != identity:
                        return not_started("approval_continuation_unavailable")
                    desktop_decision_version = fact.decision_version
                    generation.run_binding.bind_desktop(
                        DesktopRunAdmission(run_store, accepted_run, expected_incarnation)
                    )
                except (ChatApprovalUnavailable, LookupError, RunConflictError):
                    return not_started("approval_continuation_unavailable")
            elif mode in {"ask", "auto"}:
                try:
                    agent.validate_chat_approval(identity)
                    accepted_run = agent.chat_approval_run(
                        identity,
                        expected_incarnation=expected_incarnation if mode == "ask" else None,
                    )
                    if (
                        accepted_run is None
                        or (
                            mode == "ask"
                            and (
                                "durable_run_id" in resume_payload
                                or (
                                    "canonical_run_id" in resume_payload
                                    and resume_payload["canonical_run_id"]
                                    != accepted_run.task_run_id
                                )
                            )
                        )
                        or accepted_run.scope != run_scope
                        or accepted_run.state != RunState.RUNNING
                        or run_store.get(run_scope, accepted_run.task_run_id) != accepted_run
                        or (
                            mode == "ask"
                            and (
                                run_store.run_stop_requested(
                                    run_scope.principal_id, accepted_run.task_run_id
                                )
                                or not run_store.run_targets_reconciled(
                                    run_scope, accepted_run.task_run_id
                                )
                            )
                        )
                    ):
                        return not_started("approval_continuation_unavailable")
                except (ChatApprovalUnavailable, LookupError):
                    return not_started("approval_continuation_unavailable")
            else:
                try:
                    agent.validate_chat_approval(identity)
                except ChatApprovalUnavailable as exc:
                    return not_started(str(exc))
            user_auth_pause = None
            if restart_run_id is None:
                pause_reader = getattr(agent, "chat_user_auth_request", None)
                try:
                    user_auth_pause = pause_reader(identity) if callable(pause_reader) else None
                except ChatApprovalUnavailable as exc:
                    return not_started(str(exc))
            if (user_auth_pause is not None) != (user_auth_choice is not None):
                # Пауза на вход продолжается только «Готово»/retry, approval — только approval.
                return not_started("approval_continuation_unavailable")
            if mode == "desktop":
                principal_id = _request_principal_id(request)
                if principal_id is None:
                    return not_started("approval_continuation_unavailable")
                if user_auth_choice is None:
                    if desktop_scope is None:
                        return not_started("approval_continuation_unavailable")
                    try:
                        created_rule = DesktopApprovalRule.create(
                            effect="allow",
                            scope=desktop_scope,
                            source="persistent"
                            if choice == "always_allow"
                            else "session"
                            if choice == "approve_session"
                            else "once",
                            subject_principal_id=principal_id,
                            description="Approved from Desktop UI",
                        )
                        # Rule creation is a grant effect of the
                        # answered decision: the synchronous stores
                        # commit atomically with the incarnation
                        # check under the hub lock, the async session
                        # store is rechecked around and cleaned up by
                        # the outer finally on refusal.
                        if choice == "always_allow":
                            if expected_incarnation is None:
                                persistent_store.add_rule(created_rule)
                            else:
                                await _bound(
                                    hub.run_if_incarnation_current(
                                        session_id,
                                        bound_principal_id,
                                        expected_incarnation,
                                        lambda: persistent_store.add_rule(created_rule),
                                    )
                                )
                        elif choice == "approve_once":
                            if expected_incarnation is None:
                                agent.add_chat_approval_rule(identity, created_rule)
                            else:
                                await _bound(
                                    hub.run_if_incarnation_current(
                                        session_id,
                                        bound_principal_id,
                                        expected_incarnation,
                                        lambda: agent.add_chat_approval_rule(
                                            identity, created_rule
                                        ),
                                    )
                                )
                        else:
                            await _recheck()
                            await session_store.add_desktop_rule(scope, created_rule)
                            await _recheck()
                    except (ApprovalStoreCapacityError, DesktopApprovalCapacityError):
                        raise
                    except ValueError:
                        return not_started("invalid_desktop_approval_scope")
                # E02-T04 rework: актуальные Desktop rules перечитываются перед
                # любым продолжением, включая «Готово»/retry ручного входа:
                # явные ask/deny, добавленные во время паузы, действуют.
                # Создание approval rule для user-auth по-прежнему пропускается.
                desktop_rules = await _sandwich(session_store.get_desktop_rules(scope))
                agent.set_desktop_policy_context(desktop_rules, principal_id)
            added_categories: set[ApprovalCategory] = set()
            try:
                categories = set(accepted_categories)
                current_categories = await _sandwich(session_store.get_categories(scope))
                if current_categories != accepted_categories:
                    return not_started("approval_continuation_unavailable")
                if restart_run_id is not None and choice == "approve_session":
                    # A restarted run has no in-memory approval: the shown decision
                    # is not bound to this pause version, so a session-wide grant
                    # could authorise a different operation than the user saw.
                    # E05-T06 owns that binding; until then the restart path is
                    # fail-closed and only a single approval is accepted.
                    return not_started("approval_session_grant_unavailable")
                if (
                    mode in {"ask", "auto"}
                    and choice == "approve_session"
                    and agent.last_approval_request is not None
                ):
                    session_categories = set(agent.last_approval_request.required_categories)
                    added_categories = session_categories - categories
                    await _recheck()
                    await session_store.approve(scope, session_categories)
                    await _recheck()
                    categories.update(session_categories)
                await _recheck()
                agent.set_session_context(session_id, categories)
                if restart_run_id is not None:
                    resume_call = partial(
                        agent.resume_restarted_auto_run,
                        restart_run_id,
                        store=run_store,
                        cancellation_token=generation.token,
                    )
                elif user_auth_choice is not None:
                    resume_call = partial(
                        agent.resume_chat_user_auth,
                        identity,
                        user_auth_choice,
                        cancellation_token=generation.token,
                    )
                else:
                    resume_call = partial(
                        agent.resume_chat_approval,
                        identity,
                        cancellation_token=generation.token,
                    )
                if await plan_quota_is_locked(hub, bound_principal_id, selected_config.provider):
                    return not_started(
                        PLAN_QUOTA_LOCKED_CODE,
                        details=plan_quota_locked_details(selected_config.provider),
                    )
                # The resume itself is the committed effect:
                # admit it only on the captured incarnation. A
                # successor landing after this point receives no
                # hub mutation or publication from the result
                # (bound final writes below).
                await _recheck()
                if (
                    mode == "ask"
                    and accepted_run is not None
                    and (
                        run_store.run_stop_requested(
                            run_scope.principal_id, accepted_run.task_run_id
                        )
                        or run_store.get(run_scope, accepted_run.task_run_id) != accepted_run
                        or not run_store.run_targets_reconciled(run_scope, accepted_run.task_run_id)
                    )
                ):
                    return not_started("approval_continuation_unavailable")
                if canonical_desktop and (
                    accepted_run is None
                    or expected_incarnation is None
                    or not run_store.desktop_live_run_ready(
                        accepted_run, session_incarnation=expected_incarnation
                    )
                ):
                    return not_started("approval_continuation_unavailable")
                with workspace_root_context(session_root):
                    if mode == "auto":
                        source_digest = resume_payload.get("auto_source_digest")
                        if (
                            not isinstance(source_digest, str)
                            or expected_incarnation is None
                            or accepted_run is None
                        ):
                            return not_started("approval_continuation_unavailable")

                        def enqueue_if_current(
                            proof: ResolvedAutoGoal | None,
                        ) -> asyncio.Task[AgentResponse]:
                            try:
                                stopped = run_store.run_stop_requested(
                                    run_scope.principal_id, accepted_run.task_run_id
                                )
                                current_run = run_store.get(run_scope, accepted_run.task_run_id)
                                continuation = run_store.run_state(
                                    run_scope, accepted_run.task_run_id
                                ).continuation
                            except (LookupError, RuntimeError, ValueError, sqlite3.Error) as exc:
                                raise MessageHistoryConflictError(
                                    "Auto source unavailable"
                                ) from exc
                            if (
                                generation.token.is_set()
                                or (
                                    request_cancellation is not None
                                    and request_cancellation.is_set()
                                )
                                or stopped
                                or current_run != accepted_run
                            ):
                                raise MessageHistoryConflictError("Auto source unavailable")
                            if continuation is not None and continuation.goal_reference is not None:
                                if (
                                    proof is None
                                    or proof.reference != continuation.goal_reference
                                    or user_auth_choice is not None
                                ):
                                    raise MessageHistoryConflictError("Auto source unavailable")
                                if restart_run_id is not None:
                                    bound_resume = partial(resume_call, goal_proof=proof)
                                else:
                                    bound_resume = partial(resume_call, auto_goal_proof=proof)
                                return asyncio.create_task(asyncio.to_thread(bound_resume))
                            return asyncio.create_task(asyncio.to_thread(resume_call))

                        try:
                            worker = await _bound(
                                hub.claim_auto_approval_source(
                                    session_id,
                                    bound_principal_id,
                                    expected_incarnation,
                                    parent,
                                    source_digest,
                                    (accepted_run.task_run_id, accepted_run.attempt_id),
                                    enqueue_if_current,
                                    stream_id=generation.stream_id,
                                )
                            )
                        except MessageHistoryConflictError:
                            return not_started("approval_continuation_unavailable")
                    else:
                        worker = asyncio.create_task(asyncio.to_thread(resume_call))
                resume_finished = asyncio.Event()
                resume_progress = asyncio.create_task(
                    _publish_auto_progress_while(
                        hub=hub,
                        session_id=session_id,
                        agent=agent,
                        stop_event=resume_finished,
                        principal_id=bound_principal_id,
                        expected_incarnation=expected_incarnation,
                    )
                )
                try:
                    response = await asyncio.shield(worker)
                    started = True
                except asyncio.CancelledError:
                    generation.token.set()
                    try:
                        await asyncio.shield(worker)
                    except ChatApprovalUnavailable:
                        raise
                    else:
                        started = True
                    raise
                except ChatApprovalUnavailable as exc:
                    return not_started(str(exc))
                finally:
                    resume_finished.set()
                    await asyncio.gather(resume_progress, return_exceptions=True)
                    await _drain_live_computer_events(
                        hub=hub,
                        session_id=session_id,
                        agent=agent,
                        principal_id=bound_principal_id,
                        expected_incarnation=expected_incarnation,
                    )
                started = True
                resume_cancelled = generation.token.is_set() or (
                    request_cancellation is not None and request_cancellation.is_set()
                )
                resume_typed_error = (
                    _verified_auto_typed_error(response, selected_config.provider)
                    if mode == "auto"
                    else _typed_error_payload(response.failure.typed_error)
                    if response.failure is not None
                    else None
                )
                await record_plan_quota_outcome(
                    hub,
                    bound_principal_id,
                    selected_config.provider,
                    typed_error=(
                        None if mode == "auto" and resume_cancelled else resume_typed_error
                    ),
                    proven_success=proven_provider_success(
                        response,
                        cancelled=resume_cancelled,
                    ),
                )
                if mode == "desktop":
                    await session_store.remove_desktop_rules(
                        scope, set(agent.drain_consumed_desktop_rule_ids())
                    )
                if mode == "auto":
                    auto_state = _normalize_auto_state(getattr(agent, "last_auto_state", None))
                    if auto_state is not None:
                        await _bound_committed(
                            hub.set_session_workflow(
                                session_id,
                                auto_state=auto_state,
                                principal_id=bound_principal_id,
                                expected_incarnation=expected_incarnation,
                            )
                        )
                    await _drain_auto_progress(
                        hub=hub,
                        session_id=session_id,
                        agent=agent,
                        principal_id=bound_principal_id,
                        expected_incarnation=expected_incarnation,
                    )
                result_recorded = True
                submit_run = (
                    response.task_run
                    if restart_run_id is not None and response.task_run is not None
                    else accepted_run
                )
                if (
                    submit_run is not None
                    and response.runtime_result is not None
                    and canonical_desktop
                    and (
                        expected_incarnation is None
                        or run_store.desktop_local_settlement(
                            submit_run, session_incarnation=expected_incarnation
                        ).state
                        != "confirmed"
                    )
                ):
                    result_recorded = False
                    submit_run = None
                if submit_run is not None and response.runtime_result is not None:
                    # A restart claim already moved the run to RUNNING in its own
                    # write, so the result goes to the run row that claim returned;
                    # the pre-claim snapshot would be a stale version.
                    producer_report = response.producer_report()
                    try:
                        settled_run = run_store.submit_result(
                            run_scope,
                            submit_run.task_run_id,
                            expected_version=submit_run.version,
                            report=producer_report,
                            reason_code="approval_result_submitted",
                        )
                        if mode == "auto" and expected_incarnation is not None:
                            await hub.clear_terminal_auto_pointer(
                                session_id,
                                bound_principal_id,
                                expected_incarnation,
                                settled_run,
                            )
                    except RunConflictError:
                        # The row moved under the claim, and a RUNNING revision
                        # does not prove it belongs to this execution. Never write
                        # the report onto another revision: report it as
                        # unrecorded and keep the decision consumed.
                        result_recorded = False
                text, report = _project_agent_response(response)
                approval = _serialize_approval_request(agent.last_approval_request)
                next_decision: dict[str, JSONValue] | None = None
                next_payload: dict[str, JSONValue] | None = None
                if approval is not None:
                    next_payload = dict(agent.last_approval_resume_payload or {})
                    next_payload.pop("canonical_run_id", None)
                    next_payload["workspace_root_snapshot"] = str(session_root)
                    next_payload["user_message_id"] = parent
                    next_payload["selected_model_snapshot"] = selected
                    next_payload["execution_web_search"] = source_web_search
                    if mode == "auto":
                        next_payload.pop("auto_source_digest", None)
                        # The next pause is the same already-bound original.
                        bound_source_digest = resume_payload.get("auto_source_digest")
                        if isinstance(bound_source_digest, str):
                            next_payload["auto_source_digest"] = bound_source_digest
                    next_decision = _build_ui_approval_decision(
                        approval_request=approval,
                        session_id=session_id,
                        source_endpoint="chat.tool_continue",
                        resume_payload=next_payload,
                        trace_id=None,
                        workflow_context=_decision_workflow_context(
                            mode=str(mode), active_plan=None, active_task=None
                        ),
                    )
                if (
                    next_decision is not None
                    and (mode in {"ask", "auto"} or canonical_desktop)
                    and resume_security is not None
                    and getattr(agent, "last_approval_source_endpoint", None)
                    == "chat.tool_continue"
                ):
                    # A pause created by this resume must carry the same security
                    # binding a fresh chat pause gets, or the next live approval
                    # of the same run would be refused as unbound.
                    bind_run = response.task_run if response.task_run is not None else accepted_run
                    pending_payload = agent.last_approval_resume_payload
                    next_identity = (
                        pending_payload.get("continuation_id")
                        if isinstance(pending_payload, dict)
                        else None
                    )
                    if bind_run is not None and isinstance(next_identity, str):
                        # The pause wrote its own row: bind that current version.
                        bind_run = run_store.get(run_scope, bind_run.task_run_id)
                        try:
                            agent.bind_chat_approval_run(
                                next_identity,
                                bind_run,
                                # The pause is created after this resume applied
                                # its categories, including a session grant.
                                approved_categories=set(categories),
                                session_incarnation=expected_incarnation
                                if mode in {"ask", "desktop"}
                                else None,
                                security_fingerprint=fingerprint_json_payload(
                                    {
                                        "tools": resume_security[0],
                                        "policy": resume_security[1],
                                    }
                                ),
                            )
                            if canonical_desktop and next_payload is not None:
                                assert (
                                    expected_incarnation is not None
                                    and desktop_decision_version is not None
                                )
                                run_store.bind_desktop_decision(
                                    bind_run,
                                    session_incarnation=expected_incarnation,
                                    identity=next_identity,
                                    expected_previous=identity,
                                    expected_version=desktop_decision_version,
                                )
                                next_payload["desktop_run_id"] = bind_run.task_run_id
                                next_payload["desktop_attempt_id"] = bind_run.attempt_id
                            if mode == "ask" and next_payload is not None and expected_incarnation:
                                _publish_ask_run_binding(
                                    next_payload, agent, run_store, bind_run, expected_incarnation
                                )
                        except ChatApprovalUnavailable as exc:
                            # The pause stays usable for this answer; a later
                            # approval of it will be refused, as before.
                            log_event(
                                logger,
                                logging.WARNING,
                                "chat.approval_pause_unbound",
                                "Chat approval pause left unbound",
                                component="ui_chat",
                                state="unbound",
                                reason_code="approval_pause_unbound",
                                exc=exc,
                                **correlation_fields(session_id=session_id),
                            )
                user_auth = _serialize_user_auth_request(
                    getattr(agent, "last_user_auth_request", None)
                )
                if next_decision is None and user_auth is not None:
                    # Явный retry открыл новую попытку входа: снова NEEDS_USER_AUTH.
                    retry_payload = dict(agent.last_approval_resume_payload or {})
                    if (
                        canonical_desktop
                        and accepted_run is not None
                        and expected_incarnation is not None
                        and resume_security is not None
                    ):
                        retry_identity = retry_payload.get("continuation_id")
                        if isinstance(retry_identity, str):
                            agent.bind_chat_approval_run(
                                retry_identity,
                                accepted_run,
                                session_incarnation=expected_incarnation,
                                approved_categories=set(categories),
                                security_fingerprint=fingerprint_json_payload(
                                    {"tools": resume_security[0], "policy": resume_security[1]}
                                ),
                            )
                            assert desktop_decision_version is not None
                            run_store.bind_desktop_decision(
                                accepted_run,
                                session_incarnation=expected_incarnation,
                                identity=retry_identity,
                                expected_previous=identity,
                                expected_version=desktop_decision_version,
                            )
                            retry_payload["desktop_run_id"] = accepted_run.task_run_id
                            retry_payload["desktop_attempt_id"] = accepted_run.attempt_id
                    retry_payload["workspace_root_snapshot"] = str(session_root)
                    retry_payload["user_message_id"] = parent
                    retry_payload["selected_model_snapshot"] = selected
                    retry_payload["execution_web_search"] = source_web_search
                    next_decision = _build_ui_user_auth_decision(
                        user_auth_request=user_auth,
                        session_id=session_id,
                        resume_payload=retry_payload,
                        trace_id=None,
                        workflow_context=_decision_workflow_context(
                            mode=str(mode), active_plan=None, active_task=None
                        ),
                    )
                # Stream before append, like the normal send path: clients
                # apply message.append immediately, so appending first
                # would show the final and then a transient copy of it.
                await _publish_chat_stream_from_text(
                    hub,
                    session_id=session_id,
                    stream_id=stream_id,
                    content=text,
                    lane="chat",
                    principal_id=bound_principal_id,
                    expected_incarnation=expected_incarnation,
                )
                await _bound_committed(
                    hub.append_message(
                        session_id,
                        hub.create_message(
                            role="assistant",
                            content=text,
                            lane="chat",
                            parent_user_message_id=parent,
                        ),
                        lane="chat",
                        principal_id=bound_principal_id,
                        expected_incarnation=expected_incarnation,
                    )
                )
                await _bound_committed(
                    hub.set_session_output(
                        session_id,
                        text,
                        principal_id=bound_principal_id,
                        expected_incarnation=expected_incarnation,
                    )
                )
                if next_decision is not None:
                    await _bound_committed(
                        hub.set_session_decision(
                            session_id,
                            next_decision,
                            principal_id=bound_principal_id,
                            expected_incarnation=expected_incarnation,
                        )
                    )
                result: dict[str, JSONValue] = {
                    "ok": result_recorded,
                    "source_endpoint": "chat.tool_continue",
                    "resume_started": True,
                    "data": {
                        "status_code": 200,
                        "output": text,
                        "decision": next_decision,
                        "mwv_report": report,
                        "generation_error": response.failure.code
                        if response.failure is not None
                        else None,
                        "typed_error": resume_typed_error,
                    },
                }
                if not result_recorded:
                    # The action ran; only its result is missing. The decision was
                    # already resolved above, so the UI must not ask to approve the
                    # same operation again.
                    result["error"] = "run_result_unrecorded"
                    result["result_recorded"] = False
                return result
            finally:
                if added_categories and not started:
                    categories = await session_store.revoke(scope, added_categories)
                    agent.set_session_context(session_id, categories)
    except (ApprovalStoreCapacityError, DesktopApprovalCapacityError):
        increment_metric("request_resource_denials_total", reason="approval_limit")
        return not_started("approval_capacity_exceeded")
    finally:
        try:
            if created_rule is not None and not started:
                if created_rule.source == "persistent":
                    persistent_store.remove_rule(created_rule.rule_id)
                else:
                    await session_store.remove_desktop_rules(scope, {created_rule.rule_id})
        finally:
            try:
                detach_run_sink = getattr(agent, "detach_generation_run_sink", None)
                if callable(detach_run_sink):
                    detach_run_sink()
            finally:
                await registry.finish(generation)
                # Bound snapshot: a successor installed meanwhile
                # gets no generation publication from this stale
                # continue, and an absent id is not recreated.
                try:
                    await hub.publish_generation_snapshot(
                        session_id,
                        principal_id=bound_principal_id,
                        expected_incarnation=expected_incarnation,
                    )
                except (SessionReplacedError, KeyError):
                    pass
