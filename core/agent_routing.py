from __future__ import annotations

# ruff: noqa: F401
import asyncio
import json
import uuid
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from config.model_store import MODEL_CONFIG_PATH, load_fallback_route_configs
from config.system_prompts import THINKING_PROMPT
from core.agent_response import (
    AgentResponse,
    LocalResponseOutcome,
    ResponseFailure,
    ResponseProduced,
    RuntimeResult,
)
from core.approval_policy import ApprovalRequired
from core.decision.handler import DecisionContext
from core.decision.memory_save import build_memory_save_packet
from core.mwv.models import StopReasonCode
from core.provider_error import (
    RouteFallback,
    classify_exception,
    failure_code_and_message,
    is_provider_exception,
    typed_error_from_ui_dict,
)
from core.run_outcome import TerminalReason, VerificationOutcome
from core.skills.index import SkillMatchDecision
from core.tool_loop import (
    AgentToolLoop,
    AgentToolLoopResult,
    GenerationRequestView,
    GenerationTransformResult,
    ToolLoopExecutionError,
)
from core.user_auth import UserAuthRequest, UserAuthRequired
from llm.brain_factory import create_brain
from llm.cancellation import GenerationCancelled, cancellation_requested
from llm.context_transform import ContextTransformError
from llm.context_wiring import ProductionContext, build_production_context, log_context_summary
from llm.prompt_budget import PromptBudgetSample, probe_request_chars
from llm.route_contract import FallbackPolicy
from llm.stream_model import Done, Error, StreamEvent, TextDelta, Usage
from llm.types import LLMResult, ToolSpec, WebSearchEvidence
from shared.models import JSONValue, LLMMessage, ToolRequest, ToolResult
from shared.tool_capture import CaptureBinding
from tools.tool_registry import ExecutionMode

if TYPE_CHECKING:
    import logging

    from config.memory_config import MemoryConfig
    from core.approval_policy import ApprovalRequest
    from core.auto_preset import AutoRunOutcome
    from core.decision.handler import DecisionHandler
    from core.decision.models import DecisionPacket
    from core.desktop_runtime import DesktopRunOutcome, DesktopRuntime
    from core.mwv.models import VerificationResult
    from core.provider_error import RouteChange
    from core.rule_engine import PolicyApplication
    from core.run_contract import RunBudget
    from core.skills.index import SkillIndex, SkillMatch, SkillResolution
    from core.tool_gateway import ToolGateway
    from core.tracer import Tracer
    from llm.brain_base import Brain
    from llm.types import ModelConfig
    from tools.tool_registry import ToolRegistry


def _text_response_events(
    text: str,
    *,
    runtime_result: RuntimeResult | None = None,
    route_change: RouteChange | None = None,
) -> Iterator[StreamEvent]:
    if text:
        yield TextDelta(text=text)
    yield ResponseProduced(
        AgentResponse(text, runtime_result=runtime_result, route_change=route_change)
    )
    yield Done()


def _ordinary_chat_result(
    result: AgentToolLoopResult | LLMResult, web: WebSearchEvidence, blocked: str | None
) -> bool:
    return (
        blocked is None
        and not web.requested
        and not web.executed
        and not web.tool_call_seen
        and not result.tool_calls
        and bool(result.text.strip())
        and (
            not isinstance(result, AgentToolLoopResult)
            or (not result.error and not result.cancelled)
        )
    )


def _tool_stream_observations(
    events: Generator[StreamEvent, None, AgentToolLoopResult],
) -> Generator[StreamEvent, None, AgentToolLoopResult]:
    """Tool-loop Done не завершает внешний Agent stream до response projection."""
    try:
        while True:
            try:
                event = next(events)
            except StopIteration as stopped:
                if not isinstance(stopped.value, AgentToolLoopResult):
                    raise TypeError("tool stream requires AgentToolLoopResult") from stopped
                return stopped.value
            if not isinstance(event, Done):
                yield event
    finally:
        events.close()


class AgentRoutingMixin:
    if TYPE_CHECKING:
        tracer: Tracer
        logger: logging.Logger
        tools_enabled: dict[str, bool]
        tool_registry: ToolRegistry
        skill_index: SkillIndex | None
        decision_handler: DecisionHandler
        memory_config: MemoryConfig
        short_term: list[LLMMessage]
        main_config: ModelConfig | None
        _last_skill_match: SkillMatch | None
        _active_desktop_run_id: str | None

        def _bind_generation_run(self, run_id: str | None) -> None: ...

        desktop_runtime: DesktopRuntime
        last_plan_summary: str | None
        last_execution_summary: str | None

        def _should_record_in_history(self, user_input: str) -> bool: ...
        def _append_short_term(
            self,
            messages: list[LLMMessage],
            *,
            history: list[LLMMessage] | None = None,
        ) -> None: ...
        def _reset_approval_state(
            self, *, cancel_runtime: bool = True, revoke_grant: bool = True
        ) -> None: ...
        def _capture_chat_approval(
            self,
            exc: ApprovalRequired | UserAuthRequired,
            raw_input: str,
            *,
            policy_application: PolicyApplication | None = None,
            web_evidence: WebSearchEvidence | None = None,
            record_in_history: bool = False,
        ) -> None: ...

        last_approval_source_endpoint: str | None
        last_approval_resume_payload: dict[str, JSONValue] | None

        def _reset_workspace_diffs(self) -> None: ...
        def handle_tool_command(self, command: str) -> str: ...
        def handle_auto_command(
            self,
            goal: str,
            *,
            skill_resolution: SkillResolution | None = None,
            capture_binding: CaptureBinding | None = None,
        ) -> AutoRunOutcome: ...
        def is_explicit_memory_request(self, text: str) -> bool: ...
        def build_memory_save_preview(
            self,
            text: str,
            *,
            source_kind: str,
            source_id: str | None = None,
            lang_hint: str | None = None,
        ) -> dict[str, JSONValue]: ...
        def _log_chat_interaction(
            self,
            raw_input: str,
            response_text: str,
            *,
            retrieved_memory_ids: list[str] | None = None,
            applied_policy_ids: list[str] | None = None,
        ) -> str: ...
        def _handle_approval_required(
            self,
            request: ApprovalRequest,
            *,
            raw_input: str,
            record_in_history: bool = False,
            command_lane: bool = False,
            source_endpoint: str | None = None,
            resume_payload: dict[str, JSONValue] | None = None,
        ) -> str: ...
        def _handle_user_auth_required(
            self,
            request: UserAuthRequest,
            *,
            raw_input: str,
            record_in_history: bool = False,
        ) -> str: ...
        def _handle_decision_packet(
            self,
            packet: DecisionPacket,
            *,
            raw_input: str,
            record_in_history: bool,
        ) -> str: ...
        def _record_unknown_inbox(
            self, user_input: str, decision: SkillMatchDecision | None
        ) -> None: ...
        def _record_unknown_skill_candidate(
            self,
            user_input: str,
            decision: SkillMatchDecision | None,
        ) -> None: ...
        def _apply_policies(self, user_input: str) -> PolicyApplication: ...
        def _build_context_messages(
            self,
            short_term: list[LLMMessage],
            user_input: str,
        ) -> list[LLMMessage]: ...
        def _append_policy_instructions(
            self,
            messages: list[LLMMessage],
            policy_application: PolicyApplication,
        ) -> list[LLMMessage]: ...
        def _get_main_brain(self) -> Brain: ...
        def _review_answer(self, raw_answer: str) -> str: ...
        def _call_tool_logged(
            self,
            raw_input: str,
            request: ToolRequest,
            *,
            safe_mode_override: bool | None = None,
            confirmed_decision: bool = False,
            run_mode: ExecutionMode | None = None,
        ) -> ToolResult: ...
        def _build_tool_gateway(
            self,
            *,
            pre_call: Callable[[ToolRequest], object | None] | None = None,
            post_call: Callable[[ToolRequest, ToolResult, object | None], None] | None = None,
            safe_mode_override: bool | None = None,
            confirmed_decision: bool = False,
            budget: RunBudget | None = None,
            run_mode: ExecutionMode | None = None,
            stop_store: object | None = None,
            stop_run_id: str | None = None,
        ) -> ToolGateway: ...
        def _append_report_block(
            self,
            content: str,
            *,
            route: str,
            trace_id: str | None,
            attempts: tuple[int, int] | None,
            verifier: VerificationResult | None,
            next_steps: list[str] | None,
            stop_reason_code: StopReasonCode | None,
            plan_summary: str | None = None,
            execution_summary: str | None = None,
            skill: dict[str, JSONValue] | None = None,
        ) -> str: ...
        def _inc_metric(self, metric_key: str) -> None: ...
        def _format_stop_response(
            self,
            *,
            what: str,
            why: str,
            next_steps: list[str],
            stop_reason_code: StopReasonCode,
            route: str,
            trace_id: str | None = None,
            attempts: tuple[int, int] | None = None,
            verifier: VerificationResult | None = None,
            plan_summary: str | None = None,
            execution_summary: str | None = None,
            skill: dict[str, JSONValue] | None = None,
        ) -> str: ...

    _last_user_input: str | None
    last_reasoning: str | None
    last_stream_response_raw: str | None
    _WEB_CLAIM_MARKERS = (
        "проверил в интернете",
        "нашёл в сети",
        "нашел в сети",
        "according to web",
        "search found",
        "i checked",
    )

    def _route_fallback(self) -> RouteFallback | None:
        """Явный fallback из конфига; без списка — None, без угадывания."""
        config = self.main_config
        if config is None:
            return None
        if (
            getattr(self, "_external_brain", None) is not None
            or getattr(self, "_brain_manager", None) is not None
        ):
            return None
        path_value = getattr(self, "model_config_path", None)
        path = Path(path_value) if path_value is not None else MODEL_CONFIG_PATH
        try:
            routes = load_fallback_route_configs(path)
            policy = FallbackPolicy(routes=tuple(routes))
        except (ValueError, OSError) as exc:
            logger = getattr(self, "logger", None)
            if logger is not None:
                logger.warning("Fallback routes unavailable: %s", type(exc).__name__)
            return None
        if not policy.enabled:
            return None
        return RouteFallback(
            brain=self._get_main_brain(),
            config=config,
            policy=policy,
            brain_factory=self._build_fallback_brain,
        )

    def _build_fallback_brain(self, route: ModelConfig) -> Brain | None:
        if (
            getattr(self, "_external_brain", None) is not None
            or getattr(self, "_brain_manager", None) is not None
        ):
            return None
        main_config = self.main_config
        api_key_provider = None
        api_key = route.api_key
        if main_config is not None and route.provider == main_config.provider:
            api_key_provider = getattr(self, "_main_api_key_provider", None)
            if api_key_provider is not None:
                api_key = None
            elif api_key is None:
                api_key = getattr(self, "main_api_key", None)
        return create_brain(
            route,
            api_key=api_key,
            api_key_provider=api_key_provider,
            principal=getattr(self, "user_id", None),
        )

    def _provider_error_parts(
        self,
        exc: Exception,
        *,
        result: AgentToolLoopResult | None = None,
    ) -> tuple[Exception, str, str, dict[str, object] | None]:
        cause = exc
        if isinstance(exc, ToolLoopExecutionError):
            if result is None:
                result = exc.result
            cause = exc.cause
        provider = self.main_config.provider if self.main_config is not None else "unknown"
        loop_typed = (
            typed_error_from_ui_dict(result.typed_error)
            if result is not None and result.typed_error is not None
            else None
        )
        typed = (
            loop_typed if loop_typed is not None else classify_exception(cause, provider=provider)
        )
        code, message = failure_code_and_message(cause, typed)
        typed_ui = typed.to_ui_dict() if is_provider_exception(cause) else None
        return cause, code, message, typed_ui

    def respond(
        self, messages: list[LLMMessage], *, auto_capture: CaptureBinding | None = None
    ) -> AgentResponse:
        if not messages:
            return AgentResponse("[Пустое сообщение]")

        last_content = messages[-1].content.strip()
        self._last_user_input = last_content
        record_in_history = self._should_record_in_history(last_content)
        outcome: AutoRunOutcome | None = None
        try:
            if record_in_history:
                self._append_short_term(messages)
            self.tracer.log("user_input", last_content)
            if (last_content.split() or [""])[0].lower() in {"/end-session", "/end_session"}:
                return AgentResponse(self.handle_tool_command(last_content))
            self._reset_approval_state()
            self.last_reasoning = None
            self._reset_workspace_diffs()

            if last_content.startswith("/"):
                return AgentResponse(self.handle_tool_command(last_content))

            runtime_mode = getattr(self, "runtime_mode", "ask")
            if self.is_explicit_memory_request(last_content):
                preview = self.build_memory_save_preview(
                    last_content,
                    source_kind="chat.explicit_remember",
                )
                claims = preview.get("claims")
                if isinstance(claims, list) and claims:
                    return AgentResponse(
                        self._handle_decision_packet(
                            build_memory_save_packet(preview),
                            raw_input=last_content,
                            record_in_history=record_in_history,
                        ),
                        runtime_result=LocalResponseOutcome("memory"),
                    )
                response = "Не удалось выделить изменения для Memory."
                self._log_chat_interaction(raw_input=last_content, response_text=response)
                if record_in_history:
                    self._append_short_term([LLMMessage(role="assistant", content=response)])
                return AgentResponse(response, runtime_result=LocalResponseOutcome("memory"))

            if runtime_mode == "ask":
                return self._run_chat_response(messages, last_content, record_in_history)
            if runtime_mode == "auto":
                skill_decision, skill_resolution = self._resolve_skill_run(last_content)
                if skill_decision and skill_decision.status == "deprecated":
                    response = self._format_skill_block(skill_decision)
                    self._log_chat_interaction(raw_input=last_content, response_text=response)
                    if record_in_history:
                        self._append_short_term([LLMMessage(role="assistant", content=response)])
                    return AgentResponse(
                        response, runtime_result=LocalResponseOutcome("skill_blocked")
                    )
                decision_packet = self.decision_handler.evaluate(
                    DecisionContext(
                        user_input=last_content,
                        route="auto",
                        routing_reason="auto_skill_match",
                        skill_decision=skill_decision,
                    ),
                )
                if decision_packet is not None:
                    return AgentResponse(
                        self._handle_decision_packet(
                            decision_packet,
                            raw_input=last_content,
                            record_in_history=record_in_history,
                        ),
                        runtime_result=LocalResponseOutcome("decision_required"),
                    )
                outcome = self.handle_auto_command(
                    last_content,
                    skill_resolution=skill_resolution,
                    **({"capture_binding": auto_capture} if auto_capture is not None else {}),
                )
                result = outcome.text
                self._log_chat_interaction(raw_input=last_content, response_text=result)
                if record_in_history:
                    self._append_short_term([LLMMessage(role="assistant", content=result)])
                return AgentResponse(
                    result,
                    runtime_result=outcome,
                    route_change=outcome.route_change,
                )
            if runtime_mode == "desktop":
                return self._run_desktop_response(messages, last_content, record_in_history)

            # E01-T08: legacy classifier/MWV routing удалён. Любой режим
            # кроме ask/auto/desktop — fail-closed в обычный chat loop:
            # skill-решение берётся напрямую из SkillIndex, MWV нет.
            skill_decision = (
                self.skill_index.match_decision(last_content)
                if self.skill_index is not None
                else None
            )
            self._apply_skill_decision(skill_decision)
            self.tracer.log(
                "routing_decision",
                "chat",
                {"reason": "chat_fallback", "flags": []},
            )
            if skill_decision is not None and skill_decision.status == "deprecated":
                response = self._format_skill_block(skill_decision)
                self._log_chat_interaction(raw_input=last_content, response_text=response)
                if record_in_history:
                    self._append_short_term([LLMMessage(role="assistant", content=response)])
                return AgentResponse(response)
            decision_packet = self.decision_handler.evaluate(
                DecisionContext(
                    user_input=last_content,
                    route="chat",
                    routing_reason="chat_fallback",
                    risk_flags=[],
                    skill_decision=skill_decision,
                ),
            )
            if decision_packet is not None:
                return AgentResponse(
                    self._handle_decision_packet(
                        decision_packet,
                        raw_input=last_content,
                        record_in_history=record_in_history,
                    )
                )
            return self._run_chat_response(messages, last_content, record_in_history)
        except UserAuthRequired as exc:
            self._capture_chat_approval(exc, last_content, record_in_history=record_in_history)
            return AgentResponse(
                self._handle_user_auth_required(
                    exc.request, raw_input=last_content, record_in_history=record_in_history
                )
            )
        except ApprovalRequired as exc:
            self._capture_chat_approval(exc, last_content, record_in_history=record_in_history)
            return AgentResponse(
                self._handle_approval_required(
                    exc.request,
                    source_endpoint=self.last_approval_source_endpoint,
                    resume_payload=self.last_approval_resume_payload,
                    raw_input=last_content,
                    record_in_history=record_in_history,
                )
            )
        except Exception as exc:
            self.logger.exception("Agent.respond error: %s", exc)
            self.tracer.log("error", f"Ошибка Agent.respond: {exc}")
            loop_result = exc.result if isinstance(exc, ToolLoopExecutionError) else None
            _cause, error_code, visible_message, typed = self._provider_error_parts(
                exc, result=loop_result
            )
            error_text = f"[{visible_message}]"
            try:
                self._log_chat_interaction(raw_input=last_content, response_text=error_text)
            except Exception as log_exc:  # noqa: BLE001
                self.logger.error("Ошибка записи InteractionLog: %s", log_exc)
            if record_in_history:
                self._append_short_term([LLMMessage(role="assistant", content=error_text)])
            return AgentResponse(
                error_text,
                outcome,
                failure=ResponseFailure(error_code, visible_message, typed_error=typed),
                route_change=loop_result.route_change if loop_result is not None else None,
            )

    def respond_stream(
        self,
        messages: list[LLMMessage],
        cancellation_token: asyncio.Event | None = None,
        *,
        auto_capture: CaptureBinding | None = None,
    ) -> Iterator[StreamEvent]:
        if cancellation_requested(cancellation_token):
            yield Done(finish_reason="cancelled")
            return
        if not messages:
            self.last_stream_response_raw = "[Пустое сообщение]"
            yield from _text_response_events("[Пустое сообщение]")
            return

        last_content = messages[-1].content.strip()
        self._last_user_input = last_content
        record_in_history = self._should_record_in_history(last_content)
        self.last_stream_response_raw = None
        outcome: AutoRunOutcome | None = None
        try:
            if record_in_history:
                self._append_short_term(messages)
            self.tracer.log("user_input", last_content)
            if (last_content.split() or [""])[0].lower() in {"/end-session", "/end_session"}:
                result = self.handle_tool_command(last_content)
                self.last_stream_response_raw = result
                yield from _text_response_events(result)
                return
            self._reset_approval_state()
            self.last_reasoning = None
            self._reset_workspace_diffs()

            if last_content.startswith("/"):
                result = self.handle_tool_command(last_content)
                self.last_stream_response_raw = result
                yield from _text_response_events(result)
                return

            runtime_mode = getattr(self, "runtime_mode", "ask")
            if self.is_explicit_memory_request(last_content):
                preview = self.build_memory_save_preview(
                    last_content,
                    source_kind="chat.explicit_remember",
                )
                claims = preview.get("claims")
                if isinstance(claims, list) and claims:
                    response = self._handle_decision_packet(
                        build_memory_save_packet(preview),
                        raw_input=last_content,
                        record_in_history=record_in_history,
                    )
                else:
                    response = "Не удалось выделить изменения для Memory."
                    self._log_chat_interaction(raw_input=last_content, response_text=response)
                    if record_in_history:
                        self._append_short_term([LLMMessage(role="assistant", content=response)])
                self.last_stream_response_raw = response
                yield from _text_response_events(
                    response, runtime_result=LocalResponseOutcome("memory")
                )
                return

            if runtime_mode == "ask":
                yield from self._run_chat_response_stream(
                    messages,
                    last_content,
                    record_in_history,
                    cancellation_token,
                )
                return
            if runtime_mode == "auto":
                skill_decision, skill_resolution = self._resolve_skill_run(last_content)
                if skill_decision and skill_decision.status == "deprecated":
                    response = self._format_skill_block(skill_decision)
                    self.last_stream_response_raw = response
                    yield from _text_response_events(
                        response, runtime_result=LocalResponseOutcome("skill_blocked")
                    )
                    return
                decision_packet = self.decision_handler.evaluate(
                    DecisionContext(
                        user_input=last_content,
                        route="auto",
                        routing_reason="auto_skill_match",
                        skill_decision=skill_decision,
                    ),
                )
                if decision_packet is not None:
                    response = self._handle_decision_packet(
                        decision_packet,
                        raw_input=last_content,
                        record_in_history=record_in_history,
                    )
                    self.last_stream_response_raw = response
                    yield from _text_response_events(
                        response, runtime_result=LocalResponseOutcome("decision_required")
                    )
                    return
                outcome = self.handle_auto_command(
                    last_content,
                    skill_resolution=skill_resolution,
                    **({"capture_binding": auto_capture} if auto_capture is not None else {}),
                )
                response = outcome.text
                self.last_stream_response_raw = response
                yield from _text_response_events(
                    response,
                    runtime_result=outcome,
                    route_change=outcome.route_change,
                )
                return
            if runtime_mode == "desktop":
                desktop_response = self._run_desktop_response(
                    messages,
                    last_content,
                    record_in_history,
                    cancellation_token=cancellation_token,
                )
                self.last_stream_response_raw = desktop_response.text
                if desktop_response.failure is not None:
                    yield Error(
                        code=desktop_response.failure.code, message=desktop_response.failure.message
                    )
                if desktop_response.text:
                    yield TextDelta(text=desktop_response.text)
                yield ResponseProduced(desktop_response)
                yield Done(
                    finish_reason="error" if desktop_response.failure is not None else "stop"
                )
                return

            # E01-T08: legacy classifier/MWV routing удалён (см. respond):
            # fail-closed в обычный chat loop, skill — напрямую из SkillIndex.
            skill_decision = (
                self.skill_index.match_decision(last_content)
                if self.skill_index is not None
                else None
            )
            self._apply_skill_decision(skill_decision)
            self.tracer.log(
                "routing_decision",
                "chat",
                {"reason": "chat_fallback", "flags": []},
            )
            if skill_decision is not None and skill_decision.status == "deprecated":
                response = self._format_skill_block(skill_decision)
                self.last_stream_response_raw = response
                yield from _text_response_events(response)
                return

            decision_packet = self.decision_handler.evaluate(
                DecisionContext(
                    user_input=last_content,
                    route="chat",
                    routing_reason="chat_fallback",
                    risk_flags=[],
                    skill_decision=skill_decision,
                ),
            )
            if decision_packet is not None:
                response = self._handle_decision_packet(
                    decision_packet,
                    raw_input=last_content,
                    record_in_history=record_in_history,
                )
                self.last_stream_response_raw = response
                yield from _text_response_events(response)
                return

            yield from self._run_chat_response_stream(
                messages,
                last_content,
                record_in_history,
                cancellation_token,
            )
        except UserAuthRequired as exc:
            self._capture_chat_approval(exc, last_content, record_in_history=record_in_history)
            response = self._handle_user_auth_required(
                exc.request, raw_input=last_content, record_in_history=record_in_history
            )
            self.last_stream_response_raw = response
            yield from _text_response_events(response)
        except ApprovalRequired as exc:
            self._capture_chat_approval(exc, last_content, record_in_history=record_in_history)
            response = self._handle_approval_required(
                exc.request,
                source_endpoint=self.last_approval_source_endpoint,
                resume_payload=self.last_approval_resume_payload,
                raw_input=last_content,
                record_in_history=record_in_history,
            )
            self.last_stream_response_raw = response
            yield from _text_response_events(response)
        except Exception as exc:
            self.logger.exception("Agent.respond_stream error: %s", exc)
            self.tracer.log("error", f"Ошибка Agent.respond_stream: {exc}")
            loop_result = exc.result if isinstance(exc, ToolLoopExecutionError) else None
            _cause, error_code, visible_message, typed = self._provider_error_parts(
                exc, result=loop_result
            )
            error_text = f"[{visible_message}]"
            self.last_stream_response_raw = error_text
            yield Error(
                message=visible_message,
                code=error_code,
                typed_error=cast("dict[str, JSONValue] | None", typed),
            )
            yield ResponseProduced(
                AgentResponse(
                    error_text,
                    outcome,
                    failure=ResponseFailure(error_code, visible_message, typed_error=typed),
                    route_change=(loop_result.route_change if loop_result is not None else None),
                )
            )
            yield Done(finish_reason="error")

    def _probe_prompt_budget(
        self,
        messages: list[LLMMessage],
        tool_specs_fn: Callable[[], list[ToolSpec]],
    ) -> None:
        """Measure-only проба полного бюджета prompt (Slice 1, E07-T01).

        Только подсчёт + tracer-событие ``prompt_budget_probe``; список
        сообщений и аргументы вызовов не меняются. System prompt модели
        в списке отсутствует (Brain инжектит его сам), поэтому его длина
        добавляется из ``main_config`` явно. Вердикт ``over_budget`` не
        выносится: достоверного источника лимита контекста модели в
        репозитории нет (K-13), ``budget_chars`` и ``output_reserve_chars``
        в событии — ``None``. Покрывает только direct-generate путь: когда
        выполняется tool loop, замер идёт по фактическому телу запроса на
        каждой итерации (``_log_prompt_budget_sample``). Любой сбой пробы
        гасится: проба никогда не ломает ответ.
        """
        try:
            # Резолв схем — внутри try: сбой registry/brain не должен
            # ломать ответ; проба гасится целиком (см. except ниже).
            tool_specs = tool_specs_fn()
            system_prompt_chars = 0
            config = self.main_config
            if config is not None:
                if config.system_prompt:
                    system_prompt_chars += len(config.system_prompt)
                if config.thinking_enabled:
                    system_prompt_chars += len(THINKING_PROMPT)
            components = probe_request_chars(
                messages,
                tool_specs,
                system_prompt_chars=system_prompt_chars,
            )
            self.tracer.log(
                "prompt_budget_probe",
                f"total_chars={components.total_chars()}",
                {
                    "system_chars": components.system_chars,
                    "memory_slots_chars": components.memory_slots_chars,
                    "history_chars": components.history_chars,
                    "tool_schemas_chars": components.tool_schemas_chars,
                    "output_reserve_chars": None,
                    "total_chars": components.total_chars(),
                    "budget_chars": None,
                    "over_budget": None,
                    "unit": "chars",
                },
            )
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Prompt budget probe failed: %s", exc)

    def _log_prompt_budget_sample(self, sample: PromptBudgetSample) -> None:
        """Записать замер фактического тела запроса tool loop (measure-only)."""
        report = sample.report
        if report is None:
            self.tracer.log(
                "prompt_budget_request",
                "unavailable",
                {
                    "iteration": sample.iteration,
                    "stream": sample.stream,
                    "unavailable_reason": sample.unavailable_reason,
                },
            )
            return
        self.tracer.log(
            "prompt_budget_request",
            f"iteration={sample.iteration} payload_chars={report.payload_chars}",
            {
                "iteration": sample.iteration,
                "stream": sample.stream,
                "payload_chars": report.payload_chars,
                "messages_chars": report.messages_chars,
                "tool_schemas_chars": report.tool_schemas_chars,
                "provider_fields_chars": report.provider_fields_chars,
                "provider_fields": list(report.provider_fields),
                "output_reserve_tokens": report.output_reserve_tokens,
                "budget_chars": report.budget_chars,
                "over_budget": report.over_budget,
                "over_by_chars": report.over_by_chars,
                "unit": report.unit,
            },
        )

    def _run_chat_response(
        self,
        messages: list[LLMMessage],
        last_content: str,
        record_in_history: bool,
    ) -> AgentResponse:
        runtime_result: AgentToolLoopResult | LLMResult | None = None
        try:
            self.tracer.log("reasoning_start", "Генерация ответа моделью")
            policy_application = self._apply_policies(last_content)
            messages_with_context = self._build_context_messages(messages, last_content)
            messages_with_context = self._append_policy_instructions(
                messages_with_context,
                policy_application,
            )
            web_evidence = self._initial_web_search_evidence()
            messages_with_context, web_evidence = self._prepare_web_search_context(
                last_content,
                messages_with_context,
                web_evidence,
            )
            # Оценочная проба (measure-only) — только для direct-generate пути.
            # Когда выполняется tool loop, каждая итерация измеряется по
            # фактическому телу запроса через ``on_before_generate``.
            if not self._chat_tool_loop_available():
                self._probe_prompt_budget(
                    messages_with_context,
                    lambda: [],
                )
            route_fallback = self._route_fallback()
            tool_loop_result = self._run_chat_tool_loop_if_available(
                messages_with_context, route_fallback=route_fallback
            )
            runtime_result = tool_loop_result
            if tool_loop_result is not None:
                if tool_loop_result.tool_calls:
                    self.tracer.log(
                        "native_tool_loop",
                        "chat read-only tool loop executed",
                        {
                            "tool_calls": len(tool_loop_result.tool_calls),
                            "iterations": tool_loop_result.iterations,
                            "tools": [item.call.name for item in tool_loop_result.tool_calls],
                        },
                    )
                web_evidence = self._merge_tool_web_search_evidence(web_evidence, tool_loop_result)
                reviewed = self._review_answer(tool_loop_result.text)
                blocked = self._web_search_block_reason(reviewed, web_evidence)
                if blocked is not None:
                    reviewed = blocked
                self.tracer.log(
                    "reasoning_end",
                    "Ответ получен через native tool loop",
                    {"reply_preview": reviewed[:120]},
                )
                return AgentResponse(
                    self._finalize_chat_response(
                        last_content=last_content,
                        record_in_history=record_in_history,
                        policy_application=policy_application,
                        response_text=reviewed,
                    ),
                    runtime_result=runtime_result,
                    ordinary_ask=_ordinary_chat_result(tool_loop_result, web_evidence, blocked),
                    route_change=tool_loop_result.route_change,
                )
            brain = self._get_main_brain()
            direct_config = self.main_config
            while True:
                try:
                    reply = brain.generate(
                        self._apply_direct_context(messages_with_context, stream=False)
                    )
                    break
                except GenerationCancelled:
                    raise
                except Exception as exc:
                    switched = (
                        route_fallback.switch(
                            exc,
                            provider=(
                                direct_config.provider if direct_config is not None else None
                            ),
                        )
                        if route_fallback is not None
                        else None
                    )
                    if switched is None:
                        raise
                    brain, direct_config = switched
            runtime_result = reply
            web_evidence = self._merge_llm_web_search_evidence(web_evidence, reply)
            reviewed = self._review_answer(reply.text)
            blocked = self._web_search_block_reason(reviewed, web_evidence)
            if blocked is not None:
                reviewed = blocked
            if self.main_config and self.main_config.thinking_enabled:
                self.last_reasoning = reply.reasoning
            self.tracer.log("reasoning_end", "Ответ получен", {"reply_preview": reviewed[:120]})
            return AgentResponse(
                self._finalize_chat_response(
                    last_content=last_content,
                    record_in_history=record_in_history,
                    policy_application=policy_application,
                    response_text=reviewed,
                ),
                runtime_result=runtime_result,
                ordinary_ask=_ordinary_chat_result(reply, web_evidence, blocked),
                route_change=(route_fallback.last_change if route_fallback is not None else None),
            )
        except ApprovalRequired as exc:
            self._capture_chat_approval(
                exc,
                last_content,
                policy_application=policy_application,
                web_evidence=web_evidence,
                record_in_history=record_in_history,
            )
            raise
        except Exception as exc:  # noqa: BLE001
            result = exc.result if isinstance(exc, ToolLoopExecutionError) else None
            if result is not None:
                runtime_result = result
            cause, code, message, typed = self._provider_error_parts(exc, result=result)
            self.logger.error("LLM error: %s", cause)
            try:
                self.tracer.log("error", f"Ошибка модели: {cause}")
            except Exception as trace_exc:  # noqa: BLE001
                self.logger.error("Ошибка записи failed response trace: %s", trace_exc)
            error_text = f"[Ошибка модели: {message}]"
            try:
                self._log_chat_interaction(raw_input=last_content, response_text=error_text)
                if record_in_history:
                    self._append_short_term([LLMMessage(role="assistant", content=error_text)])
            except Exception as log_exc:  # noqa: BLE001
                self.logger.error("Ошибка записи failed response: %s", log_exc)
            return AgentResponse(
                error_text,
                runtime_result,
                failure=ResponseFailure(code, message, typed_error=typed),
                route_change=result.route_change if result is not None else None,
            )

    def _run_desktop_response(
        self,
        messages: list[LLMMessage],
        goal: str,
        record_in_history: bool,
        *,
        cancellation_token: asyncio.Event | None = None,
    ) -> AgentResponse:
        # E02-T09: каждый desktop-run (sync и stream сходятся здесь)
        # получает свежую identity; editing-грант прошлого run не
        # наследуется. Пауза переносит её через PendingChatApproval.
        self._active_desktop_run_id = uuid.uuid4().hex
        # #362 review P1: publish the identity into the generation's
        # own binding at mint time; cancel never reads the field above.
        self._bind_generation_run(self._active_desktop_run_id)
        outcome = self.desktop_runtime.run(
            goal, messages=messages, cancellation_token=cancellation_token
        )
        return self._finalize_desktop_response(outcome, goal, record_in_history)

    def _finalize_desktop_response(
        self, outcome: DesktopRunOutcome, goal: str, record_in_history: bool
    ) -> AgentResponse:
        try:
            response = self._project_desktop_outcome(outcome)
            self._log_chat_interaction(raw_input=goal, response_text=response)
            if record_in_history:
                self._append_short_term([LLMMessage(role="assistant", content=response)])
            return AgentResponse(response, runtime_result=outcome)
        except (ApprovalRequired, UserAuthRequired):
            raise
        except Exception as exc:  # noqa: BLE001
            # Presentation не меняет execution/verifier facts и не повторяет tools.
            text = (
                "Что случилось: ошибка представления результата Desktop\n"
                f"Почему: {exc}\n"
                "Что делать дальше:\n- Проверь логи; не повторяй выполненные tools автоматически.\n"
                "MWV_REPORT_JSON="
                + json.dumps(
                    {
                        "route": "desktop",
                        "trace_id": None,
                        "stop_reason_code": StopReasonCode.MWV_INTERNAL_ERROR.value,
                    }
                )
            )
            return AgentResponse(
                text, outcome, ResponseFailure("desktop_projection_error", str(exc))
            )

    def _project_desktop_outcome(self, outcome: DesktopRunOutcome) -> str:
        self.last_plan_summary = "Desktop использовал native tool loop для host execution."
        canonical = outcome.canonical_outcome
        # E02-T06: пользовательский текст, статус верификатора и сводка
        # проверки выводятся из канонического RunOutcome, а не из
        # отдельного desktop gate результата. COMPLETED — факт остановки
        # прогона; DONE и публикацию успеха определяет только RunOutcome.
        # COMPLETED + UNVERIFIED: действие выполнено, результат не
        # подтверждён — без «Готово», без Verifier OK и без final_success.
        # Фактическая причина ошибки или отмены сохраняется в тексте
        # DesktopRuntime и здесь не переписывается.
        text = outcome.text
        report_verifier = outcome.verification
        verification_label = (
            outcome.verification.status.value
            if outcome.verification is not None
            else VerificationOutcome.NOT_APPLICABLE.value
        )
        if canonical is not None:
            report_verifier = canonical.report_verification_result(
                duration_seconds=(
                    outcome.verification.duration_seconds
                    if outcome.verification is not None
                    else 0.0
                )
            )
            verification_label = canonical.verification.outcome.value
            if canonical.ui_label == "UNVERIFIED":
                text = "Действие выполнено, результат не подтверждён"
                # E02-T06 rework round 3: известный отказ rollback
                # (неудачная очистка запущенных процессов) не должен
                # скрываться неизвестностью основного результата —
                # предупреждение с фактической причиной сохраняется
                # в пользовательской проекции.
                if outcome.cleanup_failure is not None:
                    text += f"; desktop_cleanup_failed: {outcome.cleanup_failure}"
        self.last_execution_summary = (
            f"tool_calls={len(outcome.loop_result.tool_calls)}, "
            f"iterations={outcome.loop_result.iterations}, "
            f"verification={verification_label}"
            + (f", canonical={canonical.ui_label}" if canonical is not None else "")
        )
        # E02-T06: канонический COMPLETED (включая UNVERIFIED —
        # выполненный, но неподтверждённый результат) не является
        # VERIFIER_FAILED; отсутствие подтверждения не подменяется
        # ошибкой выполнения.
        stop_reason_code = (
            None
            if (canonical is not None and canonical.terminal_reason is TerminalReason.COMPLETED)
            or (
                outcome.verification is not None
                and outcome.verification.ok
                and outcome.loop_result.error is None
            )
            else StopReasonCode.VERIFIER_FAILED
        )
        response = self._append_report_block(
            text,
            route="desktop",
            trace_id=None,
            attempts=(1, 1),
            verifier=report_verifier,
            next_steps=[],
            stop_reason_code=stop_reason_code,
            plan_summary=self.last_plan_summary,
            execution_summary=self.last_execution_summary,
        )
        return response

    def _chat_tool_loop_available(self) -> bool:
        """Будет ли sync chat выполняться через canonical tool loop."""
        brain = self._get_main_brain()
        if not brain.native_tool_capability().allowed:
            return False
        return bool(self._chat_read_tool_specs())

    def _run_chat_tool_loop_if_available(
        self,
        messages: list[LLMMessage],
        *,
        route_fallback: RouteFallback | None = None,
    ) -> AgentToolLoopResult | None:
        brain = self._get_main_brain()
        if not self._chat_tool_loop_available():
            return None
        tool_specs = self._chat_read_tool_specs()
        context = self._production_context(messages)
        try:
            result = AgentToolLoop().run(
                brain=brain,
                gateway=self._build_tool_gateway(safe_mode_override=None),
                messages=messages,
                tools=tool_specs,
                config=self.main_config,
                on_before_generate=self._log_prompt_budget_sample,
                on_generation_request=context.observe,
                transform_generation_request=context.transform,
                route_fallback=route_fallback,
            )
        finally:
            self._log_context_summary(context, "chat")
        return result

    def _chat_read_tool_specs(self) -> list[ToolSpec]:
        specs: list[ToolSpec] = []
        for name, enabled in self.tool_registry.list_tools().items():
            if not enabled:
                continue
            descriptor = self.tool_registry.get_descriptor(name)
            if descriptor is None or descriptor.capability != "read":
                continue
            if not descriptor.chat_exposed:
                continue
            if not descriptor.description and not descriptor.parameters_schema:
                continue
            specs.append(
                ToolSpec(
                    name=descriptor.name,
                    description=descriptor.description,
                    parameters_schema=dict(descriptor.parameters_schema),
                )
            )
        return specs

    def _production_context(
        self, messages: list[LLMMessage]
    ) -> ProductionContext[GenerationTransformResult]:
        """Per-run K-9/K-13 context pair for the effective route.

        Budget comes from ``main_config`` (the config passed to the
        loop); unknown/partial without a char budget stays observe-only.
        """
        return build_production_context(
            config=self.main_config,
            initial_messages=messages,
            result_factory=GenerationTransformResult,
            memory_refs=getattr(self, "last_memory_refs", ()),
        )

    def _log_context_summary(
        self, context: ProductionContext[GenerationTransformResult], route: str
    ) -> None:
        log_context_summary(self.tracer, context, route)

    def _apply_direct_context(
        self, messages: list[LLMMessage], *, stream: bool
    ) -> list[LLMMessage]:
        """Same context policy for direct-generate paths without a loop.

        Known char budget: transform or fail closed before the provider.
        Unknown/partial: observe-only, messages unchanged.
        """
        context = self._production_context(messages)
        view = GenerationRequestView(
            iteration=1, stream=stream, messages=tuple(messages), tools=None
        )
        try:
            result = context.transform(view)
        except ContextTransformError as exc:
            self._log_context_summary(context, "chat_direct")
            raise RuntimeError(f"generation_transform_failed: {exc}") from exc
        effective = list(result.messages) if result is not None else messages
        try:
            context.observe(
                GenerationRequestView(
                    iteration=1, stream=stream, messages=tuple(effective), tools=None
                )
            )
        except Exception:  # noqa: BLE001 - observer fault never blocks generation
            pass
        self._log_context_summary(context, "chat_direct")
        return effective

    def _run_chat_response_stream(
        self,
        messages: list[LLMMessage],
        last_content: str,
        record_in_history: bool,
        cancellation_token: asyncio.Event | None = None,
    ) -> Iterator[StreamEvent]:
        runtime_result: AgentToolLoopResult | LLMResult | None = None
        terminal_tool_completion = False
        try:
            self.tracer.log("reasoning_start", "Потоковая генерация ответа моделью")
            policy_application = self._apply_policies(last_content)
            messages_with_context = self._build_context_messages(messages, last_content)
            messages_with_context = self._append_policy_instructions(
                messages_with_context,
                policy_application,
            )
            web_evidence = self._initial_web_search_evidence()
            messages_with_context, web_evidence = self._prepare_web_search_context(
                last_content,
                messages_with_context,
                web_evidence,
            )
            # xai-native вызывает generate без tools — для него остаётся
            # оценочная проба. Остальные ветки идут через tool loop, где каждая
            # итерация измеряется по фактическому телу запроса.
            xai_native = web_evidence.requested and web_evidence.provider == "xai_native"
            if xai_native:
                self._probe_prompt_budget(messages_with_context, lambda: [])
            collected_text = ""
            brain = self._get_main_brain()
            route_fallback = self._route_fallback()
            if xai_native:
                if cancellation_requested(cancellation_token):
                    yield Done(finish_reason="cancelled")
                    return
                generate_cancellable = getattr(brain, "generate_cancellable", None)
                direct_config = self.main_config
                try:
                    direct_messages = self._apply_direct_context(messages_with_context, stream=True)
                    while True:
                        try:
                            if cancellation_token is not None and callable(generate_cancellable):
                                reply = generate_cancellable(
                                    direct_messages,
                                    config=direct_config,
                                    cancellation_token=cancellation_token,
                                )
                            else:
                                reply = brain.generate(direct_messages)
                            break
                        except GenerationCancelled:
                            raise
                        except Exception as exc:
                            switched = (
                                route_fallback.switch(
                                    exc,
                                    provider=(
                                        direct_config.provider
                                        if direct_config is not None
                                        else None
                                    ),
                                )
                                if route_fallback is not None
                                else None
                            )
                            if switched is None:
                                raise
                            brain, direct_config = switched
                            generate_cancellable = getattr(brain, "generate_cancellable", None)
                except GenerationCancelled:
                    yield Done(finish_reason="cancelled")
                    self.last_stream_response_raw = None
                    return
                runtime_result = reply
                if cancellation_requested(cancellation_token):
                    yield ResponseProduced(AgentResponse("", runtime_result))
                    yield Done(finish_reason="cancelled")
                    return
                web_evidence = self._merge_llm_web_search_evidence(web_evidence, reply)
                collected_text = reply.text
                blocked = self._web_search_block_reason(collected_text, web_evidence)
                if blocked is not None:
                    collected_text = blocked
                for idx in range(0, len(collected_text), 80):
                    yield TextDelta(text=collected_text[idx : idx + 80])
                if reply.usage is not None:
                    yield Usage(usage=reply.usage)
            else:
                tool_specs = self._chat_read_tool_specs() if brain.can_stream_native_tools() else []
                context = self._production_context(messages_with_context)
                try:
                    tool_loop_result = yield from _tool_stream_observations(
                        AgentToolLoop().run_stream_events(
                            brain=brain,
                            gateway=self._build_tool_gateway(safe_mode_override=None),
                            messages=messages_with_context,
                            tools=tool_specs,
                            config=self.main_config,
                            cancellation_token=cancellation_token,
                            on_before_generate=self._log_prompt_budget_sample,
                            on_generation_request=context.observe,
                            transform_generation_request=context.transform,
                            route_fallback=route_fallback,
                        )
                    )
                finally:
                    self._log_context_summary(context, "chat_stream")
                runtime_result = tool_loop_result
                if tool_loop_result.cancelled:
                    self.last_stream_response_raw = None
                    yield ResponseProduced(AgentResponse("", runtime_result))
                    yield Done(finish_reason="cancelled")
                    return
                terminal_tool_completion = tool_loop_result.provider_done
                web_evidence = self._merge_tool_web_search_evidence(web_evidence, tool_loop_result)
                collected_text = tool_loop_result.text
                if tool_loop_result.tool_calls:
                    self.tracer.log(
                        "native_tool_loop",
                        "streaming chat read-only tool loop executed",
                        {
                            "tool_calls": len(tool_loop_result.tool_calls),
                            "iterations": tool_loop_result.iterations,
                            "tools": [item.call.name for item in tool_loop_result.tool_calls],
                        },
                    )
                if tool_loop_result.error is not None:
                    error_text = f"[Ошибка модели: {tool_loop_result.error}]"
                    self._log_chat_interaction(
                        raw_input=last_content,
                        response_text=error_text,
                    )
                    self.last_stream_response_raw = error_text
                    failure = (
                        ResponseFailure(
                            tool_loop_result.error_code,
                            tool_loop_result.error,
                            typed_error=cast(
                                "dict[str, object] | None", tool_loop_result.typed_error
                            ),
                        )
                        if tool_loop_result.error_code is not None
                        else None
                    )
                    yield ResponseProduced(
                        AgentResponse(
                            error_text,
                            runtime_result,
                            failure=failure,
                            route_change=tool_loop_result.route_change,
                        )
                    )
                    yield Done(finish_reason="error")
                    return
            if cancellation_requested(cancellation_token) and not terminal_tool_completion:
                yield ResponseProduced(AgentResponse("", runtime_result))
                yield Done(finish_reason="cancelled")
                self.last_stream_response_raw = None
                return
            reviewed = self._review_answer(collected_text)
            blocked = self._web_search_block_reason(reviewed, web_evidence)
            if blocked is not None:
                reviewed = blocked
            if cancellation_requested(cancellation_token) and not terminal_tool_completion:
                yield ResponseProduced(AgentResponse("", runtime_result))
                yield Done(finish_reason="cancelled")
                self.last_stream_response_raw = None
                return
            self.tracer.log("reasoning_end", "Ответ получен", {"reply_preview": reviewed[:120]})
            response_text = self._finalize_chat_response(
                last_content=last_content,
                record_in_history=record_in_history,
                policy_application=policy_application,
                response_text=reviewed,
            )
            self.last_stream_response_raw = response_text
            yield ResponseProduced(
                AgentResponse(
                    response_text,
                    runtime_result,
                    ordinary_ask=(
                        isinstance(runtime_result, AgentToolLoopResult)
                        and runtime_result.provider_stopped
                        and _ordinary_chat_result(runtime_result, web_evidence, blocked)
                    ),
                    route_change=(
                        route_fallback.last_change if route_fallback is not None else None
                    ),
                )
            )
            yield Done()
            return
        except ApprovalRequired as exc:
            self._capture_chat_approval(
                exc,
                last_content,
                policy_application=policy_application,
                web_evidence=web_evidence,
                record_in_history=record_in_history,
            )
            raise
        except Exception as exc:  # noqa: BLE001
            result = exc.result if isinstance(exc, ToolLoopExecutionError) else None
            if result is not None:
                runtime_result = result
            cause, code, message, typed = self._provider_error_parts(exc, result=result)
            self.logger.error("Stream LLM error: %s", cause)
            try:
                self.tracer.log("error", f"Ошибка потоковой модели: {cause}")
            except Exception as trace_exc:  # noqa: BLE001
                self.logger.error("Ошибка записи failed stream trace: %s", trace_exc)
            error_text = f"[{message}]"
            self.last_stream_response_raw = error_text
            yield Error(
                message=message, code=code, typed_error=cast("dict[str, JSONValue] | None", typed)
            )
            yield ResponseProduced(
                AgentResponse(
                    error_text,
                    runtime_result,
                    failure=ResponseFailure(code, message, typed_error=typed),
                    route_change=result.route_change if result is not None else None,
                )
            )
            yield Done(finish_reason="error")

    def _initial_web_search_evidence(self) -> WebSearchEvidence:
        requested = bool(self.main_config and self.main_config.web_search_enabled)
        if not requested:
            evidence = WebSearchEvidence(requested=False, executed=False, provider="none")
            self._log_web_search_evidence(evidence)
            return evidence
        if self.main_config and self.main_config.provider == "xai":
            evidence = WebSearchEvidence(requested=True, executed=False, provider="xai_native")
            self._log_web_search_evidence(evidence)
            return evidence
        evidence = WebSearchEvidence(requested=True, executed=False, provider="local")
        self._log_web_search_evidence(evidence)
        return evidence

    def _prepare_web_search_context(
        self,
        last_content: str,
        messages_with_context: list[LLMMessage],
        evidence: WebSearchEvidence,
    ) -> tuple[list[LLMMessage], WebSearchEvidence]:
        if not evidence.requested or evidence.provider != "local":
            return messages_with_context, evidence
        return [
            *messages_with_context,
            LLMMessage(
                role="system",
                content=(
                    "Web search was explicitly enabled for this request. Use the available web "
                    "tool through native tool calling before answering. Only successful tool "
                    "results are web evidence; never claim browsing without such evidence."
                ),
            ),
        ], evidence

    def _merge_tool_web_search_evidence(
        self, existing: WebSearchEvidence, result: AgentToolLoopResult
    ) -> WebSearchEvidence:
        if existing.provider == "xai_native":
            return existing
        web_calls = [item for item in result.tool_calls if item.call.name == "web"]
        if not web_calls:
            return existing
        successful = any(
            item.result.ok
            and isinstance(output := item.result.data.get("output"), str)
            and bool(output.strip())
            for item in web_calls
        )
        evidence = WebSearchEvidence(
            requested=existing.requested,
            executed=successful,
            provider="local",
            tool_call_seen=True,
            local_result_seen=successful,
            error=None if successful else web_calls[-1].result.error or "empty web result",
        )
        self._log_web_search_evidence(evidence)
        return evidence

    def _merge_llm_web_search_evidence(
        self,
        existing: WebSearchEvidence,
        result: LLMResult,
    ) -> WebSearchEvidence:
        if not existing.requested or existing.provider != "xai_native":
            return existing
        if result.web_search_evidence is None:
            merged = WebSearchEvidence(
                requested=True,
                executed=False,
                provider="xai_native",
                error="xAI response contained no web search evidence",
            )
            self._log_web_search_evidence(merged)
            return merged
        self._log_web_search_evidence(result.web_search_evidence)
        return result.web_search_evidence

    def _web_search_block_reason(
        self,
        answer: str,
        evidence: WebSearchEvidence,
    ) -> str | None:
        if evidence.requested and not evidence.executed:
            return self._web_search_not_executed(evidence)
        if self._contains_web_claim(answer) and not evidence.executed:
            return self._web_search_not_executed(
                WebSearchEvidence(
                    requested=evidence.requested,
                    executed=False,
                    provider=evidence.provider,
                    tool_call_seen=evidence.tool_call_seen,
                    citations_count=evidence.citations_count,
                    local_result_seen=evidence.local_result_seen,
                    error="assistant claimed web access without runtime evidence",
                ),
            )
        return None

    def _contains_web_claim(self, answer: str) -> bool:
        normalized = answer.casefold()
        return any(marker in normalized for marker in self._WEB_CLAIM_MARKERS)

    def _web_search_not_executed(self, evidence: WebSearchEvidence) -> str:
        reason = evidence.error or "missing evidence"
        provider = self.main_config.provider if self.main_config else "none"
        return (
            f"web_search_not_executed: {reason}\n"
            f"provider={provider}\n"
            f"mode={evidence.provider}\n"
            f"tool_call_seen={str(evidence.tool_call_seen).lower()}\n"
            f"citations_count={evidence.citations_count}\n"
            f"local_result_seen={str(evidence.local_result_seen).lower()}"
        )

    def _log_web_search_evidence(self, evidence: WebSearchEvidence) -> None:
        provider = self.main_config.provider if self.main_config else "none"
        model = self.main_config.model if self.main_config else "none"
        self.tracer.log(
            "web_search_evidence",
            evidence.provider,
            {
                "provider": provider,
                "model": model,
                "web_required": evidence.requested,
                "web_mode": evidence.provider,
                "endpoint": "xai_responses" if evidence.provider == "xai_native" else "local_tool",
                "tools_sent": ["web_search"] if evidence.provider == "xai_native" else ["web"],
                "tool_call_seen": evidence.tool_call_seen,
                "citations_count": evidence.citations_count,
                "local_result_seen": evidence.local_result_seen,
                "error": evidence.error or "",
            },
        )

    def _finalize_chat_response(
        self,
        *,
        last_content: str,
        record_in_history: bool,
        policy_application: PolicyApplication,
        response_text: str,
    ) -> str:
        final_text = self._append_report_block(
            response_text,
            route="chat",
            trace_id=None,
            attempts=None,
            verifier=None,
            next_steps=None,
            stop_reason_code=None,
            plan_summary="План не требуется для chat-маршрута.",
            execution_summary="Ответ сформирован моделью.",
        )
        self._log_chat_interaction(
            raw_input=last_content,
            response_text=final_text,
            applied_policy_ids=policy_application.applied_policy_ids,
        )
        if record_in_history:
            self._append_short_term([LLMMessage(role="assistant", content=final_text)])
        return final_text

    def _resolve_skill_run(
        self,
        user_input: str,
    ) -> tuple[SkillMatchDecision | None, SkillResolution | None]:
        if self.skill_index is None:
            self._apply_skill_decision(None)
            return None, None
        decision = self.skill_index.match_decision(user_input)
        self._apply_skill_decision(decision)
        if decision.status != "matched" or decision.match is None:
            return decision, None
        return decision, self.skill_index.resolve_match(decision.match)

    def _apply_skill_decision(self, decision: SkillMatchDecision | None) -> None:
        self._last_skill_match = None
        if decision is None:
            self.tracer.log("skill_match", "none")
            return
        if decision.status == "matched" and decision.match is not None:
            self._last_skill_match = decision.match
            self._inc_metric("skill_match_hit")
            self.tracer.log(
                "skill_match",
                decision.match.entry.id,
                {"pattern": decision.match.pattern},
            )
            return
        if decision.status == "deprecated" and decision.match is not None:
            self._inc_metric("deprecated_count")
            self.tracer.log(
                "skill_match",
                "deprecated",
                {
                    "skill_id": decision.match.entry.id,
                    "replaced_by": decision.replaced_by or "",
                },
            )
            return
        if decision.status == "ambiguous":
            self._inc_metric("ambiguous_count")
            self.tracer.log(
                "skill_match",
                "ambiguous",
                {"candidates": [match.entry.id for match in decision.alternatives]},
            )
            return
        if decision.status == "no_match":
            self._inc_metric("skill_match_miss")
        self.tracer.log("skill_match", "none")

    def _format_skill_block(self, decision: SkillMatchDecision) -> str:
        if decision.status == "deprecated" and decision.match is not None:
            replaced = decision.replaced_by or "нет замены"
            return self._format_stop_response(
                what="Навык deprecated и заблокирован",
                why=f"skill_id={decision.match.entry.id}; replaced_by={replaced}",
                next_steps=[
                    "Укажи новый skill_id или замену.",
                    "Переформулируй запрос.",
                ],
                stop_reason_code=StopReasonCode.BLOCKED_SKILL_DEPRECATED,
                route="blocked",
                skill=self._blocked_skill_report(decision),
            )
        return "Навык не может быть применен."

    def _blocked_skill_report(
        self,
        decision: SkillMatchDecision,
    ) -> dict[str, JSONValue]:
        if decision.status == "deprecated" and decision.match is not None:
            return {
                "status": "skipped",
                "skill_id": decision.match.entry.id,
                "version": decision.match.entry.version,
                "supporting_skills": [],
                "reason": "deprecated",
            }
        return {
            "status": "skipped",
            "skill_id": None,
            "version": None,
            "supporting_skills": [],
            "reason": "unknown",
        }
