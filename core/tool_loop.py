from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import cast

from core.approval_policy import ApprovalRequest, ApprovalRequired
from core.tool_gateway import ToolGateway
from core.user_auth import UserAuthRequest, UserAuthRequired
from llm.brain_base import Brain
from llm.cancellation import GenerationCancelled, cancellation_requested
from llm.chatgpt_plan import ChatGPTPlanError
from llm.deepseek_brain import DeepSeekBrain
from llm.local_http_brain import LocalHttpBrain
from llm.prompt_budget import PromptBudgetSample, measure_provider_payload
from llm.retry import ProviderRequestError
from llm.route_contract import classify_provider_error
from llm.run_budget_guard import (
    ModelBudgetRefused,
    RunProviderBudget,
    bind_provider_budget,
    qualified_deepseek_route,
)
from llm.stream_model import (
    Done,
    Error,
    StreamEvent,
    TextDelta,
    ToolCallCompleted,
)
from llm.tool_result_projection import project_result_for_generation
from llm.types import LLMResult, LLMUsage, ModelConfig, ToolCall, ToolSpec
from shared.models import JSONValue, LLMMessage, ToolRequest, ToolResult
from shared.task_run import RunScope, RunState, TaskRun
from shared.tool_capture import CaptureBinding, ToolCaptureContext, ToolCaptureFault
from tools.tool_registry import ToolListSnapshot


@dataclass(frozen=True)
class ExecutedToolCall:
    call: ToolCall
    result: ToolResult


@dataclass(frozen=True)
class ModelUsageSummary:
    """Reported usage внешних sync generate calls; не полный расход провайдера."""

    started_calls: int = 0
    reported_calls: int = 0
    unknown_calls: int = 0
    reported_sum: LLMUsage = field(default_factory=lambda: LLMUsage(0, 0, 0))

    @property
    def total_tokens(self) -> int | None:
        if self.started_calls == 0 or self.unknown_calls:
            return None
        return self.reported_sum.total_tokens

    def start_call(self) -> ModelUsageSummary:
        return ModelUsageSummary(
            self.started_calls + 1,
            self.reported_calls,
            self.unknown_calls + 1,
            self.reported_sum,
        )

    def with_reported(self, usage: LLMUsage) -> ModelUsageSummary:
        return ModelUsageSummary(
            self.started_calls,
            self.reported_calls + 1,
            self.unknown_calls - 1,
            LLMUsage(
                self.reported_sum.prompt_tokens + usage.prompt_tokens,
                self.reported_sum.completion_tokens + usage.completion_tokens,
                self.reported_sum.total_tokens + usage.total_tokens,
            ),
        )


@dataclass(frozen=True)
class AgentToolLoopResult:
    text: str
    messages: list[LLMMessage]
    tool_calls: list[ExecutedToolCall] = field(default_factory=list)
    iterations: int = 0
    error: str | None = None
    cancelled: bool = False
    model_usage: ModelUsageSummary | None = None
    provider_stopped: bool = False
    error_code: str | None = None
    provider_done: bool = False
    typed_error: dict[str, JSONValue] | None = None


class ToolLoopExecutionError(RuntimeError):
    def __init__(self, result: AgentToolLoopResult, cause: Exception) -> None:
        super().__init__(result.error or "tool_loop_execution_failed")
        self.result = result
        self.cause = cause


@dataclass(frozen=True)
class ToolLoopContinuation:
    history: list[LLMMessage]
    executed: list[ExecutedToolCall]
    pending_calls: list[ToolCall]
    # Причина паузы: подтверждение действия (ApprovalRequest) или ручной вход
    # пользователя (UserAuthRequest, E02-T04). Первый pending call при resume
    # исполняется по-разному: approved-once или возврат управления/retry.
    approval: ApprovalRequest | UserAuthRequest
    text: str
    iteration: int
    max_iterations: int
    tools: list[ToolSpec]
    config: ModelConfig | None
    max_tool_calls: int | None = None
    # Calls the run had already executed when it paused; ``executed`` holds only
    # the calls this loop made, so the budget is spent against both.
    calls_used: int = 0
    expires_at_monotonic: float | None = None
    model_usage: ModelUsageSummary | None = None
    max_model_tokens: int | None = None
    capture_binding: CaptureBinding | None = None
    dispatch_guard: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    # Why the tools of THIS batch were hidden when it was generated. A refusal
    # after resume answers from here, so it never explains the batch with a
    # state that did not exist when the model saw the list (DOT P2 on #340).
    # Empty means "not stored": the refusal stays generic.
    hidden_tools: dict[str, tuple[str, str, bool]] = field(default_factory=dict)


_LOGGER = logging.getLogger("SlavikAI.ToolLoop")

_UNAVAILABLE_REASONS = frozenset({"sandbox_execution_unavailable", "workspace_unavailable"})


@dataclass(frozen=True)
class GenerationRequestView:
    """The adapter input of one iteration (Muse-2 read-only seam).

    ``messages`` and ``tools`` are the arguments the loop hands to the brain
    adapter, copied. They are not the provider body: the adapter may add a
    system instruction, serialize schemas and set limits on its own, and none
    of that is visible here. An observer hook sees copies and cannot change the
    request. ``tools`` is ``None`` when the iteration sends no list.
    """

    iteration: int
    stream: bool
    messages: tuple[LLMMessage, ...]
    tools: tuple[ToolSpec, ...] | None = None


@dataclass(frozen=True)
class GenerationTransformResult:
    """Replacement messages for one generation call (K-9 transform seam).

    Only the message history is replaced. The tool list stays the list the
    loop qualified for this iteration, so a transform cannot add or remove
    tools. The loop's canonical history is not replaced either: the result
    applies to this adapter call only.
    """

    messages: tuple[LLMMessage, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.messages, tuple) or not self.messages:
            raise ValueError("generation transform messages must be a non-empty tuple")
        if not all(isinstance(message, LLMMessage) for message in self.messages):
            raise TypeError("generation transform messages must contain LLMMessage")


GenerationTransform = Callable[[GenerationRequestView], GenerationTransformResult | None]


def _generation_request_view(
    *,
    iteration: int,
    stream: bool,
    messages: Sequence[LLMMessage],
    tools: Sequence[ToolSpec] | None,
) -> GenerationRequestView:
    return GenerationRequestView(
        iteration=iteration,
        stream=stream,
        messages=tuple(deepcopy(list(messages))),
        tools=None if tools is None else tuple(deepcopy(list(tools))),
    )


def _notify_generation_request(
    callback: Callable[[GenerationRequestView], None] | None,
    *,
    iteration: int,
    stream: bool,
    messages: Sequence[LLMMessage],
    tools: Sequence[ToolSpec] | None,
) -> None:
    """Hand the iteration request to the observer; a hook fault changes nothing."""
    if callback is None:
        return
    try:
        callback(
            _generation_request_view(
                iteration=iteration,
                stream=stream,
                messages=messages,
                tools=tools,
            )
        )
    except Exception:  # noqa: BLE001 - the hook only observes
        _LOGGER.warning("generation_request_hook_failed", exc_info=True)


def _transform_generation_messages(
    callback: GenerationTransform | None,
    *,
    iteration: int,
    stream: bool,
    messages: Sequence[LLMMessage],
    tools: Sequence[ToolSpec] | None,
) -> list[LLMMessage] | None:
    """Return the messages for this adapter call, or ``None`` on a transform fault.

    ``None`` from the callback means "no change". A fault or invalid result
    fails closed: the provider is not called with an untransformed request.
    """
    if callback is None:
        return list(messages)
    try:
        result = callback(
            _generation_request_view(
                iteration=iteration,
                stream=stream,
                messages=messages,
                tools=tools,
            )
        )
        if result is None:
            return list(messages)
        if not isinstance(result, GenerationTransformResult):
            raise TypeError("generation_transform_result_invalid")
    except Exception:  # noqa: BLE001 - fail closed before generation
        _LOGGER.warning("generation_transform_failed", exc_info=True)
        return None
    return list(result.messages)


def _availability_lost(result: ToolResult) -> bool:
    """Whether a call proved its backend cannot execute (E04-T04).

    Only a typed pre-launch refusal counts: ``execution_started`` is False and
    the reason is one of the unavailable codes (no sandbox backend, or a
    staging helper that died before the run). An unknown outcome is not a
    proven loss and must not shrink the list.
    """
    meta = result.meta or {}
    if meta.get("source") == "tool_list_snapshot":
        # A refusal answered from the list snapshot is not a new proof: the
        # backend was never called, so re-reading the catalog would only spend
        # another probe on the same state (DOT P2 on #345).
        return False
    return (
        meta.get("reason_code") in _UNAVAILABLE_REASONS and meta.get("execution_started") is False
    )


class AgentToolLoop:
    def __init__(
        self,
        max_iterations: int = 8,
        *,
        max_tool_calls: int | None = None,
        expires_at_monotonic: float | None = None,
        max_model_tokens: int | None = None,
    ) -> None:
        self.max_iterations = max(1, max_iterations)
        if max_tool_calls is not None and (type(max_tool_calls) is not int or max_tool_calls < 1):
            raise ValueError("max_tool_calls must be a positive integer or None")
        self.max_tool_calls = max_tool_calls
        if max_model_tokens is not None and (
            type(max_model_tokens) is not int or max_model_tokens < 1
        ):
            raise ValueError("max_model_tokens must be a positive integer or None")
        self.max_model_tokens = max_model_tokens
        if expires_at_monotonic is not None and (
            type(expires_at_monotonic) not in (int, float)
            or not math.isfinite(expires_at_monotonic)
        ):
            raise ValueError("expires_at_monotonic must be finite or None")
        self.expires_at_monotonic = expires_at_monotonic

    def run(
        self,
        *,
        brain: Brain,
        gateway: ToolGateway,
        messages: list[LLMMessage],
        tools: list[ToolSpec],
        config: ModelConfig | None = None,
        cancellation_token: asyncio.Event | None = None,
        final_gate: Callable[[Sequence[ExecutedToolCall]], str | None] | None = None,
        continuation: ToolLoopContinuation | None = None,
        record_model_usage: bool = False,
        capture_binding: CaptureBinding | None = None,
        on_before_generate: Callable[[PromptBudgetSample], None] | None = None,
        prompt_budget_chars: int | None = None,
        tool_specs_provider: Callable[[], list[ToolSpec] | ToolListSnapshot] | None = None,
        hidden_tools: Mapping[str, tuple[str, str, bool]] | None = None,
        on_generation_request: Callable[[GenerationRequestView], None] | None = None,
        transform_generation_request: GenerationTransform | None = None,
    ) -> AgentToolLoopResult:
        """Run the loop.

        ``tool_specs_provider`` (E04-T04) re-reads the published list when a
        call proves the backend is unavailable: the run then stops advertising
        a capability that just refused. It may return a ``ToolListSnapshot``,
        which then also carries the reason of every hidden tool, so a refusal
        never re-probes health and can never report a policy filter as a broken
        environment (DOT P2 on #338). Without it the list is the snapshot the
        caller passed, and a refusal stays generic.
        """
        reasons = dict(hidden_tools or {})
        batch_reasons: dict[str, tuple[str, str, bool]] = {}
        refreshed_allowed: set[str] | None = None
        if capture_binding is not None and not isinstance(capture_binding, CaptureBinding):
            raise ToolCaptureFault("workspace_capture_binding_invalid")
        if (
            continuation is not None
            and capture_binding is not None
            and continuation.capture_binding != capture_binding
        ):
            raise ToolCaptureFault("workspace_capture_continuation_binding_changed")
        model_usage = (
            ModelUsageSummary() if record_model_usage or self.max_model_tokens is not None else None
        )
        history = list(messages)
        executed: list[ExecutedToolCall] = []
        final_text = ""
        allowed_tool_names = {tool.name for tool in tools}
        # The catalog a restored batch was generated with; it stays the batch
        # allowlist for the batch it belongs to (E04-T04).
        restored_tools: list[ToolSpec] | None = None

        if continuation is not None:
            continuation = deepcopy(continuation)
            capture_binding = continuation.capture_binding
            model_usage = continuation.model_usage
            history = continuation.history
            executed = continuation.executed
            final_text = continuation.text
            config = continuation.config
            # The caller passes the list qualified NOW; ``continuation.tools``
            # is the list the pending batch was generated with, so it is the
            # allowlist for that batch only (E04-T04). Generation after the
            # batch uses the fresh list.
            restored_tools = continuation.tools
            allowed_tool_names = {tool.name for tool in continuation.tools}
            # The restored batch answers from its own snapshot, not the fresh one.
            batch_reasons = dict(continuation.hidden_tools)
        first_iteration = continuation.iteration if continuation is not None else 1
        maximum = (
            min(self.max_iterations, continuation.max_iterations)
            if continuation is not None
            else self.max_iterations
        )
        token_cap = (
            continuation.max_model_tokens if continuation is not None else self.max_model_tokens
        )
        call_cap = continuation.max_tool_calls if continuation is not None else self.max_tool_calls
        prior_calls = continuation.calls_used if continuation is not None else 0
        deadlines = [
            value
            for value in (
                self.expires_at_monotonic,
                continuation.expires_at_monotonic if continuation is not None else None,
            )
            if value is not None
        ]
        expires_at = min(deadlines) if deadlines else None
        current_guard = brain.tool_dispatch_guard(config) if isinstance(brain, Brain) else None
        for iteration in range(first_iteration, maximum + 1):
            if cancellation_requested(cancellation_token):
                return AgentToolLoopResult(
                    model_usage=model_usage,
                    text=final_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration - 1,
                    cancelled=True,
                )
            expired = _expiry_stop(
                expires_at, final_text, history, executed, iteration - 1, model_usage
            )
            if expired is not None:
                return expired
            if refreshed_allowed is not None:
                # The list re-read after a proven loss governs the next model
                # request; the batch that proved it already used the old one.
                allowed_tool_names = refreshed_allowed
                refreshed_allowed = None
            resuming = continuation is not None and iteration == first_iteration
            dispatch_guard = current_guard
            if resuming and continuation is not None and continuation.dispatch_guard is not None:
                dispatch_guard = continuation.dispatch_guard
            try:
                if resuming and continuation is not None:
                    result = LLMResult(text=final_text, tool_calls=continuation.pending_calls)
                else:
                    token_error = _token_admission_error(token_cap, model_usage)
                    if token_error is not None:
                        return AgentToolLoopResult(
                            text=final_text,
                            messages=history,
                            tool_calls=executed,
                            iterations=iteration - 1,
                            error=token_error,
                            model_usage=model_usage,
                        )
                    transformed_messages = _transform_generation_messages(
                        transform_generation_request,
                        iteration=iteration,
                        stream=False,
                        messages=history,
                        tools=tools,
                    )
                    if transformed_messages is None:
                        return AgentToolLoopResult(
                            model_usage=model_usage,
                            text=final_text,
                            messages=history,
                            tool_calls=executed,
                            iterations=iteration - 1,
                            error="generation_transform_failed",
                        )
                    if on_before_generate is not None:
                        _emit_prompt_budget_sample(
                            on_before_generate,
                            _probe_provider_prompt_budget(
                                brain=brain,
                                messages=transformed_messages,
                                tools=tools,
                                config=config,
                                iteration=iteration,
                                stream=False,
                                budget_chars=prompt_budget_chars,
                            ),
                        )
                    _notify_generation_request(
                        on_generation_request,
                        iteration=iteration,
                        stream=False,
                        messages=transformed_messages,
                        tools=tools,
                    )
                    if getattr(gateway, "connected_dispatch", None) is not None:
                        # Strict S1 route: no fallback to another/paid adapter.
                        # Exactly the qualified local brain, or the exact
                        # DeepSeek brain on the qualified DeepSeek route.
                        context = gateway.approval_context
                        if (
                            not (
                                type(brain) is LocalHttpBrain
                                or (
                                    type(brain) is DeepSeekBrain
                                    and qualified_deepseek_route(config)
                                )
                            )
                            or gateway.stop_fence is None
                            or not gateway.stop_principal_id
                            or not gateway.stop_run_id
                            or context is None
                            or not context.session_id
                            or token_cap is None
                        ):
                            raise ModelBudgetRefused("model_budget_route_unqualified")
                        budget_guard = RunProviderBudget(
                            gateway.stop_fence,
                            RunScope(gateway.stop_principal_id, context.session_id),
                            gateway.stop_run_id,
                            token_cap,
                            cancelled=cancellation_token.is_set
                            if cancellation_token is not None
                            else None,
                            expires_at_monotonic=expires_at,
                        )
                        try:
                            with bind_provider_budget(budget_guard):
                                result = brain.generate_for_run(
                                    transformed_messages, config, tools, cancellation_token
                                )
                        finally:
                            if model_usage is not None and budget_guard.wire_attempts:
                                model_usage = model_usage.start_call()
                        if not budget_guard.wire_attempts:
                            raise ModelBudgetRefused("model_budget_route_unqualified")
                    else:
                        if model_usage is not None:
                            model_usage = model_usage.start_call()
                        if isinstance(brain, Brain):
                            result = brain.generate_for_run(
                                transformed_messages, config, tools, cancellation_token
                            )
                        else:
                            result = brain.generate(
                                transformed_messages, config=config, tools=tools
                            )
                    if model_usage is not None and result.usage is not None:
                        model_usage = model_usage.with_reported(result.usage)
            except ModelBudgetRefused as exc:
                return AgentToolLoopResult(
                    model_usage=model_usage,
                    text=final_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration - 1,
                    error=exc.code,
                )
            except GenerationCancelled:
                return AgentToolLoopResult(
                    model_usage=model_usage,
                    text=final_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration,
                    cancelled=True,
                )
            except Exception as exc:
                raise ToolLoopExecutionError(
                    AgentToolLoopResult(
                        model_usage=model_usage,
                        text=final_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error="provider_generation_failed",
                        # Producer-typed only: documented provider
                        # errors classify, generic/internal ones stay
                        # unclassified (no invented dispatch claim).
                        typed_error=(
                            cast(
                                "dict[str, JSONValue]",
                                classify_provider_error(
                                    exc, provider=config.provider if config else "unknown"
                                ).to_ui_dict(),
                            )
                            if isinstance(exc, (ChatGPTPlanError, ProviderRequestError))
                            else None
                        ),
                    ),
                    exc,
                ) from exc
            if cancellation_requested(cancellation_token):
                return AgentToolLoopResult(
                    model_usage=model_usage,
                    text=final_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration,
                    cancelled=True,
                )
            expired = _expiry_stop(
                expires_at, final_text, history, executed, iteration, model_usage
            )
            if expired is not None:
                return expired
            final_text = result.text
            if not resuming:
                history.append(
                    _assistant_message(
                        text=result.text,
                        tool_calls=result.tool_calls,
                        reasoning=result.reasoning,
                        responses_items=result.responses_items,
                    )
                )

            if not result.tool_calls:
                gate_error = final_gate(executed) if final_gate is not None else None
                if gate_error is not None:
                    history.append(
                        LLMMessage(
                            role="system",
                            content=(
                                "Deterministic result verification rejected the current final "
                                f"answer: {gate_error}. Correct the execution and verify again."
                            ),
                        )
                    )
                    if iteration < maximum:
                        continue
                    return AgentToolLoopResult(
                        model_usage=model_usage,
                        text=final_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error=gate_error,
                    )
                return AgentToolLoopResult(
                    model_usage=model_usage,
                    text=final_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration,
                )

            # The batch the model just emitted was generated against this list.
            # A later pause must record THIS list, not a mid-batch refresh, or
            # its remaining calls would be rejected after approval (E04-T04).
            # A restored batch keeps the catalog it was generated with, even
            # when it pauses again.
            batch_tools = restored_tools if restored_tools is not None else tools
            if restored_tools is None:
                # A new batch is explained by the reasons captured with the list
                # it was generated against, not by a refresh inside the batch
                # (DOT P2 on #340).
                batch_reasons = dict(reasons)
            for call_index, tool_call in enumerate(result.tool_calls):
                if cancellation_requested(cancellation_token):
                    return AgentToolLoopResult(
                        model_usage=model_usage,
                        text=final_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        cancelled=True,
                    )
                expired = _expiry_stop(
                    expires_at, final_text, history, executed, iteration, model_usage
                )
                if expired is not None:
                    return expired
                if call_cap is not None and prior_calls + len(executed) >= call_cap:
                    return AgentToolLoopResult(
                        model_usage=model_usage,
                        text=final_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error="tool_call_budget_exhausted",
                    )
                _validate_dispatch_guard(
                    dispatch_guard, final_text, history, executed, iteration, model_usage
                )
                if dispatch_guard is not None and cancellation_requested(cancellation_token):
                    return AgentToolLoopResult(
                        text=final_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        cancelled=True,
                        model_usage=model_usage,
                    )
                call_gateway = gateway
                if (
                    tool_call.name == "executor_artifact_run"
                    and call_index == len(result.tool_calls) - 1
                    and capture_binding is not None
                    and gateway.connected_dispatch is not None
                    and gateway.stop_run_id == capture_binding.run.task_run_id
                    and gateway.stop_principal_id == capture_binding.run.scope.principal_id
                    and expires_at is not None
                ):
                    current_run = getattr(capture_binding.store, "get", None)
                    if callable(current_run):

                        def aborted(get_run: Callable[..., TaskRun] = current_run) -> bool:
                            if cancellation_requested(cancellation_token):
                                return True
                            try:
                                current = get_run(
                                    capture_binding.run.scope, capture_binding.run.task_run_id
                                )
                                return (
                                    current.state is not RunState.RUNNING
                                    or current.task_revision != capture_binding.run.task_revision
                                )
                            except Exception:
                                return True

                        call_gateway = replace(
                            gateway,
                            connected_effect_wait_deadline=expires_at,
                            connected_effect_wait_aborted=aborted,
                        )
                try:
                    pause = continuation.approval if continuation is not None else None
                    if resuming and call_index == 0 and isinstance(pause, ApprovalRequest):
                        tool_result = call_gateway.call_approved_once(
                            _captured_tool_request(tool_call, capture_binding),
                            pause,
                        )
                    elif (
                        resuming
                        and call_index == 0
                        and isinstance(pause, UserAuthRequest)
                        and pause.control_returned
                    ):
                        # «Готово»: тот же вызов завершается свежим observation.
                        tool_result = call_gateway.call_user_auth_resumed(
                            _captured_tool_request(tool_call, capture_binding),
                            pause,
                        )
                    else:
                        # Обычный dispatch; для UserAuthRequest без возврата
                        # управления это явный retry — новая попытка входа.
                        tool_result = _dispatch_model_tool_call(
                            gateway=call_gateway,
                            tool_call=tool_call,
                            allowed_tool_names=allowed_tool_names,
                            capture_binding=capture_binding,
                            hidden_tools=batch_reasons,
                        )
                except (ApprovalRequired, UserAuthRequired) as exc:
                    exc.continuation = deepcopy(
                        ToolLoopContinuation(
                            history,
                            executed,
                            result.tool_calls[call_index:],
                            exc.request,
                            final_text,
                            iteration,
                            maximum,
                            batch_tools,
                            config,
                            call_cap,
                            prior_calls,
                            expires_at,
                            model_usage,
                            token_cap,
                            capture_binding,
                            dispatch_guard,
                            batch_reasons,
                        )
                    )
                    raise
                except Exception as exc:
                    cause = exc
                    if (
                        capture_binding is not None
                        and tool_call.name == "workspace_run"
                        and not isinstance(exc, ToolCaptureFault)
                    ):
                        cause = ToolCaptureFault("workspace_capture_dispatch_or_publication_failed")
                        cause.__cause__ = exc
                    if (
                        call_cap is None
                        and expires_at is None
                        and not isinstance(cause, ToolCaptureFault)
                    ):
                        raise
                    raise ToolLoopExecutionError(
                        AgentToolLoopResult(
                            model_usage=model_usage,
                            text=final_text,
                            messages=history,
                            tool_calls=executed,
                            iterations=iteration,
                            error="tool_capture_failed"
                            if isinstance(cause, ToolCaptureFault)
                            else "tool_dispatch_failed",
                        ),
                        cause,
                    ) from cause
                executed.append(ExecutedToolCall(call=tool_call, result=tool_result))
                if tool_specs_provider is not None and _availability_lost(tool_result):
                    # E04-T04: a proven runtime loss re-qualifies the list for
                    # the next model request instead of advertising a tool that
                    # just refused to execute. The batch the model already
                    # emitted keeps its allowlist: its remaining calls stay
                    # fail-closed at the gateway and in the handler. The fresh
                    # allowlist takes over at the next model request, so a tool
                    # that is gone now answers with its typed reason instead of
                    # reaching the handler.
                    refreshed = tool_specs_provider()
                    if isinstance(refreshed, ToolListSnapshot):
                        tools = refreshed.specs
                        reasons = dict(refreshed.hidden)
                    else:
                        tools = refreshed
                        reasons = {}
                    refreshed_allowed = {tool.name for tool in tools}
                history.append(
                    LLMMessage(
                        role="tool",
                        content=project_result_for_generation(
                            tool_result,
                            history=history,
                            tools=tools,
                            config=config,
                            budget_chars=prompt_budget_chars,
                            tool_name=tool_call.name,
                        ),
                        tool_call_id=tool_call.id,
                    )
                )
                if (
                    tool_result.meta is not None
                    and tool_result.meta.get("execution_review_required") is True
                ):
                    return AgentToolLoopResult(
                        model_usage=model_usage,
                        text=final_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error="workspace_execution_review_required",
                    )
                if _policy_rejected(tool_result):
                    return AgentToolLoopResult(
                        model_usage=model_usage,
                        text=final_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error="tool_policy_denied",
                    )
                if cancellation_requested(cancellation_token):
                    return AgentToolLoopResult(
                        model_usage=model_usage,
                        text=final_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        cancelled=True,
                    )
            # The batch is done: the next model request is governed by the list
            # this run published, including any re-qualification after a proven
            # loss. A restored batch kept its own allowlist above (E04-T04).
            allowed_tool_names = {tool.name for tool in tools}
            restored_tools = None

        message = f"Цикл инструментов превысил лимит: {maximum} итераций."
        return AgentToolLoopResult(
            model_usage=model_usage,
            text=final_text,
            messages=history,
            tool_calls=executed,
            iterations=maximum,
            error=message,
        )

    def run_stream_events(
        self,
        *,
        brain: Brain,
        gateway: ToolGateway,
        messages: list[LLMMessage],
        tools: list[ToolSpec],
        config: ModelConfig | None = None,
        cancellation_token: asyncio.Event | None = None,
        final_gate: Callable[[Sequence[ExecutedToolCall]], str | None] | None = None,
        on_before_generate: Callable[[PromptBudgetSample], None] | None = None,
        prompt_budget_chars: int | None = None,
        hidden_tools: Mapping[str, tuple[str, str, bool]] | None = None,
        on_generation_request: Callable[[GenerationRequestView], None] | None = None,
        transform_generation_request: GenerationTransform | None = None,
    ) -> Generator[StreamEvent, None, AgentToolLoopResult]:
        if getattr(gateway, "connected_dispatch", None) is not None:
            # Native streaming adapters do not yet share the strict wire
            # reservation. Never silently substitute an unbudgeted route.
            yield Error(
                message="Connected streaming route is not qualified for budget admission.",
                code="model_budget_stream_unqualified",
            )
            yield Done(finish_reason="error")
            return AgentToolLoopResult(
                text="", messages=list(messages), error="model_budget_stream_unqualified"
            )
        hidden_tools = {**(hidden_tools or {})}
        history = list(messages)
        executed: list[ExecutedToolCall] = []
        visible_text = ""
        allowed_tool_names = {tool.name for tool in tools}
        dispatch_guard = brain.tool_dispatch_guard(config) if isinstance(brain, Brain) else None

        for iteration in range(1, self.max_iterations + 1):
            if cancellation_requested(cancellation_token):
                yield Done(finish_reason="cancelled")
                return AgentToolLoopResult(
                    text=visible_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration - 1,
                    cancelled=True,
                )
            expired = _expiry_stop(
                self.expires_at_monotonic, visible_text, history, executed, iteration - 1
            )
            if expired is not None:
                yield Error(
                    message="Auto run expired before the next operation.",
                    code="runtime_budget_exhausted",
                )
                yield Done(finish_reason="error")
                return expired
            iteration_text = ""
            pending_calls: list[ToolCall] = []
            stream_error: Error | None = None
            provider_stopped = False
            terminal_done = False
            responses_items: tuple[dict[str, JSONValue], ...] = ()
            stream_tools = tools if tools else None
            transformed_messages = _transform_generation_messages(
                transform_generation_request,
                iteration=iteration,
                stream=True,
                messages=history,
                tools=stream_tools,
            )
            if transformed_messages is None:
                yield Error(
                    message="Context transform failed before generation.",
                    code="generation_transform_failed",
                )
                yield Done(finish_reason="error")
                return AgentToolLoopResult(
                    text=visible_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration - 1,
                    error="generation_transform_failed",
                )
            if on_before_generate is not None:
                _emit_prompt_budget_sample(
                    on_before_generate,
                    _probe_provider_prompt_budget(
                        brain=brain,
                        messages=transformed_messages,
                        tools=stream_tools,
                        config=config,
                        iteration=iteration,
                        stream=True,
                        budget_chars=prompt_budget_chars,
                    ),
                )
            _notify_generation_request(
                on_generation_request,
                iteration=iteration,
                stream=True,
                messages=transformed_messages,
                tools=stream_tools,
            )
            try:
                if cancellation_token is None:
                    provider_events = brain.generate_stream_events(
                        transformed_messages,
                        config=config,
                        tools=stream_tools,
                    )
                else:
                    provider_events = brain.generate_stream_events(
                        transformed_messages,
                        config=config,
                        tools=stream_tools,
                        cancellation_token=cancellation_token,
                    )
                for event in provider_events:
                    # STOP запрещает новый dispatch, но не стирает уже полученный исход.
                    if isinstance(event, Error):
                        stream_error = event
                        yield event
                        if cancellation_requested(cancellation_token):
                            break
                        continue
                    if isinstance(event, Done):
                        provider_stopped = event.finish_reason == "stop"
                        responses_items = event.responses_items
                        if event.finish_reason == "cancelled":
                            yield event
                            return AgentToolLoopResult(
                                text=visible_text,
                                messages=history,
                                tool_calls=executed,
                                iterations=iteration,
                                cancelled=True,
                            )
                        terminal_done = True
                        if cancellation_requested(cancellation_token):
                            break
                        continue
                    if cancellation_requested(cancellation_token):
                        break
                    if isinstance(event, TextDelta):
                        if event.mode == "replace":
                            iteration_text = event.text
                            visible_text = event.text
                        else:
                            iteration_text = f"{iteration_text}{event.text}"
                            visible_text = f"{visible_text}{event.text}"
                        yield event
                        continue
                    if isinstance(event, ToolCallCompleted):
                        pending_calls.append(event.call)
                        continue
                    yield event

            except GenerationCancelled:
                yield Done(finish_reason="cancelled")
                return AgentToolLoopResult(
                    text=visible_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration,
                    cancelled=True,
                )
            except Exception as exc:
                raise ToolLoopExecutionError(
                    AgentToolLoopResult(
                        text=visible_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error="provider_generation_failed",
                    ),
                    exc,
                ) from exc

            if (
                cancellation_requested(cancellation_token)
                and not terminal_done
                and stream_error is None
            ):
                yield Done(finish_reason="cancelled")
                return AgentToolLoopResult(
                    text=visible_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration,
                    cancelled=True,
                )

            expired = _expiry_stop(
                self.expires_at_monotonic, visible_text, history, executed, iteration
            )
            if expired is not None:
                yield Error(
                    message="Auto run expired before the next operation.",
                    code="runtime_budget_exhausted",
                )
                yield Done(finish_reason="error")
                return expired
            if stream_error is not None:
                yield Done(finish_reason="error")
                return AgentToolLoopResult(
                    text=visible_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration,
                    error=stream_error.message,
                    error_code=stream_error.code,
                    typed_error=stream_error.typed_error,
                )

            history.append(
                _assistant_message(
                    text=iteration_text,
                    tool_calls=pending_calls,
                    reasoning=None,
                    responses_items=responses_items,
                )
            )
            if not pending_calls:
                gate_error = final_gate(executed) if final_gate is not None else None
                if gate_error is not None:
                    history.append(
                        LLMMessage(
                            role="system",
                            content=(
                                "Deterministic result verification rejected the current final "
                                f"answer: {gate_error}. Correct the execution and verify again."
                            ),
                        )
                    )
                    if iteration < self.max_iterations:
                        continue
                    yield Error(message=gate_error, code="tool_loop_verification_failed")
                    yield Done(finish_reason="error")
                    return AgentToolLoopResult(
                        text=visible_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error=gate_error,
                    )
                yield Done()
                return AgentToolLoopResult(
                    text=visible_text,
                    messages=history,
                    tool_calls=executed,
                    iterations=iteration,
                    provider_stopped=provider_stopped,
                    provider_done=terminal_done,
                )

            for call_index, tool_call in enumerate(pending_calls):
                if cancellation_requested(cancellation_token):
                    yield Done(finish_reason="cancelled")
                    return AgentToolLoopResult(
                        text=visible_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        cancelled=True,
                        provider_stopped=provider_stopped,
                        provider_done=terminal_done,
                    )
                expired = _expiry_stop(
                    self.expires_at_monotonic, visible_text, history, executed, iteration
                )
                if expired is not None:
                    yield Error(
                        message="Auto run expired before the next operation.",
                        code="runtime_budget_exhausted",
                    )
                    yield Done(finish_reason="error")
                    return expired
                if self.max_tool_calls is not None and len(executed) >= self.max_tool_calls:
                    yield Error(
                        message="Native tool call budget exhausted.",
                        code="tool_call_budget_exhausted",
                    )
                    yield Done(finish_reason="error")
                    return AgentToolLoopResult(
                        text=visible_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error="tool_call_budget_exhausted",
                    )
                _validate_dispatch_guard(dispatch_guard, visible_text, history, executed, iteration)
                if dispatch_guard is not None and cancellation_requested(cancellation_token):
                    yield Done(finish_reason="cancelled")
                    return AgentToolLoopResult(
                        text=visible_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        cancelled=True,
                        provider_stopped=provider_stopped,
                        provider_done=terminal_done,
                    )
                try:
                    if _is_login_handoff_call(tool_call):
                        # E02-T04: streaming-путь не умеет паузу на ручной вход.
                        # Отказ — до dispatch, окно Chromium не открывается;
                        # handoff проводит штатный Desktop-путь с continuation.
                        tool_result = ToolResult.failure(
                            "login_handoff is not supported on the streaming path; "
                            "manual login requires the Desktop run path.",
                            meta={
                                "reason_code": "user_auth_streaming_unsupported",
                                "execution_started": False,
                            },
                        )
                    else:
                        tool_result = _dispatch_model_tool_call(
                            gateway=gateway,
                            tool_call=tool_call,
                            allowed_tool_names=allowed_tool_names,
                            hidden_tools=hidden_tools,
                        )
                except UserAuthRequired:
                    yield Error(
                        message="Manual login handoff is not supported on the streaming path.",
                        code="user_auth_streaming_unsupported",
                    )
                    yield Done(finish_reason="error")
                    return AgentToolLoopResult(
                        text=visible_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error="user_auth_streaming_unsupported",
                        error_code="user_auth_streaming_unsupported",
                    )
                except ApprovalRequired as exc:
                    exc.continuation = deepcopy(
                        ToolLoopContinuation(
                            history,
                            executed,
                            pending_calls[call_index:],
                            exc.request,
                            visible_text,
                            iteration,
                            self.max_iterations,
                            tools,
                            config,
                            self.max_tool_calls,
                            0,
                            self.expires_at_monotonic,
                            dispatch_guard=dispatch_guard,
                            hidden_tools=dict(hidden_tools),
                        )
                    )
                    raise
                except Exception as exc:
                    if self.max_tool_calls is None and self.expires_at_monotonic is None:
                        raise
                    raise ToolLoopExecutionError(
                        AgentToolLoopResult(
                            text=visible_text,
                            messages=history,
                            tool_calls=executed,
                            iterations=iteration,
                            error="tool_dispatch_failed",
                        ),
                        exc,
                    ) from exc
                executed_call = ExecutedToolCall(call=tool_call, result=tool_result)
                executed.append(executed_call)
                history.append(
                    LLMMessage(
                        role="tool",
                        content=project_result_for_generation(
                            tool_result,
                            history=history,
                            tools=tools,
                            config=config,
                            budget_chars=prompt_budget_chars,
                            tool_name=tool_call.name,
                        ),
                        tool_call_id=tool_call.id,
                    )
                )
                yield ToolCallCompleted(call=tool_call, result=tool_result)
                if (
                    tool_result.meta is not None
                    and tool_result.meta.get("execution_review_required") is True
                ):
                    yield Error(
                        message=(
                            "Результат исполнения требует проверки; "
                            "автоматическое продолжение остановлено."
                        ),
                        code="workspace_execution_review_required",
                    )
                    yield Done(finish_reason="error")
                    return AgentToolLoopResult(
                        text=visible_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error="workspace_execution_review_required",
                    )
                if _policy_rejected(tool_result):
                    yield Error(message="tool_policy_denied", code="tool_policy_denied")
                    yield Done(finish_reason="error")
                    return AgentToolLoopResult(
                        text=visible_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        error="tool_policy_denied",
                    )
                if cancellation_requested(cancellation_token):
                    yield Done(finish_reason="cancelled")
                    return AgentToolLoopResult(
                        text=visible_text,
                        messages=history,
                        tool_calls=executed,
                        iterations=iteration,
                        cancelled=True,
                    )

        message = f"Цикл инструментов превысил лимит: {self.max_iterations} итераций."
        yield Error(message=message, code="tool_loop_iteration_limit")
        yield Done(finish_reason="error")
        return AgentToolLoopResult(
            text=visible_text,
            messages=history,
            tool_calls=executed,
            iterations=self.max_iterations,
            error=message,
        )


def _expiry_stop(
    expires_at: float | None,
    text: str,
    history: list[LLMMessage],
    executed: list[ExecutedToolCall],
    iterations: int,
    model_usage: ModelUsageSummary | None = None,
) -> AgentToolLoopResult | None:
    if expires_at is None or time.monotonic() < expires_at:
        return None
    return AgentToolLoopResult(
        text=text,
        messages=history,
        tool_calls=executed,
        iterations=iterations,
        error="runtime_budget_exhausted",
        model_usage=model_usage,
    )


def _validate_dispatch_guard(
    guard: Callable[[], None] | None,
    text: str,
    history: list[LLMMessage],
    executed: list[ExecutedToolCall],
    iteration: int,
    model_usage: ModelUsageSummary | None = None,
) -> None:
    if guard is None:
        return
    try:
        guard()
    except Exception as exc:
        raise ToolLoopExecutionError(
            AgentToolLoopResult(
                text=text,
                messages=history,
                tool_calls=executed,
                iterations=iteration,
                error="provider_dispatch_denied",
                model_usage=model_usage,
            ),
            exc,
        ) from exc


def _is_login_handoff_call(tool_call: ToolCall) -> bool:
    """Вызов ручного входа (E02-T04): desktop_browser с operation=login_handoff."""
    if tool_call.name != "desktop_browser":
        return False
    operation = tool_call.arguments.get("operation")
    return isinstance(operation, str) and operation.strip().lower() == "login_handoff"


def _dispatch_model_tool_call(
    *,
    gateway: ToolGateway,
    tool_call: ToolCall,
    allowed_tool_names: set[str],
    capture_binding: CaptureBinding | None = None,
    hidden_tools: Mapping[str, tuple[str, str, bool]] | None = None,
) -> ToolResult:
    if tool_call.name not in allowed_tool_names:
        hidden = (hidden_tools or {}).get(tool_call.name)
        if hidden is not None:
            # E04-T04: a tool that exists but is hidden says why, with the same
            # shape as any other pre-launch refusal, instead of looking like an
            # unknown tool.
            reason_code, message, review_required = hidden
            return ToolResult.failure(
                f"TOOL_UNAVAILABLE: инструмент '{tool_call.name}' скрыт. {message}",
                meta={
                    "policy_reason": "model_tool_not_exposed",
                    "reason_code": reason_code,
                    "execution_started": False,
                    "execution_review_required": review_required,
                    # This answer comes from the list, not from a call: it is
                    # no proof that the backend changed (DOT P2 on #345).
                    "source": "tool_list_snapshot",
                },
            )
        return ToolResult.failure(
            f"MODEL_TOOL_NOT_EXPOSED: tool '{tool_call.name}' was not provided to the model.",
            meta={"policy_reason": "model_tool_not_exposed"},
        )
    return gateway.call(_captured_tool_request(tool_call, capture_binding))


_WORKSPACE_PROCESS_TOOL_NAMES = frozenset(
    {"workspace_run", "workspace_poll", "workspace_log", "workspace_kill"}
)


def _captured_tool_request(call: ToolCall, binding: CaptureBinding | None) -> ToolRequest:
    context = (
        ToolCaptureContext(binding, call.id)
        if binding is not None and call.name in _WORKSPACE_PROCESS_TOOL_NAMES
        else None
    )
    return ToolRequest(call.name, dict(call.arguments), capture=context)


def _policy_rejected(result: ToolResult) -> bool:
    return (
        not result.ok
        and result.meta is not None
        and isinstance(result.meta.get("policy_reason"), str)
    )


def _assistant_message(
    *,
    text: str,
    tool_calls: list[ToolCall],
    reasoning: str | None,
    responses_items: tuple[dict[str, JSONValue], ...],
) -> LLMMessage:
    assistant_tool_calls: list[dict[str, JSONValue]] | None = None
    if tool_calls:
        assistant_tool_calls = [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.name,
                    "arguments": json.dumps(tool_call.arguments, ensure_ascii=False),
                },
            }
            for tool_call in tool_calls
        ]
    return LLMMessage(
        role="assistant",
        content=text,
        tool_calls=assistant_tool_calls,
        reasoning_content=reasoning,
        responses_items=responses_items,
    )


def _probe_provider_prompt_budget(
    *,
    brain: Brain,
    messages: Sequence[LLMMessage],
    tools: Sequence[ToolSpec] | None,
    config: ModelConfig | None,
    iteration: int,
    stream: bool,
    budget_chars: int | None,
) -> PromptBudgetSample:
    """Замер фактического тела запроса провайдеру перед generate (measure-only).

    Тело берётся у провайдерского builder'а (``prepare_provider_payload``)
    ровно с теми аргументами, с которыми будет вызван ``generate``. Любой
    сбой пробы даёт sample с ``report=None`` и не меняет поведение loop.
    """
    try:
        payload = brain.prepare_provider_payload(
            list(messages),
            config,
            list(tools) if tools is not None else None,
            stream=stream,
        )
    except Exception:  # noqa: BLE001 - проба не меняет поведение выполнения
        return PromptBudgetSample(
            iteration=iteration, stream=stream, unavailable_reason="provider_payload_error"
        )
    if payload is None:
        return PromptBudgetSample(
            iteration=iteration, stream=stream, unavailable_reason="provider_payload_not_exposed"
        )
    try:
        report = measure_provider_payload(payload, budget_chars=budget_chars)
    except Exception:  # noqa: BLE001 - проба не меняет поведение выполнения
        return PromptBudgetSample(
            iteration=iteration, stream=stream, unavailable_reason="provider_payload_measure_failed"
        )
    return PromptBudgetSample(iteration=iteration, stream=stream, report=report)


def _emit_prompt_budget_sample(
    callback: Callable[[PromptBudgetSample], None],
    sample: PromptBudgetSample,
) -> None:
    """Отдать sample заказчику; сбой callback не меняет поведение loop."""
    try:
        callback(sample)
    except Exception:  # noqa: BLE001 - проба не меняет поведение выполнения
        return


def _token_admission_error(cap: int | None, usage: ModelUsageSummary | None) -> str | None:
    if cap is None:
        return None
    if usage is None or usage.unknown_calls:
        return "model_usage_unknown"
    if usage.started_calls > 0 and usage.reported_sum.total_tokens >= cap:
        return "model_token_budget_exhausted"
    return None
