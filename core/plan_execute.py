"""Каноническое выполнение утверждённого плана через AgentToolLoop (E01-T06).

План — это artifact: drafting/version/approval живут в UI-слое
(``server/http/handlers/plan.py`` + ``server/http/common/workflow_runtime.py``),
а выполнение утверждённого плана идёт тем же canonical loop, что и прямой
execute (auto/desktop): один ``AgentToolLoop`` на шаг плана, gateway из
RunSpec с ``intent=execute``, plan guard привязывает каждый вызов к
текущему шагу (plan_id/plan_hash/current_step_id/allowed_tool_kinds).

Правила этого модуля:

- Нет адаптера вокруг MWV и нет fallback на него: свежий запуск идёт
  только через ``AgentToolLoop`` + ``ToolGateway``. Legacy resume
  MWV-чекпоинтов удалён в E01-T08 (``run_plan_runner`` отклоняет
  старые чекпоинты: локальные runtime-данные одноразовые).
- Шаг считается done только при чистом завершении loop и ``is_full_done``
  его outcome. Fake-DONE уровня шага из ``_execute_mwv_plan_step``
  (DONE из одного ``result.ok``) здесь не воспроизводится.
- State-changing шаг без подтверждённого postcondition даёт outcome
  UNVERIFIED, а не DONE (E01-T05 / ADR-0002). Проверка postcondition —
  это E05; до неё план с write-шагами завершается failed с честной
  причиной ``verification_unknown`` вместо ложного completed.
- Подмена plan hash/revision блокируется в ``validate_approved_plan``:
  хеш пересчитывается из содержимого плана, id/hash/revision
  сверяются с task-привязкой.
- Шаг выполняет ровно один вызов утверждённого инструмента: loop шага
  ограничен ``max_tool_calls=1``, поэтому повторный dispatch блокируется
  лимитом до Gateway, а первый результат сохраняется в результате шага.
  Continuation несёт лимит дальше, так что продолжение после approval
  тоже не даёт второго вызова. Второй вызов с другими аргументами уже
  отсекается plan guard, а с теми же — это чистый повтор эффекта.
- Вывод шага (текст модели и результаты успешных вызовов) сохраняется
  в результате шага отдельно от его статуса: UNVERIFIED означает лишь
  отсутствие подтверждённого postcondition, а не отсутствие данных.
- Approval внутри шага не проглатывается: loop поднимает
  ``ApprovalRequired`` с continuation, executor сохраняет чекпоинт
  и поднимает ``PlanLoopApprovalPending`` — runner публикует UI decision,
  а resume идёт через тот же loop с сохранённой continuation
  (как ``resume_chat_approval``).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

from core.approval_policy import ApprovalRequest, ApprovalRequired
from core.postconditions import (
    MAX_EXPECTED_POSTCONDITIONS_PER_PLAN,
    MAX_EXPECTED_POSTCONDITIONS_PER_STEP,
    Postcondition,
    check_identity,
    check_name,
    find_contradictory_file_state,
)
from core.run_contract import RunBudget
from core.run_outcome import (
    Disposition,
    PostconditionCheck,
    RunOutcome,
    RunPhase,
    TerminalReason,
    Verification,
    VerificationOutcome,
    combine_verifications,
    outcome_from_loop_result,
)
from core.tool_gateway import ToolGateway
from core.tool_loop import (
    AgentToolLoop,
    AgentToolLoopResult,
    GenerationTransformResult,
    ToolLoopContinuation,
    ToolLoopExecutionError,
)
from llm.brain_base import Brain
from llm.context_wiring import build_production_context, effective_route_config, log_context_summary
from llm.types import ModelConfig
from shared.models import JSONValue, LLMMessage
from tools.tool_registry import ToolRegistry
from tools.workspace_tools import workspace_root_context

StepStatus = Literal["done", "failed", "waiting_approval"]


class PlanExecutionBindingError(ValueError):
    """Привязка плана нарушена: статус, id/hash/revision или содержимое."""


class PlanLoopContinuationUnavailable(ValueError):
    """Сохранённая пауза loop-выполнения плана недоступна или не совпадает."""


class PlanExecuteAgentProtocol(Protocol):
    """То, что executor требует от агента (структурно — реальный Agent)."""

    tool_registry: ToolRegistry
    main_config: ModelConfig | None
    runtime_workspace_root: str | None

    def set_runtime_state(
        self,
        *,
        mode: str,
        active_plan: dict[str, JSONValue] | None,
        active_task: dict[str, JSONValue] | None,
        auto_state: dict[str, JSONValue] | None = None,
        enforce_plan_guard: bool,
    ) -> None: ...

    def _build_tool_gateway(self, *, budget: RunBudget | None = None) -> ToolGateway: ...

    def _get_main_brain(self) -> Brain: ...


@dataclass(frozen=True)
class PlanStepExecution:
    """Терминальное состояние одного шага плана после loop-выполнения."""

    step_id: str
    description: str
    status: StepStatus
    operation: str | None
    result: str
    tool_calls_used: int
    outcome: RunOutcome
    typed_error: dict[str, JSONValue] | None = None

    def snapshot(self) -> dict[str, JSONValue]:
        """Форма, которую понимает ``_apply_step_results_to_plan``."""
        snapshot: dict[str, JSONValue] = {
            "step_id": self.step_id,
            "description": self.description,
            "status": self.status,
            "operation": self.operation,
            "result": self.result,
            "tool_calls_used": self.tool_calls_used,
            "changes": [],
        }
        if self.typed_error is not None:
            snapshot["typed_error"] = dict(self.typed_error)
        return snapshot


@dataclass(frozen=True)
class PlanExecuteResult:
    """Итог выполнения утверждённого плана через canonical loop."""

    plan_id: str
    plan_hash: str
    plan_revision: int
    task_id: str
    steps: tuple[PlanStepExecution, ...]
    outcome: RunOutcome
    tool_calls_used: int
    typed_error: dict[str, JSONValue] | None = None

    @property
    def cancelled(self) -> bool:
        return self.outcome.terminal_reason is TerminalReason.CANCELLED


@dataclass(frozen=True)
class PlanLoopCheckpoint:
    """Пауза loop-выполнения плана на approval."""

    checkpoint_id: str
    plan_id: str
    plan_hash: str
    task_id: str
    session_id: str
    step_id: str
    step_index: int
    completed_steps: tuple[PlanStepExecution, ...]
    continuation: ToolLoopContinuation
    main_config: ModelConfig | None
    plan_revision: int
    workspace_root: str | None
    brain: object = field(compare=False, repr=False)
    # E05-T02 round 3 (F2): the trusted criterion hash fixed at run
    # start, carried across resume — a Makefile planted mid-run (or
    # replaced before a pause) never becomes the criterion. ``None``
    # with ``verifier_criterion_rejected=False`` means no criterion
    # was pinned at run start (no Makefile); ``rejected=True`` means
    # the run-start safe read refused the Makefile. Defaults keep
    # older checkpoints constructible.
    verifier_criterion_sha256: str | None = None
    verifier_criterion_rejected: bool = False
    # E05-T02 round 14 (F1): the verification seconds the run already
    # spent, carried across resume — the 600 s cumulative budget is
    # for the whole plan run, not per resume segment (same pattern as
    # the criterion hash above). ``0.0`` for a fresh run. Defaults
    # keep older checkpoints constructible.
    verification_seconds_spent: float = 0.0


class PlanLoopCheckpoints:
    """In-memory хранилище пауз loop-выполнения плана."""

    def __init__(self) -> None:
        self._checkpoints: dict[str, PlanLoopCheckpoint] = {}

    def create(self, checkpoint: PlanLoopCheckpoint) -> None:
        self._checkpoints[checkpoint.checkpoint_id] = checkpoint

    def take(self, checkpoint_id: str) -> PlanLoopCheckpoint | None:
        return self._checkpoints.pop(checkpoint_id, None)

    def peek(self, checkpoint_id: str) -> PlanLoopCheckpoint | None:
        return self._checkpoints.get(checkpoint_id)

    def __contains__(self, checkpoint_id: str) -> bool:
        return checkpoint_id in self._checkpoints

    def __len__(self) -> int:
        return len(self._checkpoints)

    def clear_session(self, session_id: str) -> None:
        """Сбрасывает паузы сессии (паритет reset_runtime_transient_state)."""
        stale = [
            checkpoint_id
            for checkpoint_id, checkpoint in self._checkpoints.items()
            if checkpoint.session_id == session_id
        ]
        for checkpoint_id in stale:
            del self._checkpoints[checkpoint_id]


@dataclass(frozen=True)
class ValidatedPlan:
    """План после проверки статуса, привязки, хеша и структуры шагов."""

    plan_id: str
    plan_hash: str
    plan_revision: int
    steps: tuple[dict[str, JSONValue], ...]


class PlanLoopApprovalPending(Exception):
    """Loop запросил approval на шаге плана: выполнение приостановлено.

    Несёт чекпоинт для resume через ``run_plan_runner``.
    """

    def __init__(self, *, checkpoint: PlanLoopCheckpoint, approval: ApprovalRequest) -> None:
        super().__init__("plan_loop_approval_pending")
        self.checkpoint = checkpoint
        self.approval = approval


def _step_tool(step: dict[str, JSONValue]) -> str:
    allowed = step.get("allowed_tool_kinds")
    if isinstance(allowed, list) and allowed and isinstance(allowed[0], str):
        return allowed[0]
    raise PlanExecutionBindingError("plan_step_tool_missing")


def _step_tool_args(step: dict[str, JSONValue]) -> dict[str, JSONValue]:
    inputs = step.get("inputs")
    if not isinstance(inputs, dict):
        raise PlanExecutionBindingError("plan_step_inputs_missing")
    tool_args = inputs.get("tool_args")
    if not isinstance(tool_args, dict):
        raise PlanExecutionBindingError("plan_step_tool_args_missing")
    return tool_args


def validate_approved_plan(
    *,
    plan: dict[str, JSONValue],
    task: dict[str, JSONValue],
    plan_hash_fn: Callable[[dict[str, JSONValue]], str],
) -> ValidatedPlan:
    """Проверяет статус, привязку и хеш плана и структуру его шагов.

    Подмена plan hash/revision блокируется здесь: хеш пересчитывается из
    содержимого плана, id/hash сверяются с task-привязкой. Ревизия —
    CAS-счётчик, а не привязка контента: она растёт при каждом обновлении
    статуса шага (plan_mark_step), поэтому пакет, скомпилированный при
    запуске task, всегда отстаёт от живого плана. Для ревизии пакета
    проверяется только монотонность: пакет из ревизии новее живой
    невозможен и отклоняется. Возвращает шаги плана (та же валидация
    структуры, что и ``compile_plan_to_task_packet``: ровно один
    инструмент на шаг, operation совпадает с allowed_tool_kinds[0]).
    """
    status = plan.get("status")
    if status not in {"approved", "running"}:
        raise PlanExecutionBindingError(
            f"plan_not_approved: выполнить можно только approved план, статус {status!r}."
        )
    plan_id = plan.get("plan_id")
    plan_hash = plan.get("plan_hash")
    plan_revision = plan.get("plan_revision")
    if not isinstance(plan_id, str) or not plan_id.strip():
        raise PlanExecutionBindingError("plan_id отсутствует или не строка.")
    if not isinstance(plan_hash, str) or not plan_hash.strip():
        raise PlanExecutionBindingError("plan_hash отсутствует или не строка.")
    if type(plan_revision) is not int or plan_revision <= 0:
        raise PlanExecutionBindingError("plan_revision должен быть положительным int.")
    for key in ("plan_id", "plan_hash"):
        if task.get(key) != plan.get(key):
            raise PlanExecutionBindingError(
                f"plan_binding_mismatch: task.{key} не совпадает с планом."
            )
    # Ревизия живёт не в task (normalize_task_payload её не несёт), а в
    # контексте task_packet, скомпилированного из плана при execute.
    # Ревизия живого плана только растёт (статусы шагов), поэтому
    # равенство здесь невозможно: пакет из ревизии новее живой —
    # подмена, пакет из более старой ревизии — норма.
    packet = task.get("task_packet")
    if isinstance(packet, dict):
        context = packet.get("context")
        if isinstance(context, dict) and "plan_revision" in context:
            packet_revision = context.get("plan_revision")
            if type(packet_revision) is not int or packet_revision <= 0:
                raise PlanExecutionBindingError(
                    "plan_binding_mismatch: task_packet.plan_revision не положительный int."
                )
            if packet_revision > plan_revision:
                raise PlanExecutionBindingError(
                    "plan_binding_mismatch: task_packet.plan_revision новее плана."
                )
    if plan_hash_fn(plan) != plan_hash:
        raise PlanExecutionBindingError(
            "plan_binding_mismatch: plan_hash не совпадает с содержимым плана."
        )
    steps_raw = plan.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        raise PlanExecutionBindingError("plan.steps должен содержать хотя бы один шаг.")
    steps: list[dict[str, JSONValue]] = []
    total_expected = 0
    for index, item in enumerate(steps_raw):
        if not isinstance(item, dict):
            raise PlanExecutionBindingError(f"plan.steps[{index}] должен быть объектом.")
        step_id = item.get("step_id")
        title = item.get("title")
        description = item.get("description")
        if not isinstance(step_id, str) or not step_id.strip():
            raise PlanExecutionBindingError(f"plan.steps[{index}].step_id обязателен.")
        if not isinstance(title, str) or not title.strip():
            raise PlanExecutionBindingError(f"plan.steps[{index}].title обязателен.")
        if not isinstance(description, str):
            raise PlanExecutionBindingError(f"plan.steps[{index}].description должен быть строкой.")
        allowed_raw = item.get("allowed_tool_kinds")
        allowed = (
            [tool.strip() for tool in allowed_raw if isinstance(tool, str) and tool.strip()]
            if isinstance(allowed_raw, list)
            else []
        )
        if len(allowed) != 1:
            raise PlanExecutionBindingError(
                f"plan.steps[{index}].allowed_tool_kinds должен содержать ровно один инструмент."
            )
        inputs_raw = item.get("inputs")
        if not isinstance(inputs_raw, dict):
            raise PlanExecutionBindingError(f"plan.steps[{index}].inputs должен быть объектом.")
        if inputs_raw.get("operation") != allowed[0]:
            raise PlanExecutionBindingError(
                f"plan.steps[{index}].inputs.operation должен совпадать с allowed_tool_kinds[0]."
            )
        if not isinstance(inputs_raw.get("tool_args"), dict):
            raise PlanExecutionBindingError(
                f"plan.steps[{index}].inputs.tool_args должен быть объектом."
            )
        # E05-T02: expected_postconditions — часть утверждённого
        # содержимого шага. Невалидная запись — сломанный критерий
        # приёмки, а не молча отброшенное поле: шаг отклоняется до
        # любого эффекта, как любая другая ошибка структуры.
        # Две записи на один subject — противоречивый bar (binder
        # держал бы только первую и молча терял вторую): шаг тоже
        # отклоняется (F2, local review).
        expected_raw = item.get("expected_postconditions")
        if expected_raw is not None:
            if not isinstance(expected_raw, list):
                raise PlanExecutionBindingError(
                    f"plan.steps[{index}].expected_postconditions должен быть списком."
                )
            seen_subjects: set[tuple[str, str]] = set()
            parsed: list[Postcondition] = []
            for entry in expected_raw:
                try:
                    postcondition = Postcondition.from_json(entry)
                except ValueError as exc:
                    raise PlanExecutionBindingError(
                        f"plan.steps[{index}].expected_postconditions invalid: {exc}"
                    ) from exc
                subject = (postcondition.kind.value, check_identity(postcondition))
                if subject in seen_subjects:
                    raise PlanExecutionBindingError(
                        f"plan.steps[{index}].expected_postconditions duplicate subject: "
                        f"{postcondition.kind.value}:{check_identity(postcondition)}."
                    )
                seen_subjects.add(subject)
                parsed.append(postcondition)
            # F3 (Codex round 3): the (kind, identity) check above
            # lets file_exists:/x + file_absent:/x through (kinds
            # differ), but at execution at least one of them
            # inevitably fails and a correct step can never become
            # DONE. Reject before any effect.
            contradiction = find_contradictory_file_state(parsed)
            if contradiction is not None:
                earlier, later = contradiction
                raise PlanExecutionBindingError(
                    f"plan.steps[{index}].expected_postconditions contradictory: "
                    f"{check_name(earlier)} и {check_name(later)} "
                    f"на пути {check_identity(later)}."
                )
            # F2 (Codex round 4): per-step limit, enforced at
            # execution validation too — a plan that bypassed the
            # edit surface still cannot run an unbounded bar.
            if len(parsed) > MAX_EXPECTED_POSTCONDITIONS_PER_STEP:
                raise PlanExecutionBindingError(
                    f"plan.steps[{index}].expected_postconditions превышает лимит "
                    f"{MAX_EXPECTED_POSTCONDITIONS_PER_STEP} проверок на шаг "
                    f"(получено {len(parsed)})."
                )
            # F2 (Codex round 7): total cap across the whole plan —
            # the per-step cap alone lets a 50-step plan carry one
            # custom_command per step (~25 hours of sequential
            # verification). A plan that bypassed the edit surface
            # still cannot run an unbounded total bar.
            total_expected += len(parsed)
            if total_expected > MAX_EXPECTED_POSTCONDITIONS_PER_PLAN:
                raise PlanExecutionBindingError(
                    f"plan.steps[{index}].expected_postconditions: суммарный лимит "
                    f"{MAX_EXPECTED_POSTCONDITIONS_PER_PLAN} проверок на план "
                    f"превышен (получено {total_expected})."
                )
        steps.append(item)
    return ValidatedPlan(
        plan_id=plan_id,
        plan_hash=plan_hash,
        plan_revision=plan_revision,
        steps=tuple(steps),
    )


def _step_messages(*, plan: dict[str, JSONValue], step: dict[str, JSONValue]) -> list[LLMMessage]:
    plan_id = str(plan.get("plan_id"))
    revision = plan.get("plan_revision")
    acceptance_raw = step.get("acceptance_checks")
    acceptance = (
        [item.strip() for item in acceptance_raw if isinstance(item, str) and item.strip()]
        if isinstance(acceptance_raw, list)
        else []
    )
    system = (
        "Ты выполняешь утверждённый план. Работай только предложенным инструментом "
        "и только в рамках текущего шага. Не вызывай другие инструменты. "
        "Когда шаг выполнен, ответь коротко, что сделано."
    )
    user = (
        f"План {plan_id} (ревизия {revision}). Цель: {plan.get('goal')}\n"
        f"Шаг {step.get('step_id')}: {step.get('title')}\n"
        f"Описание: {step.get('description')}\n"
        f"Инструмент шага: {_step_tool(step)}\n"
        f"Аргументы инструмента: {json.dumps(_step_tool_args(step), ensure_ascii=False)}\n"
        f"Критерии приёмки: {'; '.join(acceptance) if acceptance else 'не заданы'}"
    )
    return [
        LLMMessage(role="system", content=system),
        LLMMessage(role="user", content=user),
    ]


def _run_step_loop(
    *,
    agent: PlanExecuteAgentProtocol,
    plan: dict[str, JSONValue],
    step: dict[str, JSONValue],
    budget: RunBudget,
    cancellation_token: asyncio.Event | None,
    continuation: ToolLoopContinuation | None = None,
) -> AgentToolLoopResult:
    """Один AgentToolLoop на шаг плана с gateway из RunSpec intent=execute.

    Перед построением gateway runtime state агента ставится на этот шаг
    (как это делает MWV worker): mode=act, active_plan — утверждённый
    план, active_task — snapshot с current_step_id шага, plan guard on.
    Gateway строит замороженный RunSpec; listing при включённом guard
    возвращает ровно allowed tools шага, а loop не может вызвать
    инструмент вне listing.

    Loop шага ограничен одним вызовом инструмента (``max_tool_calls=1``):
    повторный dispatch блокируется лимитом до Gateway, а continuation
    несёт лимит дальше — продолжение после approval тоже не даёт второго
    вызова.
    """
    step_id = str(step.get("step_id"))
    task_snapshot: dict[str, JSONValue] = {
        "plan_id": plan.get("plan_id"),
        "plan_hash": plan.get("plan_hash"),
        "current_step_id": step_id,
    }
    agent.set_runtime_state(
        mode="act",
        active_plan=plan,
        active_task=task_snapshot,
        auto_state=getattr(agent, "runtime_auto_state", None),
        enforce_plan_guard=True,
    )
    gateway = agent._build_tool_gateway(budget=budget)
    policy = gateway.run_policy
    if policy is None or policy.mode != "act" or not policy.enforce_plan_guard:
        raise PlanExecutionBindingError(
            "plan_execute_requires_execute_spec: gateway построен без act + plan guard."
        )
    specs = agent.tool_registry.list_tool_specs(policy=policy)
    tool_name = _step_tool(step)
    if tool_name not in {spec.name for spec in specs}:
        raise PlanExecutionBindingError(
            f"plan_step_tool_unavailable: инструмент шага {tool_name!r} недоступен в loop."
        )
    # Выполнять loop в контексте проверенного workspace сессии/пакета:
    # workspace tools и ToolGateway._workspace_binding читают root из
    # ContextVar, а apply_agent_runtime_state ставит только атрибут
    # агента (как было у MWV worker через workspace_root_context).
    # Шаг выполняет ровно один вызов утверждённого инструмента: лимит
    # loop блокирует второй dispatch до Gateway (второй вызов с теми же
    # аргументами — чистый повтор эффекта, с другими его уже отсекает
    # plan guard). Лимит несёт сам loop: continuation сохраняет
    # max_tool_calls, поэтому продолжение после approval тоже не даёт
    # второго dispatch.
    step_budget = replace(budget, max_tool_calls=1)
    step_messages = _step_messages(plan=plan, step=step)
    context = build_production_context(
        # On resume the loop generates with continuation.config;
        # transform budget from the same route (Slice 86).
        config=effective_route_config(agent.main_config, continuation),
        initial_messages=(continuation.history if continuation is not None else step_messages),
        result_factory=GenerationTransformResult,
    )
    with workspace_root_context(agent.runtime_workspace_root):
        try:
            return AgentToolLoop(**step_budget.loop_kwargs()).run(
                brain=agent._get_main_brain(),
                gateway=gateway,
                messages=step_messages,
                tools=specs,
                config=agent.main_config,
                continuation=continuation,
                on_generation_request=context.observe,
                transform_generation_request=context.transform,
                cancellation_token=cancellation_token,
            )
        finally:
            log_context_summary(getattr(agent, "tracer", None), context, "plan_step")


_MAX_STEP_OUTPUT_VALUE_CHARS = 2000


def _truncate_step_value(value: JSONValue) -> JSONValue:
    """Обрезает длинные строковые значения вывода шага с явной пометкой.

    Результат шага — читаемый артефакт (evidence плана, execution
    payload), а не blob-хранилище: base64 изображения целиком сюда не
    влезает. Структура данных сохраняется, а обрезанное значение явно
    помечается своей полной длиной.
    """
    if isinstance(value, str) and len(value) > _MAX_STEP_OUTPUT_VALUE_CHARS:
        return value[:_MAX_STEP_OUTPUT_VALUE_CHARS] + f"…[обрезано, всего {len(value)} символов]"
    if isinstance(value, dict):
        return {key: _truncate_step_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_truncate_step_value(item) for item in value]
    return value


def _step_tool_output_text(loop_result: AgentToolLoopResult) -> str:
    """Результаты успешных вызовов шага (без текста модели).

    Данные вызова — часть evidence шага независимо от того, пересказала
    ли их модель: краткий ответ «Готово» не должен их терять.
    """
    parts: list[str] = []
    for executed in loop_result.tool_calls:
        if not executed.result.ok or not executed.result.data:
            continue
        data = _truncate_step_value(executed.result.data)
        parts.append(
            f"{executed.call.name}: {json.dumps(data, ensure_ascii=False, sort_keys=True)}"
        )
    return " ".join(parts)


def _step_output_text(loop_result: AgentToolLoopResult) -> str:
    """Полезный вывод шага: текст модели и результаты успешных вызовов.

    Сохраняется отдельно от статуса шага: UNVERIFIED (или ошибка loop
    после выполненных вызовов) не означает отсутствия данных — например,
    URL сгенерированного изображения живёт в финальном тексте модели,
    а данные вызова — в ToolResult. Пустые результаты не шумят.
    """
    parts: list[str] = []
    text = loop_result.text.strip()
    if text:
        parts.append(f"Вывод модели: {text}")
    tool_output = _step_tool_output_text(loop_result)
    if tool_output:
        parts.append(tool_output)
    return " ".join(parts)


StepVerificationHook = Callable[[dict[str, JSONValue], AgentToolLoopResult], Verification | None]
"""Hook that verifies one cleanly finished step (E05-T01, T02 seam).

The hook receives the step and its loop result and returns the typed
verification for that step (e.g. from ``VerifierRuntime`` over the
step's bound postconditions), or ``None`` when the step has no typed
checks. It runs only on the clean-finish path: an error, a failed
call or a cancelled loop already determines the step outcome, and no
verification can rescue it. A ``None`` return keeps the legacy
behaviour (state-changing step without proof is UNVERIFIED, never DONE).
"""


def _step_execution(
    *,
    step: dict[str, JSONValue],
    loop_result: AgentToolLoopResult,
    state_changing: bool,
    verification: Verification | None = None,
    binding_notes: Sequence[str] = (),
) -> PlanStepExecution:
    """Выводит терминальное состояние шага из результата loop.

    Шаг done — только при чистом завершении loop и ``is_full_done`` его
    outcome. Любой упавший вызов, ноль вызовов или loop-ошибка — failed.
    Отмена (cancelled) здесь не отображается: её обрабатывает
    ``_cancelled_step_execution`` в executor — частичный шаг сохраняется
    как failed с фактическим числом вызовов, а общий исход — CANCELLED.

    ``binding_notes`` — записи binder'а (E05-T02: например, какие
    suggestions вытеснены expected-условиями); дописываются в текст
    результата шага, чтобы вытеснение было видно, а не молча терялось.
    """
    step_id = str(step.get("step_id"))
    description = str(step.get("description"))
    tool_name = _step_tool(step)
    tool_calls_used = len(loop_result.tool_calls)
    if loop_result.error is not None:
        outcome = outcome_from_loop_result(loop_result, state_changing=state_changing)
        result_text = f"Ошибка loop: {loop_result.error}"
        preserved = _step_output_text(loop_result)
        if preserved:
            # Ошибка после выполненных вызовов (в т.ч. блокировка
            # повторного dispatch лимитом шага) не должна терять их вывод.
            result_text += f" Сохранённый вывод: {preserved}"
        return PlanStepExecution(
            step_id=step_id,
            description=description,
            status="failed",
            operation=tool_name,
            result=result_text,
            tool_calls_used=tool_calls_used,
            outcome=outcome,
            typed_error=loop_result.typed_error,
        )
    failed_calls = [call for call in loop_result.tool_calls if not call.result.ok]
    if failed_calls:
        first = failed_calls[0]
        outcome = RunOutcome(
            phase=RunPhase.TERMINAL,
            terminal_reason=TerminalReason.FAILED,
            disposition=Disposition.NONE,
            verification=Verification(
                outcome=VerificationOutcome.UNKNOWN,
                checks=(
                    PostconditionCheck(
                        name="tool_call",
                        passed=False,
                        detail=first.result.error or "tool call failed",
                    ),
                ),
                source="plan_execute",
            ),
            state_changing=state_changing,
        )
        return PlanStepExecution(
            step_id=step_id,
            description=description,
            status="failed",
            operation=tool_name,
            result=f"Вызов {first.call.name} завершился ошибкой: {first.result.error}",
            tool_calls_used=tool_calls_used,
            outcome=outcome,
        )
    if not loop_result.tool_calls:
        outcome = RunOutcome(
            phase=RunPhase.TERMINAL,
            terminal_reason=TerminalReason.FAILED,
            disposition=Disposition.NONE,
            verification=Verification(
                outcome=VerificationOutcome.UNKNOWN,
                checks=(
                    PostconditionCheck(
                        name="tool_calls",
                        passed=False,
                        detail="шаг не выполнил ни одного вызова инструмента",
                    ),
                ),
                source="plan_execute",
            ),
            state_changing=state_changing,
        )
        return PlanStepExecution(
            step_id=step_id,
            description=description,
            status="failed",
            operation=tool_name,
            result="Шаг не выполнил ни одного вызова инструмента.",
            tool_calls_used=0,
            outcome=outcome,
        )
    outcome = outcome_from_loop_result(
        loop_result, state_changing=state_changing, verification=verification
    )
    if outcome.is_full_done:
        result_text = loop_result.text.strip() or "Шаг выполнен."
        tool_output = _step_tool_output_text(loop_result)
        if tool_output:
            # Данные read-only вызова (например, текст прочитанного файла)
            # — часть результата шага: краткий ответ модели их не заменяет.
            result_text += f" Сохранённый вывод: {tool_output}"
        if binding_notes:
            result_text += " " + " ".join(binding_notes)
        return PlanStepExecution(
            step_id=step_id,
            description=description,
            status="done",
            operation=tool_name,
            result=result_text,
            tool_calls_used=tool_calls_used,
            outcome=outcome,
        )
    result_text = f"Шаг выполнен, но результат не подтверждён ({outcome.ui_label})."
    preserved = _step_output_text(loop_result)
    if preserved:
        # Отсутствие postcondition — не отсутствие данных: вывод шага
        # (текст модели, результаты вызовов) сохраняется отдельно от
        # статуса UNVERIFIED.
        result_text += f" Сохранённый вывод: {preserved}"
    if binding_notes:
        result_text += " " + " ".join(binding_notes)
    return PlanStepExecution(
        step_id=step_id,
        description=description,
        status="done",
        operation=tool_name,
        result=result_text,
        tool_calls_used=tool_calls_used,
        outcome=outcome,
    )


def _cancelled_step_execution(
    *, step: dict[str, JSONValue], loop_result: AgentToolLoopResult, state_changing: bool
) -> PlanStepExecution:
    """Частичный шаг, отменённый после уже выполненных вызовов.

    Отмена не откатывает произведённые эффекты: выполненные вызовы
    сохраняются с фактическим числом, а шаг НЕ объявляется done —
    он failed, и план завершается CANCELLED.
    """
    calls = len(loop_result.tool_calls)
    return PlanStepExecution(
        step_id=str(step.get("step_id")),
        description=str(step.get("description")),
        status="failed",
        operation=_step_tool(step),
        result=(
            f"Шаг отменён после {calls} выполненных вызовов; произведённые эффекты не откатываются."
        ),
        tool_calls_used=calls,
        outcome=RunOutcome(
            phase=RunPhase.TERMINAL,
            terminal_reason=TerminalReason.CANCELLED,
            disposition=Disposition.NONE,
            verification=Verification.unknown(source="plan_execute"),
            state_changing=state_changing,
        ),
    )


def _binding_failed_step_execution(
    *, step: dict[str, JSONValue], error: str, state_changing: bool
) -> PlanStepExecution:
    """Шаг, чей инструмент стал недоступен после уже выполненных шагов.

    Привязка проверяется перед dispatch шага, но отказ может прийти уже
    после эффектов предыдущих шагов (инструмент отключили после
    утверждения плана). Терять выполненный prefix нельзя: текущий шаг
    сохраняется как failed с причиной отказа, а план завершается FAILED.
    """
    return PlanStepExecution(
        step_id=str(step.get("step_id")),
        description=str(step.get("description")),
        status="failed",
        operation=_step_tool(step),
        result=f"Инструмент шага недоступен: {error}",
        tool_calls_used=0,
        outcome=RunOutcome(
            phase=RunPhase.TERMINAL,
            terminal_reason=TerminalReason.FAILED,
            disposition=Disposition.NONE,
            verification=Verification(
                outcome=VerificationOutcome.UNKNOWN,
                checks=(
                    PostconditionCheck(
                        name="step_tool_available",
                        passed=False,
                        detail=error,
                    ),
                ),
                source="plan_execute",
            ),
            state_changing=state_changing,
        ),
    )


def _overall_outcome(
    *,
    steps: tuple[PlanStepExecution, ...],
    any_state_changing: bool,
    cancelled: bool,
) -> RunOutcome:
    """Сводит per-step outcomes в общий исход плана."""
    if cancelled:
        return RunOutcome(
            phase=RunPhase.TERMINAL,
            terminal_reason=TerminalReason.CANCELLED,
            disposition=Disposition.NONE,
            verification=Verification.unknown(source="plan_execute"),
            state_changing=any_state_changing,
        )
    for step in steps:
        reason = step.outcome.terminal_reason
        if reason is TerminalReason.ABORTED:
            return RunOutcome(
                phase=RunPhase.TERMINAL,
                terminal_reason=TerminalReason.ABORTED,
                disposition=Disposition.NONE,
                verification=Verification(
                    outcome=VerificationOutcome.UNKNOWN,
                    checks=(
                        PostconditionCheck(
                            name="step_aborted",
                            passed=False,
                            detail=f"шаг {step.step_id} остановлен политикой",
                        ),
                    ),
                    source="plan_execute",
                ),
                state_changing=any_state_changing,
            )
        if reason is TerminalReason.FAILED:
            return RunOutcome(
                phase=RunPhase.TERMINAL,
                terminal_reason=TerminalReason.FAILED,
                disposition=Disposition.NONE,
                verification=Verification(
                    outcome=VerificationOutcome.UNKNOWN,
                    checks=(
                        PostconditionCheck(
                            name="step_failed",
                            passed=False,
                            detail=step.result,
                        ),
                    ),
                    source="plan_execute",
                ),
                state_changing=any_state_changing,
            )
    if all(step.outcome.is_full_done for step in steps):
        if not any_state_changing:
            verification = Verification.not_applicable(source="plan_execute")
        else:
            # E05-T01: a state-changing plan is full DONE only when the
            # steps' own verification evidence combines to PASSED. The
            # old code hardcoded UNKNOWN here, dropping the step
            # evidence — no state-changing plan could ever be full DONE
            # at the plan level, even with every step confirmed.
            verification = combine_verifications(
                [step.outcome.verification for step in steps],
                source="plan_execute",
            ) or Verification.unknown(source="plan_execute")
        return RunOutcome(
            phase=RunPhase.TERMINAL,
            terminal_reason=TerminalReason.COMPLETED,
            disposition=Disposition.FULL,
            verification=verification,
            state_changing=any_state_changing,
        )
    unverified = [step for step in steps if not step.outcome.is_full_done]
    # A step check that disproved its postcondition is FAILED, not
    # UNKNOWN: combine the steps' own verification evidence, so a
    # confirmed mismatch survives plan-level aggregation. Steps with
    # no evidence keep the per-step row naming them unverified.
    combined = combine_verifications(
        [step.outcome.verification for step in steps],
        source="plan_execute",
    )
    if combined is not None and combined.outcome is VerificationOutcome.FAILED:
        verification = Verification(
            outcome=VerificationOutcome.FAILED,
            checks=tuple(combined.checks)
            + tuple(
                PostconditionCheck(
                    name="step_verification",
                    passed=False,
                    detail=f"шаг {step.step_id}: {step.outcome.ui_label}",
                )
                for step in unverified
            ),
            source="plan_execute",
        )
    else:
        verification = Verification(
            outcome=VerificationOutcome.UNKNOWN,
            checks=tuple(
                PostconditionCheck(
                    name="step_verification",
                    passed=False,
                    detail=f"шаг {step.step_id}: {step.outcome.ui_label}",
                )
                for step in unverified
            ),
            source="plan_execute",
        )
    return RunOutcome(
        phase=RunPhase.TERMINAL,
        terminal_reason=TerminalReason.COMPLETED,
        disposition=Disposition.FULL,
        verification=verification,
        state_changing=any_state_changing,
    )


def _finish_result(
    *,
    plan_id: str,
    plan_hash: str,
    plan_revision: int,
    task_id: str,
    steps: tuple[PlanStepExecution, ...],
    any_state_changing: bool,
    cancelled: bool,
) -> PlanExecuteResult:
    return PlanExecuteResult(
        plan_id=plan_id,
        plan_hash=plan_hash,
        plan_revision=plan_revision,
        task_id=task_id,
        steps=steps,
        outcome=_overall_outcome(
            steps=steps, any_state_changing=any_state_changing, cancelled=cancelled
        ),
        tool_calls_used=sum(step.tool_calls_used for step in steps),
        typed_error=next(
            (step.typed_error for step in steps if step.typed_error is not None), None
        ),
    )


def _execute_remaining_steps(
    *,
    agent: PlanExecuteAgentProtocol,
    plan: dict[str, JSONValue],
    validated: ValidatedPlan,
    task_id: str,
    session_id: str,
    start_index: int,
    completed: list[PlanStepExecution],
    any_state_changing: bool,
    budget: RunBudget,
    checkpoints: PlanLoopCheckpoints,
    cancellation_token: asyncio.Event | None,
    first_continuation: ToolLoopContinuation | None = None,
    step_verification: StepVerificationHook | None = None,
) -> PlanExecuteResult:
    """Выполняет шаги плана с ``start_index`` через canonical loop.

    Последовательный план: первый же failed/aborted шаг останавливает
    выполнение, остальные шаги не запускаются. Approval на шаге сохраняет
    чекпоинт и поднимает ``PlanLoopApprovalPending``.
    """
    plan_id = validated.plan_id
    plan_hash = validated.plan_hash
    plan_revision = validated.plan_revision
    steps = validated.steps
    done = list(completed)
    state_changing = any_state_changing
    for index in range(start_index, len(steps)):
        step = steps[index]
        if cancellation_token is not None and cancellation_token.is_set():
            return _finish_result(
                plan_id=plan_id,
                plan_hash=plan_hash,
                plan_revision=plan_revision,
                task_id=task_id,
                steps=tuple(done),
                any_state_changing=state_changing,
                cancelled=True,
            )
        tool_name = _step_tool(step)
        descriptor = agent.tool_registry.get_descriptor(tool_name)
        step_changing = descriptor is None or descriptor.capability != "read"
        state_changing = state_changing or step_changing
        continuation = first_continuation if index == start_index else None
        try:
            loop_result = _run_step_loop(
                agent=agent,
                plan=plan,
                step=step,
                budget=budget,
                cancellation_token=cancellation_token,
                continuation=continuation,
            )
        except ToolLoopExecutionError as exc:
            # Loop начался и упал (следующий запрос к модели после
            # выполненных вызовов). Отказ валидации до dispatch
            # (PlanExecutionBindingError / PlanLoopContinuationUnavailable)
            # ловится отдельным handler ниже: без выполненных шагов
            # чекпоинт resume сохраняется. А здесь continuation уже
            # недействительна как повтор: выполненный
            # prefix сохраняется как failed-шаг, план завершается FAILED,
            # и runner потребляет чекпоинт — повторное подтверждение не
            # воспроизведёт выполненные вызовы.
            executed = _step_execution(
                step=step, loop_result=exc.result, state_changing=step_changing
            )
            done.append(executed)
            return _finish_result(
                plan_id=plan_id,
                plan_hash=plan_hash,
                plan_revision=plan_revision,
                task_id=task_id,
                steps=tuple(done),
                any_state_changing=state_changing,
                cancelled=False,
            )
        except PlanExecutionBindingError as exc:
            # Привязка шага сломалась после уже выполненных в этом запуске
            # шагов (инструмент отключили после утверждения плана): терять
            # выполненный prefix нельзя — текущий шаг сохраняется как failed
            # с причиной, план завершается FAILED, runner потребляет
            # чекпоинт (тот же класс, что отмена и ошибка loop после
            # выполненных вызовов). Если в этом запуске ещё ничего не
            # выполнено (done == completed), отказ — до любого эффекта:
            # пробросить наружу, чтобы resume сохранил чекпоинт, а свежий
            # запуск упал общей ошибкой без потерянных эффектов.
            if len(done) == len(completed):
                raise
            done.append(
                _binding_failed_step_execution(
                    step=step, error=str(exc), state_changing=step_changing
                )
            )
            return _finish_result(
                plan_id=plan_id,
                plan_hash=plan_hash,
                plan_revision=plan_revision,
                task_id=task_id,
                steps=tuple(done),
                any_state_changing=state_changing,
                cancelled=False,
            )
        except ApprovalRequired as exc:
            if exc.continuation is None:
                raise RuntimeError("plan_loop_approval_without_continuation") from exc
            checkpoint = PlanLoopCheckpoint(
                checkpoint_id=f"plan-loop-{uuid.uuid4().hex}",
                plan_id=plan_id,
                plan_hash=plan_hash,
                task_id=task_id,
                session_id=session_id,
                step_id=str(step.get("step_id")),
                step_index=index,
                completed_steps=tuple(done),
                continuation=exc.continuation,
                main_config=agent.main_config,
                plan_revision=plan_revision,
                workspace_root=agent.runtime_workspace_root,
                brain=agent._get_main_brain(),
                # E05-T02 round 3 (F2): the trusted criterion hash is
                # fixed once at run start and carried across resume —
                # a Makefile planted mid-run (or before a pause) never
                # becomes the criterion (same rule as Auto's frame).
                # getattr with defaults: plain-function hooks (T01)
                # carry no pin.
                verifier_criterion_sha256=getattr(
                    step_verification, "captured_criterion_sha256", None
                ),
                verifier_criterion_rejected=getattr(step_verification, "criterion_rejected", False),
                # E05-T02 round 14 (F1): the spent verification
                # budget, same getattr pattern — plain-function hooks
                # (T01) carry no budget, so a fresh 0.0.
                verification_seconds_spent=getattr(
                    step_verification, "verification_seconds_spent", 0.0
                ),
            )
            checkpoints.create(checkpoint)
            raise PlanLoopApprovalPending(checkpoint=checkpoint, approval=exc.request) from exc
        if loop_result.cancelled:
            if loop_result.tool_calls:
                # Отмена не откатывает эффекты: сохранить частичный шаг
                # с фактическим числом вызовов, не объявляя его done.
                done.append(
                    _cancelled_step_execution(
                        step=step, loop_result=loop_result, state_changing=step_changing
                    )
                )
            return _finish_result(
                plan_id=plan_id,
                plan_hash=plan_hash,
                plan_revision=plan_revision,
                task_id=task_id,
                steps=tuple(done),
                any_state_changing=state_changing,
                cancelled=True,
            )
        verification = step_verification(step, loop_result) if step_verification else None
        if cancellation_token is not None and cancellation_token.is_set():
            # F1 (Codex round 8): the token may have been set after
            # the step-start check but before or during
            # step_verification — the hook had no cancellation wired
            # in before this fix, and a canonical check runs up to
            # 1800 s. The run must not publish completed/DONE for a
            # cancelled run: same shape as the loop_result.cancelled
            # branch above (and Auto's post-verification re-check,
            # round-7 F3) — the step keeps its effects as a cancelled
            # step, never done, and the computed verification is
            # discarded. An already-running check still runs to its
            # own timeout; the outcome after it is never DONE.
            if loop_result.tool_calls:
                done.append(
                    _cancelled_step_execution(
                        step=step, loop_result=loop_result, state_changing=step_changing
                    )
                )
            return _finish_result(
                plan_id=plan_id,
                plan_hash=plan_hash,
                plan_revision=plan_revision,
                task_id=task_id,
                steps=tuple(done),
                any_state_changing=state_changing,
                cancelled=True,
            )
        # E05-T02: hook, построенный make_step_verification_hook, помнит
        # записи о вытесненных suggestions; plain-функции (T01) их не
        # несут — getattr с дефолтом, без изменения протокола hook'а.
        binding_notes: Sequence[str] = ()
        if step_verification is not None:
            notes = getattr(step_verification, "last_binding_notes", ())
            if isinstance(notes, (list, tuple)):
                binding_notes = tuple(str(note) for note in notes)
        executed = _step_execution(
            step=step,
            loop_result=loop_result,
            state_changing=step_changing,
            verification=verification,
            binding_notes=binding_notes,
        )
        done.append(executed)
        if executed.outcome.terminal_reason in {
            TerminalReason.FAILED,
            TerminalReason.ABORTED,
        }:
            return _finish_result(
                plan_id=plan_id,
                plan_hash=plan_hash,
                plan_revision=plan_revision,
                task_id=task_id,
                steps=tuple(done),
                any_state_changing=state_changing,
                cancelled=False,
            )
    return _finish_result(
        plan_id=plan_id,
        plan_hash=plan_hash,
        plan_revision=plan_revision,
        task_id=task_id,
        steps=tuple(done),
        any_state_changing=state_changing,
        cancelled=False,
    )


def execute_approved_plan(
    *,
    agent: PlanExecuteAgentProtocol,
    plan: dict[str, JSONValue],
    task: dict[str, JSONValue],
    session_id: str,
    budget: RunBudget | None = None,
    plan_hash_fn: Callable[[dict[str, JSONValue]], str],
    checkpoints: PlanLoopCheckpoints,
    cancellation_token: asyncio.Event | None = None,
    step_verification: StepVerificationHook | None = None,
) -> PlanExecuteResult:
    """Выполняет утверждённый план как ``intent=execute`` через canonical loop.

    ``step_verification`` (E05-T01, T02 seam): hook, проверяющий чисто
    завершившийся шаг типовыми postconditions. Без него state-changing
    шаг без доказательства остаётся UNVERIFIED (не DONE).
    """
    validated = validate_approved_plan(plan=plan, task=task, plan_hash_fn=plan_hash_fn)
    task_id = task.get("task_id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise PlanExecutionBindingError("task_id отсутствует или не строка.")
    return _execute_remaining_steps(
        agent=agent,
        plan=plan,
        validated=validated,
        task_id=task_id,
        session_id=session_id,
        start_index=0,
        completed=[],
        any_state_changing=False,
        budget=budget if budget is not None else RunBudget(),
        checkpoints=checkpoints,
        cancellation_token=cancellation_token,
        step_verification=step_verification,
    )


def resume_approved_plan(
    *,
    agent: PlanExecuteAgentProtocol,
    checkpoint: PlanLoopCheckpoint,
    plan: dict[str, JSONValue],
    task: dict[str, JSONValue],
    budget: RunBudget | None = None,
    plan_hash_fn: Callable[[dict[str, JSONValue]], str],
    checkpoints: PlanLoopCheckpoints,
    cancellation_token: asyncio.Event | None = None,
    step_verification: StepVerificationHook | None = None,
) -> PlanExecuteResult:
    """Продолжает loop-выполнение плана с сохранённого чекпоинта.

    Проверяет scope паузы (план/контент/шаг/модель/workspace root) до
    первого вызова:
    несовпадение — ``PlanLoopContinuationUnavailable``, а не молчаливый
    перезапуск с другим планом. Ревизия в scope не сравнивается на
    равенство: она растёт при каждом обновлении статуса шага, поэтому
    живой план всегда новее чекпоинта; контент привязан хешем.
    """
    validated = validate_approved_plan(plan=plan, task=task, plan_hash_fn=plan_hash_fn)
    if (
        validated.plan_id != checkpoint.plan_id
        or validated.plan_hash != checkpoint.plan_hash
        or checkpoint.plan_revision > validated.plan_revision
        or str(task.get("task_id")) != checkpoint.task_id
    ):
        raise PlanLoopContinuationUnavailable("plan_loop_continuation_scope_mismatch")
    if (
        checkpoint.step_index >= len(validated.steps)
        or str(validated.steps[checkpoint.step_index].get("step_id")) != checkpoint.step_id
    ):
        raise PlanLoopContinuationUnavailable("plan_loop_continuation_scope_mismatch")
    if (
        agent._get_main_brain() is not checkpoint.brain
        or agent.main_config != checkpoint.main_config
    ):
        raise PlanLoopContinuationUnavailable("plan_loop_continuation_unavailable")
    if checkpoint.workspace_root != agent.runtime_workspace_root:
        # Привязка паузы к исходному workspace root
        # (checkpoint.workspace_root обязан совпадать с текущим root
        # агента): подтверждение, данное в
        # root A, не разрешает эффекты в root B, если root сессии
        # сменили во время ожидания approval. Отказ — до любого
        # эффекта: чекпоинт и decision остаются pending, вернуться
        # можно переключением root обратно и повторным подтверждением.
        raise PlanLoopContinuationUnavailable("plan_loop_continuation_workspace_root_changed")
    completed = list(checkpoint.completed_steps)
    any_state_changing = False
    for done_step in completed:
        descriptor = agent.tool_registry.get_descriptor(done_step.operation or "")
        if descriptor is None or descriptor.capability != "read":
            any_state_changing = True
    return _execute_remaining_steps(
        agent=agent,
        plan=plan,
        validated=validated,
        task_id=checkpoint.task_id,
        session_id=checkpoint.session_id,
        start_index=checkpoint.step_index,
        completed=completed,
        any_state_changing=any_state_changing,
        budget=budget if budget is not None else RunBudget(),
        checkpoints=checkpoints,
        cancellation_token=cancellation_token,
        first_continuation=checkpoint.continuation,
        step_verification=step_verification,
    )
