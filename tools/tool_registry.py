from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from core.user_auth import NEEDS_USER_AUTH, UserAuthRequired
from llm.types import ToolSpec
from shared.models import JSONValue, ToolCallRecord, ToolRequest, ToolResult
from shared.tool_availability import ToolAvailability, availability_of
from shared.tool_capture import ToolCaptureFault
from shared.workspace_binding import WorkspaceConflict, WorkspaceUnavailable
from tools.protocols import Tool
from tools.tool_descriptors import TOOL_METADATA
from tools.tool_logger import ToolCallLogger

if TYPE_CHECKING:
    from core.run_contract import RunPolicy

ToolHandler = Callable[[ToolRequest], ToolResult]
ToolCapability = Literal["read", "write", "exec"]
ToolRiskClass = Literal[
    "read",
    "write",
    "execute",
    "install",
    "network",
    "destructive",
    "privileged",
    "external_side_effect",
]
ExecutionMode = Literal["ask", "plan", "act", "auto", "desktop"]
ExecutionTarget = Literal["sandbox", "desktop"]


@dataclass
class ToolDescriptor:
    name: str
    handler: ToolHandler
    enabled: bool = True
    capability: ToolCapability = "exec"
    risk_classes: list[ToolRiskClass] | None = None
    description: str = ""
    parameters_schema: dict[str, JSONValue] = field(default_factory=dict)
    chat_exposed: bool = False
    model_exposed: bool = True
    confirmed_decision_only: bool = False
    execution_targets: frozenset[ExecutionTarget] = frozenset({"sandbox"})
    # Operations proven read-only for an operation-dispatched tool
    # (materialized from the tool spec at registration). None means the
    # tool is not operation-dispatched: the tool-level capability decides.
    read_only_operations: frozenset[str] | None = None
    # Live health of the backend behind the tool (E04-T04). None means the
    # tool has no backend to qualify and is published as before; a probe's
    # UNKNOWN answer never publishes the tool.
    availability: Callable[[], ToolAvailability] | None = None
    # Why the tool is not published: (reason_code, message, review_required)
    # for the probe result that hid it. The formatter never probes again, so
    # the reported reason is the one that removed the tool (DOT P2 on #338).
    unavailable_detail: Callable[[ToolAvailability], tuple[str, str, bool] | None] | None = None


@dataclass(frozen=True)
class ToolListSnapshot:
    """The model's tool list together with why every other tool is missing.

    Listing and dispatch must agree, so the reason is captured in the same pass
    that produced the list (DOT P2 on #338): a refusal never re-probes health and
    never reports a policy filter as a broken environment.
    """

    specs: list[ToolSpec]
    hidden: dict[str, tuple[str, str, bool]]


CallEffect = Literal["read_only", "state_changing", "unknown"]


def _operation_enum(parameters_schema: dict[str, JSONValue]) -> frozenset[str]:
    """Declared operations of a tool, from its parameters schema.

    The schema enum is the tool's declared contract: an operation outside
    it is not a proven operation of the tool.
    """
    properties = parameters_schema.get("properties")
    if not isinstance(properties, dict):
        return frozenset()
    operation = properties.get("operation")
    if not isinstance(operation, dict):
        return frozenset()
    enum = operation.get("enum")
    if not isinstance(enum, list):
        return frozenset()
    return frozenset(value for value in enum if isinstance(value, str))


def _classify_effect(
    *,
    capability: ToolCapability | None,
    read_only_operations: frozenset[str] | None,
    operation_enum: frozenset[str],
    operation: JSONValue,
) -> CallEffect:
    """Three-way effect classification of one tool call (E05-T03).

    Only a call proven read-only by the tool's authoritative contract
    classifies as read-only. An unknown tool (no capability), an unknown
    operation, or a non-string operation is unknown and must fail closed
    at the call site — it is never treated as read-only.
    """
    if capability is None:
        return "unknown"
    if capability == "read":
        return "read_only"
    if read_only_operations is None:
        return "state_changing"
    if not isinstance(operation, str):
        return "unknown"
    if operation in read_only_operations:
        return "read_only"
    if operation in operation_enum:
        return "state_changing"
    return "unknown"


def classify_call_from_specs(name: str, args: dict[str, JSONValue]) -> CallEffect:
    """Classify a call from the tool specs alone (TOOL_METADATA).

    The specs are the single source of the classification data: the
    registry materializes the same data on its descriptors at
    registration, so both paths always agree. Used when no registry
    instance is available (unit tests, the auto-loop browser channel).
    """
    metadata = TOOL_METADATA.get(name)
    if metadata is None or metadata.capability is None:
        return "unknown"
    return _classify_effect(
        capability=metadata.capability,
        read_only_operations=metadata.read_only_operations,
        operation_enum=_operation_enum(metadata.parameters_schema),
        operation=args.get("operation"),
    )


class ToolRegistry:
    def __init__(
        self,
        logger: logging.Logger | None = None,
        call_logger: ToolCallLogger | None = None,
        safe_block: set[str] | None = None,
        principal_id: str | None = None,
        instance_id: str | None = None,
        registration_allowlist: frozenset[str] | None = None,
    ) -> None:
        self._registration_allowlist = registration_allowlist
        self._tools: dict[str, ToolDescriptor] = {}
        self._logger = logger or logging.getLogger("SlavikAI.ToolRegistry")
        self.principal_id = principal_id
        self.instance_id = instance_id
        if call_logger is None:
            self._call_logger = ToolCallLogger(
                principal_id=principal_id,
                instance_id=instance_id,
            )
        else:
            if principal_id is not None:
                if call_logger.principal_id is None:
                    call_logger.principal_id = principal_id
                elif call_logger.principal_id != principal_id:
                    # Never silently re-attribute another principal's log.
                    raise ValueError("tool call logger principal mismatch")
            if instance_id is not None:
                if call_logger.instance_id is None:
                    call_logger.instance_id = instance_id
                elif call_logger.instance_id != instance_id:
                    raise ValueError("tool call logger instance mismatch")
            self._call_logger = call_logger
        self._safe_mode = False
        self._safe_block = safe_block or set()
        self._mode: ExecutionMode = "act"
        self._execution_target: ExecutionTarget = "sandbox"
        self._active_plan: dict[str, JSONValue] | None = None
        self._active_task: dict[str, JSONValue] | None = None
        self._enforce_plan_guard = False

    def register(
        self,
        name: str,
        handler: Tool | ToolHandler,
        enabled: bool = True,
        capability: ToolCapability = "exec",
        risk_classes: list[str] | None = None,
        description: str = "",
        parameters_schema: dict[str, JSONValue] | None = None,
        chat_exposed: bool = False,
        model_exposed: bool = True,
        confirmed_decision_only: bool = False,
        execution_targets: set[str] | None = None,
        read_only_operations: set[str] | frozenset[str] | None = None,
        availability: Callable[[], ToolAvailability] | None = None,
        unavailable_detail: Callable[[ToolAvailability], tuple[str, str, bool] | None]
        | None = None,
    ) -> None:
        if self._registration_allowlist is not None and name not in self._registration_allowlist:
            return
        if confirmed_decision_only and model_exposed:
            raise ValueError("confirmed_decision_only tool не может быть model_exposed")
        resolved: ToolHandler
        if isinstance(handler, Tool):
            resolved = handler.handle
        else:
            resolved = handler
        metadata = TOOL_METADATA.get(name)
        if read_only_operations is None:
            # No explicit set: take the canonical one from the tool spec,
            # so every registration (production or test) carries the same
            # classification data. Tools without a spec keep None: the
            # tool-level capability decides.
            resolved_operations = metadata.read_only_operations if metadata is not None else None
        else:
            resolved_operations = frozenset(read_only_operations)
        if parameters_schema is None:
            # No explicit schema: the spec is the default, so the declared
            # operation enum is available for classification even when a
            # registration only carries a handler (test registries).
            resolved_schema = dict(metadata.parameters_schema) if metadata is not None else {}
        else:
            resolved_schema = parameters_schema
        self._tools[name] = ToolDescriptor(
            name=name,
            handler=resolved,
            enabled=enabled,
            capability=self._normalize_capability(capability),
            risk_classes=self._normalize_risk_classes(
                risk_classes,
                capability=self._normalize_capability(capability),
            ),
            description=description,
            parameters_schema=resolved_schema,
            chat_exposed=chat_exposed,
            model_exposed=model_exposed,
            confirmed_decision_only=confirmed_decision_only,
            execution_targets=self._normalize_execution_targets(execution_targets),
            read_only_operations=resolved_operations,
            availability=availability,
            unavailable_detail=unavailable_detail,
        )
        self._logger.info(
            "tool_registered",
            extra={
                "tool": name,
                "enabled": enabled,
                "capability": capability,
                "risk_classes": self.get_risk_classes(name),
            },
        )

    def set_enabled(self, name: str, enabled: bool) -> None:
        if name in self._tools:
            self._tools[name].enabled = enabled
            self._logger.info("tool_enabled", extra={"tool": name, "enabled": enabled})

    def is_enabled(self, name: str) -> bool:
        descriptor = self._tools.get(name)
        return bool(descriptor and descriptor.enabled)

    def get_capability(self, name: str) -> ToolCapability | None:
        descriptor = self._tools.get(name)
        if descriptor is None:
            return None
        return descriptor.capability

    def get_risk_classes(self, name: str) -> list[ToolRiskClass]:
        descriptor = self._tools.get(name)
        if descriptor is None or descriptor.risk_classes is None:
            return []
        return list(descriptor.risk_classes)

    def get_descriptor(self, name: str) -> ToolDescriptor | None:
        return self._tools.get(name)

    def classify_call(self, name: str, args: dict[str, JSONValue]) -> CallEffect:
        """Three-way effect classification of one tool call (E05-T03).

        The tool spec is the authority for the classification data: a
        tool with a declared capability in TOOL_METADATA is classified
        from the spec, so a registration carrying a partial schema (test
        doubles) can never make a known operation look unknown. A tool
        without a declared spec capability is classified from its
        descriptor (the registration-time capability); a tool in neither
        is unknown and must fail closed at the call site.
        """
        metadata = TOOL_METADATA.get(name)
        if metadata is not None and metadata.capability is not None:
            return classify_call_from_specs(name, args)
        descriptor = self._tools.get(name)
        if descriptor is None:
            return "unknown"
        return _classify_effect(
            capability=descriptor.capability,
            read_only_operations=descriptor.read_only_operations,
            operation_enum=_operation_enum(descriptor.parameters_schema),
            operation=args.get("operation"),
        )

    def _published(self, descriptor: ToolDescriptor) -> bool:
        """Whether this tool may be listed for the model right now.

        The user's ``enabled`` flag and the run policy decide first; health
        only ever removes a tool. A probe that fails or answers ``UNKNOWN``
        removes it (E04-T04 negative 3): an unproven backend is not a
        capability the model may plan on.
        """
        if descriptor.availability is None:
            return True
        try:
            return availability_of(self._probe(descriptor)).publishes
        except Exception:  # noqa: BLE001 - a failed probe proves nothing
            self._logger.warning("tool_availability_probe_failed", extra={"tool": descriptor.name})
            return False

    def _probe(self, descriptor: ToolDescriptor) -> ToolAvailability:
        """One health answer per listing pass: UNKNOWN when the probe fails."""
        if descriptor.availability is None:
            return ToolAvailability.AVAILABLE
        try:
            return descriptor.availability()
        except Exception:  # noqa: BLE001 - a failed probe proves nothing
            self._logger.warning("tool_availability_probe_failed", extra={"tool": descriptor.name})
            return ToolAvailability.UNKNOWN

    def _hidden_detail(
        self, descriptor: ToolDescriptor, availability: ToolAvailability
    ) -> tuple[str, str, bool]:
        if descriptor.unavailable_detail is not None:
            try:
                detail = descriptor.unavailable_detail(availability)
            except Exception:  # noqa: BLE001 - the note is best effort
                detail = None
            if detail is not None:
                return detail
        if availability is ToolAvailability.UNKNOWN:
            return (
                "sandbox_execution_unverified",
                "Изолированное исполнение не подтверждено: проба среды не дала ответа.",
                False,
            )
        return (
            "sandbox_execution_unavailable",
            "Изолированное исполнение недоступно: проба среды не подтвердила запуск.",
            False,
        )

    def list_tool_specs_snapshot(self, *, policy: RunPolicy | None = None) -> ToolListSnapshot:
        """The published list and the reason of every tool left out of it.

        One pass: the same probe result that hides a tool is the one reported
        if the model asks for it (DOT P2 on #338).
        """
        specs: list[ToolSpec] = []
        hidden: dict[str, tuple[str, str, bool]] = {}
        target = policy.execution_target if policy is not None else "sandbox"
        for descriptor in self._tools.values():
            if not descriptor.enabled:
                hidden[descriptor.name] = (
                    "tool_disabled_by_user",
                    "Инструмент отключён пользователем для этого запуска.",
                    False,
                )
                continue
            if not descriptor.model_exposed or target not in descriptor.execution_targets:
                hidden[descriptor.name] = (
                    "model_tool_not_exposed",
                    "Инструмент не входит в набор для этого режима и цели исполнения.",
                    False,
                )
                continue
            if (
                policy is not None
                and self._mode_policy_error(descriptor.name, descriptor.capability, policy=policy)
                is not None
            ):
                hidden[descriptor.name] = (
                    "model_tool_not_exposed",
                    "Инструмент не разрешён политикой этого запуска.",
                    False,
                )
                continue
            if descriptor.availability is not None:
                availability = self._probe(descriptor)
                if not availability_of(availability).publishes:
                    hidden[descriptor.name] = self._hidden_detail(descriptor, availability)
                    continue
            elif not self._published(descriptor):
                hidden[descriptor.name] = self._hidden_detail(descriptor, ToolAvailability.UNKNOWN)
                continue
            specs.append(
                ToolSpec(
                    name=descriptor.name,
                    description=descriptor.description,
                    parameters_schema=dict(descriptor.parameters_schema),
                )
            )
        return ToolListSnapshot(specs=specs, hidden=hidden)

    def list_tool_specs(self, *, policy: RunPolicy | None = None) -> list[ToolSpec]:
        """Tools the model may see in this run.

        With a policy (the run path), availability is computed from the
        RunSpec: the execution target, the mode capability (ask/plan list
        read-only tools) and, when the plan guard is on, the current
        step's allowed tools. The policy check is the same one `call()`
        applies (`_mode_policy_error`), so listing and calling can never
        disagree. An unknown target lists nothing (fail-closed).

        Without a policy (legacy: plan drafting), the listing is the
        sandbox catalog — the least-privilege target — and never follows
        the registry's global mutable target, so a stale global desktop
        mode cannot smuggle desktop tools into a listing. Plan drafting
        needs the full sandbox catalog (write tools included): drafting
        is planning, not execution; the plan guard enforces the steps
        at execution time.
        """
        if policy is not None and policy.execution_target not in ("sandbox", "desktop"):
            self._logger.warning(
                "tool_list_unknown_target", extra={"target": str(policy.execution_target)}
            )
            return []
        return self.list_tool_specs_snapshot(policy=policy).specs

    def call(
        self,
        request: ToolRequest,
        *,
        bypass_safe_mode: bool = False,
        confirmed_decision: bool = False,
        effect_guard: AbstractContextManager[object] | None = None,
        policy: RunPolicy | None = None,
        dispatch_handler: Callable[[ToolHandler, ToolRequest], ToolResult] | None = None,
    ) -> ToolResult:
        descriptor = self._tools.get(request.name)
        if not descriptor:
            self._logger.warning("tool_not_found", extra={"tool": request.name})
            self._log_call(
                request.name,
                ok=False,
                error="Инструмент не зарегистрирован",
                args=request.args,
            )
            return ToolResult.failure(f"Инструмент {request.name} не зарегистрирован")

        if descriptor.confirmed_decision_only and not confirmed_decision:
            error = (
                f"CONFIRMED_DECISION_REQUIRED: tool '{request.name}' доступен только после "
                "явного подтверждения пользователя."
            )
            self._logger.info(
                "tool_confirmed_decision_blocked",
                extra={"tool": request.name},
            )
            self._log_call(request.name, ok=False, error=error, args=request.args)
            return ToolResult.failure(error)

        # Without a policy there is no run to authorize a desktop target:
        # the least-privilege default (sandbox) applies. A desktop tool
        # requires an explicit desktop policy, so a stale global desktop
        # mode cannot be used to smuggle a desktop call past the target
        # check. The global mode still governs the legacy call path's
        # capability check (see _mode_policy_error).
        effective_target = policy.execution_target if policy is not None else "sandbox"
        if effective_target not in descriptor.execution_targets:
            error = (
                f"EXECUTION_TARGET_BLOCK: tool '{request.name}' недоступен для {effective_target}."
            )
            self._logger.info(
                "tool_execution_target_blocked",
                extra={"tool": request.name, "execution_target": effective_target},
            )
            self._log_call(request.name, ok=False, error=error, args=request.args)
            return ToolResult.failure(error)

        mode_error = self._mode_policy_error(
            request.name,
            descriptor.capability,
            confirmed_decision=(confirmed_decision and descriptor.confirmed_decision_only),
            policy=policy,
            tool_args=request.args,
        )
        if mode_error is not None:
            effective_mode = policy.mode if policy is not None else self._mode
            self._logger.info(
                "tool_mode_blocked", extra={"tool": request.name, "mode": effective_mode}
            )
            self._log_call(request.name, ok=False, error=mode_error, args=request.args)
            return ToolResult.failure(mode_error)

        if self._safe_mode and request.name in self._safe_block and not bypass_safe_mode:
            self._logger.info("tool_safe_blocked", extra={"tool": request.name})
            self._log_call(
                request.name,
                ok=False,
                error="Safe mode: инструмент отключён",
                args=request.args,
            )
            return ToolResult.failure("Safe mode: инструмент отключён")

        if not descriptor.enabled:
            self._logger.info("tool_disabled_call", extra={"tool": request.name})
            self._log_call(request.name, ok=False, error="Инструмент отключён", args=request.args)
            return ToolResult.failure(f"Инструмент {request.name} отключён")

        self._logger.info("tool_call_start", extra={"tool": request.name})
        try:
            with effect_guard if effect_guard is not None else nullcontext():
                result = (
                    dispatch_handler(descriptor.handler, request)
                    if dispatch_handler is not None
                    else descriptor.handler(request)
                )
            self._logger.info(
                "tool_call_end",
                extra={"tool": request.name, "ok": result.ok, "error": result.error},
            )
            self._log_call(
                request.name,
                ok=result.ok,
                error=result.error,
                meta=result.meta,
                args=request.args,
            )
            return result
        except WorkspaceUnavailable as exc:
            result = ToolResult.failure(
                str(exc),
                meta={
                    "reason_code": exc.reason_code,
                    "execution_started": False,
                    "execution_review_required": isinstance(exc, WorkspaceConflict),
                },
            )
            self._log_call(
                request.name, ok=False, error=str(exc), meta=result.meta, args=request.args
            )
            return result
        except ToolCaptureFault:
            raise
        except UserAuthRequired:
            # E02-T04: tool log фиксирует паузу, но не содержимое окна входа.
            self._log_call(
                request.name,
                ok=False,
                error=NEEDS_USER_AUTH,
                meta={"paused": NEEDS_USER_AUTH},
                args=request.args,
            )
            raise
        except Exception as exc:
            self._logger.exception("tool_call_error", extra={"tool": request.name})
            self._log_call(request.name, ok=False, error=str(exc), args=request.args)
            return ToolResult.failure(f"Ошибка инструмента {request.name}: {exc}")

    def list_tools(self) -> dict[str, bool]:
        return {name: desc.enabled for name, desc in self._tools.items()}

    def read_recent_calls(self, limit: int = 50) -> list[ToolCallRecord]:
        return self._call_logger.read_recent(limit)

    def _log_call(
        self,
        tool: str,
        ok: bool,
        error: str | None = None,
        meta: dict[str, JSONValue] | None = None,
        args: dict[str, JSONValue] | None = None,
    ) -> None:
        try:
            self._call_logger.log(tool, ok=ok, error=error, meta=meta, args=args)
        except Exception:  # noqa: BLE001
            self._logger.debug("failed to write tool call log", exc_info=True)

    def apply_safe_mode(self, enabled: bool) -> None:
        if enabled:
            if self._safe_mode:
                self._logger.info("safe_mode_enabled")
                return
            self._safe_mode = True
            self._logger.info("safe_mode_enabled")
            return
        if not self._safe_mode:
            self._logger.info("safe_mode_disabled")
            return
        self._safe_mode = False
        self._logger.info("safe_mode_disabled")

    def set_execution_policy(
        self,
        *,
        mode: str,
        active_plan: dict[str, JSONValue] | None = None,
        active_task: dict[str, JSONValue] | None = None,
        enforce_plan_guard: bool = False,
    ) -> None:
        self._mode = self._normalize_mode(mode)
        self._execution_target = "desktop" if self._mode == "desktop" else "sandbox"
        self._active_plan = dict(active_plan) if isinstance(active_plan, dict) else None
        self._active_task = dict(active_task) if isinstance(active_task, dict) else None
        self._enforce_plan_guard = bool(enforce_plan_guard)

    def _normalize_mode(self, mode: str) -> ExecutionMode:
        normalized = mode.strip().lower()
        if normalized == "plan":
            return "plan"
        if normalized == "act":
            return "act"
        if normalized == "auto":
            return "auto"
        if normalized == "desktop":
            return "desktop"
        return "ask"

    def _normalize_execution_targets(
        self,
        execution_targets: set[str] | None,
    ) -> frozenset[ExecutionTarget]:
        if not execution_targets:
            return frozenset({"sandbox"})
        normalized: set[ExecutionTarget] = set()
        if "sandbox" in execution_targets:
            normalized.add("sandbox")
        if "desktop" in execution_targets:
            normalized.add("desktop")
        if not normalized:
            raise ValueError("execution_targets должен содержать sandbox и/или desktop")
        return frozenset(normalized)

    def _normalize_capability(self, capability: str) -> ToolCapability:
        normalized = capability.strip().lower()
        if normalized == "read":
            return "read"
        if normalized == "write":
            return "write"
        return "exec"

    def _normalize_risk_classes(
        self,
        risk_classes: list[str] | None,
        *,
        capability: ToolCapability,
    ) -> list[ToolRiskClass]:
        normalized: list[ToolRiskClass] = []
        if isinstance(risk_classes, list):
            for item in risk_classes:
                if not isinstance(item, str):
                    continue
                candidate = item.strip().lower()
                typed_candidate: ToolRiskClass | None = None
                if candidate == "read":
                    typed_candidate = "read"
                elif candidate == "write":
                    typed_candidate = "write"
                elif candidate == "execute":
                    typed_candidate = "execute"
                elif candidate == "install":
                    typed_candidate = "install"
                elif candidate == "network":
                    typed_candidate = "network"
                elif candidate == "destructive":
                    typed_candidate = "destructive"
                elif candidate == "privileged":
                    typed_candidate = "privileged"
                elif candidate == "external_side_effect":
                    typed_candidate = "external_side_effect"
                if typed_candidate is None:
                    continue
                if typed_candidate not in normalized:
                    normalized.append(typed_candidate)
        default_class: ToolRiskClass | None
        if capability == "read":
            default_class = "read"
        elif capability == "write":
            default_class = "write"
        else:
            default_class = None
        if default_class is not None and default_class not in normalized:
            normalized.insert(0, default_class)
        return normalized

    def _mode_policy_error(
        self,
        tool_name: str,
        capability: ToolCapability,
        *,
        confirmed_decision: bool = False,
        policy: RunPolicy | None = None,
        tool_args: dict[str, JSONValue] | None = None,
    ) -> str | None:
        mode = policy.mode if policy is not None else self._mode
        enforce_plan_guard = (
            policy.enforce_plan_guard if policy is not None else self._enforce_plan_guard
        )
        if confirmed_decision:
            return None
        if mode == "ask" and capability != "read":
            return "ASK_READ_ONLY_BLOCK: ask-режим допускает только read-only инструменты."
        if mode == "plan" and capability != "read":
            return "PLAN_READ_ONLY_BLOCK: plan-режим допускает только read-only инструменты."
        if mode not in {"act", "auto"} or not enforce_plan_guard:
            return None
        return self._plan_guard_error(tool_name, policy=policy, tool_args=tool_args)

    def _plan_guard_error(
        self,
        tool_name: str,
        *,
        policy: RunPolicy | None = None,
        tool_args: dict[str, JSONValue] | None = None,
    ) -> str | None:
        active_plan = policy.active_plan if policy is not None else self._active_plan
        active_task = policy.active_task if policy is not None else self._active_task
        if not isinstance(active_plan, dict) or not isinstance(active_task, dict):
            return "BLOCKED_OUTSIDE_PLAN: отсутствует активный план/таск."
        plan_id = active_plan.get("plan_id")
        plan_hash = active_plan.get("plan_hash")
        task_plan_id = active_task.get("plan_id")
        task_plan_hash = active_task.get("plan_hash")
        if (
            not isinstance(plan_id, str)
            or not isinstance(task_plan_id, str)
            or plan_id != task_plan_id
        ):
            return "BLOCKED_OUTSIDE_PLAN: plan_id не совпадает с active_task."
        if (
            not isinstance(plan_hash, str)
            or not isinstance(task_plan_hash, str)
            or plan_hash != task_plan_hash
        ):
            return "BLOCKED_OUTSIDE_PLAN: plan_hash не совпадает с active_task."
        current_step_id = active_task.get("current_step_id")
        if not isinstance(current_step_id, str) or not current_step_id.strip():
            return "BLOCKED_OUTSIDE_PLAN: current_step_id отсутствует."
        steps_raw = active_plan.get("steps")
        if not isinstance(steps_raw, list):
            return "BLOCKED_OUTSIDE_PLAN: steps не определены."
        step_payload: dict[str, JSONValue] | None = None
        for item in steps_raw:
            if not isinstance(item, dict):
                continue
            step_id = item.get("step_id")
            if isinstance(step_id, str) and step_id == current_step_id:
                step_payload = item
                break
        if step_payload is None:
            return "BLOCKED_OUTSIDE_PLAN: текущий шаг не найден в плане."
        allowed_raw = step_payload.get("allowed_tool_kinds")
        if not isinstance(allowed_raw, list):
            return "BLOCKED_OUTSIDE_PLAN: allowed_tool_kinds отсутствует."
        allowed = {item.strip() for item in allowed_raw if isinstance(item, str) and item.strip()}
        if tool_name not in allowed:
            return f"BLOCKED_OUTSIDE_PLAN: tool '{tool_name}' не разрешён в текущем шаге."
        if tool_args is not None:
            # Аргументы вызова сверяются с утверждёнными в шаге:
            # hash/approval плана не ограничивают реальные эффекты,
            # если модель может подменить path/content при том же имени.
            # Сверка — только когда шаг декларирует inputs.tool_args:
            # шаги без объявленных аргументов (MWV, legacy) остаются
            # под прежней проверкой только по имени инструмента.
            inputs = step_payload.get("inputs")
            approved_args = inputs.get("tool_args") if isinstance(inputs, dict) else None
            if isinstance(approved_args, dict) and tool_args != approved_args:
                return (
                    "BLOCKED_OUTSIDE_PLAN: аргументы вызова не совпадают "
                    "с утверждёнными в шаге; требуется перепланирование."
                )
        return None
