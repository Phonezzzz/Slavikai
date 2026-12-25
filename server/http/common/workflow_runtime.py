from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable, Coroutine, Mapping
from contextvars import copy_context
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal, Protocol, cast

from aiohttp import web

from core.mwv.models import (
    MWVMessage,
    TaskPacket,
    TaskStepContract,
    with_task_packet_hash,
)
from core.plan_execute import (
    PlanExecuteResult,
    PlanLoopApprovalPending,
    PlanLoopCheckpoints,
    PlanLoopContinuationUnavailable,
    StepVerificationHook,
    execute_approved_plan,
    resume_approved_plan,
)
from core.postcondition_binding import make_step_verification_hook
from core.postconditions import (
    MAX_EXPECTED_POSTCONDITIONS_PER_PLAN,
    MAX_EXPECTED_POSTCONDITIONS_PER_STEP,
    Postcondition,
    check_identity,
    check_name,
    find_contradictory_file_state,
    find_duplicate_expected_subject,
    normalize_expected_file_paths,
)
from core.run_contract import RunBudget
from core.run_outcome import TerminalReason
from core.tool_gateway import ToolGateway
from llm.brain_base import Brain
from llm.chatgpt_plan import ChatGPTPlan, ChatGPTPlanError
from llm.route_contract import classify_provider_error
from llm.types import ModelConfig, is_chatgpt_plan_provider
from server.agent_provider import AgentScope, ScopedAgentProvider
from server.http.common.approval_store import ApprovalStoreCapacityError
from server.http.common.json_numbers import is_json_int
from server.http.common.key_delegation import (
    KeyAccessContext,
    ProviderKeyDelegationRequired,
)
from server.http.common.plan_cancellation import PlanCancellationRegistry
from server.http.common.plan_quota import (
    PLAN_QUOTA_LOCKED_CODE,
    bounded_typed_error_payload,
    plan_quota_is_locked,
    plan_quota_locked_details,
    record_plan_quota_outcome,
)
from server.http.common.ui_settings import _provider_key_handle, _resolve_provider_api_key
from server.http.common.workflow_state import plan_hash_payload
from server.metrics import increment_metric
from server.observability import log_event
from server.principal_storage import (
    is_foreign_principal_workspace,
    principal_workspace_root,
)
from shared.models import JSONValue
from tools.postcondition_readers import make_user_postcondition_reader
from tools.tool_registry import ToolRegistry
from tools.workspace_tools import WORKSPACE_ROOT as LEGACY_WORKSPACE_ROOT

WorkflowRuntimeState = tuple[
    str,
    dict[str, JSONValue] | None,
    dict[str, JSONValue] | None,
    dict[str, JSONValue] | None,
]


async def _run_owned_sync_thread[T](call: Callable[[], T], token: asyncio.Event) -> T:
    """Удерживает scope/lock до фактического выхода синхронного вызова."""
    context = copy_context()
    worker = asyncio.get_running_loop().run_in_executor(None, lambda: context.run(call))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        token.set()
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:  # noqa: BLE001
                break
        try:
            worker.result()
        except Exception:  # noqa: BLE001
            log_event(
                logging.getLogger(__name__),
                logging.ERROR,
                "workflow.sync_drain_failed",
                "Cancelled owned sync call failed during drain",
                component="workflow_runtime",
                state="failed",
                reason_code="sync_drain_failed",
                exc_info=True,
            )
        raise


class WorkflowHubProtocol(Protocol):
    async def get_session_principal_id(self, session_id: str) -> str | None: ...

    async def get_session_policy(self, session_id: str) -> dict[str, JSONValue]: ...

    async def get_session_tools_state(self, session_id: str) -> dict[str, bool] | None: ...

    async def get_session_workflow(self, session_id: str) -> dict[str, JSONValue]: ...
    async def get_session_decision(self, session_id: str) -> dict[str, JSONValue] | None: ...
    async def set_session_decision(
        self,
        session_id: str,
        decision: dict[str, JSONValue] | None,
    ) -> dict[str, JSONValue] | None: ...
    async def set_session_workflow_and_decision(
        self,
        session_id: str,
        *,
        mode: str,
        active_plan: dict[str, JSONValue] | None,
        active_task: dict[str, JSONValue] | None,
        decision: dict[str, JSONValue] | None,
        expected_decision_id: str | None = None,
        expected_decision_status: str | None = None,
        expected_workflow: Mapping[str, JSONValue] | None = None,
    ) -> bool: ...

    async def get_workspace_root(self, session_id: str) -> str | None: ...

    async def get_plan_quota_lock(self, principal_id: str, provider: str) -> str | None: ...

    async def set_plan_quota_lock(self, principal_id: str, provider: str) -> None: ...

    async def clear_plan_quota_lock(self, principal_id: str, provider: str) -> None: ...

    async def set_session_workflow(
        self,
        session_id: str,
        *,
        mode: str | None = None,
        active_plan: dict[str, JSONValue] | None | object = None,
        active_task: dict[str, JSONValue] | None | object = None,
        auto_state: dict[str, JSONValue] | None | object = None,
    ) -> dict[str, JSONValue]: ...


class RuntimeModelResolverProtocol(Protocol):
    async def resolve_main(self, session_id: str | None) -> ModelConfig | None: ...


class PlanRunnerAgentProtocol(Protocol):
    """Протокол Agent, достаточный для запуска плана (canonical loop)."""

    tools_enabled: dict[str, bool]
    tool_registry: ToolRegistry
    main_config: ModelConfig | None
    runtime_workspace_root: str | None

    def set_session_context(self, session_id: str, approved_categories: set[object]) -> None: ...

    def set_runtime_state(
        self,
        *,
        mode: str,
        active_plan: dict[str, JSONValue] | None,
        active_task: dict[str, JSONValue] | None,
        auto_state: dict[str, JSONValue] | None = None,
        enforce_plan_guard: bool = False,
    ) -> None: ...

    def _build_tool_gateway(self, *, budget: RunBudget | None = None) -> ToolGateway: ...

    def _get_main_brain(self) -> Brain: ...


def get_plan_loop_checkpoints(app: web.Application) -> PlanLoopCheckpoints:
    """Хранилище чекпоинтов canonical plan loop для приложения.

    Регистрируется в create_app до старта; ленивое создание — только
    запасной путь для приложений, собранных не через create_app.
    """
    store = app.get("plan_loop_checkpoints")
    if not isinstance(store, PlanLoopCheckpoints):
        store = PlanLoopCheckpoints()
        app["plan_loop_checkpoints"] = store
    return store


def _plan_step_verification_hook(
    agent: object,
    *,
    principal_id: str | None = None,
    session_id: str | None = None,
    criterion_sha256: str | None = None,
    criterion_rejected: bool = False,
    capture_criterion: bool = True,
    verification_seconds_spent: float = 0.0,
    cancelled: Callable[[], bool] | None = None,
) -> StepVerificationHook | None:
    """Build the E05-T02 step hook for a plan run, or ``None`` without a reader.

    The reader comes from the agent's desktop security layer (set
    unconditionally in ``Agent.__init__``). A run whose agent has no
    such attribute (test fakes, legacy paths) keeps hook ``None`` —
    the T01 legacy behaviour: a state-changing step without proof is
    UNVERIFIED, never DONE. Explicit, not silent.

    The plan reader is strictly workspace-only (F1, PR #211 round
    3): file reads resolve only inside the agent's managed
    workspace, so an expected check on a host path is denied instead
    of turning a sandbox-plan run into an oracle of host contents.
    With a managed workspace configured, the reader is workspace-
    scoped (F2, PR #211): the agent's own workspace is readable for
    typed verification even though its root is protected for
    Desktop tools; a sibling workspace stays denied. With NO managed
    workspace there is nothing to confine the reader to, so the hook
    is ``None`` (legacy UNVERIFIED) — never the plain desktop
    reader.

    ``principal_id``/``session_id`` bind the reader's canonical
    check to the run (F3, PR #211): when the agent carries a
    qualified workspace executor, an expected ``custom_command``
    evaluates through the same safe canonical executor instead of
    staying UNKNOWN. Without them the factory still wires the
    callback, but skips the principal/session binding check.

    The criterion hash (F2, PR #211 round 3) is fixed at run start:
    ``criterion_sha256`` pins it explicitly (resume: the hash a
    checkpoint carried over — ``capture_criterion=False`` then
    means "do not re-read the workspace"); otherwise the factory
    captures it fresh from the workspace Makefile before the loop.

    ``cancelled`` (F1, Codex round 8) is the run's cancellation
    predicate (``execution_token.is_set`` at the call site): the
    verifier checks it before each evaluation, so a check that has
    not started yet never starts once the run is cancelled.

    ``verification_seconds_spent`` (F1, Codex round 14) restores the
    seconds a pre-pause hook already spent (from the resume
    checkpoint): the budget is cumulative across the whole plan run,
    not per resume segment. ``0.0`` for a fresh run.
    """
    reader = make_user_postcondition_reader(
        agent,
        principal_id=principal_id,
        session_id=session_id,
        workspace_only=True,
        criterion_sha256=criterion_sha256,
        criterion_rejected=criterion_rejected,
        capture_criterion=capture_criterion,
    )
    if reader is None:
        return None
    registry = getattr(agent, "tool_registry", None)
    get_capability = registry.get_capability if registry is not None else None
    return make_step_verification_hook(
        reader=reader,
        get_capability=get_capability,
        verification_seconds_spent=verification_seconds_spent,
        cancelled=cancelled,
    )


def _plan_loop_terminal_error(result: PlanExecuteResult) -> str | None:
    """Честная причина не-DONE исхода canonical loop для execution payload."""
    outcome = result.outcome
    if result.cancelled or outcome.is_full_done:
        return None
    failed_step = next((step for step in result.steps if step.status == "failed"), None)
    failure_reason = failed_step.result if failed_step is not None else None
    if outcome.terminal_reason is TerminalReason.ABORTED:
        return f"aborted: {failure_reason}" if failure_reason else "aborted"
    if outcome.terminal_reason is TerminalReason.FAILED:
        return failure_reason if failure_reason else "step_failed"
    if outcome.terminal_reason is TerminalReason.COMPLETED:
        return "verification_unknown: шаги выполнены, но postcondition не подтверждён (UNVERIFIED)"
    return None


def _plan_loop_execution_payload(*, result: PlanExecuteResult) -> dict[str, JSONValue]:
    """Execution payload запуска через canonical loop (runner=canonical_tool_loop)."""
    outcome = result.outcome
    payload: dict[str, JSONValue] = {
        "runner": "canonical_tool_loop",
        "plan_id": result.plan_id,
        "plan_hash": result.plan_hash,
        "plan_revision": result.plan_revision,
        "terminal_reason": (
            outcome.terminal_reason.value if outcome.terminal_reason is not None else None
        ),
        "disposition": outcome.disposition.value,
        "verification": outcome.verification.outcome.value,
        "verification_source": outcome.verification.source,
        "ui_label": outcome.ui_label,
        "step_results": [step.snapshot() for step in result.steps],
        "tool_calls_used": result.tool_calls_used,
    }
    error = _plan_loop_terminal_error(result)
    if error is not None:
        payload["error"] = error
    typed = bounded_typed_error_payload(result.typed_error)
    if typed is not None:
        payload["typed_error"] = typed
    return payload


def normalize_tools_state_payload(
    raw: object,
    *,
    default_tools_state_keys: set[str],
) -> dict[str, bool]:
    if not isinstance(raw, dict):
        return {}
    normalized: dict[str, bool] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            continue
        if key not in default_tools_state_keys:
            continue
        if isinstance(value, bool):
            normalized[key] = value
    return normalized


def build_effective_tools_state(
    *,
    session_override: dict[str, bool] | None,
    load_tools_state_fn: Callable[[], dict[str, bool]],
    default_tools_state_keys: set[str],
) -> dict[str, bool]:
    defaults = load_tools_state_fn()
    effective = dict(defaults)
    if isinstance(session_override, dict):
        for key, value in session_override.items():
            if key in default_tools_state_keys and isinstance(value, bool):
                effective[key] = value
    return effective


def derive_safe_mode_from_policy_profile(profile: str) -> bool:
    return profile != "yolo"


async def load_effective_session_security(
    *,
    hub: WorkflowHubProtocol,
    session_id: str,
    normalize_policy_profile_fn: Callable[[object], str],
    build_effective_tools_state_fn: Callable[[dict[str, bool] | None], dict[str, bool]],
) -> tuple[dict[str, bool], dict[str, JSONValue]]:
    policy = await hub.get_session_policy(session_id)
    profile_raw = policy.get("profile")
    profile = normalize_policy_profile_fn(profile_raw)
    session_tools_override = await hub.get_session_tools_state(session_id)
    effective_tools = build_effective_tools_state_fn(session_tools_override)
    effective_tools["safe_mode"] = derive_safe_mode_from_policy_profile(profile)
    effective_policy: dict[str, JSONValue] = {
        "profile": profile,
    }
    return effective_tools, effective_policy


async def apply_agent_runtime_state(
    *,
    agent: object,
    hub: WorkflowHubProtocol,
    session_id: str,
    load_effective_session_security_fn: Callable[
        [WorkflowHubProtocol, str],
        Coroutine[object, object, tuple[dict[str, bool], dict[str, JSONValue]]],
    ],
    resolve_workspace_root_fn: Callable[
        [WorkflowHubProtocol, str],
        Coroutine[object, object, Path],
    ],
    normalize_mode_value_fn: Callable[[object], str],
    normalize_plan_payload_fn: Callable[[object], dict[str, JSONValue] | None],
    normalize_task_payload_fn: Callable[[object], dict[str, JSONValue] | None],
    normalize_auto_state_fn: Callable[[object], dict[str, JSONValue] | None],
) -> WorkflowRuntimeState:
    effective_tools, _ = await load_effective_session_security_fn(hub, session_id)
    runtime_tools_setter = getattr(agent, "apply_runtime_tools_enabled", None)
    if callable(runtime_tools_setter):
        runtime_tools_setter(effective_tools)
    workspace_root = await resolve_workspace_root_fn(hub, session_id)
    runtime_workspace_setter = getattr(agent, "apply_runtime_workspace_root", None)
    if callable(runtime_workspace_setter):
        runtime_workspace_setter(str(workspace_root))

    workflow = await hub.get_session_workflow(session_id)
    mode = normalize_mode_value_fn(workflow.get("mode"))
    active_plan = normalize_plan_payload_fn(workflow.get("active_plan"))
    active_task = normalize_task_payload_fn(workflow.get("active_task"))
    auto_state = normalize_auto_state_fn(workflow.get("auto_state"))
    runtime_setter = getattr(agent, "set_runtime_state", None)
    if callable(runtime_setter):
        runtime_setter(
            mode=mode,
            active_plan=active_plan,
            active_task=active_task,
            auto_state=auto_state,
            enforce_plan_guard=(
                mode == "act" and active_plan is not None and active_task is not None
            ),
        )
    return mode, active_plan, active_task, auto_state


def build_plan_draft(
    *,
    goal: str,
    audit_log: list[dict[str, JSONValue]],
    steps: list[dict[str, JSONValue]],
    verifier: dict[str, JSONValue],
    utc_now_iso_fn: Callable[[], str],
    plan_hash_payload_fn: Callable[[dict[str, JSONValue]], str],
) -> dict[str, JSONValue]:
    now = utc_now_iso_fn()
    plan: dict[str, JSONValue] = {
        "plan_id": f"plan-{uuid.uuid4().hex}",
        "plan_hash": "",
        "plan_revision": 1,
        "status": "draft",
        "goal": goal,
        "scope_in": [],
        "scope_out": [],
        "assumptions": [],
        "inputs_needed": [],
        "audit_log": audit_log,
        "steps": steps,
        "budgets": {"max_attempts": 1},
        "approvals": {"approved_categories": []},
        "verifier": verifier,
        "exit_criteria": [
            "Целевое изменение внедрено",
            "Регрессии не обнаружены",
            "Результат проверен",
        ],
        "created_at": now,
        "updated_at": now,
        "approved_at": None,
        "approved_by": None,
    }
    plan["plan_hash"] = plan_hash_payload_fn(plan)
    return plan


def compile_plan_to_task_packet(
    *,
    plan: dict[str, JSONValue],
    session_id: str,
    trace_id: str,
    workspace_root: str,
    approved_categories: list[str] | None = None,
) -> TaskPacket:
    steps_raw = plan.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ValueError("plan.steps должен содержать хотя бы один шаг.")

    task_steps: list[TaskStepContract] = []
    total_expected = 0
    for index, item in enumerate(steps_raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"plan.steps[{index - 1}] должен быть объектом.")
        step_id_raw = item.get("step_id")
        title_raw = item.get("title")
        description_raw = item.get("description")
        if not isinstance(step_id_raw, str) or not step_id_raw.strip():
            raise ValueError(f"plan.steps[{index - 1}].step_id обязателен.")
        if not isinstance(title_raw, str) or not title_raw.strip():
            raise ValueError(f"plan.steps[{index - 1}].title обязателен.")
        if not isinstance(description_raw, str):
            raise ValueError(f"plan.steps[{index - 1}].description должен быть строкой.")
        allowed_raw = item.get("allowed_tool_kinds")
        allowed_tool_kinds = (
            [
                tool_name.strip()
                for tool_name in allowed_raw
                if isinstance(tool_name, str) and tool_name.strip()
            ]
            if isinstance(allowed_raw, list)
            else []
        )
        if len(allowed_tool_kinds) != 1:
            raise ValueError(
                f"plan.steps[{index - 1}].allowed_tool_kinds "
                "должен содержать ровно один инструмент."
            )
        inputs_raw = item.get("inputs")
        if not isinstance(inputs_raw, dict):
            raise ValueError(f"plan.steps[{index - 1}].inputs должен быть объектом.")
        operation_raw = inputs_raw.get("operation")
        if operation_raw != allowed_tool_kinds[0]:
            raise ValueError(
                f"plan.steps[{index - 1}].inputs.operation должен совпадать "
                "с allowed_tool_kinds[0]."
            )
        tool_args_raw = inputs_raw.get("tool_args")
        if not isinstance(tool_args_raw, dict):
            raise ValueError(f"plan.steps[{index - 1}].inputs.tool_args должен быть объектом.")
        expected_outputs_raw = item.get("expected_outputs")
        expected_outputs = (
            [
                str(value).strip()
                for value in expected_outputs_raw
                if isinstance(value, str) and value.strip()
            ]
            if isinstance(expected_outputs_raw, list)
            else []
        )
        acceptance_checks_raw = item.get("acceptance_checks")
        acceptance_checks = (
            [
                str(value).strip()
                for value in acceptance_checks_raw
                if isinstance(value, str) and value.strip()
            ]
            if isinstance(acceptance_checks_raw, list)
            else []
        )
        # E05-T02: expected_postconditions — typed acceptance bar from
        # the approved plan. Bound here (with_revision) from the
        # approved content; the executor re-binds idempotently.
        expected_raw = item.get("expected_postconditions")
        expected_postconditions: list[Postcondition] = []
        if expected_raw is not None:
            if not isinstance(expected_raw, list):
                raise ValueError(
                    f"plan.steps[{index - 1}].expected_postconditions должен быть списком."
                )
            # Defense-in-depth for F2 (local review): normalize and
            # validate reject duplicate-subject expected entries
            # upstream, but compile accepts raw plans — a
            # contradictory bar must not smuggle itself into the
            # contract here either.
            seen_subjects: set[tuple[str, str]] = set()
            for entry in expected_raw:
                try:
                    postcondition = Postcondition.from_json(entry).with_revision()
                except ValueError as exc:
                    raise ValueError(
                        f"plan.steps[{index - 1}].expected_postconditions invalid: {exc}"
                    ) from exc
                subject = (postcondition.kind.value, check_identity(postcondition))
                if subject in seen_subjects:
                    raise ValueError(
                        f"plan.steps[{index - 1}].expected_postconditions duplicate subject: "
                        f"{postcondition.kind.value}:{check_identity(postcondition)}."
                    )
                seen_subjects.add(subject)
                expected_postconditions.append(postcondition)
            # F3 (Codex round 3): the (kind, identity) check above
            # lets file_exists:/x + file_absent:/x through (kinds
            # differ), but at execution at least one of them
            # inevitably fails and a correct step can never become
            # DONE. Reject before the bar reaches the contract.
            contradiction = find_contradictory_file_state(expected_postconditions)
            if contradiction is not None:
                earlier, later = contradiction
                raise ValueError(
                    f"plan.steps[{index - 1}].expected_postconditions contradictory: "
                    f"{check_name(earlier)} и {check_name(later)} "
                    f"на пути {check_identity(later)}."
                )
            # F2 (Codex round 5): re-validate AFTER path
            # normalization — a relative alias (``x.txt``) and an
            # absolute spelling (``<workspace>/x.txt``) of one file
            # collide only after the join against the session
            # workspace root, so the raw checks above cannot see
            # them. The binder re-checks at bind time against the
            # reader's root (authoritative backstop — the root the
            # checks actually read through); compile fails the plan
            # early, before the runner starts, with the step named.
            # The two roots are resolved from the same session at
            # execution time; if they ever diverged, compile could
            # over-reject a bar the binder would accept — fail
            # closed, never a wrong verdict — and the binder still
            # catches what compile misses.
            normalized = normalize_expected_file_paths(
                expected_postconditions, workspace_root=workspace_root
            )
            duplicate = find_duplicate_expected_subject(normalized)
            if duplicate is not None:
                earlier, later = duplicate
                raise ValueError(
                    f"plan.steps[{index - 1}].expected_postconditions duplicate subject "
                    f"after path normalization: {earlier.kind.value}:"
                    f"{check_identity(earlier)} и {later.kind.value}:"
                    f"{check_identity(later)} — один файл объявлен дважды "
                    "(относительным и абсолютным путём)."
                )
            normalized_contradiction = find_contradictory_file_state(normalized)
            if normalized_contradiction is not None:
                earlier, later = normalized_contradiction
                raise ValueError(
                    f"plan.steps[{index - 1}].expected_postconditions contradictory "
                    f"after path normalization: {check_name(earlier)} и "
                    f"{check_name(later)} на пути {check_identity(later)}."
                )
            # F2 (Codex round 4): per-step limit at packet compile
            # time — the bound never reaches the runner.
            if len(expected_postconditions) > MAX_EXPECTED_POSTCONDITIONS_PER_STEP:
                raise ValueError(
                    f"plan.steps[{index - 1}].expected_postconditions превышает лимит "
                    f"{MAX_EXPECTED_POSTCONDITIONS_PER_STEP} проверок на шаг "
                    f"(получено {len(expected_postconditions)})."
                )
            # F2 (Codex round 7): total cap across the whole plan —
            # the per-step cap alone lets a 50-step plan carry one
            # custom_command per step (~25 hours of sequential
            # verification).
            total_expected += len(expected_postconditions)
            if total_expected > MAX_EXPECTED_POSTCONDITIONS_PER_PLAN:
                raise ValueError(
                    f"plan.steps[{index - 1}].expected_postconditions: суммарный лимит "
                    f"{MAX_EXPECTED_POSTCONDITIONS_PER_PLAN} проверок на план "
                    f"превышен (получено {total_expected})."
                )
        task_steps.append(
            TaskStepContract(
                step_id=step_id_raw.strip(),
                title=title_raw.strip(),
                description=description_raw,
                allowed_tool_kinds=allowed_tool_kinds,
                inputs={str(key): value for key, value in inputs_raw.items()},
                expected_outputs=expected_outputs,
                acceptance_checks=acceptance_checks,
                expected_postconditions=expected_postconditions,
            )
        )

    budgets_raw = plan.get("budgets")
    budgets = dict(budgets_raw) if isinstance(budgets_raw, dict) else {"max_attempts": 1}
    approvals_raw = plan.get("approvals")
    approvals = dict(approvals_raw) if isinstance(approvals_raw, dict) else {}
    if approved_categories is not None:
        approvals["approved_categories"] = list(approved_categories)
    verifier_raw = plan.get("verifier")
    verifier = dict(verifier_raw) if isinstance(verifier_raw, dict) else {}

    packet = TaskPacket(
        task_id=f"task-{uuid.uuid4().hex}",
        session_id=session_id,
        trace_id=trace_id,
        goal=str(plan.get("goal") or ""),
        steps=task_steps,
        policy={"source": "plan_execute"},
        scope={"workspace_root": workspace_root},
        budgets=budgets,
        approvals=approvals,
        verifier=verifier,
        context={
            "plan_id": plan.get("plan_id"),
            "plan_revision": plan.get("plan_revision"),
            "source": "plan_execute",
        },
    )
    return with_task_packet_hash(packet)


def _serialize_task_step_contract(step: TaskStepContract) -> dict[str, JSONValue]:
    """One contract step as stored payload.

    ``expected_postconditions`` (E05-T02) is stored only when present,
    so payloads compiled before T02 stay byte-identical.
    """
    payload: dict[str, JSONValue] = {
        "step_id": step.step_id,
        "title": step.title,
        "description": step.description,
        "allowed_tool_kinds": list(step.allowed_tool_kinds),
        "inputs": dict(step.inputs),
        "expected_outputs": list(step.expected_outputs),
        "acceptance_checks": list(step.acceptance_checks),
    }
    if step.expected_postconditions:
        payload["expected_postconditions"] = [pc.to_json() for pc in step.expected_postconditions]
    return payload


def serialize_task_packet_payload(packet: TaskPacket) -> dict[str, JSONValue]:
    return {
        "task_id": packet.task_id,
        "session_id": packet.session_id,
        "trace_id": packet.trace_id,
        "goal": packet.goal,
        "packet_revision": packet.packet_revision,
        "packet_hash": packet.packet_hash,
        "messages": [
            {"role": message.role, "content": message.content} for message in packet.messages
        ],
        "steps": [_serialize_task_step_contract(step) for step in packet.steps],
        "constraints": list(packet.constraints),
        "policy": dict(packet.policy),
        "scope": dict(packet.scope),
        "budgets": dict(packet.budgets),
        "approvals": dict(packet.approvals),
        "verifier": dict(packet.verifier),
        "context": dict(packet.context),
    }


def _deserialize_step_postconditions(raw: object) -> list[Postcondition]:
    """Parse stored ``expected_postconditions`` (E05-T02), or ``[]``.

    Payloads compiled before T02 carry no key. A present but malformed
    entry is a broken acceptance bar: fail-closed, never silently
    dropped.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("task_packet step expected_postconditions должен быть списком.")
    parsed: list[Postcondition] = []
    for entry in raw:
        try:
            parsed.append(Postcondition.from_json(entry))
        except ValueError as exc:
            raise ValueError(f"task_packet step expected_postconditions invalid: {exc}") from exc
    return parsed


def deserialize_task_packet_payload(payload: object) -> TaskPacket:
    if not isinstance(payload, dict):
        raise ValueError("task_packet должен быть объектом.")
    task_id_raw = payload.get("task_id")
    session_id_raw = payload.get("session_id")
    trace_id_raw = payload.get("trace_id")
    goal_raw = payload.get("goal")
    if not isinstance(task_id_raw, str) or not task_id_raw.strip():
        raise ValueError("task_packet.task_id обязателен.")
    if not isinstance(session_id_raw, str) or not session_id_raw.strip():
        raise ValueError("task_packet.session_id обязателен.")
    if not isinstance(trace_id_raw, str) or not trace_id_raw.strip():
        raise ValueError("task_packet.trace_id обязателен.")
    if not isinstance(goal_raw, str):
        raise ValueError("task_packet.goal должен быть строкой.")
    packet_revision_raw = payload.get("packet_revision")
    packet_revision = (
        packet_revision_raw if is_json_int(packet_revision_raw) and packet_revision_raw > 0 else 1
    )
    packet_hash_raw = payload.get("packet_hash")
    packet_hash = packet_hash_raw.strip() if isinstance(packet_hash_raw, str) else ""

    messages_raw = payload.get("messages")
    messages: list[dict[str, str]] = []
    if isinstance(messages_raw, list):
        for item in messages_raw:
            if not isinstance(item, dict):
                continue
            role_raw = item.get("role")
            content_raw = item.get("content")
            if isinstance(role_raw, str) and isinstance(content_raw, str):
                messages.append({"role": role_raw, "content": content_raw})

    steps_raw = payload.get("steps")
    steps: list[TaskStepContract] = []
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ValueError("task_packet.steps должен содержать хотя бы один шаг.")
    for index, item in enumerate(steps_raw):
        if not isinstance(item, dict):
            raise ValueError(f"task_packet.steps[{index}] должен быть объектом.")
        step_id_raw = item.get("step_id")
        title_raw = item.get("title")
        description_raw = item.get("description")
        if not isinstance(step_id_raw, str) or not step_id_raw.strip():
            raise ValueError(f"task_packet.steps[{index}].step_id обязателен.")
        if not isinstance(title_raw, str) or not title_raw.strip():
            raise ValueError(f"task_packet.steps[{index}].title обязателен.")
        if not isinstance(description_raw, str):
            raise ValueError(f"task_packet.steps[{index}].description должен быть строкой.")
        allowed_raw = item.get("allowed_tool_kinds")
        allowed = (
            [value.strip() for value in allowed_raw if isinstance(value, str) and value.strip()]
            if isinstance(allowed_raw, list)
            else []
        )
        if not allowed:
            raise ValueError(
                f"task_packet.steps[{index}].allowed_tool_kinds должен содержать инструмент."
            )
        inputs_raw = item.get("inputs")
        expected_outputs_raw = item.get("expected_outputs")
        acceptance_checks_raw = item.get("acceptance_checks")
        steps.append(
            TaskStepContract(
                step_id=step_id_raw.strip(),
                title=title_raw.strip(),
                description=description_raw,
                allowed_tool_kinds=allowed,
                inputs={str(key): value for key, value in inputs_raw.items()}
                if isinstance(inputs_raw, dict)
                else {},
                expected_outputs=[
                    value.strip()
                    for value in expected_outputs_raw
                    if isinstance(value, str) and value.strip()
                ]
                if isinstance(expected_outputs_raw, list)
                else [],
                acceptance_checks=[
                    value.strip()
                    for value in acceptance_checks_raw
                    if isinstance(value, str) and value.strip()
                ]
                if isinstance(acceptance_checks_raw, list)
                else [],
                expected_postconditions=_deserialize_step_postconditions(
                    item.get("expected_postconditions")
                ),
            )
        )

    policy_raw = payload.get("policy")
    scope_raw = payload.get("scope")
    budgets_raw = payload.get("budgets")
    approvals_raw = payload.get("approvals")
    verifier_raw = payload.get("verifier")
    context_raw = payload.get("context")

    normalized_messages: list[MWVMessage] = []
    for item in messages:
        role_raw = item["role"]
        if role_raw not in {"system", "user", "assistant", "tool"}:
            continue
        normalized_role = cast(
            Literal["system", "user", "assistant", "tool"],
            role_raw,
        )
        normalized_messages.append(MWVMessage(role=normalized_role, content=item["content"]))

    return TaskPacket(
        task_id=task_id_raw.strip(),
        session_id=session_id_raw.strip(),
        trace_id=trace_id_raw.strip(),
        goal=goal_raw,
        packet_revision=packet_revision,
        packet_hash=packet_hash,
        messages=normalized_messages,
        steps=steps,
        constraints=[
            value.strip()
            for value in payload.get("constraints", [])
            if isinstance(value, str) and value.strip()
        ]
        if isinstance(payload.get("constraints"), list)
        else [],
        policy=dict(policy_raw) if isinstance(policy_raw, dict) else {},
        scope=dict(scope_raw) if isinstance(scope_raw, dict) else {},
        budgets=dict(budgets_raw) if isinstance(budgets_raw, dict) else {},
        approvals=(dict(approvals_raw) if isinstance(approvals_raw, dict) else {}),
        verifier=dict(verifier_raw) if isinstance(verifier_raw, dict) else {},
        context=dict(context_raw) if isinstance(context_raw, dict) else {},
    )


def plan_with_status(
    plan: dict[str, JSONValue],
    *,
    status: str,
    utc_now_iso_fn: Callable[[], str],
    increment_plan_revision_fn: Callable[[dict[str, JSONValue]], int],
    plan_hash_payload_fn: Callable[[dict[str, JSONValue]], str],
) -> dict[str, JSONValue]:
    updated = dict(plan)
    updated["status"] = status
    updated["updated_at"] = utc_now_iso_fn()
    if status == "approved":
        updated["approved_at"] = utc_now_iso_fn()
        updated["approved_by"] = "user"
    elif status == "draft":
        updated["approved_at"] = None
        updated["approved_by"] = None
    increment_plan_revision_fn(updated)
    updated["plan_hash"] = plan_hash_payload_fn(updated)
    return updated


def task_with_status(
    task: dict[str, JSONValue],
    *,
    status: str,
    current_step_id: str | None = None,
    utc_now_iso_fn: Callable[[], str],
) -> dict[str, JSONValue]:
    updated = dict(task)
    updated["status"] = status
    updated["current_step_id"] = current_step_id
    updated["updated_at"] = utc_now_iso_fn()
    return updated


def compute_plan_completion_state(plan: dict[str, JSONValue]) -> str:
    steps_raw = plan.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        return "running"
    has_failed = False
    done_count = 0
    total = 0
    for step in steps_raw:
        if not isinstance(step, dict):
            continue
        total += 1
        status = step.get("status")
        if status == "failed":
            has_failed = True
        elif status == "done":
            done_count += 1
    if total == 0:
        return "running"
    if has_failed:
        return "failed"
    if done_count == total:
        return "completed"
    return "running"


def _step_evidence(
    snapshot: dict[str, JSONValue],
    *,
    utc_now_iso_fn: Callable[[], str],
    runner: str = "canonical_tool_loop",
) -> dict[str, JSONValue]:
    return {
        "runner": runner,
        "completed_at": utc_now_iso_fn(),
        "operation": snapshot.get("operation"),
        "result": snapshot.get("result"),
        "tool_calls_used": snapshot.get("tool_calls_used"),
        "changes": snapshot.get("changes"),
    }


def _apply_step_results_to_plan(
    plan: dict[str, JSONValue],
    *,
    step_results: list[dict[str, JSONValue]],
    plan_mark_step_fn: Callable[
        [dict[str, JSONValue], str, str, dict[str, JSONValue] | None],
        dict[str, JSONValue],
    ],
    utc_now_iso_fn: Callable[[], str],
    runner: str = "canonical_tool_loop",
) -> dict[str, JSONValue]:
    updated = plan
    for snapshot in step_results:
        step_id_raw = snapshot.get("step_id")
        status_raw = snapshot.get("status")
        if not isinstance(step_id_raw, str) or not step_id_raw.strip():
            continue
        if status_raw == "done":
            step_status = "done"
        elif status_raw == "failed":
            step_status = "failed"
        elif status_raw == "waiting_approval":
            step_status = "waiting_approval"
        else:
            continue
        updated = plan_mark_step_fn(
            updated,
            step_id_raw.strip(),
            step_status,
            _step_evidence(snapshot, utc_now_iso_fn=utc_now_iso_fn, runner=runner),
        )
    return updated


async def run_plan_runner(
    *,
    app: web.Application,
    session_id: str,
    plan_id: str,
    task_id: str,
    normalize_plan_payload_fn: Callable[[object], dict[str, JSONValue] | None],
    normalize_task_payload_fn: Callable[[object], dict[str, JSONValue] | None],
    normalize_mode_value_fn: Callable[[object], str],
    find_next_todo_step_fn: Callable[[dict[str, JSONValue]], dict[str, JSONValue] | None],
    plan_with_status_fn: Callable[[dict[str, JSONValue], str], dict[str, JSONValue]],
    task_with_status_fn: Callable[[dict[str, JSONValue], str, str | None], dict[str, JSONValue]],
    plan_mark_step_fn: Callable[
        [dict[str, JSONValue], str, str, dict[str, JSONValue] | None],
        dict[str, JSONValue],
    ],
    build_ui_approval_decision_fn: Callable[
        [
            dict[str, JSONValue],
            str,
            str,
            dict[str, JSONValue],
            str | None,
            dict[str, JSONValue] | None,
        ],
        dict[str, JSONValue],
    ],
    decision_workflow_context_fn: Callable[
        [str, dict[str, JSONValue] | None, dict[str, JSONValue] | None],
        dict[str, JSONValue],
    ],
    serialize_approval_request_fn: Callable[[object], dict[str, JSONValue] | None],
    utc_now_iso_fn: Callable[[], str],
    resume_checkpoint_id: str | None = None,
    session_categories: set[object] | None = None,
    cancellation_token: asyncio.Event | None = None,
) -> bool:
    hub: WorkflowHubProtocol = app["ui_hub"]
    workflow = await hub.get_session_workflow(session_id)
    plan = normalize_plan_payload_fn(workflow.get("active_plan"))
    task = normalize_task_payload_fn(workflow.get("active_task"))
    mode = normalize_mode_value_fn(workflow.get("mode"))
    if (
        plan is None
        or task is None
        or task.get("task_id") != task_id
        or plan.get("plan_id") != plan_id
        or task.get("status") != "running"
        or mode != "act"
    ):
        return False

    task_packet_raw = task.get("task_packet")
    try:
        packet = deserialize_task_packet_payload(task_packet_raw)
    except ValueError:
        failed_plan = plan_with_status_fn(plan, "failed")
        failed_task = task_with_status_fn(task, "failed", None)
        failed_task["execution"] = {
            "runner": "canonical_tool_loop",
            "status": "failed",
            "error": "task_packet_invalid",
        }
        await hub.set_session_workflow(
            session_id,
            mode="act",
            active_plan=failed_plan,
            active_task=failed_task,
        )
        return False

    provider = cast(ScopedAgentProvider[PlanRunnerAgentProtocol], app["agent_provider"])
    session_store = app["session_store"]
    principal_id = await hub.get_session_principal_id(session_id)
    if principal_id is None:
        return False
    resolver = cast(RuntimeModelResolverProtocol, app["runtime_model_resolver"])
    main_config = await resolver.resolve_main(session_id)
    if main_config is None and not provider.is_static:
        failed_plan = plan_with_status_fn(plan, "failed")
        failed_task = task_with_status_fn(task, "failed", None)
        failed_task["execution"] = {
            "runner": "canonical_tool_loop",
            "status": "failed",
            "error": "model_not_selected",
        }
        await hub.set_session_workflow(
            session_id,
            mode="act",
            active_plan=failed_plan,
            active_task=failed_task,
        )
        return False
    scope = AgentScope(principal_id=principal_id, session_id=session_id)
    agent_lock = provider.lock_for(scope)

    async def _security_loader(
        _hub: WorkflowHubProtocol,
        _session_id: str,
    ) -> tuple[dict[str, bool], dict[str, JSONValue]]:
        policy = await _hub.get_session_policy(_session_id)
        profile = str(policy.get("profile") or "sandbox")
        effective_tools = dict(getattr(agent, "tools_enabled", {}))
        session_override = await _hub.get_session_tools_state(_session_id)
        if isinstance(session_override, dict):
            for key, value in session_override.items():
                if isinstance(key, str) and isinstance(value, bool):
                    effective_tools[key] = value
        effective_tools["safe_mode"] = derive_safe_mode_from_policy_profile(profile)
        return effective_tools, {
            "profile": profile,
        }

    async def _workspace_root_loader(
        _hub: WorkflowHubProtocol,
        _session_id: str,
    ) -> Path:
        # A persisted packet scope root in another principal's
        # sandbox tree (e.g. compiled before per-principal fallback
        # roots, or pointing at a foreign member tree) must not
        # re-grant that principal's files; roots outside both
        # sandbox trees keep index/yolo semantics.
        owner_principal_id = getattr(_hub, "legacy_principal_id", principal_id)
        own_root = principal_workspace_root(
            principal_id=principal_id,
            owner_principal_id=owner_principal_id,
            legacy_workspace_root=LEGACY_WORKSPACE_ROOT,
        )

        def _confined(raw: str) -> Path:
            candidate = Path(raw).expanduser().resolve()
            if is_foreign_principal_workspace(
                candidate,
                principal_id=principal_id,
                owner_principal_id=owner_principal_id,
                legacy_workspace_root=LEGACY_WORKSPACE_ROOT,
            ):
                try:
                    own_root.mkdir(parents=True, exist_ok=True)
                except OSError:
                    pass
                return own_root
            return candidate

        scope_root_raw = packet.scope.get("workspace_root")
        if (
            resume_checkpoint_id is None
            and isinstance(scope_root_raw, str)
            and scope_root_raw.strip()
        ):
            return _confined(scope_root_raw)
        session_root_raw = await _hub.get_workspace_root(_session_id)
        if isinstance(session_root_raw, str) and session_root_raw.strip():
            return _confined(session_root_raw)
        return Path(".").resolve()

    registry: PlanCancellationRegistry = app["plan_cancellation_registry"]
    loop_checkpoints = get_plan_loop_checkpoints(app)
    async with registry.running(scope, task_id, cancellation_token) as execution_token, agent_lock:
        cancellation_token = execution_token
        started = False
        loop_result: PlanExecuteResult | None = None
        failure_runner = "canonical_tool_loop"

        async def publish_cancelled(
            owned_plan: dict[str, JSONValue], owned_task: dict[str, JSONValue]
        ) -> None:
            cancelled_plan = plan_with_status_fn(owned_plan, "cancelled")
            cancelled_task = task_with_status_fn(owned_task, "cancelled", None)
            cancelled_task["execution"] = {
                "runner": "canonical_tool_loop",
                "status": "cancelled",
                "cancelled": True,
            }
            await hub.set_session_workflow(
                session_id, mode="act", active_plan=cancelled_plan, active_task=cancelled_task
            )
            if resume_checkpoint_id is not None:
                get_plan_loop_checkpoints(app).take(resume_checkpoint_id)

        try:
            current_workflow = await hub.get_session_workflow(session_id)
            current_plan = normalize_plan_payload_fn(current_workflow.get("active_plan"))
            current_task = normalize_task_payload_fn(current_workflow.get("active_task"))
            if (
                current_plan is None
                or current_task is None
                or current_plan.get("plan_id") != plan_id
                or current_plan.get("plan_revision") != plan.get("plan_revision")
                or current_task.get("task_id") != task_id
                or current_task.get("status") != "running"
                or normalize_mode_value_fn(current_workflow.get("mode")) != "act"
            ):
                return False
            plan, task = current_plan, current_task
            if execution_token.is_set():
                await publish_cancelled(plan, task)
                return True
            if main_config is not None and await plan_quota_is_locked(
                hub, principal_id, main_config.provider
            ):
                if resume_checkpoint_id is not None:
                    return False
                failed_plan = plan_with_status_fn(plan, "failed")
                failed_task = task_with_status_fn(task, "failed", None)
                failed_task["execution"] = {
                    "runner": "canonical_tool_loop",
                    "status": "failed",
                    "error": PLAN_QUOTA_LOCKED_CODE,
                    "typed_error": plan_quota_locked_details(main_config.provider)["typed_error"],
                }
                await hub.set_session_workflow(
                    session_id,
                    mode="act",
                    active_plan=failed_plan,
                    active_task=failed_task,
                )
                return True
            if await resolver.resolve_main(session_id) != main_config:
                if resume_checkpoint_id is None:
                    failed_plan = plan_with_status_fn(plan, "failed")
                    failed_task = task_with_status_fn(task, "failed", None)
                    failed_task["execution"] = {
                        "runner": "canonical_tool_loop",
                        "status": "failed",
                        "error": "model_configuration_changed",
                    }
                    await hub.set_session_workflow(
                        session_id, active_plan=failed_plan, active_task=failed_task
                    )
                return False
            provider.assert_scope_allowed(scope)
            # ADR-0007 gate on every plan (re)start, including resume:
            # a revoked delegation must not keep spending the owner
            # key through an already-constructed agent brain.
            plan_key_access = KeyAccessContext(
                principal_id=principal_id,
                owner_principal_id=getattr(hub, "legacy_principal_id", principal_id),
                delegations=lambda: app.get("provider_key_delegations", ()),
            )
            if main_config is not None:
                _resolve_provider_api_key(
                    main_config.provider,
                    access=plan_key_access,
                    purpose="chat",
                    embedded_api_key=main_config.api_key,
                )
            agent = await provider.get_for_current_task(scope, main_config)
            if main_config is not None and is_chatgpt_plan_provider(main_config.provider):
                subscription = cast(ChatGPTPlan | None, app.get("chatgpt_plan"))
                if subscription is None:
                    raise ChatGPTPlanError(
                        "chatgpt_plan_unavailable",
                        "Подключение подписки ChatGPT недоступно для этой сессии.",
                        status=503,
                    )
                await asyncio.to_thread(subscription.access, principal_id, main_config.provider)
            packet = deserialize_task_packet_payload(task.get("task_packet"))
            reconfigure_models = getattr(agent, "reconfigure_models", None)
            if (
                resume_checkpoint_id is None
                and main_config is not None
                and callable(reconfigure_models)
            ):
                reconfigure_models(
                    main_config,
                    main_api_key=None,
                    persist=False,
                    main_api_key_provider=_provider_key_handle(
                        main_config.provider,
                        access=plan_key_access,
                        purpose="chat",
                        embedded_api_key=main_config.api_key,
                    ),
                )
            approved_categories = await session_store.get_categories(scope)
            set_session_context = getattr(agent, "set_session_context", None)
            if callable(set_session_context):
                set_session_context(session_id, approved_categories)
            await apply_agent_runtime_state(
                agent=agent,
                hub=hub,
                session_id=session_id,
                load_effective_session_security_fn=_security_loader,
                resolve_workspace_root_fn=_workspace_root_loader,
                normalize_mode_value_fn=normalize_mode_value_fn,
                normalize_plan_payload_fn=normalize_plan_payload_fn,
                normalize_task_payload_fn=normalize_task_payload_fn,
                normalize_auto_state_fn=lambda value: value if isinstance(value, dict) else None,
            )
            # E05-T02 round 3 (F2): the trusted criterion hash is
            # fixed once at run start and carried across resume in
            # the checkpoint — peek it BEFORE building the hook, so
            # the resumed hook is pinned to the run-start hash
            # instead of re-capturing from the (possibly replaced)
            # Makefile. A fresh run captures from the workspace.
            stored_criterion_sha256: str | None = None
            stored_criterion_rejected = False
            stored_verification_seconds_spent = 0.0
            if resume_checkpoint_id is not None:
                prior_checkpoint = loop_checkpoints.peek(resume_checkpoint_id)
                if prior_checkpoint is not None:
                    stored_criterion_sha256 = prior_checkpoint.verifier_criterion_sha256
                    stored_criterion_rejected = prior_checkpoint.verifier_criterion_rejected
                    # E05-T02 round 14 (F1): the spent verification
                    # budget, same peek — the resumed hook restores
                    # it instead of restarting the budget at zero.
                    stored_verification_seconds_spent = prior_checkpoint.verification_seconds_spent
            # E05-T02: one hook for the fresh and the resume path —
            # the resumed step re-binds from its full loop result and
            # re-verifies from current state (Q10). principal/session
            # bind the reader's canonical check to this run (F3).
            step_verification = _plan_step_verification_hook(
                agent,
                principal_id=principal_id,
                session_id=session_id,
                criterion_sha256=stored_criterion_sha256,
                criterion_rejected=stored_criterion_rejected,
                capture_criterion=resume_checkpoint_id is None,
                verification_seconds_spent=stored_verification_seconds_spent,
                # F1 (Codex round 8): the run's cancellation token —
                # the hook forwards it to the verifier so a check that
                # has not started yet never starts once cancelled.
                cancelled=execution_token.is_set,
            )

            execution_raw = task.get("execution")
            execution = execution_raw if isinstance(execution_raw, dict) else {}
            checkpoint_id = execution.get("checkpoint_id")
            if resume_checkpoint_id is not None:
                loop_checkpoint = loop_checkpoints.peek(resume_checkpoint_id)
                if loop_checkpoint is not None:
                    # Resume паузы canonical loop (E01-T06).
                    if (
                        checkpoint_id != resume_checkpoint_id
                        or execution.get("status") != "waiting_approval"
                    ):
                        return False
                    added_categories = (session_categories or set()) - approved_categories
                    try:
                        if added_categories:
                            await session_store.approve(scope, added_categories)
                            approved_categories |= added_categories
                            agent.set_session_context(session_id, approved_categories)
                        failure_runner = "canonical_tool_loop"
                        loop_result = await _run_owned_sync_thread(
                            partial(
                                resume_approved_plan,
                                agent=agent,
                                checkpoint=loop_checkpoint,
                                plan=plan,
                                task=task,
                                plan_hash_fn=plan_hash_payload,
                                checkpoints=loop_checkpoints,
                                cancellation_token=execution_token,
                                step_verification=step_verification,
                            ),
                            execution_token,
                        )
                        # Resume дошёл до конца: старый чекпоинт consumed.
                        loop_checkpoints.take(resume_checkpoint_id)
                        started = True
                    except PlanLoopApprovalPending:
                        started = True
                        # Новая пауза создала новый чекпоинт; старый consumed.
                        loop_checkpoints.take(resume_checkpoint_id)
                        raise
                    except ApprovalStoreCapacityError:
                        increment_metric("request_resource_denials_total", reason="approval_limit")
                        return False
                    except PlanLoopContinuationUnavailable:
                        # Валидация не прошла до любого эффекта: чекпоинт
                        # остаётся, decision остаётся pending — отменить
                        # можно через plan cancel.
                        return False
                    finally:
                        if not started and added_categories:
                            await session_store.revoke(scope, added_categories)
                            agent.set_session_context(
                                session_id, approved_categories - added_categories
                            )
                else:
                    # E01-T08: legacy MWV-чекпоинты не резюмятся: локальные
                    # runtime-данные одноразовые, старый чекпоинт отклоняется.
                    return False
            elif execution.get("status") == "waiting_approval":
                return False
            else:
                # Свежий запуск утверждённого плана — только canonical loop
                # (E01-T06). MWV здесь больше не стартует.
                failure_runner = "canonical_tool_loop"
                loop_result = await _run_owned_sync_thread(
                    partial(
                        execute_approved_plan,
                        agent=agent,
                        plan=plan,
                        task=task,
                        session_id=session_id,
                        plan_hash_fn=plan_hash_payload,
                        checkpoints=loop_checkpoints,
                        cancellation_token=execution_token,
                        step_verification=step_verification,
                    ),
                    execution_token,
                )
                started = True

        except PlanLoopApprovalPending as exc:
            checkpoint = exc.checkpoint
            try:
                approval_payload = serialize_approval_request_fn(exc.approval)
                if approval_payload is None:
                    loop_checkpoints.take(checkpoint.checkpoint_id)
                    failed_plan = plan_with_status_fn(plan, "failed")
                    failed_task = task_with_status_fn(task, "failed", checkpoint.step_id)
                    failed_task["execution"] = {
                        "runner": "canonical_tool_loop",
                        "status": "failed",
                        "error": "approval_payload_missing",
                    }
                    await hub.set_session_workflow(
                        session_id,
                        mode="act",
                        active_plan=failed_plan,
                        active_task=failed_task,
                    )
                    return True
                plan_steps_raw = plan.get("steps")
                plan_steps = (
                    [item for item in plan_steps_raw if isinstance(item, dict)]
                    if isinstance(plan_steps_raw, list)
                    else []
                )
                blocked_step = next(
                    (item for item in plan_steps if item.get("step_id") == checkpoint.step_id),
                    None,
                )
                blocked_description = checkpoint.step_id
                blocked_operation: str | None = None
                if blocked_step is not None:
                    description_raw = blocked_step.get("description")
                    if isinstance(description_raw, str) and description_raw.strip():
                        blocked_description = description_raw
                    allowed_raw = blocked_step.get("allowed_tool_kinds")
                    if (
                        isinstance(allowed_raw, list)
                        and allowed_raw
                        and isinstance(allowed_raw[0], str)
                    ):
                        blocked_operation = allowed_raw[0]
                plan = _apply_step_results_to_plan(
                    plan,
                    step_results=[step.snapshot() for step in checkpoint.completed_steps]
                    + [
                        {
                            "step_id": checkpoint.step_id,
                            "description": blocked_description,
                            "status": "waiting_approval",
                            "operation": blocked_operation,
                            "result": "Требуется подтверждение",
                            "tool_calls_used": 0,
                            "changes": [],
                        }
                    ],
                    plan_mark_step_fn=plan_mark_step_fn,
                    utc_now_iso_fn=utc_now_iso_fn,
                    runner="canonical_tool_loop",
                )
                task = task_with_status_fn(task, "running", checkpoint.step_id)
                task["execution"] = {
                    "runner": "canonical_tool_loop",
                    "status": "waiting_approval",
                    "blocked_step_id": checkpoint.step_id,
                    "checkpoint_id": checkpoint.checkpoint_id,
                }
                ui_decision = build_ui_approval_decision_fn(
                    approval_payload,
                    session_id,
                    "plan.execute_runner",
                    {
                        "plan_id": plan_id,
                        "task_id": task_id,
                        "plan_revision": plan.get("plan_revision"),
                        "blocked_step_id": checkpoint.step_id,
                        "checkpoint_id": checkpoint.checkpoint_id,
                    },
                    packet.trace_id,
                    decision_workflow_context_fn("act", plan, task),
                )
                committed = await hub.set_session_workflow_and_decision(
                    session_id,
                    mode="act",
                    active_plan=plan,
                    active_task=task,
                    decision=ui_decision,
                )
                if not committed:
                    # No expected identity is passed today, so the
                    # hub cannot refuse; if that ever changes, a
                    # refused publication must take the same
                    # failure path as a raised one (checkpoint
                    # discarded, failed workflow published) instead
                    # of returning as a published pause.
                    raise RuntimeError("plan loop approval publication refused")
            except Exception:  # noqa: BLE001
                loop_checkpoints.take(checkpoint.checkpoint_id)
                log_event(
                    logging.getLogger(__name__),
                    logging.ERROR,
                    "workflow.plan_publication_failed",
                    "Plan loop approval publication failed",
                    component="workflow_runtime",
                    state="failed",
                    reason_code="approval_publication_failed",
                    exc_info=True,
                )
                failed_plan = dict(plan, status="failed")
                failed_task = dict(task, status="failed", current_step_id=None)
                failed_task["execution"] = {
                    "runner": "canonical_tool_loop",
                    "status": "failed",
                    "error": "approval_publication_failed",
                }
                try:
                    await hub.set_session_workflow(
                        session_id, active_plan=failed_plan, active_task=failed_task
                    )
                except Exception:  # noqa: BLE001
                    log_event(
                        logging.getLogger(__name__),
                        logging.ERROR,
                        "workflow.plan_publication_failed",
                        "Plan loop approval failure publication failed",
                        component="workflow_runtime",
                        state="failed",
                        reason_code="approval_failure_publication_failed",
                        exc_info=True,
                    )
            return True
        except Exception as exc:  # noqa: BLE001
            if resume_checkpoint_id is not None and not started:
                return False
            if (
                failure_runner == "canonical_tool_loop"
                and resume_checkpoint_id is not None
                and started
            ):
                # Начавшийся loop-resume упал: чекпоинт stale, план падает.
                loop_checkpoints.take(resume_checkpoint_id)
            failed_plan = plan_with_status_fn(plan, "failed")
            failed_task = task_with_status_fn(task, "failed", None)
            failed_task["execution"] = {
                "runner": failure_runner,
                "status": "failed",
                "error": exc.code
                if isinstance(exc, (ChatGPTPlanError, ProviderKeyDelegationRequired))
                else str(exc),
            }
            if isinstance(exc, ChatGPTPlanError) and main_config is not None:
                typed = classify_provider_error(exc).to_ui_dict()
                await record_plan_quota_outcome(
                    hub, principal_id, main_config.provider, typed_error=typed
                )
                bounded = bounded_typed_error_payload(typed)
                execution_raw = failed_task.get("execution")
                if bounded is not None and isinstance(execution_raw, dict):
                    cast("dict[str, JSONValue]", execution_raw)["typed_error"] = bounded
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=failed_plan,
                active_task=failed_task,
            )
            return False

        if loop_result is not None:
            if main_config is not None:
                await record_plan_quota_outcome(
                    hub,
                    principal_id,
                    main_config.provider,
                    typed_error=loop_result.typed_error,
                    proven_success=(not loop_result.cancelled and loop_result.outcome.is_full_done),
                )
            try:
                plan = _apply_step_results_to_plan(
                    plan,
                    step_results=[step.snapshot() for step in loop_result.steps],
                    plan_mark_step_fn=plan_mark_step_fn,
                    utc_now_iso_fn=utc_now_iso_fn,
                    runner="canonical_tool_loop",
                )
                if loop_result.cancelled:
                    plan = plan_with_status_fn(plan, "cancelled")
                    task = task_with_status_fn(task, "cancelled", None)
                elif loop_result.outcome.is_full_done:
                    plan = plan_with_status_fn(plan, "completed")
                    task = task_with_status_fn(task, "completed", None)
                else:
                    plan = plan_with_status_fn(plan, "failed")
                    task = task_with_status_fn(task, "failed", None)
                task["execution"] = _plan_loop_execution_payload(result=loop_result)
                await hub.set_session_workflow(
                    session_id,
                    mode="act",
                    active_plan=plan,
                    active_task=task,
                )
            except Exception:  # noqa: BLE001
                # Исполнение уже завершено в canonical loop. Проекция не
                # может вернуть consumed approval в pending или выбросить
                # типизированные доказательства.
                log_event(
                    logging.getLogger(__name__),
                    logging.ERROR,
                    "workflow.plan_publication_failed",
                    "Plan loop terminal projection failed",
                    component="workflow_runtime",
                    state="failed",
                    reason_code="terminal_projection_failed",
                    exc_info=True,
                )
                failed_plan = dict(plan, status="failed")
                failed_task = dict(task, status="failed", current_step_id=None)
                failed_task["execution"] = {
                    "runner": "canonical_tool_loop",
                    "status": "failed",
                    "error": "terminal_projection_failed",
                    "plan_id": loop_result.plan_id,
                }
                try:
                    await hub.set_session_workflow(
                        session_id, active_plan=failed_plan, active_task=failed_task
                    )
                except Exception:  # noqa: BLE001
                    log_event(
                        logging.getLogger(__name__),
                        logging.ERROR,
                        "workflow.plan_publication_failed",
                        "Plan loop terminal publication failed",
                        component="workflow_runtime",
                        state="failed",
                        reason_code="terminal_publication_failed",
                        exc_info=True,
                    )
            return True

        # E01-T08: legacy MWV-путь удалён; сюда доходит только canonical loop,
        # чей результат обработан выше. Без loop_result — fail-closed.
        return False


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
