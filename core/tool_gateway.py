from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from core.approval_policy import (
    ApprovalContext,
    ApprovalRequest,
    ApprovalRequired,
    build_approval_request,
    decide_request,
)
from core.managed_workspace import ManagedWorkspacePool, WorkspaceAccess
from core.run_state_stop import (
    RUN_DISPATCH_UNRESOLVED,
    RUN_STOP_FENCE_ACTIVE,
    RUN_STOP_FENCE_SCOPE_MISSING,
    RUN_STOP_FENCE_UNAVAILABLE,
    RunStopError,
    UnifiedStop,
)
from core.user_auth import UserAuthRequest, UserAuthRequired
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.task_run import canonical_json, sha256_hex
from shared.tool_capture import ToolCaptureFault
from shared.workspace_binding import (
    WorkspaceBinding,
    WorkspaceConflict,
    WorkspaceFileBudget,
    WorkspaceFileBudgetExceeded,
    WorkspaceUnavailable,
)
from tools.tool_registry import ToolHandler, ToolRegistry

if TYPE_CHECKING:
    from core.connected_dispatch import ConnectedGatewayDispatch
    from core.run_contract import RunPolicy

logger = logging.getLogger("SlavikAI.ToolGateway")

_WORKSPACE_WRITERS = frozenset(
    {
        "workspace_write",
        "workspace_create",
        "workspace_rename",
        "workspace_move",
        "workspace_delete",
        "workspace_patch",
    }
)
_WORKSPACE_READERS = frozenset({"workspace_read", "workspace_list", "workspace_search"})
_CONNECTED_GIT = frozenset({"workspace_git_stage", "workspace_git_commit"})
_CONNECTED_EXACT_EFFECT = _CONNECTED_GIT | {"executor_artifact_run"}
_CONNECTED_ONLY = _CONNECTED_EXACT_EFFECT | {"executor_artifact_observe"}
_WORKSPACE_OPERATIONS = (
    _WORKSPACE_WRITERS
    | _WORKSPACE_READERS
    | _CONNECTED_ONLY
    | {"workspace_run", "workspace_terminal_run"}
)


def _workspace_failure(exc: OSError | WorkspaceUnavailable) -> ToolResult:
    return ToolResult.failure(
        str(exc),
        meta={
            "reason_code": (
                "workspace_conflict"
                if isinstance(exc, WorkspaceConflict)
                else "workspace_unavailable"
            ),
            "execution_started": False,
            "execution_review_required": isinstance(exc, WorkspaceConflict),
        },
    )


@dataclass
class AutoFileEffects:
    limit: int
    touched_paths: set[str] = field(default_factory=set)
    complete: bool = True

    @property
    def count(self) -> int | None:
        return len(self.touched_paths) if self.complete else None

    def observe(self, name: str, result: ToolResult, *, connected_receipt: bool = False) -> None:
        meta = result.meta or {}
        publication = result.data.get("publication")
        if (
            connected_receipt
            and (
                (name in {"workspace_terminal_run", "executor_verify"} and publication == "none")
                or (
                    name in _CONNECTED_GIT
                    and result.ok
                    and publication in {"none", "git_metadata_only"}
                )
            )
            and meta.get("execution_started") is True
            and meta.get("execution_review_required") is not True
            and meta.get("workspace_changed_paths") == []
        ):
            # Trusted connected process adapter executes in a discarded stage.
            # A known nonzero test/command may have no published file effects,
            # and must not prevent a later approved fix. Legacy exec output
            # cannot establish this property by merely echoing the same meta.
            return
        if (
            connected_receipt
            and name == "executor_artifact_run"
            and result.ok
            and publication == "artifact_only"
        ):
            paths = meta.get("workspace_changed_paths")
        elif name == "workspace_run" and publication == "published":
            paths = result.data.get("changed_paths")
        elif name in _WORKSPACE_WRITERS and result.ok:
            paths = meta.get("workspace_changed_paths")
        elif meta.get("execution_started") is False or (
            name == "workspace_run"
            and publication == "none"
            and meta.get("execution_review_required") is False
            and meta.get("reason_code") == WorkspaceFileBudgetExceeded.reason_code
        ):
            return
        elif name in _WORKSPACE_WRITERS:
            # A writer failure after execution started is a partial effect
            # (S5, DOT FINDING 22:58): the handler reports the paths that
            # actually changed in meta.workspace_changed_paths. Record
            # them exactly like a success instead of marking the
            # accounting incomplete — the report is exhaustive for the
            # operation (the truncated file, the deleted paths, or the
            # parent dirs a failed rollback left behind). A failure
            # without a reported path list falls through to paths = None
            # below and still marks the accounting incomplete. This branch
            # runs only after the execution_started early return above,
            # so a pre-execution refusal (no effect, no paths) still
            # leaves the accounting untouched.
            paths = meta.get("workspace_changed_paths")
        else:
            paths = None
        if isinstance(paths, list) and all(
            isinstance(path, str)
            and path not in {"", "."}
            and "\x00" not in path
            and not PurePosixPath(path).is_absolute()
            and ".." not in PurePosixPath(path).parts
            and PurePosixPath(path).as_posix() == path
            for path in paths
        ):
            self.touched_paths.update(paths)
            return
        self.complete = False


@dataclass
class ToolGateway:
    registry: ToolRegistry
    pre_call: Callable[[ToolRequest], object | None] | None = None
    post_call: Callable[[ToolRequest, ToolResult, object | None], None] | None = None
    approval_context: ApprovalContext | None = None
    log_event: Callable[[str, str, dict[str, JSONValue] | None], None] | None = None
    confirmed_decision: bool = False
    workspace_access: WorkspaceAccess | None = None
    approved_workspace_binding: WorkspaceBinding | None = None
    workspace_pool: ManagedWorkspacePool | None = None
    workspace_principal_id: str | None = None
    auto_file_effects: AutoFileEffects | None = None
    run_policy: RunPolicy | None = None
    # E05-T07 / K-12: durable STOP fence scoped to (principal_id, run_id).
    # The gateway is the single execution gate, so every tool and retry is
    # refused typed while the run has an unsettled STOP.
    stop_fence: UnifiedStop | None = None
    stop_principal_id: str | None = None
    stop_run_id: str | None = None
    # Trusted pinned project adapter; selected by server composition only.
    connected_dispatch: ConnectedGatewayDispatch | None = None
    connected_verifier_authorized: bool = False
    connected_effect_approved: bool = False
    connected_effect_wait_deadline: float | None = None
    connected_effect_wait_aborted: Callable[[], bool] | None = None

    def _stop_fence_refusal(self) -> ToolResult | None:
        if self.stop_fence is None:
            return None
        if not self.stop_principal_id or not self.stop_run_id:
            return ToolResult.failure(
                "STOP fence scope is missing; tool dispatch is refused.",
                meta={
                    "reason_code": RUN_STOP_FENCE_SCOPE_MISSING,
                    "execution_started": False,
                },
            )
        try:
            denied = self.stop_fence.dispatch_denied(self.stop_principal_id, self.stop_run_id)
        except Exception as exc:  # noqa: BLE001 - unreadable fence must fail closed
            logger.warning("STOP fence unavailable: %s", type(exc).__name__)
            return ToolResult.failure(
                "STOP fence is unavailable; tool dispatch is refused.",
                meta={
                    "reason_code": RUN_STOP_FENCE_UNAVAILABLE,
                    "execution_started": False,
                },
            )
        if not denied:
            return None
        return ToolResult.failure(
            "Run STOP is not settled; new tool dispatch and retries are refused.",
            meta={
                "reason_code": RUN_STOP_FENCE_ACTIVE,
                "execution_started": False,
                "run_id": self.stop_run_id,
            },
        )

    def _call_admitted_handler(self, handler: ToolHandler, request: ToolRequest) -> ToolResult:
        fence = self.stop_fence
        connected = self.connected_dispatch
        use_remote = connected is not None and connected.supports(request.name)
        if connected is not None and (
            (use_remote and request.workspace_binding is None)
            or (
                not use_remote
                and (
                    request.workspace_binding is not None
                    or not connected.allows_local(request.name)
                )
            )
        ):
            # A capability disappearing or changing route after policy is not
            # permission to fall through to a backend-local implementation.
            return _workspace_failure(WorkspaceUnavailable("Connected tool route changed."))
        if fence is None:
            if use_remote:
                return ToolResult.failure(
                    "Connected dispatch requires a durable run fence.",
                    meta={"reason_code": RUN_STOP_FENCE_SCOPE_MISSING, "execution_started": False},
                )
            return handler(request)
        principal, run = self.stop_principal_id, self.stop_run_id
        if not principal or not run:
            return ToolResult.failure(
                "STOP fence scope is missing; tool dispatch is refused.",
                meta={"reason_code": RUN_STOP_FENCE_SCOPE_MISSING, "execution_started": False},
            )
        try:
            subject_digest = sha256_hex(
                canonical_json(
                    {
                        "name": request.name,
                        "args": request.args,
                        "binding": asdict(request.workspace_binding)
                        if request.workspace_binding
                        else None,
                    }
                )
            )
            permit = fence.admit_dispatch(
                principal,
                run,
                request.name,
                subject_digest,
                session_id=request.workspace_binding.session_id
                if use_remote and request.workspace_binding
                else None,
            )
        except Exception as exc:  # noqa: BLE001 - ambiguous admission always fails closed
            reason = (
                RUN_DISPATCH_UNRESOLVED
                if isinstance(exc, RunStopError) and exc.code == RUN_DISPATCH_UNRESOLVED
                else RUN_STOP_FENCE_UNAVAILABLE
            )
            return ToolResult.failure(
                "Outstanding or unavailable dispatch authority; tool dispatch is refused.",
                meta={
                    "reason_code": reason,
                    "execution_started": False,
                    "execution_review_required": True,
                },
            )
        if permit is None:
            return ToolResult.failure(
                "Run STOP is not settled; new tool dispatch and retries are refused.",
                meta={
                    "reason_code": RUN_STOP_FENCE_ACTIVE,
                    "execution_started": False,
                    "run_id": run,
                },
            )
        # The permit was durably reserved immediately before the handler.
        # Keep it on unexpected exception/unknown result. STOP can still be
        # requested without waiting for this handler, but cannot settle until
        # the permit has an exact terminal observation.
        try:
            if use_remote:
                assert connected is not None
                wait = getattr(connected, "dispatch_with_receipt_wait", None)
                if (
                    request.name == "executor_artifact_run"
                    and self.connected_effect_wait_deadline is not None
                    and self.connected_effect_wait_aborted is not None
                    and callable(wait)
                ):

                    def aborted() -> bool:
                        try:
                            return fence.dispatch_denied(principal, run) or bool(
                                self.connected_effect_wait_aborted
                                and self.connected_effect_wait_aborted()
                            )
                        except Exception:
                            return True

                    result = wait(
                        request,
                        run_id=run,
                        operation_id=permit,
                        deadline=self.connected_effect_wait_deadline,
                        aborted=aborted,
                    )
                    if not isinstance(result, ToolResult):
                        raise ValueError("invalid connected receipt result")
                else:
                    result = connected.dispatch(request, run_id=run, operation_id=permit)
            else:
                result = handler(request)
        except UserAuthRequired:
            # A typed login handoff is a deliberate pause, not lost dispatch.
            fence.finish_dispatch(principal, run, permit, sha256_hex("user_auth_pause"))
            raise
        except ToolCaptureFault:
            raise
        except Exception as exc:  # noqa: BLE001 - the handler may have partially executed
            logger.warning("Unconfirmed tool dispatch: %s", type(exc).__name__)
            return ToolResult.failure(
                "Tool dispatch outcome is unconfirmed; automatic replay is refused.",
                meta={
                    "reason_code": RUN_DISPATCH_UNRESOLVED,
                    "execution_started": None,
                    "execution_review_required": True,
                },
            )
        meta = result.meta or {}
        unknown = (
            ("execution_started" in meta and meta["execution_started"] is None)
            or (
                meta.get("execution_review_required") is True
                and meta.get("execution_started") is not False
            )
            or meta.get("reason_code")
            in {"process_spawn_unconfirmed", "process_run_binding_failed"}
        )
        if unknown:
            result.meta = {**meta, "execution_review_required": True}
            return result
        try:
            digest = sha256_hex(
                canonical_json(
                    {
                        "ok": result.ok,
                        "data": result.data,
                        "error": result.error,
                        "meta": result.meta,
                    }
                )
            )
            fence.finish_dispatch(principal, run, permit, digest)
        except Exception as exc:  # noqa: BLE001 - failed settlement is never success
            logger.warning("Dispatch receipt persistence failed: %s", type(exc).__name__)
            return ToolResult.failure(
                "Tool dispatch settlement is unconfirmed; automatic replay is refused.",
                meta={
                    "reason_code": RUN_DISPATCH_UNRESOLVED,
                    "execution_started": None,
                    "execution_review_required": True,
                },
            )
        return result

    def _workspace_binding(self, request: ToolRequest) -> WorkspaceBinding | None:
        if self.connected_dispatch is not None:
            if not self.connected_dispatch.supports(request.name):
                if self.connected_dispatch.allows_local(request.name):
                    return None
                raise WorkspaceUnavailable("Tool unavailable for the pinned connected project.")
            context = self.approval_context
            if context is None or not context.session_id or context.execution_target != "sandbox":
                raise WorkspaceUnavailable(
                    "Connected workspace requires trusted session and sandbox policy."
                )
            binding = self.connected_dispatch.workspace_binding(context.session_id)
            if (
                binding.session_id != context.session_id
                or binding.principal_id != self.stop_principal_id
            ):
                raise WorkspaceConflict("Connected workspace binding scope changed")
            return binding
        if request.name not in _WORKSPACE_OPERATIONS:
            return None
        access = self.workspace_access
        if access is None and self.workspace_pool is None:
            return None
        from tools.workspace_tools import get_workspace_root

        root = get_workspace_root()
        if self.workspace_pool is not None:
            if self.workspace_principal_id is None:
                raise WorkspaceUnavailable("workspace principal unavailable")
            self.workspace_pool.resolve_root(self.workspace_principal_id, root)
        if access is None:
            return None
        if (
            self.approval_context is None
            or self.approval_context.session_id != access.session_id
            or self.approval_context.execution_target != "sandbox"
        ):
            raise WorkspaceUnavailable("workspace execution context mismatch")
        if root != access.workspace.root:
            parent = access.workspace.root.parent
            if root.is_relative_to(parent) or parent.is_relative_to(root):
                raise WorkspaceUnavailable("workspace root overlaps protected managed namespace")
            return None
        return access.bind()

    def call_approved_once(self, request: ToolRequest, approval: ApprovalRequest) -> ToolResult:
        context = self.approval_context
        subject = json.dumps(
            {"name": request.name, "args": request.args}, sort_keys=True, allow_nan=False
        )
        if (
            context is None
            or context.session_id != approval.session_id
            or subject != approval.request_json
        ):
            raise ValueError("approval_subject_mismatch")
        if approval.user_auth_attempt_id is not None:
            # E02-T04 rework: подтверждение продолжает активную попытку входа
            # с тем же attempt_id (семантика возврата управления сохраняется).
            request = replace(request, user_auth_resume=approval.user_auth_attempt_id)
        if request.name in _WORKSPACE_OPERATIONS:
            try:
                if self._workspace_binding(request) != approval.workspace_binding:
                    raise WorkspaceConflict("workspace approval binding changed")
            except (OSError, WorkspaceUnavailable) as exc:
                return _workspace_failure(exc)
        bound_gateway = replace(self, approved_workspace_binding=approval.workspace_binding)
        if request.name in _CONNECTED_EXACT_EFFECT:
            if (
                self.connected_dispatch is None
                or approval.workspace_binding is None
                or context.execution_target != "sandbox"
                or set(approval.required_categories) != {"FS_DELETE_OVERWRITE"}
            ):
                raise ValueError("connected_effect_approval_scope_mismatch")
            return replace(bound_gateway, connected_effect_approved=True).call(request)
        if context.execution_target == "desktop":
            # Scoped Desktop rules remain authoritative; never inject categories.
            return bound_gateway.call(request)
        decision, _ = decide_request(
            context=context,
            request=request,
            risk_classes=self.registry.get_risk_classes(request.name),
        )
        if decision.status != "require_approval":
            return bound_gateway.call(request)
        if set(decision.required_categories) != set(approval.required_categories):
            return bound_gateway.call(request)
        scoped_gateway = replace(
            bound_gateway,
            approval_context=replace(
                context,
                approved_categories=context.approved_categories | set(approval.required_categories),
            ),
        )
        return scoped_gateway.call(request)

    def call_user_auth_resumed(self, request: ToolRequest, pause: UserAuthRequest) -> ToolResult:
        """Продолжить вызов, остановленный на ручном входе (E02-T04).

        Владелец run вернул управление кнопкой «Готово». Это не доказательство
        входа: тот же вызов исполняется заново через обычный ``call`` (policy
        проверяется снова) с Python-only ``user_auth_resume``, и tool отвечает
        свежим observation страницы. Подмена session или инструмента — отказ.
        """
        context = self.approval_context
        if (
            not pause.control_returned
            or request.name != pause.tool
            or (context.session_id if context is not None else None) != pause.session_id
        ):
            raise ValueError("user_auth_subject_mismatch")
        return self.call(replace(request, user_auth_resume=pause.attempt_id))

    def verify_connected(self, criterion_sha256: str) -> ToolResult:
        """Auto runtime verifies the exact preselected criterion, not a model command."""
        connected = self.connected_dispatch
        if (
            connected is None
            or self.run_policy is None
            or self.run_policy.mode != "auto"
            or self.stop_fence is None
            or connected.criterion_sha256() != criterion_sha256
            or not connected.supports("executor_verify")
        ):
            return _workspace_failure(
                WorkspaceUnavailable("Connected verifier unavailable or criterion changed.")
            )
        return replace(self, confirmed_decision=True, connected_verifier_authorized=True).call(
            ToolRequest("executor_verify", {"criterion_sha256": criterion_sha256})
        )

    def call(self, request: ToolRequest) -> ToolResult:
        exact_effect = request.name in _CONNECTED_EXACT_EFFECT
        if request.name in _CONNECTED_ONLY and (
            self.connected_dispatch is None or self.approval_context is None
        ):
            return _workspace_failure(WorkspaceUnavailable("Pinned connected route required."))
        if request.name == "executor_artifact_run":
            args = request.args
            command = args.get("command")
            keys = {
                "profile_sha256",
                "command",
                "input_path",
                "output_path",
                "expected_input_sha256",
                "expected_output_sha256",
            }
            if (
                set(args) != keys
                or args.get("expected_output_sha256") is not None
                or not all(
                    isinstance(args.get(k), str) and re.fullmatch(r"[0-9a-f]{64}", str(args[k]))
                    for k in ("profile_sha256", "expected_input_sha256")
                )
                or not isinstance(command, list)
                or not 1 <= len(command) <= 32
                or not all(
                    isinstance(v, str) and 1 <= len(v) <= 1024 and all(ord(c) >= 32 for c in v)
                    for v in command
                )
                or not all(
                    isinstance(args.get(k), str)
                    and 1 <= len(str(args[k])) <= 1024
                    and all(ord(c) >= 32 for c in str(args[k]))
                    for k in ("input_path", "output_path")
                )
            ):
                return _workspace_failure(WorkspaceUnavailable("Invalid exact artifact intent."))
        if request.name in _CONNECTED_GIT:
            from executor.git_mutation import GitMutationIntent

            try:
                GitMutationIntent.parse(request.name, request.args)
            except ValueError:
                return _workspace_failure(WorkspaceUnavailable("Invalid exact Git intent."))
        if request.name == "executor_verify" and not self.connected_verifier_authorized:
            return ToolResult.failure(
                "Connected verifier is reserved for the trusted Auto runtime.",
                meta={
                    "reason_code": "connected_verifier_internal_only",
                    "execution_started": False,
                },
            )
        fence_refusal = self._stop_fence_refusal()
        if fence_refusal is not None:
            return fence_refusal
        binding: WorkspaceBinding | None = None
        workspace_access = self.workspace_access
        try:
            binding = self._workspace_binding(request)
            intent = request.owner_terminal_intent
            if intent is not None and intent.expected_binding is not None:
                if binding != intent.expected_binding:
                    raise WorkspaceConflict("observed workspace binding changed")
            if (
                self.approved_workspace_binding is not None
                and binding != self.approved_workspace_binding
            ):
                raise WorkspaceConflict("workspace approval binding changed")
        except (OSError, WorkspaceUnavailable) as exc:
            return _workspace_failure(exc)
        if request.name in _WORKSPACE_WRITERS | _WORKSPACE_READERS and binding is None:
            # DEC-E04-T02-Q1-001: fail-closed без binding. Файловая операция не
            # исполняется, а возвращает typed отказ; guard, revision и бюджет
            # существуют только при выданном binding. workspace_run сюда не
            # входит: у него собственный fail-closed путь в RunCodeTool.
            return _workspace_failure(
                WorkspaceUnavailable("Файловая операция требует managed workspace.")
            )
        # Python-only binding всегда выдаётся этим scoped Gateway, не tool arguments.
        request = replace(request, workspace_binding=binding, workspace_file_budget=None)
        bypass_safe_mode = False
        confirmed_server_tool = False
        if self.confirmed_decision:
            descriptor = self.registry.get_descriptor(request.name)
            confirmed_server_tool = bool(
                descriptor is not None and descriptor.confirmed_decision_only
            )
        if self.approval_context is not None and not confirmed_server_tool:
            decision_context = self.approval_context
            if exact_effect:
                # Session-wide grants and YOLO never authorize a new exact effect.
                decision_context = replace(
                    decision_context,
                    safe_mode=True,
                    approved_categories={"FS_DELETE_OVERWRITE"}
                    if self.connected_effect_approved
                    else set(),
                )
            decision, scope = decide_request(
                context=decision_context,
                request=request,
                risk_classes=self.registry.get_risk_classes(request.name),
            )
            if decision.status == "require_approval":
                approval_request = build_approval_request(
                    context=decision_context,
                    decision=decision,
                    scope=scope,
                )
                if approval_request is None:
                    raise RuntimeError("Approval request was not built.")
                if self.log_event:
                    self.log_event(
                        "approval_required",
                        approval_request.prompt.what,
                        {
                            "category": approval_request.category,
                            "required_categories": approval_request.required_categories,
                            "tool": approval_request.tool,
                            "details": approval_request.details,
                            "session_id": approval_request.session_id,
                            "policy_rule_id": approval_request.policy_rule_id,
                        },
                    )
                approval_request = replace(
                    approval_request,
                    workspace_binding=binding,
                    request_json=json.dumps(
                        {"name": request.name, "args": request.args},
                        sort_keys=True,
                        allow_nan=False,
                    ),
                    user_auth_attempt_id=request.user_auth_resume,
                )
                raise ApprovalRequired(approval_request)
            if decision.status == "block":
                if self.log_event:
                    self.log_event(
                        "policy_denied",
                        decision.reason,
                        {
                            "tool": request.name,
                            "session_id": self.approval_context.session_id,
                            "execution_target": self.approval_context.execution_target,
                            "policy_rule_id": decision.policy_rule_id,
                        },
                    )
                block_message = f"POLICY_DENY: {decision.reason}"
                if decision.reason == "command_denied:hard_safety" and decision.intents:
                    command = str(decision.intents[0].details.get("command") or "")
                    block_message = (
                        "Команда запрещена политикой безопасности: sudo, rm -rf, shutdown, "
                        "reboot, mkfs, fork bomb и запись в системные файлы недоступны "
                        "даже в YOLO."
                    )
                    if command:
                        block_message = f"{block_message} Команда: {command}"
                return ToolResult.failure(
                    block_message,
                    meta={"policy_reason": decision.reason},
                )
            if decision.status == "allow" and decision.expected_browser_origin is not None:
                # E02-T09: decision-time origin уходит tool'у Python-only
                # полем; tool перепроверит фактический origin страницы
                # непосредственно перед исполнением input/select.
                request = replace(request, expected_browser_origin=decision.expected_browser_origin)
            if decision.status == "allow" and decision.intents:
                bypass_safe_mode = True
                if self.log_event:
                    categories = [intent.category for intent in decision.intents]
                    self.log_event(
                        "policy_allowed",
                        decision.reason,
                        {
                            "categories": categories,
                            "tool": request.name,
                            "session_id": self.approval_context.session_id,
                            "execution_target": self.approval_context.execution_target,
                            "policy_rule_id": decision.policy_rule_id,
                        },
                    )
        effects = self.auto_file_effects
        if effects is not None and (
            request.name == "workspace_run"
            or request.name in _WORKSPACE_WRITERS
            or request.name in _CONNECTED_EXACT_EFFECT
        ):
            if request.name in _WORKSPACE_WRITERS and binding is None:
                return _workspace_failure(
                    WorkspaceUnavailable("Файловый бюджет требует managed workspace.")
                )
            if not effects.complete:
                return ToolResult.failure(
                    "Нельзя проверить файловый лимит. Эффекты предыдущего вызова неизвестны.",
                    meta={
                        "reason_code": "workspace_file_effects_unknown",
                        "execution_started": False,
                    },
                )
            request = replace(
                request,
                workspace_file_budget=WorkspaceFileBudget(
                    effects.limit, frozenset(effects.touched_paths)
                ),
            )
        context = self.pre_call(request) if self.pre_call else None
        try:
            guard = None
            if (
                self.connected_dispatch is None
                and workspace_access is not None
                and binding is not None
            ):
                if request.name in _WORKSPACE_WRITERS:
                    guard = workspace_access.workspace.mutation(binding)
                elif request.name in _WORKSPACE_READERS:
                    guard = workspace_access.workspace.inspection(binding)
            if self.stop_fence is not None or self.connected_dispatch is not None:
                result = self.registry.call(
                    request,
                    bypass_safe_mode=bypass_safe_mode,
                    confirmed_decision=self.confirmed_decision,
                    effect_guard=guard,
                    policy=self.run_policy,
                    dispatch_handler=self._call_admitted_handler,
                )
            elif guard is not None:
                result = self.registry.call(
                    request,
                    bypass_safe_mode=bypass_safe_mode,
                    confirmed_decision=self.confirmed_decision,
                    effect_guard=guard,
                    policy=self.run_policy,
                )
            else:
                result = self.registry.call(
                    request,
                    bypass_safe_mode=bypass_safe_mode,
                    confirmed_decision=self.confirmed_decision,
                    policy=self.run_policy,
                )
        except WorkspaceUnavailable as exc:
            result = _workspace_failure(exc)
        except ToolCaptureFault:
            raise
        except UserAuthRequired as exc:
            # Пауза на ручной вход, а не ошибка инструмента: привязываем её к
            # session этого Gateway, чтобы «Готово» нельзя было принять чужой.
            session_id = self.approval_context.session_id if self.approval_context else None
            exc.request = replace(exc.request, session_id=session_id)
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("Ошибка инструмента %s: %s", request.name, exc)
            result = ToolResult.failure(f"Ошибка инструмента {request.name}: {exc}")
        if effects is not None and (
            request.name == "workspace_run"
            or request.name in _WORKSPACE_WRITERS
            or self.registry.get_capability(request.name) in {"write", "exec"}
        ):
            effects.observe(
                request.name,
                result,
                connected_receipt=(
                    self.connected_dispatch is not None and request.workspace_binding is not None
                ),
            )
        if self.post_call:
            self.post_call(request, result, context)
        return result
