from __future__ import annotations

# ruff: noqa: F401
import asyncio
import difflib
import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

from config.model_store import save_model_configs
from core.agent_response import AgentResponse, ResponseFailure, RuntimeResult
from core.approval_policy import (
    ApprovalCategory,
    ApprovalContext,
    ApprovalRequest,
    ApprovalRequired,
)
from core.auto_preset import AutoContinuationUnavailable
from core.computer_activity_log import ComputerActivityLog
from core.decision.handler import DecisionContext
from core.decision.models import DecisionPacket
from core.decision.session_end import build_session_end_packet
from core.desktop_policy import DesktopApprovalRule, DesktopPolicyRuntime
from core.desktop_runtime import DesktopContinuationUnavailable, DesktopRunOutcome, DesktopRuntime
from core.managed_workspace import ManagedWorkspacePool, WorkspaceAccess
from core.mwv.models import (
    MWV_REPORT_PREFIX,
    StopReasonCode,
    VerificationResult,
    VerificationStatus,
)
from core.rule_engine import PolicyApplication
from core.run_contract import RunBudget, RunSpec, build_run_spec
from core.run_state_recovery import DurablePauseRefused
from core.run_state_stop import stop_fence_for
from core.skills.candidates import CandidateDraft, sanitize_text, suggest_patterns
from core.skills.index import SkillMatch, SkillMatchDecision, SkillResolution
from core.skills.models import SkillRisk
from core.task_run_storage import (
    ApprovalGrantRefusedError,
    RunConflictError,
    RunTargetsUnreconciledError,
)
from core.tool_gateway import ToolGateway
from core.tool_loop import (
    AgentToolLoop,
    AgentToolLoopResult,
    GenerationTransformResult,
    ToolLoopContinuation,
    ToolLoopExecutionError,
)
from core.user_auth import (
    NEEDS_USER_AUTH,
    USER_AUTH_PROMPT,
    UserAuthChoice,
    UserAuthRequest,
    UserAuthRequired,
)
from llm.brain_base import Brain
from llm.brain_factory import create_brain
from llm.cancellation import cancellation_requested
from llm.capabilities import NativeToolQualification
from llm.chatgpt_plan import ChatGPTPlanError
from llm.context_wiring import build_production_context, effective_route_config, log_context_summary
from llm.local_http_brain import LocalHttpBrain
from llm.types import ModelConfig, ToolSpec, WebSearchEvidence
from shared.memory_companion_models import (
    BlockedReason,
    ChatInteractionLog,
    FeedbackEvent,
    FeedbackLabel,
    FeedbackRating,
    InteractionKind,
    InteractionMode,
    ToolInteractionLog,
    ToolStatus,
)
from shared.models import (
    JSONValue,
    LLMMessage,
    OwnerTerminalIntent,
    PlanStepStatus,
    TaskPlan,
    ToolCallRecord,
    ToolRequest,
    ToolResult,
    UXContractSummary,
    WorkspaceDiffEntry,
)
from shared.policy_models import PolicyAction, PolicyRule, PolicyScope
from shared.sandbox import normalize_sandbox_path
from shared.sandbox_execution import sandbox_execution_failure
from shared.task_run import (
    ApprovalGrantExpectation,
    ResolvedAutoGoal,
    RunApprovalState,
    RunScope,
    RunState,
    RunStateCorruptError,
    TaskRun,
)
from shared.tool_capture import CaptureBinding
from shared.workspace_binding import WorkspaceBinding
from tools.tool_registry import ExecutionMode
from tools.workspace_tools import MAX_FILE_BYTES, WORKSPACE_ROOT

SKILL_CANDIDATE_TOOL_ERROR_THRESHOLD = 3

MAX_SHORT_TERM_MESSAGES = 20
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")
_MIN_BASE64_LEN = 64
_MAX_UX_SUMMARY_CHARS = 220

if TYPE_CHECKING:
    from config.memory_config import MemoryConfig
    from core.auto_preset import AutoPresetRunner, AutoRunOutcome
    from core.decision.handler import DecisionHandler
    from core.desktop_policy import DesktopPolicyStore
    from core.desktop_security import DesktopPathSecurity
    from core.rule_engine import RuleEngine
    from core.skills.candidates import SkillCandidateWriter
    from core.task_run_storage import TaskRunStore
    from core.tracer import Tracer
    from memory.memory_companion_store import MemoryCompanionStore
    from memory.memory_inbox_writer import MemoryInboxWriter
    from memory.memory_manager import MemoryManager
    from tools.tool_registry import ToolRegistry


def _workspace_root() -> Path:
    import core.agent as agent_module

    value = getattr(agent_module, "WORKSPACE_ROOT", WORKSPACE_ROOT)
    return Path(value)


def _max_file_bytes() -> int:
    import core.agent as agent_module

    value = getattr(agent_module, "MAX_FILE_BYTES", MAX_FILE_BYTES)
    return int(value)


def _looks_like_base64(value: str) -> bool:
    stripped = value.strip()
    if len(stripped) < _MIN_BASE64_LEN or len(stripped) % 4 != 0:
        return False
    return bool(_BASE64_RE.fullmatch(stripped))


class ChatApprovalUnavailable(ValueError):
    pass


_USER_AUTH_REFUSALS = frozenset({"user_auth_attempt_expired", "user_auth_retry_unavailable"})


@dataclass(frozen=True)
class PendingChatApproval:
    identity: str
    continuation: ToolLoopContinuation
    brain: Brain
    raw_input: str
    session_id: str | None
    mode: str
    auto_run_id: str | None = None
    task_run: TaskRun | None = None
    # Browser Ask pause belongs to one UI session incarnation, not just its id.
    session_incarnation: str | None = None
    # E02-T09: identity desktop-run, в котором выдаётся editing-грант.
    # Пауза и resume того же run сохраняют её; новый run минтит новую.
    desktop_run_id: str | None = None
    security_fingerprint: str | None = None
    accepted_categories: frozenset[ApprovalCategory] = frozenset()
    desktop_once_rules: tuple[DesktopApprovalRule, ...] = ()
    policy_application: PolicyApplication | None = None
    web_evidence: WebSearchEvidence | None = None
    record_in_history: bool = False


def credential_fingerprint(api_key: str | None) -> str:
    """Opaque binding to the credential a run was configured with.

    Approval continuation must detect a credential/account change
    while paused without retaining the raw key in the long-lived
    Agent (bounded handle, ADR-0007).
    """
    return hashlib.sha256((api_key or "").encode()).hexdigest()


class AgentToolsMixin:
    if TYPE_CHECKING:
        _native_tool_qualification: NativeToolQualification | None
        desktop_runtime: DesktopRuntime
        logger: logging.Logger
        _pending_chat_approval: PendingChatApproval | None
        _active_desktop_run_id: str | None

        def _bind_generation_run(self, run_id: str | None) -> None: ...

        brain: Brain
        tracer: Tracer
        decision_handler: DecisionHandler
        memory: MemoryManager
        memory_config: MemoryConfig
        auto_preset: AutoPresetRunner
        desktop_policy_store: DesktopPolicyStore
        desktop_policy_runtime: DesktopPolicyRuntime
        desktop_security: DesktopPathSecurity
        tool_registry: ToolRegistry
        tools_enabled: dict[str, bool]
        short_term: list[LLMMessage]
        user_id: str
        shell_config_path: str
        _interaction_store: MemoryCompanionStore
        _rule_engine: RuleEngine
        _skill_candidate_writer: SkillCandidateWriter
        _memory_inbox_writer: MemoryInboxWriter
        _skill_metrics: dict[str, int]
        _tool_error_counts: dict[str, int]
        _workspace_diff_baselines: dict[str, str]
        _workspace_diffs: dict[str, WorkspaceDiffEntry]
        _last_user_input: str | None
        _computer_log: ComputerActivityLog

        def _project_desktop_outcome(self, outcome: DesktopRunOutcome) -> str: ...
        def _finalize_desktop_response(
            self, outcome: DesktopRunOutcome, goal: str, record_in_history: bool
        ) -> AgentResponse: ...
        def _review_answer(self, raw_answer: str) -> str: ...
        def _merge_tool_web_search_evidence(
            self, existing: WebSearchEvidence, result: AgentToolLoopResult
        ) -> WebSearchEvidence: ...
        def _web_search_block_reason(
            self, answer: str, evidence: WebSearchEvidence
        ) -> str | None: ...
        def _finalize_chat_response(
            self,
            *,
            last_content: str,
            record_in_history: bool,
            policy_application: PolicyApplication,
            response_text: str,
        ) -> str: ...
        def _build_brain(self) -> Brain: ...
        def _chat_read_tool_specs(self) -> list[ToolSpec]: ...
        def build_memory_save_preview(
            self,
            text: str,
            *,
            source_kind: str,
            source_id: str | None = None,
            lang_hint: str | None = None,
            deterministic_only: bool = False,
        ) -> dict[str, JSONValue]: ...

    main_config: ModelConfig | None
    main_api_key: str | None
    last_chat_interaction_id: str | None
    last_approval_request: ApprovalRequest | None
    last_user_auth_request: UserAuthRequest | None
    last_decision_packet: DecisionPacket | None
    last_plan_summary: str | None
    last_execution_summary: str | None
    last_reasoning: str | None
    last_stream_response_raw: str | None
    last_plan: TaskPlan | None
    last_plan_original: TaskPlan | None
    runtime_mode: str
    runtime_active_plan: dict[str, JSONValue] | None
    runtime_active_task: dict[str, JSONValue] | None
    runtime_auto_state: dict[str, JSONValue] | None
    runtime_plan_guard_enabled: bool
    runtime_workspace_root: str | None
    last_auto_state: dict[str, JSONValue] | None
    last_approval_source_endpoint: str | None
    last_approval_resume_payload: dict[str, JSONValue] | None

    def _inc_metric(self, name: str) -> None:
        current = self._skill_metrics.get(name, 0) + 1
        self._skill_metrics[name] = current
        self.tracer.log(name, str(current))

    def _get_main_brain(self) -> Brain:
        return self.brain

    def handle_tool_command(self, command: str) -> str:
        parts = command.split()
        cmd = parts[0][1:].lower()
        args = parts[1:]
        self.tracer.log("tool_invoked", cmd, {"args": args})

        def _wrap(response: str) -> str:
            return self._format_command_lane_response(response)

        try:
            if cmd in {"end-session", "end_session"}:
                response = _wrap(build_session_end_packet().to_json())
                self._log_chat_interaction(raw_input=command, response_text=response)
                return response

            if cmd == "trace":
                logs = self.tracer.read_recent(40)
                lines: list[str] = []
                for log in logs:
                    timestamp = log.get("timestamp", "?")
                    event = log.get("event", "?")
                    message = log.get("message", "")
                    lines.append(f"[{timestamp}] {event}: {message}")
                result = "\n".join(lines)
                response = _wrap(result)
                self._log_chat_interaction(raw_input=command, response_text=response)
                return response

            unknown = (
                f"[Команда '/{cmd}' неактивна и отключена. Command lane поддерживает только "
                "/trace и /end-session.]"
            )
            self._log_tool_interaction(
                raw_input=command,
                request=ToolRequest(name=cmd, args={"args": args}),
                result=ToolResult.failure(f"Инструмент {cmd} не зарегистрирован"),
            )
            response = _wrap(unknown)
            self._log_chat_interaction(raw_input=command, response_text=response)
            return response
        except ApprovalRequired as exc:
            return self._handle_approval_required(
                exc.request,
                raw_input=command,
                record_in_history=False,
                command_lane=True,
            )
        except Exception as exc:  # noqa: BLE001
            self.tracer.log("error", f"Ошибка при вызове инструмента: {exc}")
            error_text = f"[Ошибка при вызове инструмента: {exc}]"
            response = _wrap(error_text)
            self._log_chat_interaction(raw_input=command, response_text=response)
            return response

    def _should_record_in_history(self, content: str) -> bool:
        if content.startswith("/"):
            return False
        return True

    def _append_short_term(
        self,
        messages: list[LLMMessage],
        *,
        history: list[LLMMessage] | None = None,
    ) -> None:
        target = history if history is not None else self.short_term
        for message in messages:
            if message.role not in {"user", "assistant"}:
                continue
            target.append(message)
        self._trim_short_term(target)

    def _trim_short_term(self, history: list[LLMMessage]) -> None:
        if len(history) <= MAX_SHORT_TERM_MESSAGES:
            return
        overflow = len(history) - MAX_SHORT_TERM_MESSAGES
        del history[:overflow]

    def _reset_workspace_diffs(self) -> None:
        self._workspace_diff_baselines.clear()
        self._workspace_diffs.clear()

    def _reset_approval_state(
        self, *, cancel_runtime: bool = True, revoke_grant: bool = True
    ) -> dict[str, JSONValue] | None:
        cancel_result: dict[str, JSONValue] | None = None
        if cancel_runtime:
            self.desktop_runtime.cancel_pending()
            pending = self._pending_chat_approval
            if pending is not None and pending.auto_run_id is not None:
                cancel_result = self.auto_preset.cancel(
                    pending.auto_run_id, revoke_grant=revoke_grant
                )
            if self._pending_chat_approval is not None:
                self.desktop_policy_runtime.consume_once_rule_ids(
                    {rule.rule_id for rule in self._pending_chat_approval.desktop_once_rules}
                )
        self._pending_chat_approval = None
        self.last_approval_request = None
        self.last_user_auth_request = None
        self.last_approval_source_endpoint = None
        self.last_approval_resume_payload = None
        return cancel_result

    def session_context_busy(self) -> bool:
        return self._pending_chat_approval is not None

    def reset_runtime_transient_state(self) -> None:
        self._reset_workspace_diffs()
        self._reset_approval_state()
        self.last_decision_packet = None
        self.last_reasoning = None
        self.last_stream_response_raw = None
        self.last_plan = None
        self.last_plan_original = None
        self.last_plan_summary = None
        self.last_execution_summary = None
        self.last_auto_state = None
        self.runtime_mode = "ask"
        self.runtime_active_plan = None
        self.runtime_active_task = None
        self.runtime_auto_state = None
        self.runtime_plan_guard_enabled = False
        self.runtime_workspace_root = None
        short_term = getattr(self, "short_term", None)
        if isinstance(short_term, list):
            short_term.clear()
        auto_events = getattr(self, "_auto_progress_events", None)
        if isinstance(auto_events, list):
            auto_events.clear()
        tool_registry = getattr(self, "tool_registry", None)
        set_execution_policy = getattr(tool_registry, "set_execution_policy", None)
        if callable(set_execution_policy):
            set_execution_policy(
                mode="ask",
                active_plan=None,
                active_task=None,
                enforce_plan_guard=False,
            )
        self.tracer.log("runtime_reset", "Transient runtime state reset")

    def _record_decision_packet(self, packet: DecisionPacket) -> None:
        self.last_decision_packet = packet

    def _handle_decision_packet(
        self,
        packet: DecisionPacket,
        *,
        raw_input: str,
        record_in_history: bool,
    ) -> str:
        self._record_decision_packet(packet)
        response = packet.to_json()
        self.tracer.log(
            "decision_packet",
            packet.summary,
            {"id": packet.id, "reason": packet.reason.value},
        )
        if packet.decision_type != "memory_save":
            self._log_chat_interaction(raw_input=raw_input, response_text=response)
        if record_in_history:
            self._append_short_term([LLMMessage(role="assistant", content=response)])
        return response

    def _capture_chat_approval(
        self,
        exc: ApprovalRequired | UserAuthRequired,
        raw_input: str,
        *,
        policy_application: PolicyApplication | None = None,
        web_evidence: WebSearchEvidence | None = None,
        record_in_history: bool = False,
    ) -> None:
        if self.runtime_mode not in {"ask", "desktop", "auto"} or exc.continuation is None:
            return
        if (
            self._pending_chat_approval is not None
            and self._pending_chat_approval.continuation is exc.continuation
        ):
            return
        identity = uuid.uuid4().hex
        self._pending_chat_approval = PendingChatApproval(
            identity,
            exc.continuation,
            self._get_main_brain(),
            raw_input,
            self.session_id,
            self.runtime_mode,
            auto_run_id=self.auto_preset.pending_run_id(exc.continuation)
            if self.runtime_mode == "auto"
            else None,
            desktop_run_id=getattr(self, "_active_desktop_run_id", None)
            if self.runtime_mode == "desktop"
            else None,
            policy_application=policy_application,
            web_evidence=web_evidence,
            record_in_history=record_in_history,
        )
        self.last_approval_source_endpoint = "chat.tool_continue"
        self.last_approval_resume_payload = {
            "continuation_id": identity,
            "execution_mode": self.runtime_mode,
        }
        durable_run = exc.continuation.capture_binding
        if self.runtime_mode == "auto" and durable_run is not None:
            # The name a restarted process uses to find this pause in its own
            # durable state; the in-memory continuation id does not survive.
            self.last_approval_resume_payload["durable_run_id"] = durable_run.run.task_run_id

    def bind_chat_approval_run(
        self,
        identity: str,
        run: TaskRun,
        *,
        security_fingerprint: str,
        approved_categories: set[ApprovalCategory],
        session_incarnation: str | None = None,
    ) -> None:
        self.validate_chat_approval(identity)
        pending = self._pending_chat_approval
        assert pending is not None
        if pending.mode == "desktop":
            if (
                not session_incarnation
                or pending.desktop_run_id != run.task_run_id
                or run.scope.principal_id != self.user_id
                or run.scope.session_id != pending.session_id
                or run.state != RunState.RUNNING
            ):
                raise ChatApprovalUnavailable("approval_continuation_unavailable")
        elif pending.mode not in {"ask", "auto"} or run.scope.session_id != pending.session_id:
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        if session_incarnation is not None and (
            pending.mode not in {"ask", "desktop"}
            or run.scope.principal_id != self.user_id
            or pending.session_incarnation not in {None, session_incarnation}
        ):
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        if pending.task_run is not None and pending.task_run != run:
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        if pending.security_fingerprint not in {None, security_fingerprint}:
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        self._pending_chat_approval = replace(
            pending,
            task_run=run,
            session_incarnation=session_incarnation or pending.session_incarnation,
            security_fingerprint=security_fingerprint,
            accepted_categories=frozenset(approved_categories),
        )

    def validate_chat_approval_security(
        self, identity: str, security_fingerprint: str, approved_categories: set[ApprovalCategory]
    ) -> None:
        self.validate_chat_approval(identity)
        pending = self._pending_chat_approval
        assert pending is not None
        if (
            pending.security_fingerprint != security_fingerprint
            or pending.accepted_categories != frozenset(approved_categories)
        ):
            raise ChatApprovalUnavailable("approval_continuation_unavailable")

    def validate_chat_approval_model(
        self, identity: str, main_config: ModelConfig, main_api_key: str | None
    ) -> None:
        self.validate_chat_approval(identity)
        # With a bounded credential handle the raw key is not stored.
        # The handle call re-gates the grant; the fingerprint fixed
        # at configure time detects a credential/account change while
        # paused, even though both sides now resolve the new key.
        current_key = (
            self._main_api_key_provider()
            if self._main_api_key_provider is not None
            else self.main_api_key
        )
        if (
            self.main_config != main_config
            or credential_fingerprint(current_key) != self._main_api_key_fingerprint
            or credential_fingerprint(main_api_key) != self._main_api_key_fingerprint
        ):
            raise ChatApprovalUnavailable("approval_continuation_unavailable")

    def paused_chat_model_config(
        self, identity: str, session_id: str, mode: str
    ) -> ModelConfig | None:
        pending = self._pending_chat_approval
        if (
            pending is None
            or pending.identity != identity
            or pending.session_id != session_id
            or self.session_id != session_id
            or pending.mode != mode
            or pending.mode != self.runtime_mode
        ):
            return None
        return pending.continuation.config

    def chat_approval_run(
        self, identity: str, *, expected_incarnation: str | None = None
    ) -> TaskRun | None:
        self.validate_chat_approval(identity)
        pending = self._pending_chat_approval
        assert pending is not None
        if expected_incarnation is not None and (
            pending.mode not in {"ask", "desktop"}
            or pending.session_incarnation != expected_incarnation
        ):
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        return pending.task_run

    @staticmethod
    def _approval_grant_refusal(code: str) -> ChatApprovalUnavailable:
        """Map an Execution grant refusal to a retryable decision code.

        The decision layer already knows these codes: the answer stays pending
        and the pause is not claimed. The exact grant code remains available to
        the store and to tests, not as an unhandled HTTP error.
        """
        if code in {"approval_grant_consumed", "approval_grant_revoked"}:
            return ChatApprovalUnavailable("resume_already_claimed")
        return ChatApprovalUnavailable("resume_subject_unavailable")

    def resume_restarted_auto_run(
        self,
        run_id: str,
        *,
        store: TaskRunStore,
        cancellation_token: asyncio.Event | None = None,
        goal_proof: ResolvedAutoGoal | None = None,
    ) -> AgentResponse:
        """Continue an auto run that a previous process paused (E05-T05).

        The process that paused the run is gone, so there is no in-memory
        continuation to resume. Everything needed is read back from the run's
        own durable state; a foreign, corrupt or unproven pause is refused with
        no effect.
        """
        if self.runtime_mode != "auto" or self.session_id is None:
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        scope = RunScope(self.user_id, self.session_id)
        try:
            run = store.get(scope, run_id)
        except LookupError as exc:
            raise ChatApprovalUnavailable("approval_continuation_unavailable") from exc
        # Prove the pause before anything is written: a refusal must leave the
        # run's state, version and history exactly as they were.
        try:
            restored, state, run_root = self.auto_preset.prove_durable_pause(
                store, run, goal_proof=goal_proof
            )
        except AutoContinuationUnavailable as exc:
            raise ChatApprovalUnavailable(str(exc)) from exc
        continuation = state.continuation
        if continuation is None:  # pragma: no cover - the prover requires one
            raise ChatApprovalUnavailable("auto_continuation_unavailable")
        paused_call = continuation.paused_call
        subject = continuation.pending_subject
        if paused_call is None or subject is None or state.policy is None:
            raise ChatApprovalUnavailable("resume_subject_unavailable")
        # The expectation is built from the proved record, not from the grant:
        # the one-time grant is what the consume compares against.
        expectation = ApprovalGrantExpectation(
            continuation_version=state.continuation_version,
            attempt_id=run.attempt_id,
            call_id=paused_call.call_id,
            tool=paused_call.tool,
            subject_digest=subject.digest,
            request_sha256=paused_call.request_sha256,
            policy_sha256=state.policy.sha256,
            required_categories=paused_call.required_categories,
        )
        # One write leaves recovery and consumes the pause on the exact revisions
        # the prover read: a loser writes nothing and never dispatches.
        claimed = replace(continuation, claimed=True, paused_call=None)
        try:
            claimed_run = store.resume_and_claim(
                scope,
                run_id,
                expected_version=run.version,
                expected_continuation_version=state.continuation_version,
                continuation=claimed,
                approval=expectation,
            )
        except ApprovalGrantRefusedError as exc:
            raise self._approval_grant_refusal(exc.code) from exc
        except RunTargetsUnreconciledError as exc:
            raise ChatApprovalUnavailable(exc.code) from exc
        except (LookupError, RunConflictError, RunStateCorruptError) as exc:
            raise ChatApprovalUnavailable("approval_continuation_unavailable") from exc
        if claimed_run is None:
            raise ChatApprovalUnavailable("resume_already_claimed")
        binding = CaptureBinding(store, claimed_run, auto_goal_reference=restored.goal_reference)
        try:
            outcome = self.auto_preset.resume_claimed(
                binding,
                restored,
                state,
                run_root,
                cancellation_token=cancellation_token,
            )
        except AutoContinuationUnavailable as exc:
            raise ChatApprovalUnavailable(str(exc)) from exc
        except DurablePauseRefused as exc:
            raise ChatApprovalUnavailable(exc.code) from exc
        except ApprovalRequired as exc:
            # The resumed run asked for another action: that is a new pause of the
            # same run, and it goes through the same capture the live path uses.
            self._capture_chat_approval(exc, run_id)
            return AgentResponse(
                self._handle_approval_required(
                    exc.request,
                    raw_input=run_id,
                    source_endpoint=self.last_approval_source_endpoint,
                    resume_payload=self.last_approval_resume_payload,
                )
            )
        except UserAuthRequired as exc:
            self._capture_chat_approval(exc, run_id)
            return AgentResponse(self._handle_user_auth_required(exc.request, raw_input=run_id))
        self._log_chat_interaction(raw_input=run_id, response_text=outcome.text)
        return AgentResponse.from_auto(outcome, task_run=claimed_run)

    def revoke_pause_grant_if_pending(self, run_id: str, store: TaskRunStore | None = None) -> bool:
        """Reject the pending pause of a run and revoke its active grant.

        Called when a decision rejects the pending operation: the approval fact
        becomes ``rejected`` and the grant that would authorize a resume is
        revoked, so a later resume cannot spend it. A run that was already
        claimed or finished has no pending approval and revokes nothing.
        Returns ``True`` only when a grant was revoked. A storage refusal raises
        ``ApprovalRejectionRefused`` instead of returning success with an
        active grant.
        """
        if not isinstance(run_id, str) or not run_id.strip():
            return False
        paused = self.auto_preset._paused_runs.get(run_id.strip())
        binding = paused.frame.capture_binding if paused is not None else None
        if binding is None:
            # The pause may live in another process: read it from the durable
            # store without claiming or changing it.
            try:
                from shared.tool_capture import CaptureBinding

                session_id = self.session_id
                if store is None or not isinstance(session_id, str):
                    return False
                task_run = store.get(RunScope(self.user_id, session_id), run_id.strip())
            except Exception:  # noqa: BLE001 - no proof, no revoke
                return False
            try:
                binding = CaptureBinding(store, task_run)
            except Exception:  # noqa: BLE001 - a finished or foreign run has none
                return False
        from core.auto_preset import reject_stored_pause

        return (
            reject_stored_pause(
                cast("TaskRunStore", binding.store),
                binding.run.scope,
                binding.run.task_run_id,
            )
            == "revoked"
        )

    def rejected_approval_fact(self, run_id: str) -> RunApprovalState | None:
        """The rejected approval fact to record for a paused run, or ``None``.

        The fact carries the exact pending subject and call of the pause, so
        the entry names the operation the human refused. A run that is not
        paused in this process, or that has no durable pause, yields ``None``:
        the caller then cancels without an extra fact.
        """
        from core.auto_preset import _durable_pause_of

        paused = self.auto_preset._paused_runs.get(run_id.strip())
        if paused is None:
            return None
        try:
            state = _durable_pause_of(paused.frame.capture_binding)
        except DurablePauseRefused:
            return None
        if state is None or state.approvals is None:
            return None
        last = state.approvals[-1]
        if last.decision != "pending":
            return None
        return replace(
            last,
            decision="rejected",
            recorded_at=datetime.now(UTC).isoformat(),
        )

    def validate_chat_approval(self, identity: str) -> None:
        pending = self._pending_chat_approval
        if (
            pending is None
            or pending.identity != identity
            or pending.session_id != self.session_id
            or self.runtime_mode != pending.mode
            or pending.continuation.config != self.main_config
            or pending.brain is not self._get_main_brain()
            or (
                pending.mode == "ask"
                and (pending.policy_application is None or pending.web_evidence is None)
            )
        ):
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        if pending.mode == "desktop" and not self.desktop_runtime.has_continuation(
            pending.continuation
        ):
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        if pending.mode == "auto":
            try:
                if pending.auto_run_id is None:
                    raise AutoContinuationUnavailable("auto_continuation_unavailable")
                self.auto_preset.validate_resume(pending.auto_run_id, pending.continuation)
            except AutoContinuationUnavailable as exc:
                raise ChatApprovalUnavailable(str(exc)) from exc

    def add_chat_approval_rule(self, identity: str, rule: DesktopApprovalRule) -> None:
        self.validate_chat_approval(identity)
        pending = self._pending_chat_approval
        assert pending is not None
        if pending.mode != "desktop" or rule.source != "once":
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        self._pending_chat_approval = replace(
            pending, desktop_once_rules=(*pending.desktop_once_rules, rule)
        )

    def chat_user_auth_request(self, identity: str) -> UserAuthRequest | None:
        """Пауза ``NEEDS_USER_AUTH`` этого continuation или ``None`` для approval."""
        self.validate_chat_approval(identity)
        pending = self._pending_chat_approval
        assert pending is not None
        pause = pending.continuation.approval
        return pause if isinstance(pause, UserAuthRequest) else None

    def chat_user_auth_expired(self, identity: str) -> bool:
        self.validate_chat_approval(identity)
        pending = self._pending_chat_approval
        assert pending is not None
        return pending.mode == "desktop" and self.desktop_runtime.user_auth_expired(
            pending.continuation
        )

    def resume_chat_user_auth(
        self,
        identity: str,
        choice: UserAuthChoice,
        *,
        cancellation_token: asyncio.Event | None = None,
    ) -> AgentResponse:
        """E02-T04: «Готово» или явный retry для паузы ``NEEDS_USER_AUTH``.

        Состояние попытки проверяется ДО того, как pending снимается:
        просроченное «Готово» и retry без истечения отклоняются, а run
        продолжает ждать в ``NEEDS_USER_AUTH``.
        """
        request = self.chat_user_auth_request(identity)
        if request is None:
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        expired = self.chat_user_auth_expired(identity)
        if choice == "done" and expired:
            raise ChatApprovalUnavailable("user_auth_attempt_expired")
        if choice == "retry" and not expired:
            raise ChatApprovalUnavailable("user_auth_retry_unavailable")
        return self.resume_chat_approval(
            identity, cancellation_token=cancellation_token, user_auth=choice
        )

    def resume_chat_approval(
        self,
        identity: str,
        *,
        cancellation_token: asyncio.Event | None = None,
        auto_goal_proof: ResolvedAutoGoal | None = None,
        user_auth: UserAuthChoice | None = None,
    ) -> AgentResponse:
        self.validate_chat_approval(identity)
        pending = self._pending_chat_approval
        assert pending is not None
        if isinstance(pending.continuation.approval, UserAuthRequest) != (user_auth is not None):
            # Approval-действие не продолжает паузу на вход, и наоборот.
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        if cancellation_requested(cancellation_token):
            raise ChatApprovalUnavailable("approval_continuation_not_started")
        if pending.mode == "desktop" and not self.desktop_runtime.has_continuation(
            pending.continuation
        ):
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        approval_snapshot = (
            self.last_approval_request,
            self.last_approval_source_endpoint,
            self.last_approval_resume_payload,
        )
        user_auth_snapshot = self.last_user_auth_request
        self._reset_approval_state(cancel_runtime=False)
        # E02-T09: resume того же run сохраняет его identity — editing-
        # грант этого run продолжает действовать после перевалидации.
        self._active_desktop_run_id = pending.desktop_run_id
        # #362 review P1: a resumed run keeps its identity and binds the
        # generation that owns it (first binding wins, so a no-op when
        # the original run already bound it).
        self._bind_generation_run(pending.desktop_run_id)
        runtime_result: RuntimeResult | None = None
        try:
            if pending.mode == "auto":
                assert pending.auto_run_id is not None
                if auto_goal_proof is None:
                    auto_outcome = self.auto_preset.resume(
                        pending.auto_run_id,
                        cancellation_token=cancellation_token,
                    )
                else:
                    auto_outcome = self.auto_preset.resume(
                        pending.auto_run_id,
                        cancellation_token=cancellation_token,
                        goal_proof=auto_goal_proof,
                    )
                runtime_result = auto_outcome
                self._log_chat_interaction(
                    raw_input=pending.raw_input, response_text=auto_outcome.text
                )
                if pending.record_in_history:
                    self._append_short_term(
                        [LLMMessage(role="assistant", content=auto_outcome.text)]
                    )
                return AgentResponse.from_auto(auto_outcome)
            if pending.mode == "desktop":
                outcome = self.desktop_runtime.resume(
                    pending.raw_input,
                    pending.continuation,
                    cancellation_token=cancellation_token,
                    user_auth=user_auth,
                    desktop_decision_identity=identity if pending.task_run is not None else None,
                )
                runtime_result = outcome
                return self._finalize_desktop_response(
                    outcome, pending.raw_input, pending.record_in_history
                )
            context = build_production_context(
                # Resume generates with continuation.config (tool_loop);
                # the transform budget must come from the same route.
                config=effective_route_config(self.main_config, pending.continuation),
                initial_messages=pending.continuation.history,
                result_factory=GenerationTransformResult,
                # Provenance of the original run is not carried in the
                # continuation; claiming the latest chat refs would
                # attribute another context to this checkpoint.
                memory_refs=(),
            )
            try:
                result = AgentToolLoop(max_iterations=pending.continuation.max_iterations).run(
                    brain=pending.brain,
                    gateway=self._build_tool_gateway(safe_mode_override=None),
                    messages=[],
                    on_generation_request=context.observe,
                    transform_generation_request=context.transform,
                    # The loop generates with the list it is given and uses the
                    # restored continuation only as the batch allowlist (E04-T04).
                    # It is the Chat catalog, not the run catalog: the same
                    # chat_exposed/read-only filter the live Chat loop publishes.
                    tools=self._chat_read_tool_specs(),
                    continuation=pending.continuation,
                    cancellation_token=cancellation_token,
                )
            finally:
                log_context_summary(self.tracer, context, "approval_resume")
        except AutoContinuationUnavailable as exc:
            self._pending_chat_approval = pending
            (
                self.last_approval_request,
                self.last_approval_source_endpoint,
                self.last_approval_resume_payload,
            ) = approval_snapshot
            code = (
                "approval_continuation_not_started"
                if str(exc) == "auto_continuation_not_started"
                else "approval_continuation_unavailable"
            )
            raise ChatApprovalUnavailable(code) from exc
        except DesktopContinuationUnavailable as exc:
            if (
                pending.mode == "desktop"
                and pending.task_run is not None
                and self.desktop_runtime.has_continuation(pending.continuation)
                and str(exc) == "approval_continuation_unavailable"
            ):
                # A canonical STOP or durable mismatch won before consumption.
                # Keep the exact pause addressable for cancellation, never carry
                # one-time rules from the refused approval into another attempt.
                self.desktop_policy_runtime.consume_once_rule_ids(
                    {rule.rule_id for rule in pending.desktop_once_rules}
                )
                self._pending_chat_approval = replace(pending, desktop_once_rules=())
                (
                    self.last_approval_request,
                    self.last_approval_source_endpoint,
                    self.last_approval_resume_payload,
                ) = approval_snapshot
                self.last_user_auth_request = user_auth_snapshot
            elif str(exc) in _USER_AUTH_REFUSALS:
                # Пауза в runtime осталась на месте (истекла между проверкой и
                # resume): run продолжает ждать, восстанавливаем pending.
                self._pending_chat_approval = pending
                (
                    self.last_approval_request,
                    self.last_approval_source_endpoint,
                    self.last_approval_resume_payload,
                ) = approval_snapshot
            raise ChatApprovalUnavailable(str(exc)) from exc
        except UserAuthRequired as exc:
            # Явный retry открыл новое окно входа: новая пауза того же run.
            self._capture_chat_approval(exc, pending.raw_input)
            next_pending = self._pending_chat_approval
            if next_pending is not None:
                self._pending_chat_approval = replace(
                    next_pending, record_in_history=pending.record_in_history
                )
            return AgentResponse(
                self._handle_user_auth_required(
                    exc.request,
                    raw_input=pending.raw_input,
                    record_in_history=pending.record_in_history,
                )
            )
        except ApprovalRequired as exc:
            self._capture_chat_approval(exc, pending.raw_input)
            next_pending = self._pending_chat_approval
            if next_pending is not None:
                self._pending_chat_approval = replace(
                    next_pending,
                    task_run=pending.task_run,
                    session_incarnation=pending.session_incarnation,
                    security_fingerprint=pending.security_fingerprint,
                    accepted_categories=frozenset(self.approved_categories),
                    policy_application=pending.policy_application,
                    web_evidence=pending.web_evidence,
                    record_in_history=pending.record_in_history,
                )
                next_pending = self._pending_chat_approval
            if (
                next_pending is not None
                and next_pending.continuation.pending_calls[0]
                == pending.continuation.pending_calls[0]
            ):
                self._pending_chat_approval = replace(
                    next_pending, desktop_once_rules=pending.desktop_once_rules
                )
            return AgentResponse(
                self._handle_approval_required(
                    exc.request,
                    raw_input=pending.raw_input,
                    source_endpoint=self.last_approval_source_endpoint,
                    resume_payload=self.last_approval_resume_payload,
                )
            )
        except ToolLoopExecutionError as exc:
            cause = exc.cause
            failure = (
                ResponseFailure(cause.code, str(cause))
                if isinstance(cause, ChatGPTPlanError)
                else ResponseFailure("provider_generation_failed", "Ошибка модели при продолжении")
            )
            error_text = f"[{failure.message}]"
            try:
                self._log_chat_interaction(raw_input=pending.raw_input, response_text=error_text)
                if pending.record_in_history:
                    self._append_short_term([LLMMessage(role="assistant", content=error_text)])
            except Exception:
                self.logger.exception("Continuation failed response history unavailable")
            return AgentResponse(
                error_text,
                runtime_result=exc.result,
                failure=failure,
            )
        except Exception:
            self.logger.exception("Chat continuation failed after claim")
            return AgentResponse(
                "[Ошибка продолжения ответа]",
                runtime_result=runtime_result,
                failure=ResponseFailure("continuation_failed", "Ошибка продолжения ответа"),
            )
        finally:
            remaining = self._pending_chat_approval
            if (
                remaining is None
                or remaining.continuation.pending_calls[0] != pending.continuation.pending_calls[0]
            ):
                self.desktop_policy_runtime.consume_once_rule_ids(
                    {rule.rule_id for rule in pending.desktop_once_rules}
                )
        if result.cancelled:
            return AgentResponse("Продолжение отменено.", runtime_result=result)
        assert pending.policy_application is not None and pending.web_evidence is not None
        try:
            reviewed = self._review_answer(result.text)
            blocked = self._web_search_block_reason(
                reviewed, self._merge_tool_web_search_evidence(pending.web_evidence, result)
            )
            return AgentResponse(
                self._finalize_chat_response(
                    last_content=pending.raw_input,
                    record_in_history=pending.record_in_history,
                    policy_application=pending.policy_application,
                    response_text=blocked if blocked is not None else reviewed,
                ),
                runtime_result=result,
            )
        except Exception:
            self.logger.exception("Chat continuation projection failed")
            return AgentResponse(
                "[Ошибка представления ответа]",
                runtime_result=result,
                failure=ResponseFailure(
                    "response_projection_failed", "Ошибка представления ответа"
                ),
            )

    def cancel_chat_approval(self, identity: str) -> dict[str, JSONValue] | None:
        pending = self._pending_chat_approval
        if pending is not None and pending.identity == identity:
            return self._reset_approval_state()
        return None

    def set_session_context(
        self,
        session_id: str | None,
        approved_categories: set[ApprovalCategory],
    ) -> None:
        self.session_id = session_id
        self.approved_categories = set(approved_categories)

    def set_desktop_policy_context(
        self,
        rules: list[DesktopApprovalRule],
        principal_id: str = "legacy",
    ) -> None:
        persistent = self.desktop_policy_store.list_rules(subject_principal_id=principal_id)
        pending = self._pending_chat_approval
        once_rules = pending.desktop_once_rules if pending is not None else ()
        self.desktop_policy_runtime = DesktopPolicyRuntime([*persistent, *rules, *once_rules])

    def clear_desktop_policy_context(self) -> None:
        self.desktop_policy_runtime = DesktopPolicyRuntime()

    def drain_consumed_desktop_rule_ids(self) -> list[str]:
        return self.desktop_policy_runtime.drain_consumed_rule_ids()

    def set_runtime_state(
        self,
        *,
        mode: str,
        active_plan: dict[str, JSONValue] | None,
        active_task: dict[str, JSONValue] | None,
        auto_state: dict[str, JSONValue] | None = None,
        enforce_plan_guard: bool,
    ) -> None:
        if mode != self.runtime_mode:
            self._reset_approval_state()
        self.runtime_mode = mode.strip().lower() if isinstance(mode, str) else "ask"
        self.runtime_active_plan = dict(active_plan) if isinstance(active_plan, dict) else None
        self.runtime_active_task = dict(active_task) if isinstance(active_task, dict) else None
        self.runtime_auto_state = dict(auto_state) if isinstance(auto_state, dict) else None
        self.runtime_plan_guard_enabled = bool(enforce_plan_guard)

    def apply_runtime_workspace_root(self, workspace_root: str | Path | None) -> None:
        if isinstance(workspace_root, Path):
            workspace_root = str(workspace_root)
        if not isinstance(workspace_root, str) or not workspace_root.strip():
            self.runtime_workspace_root = None
            return
        candidate = Path(workspace_root.strip()).expanduser().resolve()
        if not candidate.exists() or not candidate.is_dir():
            self.runtime_workspace_root = None
            return
        self.runtime_workspace_root = str(candidate)

    def _run_spec(
        self,
        *,
        budget: RunBudget | None = None,
        mode: ExecutionMode | None = None,
    ) -> RunSpec:
        """Derive the run contract from the Agent's runtime state.

        An explicit ``mode`` overrides the Agent's runtime mode for this
        single run only (e.g. a user-initiated UI action such as TTS speak
        runs under an act context while the chat default stays ask).
        The Agent's ``runtime_mode`` is never mutated here.
        """
        return build_run_spec(
            mode=getattr(self, "runtime_mode", "ask") if mode is None else mode,
            active_plan=getattr(self, "runtime_active_plan", None),
            active_task=getattr(self, "runtime_active_task", None),
            enforce_plan_guard=bool(getattr(self, "runtime_plan_guard_enabled", False)),
            budget=budget,
        )

    def _approval_context(self, *, safe_mode_override: bool | None = None) -> ApprovalContext:
        safe_mode = bool(self.tools_enabled.get("safe_mode", False))
        if safe_mode_override is not None:
            safe_mode = safe_mode_override
        normalized: set[ApprovalCategory] = set(self.approved_categories)
        browser_tool = getattr(self, "desktop_browser_tool", None)
        current_origin = getattr(browser_tool, "current_origin", None)
        return ApprovalContext(
            safe_mode=safe_mode,
            session_id=self.session_id,
            approved_categories=normalized,
            execution_target=(
                "desktop" if getattr(self, "runtime_mode", "ask") == "desktop" else "sandbox"
            ),
            desktop_policy=getattr(self, "desktop_policy_runtime", None),
            desktop_security=getattr(self, "desktop_security", None),
            run_id=getattr(self, "_active_desktop_run_id", None),
            browser_origin=current_origin if callable(current_origin) else None,
        )

    def _build_tool_gateway(
        self,
        *,
        pre_call: Callable[[ToolRequest], object | None] | None = None,
        post_call: (Callable[[ToolRequest, ToolResult, object | None], None] | None) = None,
        safe_mode_override: bool | None = None,
        confirmed_decision: bool = False,
        budget: RunBudget | None = None,
        run_mode: ExecutionMode | None = None,
        stop_store: object | None = None,
        stop_run_id: str | None = None,
    ) -> ToolGateway:
        # E01-T02: the run carries its own policy snapshot, built here
        # from the runtime state. The global ToolRegistry mode is no
        # longer mutated on the run path.
        spec = self._run_spec(budget=budget, mode=run_mode)

        computer_log: ComputerActivityLog | None = getattr(self, "_computer_log", None)

        def _combined_pre_call(request: ToolRequest) -> object | None:
            main_ctx = pre_call(request) if pre_call else None
            computer_ctx = computer_log.pre_call(request) if computer_log is not None else None
            return (main_ctx, computer_ctx)

        def _post_call(request: ToolRequest, result: ToolResult, context: object | None) -> None:
            main_ctx, computer_ctx = context if isinstance(context, tuple) else (context, None)
            if post_call:
                post_call(request, result, main_ctx)
            if computer_log is not None:
                computer_log.post_call(request, result, computer_ctx)
            self._track_tool_error(request, result)

        combined_pre: Callable[[ToolRequest], object | None] | None
        has_pre = pre_call is not None or computer_log is not None
        combined_pre = _combined_pre_call if has_pre else None
        resolved_stop_store = (
            stop_store if stop_store is not None else getattr(self, "_run_stop_store", None)
        )
        candidate_stop_fence = stop_fence_for(resolved_stop_store)
        effective_stop_run_id = stop_run_id or getattr(self, "_active_desktop_run_id", None)
        stop_fence = candidate_stop_fence if effective_stop_run_id is not None else None

        return ToolGateway(
            self.tool_registry,
            pre_call=combined_pre,
            post_call=_post_call,
            approval_context=self._approval_context(safe_mode_override=safe_mode_override),
            log_event=self.tracer.log,
            confirmed_decision=confirmed_decision,
            workspace_access=(
                value
                if isinstance(value := getattr(self, "_workspace_access", None), WorkspaceAccess)
                else None
            ),
            workspace_pool=(
                pool
                if isinstance(pool := getattr(self, "_workspace_pool", None), ManagedWorkspacePool)
                else None
            ),
            workspace_principal_id=self.user_id,
            run_policy=spec.policy,
            stop_fence=stop_fence,
            stop_principal_id=self.user_id,
            stop_run_id=effective_stop_run_id,
        )

    def _track_tool_error(self, request: ToolRequest, result: ToolResult) -> None:
        if result.ok:
            self._tool_error_counts.pop(request.name, None)
            return
        if not self._should_track_tool_error(result):
            return
        count = self._tool_error_counts.get(request.name, 0) + 1
        self._tool_error_counts[request.name] = count
        if count < SKILL_CANDIDATE_TOOL_ERROR_THRESHOLD:
            return
        self._tool_error_counts[request.name] = 0
        self._record_tool_error_inbox(request, result, count)
        self._record_tool_error_candidate(request, result, count)

    def _should_track_tool_error(self, result: ToolResult) -> bool:
        error_text = (result.error or "").lower()
        if not error_text:
            return True
        ignore_markers = (
            "safe mode",
            "отключ",
            "не зарегистрирован",
            "требуется подтверждение",
            "confirmed_decision_required",
            "approval",
        )
        return not any(marker in error_text for marker in ignore_markers)

    def _record_unknown_skill_candidate(
        self, user_input: str, skill_decision: SkillMatchDecision | None
    ) -> None:
        patterns = suggest_patterns(user_input)
        if not patterns:
            patterns = ["unknown"]
        draft = CandidateDraft(
            title=f"Unknown request: {patterns[0]}",
            reason="unknown_request",
            requests=[sanitize_text(user_input)],
            patterns=patterns,
            entrypoints=["unknown"],
            expected_behavior=[
                "Handle the request safely using tools and code changes.",
            ],
            risk=self._risk_from_flags([]),
            notes=[
                "route_reason=chat_fallback",
                f"skill_status={skill_decision.status if skill_decision is not None else 'none'}",
            ],
        )
        key = f"unknown:{patterns[0]}"
        try:
            path = self._skill_candidate_writer.write_once(key, draft)
        except Exception as exc:  # noqa: BLE001
            self.tracer.log("skill_candidate_error", str(exc))
            return
        if path is not None:
            self._inc_metric("candidate_written_count")
            self.tracer.log(
                "skill_candidate_created",
                path.name,
                {"reason": draft.reason, "key": key},
            )

    def _record_unknown_inbox(
        self, user_input: str, skill_decision: SkillMatchDecision | None
    ) -> None:
        summary = f"Неизвестный запрос: {sanitize_text(user_input)}"
        meta: dict[str, JSONValue] = {
            "reason": "unknown_request",
            "route": "chat",
            "risk_flags": [],
            "skill_status": skill_decision.status if skill_decision is not None else "none",
        }
        try:
            item = self._memory_inbox_writer.write_once(
                summary,
                source="agent",
                meta=meta,
                title="Unknown request",
                tags=["unknown_request"],
            )
        except Exception as exc:  # noqa: BLE001
            self.tracer.log("memory_inbox_error", str(exc), {"reason": "unknown_request"})
            return
        if item is not None:
            self.tracer.log("memory_inbox_written", item.id, {"reason": "unknown_request"})

    def _record_tool_error_candidate(
        self,
        request: ToolRequest,
        result: ToolResult,
        count: int,
    ) -> None:
        error_text = sanitize_text(result.error or "unknown error")
        request_text = sanitize_text(self._last_user_input or "")
        draft = CandidateDraft(
            title=f"Tool error: {request.name}",
            reason="tool_error",
            requests=[request_text] if request_text else ["unknown"],
            patterns=[request.name],
            entrypoints=[request.name],
            expected_behavior=[
                "Provide a stable tool workflow and recover from failures.",
            ],
            risk="medium",
            notes=[f"error={error_text}", f"count={count}"],
        )
        key = f"tool_error:{request.name}"
        try:
            path = self._skill_candidate_writer.write_once(key, draft)
        except Exception as exc:  # noqa: BLE001
            self.tracer.log("skill_candidate_error", str(exc))
            return
        if path is not None:
            self._inc_metric("candidate_written_count")
            self.tracer.log(
                "skill_candidate_created",
                path.name,
                {"reason": draft.reason, "tool": request.name},
            )

    def _record_tool_error_inbox(
        self,
        request: ToolRequest,
        result: ToolResult,
        count: int,
    ) -> None:
        summary = f"Tool error threshold reached: {request.name}"
        meta: dict[str, JSONValue] = {
            "reason": "tool_error",
            "tool": request.name,
            "error": sanitize_text(result.error or "unknown error"),
            "count": count,
            "threshold": SKILL_CANDIDATE_TOOL_ERROR_THRESHOLD,
        }
        try:
            item = self._memory_inbox_writer.write_once(
                summary,
                source="agent",
                meta=meta,
                title="Tool error threshold",
                tags=["tool_error"],
            )
        except Exception as exc:  # noqa: BLE001
            self.tracer.log("memory_inbox_error", str(exc), {"reason": "tool_error"})
            return
        if item is not None:
            self.tracer.log("memory_inbox_written", item.id, {"reason": "tool_error"})

    def _risk_from_flags(self, flags: list[str]) -> SkillRisk:
        high = {"sudo", "system", "install", "git"}
        if any(flag in high for flag in flags):
            return "high"
        if "tools" in flags or "filesystem" in flags:
            return "medium"
        return "low"

    def drain_computer_events(self) -> list[dict[str, JSONValue]]:
        computer_log: ComputerActivityLog | None = getattr(self, "_computer_log", None)
        if computer_log is None:
            return []
        return computer_log.drain()

    def consume_workspace_diffs(self) -> list[WorkspaceDiffEntry]:
        diffs = list(self._workspace_diffs.values())
        self._workspace_diff_baselines.clear()
        self._workspace_diffs.clear()
        return diffs

    def _diff_workspace_root(self) -> Path:
        # Both roots accept Path or str: runtime_workspace_root is
        # declared str, fallback_workspace_root is a Path, and
        # callers/fakes assign either shape to either attribute.
        for attr in ("runtime_workspace_root", "fallback_workspace_root"):
            root = getattr(self, attr, None)
            if isinstance(root, Path):
                return root
            if isinstance(root, str) and root.strip():
                return Path(root)
        return _workspace_root()

    def _normalize_workspace_path(self, raw_path: str) -> Path | None:
        if not raw_path:
            return None
        try:
            return normalize_sandbox_path(raw_path, self._diff_workspace_root())
        except Exception:  # noqa: BLE001
            return None

    def _read_workspace_text(self, path: Path) -> str | None:
        try:
            if not path.exists() or not path.is_file():
                return ""
            if path.stat().st_size > _max_file_bytes():
                return None
            return path.read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001
            return None

    def _workspace_diff_pre_call(self, request: ToolRequest) -> str | None:
        if request.name not in {"workspace_write", "workspace_patch"}:
            return None
        if request.name == "workspace_patch" and bool(request.args.get("dry_run", False)):
            return None
        raw_path = request.args.get("path")
        if not isinstance(raw_path, str):
            return None
        path = self._normalize_workspace_path(raw_path)
        if path is None:
            return None
        before = self._read_workspace_text(path)
        if before is None:
            return None
        rel_path = str(path.relative_to(self._diff_workspace_root()))
        self._workspace_diff_baselines.setdefault(rel_path, before)
        return rel_path

    def _workspace_diff_post_call(
        self,
        request: ToolRequest,
        result: ToolResult,
        context: object | None,
    ) -> None:
        if not isinstance(context, str) or not context:
            return
        if not result.ok:
            return
        if request.name == "workspace_patch" and bool(result.data.get("dry_run", False)):
            return
        raw_path = request.args.get("path")
        if not isinstance(raw_path, str):
            return
        path = self._normalize_workspace_path(raw_path)
        if path is None:
            return
        after = self._read_workspace_text(path)
        if after is None:
            return
        baseline = self._workspace_diff_baselines.get(context)
        if baseline is None:
            baseline = ""
        diff_text = self._build_workspace_diff(baseline, after, context)
        if not diff_text.strip():
            self._workspace_diffs.pop(context, None)
            return
        added, removed = self._count_diff_lines(diff_text)
        self._workspace_diffs[context] = WorkspaceDiffEntry(
            path=context,
            added=added,
            removed=removed,
            diff=diff_text,
        )

    def _build_workspace_diff(self, before: str, after: str, label: str) -> str:
        diff_lines = difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            lineterm="",
        )
        return "\n".join(diff_lines)

    def _count_diff_lines(self, diff_text: str) -> tuple[int, int]:
        added = 0
        removed = 0
        for line in diff_text.splitlines():
            if line.startswith(("+++ ", "--- ", "@@")):
                continue
            if line.startswith("+"):
                added += 1
            elif line.startswith("-"):
                removed += 1
        return added, removed

    def call_tool(
        self,
        name: str,
        args: dict[str, JSONValue] | None = None,
        raw_input: str | None = None,
        *,
        confirmed_decision: bool = False,
        run_mode: ExecutionMode | None = None,
    ) -> ToolResult:
        if name == "workspace_run":
            # Ручной resume хранит категории, а не immutable workspace approval.
            # Новый executor доступен native Gateway/continuation, не этому entrypoint.
            return sandbox_execution_failure()
        request = ToolRequest(name=name, args=args or {})
        return self._call_tool_logged(
            raw_input or f"tool:{name}",
            request,
            confirmed_decision=confirmed_decision,
            run_mode=run_mode,
        )

    def call_owner_terminal(
        self,
        *,
        args: dict[str, JSONValue],
        cancelled: Callable[[], bool],
        expected_binding: WorkspaceBinding | None = None,
    ) -> ToolResult:
        """Authenticated manual Owner entrypoint; not model or category resume."""
        context = self._approval_context()
        command = args.get("command")
        if (
            context.execution_target != "sandbox"
            or context.safe_mode
            or getattr(self, "runtime_mode", "ask") not in {"act", "auto"}
            or not isinstance(context.session_id, str)
            or not isinstance(command, str)
            or args.get("cwd_mode") != "session_root"
        ):
            return ToolResult.failure("General managed terminal requires Owner ACT/AUTO + YOLO.")
        request = ToolRequest(
            "workspace_terminal_run",
            args=args,
            owner_terminal_intent=OwnerTerminalIntent(
                self.user_id, context.session_id, command, cancelled, expected_binding
            ),
        )
        return self._call_tool_logged("ui:owner_terminal", request)

    def _call_tool_logged(
        self,
        raw_input: str,
        request: ToolRequest,
        *,
        safe_mode_override: bool | None = None,
        confirmed_decision: bool = False,
        run_mode: ExecutionMode | None = None,
    ) -> ToolResult:
        pre_call = None
        post_call = None
        if not raw_input.startswith("ui:"):
            pre_call = self._workspace_diff_pre_call
            post_call = self._workspace_diff_post_call
        # E02-T09: прямой вызов инструмента — отдельный run: editing-
        # грант прошлого run сюда не переносится.
        previous_run_id = getattr(self, "_active_desktop_run_id", None)
        self._active_desktop_run_id = uuid.uuid4().hex
        try:
            gateway = self._build_tool_gateway(
                pre_call=pre_call,
                post_call=post_call,
                safe_mode_override=safe_mode_override,
                confirmed_decision=confirmed_decision,
                run_mode=run_mode,
            )
            try:
                result = gateway.call(request)
            except ApprovalRequired:
                result = ToolResult.failure("Требуется подтверждение")
                self._log_tool_interaction(raw_input=raw_input, request=request, result=result)
                raise
        finally:
            self._active_desktop_run_id = previous_run_id
        self._log_tool_interaction(raw_input=raw_input, request=request, result=result)
        return result

    def _log_chat_interaction(
        self,
        raw_input: str,
        response_text: str,
        *,
        retrieved_memory_ids: list[str] | None = None,
        applied_policy_ids: list[str] | None = None,
    ) -> str:
        interaction_id = str(uuid.uuid4())
        log = ChatInteractionLog(
            interaction_id=interaction_id,
            user_id=self.user_id,
            interaction_kind=InteractionKind.CHAT,
            raw_input=raw_input,
            mode=InteractionMode.STANDARD,
            created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            response_text=response_text,
            retrieved_memory_ids=retrieved_memory_ids or [],
            applied_policy_ids=applied_policy_ids or [],
        )
        self._interaction_store.log_interaction(log)
        self.last_chat_interaction_id = interaction_id
        self.tracer.log(
            "interaction_logged",
            "Chat interaction stored",
            {"interaction_id": interaction_id},
        )
        return interaction_id

    def _log_tool_interaction(
        self,
        raw_input: str,
        request: ToolRequest,
        result: ToolResult,
    ) -> None:
        status, blocked_reason = self._classify_tool_result(result)
        output_preview = None
        if result.ok:
            if "output" in result.data:
                output_preview = str(result.data.get("output") or "")
            else:
                output_preview = str(result.data)
        log = ToolInteractionLog(
            interaction_id=str(uuid.uuid4()),
            user_id=self.user_id,
            interaction_kind=InteractionKind.TOOL,
            raw_input=raw_input,
            mode=InteractionMode.STANDARD,
            created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            tool_name=request.name,
            tool_args=request.args,
            tool_status=status,
            blocked_reason=blocked_reason,
            tool_output_preview=output_preview,
            tool_error=None if result.ok else (result.error or "unknown error"),
            tool_meta=result.meta,
        )
        self._interaction_store.log_interaction(log)

    def _classify_tool_result(self, result: ToolResult) -> tuple[ToolStatus, BlockedReason | None]:
        if result.ok:
            return ToolStatus.OK, None
        error = (result.error or "").strip()
        error_lower = error.lower()

        approval_markers = ("требуется подтверждение", "approval required")
        if any(marker in error_lower for marker in approval_markers):
            return ToolStatus.BLOCKED, BlockedReason.APPROVAL_REQUIRED

        if error == "Safe mode: инструмент отключён":
            return ToolStatus.BLOCKED, BlockedReason.SAFE_MODE_BLOCKED
        if "не зарегистрирован" in error_lower:
            return ToolStatus.BLOCKED, BlockedReason.TOOL_NOT_REGISTERED
        if error.startswith("Инструмент ") and error.endswith(" отключён"):
            return ToolStatus.BLOCKED, BlockedReason.TOOL_DISABLED

        sandbox_markers = (
            "sandbox violation",
            "путь вне",
            "песочниц",
            "sandbox_root",
            "выход за пределы песоч",
        )
        if any(marker in error_lower for marker in sandbox_markers):
            return ToolStatus.BLOCKED, BlockedReason.SANDBOX_VIOLATION

        validation_markers = (
            "не указан",
            "нужны ",
            "должен быть",
            "некоррект",
            "неизвестн",
            "запрещ",
            "опасн",
            "цепоч",
            "команда пуста",
        )
        if any(marker in error_lower for marker in validation_markers):
            return ToolStatus.BLOCKED, BlockedReason.VALIDATION_ERROR

        return ToolStatus.ERROR, None

    def _apply_policies(self, user_message: str) -> PolicyApplication:
        rules = self._interaction_store.list_policy_rules(self.user_id)
        return self._rule_engine.apply(user_message=user_message, rules=rules)

    def _append_policy_instructions(
        self,
        messages: list[LLMMessage],
        policy_application: PolicyApplication,
    ) -> list[LLMMessage]:
        if not policy_application.instructions:
            return messages
        lines = [
            "Политики (approved):",
            *[f"- {t}" for t in policy_application.instructions],
        ]
        return [*messages, LLMMessage(role="system", content="\n".join(lines))]

    def record_feedback_event(
        self,
        *,
        interaction_id: str,
        rating: FeedbackRating,
        labels: list[FeedbackLabel] | None = None,
        free_text: str | None = None,
    ) -> None:
        cleaned_free_text = free_text.strip() if free_text else ""
        normalized_free_text = cleaned_free_text if cleaned_free_text else None

        unique_labels: list[FeedbackLabel] = []
        seen: set[FeedbackLabel] = set()
        for label in labels or []:
            if label in seen:
                continue
            unique_labels.append(label)
            seen.add(label)

        event = FeedbackEvent(
            feedback_id=str(uuid.uuid4()),
            interaction_id=interaction_id,
            user_id=self.user_id,
            rating=rating,
            created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            labels=unique_labels,
            free_text=normalized_free_text,
        )
        self._interaction_store.add_feedback_event(event)
        self.tracer.log(
            "feedback_event_saved",
            rating.value,
            {
                "labels": [label.value for label in unique_labels],
                "interaction_id": interaction_id,
            },
        )

    def handle_auto_command(
        self,
        goal: str,
        *,
        skill_resolution: SkillResolution | None = None,
        capture_binding: CaptureBinding | None = None,
        cancellation_token: asyncio.Event | None = None,
    ) -> AutoRunOutcome:
        goal_clean = goal.strip() or "auto run"
        self.tracer.log("auto_invoke", f"Auto preset canonical loop: {goal_clean}")
        return self.auto_preset.run(
            goal_clean,
            skill_resolution=skill_resolution,
            capture_binding=capture_binding,
            cancellation_token=cancellation_token,
        )

    def cancel_auto_run(
        self,
        run_id: str,
        *,
        reason: str = "cancelled_by_user",
        reject_fact: RunApprovalState | None = None,
    ) -> dict[str, JSONValue] | None:
        run_id_clean = run_id.strip()
        if not run_id_clean:
            return None
        return self.auto_preset.cancel(run_id_clean, reason=reason, reject_fact=reject_fact)

    def reconfigure_models(
        self,
        main_config: ModelConfig,
        main_api_key: str | None = None,
        *,
        persist: bool = True,
        main_api_key_provider: Callable[[], str | None] | None = None,
    ) -> None:
        """Переинициализирует мозг с новыми настройками."""
        self.main_config = main_config
        self._main_api_key_provider = main_api_key_provider
        self._main_api_key_fingerprint = credential_fingerprint(
            main_api_key_provider() if main_api_key_provider is not None else main_api_key
        )
        # Bounded handle: raw key is not retained.
        self.main_api_key = None if main_api_key_provider is not None else main_api_key
        self.brain = self._build_brain()
        if self._native_tool_qualification is not None and (
            not isinstance(self.brain, LocalHttpBrain)
            or not self._native_tool_qualification.valid_for(self.brain.request_binding())
        ):
            self._native_tool_qualification = None
            self.brain = self._build_brain()
        summarizer = getattr(self, "_session_summarizer", None)
        if summarizer is not None:
            summarizer.brain = self.brain
        extractor = getattr(self, "_claim_extractor", None)
        if extractor is not None:
            extractor._brain = self.brain
        if persist:
            save_model_configs(self.main_config)
        self.tracer.log("brain_reconfigured", "Мозг переинициализирован")

    def _format_plan(self, plan: TaskPlan) -> str:
        lines: list[str] = []
        for index, step in enumerate(plan.steps, start=1):
            status_key = step.status.value if hasattr(step.status, "value") else str(step.status)
            status_icon = {
                "pending": "⏳",
                "in_progress": "🔄",
                "done": "✅",
                "error": "❌",
            }.get(status_key, "•")
            result_preview = f" — {step.result}" if step.result else ""
            lines.append(f"{index}. {status_icon} {step.description}{result_preview}")
        return "\n".join(lines)

    def _format_tool_result(self, result: ToolResult) -> str:
        if result.ok:
            if "output" in result.data:
                return str(result.data["output"])
            return str(result.data)
        error = result.error or "Неизвестная ошибка"
        return f"[Ошибка инструмента: {error}]"

    def _format_command_lane_response(self, response: str) -> str:
        prefix = "Командный режим (без MWV)"
        base = prefix if not response else f"{prefix}\n{response}".strip()
        return self._append_report_block(
            base,
            route="command",
            trace_id=None,
            attempts=None,
            verifier=None,
            next_steps=[],
            stop_reason_code=StopReasonCode.COMMAND_LANE_NOTICE,
            plan_summary="Ручной command lane без MWV-плана.",
            execution_summary=response or "Командный ответ сформирован.",
        )

    def _strip_report_block(self, text: str) -> str:
        lines = [line for line in text.splitlines() if not line.startswith(MWV_REPORT_PREFIX)]
        return "\n".join(lines).strip()

    def _format_report_block(
        self,
        *,
        route: str,
        trace_id: str | None,
        attempts: tuple[int, int] | None,
        verifier: VerificationResult | None,
        next_steps: list[str] | None,
        stop_reason_code: StopReasonCode | None,
        ux_contract: UXContractSummary,
        skill: dict[str, JSONValue] | None = None,
    ) -> str:
        payload: dict[str, JSONValue] = {"route": route, "trace_id": trace_id}
        payload["plan_summary"] = ux_contract.plan_summary
        payload["execution_summary"] = ux_contract.execution_summary
        if skill is not None:
            payload["skill"] = dict(skill)
        is_stop = stop_reason_code is not None
        if attempts is not None:
            payload["attempts"] = {"current": attempts[0], "max": attempts[1]}
        elif is_stop:
            payload["attempts"] = {"current": 1, "max": 1}
        if verifier is not None:
            payload["verifier"] = {
                "status": "ok" if verifier.status == VerificationStatus.PASSED else "fail",
                "duration_ms": verifier.duration_ms,
            }
        elif is_stop:
            payload["verifier"] = {"status": "unknown", "duration_ms": None}
        if next_steps is not None:
            payload["next_steps"] = self._normalize_report_steps(next_steps)
        elif is_stop:
            payload["next_steps"] = []
        if stop_reason_code is not None:
            payload["stop_reason_code"] = stop_reason_code.value
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return f"{MWV_REPORT_PREFIX}{encoded}"

    def _normalize_report_steps(self, steps: list[str]) -> list[str]:
        normalized: list[str] = []
        for step in steps:
            cleaned = step.strip()
            if cleaned.startswith("- "):
                cleaned = cleaned[2:].strip()
            normalized.append(cleaned)
        return normalized[:3]

    def _compact_summary_text(self, text: str, *, fallback: str) -> str:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            cleaned = fallback
        if len(cleaned) <= _MAX_UX_SUMMARY_CHARS:
            return cleaned
        return f"{cleaned[: _MAX_UX_SUMMARY_CHARS - 3].rstrip()}..."

    def _build_ux_contract(
        self,
        *,
        route: str,
        text: str,
        plan_summary: str | None,
        execution_summary: str | None,
    ) -> UXContractSummary:
        plan_fallbacks = {
            "chat": "План не требуется для chat-маршрута.",
            "command": "Ручной command lane без MWV-плана.",
        }
        execution_fallbacks = {
            "chat": "Ответ сформирован моделью.",
            "command": "Командный ответ сформирован.",
        }
        plan = self._compact_summary_text(
            plan_summary or "",
            fallback=plan_fallbacks.get(route, "План не указан."),
        )
        execution = self._compact_summary_text(
            execution_summary or "",
            fallback=execution_fallbacks.get(
                route,
                self._compact_summary_text(text, fallback="Выполнение завершено."),
            ),
        )
        self.last_plan_summary = plan
        self.last_execution_summary = execution
        return UXContractSummary(plan_summary=plan, execution_summary=execution)

    def _append_report_block(
        self,
        text: str,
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
    ) -> str:
        ux_contract = self._build_ux_contract(
            route=route,
            text=text,
            plan_summary=plan_summary,
            execution_summary=execution_summary,
        )
        report = self._format_report_block(
            route=route,
            trace_id=trace_id,
            attempts=attempts,
            verifier=verifier,
            next_steps=next_steps,
            stop_reason_code=stop_reason_code,
            ux_contract=ux_contract,
            skill=skill,
        )
        if not text:
            return report
        return f"{text}\n{report}"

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
    ) -> str:
        steps = next_steps or ["Уточни запрос или попробуй снова."]
        lines = [
            f"Что случилось: {what}",
            f"Почему: {why}",
            "Что делать дальше:",
            *[f"- {step}" for step in steps[:3]],
        ]
        if trace_id:
            lines.append(f"trace_id={trace_id}")
        self.tracer.log(
            "stop_response",
            what,
            {
                "stop_reason_code": stop_reason_code.value,
                "route": route,
                "trace_id": trace_id or "",
            },
        )
        return self._append_report_block(
            "\n".join(lines).strip(),
            route=route,
            trace_id=trace_id,
            attempts=attempts,
            verifier=verifier,
            next_steps=steps,
            stop_reason_code=stop_reason_code,
            plan_summary=plan_summary or what,
            execution_summary=execution_summary or why,
            skill=skill,
        )

    def _handle_user_auth_required(
        self,
        request: UserAuthRequest,
        *,
        raw_input: str,
        record_in_history: bool = False,
    ) -> str:
        """Ответ run, ожидающего ручного входа (``NEEDS_USER_AUTH``).

        ``last_approval_request`` снимается: это не подтверждение действия.
        Источник и payload continuation остаются для UI-решения «Готово».
        """
        self.last_approval_request = None
        self.last_user_auth_request = request
        text = self._format_stop_response(
            what="Нужен ручной вход: " + USER_AUTH_PROMPT,
            why=(
                f"reason={NEEDS_USER_AUTH}; страница: {request.title or request.url}; "
                "пароль и код вводятся только в окне Chromium"
            ),
            next_steps=[
                "Войди в окне Chromium на ПК и нажми «Готово».",
                "«Готово» не подтверждает вход: агент заново проверит страницу.",
            ],
            stop_reason_code=StopReasonCode.NEEDS_USER_AUTH,
            route="desktop",
        )
        self._log_chat_interaction(raw_input=raw_input, response_text=text)
        if record_in_history:
            self._append_short_term([LLMMessage(role="assistant", content=text)])
        return text

    def _handle_approval_required(
        self,
        request: ApprovalRequest,
        *,
        raw_input: str,
        record_in_history: bool = False,
        command_lane: bool = False,
        source_endpoint: str | None = None,
        resume_payload: dict[str, JSONValue] | None = None,
    ) -> str:
        self.last_approval_request = request
        required = ", ".join(request.required_categories) if request.required_categories else "n/a"
        why_parts = [f"category={request.category}", f"required={required}"]
        if command_lane:
            why_parts.append("mode=command_lane (без MWV)")
        # E01-T08: MWV-маршрута больше нет; не-auto режимы — chat.
        route = "command" if command_lane else "auto" if self.runtime_mode == "auto" else "chat"
        next_source = source_endpoint.strip() if isinstance(source_endpoint, str) else ""
        next_resume = dict(resume_payload) if isinstance(resume_payload, dict) else {}
        self.last_approval_source_endpoint = next_source or None
        self.last_approval_resume_payload = next_resume or None
        error_text = self._format_stop_response(
            what="Требуется подтверждение действия",
            why="; ".join(why_parts),
            next_steps=[
                "Подтверди действие или отмени его.",
                "При необходимости уточни команду.",
            ],
            stop_reason_code=StopReasonCode.APPROVAL_REQUIRED,
            route=route,
        )
        self._log_chat_interaction(raw_input=raw_input, response_text=error_text)
        if record_in_history:
            self._append_short_term([LLMMessage(role="assistant", content=error_text)])
        return error_text
