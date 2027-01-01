from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from core.auto_preset import AutoRunOutcome
from core.desktop_runtime import DesktopRunOutcome
from core.tool_loop import AgentToolLoopResult
from llm.stream_model import StreamEvent
from llm.types import LLMResult
from shared.task_run import ProducerKind, ProducerReport, TaskRun


@dataclass(frozen=True, slots=True)
class LocalResponseOutcome:
    """Наблюдаемый локальный ответ/decision, без утверждения о tool execution или acceptance."""

    reason: Literal["memory", "skill_blocked", "decision_required"]
    execution_started: Literal[False] = False


RuntimeResult = (
    AutoRunOutcome | AgentToolLoopResult | LLMResult | DesktopRunOutcome | LocalResponseOutcome
)


@dataclass(frozen=True, slots=True)
class ResponseFailure:
    """Ошибка получения/projection ответа; не outcome уже выполненных tools."""

    code: str
    message: str
    typed_error: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class AgentResponse:
    """Ответ runtime до HTTP/UI projection; не terminal acceptance или execution evidence."""

    text: str
    runtime_result: RuntimeResult | None = None
    failure: ResponseFailure | None = None
    ordinary_ask: bool = False
    # The run row the restart claim wrote; only a resumed run has one, and the
    # caller submits the result on this version instead of a stale snapshot.
    task_run: TaskRun | None = None

    @classmethod
    def from_auto(
        cls, outcome: AutoRunOutcome, *, task_run: TaskRun | None = None
    ) -> AgentResponse:
        """Preserve Auto provider failure across fresh and resumed projections."""
        failure = (
            ResponseFailure(
                outcome.failure_code,
                outcome.failure_message,
                outcome.provider_failure.to_ui_dict() if outcome.provider_failure else None,
            )
            if outcome.failure_code is not None and outcome.failure_message is not None
            else None
        )
        return cls(outcome.text, runtime_result=outcome, failure=failure, task_run=task_run)

    def producer_report(self) -> ProducerReport:
        """Explicit allowlist; never persist the runtime object, messages or private metadata."""
        result = self.runtime_result
        if isinstance(result, AutoRunOutcome):
            kind = ProducerKind.AUTO
        elif isinstance(result, AgentToolLoopResult):
            kind = ProducerKind.NATIVE_LOOP
        elif isinstance(result, LLMResult):
            kind = ProducerKind.MODEL
        elif isinstance(result, DesktopRunOutcome):
            kind = ProducerKind.DESKTOP
        elif isinstance(result, LocalResponseOutcome):
            kind = ProducerKind.LOCAL
        else:
            raise ValueError("Submission requires a supported typed runtime result")
        return ProducerReport(
            kind,
            self.text,
            self.failure.code if self.failure is not None else None,
            self.failure.message if self.failure is not None else None,
        )


@dataclass(frozen=True, slots=True)
class ResponseProduced(StreamEvent):
    """Request-local результат Agent; не provider event и не lifecycle transition."""

    response: AgentResponse
