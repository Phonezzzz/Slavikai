from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, TypedDict

from shared.tool_capture import ToolCaptureContext
from shared.workspace_binding import WorkspaceBinding, WorkspaceFileBudget

JSONPrimitive = str | bytes | int | float | bool | None
JSONValue = JSONPrimitive | Sequence["JSONValue"] | Mapping[str, "JSONValue"]


class ActiveGenerationSnapshot(TypedDict):
    """Typed live-generation fact carried by UI snapshots.

    ``cancelling`` is the generation token state at snapshot time:
    a cancel was requested but the generation has not finished.
    Absence of the field in a payload claims nothing; an explicit
    ``None`` beside it is the server saying no generation is live.
    """

    stream_id: str
    cancelling: bool


class ToolResultStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


@dataclass(frozen=True)
class OwnerTerminalIntent:
    """Trusted server manual terminal authority; never parsed from tool arguments."""

    principal_id: str
    session_id: str
    command: str
    cancelled: Callable[[], bool] = field(repr=False, compare=False)
    expected_binding: WorkspaceBinding | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ToolRequest:
    name: str
    args: dict[str, JSONValue] = field(default_factory=dict)
    workspace_binding: WorkspaceBinding | None = field(default=None, repr=False, compare=False)
    capture: ToolCaptureContext | None = field(default=None, repr=False, compare=False)
    workspace_file_budget: WorkspaceFileBudget | None = field(
        default=None, repr=False, compare=False
    )
    # E02-T04: id попытки ручного входа, которую владелец run завершил
    # кнопкой «Готово». Python-only, как workspace_binding: выставляет только
    # ToolGateway.call_user_auth_resumed, модель задать его не может.
    user_auth_resume: str | None = field(default=None, repr=False, compare=False)
    # E02-T09: origin страницы на момент policy-решения для browser
    # input/select. Python-only: выставляет только ToolGateway после
    # allow-решения; browser tool перепроверяет фактический origin
    # перед исполнением и не выполняет действие при расхождении.
    expected_browser_origin: str | None = field(default=None, repr=False, compare=False)
    owner_terminal_intent: OwnerTerminalIntent | None = field(
        default=None, repr=False, compare=False
    )
    # Server-only exact model-batch tool snapshot (allowed_tool_names at
    # dispatch in core/tool_loop). Python-only: set only by the loop,
    # never from model arguments; None means no exact snapshot is proven.
    published_tool_names: frozenset[str] | None = field(default=None, repr=False, compare=False)


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, JSONValue] = field(default_factory=dict)
    error: str | None = None
    meta: dict[str, JSONValue] | None = None

    @classmethod
    def success(
        cls,
        data: dict[str, JSONValue] | None = None,
        meta: dict[str, JSONValue] | None = None,
    ) -> ToolResult:
        return cls(ok=True, data=data or {}, meta=meta)

    @classmethod
    def failure(
        cls,
        error: str,
        meta: dict[str, JSONValue] | None = None,
        *,
        data: dict[str, JSONValue] | None = None,
    ) -> ToolResult:
        return cls(ok=False, data=data or {}, error=error, meta=meta)


@dataclass(frozen=True)
class LLMMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_call_id: str | None = None
    tool_calls: list[dict[str, JSONValue]] | None = None
    reasoning_content: str | None = None
    # Stateless Responses context for this native tool loop only.
    responses_items: tuple[dict[str, JSONValue], ...] = field(default=(), repr=False)

    def to_provider_dict(self) -> dict[str, JSONValue]:
        payload: dict[str, JSONValue] = {"role": self.role, "content": self.content}
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.tool_calls is not None:
            payload["tool_calls"] = self.tool_calls
        if self.reasoning_content is not None:
            payload["reasoning_content"] = self.reasoning_content
        return payload


class PlanStepStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    ERROR = "error"


@dataclass
class PlanStep:
    description: str
    status: PlanStepStatus = PlanStepStatus.PENDING
    operation: str | None = None
    tool_args: dict[str, JSONValue] = field(default_factory=dict)
    result: str | None = None


@dataclass
class TaskPlan:
    goal: str
    steps: list[PlanStep]


@dataclass(frozen=True)
class UXContractSummary:
    plan_summary: str
    execution_summary: str


@dataclass
class MemoryItem:
    id: str
    content: str
    tags: list[str]
    timestamp: str


class MemoryKind(StrEnum):
    NOTE = "note"
    USER_PREF = "user_pref"
    PROJECT_FACT = "project_fact"


@dataclass
class MemoryRecord:
    id: str
    kind: MemoryKind
    content: str
    tags: list[str]
    timestamp: str
    meta: dict[str, JSONValue] | None = None


@dataclass
class UserPreference:
    id: str
    key: str
    value: JSONValue
    timestamp: str
    source: str = "user"
    tags: list[str] = field(default_factory=list)
    meta: dict[str, JSONValue] | None = None


@dataclass
class ProjectFact:
    id: str
    project: str
    content: str
    timestamp: str
    tags: list[str] = field(default_factory=list)
    meta: dict[str, JSONValue] | None = None


class TaskComplexity(StrEnum):
    SIMPLE = "simple"
    COMPLEX = "complex"


@dataclass(frozen=True)
class VectorSearchResult:
    path: str
    snippet: str
    score: float
    meta: dict[str, JSONValue] | None = None


@dataclass(frozen=True)
class ToolCallRecord:
    timestamp: str
    tool: str
    ok: bool
    error: str | None = None
    meta: dict[str, JSONValue] | None = None
    args: dict[str, JSONValue] | None = None


@dataclass(frozen=True)
class WorkspaceDiffEntry:
    path: str
    added: int
    removed: int
    diff: str
