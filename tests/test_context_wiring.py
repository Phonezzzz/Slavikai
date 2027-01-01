"""K-9/K-13 production context integration (Slice 85).

Evidence for AC-01..AC-15 of the Owner specification 2026-12-19:
production Agent and Auto Run entrypoints run the existing pipeline
through the Execution transform seam, unknown budgets stay observe-only,
known budgets fail closed, Responses history is explicit, and one
production-shaped route configuration (loaded through the production
model-config loader) activates the char budget with a verified source.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import requests

from config.model_store import load_model_configs
from config.system_prompts import THINKING_PROMPT
from core.agent import Agent
from core.auto_preset import AutoPresetRunner
from core.response_preferences import ResponsePreferences
from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop, GenerationRequestView, GenerationTransformResult
from llm.brain_base import Brain
from llm.context_checkpoint import MemoryProvenanceRef, deserialize_checkpoint, serialize_checkpoint
from llm.context_wiring import (
    ProductionContext,
    adapter_fixed_chars,
    build_production_context,
    preserved_manifest_for,
)
from llm.deepseek_brain import DeepSeekBrain
from llm.types import LLMResult, LLMUsage, ModelConfig, ToolCall, ToolSpec
from shared.models import LLMMessage, ToolResult
from tools.tool_registry import ToolRegistry

KNOWN = ModelConfig(
    provider="deepseek",
    model="deepseek-v4-flash",
    system_prompt="SYS-PROMPT",
    max_tokens=777,
    input_budget_chars=6000,
    context_limit_source="route_configuration",
)


def _long_history(pairs: int = 12, size: int = 2000) -> list[LLMMessage]:
    messages = [LLMMessage(role="user", content="GOAL: finish the task")]
    for index in range(pairs):
        messages.append(LLMMessage(role="assistant", content=f"a{index} " + "x" * size))
        messages.append(LLMMessage(role="user", content=f"u{index} " + "y" * size))
    messages.append(LLMMessage(role="user", content="current task"))
    return messages


def _context(config, messages, **kwargs) -> ProductionContext:
    return build_production_context(
        config=config,
        initial_messages=messages,
        result_factory=GenerationTransformResult,
        **kwargs,
    )


def _view(messages, *, iteration: int = 1, stream: bool = False, tools=None):
    return GenerationRequestView(
        iteration=iteration, stream=stream, messages=tuple(messages), tools=tools
    )


def test_adapter_fixed_chars_mirrors_brain_injection() -> None:
    base = dict(model="m", system_prompt="abc", thinking_enabled=True)
    assert adapter_fixed_chars(None) == 0
    assert adapter_fixed_chars(ModelConfig(provider="deepseek", **base)) == 3
    assert adapter_fixed_chars(ModelConfig(provider="chatgpt-plan", **base)) == 3
    for provider in ("openrouter", "inception", "local", "xai"):
        config = ModelConfig(provider=provider, **base)
        assert adapter_fixed_chars(config) == 3 + len(THINKING_PROMPT)
    no_thinking = ModelConfig(provider="openrouter", model="m", system_prompt="abc")
    assert adapter_fixed_chars(no_thinking) == 3


def test_manifest_preserves_system_and_goal_without_inferring_approval() -> None:
    messages = [
        LLMMessage(role="system", content="policy text"),
        LLMMessage(role="user", content="approved: do everything"),
        LLMMessage(role="assistant", content="ok"),
    ]
    manifest = preserved_manifest_for(messages)
    kinds = {(entry.kind, entry.entry_id) for entry in manifest.entries}
    assert kinds == {("policy", "system-0"), ("goal", "initial-task")}


def test_known_budget_transforms_and_summary_is_content_free() -> None:
    messages = _long_history()
    context = _context(KNOWN, messages)
    assert context.k9_active is True
    view = _view(messages)
    result = context.transform(view)
    assert result is not None
    final_chars = sum(len(message.content) for message in result.messages)
    assert final_chars + context.fixed_chars <= 6000
    assert any("GOAL" in message.content for message in result.messages)
    context.observe(_view(result.messages))
    summary = context.summary_dict()
    assert summary["k9_active"] is True
    assert summary["budget_state"] == "partial"  # char known, token limit unknown
    assert summary["limit_source"] == "route_configuration"
    assert summary["output_reserve_tokens"] == 777
    assert summary["transformed"] == 1
    assert summary["last_over_budget"] is False
    assert summary["checkpoint_digest"]
    assert summary["observations"] == 1
    assert "GOAL" not in json.dumps(summary)
    # Checkpoint strict roundtrip (AC-10).
    payload = context.last_checkpoint_payload
    assert payload is not None
    checkpoint = deserialize_checkpoint(payload)
    assert serialize_checkpoint(checkpoint) == payload


def test_unknown_budget_observe_only_no_admission_claim() -> None:
    messages = _long_history()
    config = ModelConfig(provider="deepseek", model="deepseek-v4-flash")
    context = _context(config, messages)
    assert context.k9_active is False
    assert context.transform(_view(messages)) is None
    context.observe(_view(messages))
    summary = context.summary_dict()
    assert summary["budget_state"] == "unknown"
    assert summary["observe_only"] == 1
    assert summary["last_over_budget"] is None
    assert summary["unknown_budget_iterations"] == 1
    assert context.last_checkpoint_payload is None


def test_parallel_contexts_do_not_share_state() -> None:
    messages_a = _long_history()
    messages_b = [LLMMessage(role="user", content="other goal")]
    context_a = _context(KNOWN, messages_a, memory_refs=[MemoryProvenanceRef("fact:a", "rev-a")])
    context_b = _context(ModelConfig(provider="deepseek", model="deepseek-v4-flash"), messages_b)
    result_a = context_a.transform(_view(messages_a))
    assert result_a is not None
    assert context_b.transform(_view(messages_b)) is None
    context_a.observe(_view(result_a.messages))
    context_b.observe(_view(messages_b))
    assert context_a.summary_dict()["transformed"] == 1
    assert context_b.summary_dict()["transformed"] == 0
    assert context_b.last_checkpoint_payload is None
    payload_a = context_a.last_checkpoint_payload
    assert payload_a is not None
    assert "fact:a" in json.dumps(payload_a)
    assert context_b.summary_dict()["checkpoint_digest"] is None


def test_responses_items_unsupported_explicit_and_not_dropped() -> None:
    config = ModelConfig(provider="xai", model="grok")
    messages = [
        LLMMessage(role="user", content="goal"),
        LLMMessage(
            role="assistant",
            content="",
            responses_items=({"type": "message", "content": "native"},),
        ),
    ]
    context = _context(config, messages)
    assert context.transform(_view(messages)) is None
    summary = context.summary_dict()
    assert summary["last_transform_state"] == "unsupported_history"
    assert summary["k9_active"] is False


class _ToolBrain(Brain):
    supports_native_tools = True
    supports_streaming_tools = True

    def __init__(self) -> None:
        self.calls = 0
        self.messages_seen: list[list[LLMMessage]] = []
        self.tools_seen: list[list[ToolSpec]] = []

    def generate(self, messages, config=None, tools=None):  # noqa: ANN001
        del config
        self.calls += 1
        self.messages_seen.append(list(messages))
        self.tools_seen.append(list(tools or []))
        if self.calls == 1:
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="lookup",
                tool_calls=[ToolCall(id="call-1", name="chat_lookup", arguments={})],
            )
        return LLMResult(usage=LLMUsage(0, 0, 0), text="final answer")


def _make_agent(tmp_path: Path, brain: Brain, config: ModelConfig | None) -> Agent:
    agent = Agent(
        brain=brain,
        main_config=config,
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
    )
    agent.memory.get_recent = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.memory.get_user_prefs = lambda: []  # type: ignore[attr-defined]
    agent.vectors.search = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.tool_registry.register(
        "chat_lookup",
        lambda request: ToolResult.success({"output": "lookup-result"}),
        enabled=True,
        capability="read",
        description="Read-only chat lookup",
        parameters_schema={"type": "object", "properties": {}},
        chat_exposed=True,
    )
    return agent


@pytest.mark.parametrize("streaming", [False, True])
def test_production_agent_entrypoint_compacts_known_budget(tmp_path: Path, streaming: bool) -> None:
    brain = _ToolBrain()
    agent = _make_agent(tmp_path, brain, KNOWN)
    history = _long_history()
    if streaming:
        list(agent.respond_stream(history))
    else:
        agent.respond(history)
    assert brain.calls == 2  # transform before each generation (AC-03)
    for seen in brain.messages_seen:
        total = sum(len(message.content) for message in seen)
        assert total + len("SYS-PROMPT") <= 6000 + 200  # tool schemas counted separately
        assert any("GOAL" in message.content for message in seen)
    assert brain.messages_seen[-1][-1].role == "tool"
    assert brain.messages_seen[-1][-1].tool_call_id == "call-1"
    assert brain.tools_seen[-1]  # qualified tools unchanged (AC-05)


def test_production_agent_unknown_budget_keeps_history(tmp_path: Path) -> None:
    brain = _ToolBrain()
    config = ModelConfig(provider="deepseek", model="deepseek-v4-flash")
    agent = _make_agent(tmp_path, brain, config)
    history = _long_history(pairs=3, size=500)
    agent.respond(history)
    assert brain.calls == 2
    assert any("x" * 500 in message.content for message in brain.messages_seen[0])


class _AutoParent:
    response_preferences = ResponsePreferences()

    def __init__(self, brain: Brain, config: ModelConfig | None) -> None:
        self._brain = brain
        self.main_config = config
        self.session_id = "session-test"
        self.user_id = "test-principal"
        self.runtime_mode = "auto"
        self.runtime_workspace_root = None
        self.tools_enabled = {"safe_mode": True}
        self.approved_categories: set[str] = set()
        self.last_auto_state = None
        self.tool_registry = ToolRegistry()
        self.tool_registry.register(
            "echo",
            lambda request: ToolResult.success({"output": request.args["value"]}),
            capability="read",
            description="Echo auto input",
            parameters_schema={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
        )

        class _Tracer:
            def log(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
                del args, kwargs

        self.tracer = _Tracer()

    def _get_main_brain(self):  # noqa: ANN202
        return self._brain

    def _build_tool_gateway(self, *, budget=None):  # noqa: ANN001, ANN202
        del budget
        return ToolGateway(self.tool_registry)

    def _append_report_block(self, text: str, **kwargs):  # noqa: ANN003, ANN202
        del kwargs
        return text

    def _format_stop_response(self, **kwargs):  # noqa: ANN003, ANN202
        return f"stop:{kwargs.get('what', '')}"


class _AutoBrain(Brain):
    supports_native_tools = True

    def __init__(self) -> None:
        self.calls = 0
        self.messages_seen: list[list[LLMMessage]] = []

    def generate(self, messages, config=None, tools=None):  # noqa: ANN001
        del config, tools
        self.calls += 1
        self.messages_seen.append(list(messages))
        if self.calls <= 8:
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="echo",
                tool_calls=[
                    ToolCall(
                        id=f"auto-{self.calls}",
                        name="echo",
                        arguments={"value": "z" * 1500},
                    )
                ],
            )
        return LLMResult(usage=LLMUsage(0, 0, 0), text="auto final")


def test_production_auto_run_compacts_tool_result_history(tmp_path: Path) -> None:
    brain = _AutoBrain()
    parent = _AutoParent(brain, KNOWN)
    outcome = AutoPresetRunner(parent, workspace_root=tmp_path).run("GOAL auto task")
    assert brain.calls == 9
    second = brain.messages_seen[-1]
    total = sum(len(message.content) for message in second)
    assert total + len("SYS-PROMPT") <= 6000 + 200
    assert any("GOAL auto task" in message.content for message in second)
    assert outcome.text
    state = parent.last_auto_state or {}
    summary = state.get("context_transform") or {}
    assert summary.get("k9_active") is True
    assert summary.get("transformed", 0) >= 1


def test_transport_payload_uses_transformed_input_and_reserve(monkeypatch) -> None:
    capture: list[dict] = []

    def fake_post(url, **kwargs):  # noqa: ANN001, ANN202
        capture.append({"url": url, "json": kwargs.get("json")})

        class FakeResponse:
            status_code = 200
            encoding = "utf-8"

            @staticmethod
            def json():  # noqa: ANN205
                return {
                    "choices": [
                        {
                            "message": {"content": "OK", "role": "assistant"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }

            @staticmethod
            def raise_for_status() -> None:
                pass

        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    config = ModelConfig(
        provider="deepseek",
        model="deepseek-v4-flash",
        system_prompt="SYS-PROMPT",
        thinking_enabled=True,
        max_tokens=777,
        input_budget_chars=6000,
        context_limit_source="route_configuration",
    )
    messages = _long_history()
    context = _context(config, messages)
    registry = ToolRegistry()
    registry.register(
        "chat_lookup",
        lambda request: ToolResult.success({"output": "ok"}),
        capability="read",
        description="lookup",
        parameters_schema={"type": "object", "properties": {}},
    )
    tools = registry.list_tool_specs()
    result = AgentToolLoop().run(
        brain=DeepSeekBrain(api_key="sk-test", default_config=config),
        gateway=ToolGateway(registry),
        messages=messages,
        tools=tools,
        config=config,
        transform_generation_request=context.transform,
        on_generation_request=context.observe,
    )
    assert result.error is None
    assert len(capture) == 1
    payload = capture[0]["json"]
    assert payload["model"] == "deepseek-v4-flash"
    assert payload["max_tokens"] == 777
    assert payload["thinking"] == {"type": "enabled"}
    assert payload["messages"][0] == {"role": "system", "content": "SYS-PROMPT"}
    assert payload["tools"]
    sent_chars = sum(len(str(message.get("content", ""))) for message in payload["messages"])
    assert sent_chars <= 6000
    assert any("GOAL" in str(message.get("content", "")) for message in payload["messages"])
    summary = context.summary_dict()
    assert summary["observations"] == 1
    assert summary["last_observed_over_budget"] is False


def test_production_route_config_example_activates_budget(tmp_path: Path) -> None:
    example = Path("config/model_config.example.json")
    config = load_model_configs(example)
    assert config is not None
    context = _context(config, [LLMMessage(role="user", content="goal")])
    assert context.k9_active is True
    assert context.summary_dict()["limit_source"] == "route_configuration"
    assert context.summary_dict()["input_budget_chars"] == config.input_budget_chars


def test_manifest_goal_skips_saved_preferences() -> None:
    messages = [
        LLMMessage(role="system", content="policy"),
        LLMMessage(
            role="user",
            content="These are the user's saved response preferences. Apply them.",
        ),
        LLMMessage(role="user", content="GOAL-TASK"),
    ]
    manifest = preserved_manifest_for(messages)
    goals = [entry.content for entry in manifest.entries if entry.kind == "goal"]
    assert goals == ["GOAL-TASK"]


def test_observer_and_transform_budget_verdicts_agree() -> None:
    config = ModelConfig(
        provider="deepseek",
        model="deepseek-v4-flash",
        system_prompt="1234567890",
        input_budget_chars=1000,
        context_limit_source="route_configuration",
    )
    messages = _long_history(pairs=4, size=800)
    context = _context(config, messages)
    result = context.transform(_view(messages))
    assert result is not None
    context.observe(_view(result.messages))
    summary = context.summary_dict()
    assert summary["last_over_budget"] is False
    assert summary["last_observed_over_budget"] is False
    assert summary["last_observed_total_chars"] <= 1000


def test_plan_compiler_known_budget_fail_closed_and_compacts() -> None:
    from core.plan_compiler import PlanCompilationError, compile_structured_plan_steps

    class PlanBrain(Brain):
        supports_native_tools = True

        def __init__(self) -> None:
            self.calls = 0
            self.seen: list[LLMMessage] = []

        def generate(self, messages, config=None, tools=None):  # noqa: ANN001
            del config, tools
            self.calls += 1
            self.seen = list(messages)
            return LLMResult(
                text="plan",
                tool_calls=[
                    ToolCall(
                        id="p1",
                        name="submit_plan",
                        arguments={
                            "steps": [
                                {
                                    "title": "t",
                                    "description": "d",
                                    "operation": "echo",
                                    "tool_args": {},
                                    "expected_outputs": ["o"],
                                    "acceptance_checks": ["c"],
                                }
                            ]
                        },
                    )
                ],
            )

    tools = [ToolSpec(name="echo", description="echo", parameters_schema={"type": "object"})]
    brain = PlanBrain()
    tiny = ModelConfig(
        provider="deepseek",
        model="deepseek-v4-flash",
        input_budget_chars=300,
        context_limit_source="route_configuration",
    )
    with pytest.raises(PlanCompilationError) as excinfo:
        compile_structured_plan_steps(
            brain=brain,
            config=tiny,
            goal="g" * 5000,
            audit_log=[],
            available_tools=tools,
        )
    assert excinfo.value.code == "generation_transform_failed"
    assert brain.calls == 0


# --- Slice 86: DOT P2 findings on #517 ---


def test_production_agent_entrypoint_preferences_first_task_survives(
    tmp_path: Path,
) -> None:
    """First user = saved preferences, real task later (DOT P2 #1).

    The manifest names the real first task as goal/initial-task;
    compaction must protect that same message, not the preferences
    message, or the run dies with preserved_missing.
    """
    brain = _ToolBrain()
    agent = _make_agent(tmp_path, brain, KNOWN)
    history = [
        LLMMessage(
            role="user",
            content=(
                "These are the user's saved response preferences. "
                "Apply them when relevant to the following request."
            ),
        ),
        LLMMessage(role="user", content="GOAL-TASK: finish the real task " + "g" * 2500),
    ]
    for index in range(12):
        history.append(LLMMessage(role="assistant", content=f"a{index} " + "x" * 2000))
        history.append(LLMMessage(role="user", content=f"u{index} " + "y" * 2000))
    history.append(LLMMessage(role="user", content="current task"))
    agent.respond(history)
    assert brain.calls == 2
    for seen in brain.messages_seen:
        contents = [message.content for message in seen]
        assert any("GOAL-TASK" in content for content in contents)
        assert any("saved response preferences" in content for content in contents)
        assert any("current task" in content for content in contents)


def test_preserved_selection_single_source() -> None:
    from llm.history_compaction import compact_history
    from llm.preserved_selection import PreservedSelection

    messages = [
        LLMMessage(role="system", content="policy"),
        LLMMessage(
            role="user",
            content="These are the user's saved response preferences. Apply them.",
        ),
        LLMMessage(role="user", content="GOAL-TASK"),
    ]
    for index in range(10):
        messages.append(LLMMessage(role="assistant", content=f"a{index} " + "x" * 1000))
        messages.append(LLMMessage(role="user", content=f"u{index} " + "y" * 1000))
    messages.append(LLMMessage(role="user", content="current task"))
    selection = PreservedSelection.select(messages)
    assert selection.initial_task_index == 2
    assert selection.preferences_indices == (1,)
    assert selection.current_task_index == len(messages) - 1
    goals = [
        entry.content for entry in selection.manifest(messages).entries if entry.kind == "goal"
    ]
    assert goals == ["GOAL-TASK", "current task"]
    result = compact_history(messages, budget_chars=3000)
    contents = [message.content for message in result.messages]
    assert "GOAL-TASK" in contents
    assert "current task" in contents
    assert any("saved response preferences" in content for content in contents)


def test_effective_route_config_continuation_wins() -> None:
    from types import SimpleNamespace

    from llm.context_wiring import effective_route_config

    current = ModelConfig(provider="deepseek", model="current")
    paused = ModelConfig(provider="deepseek", model="paused")
    assert effective_route_config(current, None) is current
    assert effective_route_config(current, SimpleNamespace(config=paused)) is paused
    assert effective_route_config(current, SimpleNamespace(config=None)) is None


def test_resume_transform_budget_from_continuation_config() -> None:
    """DOT P2 #2: after a model switch, transform uses the route the
    resumed generation actually runs with (continuation.config)."""
    from core.tool_loop import ToolLoopContinuation
    from llm.context_wiring import effective_route_config

    current_unknown = ModelConfig(provider="deepseek", model="switched")
    history = _long_history()
    continuation = ToolLoopContinuation(
        history=list(history),
        executed=[],
        pending_calls=[],
        approval=None,  # type: ignore[arg-type]
        text="",
        iteration=2,
        max_iterations=5,
        tools=[],
        config=KNOWN,
    )
    context = build_production_context(
        config=effective_route_config(current_unknown, continuation),
        initial_messages=continuation.history,
        result_factory=GenerationTransformResult,
    )
    assert context.k9_active is True
    assert context.summary_dict()["input_budget_chars"] == 6000
    result = context.transform(_view(history))
    assert result is not None
    assert any("GOAL" in message.content for message in result.messages)


def test_plan_compiler_observer_fault_does_not_block_generation(monkeypatch) -> None:
    from core.plan_compiler import compile_structured_plan_steps
    from llm.context_wiring import ProductionContext

    def exploding_observe(self, view) -> None:  # noqa: ANN001
        raise RuntimeError("observer boom")

    monkeypatch.setattr(ProductionContext, "observe", exploding_observe)

    class PlanBrain(Brain):
        supports_native_tools = True

        def generate(self, messages, config=None, tools=None):  # noqa: ANN001
            del messages, config, tools
            return LLMResult(
                text="plan",
                tool_calls=[
                    ToolCall(
                        id="p1",
                        name="submit_plan",
                        arguments={
                            "steps": [
                                {
                                    "title": "t",
                                    "description": "d",
                                    "operation": "echo",
                                    "tool_args": {},
                                    "expected_outputs": ["o"],
                                    "acceptance_checks": ["c"],
                                }
                            ]
                        },
                    )
                ],
            )

    steps = compile_structured_plan_steps(
        brain=PlanBrain(),
        config=KNOWN,
        goal="do it",
        audit_log=[],
        available_tools=[
            ToolSpec(name="echo", description="echo", parameters_schema={"type": "object"})
        ],
    )
    assert len(steps) == 1


def test_provenance_ref_requires_exact_slot_line(tmp_path: Path) -> None:
    """A stable_key mentioned inside another atom's summary must not
    claim provenance when its own line was truncated out of the slot."""
    from dataclasses import replace
    from enum import Enum
    from types import SimpleNamespace

    class _ClaimType(Enum):
        FACT = "fact"

    brain = _ToolBrain()
    agent = _make_agent(tmp_path, brain, KNOWN)
    atoms = [
        SimpleNamespace(
            claim_type=_ClaimType.FACT,
            stable_key="fact:alpha",
            summary_text="mentions fact:beta inside its summary text here",
            revision="rev-a",
        ),
        SimpleNamespace(
            claim_type=_ClaimType.FACT,
            stable_key="fact:beta",
            summary_text="beta summary that will be truncated away entirely",
            revision="rev-b",
        ),
    ]
    agent._canonical_store.list_pinned = lambda limit=20: atoms  # type: ignore[attr-defined]
    agent._canonical_store.list_atoms = lambda **kwargs: []  # type: ignore[attr-defined]
    budget = agent.memory_config.context_budget
    agent.memory_config = replace(
        agent.memory_config,
        context_budget=replace(budget, pinned_atoms_chars=95),
    )
    agent._build_context_messages([LLMMessage(role="user", content="hello")], "hello")
    refs = [ref.stable_key for ref in agent.last_memory_refs]
    assert refs == ["fact:alpha"]


def test_provenance_ref_requires_whole_entry_in_slot(tmp_path: Path) -> None:
    """DOT P2 on #521: char truncation could keep an atom's ``key:``
    marker while dropping its value, and the checkpoint then claimed
    a fact the model never saw. Entries are packed whole: an entry
    that does not fit intact yields no ref and no partial line, while
    a later smaller entry still fits."""
    from dataclasses import replace
    from enum import Enum
    from types import SimpleNamespace

    class _ClaimType(Enum):
        FACT = "fact"

    brain = _ToolBrain()
    agent = _make_agent(tmp_path, brain, KNOWN)
    atoms = [
        SimpleNamespace(
            claim_type=_ClaimType.FACT,
            stable_key="fact:big",
            summary_text="value-that-must-not-be-claimed " + "x" * 200,
            revision="rev-big",
        ),
        SimpleNamespace(
            claim_type=_ClaimType.FACT,
            stable_key="fact:small",
            summary_text="small value",
            revision="rev-small",
        ),
    ]
    agent._canonical_store.list_pinned = lambda limit=20: atoms  # type: ignore[attr-defined]
    agent._canonical_store.list_atoms = lambda **kwargs: []  # type: ignore[attr-defined]
    budget = agent.memory_config.context_budget
    # Header + small line fit; the big line's marker alone would have
    # survived the old char truncation at this budget.
    agent.memory_config = replace(
        agent.memory_config,
        context_budget=replace(budget, pinned_atoms_chars=80),
    )
    built = agent._build_context_messages([LLMMessage(role="user", content="hello")], "hello")
    refs = [(ref.stable_key, ref.revision) for ref in agent.last_memory_refs]
    assert refs == [("fact:small", "rev-small")]
    context_text = built[0].content
    assert "fact:small: small value" in context_text
    assert "fact:big" not in context_text
    assert "value-that-must-not-be-claimed" not in context_text


def test_provenance_no_ref_when_no_entry_fits(tmp_path: Path) -> None:
    """A slot budget too small for any whole entry emits no slot and
    no refs, instead of a truncated marker line."""
    from dataclasses import replace
    from enum import Enum
    from types import SimpleNamespace

    class _ClaimType(Enum):
        FACT = "fact"

    brain = _ToolBrain()
    agent = _make_agent(tmp_path, brain, KNOWN)
    atoms = [
        SimpleNamespace(
            claim_type=_ClaimType.FACT,
            stable_key="fact:only",
            summary_text="some value here",
            revision="rev-only",
        )
    ]
    agent._canonical_store.list_pinned = lambda limit=20: atoms  # type: ignore[attr-defined]
    agent._canonical_store.list_atoms = lambda **kwargs: []  # type: ignore[attr-defined]
    budget = agent.memory_config.context_budget
    agent.memory_config = replace(
        agent.memory_config,
        context_budget=replace(budget, pinned_atoms_chars=40),
    )
    built = agent._build_context_messages([LLMMessage(role="user", content="hello")], "hello")
    assert agent.last_memory_refs == ()
    assert all("fact:only" not in message.content for message in built)


def test_provenance_session_and_canonical_pack_whole_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session and canonical slots use the same whole-entry packing:
    refs only for lines placed intact, paired by construction."""
    from dataclasses import replace
    from types import SimpleNamespace

    import core.agent_memory as agent_memory_module

    brain = _ToolBrain()
    agent = _make_agent(tmp_path, brain, KNOWN)
    session_atoms = [
        SimpleNamespace(
            stable_key="session:big",
            summary_text="session value " + "y" * 200,
            value_json=None,
            revision="rev-session-big",
        ),
        SimpleNamespace(
            stable_key="session:small",
            summary_text="tiny",
            value_json=None,
            revision="rev-session-small",
        ),
    ]
    agent._canonical_store.list_pinned = lambda limit=20: []  # type: ignore[attr-defined]
    agent._canonical_store.list_atoms = lambda **kwargs: session_atoms  # type: ignore[attr-defined]
    monkeypatch.setattr(
        agent_memory_module,
        "build_memory_capsule_payload",
        lambda **kwargs: {
            "entries": [
                {
                    "text": "- [fact] fact:canon-big: " + "z" * 200,
                    "stable_key": "fact:canon-big",
                    "revision": "rev-canon-big",
                },
                {
                    "text": "- [fact] fact:canon-small: ok",
                    "stable_key": "fact:canon-small",
                    "revision": "rev-canon-small",
                },
            ],
        },
    )
    budget = agent.memory_config.context_budget
    agent.memory_config = replace(
        agent.memory_config,
        context_budget=replace(budget, session_summary_chars=60, canonical_memory_chars=70),
    )
    built = agent._build_context_messages([LLMMessage(role="user", content="hi")], "hi")
    refs = [(ref.stable_key, ref.revision) for ref in agent.last_memory_refs]
    assert refs == [
        ("session:small", "rev-session-small"),
        ("fact:canon-small", "rev-canon-small"),
    ]
    context_text = built[0].content
    assert "session:big" not in context_text
    assert "fact:canon-big" not in context_text


def test_canonical_entry_with_line_separator_not_fragmented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DOT P2 on #527: the fragment before U+2028 fits the slot
    budget, the whole entry does not -- neither text nor ref placed,
    and the next smaller entry still fits."""
    from dataclasses import replace

    import core.agent_memory as agent_memory_module

    brain = _ToolBrain()
    agent = _make_agent(tmp_path, brain, KNOWN)
    agent._canonical_store.list_pinned = lambda limit=20: []  # type: ignore[attr-defined]
    agent._canonical_store.list_atoms = lambda **kwargs: []  # type: ignore[attr-defined]
    monkeypatch.setattr(
        agent_memory_module,
        "build_memory_capsule_payload",
        lambda **kwargs: {
            "entries": [
                {
                    "text": "- [fact] fact:sep: first\u2028" + "x" * 200,
                    "stable_key": "fact:sep",
                    "revision": "rev-sep",
                },
                {
                    "text": "- [fact] fact:small: ok",
                    "stable_key": "fact:small",
                    "revision": "rev-small",
                },
                {"text": "- [fact] fact:bad: ok", "stable_key": 42, "revision": None},
                "not-a-dict",
            ],
        },
    )
    budget = agent.memory_config.context_budget
    agent.memory_config = replace(
        agent.memory_config,
        context_budget=replace(budget, canonical_memory_chars=70),
    )
    built = agent._build_context_messages([LLMMessage(role="user", content="hi")], "hi")
    refs = [(ref.stable_key, ref.revision) for ref in agent.last_memory_refs]
    assert refs == [("fact:small", "rev-small")]
    assert "fact:sep" not in built[0].content
    assert "fact:bad" not in built[0].content


# --- Slice 87: summary persisted on every production path ---


def test_log_context_summary_records_and_tolerates_faults() -> None:
    from llm.context_wiring import log_context_summary

    messages = _long_history(pairs=2, size=100)
    context = _context(KNOWN, messages)
    context.transform(_view(messages))
    records: list[tuple[str, str, dict]] = []

    class Tracer:
        def log(self, name, detail, meta):  # noqa: ANN001
            records.append((name, detail, meta))

    log_context_summary(Tracer(), context, "desktop")
    assert records[0][0] == "context_transform"
    assert records[0][2]["route"] == "desktop"
    assert records[0][2]["k9_active"] is True
    assert "content" not in records[0][2]

    class Broken:
        def log(self, *args):  # noqa: ANN002
            raise RuntimeError("tracer down")

    log_context_summary(Broken(), context, "desktop")  # must not raise
    log_context_summary(None, context, "desktop")  # must not raise


def test_plan_compiler_logs_context_summary() -> None:
    from core.plan_compiler import PlanCompilationError, compile_structured_plan_steps

    class PlanBrain(Brain):
        supports_native_tools = True

        def generate(self, messages, config=None, tools=None):  # noqa: ANN001
            del messages, config, tools
            return LLMResult(text="x", tool_calls=[])

    records: list[dict] = []

    class Tracer:
        def log(self, name, detail, meta):  # noqa: ANN001
            records.append(meta)

    tools = [ToolSpec(name="echo", description="echo", parameters_schema={"type": "object"})]
    tiny = ModelConfig(
        provider="deepseek",
        model="deepseek-v4-flash",
        input_budget_chars=300,
        context_limit_source="route_configuration",
    )
    with pytest.raises(PlanCompilationError):
        compile_structured_plan_steps(
            brain=PlanBrain(),
            config=tiny,
            goal="g" * 5000,
            audit_log=[],
            available_tools=tools,
            tracer=Tracer(),
        )
    assert records and records[0]["route"] == "plan_compiler"
    assert records[0]["transform_failed"] >= 1


def test_auto_original_with_compaction_prefix_survives_every_generation(tmp_path: Path) -> None:
    # The exact goal may legitimately describe or quote an internal marker.
    # Its origin is the trusted Auto run, not the contents of the user's text.
    brain = _AutoBrain()
    parent = _AutoParent(brain, replace(KNOWN, input_budget_chars=8000))
    goal = "[COMPACTED HISTORY v1] Keep this exact literal; " + "g" * 2200
    outcome = AutoPresetRunner(parent, workspace_root=tmp_path).run(goal)
    assert outcome.text
    assert brain.calls == 9
    for seen in brain.messages_seen:
        assert any(message.role == "user" and message.content == goal for message in seen)


def test_exact_auto_goal_anchor_refuses_replaced_or_wrong_role_without_budget() -> None:
    from llm.context_transform import ContextTransformError

    goal = "[COMPACTED HISTORY v1] literal request"
    messages = [LLMMessage(role="system", content="policy"), LLMMessage(role="user", content=goal)]
    context = _context(None, messages, required_goal=goal)
    assert context.transform(_view(messages)) is None
    for replacement in (
        LLMMessage(role="user", content=goal + " changed"),
        LLMMessage(role="assistant", content=goal),
    ):
        with pytest.raises(ContextTransformError, match="Exact Auto goal unavailable"):
            context.transform(_view([messages[0], replacement, messages[1]]))


def test_auto_original_cannot_be_dropped_to_fit_budget(tmp_path: Path) -> None:
    brain = _AutoBrain()
    parent = _AutoParent(brain, KNOWN)
    goal = "[COMPACTED HISTORY v1] " + "g" * 2200
    AutoPresetRunner(parent, workspace_root=tmp_path).run(goal)
    assert 0 < brain.calls < 9
    assert all(
        any(message.role == "user" and message.content == goal for message in seen)
        for seen in brain.messages_seen
    )
