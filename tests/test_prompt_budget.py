"""Фикстурные тесты измерения полного бюджета prompt (Slice 1, E07-T01).

Тестируется ``llm/prompt_budget.py`` против РЕАЛЬНЫХ структур репозитория:
``LLMMessage`` (``shared/models.py``), ``ToolSpec`` (``llm/types.py``),
``ContextBudgetConfig`` (``config/memory_config.py``),
``DEFAULT_ASSISTANT_PROMPT`` (``config/system_prompts.py``).
Никаких выдуманных структур.

Что проверяется:
1. Все пять компонентов считаются целиком (включая служебные маркеры
   слотов ``[[SLOT:name]]`` / ``[[/SLOT]]`` и разделители ``"\\n\\n"`` —
   это реальные символы, уходящие провайдеру).
2. Превышение даёт ЯВНЫЙ сигнал (``over_budget=True``, ``over_by_chars``,
   отрицательный остаток) и НЕ бросает исключение.
3. Сумма на реальном пути сборки: история, собранная так же, как её
   собирает ``core/agent_memory.py::_build_context_messages`` +
   системный prompt, раскладывается обратно на компоненты без потерь.
4. Проба в точке сборки chat-пути (``core/agent_routing.py``): событие
   ``prompt_budget_probe`` пишется в tracer, список сообщений и ответ
   не меняются, сбой пробы не ломает ответ.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from config.memory_config import ContextBudgetConfig
from config.system_prompts import DEFAULT_ASSISTANT_PROMPT
from core.agent import Agent
from core.agent_response import ResponseProduced
from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop
from llm.brain_base import Brain
from llm.deepseek_brain import DeepSeekBrain
from llm.local_http_brain import LocalHttpBrain
from llm.prompt_budget import (
    PromptBudgetComponents,
    PromptBudgetSample,
    measure_prompt_budget,
    measure_provider_payload,
    measure_request_budget,
    message_chars,
    probe_request_chars,
    split_history_chars,
    tool_schemas_chars,
)
from llm.stream_model import Done, ToolCallCompleted
from llm.types import LLMResult, ModelConfig, ToolCall, ToolSpec
from shared.models import LLMMessage, ToolResult
from tools.tool_registry import ToolRegistry


# --- Фикстуры: реальный путь сборки контекста ---------------------------
# Формат слота — дословно из core/agent_memory.py::_build_context_messages:
#   slot = f"[[SLOT:{name}]]\\n{text}\\n[[/SLOT]]"
#   context_msg = "\\n\\n".join(filled_slots)
def build_slot(name: str, text: str) -> str:
    return f"[[SLOT:{name}]]\n{text}\n[[/SLOT]]"


@pytest.fixture()
def realistic_history() -> list[LLMMessage]:
    """История как на входе tool_loop: system prompt + слоты + диалог.

    Слоты: pinned_atoms и session_summary в пределах реальных лимитов
    ContextBudgetConfig (1200 и 1500 chars); legacy_notes — 600.
    """
    budget = ContextBudgetConfig()
    pinned = build_slot("pinned_atoms", "Закрепленная память:\n- [fact] k: v" * 10)
    assert len(pinned) <= budget.pinned_atoms_chars
    session = build_slot("session_summary", "Резюме прошлых сессий:\n- session: x" * 10)
    assert len(session) <= budget.session_summary_chars
    notes = build_slot("legacy_notes", "Недавняя память:\n- note" * 10)
    assert len(notes) <= budget.legacy_notes_chars
    context_msg = "\n\n".join([pinned, session, notes])
    return [
        LLMMessage(role="system", content=DEFAULT_ASSISTANT_PROMPT),
        LLMMessage(role="system", content=context_msg),
        LLMMessage(role="user", content="Сделай X"),
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "workspace_run",
                        "arguments": json.dumps({"cmd": "ls"}, ensure_ascii=False),
                    },
                }
            ],
        ),
        LLMMessage(role="tool", content='{"ok": true}', tool_call_id="call-1"),
        LLMMessage(role="user", content="Продолжай"),
    ]


@pytest.fixture()
def realistic_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="workspace_run",
            description="Run a command",
            parameters_schema={
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
            },
        ),
        ToolSpec(name="memory_save", description="Save memory"),
    ]


# --- 1. Все пять компонентов считаются целиком --------------------------
def test_all_five_components_summed_fully() -> None:
    components = PromptBudgetComponents(
        system_chars=100,
        memory_slots_chars=200,
        history_chars=300,
        tool_schemas_chars=400,
        output_reserve_chars=500,
    )
    report = measure_prompt_budget(components, budget_chars=10_000)
    assert report.total_chars == 1500
    assert report.remaining_chars == 8500
    assert report.over_budget is False
    assert report.over_by_chars == 0
    assert report.unit == "chars"  # chars, не токены — явно в отчёте
    assert report.breakdown() == {
        "system_chars": 100,
        "memory_slots_chars": 200,
        "history_chars": 300,
        "tool_schemas_chars": 400,
        "output_reserve_chars": 500,
        "total_chars": 1500,
        "budget_chars": 10_000,
    }


def test_empty_components_total_zero() -> None:
    report = measure_prompt_budget(PromptBudgetComponents(), budget_chars=100)
    assert report.total_chars == 0
    assert report.remaining_chars == 100
    assert report.over_budget is False


# --- 2. Превышение — явный сигнал, не исключение -------------------------
def test_over_budget_is_explicit_signal_not_exception() -> None:
    components = PromptBudgetComponents(
        system_chars=5000,
        memory_slots_chars=12000,
        history_chars=3000,
        tool_schemas_chars=2000,
        output_reserve_chars=1000,
    )
    # 23000 > 12000: must NOT raise — это штатный исход.
    report = measure_prompt_budget(components, budget_chars=12_000)
    assert report.total_chars == 23_000
    assert report.over_budget is True
    assert report.over_by_chars == 11_000
    assert report.remaining_chars == -11_000
    assert report.unit == "chars"


def test_exactly_at_budget_is_not_over() -> None:
    report = measure_prompt_budget(PromptBudgetComponents(system_chars=12000), budget_chars=12_000)
    assert report.over_budget is False
    assert report.remaining_chars == 0
    assert report.over_by_chars == 0


def test_one_char_over_is_over() -> None:
    report = measure_prompt_budget(PromptBudgetComponents(system_chars=12_001), budget_chars=12_000)
    assert report.over_budget is True
    assert report.over_by_chars == 1


# --- Валидация входа: здесь исключение уместно ---------------------------
@pytest.mark.parametrize(
    "bad",
    [
        PromptBudgetComponents(system_chars=-1),
        PromptBudgetComponents(tool_schemas_chars=-5),
        PromptBudgetComponents(output_reserve_chars=-100),
    ],
)
def test_negative_component_raises(bad: PromptBudgetComponents) -> None:
    with pytest.raises(ValueError):
        measure_prompt_budget(bad, budget_chars=1000)


@pytest.mark.parametrize("bad_budget", [0, -1])
def test_non_positive_budget_raises(bad_budget: int) -> None:
    with pytest.raises(ValueError):
        measure_prompt_budget(PromptBudgetComponents(), budget_chars=bad_budget)


# --- 3. Сумма на реальном пути сборки ------------------------------------
def test_split_history_roundtrip_on_realistic_messages(
    realistic_history: list[LLMMessage],
) -> None:
    """Разложение history обратно на компоненты — без потерь.

    system = DEFAULT_ASSISTANT_PROMPT; memory_slots = сообщение слотов
    ЦЕЛИКОМ (включая [[SLOT:]]-маркеры и "\\n\\n"-разделители — это
    реальные символы prompt); history = остальное, включая JSON
    tool_calls ассистента.
    """
    components = split_history_chars(realistic_history)
    system_msg, slots_msg, *rest = realistic_history
    assert components.system_chars == len(system_msg.content)
    assert components.memory_slots_chars == len(slots_msg.content)
    # Маркеры и разделители — внутри memory_slots_chars, а не потеряны.
    assert "[[SLOT:pinned_atoms]]" in slots_msg.content
    assert "[[/SLOT]]" in slots_msg.content
    assert "\n\n" in slots_msg.content  # разделитель между слотами тоже считается
    expected_history = sum(message_chars(m) for m in rest)
    assert components.history_chars == expected_history
    # Полная сумма = сумма всех сообщений.
    assert components.total_chars() == sum(message_chars(m) for m in realistic_history)


def test_message_chars_counts_tool_calls_json() -> None:
    msg = LLMMessage(
        role="assistant",
        content="",
        tool_calls=[{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    )
    assert message_chars(msg) == len(json.dumps(msg.tool_calls, ensure_ascii=False))


def test_non_str_content_raises_value_error() -> None:
    """Невалидный вход — исключение, а не молчаливый подсчёт 0.

    В репозитории пути с content=None нет (LLMMessage.content: str,
    HTTP-валидатор отклоняет не-str, _assistant_message принимает
    text: str), но защита явная: будущий вызов из tool loop получит
    понятный ValueError вместо TypeError/AttributeError, а проба в
    routing его гасит и не ломает ответ (см. тест ниже про сбой пробы).
    """
    bad = LLMMessage(role="assistant", content=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        message_chars(bad)
    with pytest.raises(ValueError):
        split_history_chars([bad])


def test_tool_schemas_measured_from_serialized_provider_dicts(
    realistic_tools: list[ToolSpec],
) -> None:
    """Схемы измеряются как JSON, который уйдёт провайдеру, а не как
    len(description) или другая аппроксимация."""
    expected = sum(
        len(
            json.dumps(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema or {"type": "object", "properties": {}},
                    },
                },
                ensure_ascii=False,
            )
        )
        for t in realistic_tools
    )
    assert tool_schemas_chars(realistic_tools) == expected
    assert tool_schemas_chars(realistic_tools) > sum(len(t.description) for t in realistic_tools)
    assert tool_schemas_chars(None) == 0
    assert tool_schemas_chars([]) == 0


def test_measure_request_budget_end_to_end(
    realistic_history: list[LLMMessage], realistic_tools: list[ToolSpec]
) -> None:
    """Полный путь: history + tools + reserve -> отчёт с разбивкой."""
    report = measure_request_budget(
        realistic_history,
        realistic_tools,
        budget_chars=12_000,
        output_reserve_chars=2000,
    )
    parts = split_history_chars(realistic_history)
    expected_total = (
        parts.system_chars
        + parts.memory_slots_chars
        + parts.history_chars
        + tool_schemas_chars(realistic_tools)
        + 2000
    )
    assert report.total_chars == expected_total
    assert report.budget_chars == 12_000
    assert report.unit == "chars"
    assert report.over_budget == (expected_total > 12_000)
    assert report.remaining_chars == 12_000 - expected_total


def test_measure_request_budget_over_signals_explicitly(
    realistic_history: list[LLMMessage], realistic_tools: list[ToolSpec]
) -> None:
    report = measure_request_budget(
        realistic_history,
        realistic_tools,
        budget_chars=100,  # заведомо мало
        output_reserve_chars=2000,
    )
    assert report.over_budget is True
    assert report.over_by_chars == report.total_chars - 100
    assert report.remaining_chars < 0


def test_probe_request_chars_adds_model_system_prompt(
    realistic_history: list[LLMMessage], realistic_tools: list[ToolSpec]
) -> None:
    """System prompt модели (его нет в списке сообщений) добавляется
    вызывающей стороной явно, а не теряется."""
    base = probe_request_chars(realistic_history, realistic_tools)
    with_system = probe_request_chars(
        realistic_history,
        realistic_tools,
        system_prompt_chars=len(DEFAULT_ASSISTANT_PROMPT),
    )
    assert with_system.system_chars == base.system_chars + len(DEFAULT_ASSISTANT_PROMPT)
    assert with_system.total_chars() == base.total_chars() + len(DEFAULT_ASSISTANT_PROMPT)
    assert with_system.output_reserve_chars == 0  # резерв не выводится из max_tokens
    with pytest.raises(ValueError):
        probe_request_chars(realistic_history, realistic_tools, system_prompt_chars=-1)


# --- Инвариант реального конфига: сумма лимитов слотов -------------------
def test_slot_caps_sum_below_memory_total() -> None:
    """Документирующий инвариант ContextBudgetConfig по умолчанию:
    сумма per-slot лимитов (10700) меньше total_chars (12000) — остаток
    1300 уходит на overhead маркеров/разделителей и незаполненные слоты.
    Если дефолты изменятся, тест честно упадёт и заставит пересмотреть."""
    budget = ContextBudgetConfig()
    slot_sum = (
        budget.prefs_chars
        + budget.legacy_notes_chars
        + budget.feedback_chars
        + budget.canonical_memory_chars
        + budget.vector_code_chars
        + budget.vector_docs_chars
        + budget.workspace_file_chars
        + budget.pinned_atoms_chars
        + budget.session_summary_chars
    )
    assert slot_sum == 10_700
    assert slot_sum < budget.total_chars == 12_000
    # Но: полный бюджет prompt (system + history + tools + reserve)
    # этим total_chars НЕ покрывается — это только бюджет слотов памяти.
    # Пример: слоты памяти в пределах total_chars, а полный prompt —
    # уже вне его из-за истории, схем и резерва.
    full = replace(
        split_history_chars(
            [
                LLMMessage(role="system", content=DEFAULT_ASSISTANT_PROMPT),
                LLMMessage(role="system", content=build_slot("pinned_atoms", "x" * 1200)),
                LLMMessage(role="user", content="y" * 11_000),
            ]
        ),
        tool_schemas_chars=1000,
        output_reserve_chars=2000,
    )
    assert full.memory_slots_chars < budget.total_chars  # слоты в бюджете
    assert full.total_chars() > budget.total_chars  # а полный prompt — нет


# --- 4. Проба в точке сборки chat-пути ------------------------------------
class _SimpleBrain(Brain):
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0
        self.messages: list[LLMMessage] = []

    def generate(self, messages: list[LLMMessage], config: ModelConfig | None = None) -> LLMResult:
        self.calls += 1
        self.messages = list(messages)
        return LLMResult(text=self.text)


def _make_agent(tmp_path: Path, brain: Brain) -> Agent:
    agent = Agent(
        brain=brain,
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
    )
    agent.memory.get_recent = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.memory.get_user_prefs = lambda: []  # type: ignore[attr-defined]
    agent.vectors.search = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    return agent


def _probe_events(agent: Agent) -> list[dict]:
    events: list[dict] = []

    def _capture(event_type: str, message: str, meta: dict | None = None) -> None:
        if event_type == "prompt_budget_probe":
            events.append({"message": message, "meta": meta or {}})

    agent.tracer.log = _capture  # type: ignore[method-assign]
    return events


def test_chat_probe_logs_measurement_without_changing_response(tmp_path: Path) -> None:
    """Sync chat: проба пишется в tracer, ответ и сообщения модели —
    те же, что без пробы (слотов нет, system prompt модели нет,
    инструментов нет — total равен длине одного user-сообщения)."""
    brain = _SimpleBrain("hello")
    agent = _make_agent(tmp_path, brain)
    events = _probe_events(agent)
    response = agent.respond([LLMMessage(role="user", content="привет")]).text
    assert "hello" in response
    assert brain.calls >= 1
    assert brain.messages == [LLMMessage(role="user", content="привет")]
    assert len(events) == 1
    meta = events[0]["meta"]
    assert meta["unit"] == "chars"
    assert meta["total_chars"] == len("привет")
    assert meta["history_chars"] == len("привет")
    assert meta["memory_slots_chars"] == 0
    assert meta["tool_schemas_chars"] == 0
    # Источника лимита контекста модели нет (K-13): вердикт не выносится.
    assert meta["budget_chars"] is None
    assert meta["over_budget"] is None


def test_chat_probe_failure_does_not_break_response(tmp_path: Path, monkeypatch) -> None:
    """Сбой внутри пробы (например, registry недоступен) не меняет
    поведение: ответ всё равно возвращается."""
    brain = _SimpleBrain("hello")
    agent = _make_agent(tmp_path, brain)
    _probe_events(agent)

    def _boom():  # noqa: ANN001, ANN202
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(agent, "_chat_read_tool_specs", _boom)
    response = agent.respond([LLMMessage(role="user", content="привет")]).text
    assert "hello" in response


def test_chat_stream_probe_logs_measurement(tmp_path: Path) -> None:
    """Stream chat идёт через tool loop: замер пишется hook'ом.

    ``_SimpleBrain`` не раскрывает тело запроса, поэтому замер честно
    фиксируется как недоступный (обещания приблизительного числа нет).
    """
    brain = _SimpleBrain("hello")
    agent = _make_agent(tmp_path, brain)
    events: list[dict] = []

    def _capture(event_type: str, message: str, meta: dict | None = None) -> None:
        if event_type == "prompt_budget_request":
            events.append({"message": message, "meta": meta or {}})

    agent.tracer.log = _capture  # type: ignore[method-assign]
    stream_events = list(agent.respond_stream([LLMMessage(role="user", content="привет")]))
    produced = [event for event in stream_events if isinstance(event, ResponseProduced)]
    assert len(produced) == 1
    assert "hello" in produced[0].response.text
    assert isinstance(stream_events[-1], Done)
    assert len(events) == 1
    assert events[0]["meta"]["iteration"] == 1
    assert events[0]["meta"]["stream"] is True
    assert events[0]["meta"]["unavailable_reason"] == "provider_payload_not_exposed"


# --- 5. Замер на каждой итерации tool loop по фактическому запросу --------
class _PayloadLoopBrain(Brain):
    """Tool loop brain: две итерации с tool call, затем финальный текст.

    ``prepare_provider_payload`` — тот же builder, что и ``generate``;
    тело запроса включает tools, tool_choice и max_tokens.
    """

    supports_native_tools = True

    def __init__(self) -> None:
        self.calls = 0

    def prepare_provider_payload(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        *,
        stream: bool = False,
    ) -> dict | None:
        payload: dict = {
            "model": "mock-model",
            "messages": [message.to_provider_dict() for message in messages],
            "temperature": 0.0,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters_schema,
                    },
                }
                for tool in tools
            ]
            payload["tool_choice"] = "auto"
        if config is not None and config.max_tokens is not None:
            payload["max_tokens"] = config.max_tokens
        if stream:
            payload["stream"] = True
        return payload

    def generate(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResult:
        self.calls += 1
        if self.calls <= 2:
            return LLMResult(
                text="",
                tool_calls=[
                    ToolCall(id=f"call-{self.calls}", name="echo", arguments={"n": self.calls})
                ],
            )
        return LLMResult(text="final")

    def generate_stream_events(self, messages, config=None, tools=None, cancellation_token=None):
        result = self.generate(messages, config, tools)
        for call in result.tool_calls:
            yield ToolCallCompleted(call=call)
        yield Done()


def _echo_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        "echo",
        lambda request: ToolResult.success({"n": request.args["n"]}),
        description="Echo a number",
        parameters_schema={"type": "object"},
    )
    return registry


def _run_payload_loop(
    *,
    brain: Brain,
    budget_chars: int | None = None,
) -> tuple[list[PromptBudgetSample], object]:
    registry = _echo_registry()
    samples: list[PromptBudgetSample] = []
    result = AgentToolLoop(max_iterations=5).run(
        brain=brain,
        gateway=ToolGateway(registry),
        messages=[LLMMessage(role="user", content="go")],
        tools=registry.list_tool_specs(),
        config=ModelConfig(provider="deepseek", model="mock-model", max_tokens=128),
        on_before_generate=samples.append,
        prompt_budget_chars=budget_chars,
    )
    return samples, result


def test_probe_runs_on_every_tool_loop_iteration() -> None:
    """Не только первая итерация: замер на 1, 2 и 3 итерации."""
    samples, result = _run_payload_loop(brain=_PayloadLoopBrain())
    assert result.text == "final"
    assert result.iterations == 3
    assert [sample.iteration for sample in samples] == [1, 2, 3]
    assert all(sample.report is not None for sample in samples)
    reports = [sample.report for sample in samples if sample.report is not None]
    assert all(report.tool_schemas_chars > 0 for report in reports)
    # History растёт с каждой итерацией — растёт и измеренное тело запроса.
    assert reports[0].payload_chars < reports[1].payload_chars < reports[2].payload_chars


def test_measurement_matches_payload_sent_to_mock_provider(monkeypatch) -> None:
    """Значения замера равны тому JSON, который реально ушёл провайдеру."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    captured: list[dict] = []
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "echo",
                                    "arguments": json.dumps({"n": 1}),
                                },
                            }
                        ],
                    }
                }
            ]
        },
        {"choices": [{"message": {"content": "final", "role": "assistant"}}]},
    ]

    def fake_post(url, **kwargs):  # noqa: ARG001
        captured.append(kwargs["json"])
        body = responses[min(len(captured) - 1, len(responses) - 1)]

        class FakeResponse:
            status_code = 200
            encoding = "utf-8"

            @staticmethod
            def json():
                return body

            @staticmethod
            def raise_for_status():
                pass

        return FakeResponse()

    monkeypatch.setattr("llm.deepseek_brain.requests.post", fake_post)
    samples, result = _run_payload_loop(brain=DeepSeekBrain())
    assert result.text == "final"
    assert len(captured) == 2
    assert len(samples) == 2
    for payload, sample in zip(captured, samples, strict=True):
        report = sample.report
        assert report is not None
        assert report.payload_chars == len(json.dumps(payload, allow_nan=False))
        assert report.messages_chars == len(json.dumps(payload["messages"], allow_nan=False))
        assert report.tool_schemas_chars == len(json.dumps(payload["tools"], allow_nan=False))
        assert report.output_reserve_tokens == 128
        assert payload["max_tokens"] == 128
        assert "tool_choice" in report.provider_fields
        assert "max_tokens" in report.provider_fields
        assert "tools" not in report.provider_fields  # схемы измерены отдельно
        assert "messages" not in report.provider_fields


def test_local_http_plain_completion_measurement_matches_sent_body(monkeypatch) -> None:
    """Local HTTP без SSE: stream-chat идёт plain completion без поля stream.

    Замер обязан совпасть с телом, которое реально ушло в mock POST: то же
    решение о fallback, а не отдельная ветка в пробе.
    """
    captured: list[dict] = []

    def fake_post(url, **kwargs):  # noqa: ARG001
        captured.append(kwargs["json"])

        class FakeResponse:
            status_code = 200
            encoding = "utf-8"

            @staticmethod
            def json():
                return {"choices": [{"message": {"content": "final", "role": "assistant"}}]}

            @staticmethod
            def raise_for_status():
                pass

        return FakeResponse()

    monkeypatch.setattr("llm.local_http_brain.requests.post", fake_post)
    brain = LocalHttpBrain(
        ModelConfig(provider="local-http", model="local-model", max_tokens=64),
        base_url="http://127.0.0.1:9/v1/chat/completions",
        native_tools=False,
    )
    samples: list[PromptBudgetSample] = []
    events = list(
        AgentToolLoop(max_iterations=2).run_stream_events(
            brain=brain,
            gateway=ToolGateway(ToolRegistry()),
            messages=[LLMMessage(role="user", content="go")],
            tools=[],
            on_before_generate=samples.append,
        )
    )
    assert isinstance(events[-1], Done)
    assert len(captured) == 1
    assert len(samples) == 1
    assert samples[0].stream is True
    report = samples[0].report
    assert report is not None
    # SSE не квалифицирован: тело уходит без stream, замер это повторяет.
    assert "stream" not in captured[0]
    assert "stream" not in report.provider_fields
    assert report.payload_chars == len(json.dumps(captured[0], allow_nan=False))
    assert report.output_reserve_tokens == 64


def test_over_budget_is_recorded_without_changing_behavior() -> None:
    base_samples, base_result = _run_payload_loop(brain=_PayloadLoopBrain())
    over_samples, over_result = _run_payload_loop(brain=_PayloadLoopBrain(), budget_chars=1)
    assert all(sample.report is not None for sample in base_samples)
    base_reports = [sample.report for sample in base_samples if sample.report is not None]
    assert all(report.over_budget is None for report in base_reports)
    over_reports = []
    for sample in over_samples:
        assert sample.report is not None
        assert sample.report.over_budget is True
        assert sample.report.over_by_chars == sample.report.payload_chars - 1
        over_reports.append(sample.report)
    # Поведение выполнения не меняется.
    assert over_result.text == base_result.text == "final"
    assert over_result.iterations == base_result.iterations
    assert len(over_result.tool_calls) == len(base_result.tool_calls) == 2
    assert [r.payload_chars for r in over_reports] == [r.payload_chars for r in base_reports]


def test_missing_provider_fields_do_not_break_measurement() -> None:
    """Нет max_tokens и tools в теле — замер не падает, поля явные."""

    class _MinimalPayloadBrain(_PayloadLoopBrain):
        def prepare_provider_payload(
            self,
            messages: list[LLMMessage],
            config: ModelConfig | None = None,
            tools: list[ToolSpec] | None = None,
            *,
            stream: bool = False,
        ) -> dict | None:
            del config, tools, stream
            return {
                "model": "minimal-model",
                "messages": [message.to_provider_dict() for message in messages],
            }

    registry = _echo_registry()
    samples: list[PromptBudgetSample] = []
    AgentToolLoop(max_iterations=5).run(
        brain=_MinimalPayloadBrain(),
        gateway=ToolGateway(registry),
        messages=[LLMMessage(role="user", content="go")],
        tools=registry.list_tool_specs(),
        on_before_generate=samples.append,
    )
    assert samples
    for sample in samples:
        assert sample.report is not None
        assert sample.report.output_reserve_tokens is None
        assert sample.report.tool_schemas_chars == 0
        assert tuple(sample.report.provider_fields) == ("model",)
        assert sample.report.over_budget is None


def test_unavailable_provider_payload_is_recorded_not_estimated() -> None:
    class _HiddenPayloadBrain(_PayloadLoopBrain):
        def prepare_provider_payload(self, messages, config=None, tools=None, *, stream=False):
            del messages, config, tools, stream
            return None

    samples, result = _run_payload_loop(brain=_HiddenPayloadBrain())
    assert result.text == "final"
    assert [sample.unavailable_reason for sample in samples] == [
        "provider_payload_not_exposed",
        "provider_payload_not_exposed",
        "provider_payload_not_exposed",
    ]
    assert all(sample.report is None for sample in samples)


def test_stream_loop_probe_measures_every_iteration() -> None:
    registry = _echo_registry()
    brain = _PayloadLoopBrain()
    samples: list[PromptBudgetSample] = []
    events = list(
        AgentToolLoop(max_iterations=5).run_stream_events(
            brain=brain,
            gateway=ToolGateway(registry),
            messages=[LLMMessage(role="user", content="go")],
            tools=registry.list_tool_specs(),
            on_before_generate=samples.append,
        )
    )
    assert isinstance(events[-1], Done)
    assert [sample.iteration for sample in samples] == [1, 2, 3]
    assert all(sample.stream for sample in samples)
    for sample in samples:
        assert sample.report is not None
        assert "stream" in sample.report.provider_fields


def test_measure_provider_payload_rejects_empty_payload() -> None:
    with pytest.raises(ValueError):
        measure_provider_payload({})
    with pytest.raises(ValueError):
        measure_provider_payload({"messages": []}, budget_chars=0)


def test_invalid_reserve_alias_beside_valid_is_unknown() -> None:
    report = measure_provider_payload(
        {"messages": [], "max_tokens": 1000, "max_output_tokens": "1000"}
    )
    assert report.output_reserve_tokens is None
    assert report.output_reserve_state == "unknown"


def test_non_positive_reserve_alias_beside_valid_is_unknown() -> None:
    report = measure_provider_payload(
        {"messages": [], "max_tokens": 1000, "max_completion_tokens": 0}
    )
    assert report.output_reserve_tokens is None
