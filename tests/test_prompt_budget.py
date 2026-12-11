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
from llm.brain_base import Brain
from llm.prompt_budget import (
    PromptBudgetComponents,
    measure_prompt_budget,
    measure_request_budget,
    message_chars,
    probe_request_chars,
    split_history_chars,
    tool_schemas_chars,
)
from llm.stream_model import Done
from llm.types import LLMResult, ModelConfig, ToolSpec
from shared.models import LLMMessage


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
    """Stream chat: та же проба вызывается из второй точки сборки."""
    brain = _SimpleBrain("hello")
    agent = _make_agent(tmp_path, brain)
    events = _probe_events(agent)
    stream_events = list(agent.respond_stream([LLMMessage(role="user", content="привет")]))
    produced = [event for event in stream_events if isinstance(event, ResponseProduced)]
    assert len(produced) == 1
    assert "hello" in produced[0].response.text
    assert isinstance(stream_events[-1], Done)
    assert len(events) == 1
    assert events[0]["meta"]["total_chars"] == len("привет")
    assert events[0]["meta"]["unit"] == "chars"
