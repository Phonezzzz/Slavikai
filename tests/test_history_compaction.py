"""Тесты механической компакции истории (Intelligence, Slice 2).

Фикстуры повторяют реальную форму истории tool loop: system (слоты),
первый user (цель), assistant с tool_calls + tool results, обычные
user/assistant сообщения. Проверяется механизм: preserved set,
атомарность tool-пар, бюджет, явный over_budget, stub-метаданные.
"""

from __future__ import annotations

import pytest

from llm.history_compaction import STUB_PREFIX, compact_history, tool_pair_groups
from llm.prompt_budget import message_chars
from shared.models import LLMMessage


def _tool_pair(call_id: str, name: str, result: str) -> list[LLMMessage]:
    return [
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": "{}"},
                }
            ],
        ),
        LLMMessage(role="tool", content=result, tool_call_id=call_id),
    ]


def _history() -> list[LLMMessage]:
    messages = [
        LLMMessage(role="system", content="[[SLOT:pinned]]\npolicy"),
        LLMMessage(role="user", content="goal: fix the bug"),
    ]
    for n in range(6):
        messages += _tool_pair(f"c{n}", f"tool_{n}", f"result-{n} " + "x" * 200)
        messages.append(LLMMessage(role="assistant", content=f"note {n} " + "y" * 100))
    messages.append(LLMMessage(role="user", content="latest question"))
    return messages


def test_noop_when_history_fits() -> None:
    messages = _history()
    total = sum(message_chars(m) for m in messages)
    result = compact_history(messages, budget_chars=total)
    assert result.messages == tuple(messages)
    assert result.report.compacted is False
    assert result.report.dropped_count == 0
    assert result.report.over_budget is False
    assert result.report.result_chars == total


def test_compacts_to_budget_preserving_system_and_goal() -> None:
    messages = _history()
    result = compact_history(messages, budget_chars=900)
    assert result.report.compacted is True
    assert result.report.result_chars <= 900
    assert result.report.over_budget is False
    contents = [m.content for m in result.messages]
    assert "[[SLOT:pinned]]\npolicy" in contents
    assert "goal: fix the bug" in contents
    assert "latest question" in contents
    stubs = [c for c in contents if c.startswith(STUB_PREFIX)]
    assert len(stubs) == 1
    assert result.report.dropped_count > 0
    assert result.report.kept_count + result.report.dropped_count == len(messages)


def test_tool_pairs_are_atomic() -> None:
    messages = _history()
    for budget in (400, 600, 900, 1300):
        result = compact_history(messages, budget_chars=budget)
        kept_call_ids = {call["id"] for m in result.messages for call in (m.tool_calls or [])}
        kept_result_ids = {m.tool_call_id for m in result.messages if m.role == "tool"}
        assert kept_call_ids == kept_result_ids


def test_stub_has_metadata_without_content_excerpts() -> None:
    messages = _history()
    result = compact_history(messages, budget_chars=700)
    stub = next(m.content for m in result.messages if m.content.startswith(STUB_PREFIX))
    assert "result-0" not in stub
    assert "note 0" not in stub
    assert "tool_0" in stub
    assert "not an instruction" in stub
    assert result.report.dropped_tool_names


def test_explicit_preserve_indices_survive() -> None:
    messages = _history()
    # Индекс 4 — assistant note 0 после первой tool-пары; помечаем как
    # обязательство владельца Run.
    assert messages[4].content.startswith("note 0")
    result = compact_history(messages, budget_chars=700, preserve_indices=[4])
    assert any(m.content.startswith("note 0") for m in result.messages)


def test_preserve_mark_keeps_whole_tool_pair() -> None:
    messages = _history()
    # Индекс 3 — tool result первой пары; пара сохраняется целиком.
    assert messages[3].role == "tool"
    result = compact_history(messages, budget_chars=700, preserve_indices=[3])
    assert any(m.tool_call_id == "c0" for m in result.messages)
    assert any(call["id"] == "c0" for m in result.messages for call in (m.tool_calls or []))


def test_over_budget_preserved_is_explicit_not_dropped() -> None:
    messages = [
        LLMMessage(role="system", content="s" * 500),
        LLMMessage(role="user", content="g" * 500),
        LLMMessage(role="assistant", content="a" * 500),
    ]
    result = compact_history(messages, budget_chars=300)
    assert result.report.over_budget is True
    contents = [m.content for m in result.messages]
    assert "s" * 500 in contents
    assert "g" * 500 in contents
    assert "a" * 500 in contents


def test_all_preserved_over_budget_has_no_stub() -> None:
    messages = [
        LLMMessage(role="system", content="s" * 500),
        LLMMessage(role="user", content="g" * 500),
    ]
    result = compact_history(messages, budget_chars=300)
    assert result.messages == tuple(messages)
    assert result.report.over_budget is True
    assert result.report.compacted is False


def test_idempotent_and_deterministic() -> None:
    messages = _history()
    first = compact_history(messages, budget_chars=900)
    second = compact_history(list(first.messages), budget_chars=900)
    assert second.messages == first.messages
    assert second.report.compacted is False
    again = compact_history(messages, budget_chars=900)
    assert again == first


def test_original_history_not_mutated() -> None:
    messages = _history()
    snapshot = list(messages)
    compact_history(messages, budget_chars=500)
    assert messages == snapshot


@pytest.mark.parametrize("budget", [0, -1, True, "900"])
def test_invalid_budget_rejected(budget: object) -> None:
    with pytest.raises(ValueError):
        compact_history(_history(), budget_chars=budget)  # type: ignore[arg-type]


@pytest.mark.parametrize("index", [-1, 10_000, True, "3"])
def test_invalid_preserve_index_rejected(index: object) -> None:
    with pytest.raises(ValueError):
        compact_history(
            _history(),
            budget_chars=900,
            preserve_indices=[index],  # type: ignore[list-item]
        )


def test_non_str_content_rejected() -> None:
    messages = [LLMMessage(role="user", content=None)]  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compact_history(messages, budget_chars=900)


def test_no_compaction_if_stub_makes_it_larger() -> None:
    messages = [
        LLMMessage(role="system", content="s" * 100),
        LLMMessage(role="user", content="g" * 100),
        LLMMessage(role="assistant", content="small"),
    ]
    result = compact_history(messages, budget_chars=202)
    assert result.messages == tuple(messages)
    assert result.report.compacted is False
    assert result.report.result_chars == 205
    assert result.report.over_budget is True


def test_stub_indices_exact_with_preserved_gap() -> None:
    messages = [
        LLMMessage(role="system", content="policy"),
        LLMMessage(role="user", content="goal"),
        LLMMessage(role="assistant", content="drop-a " + "x" * 300),
        LLMMessage(role="assistant", content="keep-me"),
        LLMMessage(role="assistant", content="drop-b " + "y" * 300),
        LLMMessage(role="user", content="latest"),
    ]
    result = compact_history(messages, budget_chars=600, preserve_indices=[3])
    stub = next(m.content for m in result.messages if m.content.startswith(STUB_PREFIX))
    assert "indices 2," in stub
    assert any(m.content == "keep-me" for m in result.messages)


def test_non_dict_tool_call_rejected() -> None:
    messages = [
        LLMMessage(role="system", content="policy"),
        LLMMessage(role="user", content="goal"),
        LLMMessage(
            role="assistant",
            content="x" * 400,
            tool_calls=["not-a-dict"],  # type: ignore[list-item]
        ),
        LLMMessage(role="user", content="latest"),
    ]
    with pytest.raises(ValueError):
        compact_history(messages, budget_chars=100)


def test_fragmented_dropped_indices_do_not_exceed_budget() -> None:
    # Greedy-выбор свежих единиц фрагментирует выброшенный набор;
    # оценка stub обязана быть верхней границей, иначе результат
    # превысит бюджет на длину indices_part.
    sizes = [50, 400, 50, 400, 50, 400, 50, 400, 50, 400, 50, 10]
    messages = [
        LLMMessage(role="system", content="policy"),
        LLMMessage(role="user", content="goal"),
    ] + [LLMMessage(role="assistant", content="x" * size) for size in sizes]
    result = compact_history(messages, budget_chars=439)
    assert result.report.compacted is True
    assert result.report.result_chars <= 439
    assert result.report.over_budget is False


def test_recompaction_keeps_goal_after_stub() -> None:
    """Slice 40: stub прежней compaction не занимает место цели."""
    goal = "GOAL " + "g" * 195
    history = [
        LLMMessage(role="assistant", content="a" * 500),
        LLMMessage(role="user", content=goal),
        LLMMessage(role="assistant", content="b" * 500),
    ]
    first = compact_history(history, budget_chars=600)
    assert any(m.content == goal for m in first.messages)
    assert first.messages[0].content.startswith(STUB_PREFIX)

    grown = [
        *first.messages,
        LLMMessage(role="assistant", content="c" * 2000),
        LLMMessage(role="user", content="u" * 100),
    ]
    second = compact_history(grown, budget_chars=650)
    assert any(m.content == goal for m in second.messages), [
        m.content[:40] for m in second.messages
    ]


def test_nonadjacent_tool_result_does_not_outlive_call() -> None:
    """Slice 41: неплотный tool result не переживает свой вызов."""
    history = [
        LLMMessage(role="system", content="s" * 10),
        LLMMessage(role="user", content="goal"),
        LLMMessage(
            role="assistant",
            content="a" * 1000,
            tool_calls=[
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        ),
        LLMMessage(role="user", content="interject " + "i" * 90),
        LLMMessage(role="tool", content="result-keep", tool_call_id="c1"),
        LLMMessage(role="assistant", content="tail"),
    ]
    result = compact_history(history, budget_chars=400)
    roles = [m.role for m in result.messages]
    assert "tool" not in roles or any(m.tool_calls for m in result.messages), roles


def _call(call_id: str) -> list[dict]:
    return [{"id": call_id, "type": "function", "function": {"name": "f", "arguments": "{}"}}]


def test_duplicate_tool_call_ids_do_not_merge_history() -> None:
    """Review P1: fallback-id повторяются каждый turn."""
    dense = [
        LLMMessage(role="assistant", content="", tool_calls=_call("tool-call-0")),
        LLMMessage(role="tool", content="r1", tool_call_id="tool-call-0"),
        LLMMessage(role="assistant", content="", tool_calls=_call("tool-call-0")),
        LLMMessage(role="tool", content="r2", tool_call_id="tool-call-0"),
    ]
    assert tool_pair_groups(dense) == ((0, 1), (2, 3))
    sparse = [
        LLMMessage(role="assistant", content="", tool_calls=_call("tool-call-0")),
        LLMMessage(role="tool", content="r1", tool_call_id="tool-call-0"),
        LLMMessage(role="assistant", content="", tool_calls=_call("tool-call-0")),
        LLMMessage(role="user", content="interject"),
        LLMMessage(role="tool", content="r2", tool_call_id="tool-call-0"),
    ]
    assert tool_pair_groups(sparse) == ((0, 1), (2, 4), (3,))


def test_abandoned_duplicate_id_result_binds_nearest_call() -> None:
    """Review P1: результат привязывается к ближайшему вызову, не раннему."""
    history = [
        LLMMessage(role="assistant", content="a", tool_calls=_call("tool-call-0")),
        LLMMessage(role="user", content="retry"),
        LLMMessage(role="assistant", content="b", tool_calls=_call("tool-call-0")),
        LLMMessage(role="tool", content="r", tool_call_id="tool-call-0"),
    ]
    assert tool_pair_groups(history) == ((0,), (1,), (2, 3))


def test_compaction_preserves_last_request() -> None:
    msgs = [
        LLMMessage(role="system", content="SYS"),
        LLMMessage(role="user", content="GOAL"),
        LLMMessage(role="assistant", content="old " + "y" * 2000),
        LLMMessage(role="user", content="CURRENT " + "x" * 400),
    ]
    result = compact_history(msgs, budget_chars=300)
    assert result.report.compacted is True
    assert any("CURRENT" in m.content for m in result.messages)


def test_tool_pair_foreign_id_not_grouped() -> None:
    from llm.history_compaction import tool_pair_groups

    msgs = [
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[{"id": "a", "function": {"name": "read", "arguments": "{}"}}],
        ),
        LLMMessage(role="tool", content="foreign", tool_call_id="zzz"),
        LLMMessage(role="user", content="next"),
    ]
    assert tool_pair_groups(msgs) == ((0,), (1,), (2,))


def test_compaction_stub_keeps_bounded_result_references() -> None:
    """Dropped workspace_run captures keep addressable result_id refs.

    Several results under a tight budget: the stub carries at most the
    four most recent strict-UUID references (no raw output), so the
    continuing Run can read a bounded fragment via workspace_log
    instead of repeating the command. Budget is not exceeded.
    """
    import json as _json
    import uuid as _uuid

    ids = [str(_uuid.UUID(int=n + 1)) for n in range(6)]
    messages = [
        LLMMessage(role="system", content="policy"),
        LLMMessage(role="user", content="goal: long run"),
    ]
    for n, result_id in enumerate(ids):
        payload = {
            "trust": "untrusted_observation",
            "ok": True,
            "data": {
                "output": f"RAW-{n} " + "x" * 600,
                "capture": {"result_id": result_id},
            },
            "error": None,
            "meta": {},
        }
        messages += _tool_pair(f"c{n}", "workspace_run", _json.dumps(payload, sort_keys=True))
        messages.append(LLMMessage(role="assistant", content=f"note {n} " + "y" * 80))
    # Forged non-UUID reference must not be carried.
    messages += _tool_pair(
        "bad",
        "workspace_run",
        _json.dumps({"data": {"capture": {"result_id": "not-a-uuid; rm -rf"}}}),
    )
    messages.append(LLMMessage(role="user", content="continue"))

    result = compact_history(messages, budget_chars=1200)
    assert result.report.compacted is True
    assert result.report.over_budget is False
    assert result.report.result_chars <= 1200
    text = "\n".join(m.content for m in result.messages)
    assert "workspace_log" in text
    assert "not full" in text and "evidence" in text
    carried = [rid for rid in ids if rid in text]
    assert 1 <= len(carried) <= 4
    # Most recent dropped references win; raw output of dropped
    # captures is not copied into the stub.
    stub = next(m.content for m in result.messages if m.content.startswith(STUB_PREFIX))
    assert "RAW-" not in stub
    assert "not-a-uuid" not in stub
    assert "Unconfirmed" in stub
    assert "not proof of origin or permission" in stub


@pytest.mark.parametrize("budget", [400, 500, 600])
def test_optional_result_refs_never_break_small_budget(budget: int) -> None:
    """Optional refs yield to the mandatory stub on a small budget.

    Regression: the mandatory stub alone fits 400/500/600, but adding
    all four result references pushed the result over budget and
    compaction reported over_budget. Refs may only use the exact
    remaining slack, most recent first, and are dropped entirely when
    they do not fit.
    """
    import json as _json
    import uuid as _uuid

    ids = [str(_uuid.UUID(int=n + 1)) for n in range(6)]
    messages = [
        LLMMessage(role="system", content="policy"),
        LLMMessage(role="user", content="goal"),
    ]
    for n, result_id in enumerate(ids):
        payload = {"data": {"output": "x" * 600, "capture": {"result_id": result_id}}}
        messages += _tool_pair(f"c{n}", "workspace_run", _json.dumps(payload))
        messages.append(LLMMessage(role="assistant", content=f"note {n} " + "y" * 80))
    messages.append(LLMMessage(role="user", content="continue"))

    result = compact_history(messages, budget_chars=budget)
    assert result.report.compacted is True
    assert result.report.over_budget is False
    assert result.report.result_chars <= budget
    stub = next(m.content for m in result.messages if m.content.startswith(STUB_PREFIX))
    carried = [rid for rid in ids if rid in stub]
    # Carried refs are a suffix of the dropped ids (most recent win)
    # and never exceed the bounded count.
    assert len(carried) <= 4
    if carried:
        assert carried == ids[-len(carried) :] or carried == ids[-4:][-len(carried) :]
        assert "Unconfirmed" in stub
    if budget == 400:
        # No room for even one reference hint: dropped entirely, the
        # mandatory stub text is unchanged.
        assert carried == []
        assert "workspace_log" not in stub

    # Same guarantee through the actual context pipeline.
    from llm.context_pipeline import run_context_pipeline

    pipeline = run_context_pipeline(messages, budget_chars=budget)
    assert pipeline.over_budget is False
    assert pipeline.budget_report.total_chars <= budget
    assert pipeline.compaction_report.over_budget is False
