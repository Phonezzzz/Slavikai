"""Slice 7: versioned context checkpoint format on fixtures."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from llm.context_checkpoint import (
    CHECKPOINT_VERSION,
    ContextCheckpoint,
    MemoryProvenanceRef,
    deserialize_checkpoint,
    memory_refs_from_provenance,
    serialize_checkpoint,
)
from llm.history_compaction import compact_history
from llm.working_set import apply_working_set
from shared.models import LLMMessage


def _history() -> list[LLMMessage]:
    return [
        LLMMessage(role="system", content="SYSTEM"),
        LLMMessage(role="user", content="goal: fix the bug"),
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        ),
        LLMMessage(role="tool", content="x" * 2000, tool_call_id="call-1"),
        LLMMessage(role="assistant", content="done", reasoning_content="thought"),
    ]


def _checkpoint() -> ContextCheckpoint:
    history = _history()
    compacted = compact_history(history, budget_chars=500)
    working = apply_working_set(list(compacted.messages), budget_chars=500)
    return ContextCheckpoint(
        messages=working.messages,
        compaction=compacted.report,
        working_set=working.report,
        memory_refs=(MemoryProvenanceRef("preference:response_length", "rev-1"),),
    )


def test_roundtrip_preserves_messages_reports_and_refs() -> None:
    checkpoint = _checkpoint()
    payload = serialize_checkpoint(checkpoint)
    # Payload обязан быть чистым JSON (хранилище выбирает Execution).
    restored = deserialize_checkpoint(json.loads(json.dumps(payload)))
    assert restored == checkpoint
    assert restored.version == CHECKPOINT_VERSION
    assert restored.compaction is not None and restored.compaction.unit == "chars"
    assert restored.memory_refs[0].revision == "rev-1"


def test_roundtrip_minimal_checkpoint() -> None:
    checkpoint = ContextCheckpoint(messages=(LLMMessage(role="user", content="hi"),))
    assert deserialize_checkpoint(serialize_checkpoint(checkpoint)) == checkpoint


def test_digest_detects_tampering() -> None:
    payload = serialize_checkpoint(_checkpoint())
    tampered = copy.deepcopy(payload)
    tampered["messages"][1]["content"] = "goal: do something else"  # type: ignore[index]
    with pytest.raises(ValueError, match="digest"):
        deserialize_checkpoint(tampered)


def test_unknown_version_and_kind_rejected() -> None:
    payload = serialize_checkpoint(_checkpoint())
    payload["version"] = 999
    with pytest.raises(ValueError, match="верси"):
        deserialize_checkpoint(payload)
    payload = serialize_checkpoint(_checkpoint())
    payload["kind"] = "other"
    with pytest.raises(ValueError, match="kind"):
        deserialize_checkpoint(payload)


def test_extra_and_missing_fields_rejected() -> None:
    payload = serialize_checkpoint(_checkpoint())
    payload["approval"] = True  # checkpoint не является approval
    with pytest.raises(ValueError):
        deserialize_checkpoint(payload)
    payload = serialize_checkpoint(_checkpoint())
    del payload["messages"]
    with pytest.raises(ValueError):
        deserialize_checkpoint(payload)


def _resign(payload: dict) -> dict:  # type: ignore[type-arg]
    """Пересчитать digest: digest — целостность, не подпись (см. модуль)."""
    body = {k: v for k, v in payload.items() if k != "digest"}
    canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload["digest"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def test_invalid_role_rejected_even_with_recomputed_digest() -> None:
    payload = serialize_checkpoint(
        ContextCheckpoint(messages=(LLMMessage(role="user", content="hi"),))
    )
    payload["messages"][0]["role"] = "admin"  # type: ignore[index]
    with pytest.raises(ValueError, match="role"):
        deserialize_checkpoint(_resign(payload))


def test_strict_fields_rejected_even_with_recomputed_digest() -> None:
    payload = serialize_checkpoint(_checkpoint())
    payload["messages"][0]["approval"] = True  # type: ignore[index]
    with pytest.raises(ValueError):
        deserialize_checkpoint(_resign(payload))
    payload = serialize_checkpoint(_checkpoint())
    payload["compaction"]["version"] = 999  # type: ignore[index]
    with pytest.raises(ValueError, match="version"):
        deserialize_checkpoint(_resign(payload))
    payload = serialize_checkpoint(_checkpoint())
    payload["compaction"]["budget_chars"] = -1  # type: ignore[index]
    with pytest.raises(ValueError, match="budget_chars"):
        deserialize_checkpoint(_resign(payload))
    payload = serialize_checkpoint(_checkpoint())
    payload["memory_refs"][0]["revision"] = ""  # type: ignore[index]
    with pytest.raises(ValueError, match="revision"):
        deserialize_checkpoint(_resign(payload))


def test_responses_items_not_serialized() -> None:
    message = LLMMessage(role="assistant", content="x", responses_items=({"type": "reasoning"},))
    with pytest.raises(ValueError, match="responses_items"):
        serialize_checkpoint(ContextCheckpoint(messages=(message,)))


def test_memory_refs_from_slice5_provenance() -> None:
    refs = memory_refs_from_provenance(
        [
            {"stable_key": "fact:a", "revision": "rev-a"},
            {"stable_key": "fact:b", "revision": None},
        ]
    )
    assert refs == (
        MemoryProvenanceRef("fact:a", "rev-a"),
        MemoryProvenanceRef("fact:b", None),
    )
    with pytest.raises(ValueError):
        memory_refs_from_provenance([{"stable_key": " ", "revision": None}])
    with pytest.raises(ValueError):
        MemoryProvenanceRef(" ", None)


def _redigest(payload: dict) -> dict:
    body = {k: v for k, v in payload.items() if k != "digest"}
    payload["digest"] = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return payload


def test_self_contradictory_reports_rejected_despite_digest() -> None:
    """Slice 42: строгая загрузка проверяет смысл отчётов, не только типы."""
    base = serialize_checkpoint(_checkpoint())
    bad = copy.deepcopy(base)
    bad["compaction"].update(
        budget_chars=10,
        result_chars=9999,
        original_count=99,
        kept_count=1,
        dropped_count=1,
        compacted=False,
        over_budget=False,
    )
    with pytest.raises(ValueError):
        deserialize_checkpoint(_redigest(bad))
    bad = copy.deepcopy(base)
    bad["working_set"].update(budget_chars=0, stubbed_indices=[-5, 999, 999])
    with pytest.raises(ValueError):
        deserialize_checkpoint(_redigest(bad))


def test_nan_tool_call_rejected() -> None:
    checkpoint = ContextCheckpoint(
        messages=(
            LLMMessage(role="assistant", content="", tool_calls=[{"id": "c", "x": float("nan")}]),
        )
    )
    with pytest.raises(ValueError):
        serialize_checkpoint(checkpoint)


def test_checkpoint_cross_field_mismatch_rejected() -> None:
    import pytest

    from llm.history_compaction import CompactionReport

    fake = CompactionReport(
        version=1,
        budget_chars=1000,
        original_chars=100,
        result_chars=10,
        original_count=100,
        kept_count=99,
        dropped_count=1,
        dropped_tool_names=(),
        compacted=True,
        over_budget=False,
    )
    with pytest.raises(ValueError):
        ContextCheckpoint(messages=(LLMMessage(role="user", content="hi"),), compaction=fake)


def test_checkpoint_deep_copies_tool_calls() -> None:
    call = {"id": "c1", "function": {"name": "read", "arguments": "{}"}}
    checkpoint = ContextCheckpoint(
        messages=(LLMMessage(role="assistant", content="", tool_calls=[call]),)
    )
    call["function"]["name"] = "evil"  # type: ignore[index]
    assert checkpoint.messages[0].tool_calls[0]["function"]["name"] == "read"  # type: ignore[index]
    payload = serialize_checkpoint(checkpoint)
    assert deserialize_checkpoint(payload) == checkpoint


def test_checkpoint_result_chars_cross_field_rejected() -> None:
    from dataclasses import replace

    checkpoint = _checkpoint()
    assert checkpoint.compaction is not None and checkpoint.working_set is not None
    # compaction.result_chars расходится с working_set.original_chars
    bad_compaction = replace(
        checkpoint.compaction, result_chars=checkpoint.compaction.result_chars + 1
    )
    with pytest.raises(ValueError):
        replace(checkpoint, compaction=bad_compaction)
    # без working_set compaction.result_chars сверяется с сообщениями
    compacted = compact_history(_history(), budget_chars=500)
    bad_only = replace(compacted.report, result_chars=compacted.report.result_chars + 1)
    with pytest.raises(ValueError):
        ContextCheckpoint(messages=compacted.messages, compaction=bad_only)
    # отрицательный / bool stubbed index при прямой конструкции
    for bad_index in (-1, True):
        bad_ws = replace(checkpoint.working_set, stubbed_indices=(bad_index,))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            replace(checkpoint, working_set=bad_ws)
    # version=1.0 не int
    with pytest.raises(ValueError):
        replace(checkpoint, version=1.0)  # type: ignore[arg-type]
