"""Slice 123: persisted JSON must be readable by the strict loader.

Plain json.dumps writes NaN/Infinity and lone surrogates, so a config
or memory row could be written successfully and then rejected by its
own loads_strict reader (or crash UTF-8 encoding mid-write).
dumps_strict fails at the write boundary instead.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from config.private_json import write_private_json
from llm.strict_json import dumps_strict, loads_strict
from memory.canonical_atom_store import claim_value_fingerprint
from memory.memory_manager import MemoryManager
from shared.models import MemoryKind, MemoryRecord


@pytest.mark.parametrize(
    "value",
    [
        {"budget": math.nan},
        {"score": math.inf},
        {"nested": [1, -math.inf]},
        {"key": "bad\ud800value"},
        {"bad\udfffkey": 1},
        ("tuple", math.nan),
    ],
)
def test_dumps_strict_rejects_unreadable_values(value: object) -> None:
    with pytest.raises(ValueError):
        dumps_strict(value, ensure_ascii=False)


def test_dumps_strict_roundtrips_through_loads_strict() -> None:
    value = {"ключ": [1, 1.5, "текст", None, True], "n": 1e308}
    text = dumps_strict(value, ensure_ascii=False, sort_keys=True)
    assert loads_strict(text) == value


def test_dumps_strict_validates_default_conversions() -> None:
    with pytest.raises(ValueError):
        dumps_strict({"x": object()}, default=lambda _o: math.nan)
    with pytest.raises(ValueError):
        dumps_strict({"x": object()}, default=lambda _o: "bad\ud800")


def test_write_private_json_nan_leaves_previous_file_intact(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    write_private_json(path, {"budget": 100})
    before = path.read_bytes()
    with pytest.raises(ValueError):
        write_private_json(path, {"budget": math.nan})
    with pytest.raises(ValueError):
        write_private_json(path, {"key": "bad\ud800"})
    assert path.read_bytes() == before
    assert loads_strict(path.read_text(encoding="utf-8")) == {"budget": 100}


def test_memory_manager_rejects_non_finite_meta(tmp_path: Path) -> None:
    manager = MemoryManager(str(tmp_path / "memory.db"))
    item = MemoryRecord(
        id="m1",
        kind=MemoryKind.NOTE,
        content="note",
        tags=[],
        timestamp="2026-12-21T00:00:00Z",
        meta={"score": math.inf},
    )
    with pytest.raises(ValueError):
        manager.save(item)
    assert manager.search("note") == []


def test_claim_value_fingerprint_rejects_non_finite() -> None:
    with pytest.raises(ValueError):
        claim_value_fingerprint({"amount": math.nan})
    assert claim_value_fingerprint({"amount": 1.5})
