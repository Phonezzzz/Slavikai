"""Slice 116: duplicate JSON keys in persisted memory rows are corruption.

Plain json.loads silently kept the last copy, so a duplicated vector
meta revision, categorized metadata field, companion payload field or
legacy memory meta key was accepted as whichever copy came last.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from memory.categorized_memory_store import _loads_dict as categorized_loads_dict
from memory.memory_companion_store import _loads_dict as companion_loads_dict
from memory.memory_manager import MemoryManager
from memory.vector_index import VectorIndex


def test_categorized_meta_duplicate_key_rejected() -> None:
    with pytest.raises(ValueError):
        categorized_loads_dict('{"source": "user", "source": "triage"}')
    with pytest.raises(ValueError):
        categorized_loads_dict('{"nested": {"a": 1, "a": 2}}')
    assert categorized_loads_dict('{"source": "user"}') == {"source": "user"}


def test_companion_payload_duplicate_key_rejected() -> None:
    with pytest.raises(ValueError):
        companion_loads_dict('{"tool": "a", "tool": "b"}')
    assert companion_loads_dict('{"tool": "a"}') == {"tool": "a"}


class _DummyModel:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


def test_vector_meta_duplicate_revision_is_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda self, name: _DummyModel(),
    )
    index = VectorIndex(str(tmp_path / "vec.db"))
    index.index_text("good", "good content", namespace="atoms", meta={"stable_key": "good"})
    embedding = np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes()
    with sqlite3.connect(tmp_path / "vec.db") as conn:
        conn.execute(
            "INSERT INTO vectors (namespace, path, content, embedding, meta) "
            "VALUES ('atoms', 'bad', 'bad content', ?, ?)",
            (embedding, '{"revision": "old", "revision": "new"}'),
        )

    results = index.search("query", namespace="atoms", top_k=5)
    assert [result.path for result in results] == ["good"]
    with pytest.raises(ValueError):
        index.list_namespace("atoms")


def test_memory_manager_meta_duplicate_key_rejected(tmp_path: Path) -> None:
    manager = MemoryManager(str(tmp_path / "memory.db"))
    with sqlite3.connect(tmp_path / "memory.db") as conn:
        conn.execute(
            "INSERT INTO memory (id, kind, content, tags, meta, timestamp) "
            "VALUES ('m1', 'note', 'hello', '', ?, '2026-12-21')",
            ('{"key": "a", "key": "b"}',),
        )
    with pytest.raises(ValueError):
        manager.search("")


def test_canonical_value_duplicate_key_falls_back_to_raw(tmp_path: Path) -> None:
    from memory.canonical_atom_store import CanonicalAtomStore

    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    raw = '{"text": "a", "text": "b"}'
    with sqlite3.connect(tmp_path / "atoms.db") as conn:
        conn.execute(
            "INSERT INTO canonical_atom (atom_id, stable_key, claim_type, value_json, "
            "confidence, support_count, contradict_count, last_seen_at, status, "
            "summary_text, revision) VALUES ('a1', 'k1', 'fact', ?, 0.5, 1, 0, "
            "'2026-12-21T00:00:00+00:00', 'active', 's', 'r1')",
            (raw,),
        )
    atom = store.get_by_stable_key("k1")
    assert atom is not None
    # Duplicate keys are corruption: tolerant fallback keeps the raw
    # string instead of silently accepting the last copy as a dict.
    assert atom.value_json == raw


def test_companion_policy_duplicate_key_rejected() -> None:
    from memory.memory_companion_store import (
        _policy_action_from_json,
        _policy_trigger_from_json,
    )

    with pytest.raises(ValueError):
        _policy_trigger_from_json('{"kind": "always", "kind": "user_message_regex"}')
    with pytest.raises(ValueError):
        _policy_action_from_json('{"kind": "add_instruction", "text": "a", "text": "b"}')
    assert _policy_trigger_from_json('{"kind": "always"}') is not None
