"""Slice 31: P3-остатки Slice 23/24/27 малым hardening-срезом."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from llm.preserved_manifest import PreservedEntry, PreservedManifest
from llm.prompt_budget import measure_provider_payload
from memory.vector_index import VectorIndex


class _DummyModel:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


def test_prune_total_never_evicts_atoms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: _DummyModel(),
    )
    index = VectorIndex(str(tmp_path / "vec.db"), max_records=10, max_total_records=3)
    index.index_text("fact:a", "atom a", namespace="atoms")
    index.index_text("fact:b", "atom b", namespace="atoms")
    for i in range(4):
        index.index_text(f"file{i}", f"content{i}", namespace="code")

    atoms = index.list_namespace("atoms")
    assert {record.path for record in atoms} == {"fact:a", "fact:b"}
    code = index.list_namespace("code")
    # Total cap держится за счёт не-atoms жертв, самые старые первыми.
    assert len(atoms) + len(code) == 3
    assert [record.path for record in code] == ["file3"]


def test_conflicting_reserve_keys_are_unknown_not_priority() -> None:
    report = measure_provider_payload({"messages": [], "max_tokens": 100, "max_output_tokens": 200})
    assert report.output_reserve_tokens is None
    assert report.output_reserve_state == "unknown"

    same = measure_provider_payload(
        {"messages": [], "max_tokens": 100, "max_completion_tokens": 100}
    )
    assert same.output_reserve_tokens == 100
    assert same.output_reserve_state == "known"


def test_preserved_manifest_rejects_whitespace_and_wrong_types() -> None:
    with pytest.raises(ValueError):
        PreservedEntry.create("goal", "g1", "   \n\t ")
    with pytest.raises(ValueError):
        PreservedManifest(entries=[PreservedEntry.create("goal", "g1", "цель")])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PreservedManifest(entries=("not-an-entry",))  # type: ignore[arg-type]
    ok = PreservedManifest.build([("goal", "g1", "цель")])
    assert ok.entries[0].content == "цель"
