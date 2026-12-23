from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pytest

from memory.vector_index import VectorIndex


class DummyModel:
    def encode(self, texts):
        # deterministic small vectors
        return np.array([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


def test_vector_index_namespace_and_limit(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "vec.db"
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model", lambda self, name: DummyModel()
    )
    index = VectorIndex(str(db_path), max_records=2)

    index.index_text("file1", "content1", namespace="projA")
    index.index_text("file2", "content2", namespace="projA")
    # third insert should prune oldest in namespace
    index.index_text("file3", "content3", namespace="projA")

    results = index.search("query", namespace="projA", top_k=5)
    assert len(results) == 2
    paths = [res.path for res in results]
    assert "file1" not in paths  # pruned

    # other namespace independent
    index.index_text("other", "data", namespace="projB")
    res_other = index.search("x", namespace="projB", top_k=5)
    assert len(res_other) == 1
    assert res_other[0].path == "other"


def test_vector_index_batch_and_total_limit(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "vec.db"
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model", lambda self, name: DummyModel()
    )
    index = VectorIndex(str(db_path), max_records=10, max_total_records=3, batch_size=2)
    items = [(f"path{i}", f"content{i}") for i in range(5)]
    index.index_batch(items, namespace="code")
    results = index.search("query", namespace="code", top_k=10)
    assert len(results) == 3  # total pruned to max_total_records


def test_vector_index_rejects_bad_meta(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "vec.db"
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model", lambda self, name: DummyModel()
    )
    index = VectorIndex(str(db_path))
    with pytest.raises(ValueError):
        index.index_text("p", "content", namespace="code", meta="not a dict")


def test_vector_index_does_not_load_model_on_startup(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "vec.db"
    calls = 0

    def load_local_model(_self: object, _name: str) -> DummyModel:
        nonlocal calls
        calls += 1
        return DummyModel()

    monkeypatch.setattr("memory.vector_index.VectorIndex.load_local_model", load_local_model)
    _ = VectorIndex(str(db_path))
    assert calls == 0


def test_vector_index_first_search_loads_then_reuses_model(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "vec.db"
    calls = 0

    def _slow_load_local_model(_self: object, _name: str) -> DummyModel:
        nonlocal calls
        calls += 1
        time.sleep(0.05)
        return DummyModel()

    monkeypatch.setattr("memory.vector_index.VectorIndex.load_local_model", _slow_load_local_model)
    index = VectorIndex(str(db_path))
    embedding = np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes()
    with index.conn:
        index.conn.execute(
            "INSERT INTO vectors (namespace, path, content, embedding, meta) "
            "VALUES (?, ?, ?, ?, ?)",
            ("default", "file", "content", embedding, "{}"),
        )

    started = time.perf_counter()
    first = index.search("query", namespace="default", top_k=1)
    first_duration = time.perf_counter() - started

    started = time.perf_counter()
    second = index.search("query", namespace="default", top_k=1)
    second_duration = time.perf_counter() - started

    assert len(first) == 1
    assert len(second) == 1
    assert calls == 1
    assert first_duration >= 0.045
    assert second_duration < first_duration


def test_vector_index_upsert_delete_and_clear_namespace(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "vec.db"
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model", lambda _self, _name: DummyModel()
    )
    index = VectorIndex(str(db_path))

    index.upsert_text("a", "one", namespace="atoms")
    index.upsert_text("a", "two", namespace="atoms")
    results = index.search("query", namespace="atoms", top_k=5)
    assert len(results) == 1
    assert results[0].path == "a"
    assert results[0].snippet.startswith("two")

    deleted = index.delete_path("a", namespace="atoms")
    assert deleted == 1
    assert index.search("query", namespace="atoms", top_k=5) == []

    index.index_text("x", "1", namespace="atoms")
    index.index_text("y", "2", namespace="atoms")
    cleared = index.clear_namespace("atoms")
    assert cleared == 2
    assert index.search("query", namespace="atoms", top_k=5) == []


def test_vector_index_openai_requires_key(tmp_path) -> None:
    db_path = tmp_path / "vec.db"
    index = VectorIndex(str(db_path), provider="openai", openai_model="text-embedding-3-small")
    with pytest.raises(RuntimeError, match="requires API key|требует API key"):
        index.search("query", namespace="default", top_k=1)


def test_vector_index_local_provider_errors_without_sentence_transformers(
    tmp_path, monkeypatch
) -> None:
    db_path = tmp_path / "vec.db"

    def _raise(*_args: object, **_kwargs: object) -> DummyModel:
        raise RuntimeError("sentence-transformers not available")

    monkeypatch.setattr("memory.vector_index.VectorIndex.load_local_model", _raise)
    index = VectorIndex(str(db_path), provider="local", local_model="all-MiniLM-L6-v2")
    with pytest.raises(RuntimeError, match="не смог загрузить локальную модель"):
        index.search("query", namespace="default", top_k=1)


def test_vector_index_rejects_destructive_params(tmp_path) -> None:
    import pytest

    for kwargs in ({"max_records": 0}, {"batch_size": -1}, {"max_total_records": True}):
        with pytest.raises(ValueError):
            VectorIndex(str(tmp_path / "v.db"), **kwargs)
    index = VectorIndex(str(tmp_path / "v.db"))
    with pytest.raises(ValueError):
        index.search("q", top_k=-1)


def _insert_row(index, path, content, vector, meta="{}", namespace="code") -> None:
    embedding = np.array(vector, dtype=np.float32).tobytes()
    with index.conn:
        index.conn.execute(
            "INSERT INTO vectors (path, content, embedding, meta, namespace) "
            "VALUES (?, ?, ?, ?, ?)",
            (path, content, embedding, meta, namespace),
        )


def test_vector_search_top_k_ties_and_corrupt_meta(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model", lambda self, name: DummyModel()
    )
    index = VectorIndex(str(tmp_path / "vec.db"))
    _insert_row(index, "a", "я" * 5000, [1.0, 0.0, 0.0])
    _insert_row(index, "b", "low", [0.0, 1.0, 0.0])
    _insert_row(index, "c", "mid", [1.0, 1.0, 0.0])
    _insert_row(index, "d", "tie", [1.0, 0.0, 0.0])
    # Битый meta при максимальном score не должен вытеснять валидные
    # строки из bounded heap.
    _insert_row(index, "e", "corrupt", [1.0, 0.0, 0.0], meta="not json")
    _insert_row(index, "f", "tie2", [2.0, 0.0, 0.0])

    results = index.search("query", namespace="code", top_k=3)
    assert [res.path for res in results] == ["a", "d", "f"]
    assert results[0].snippet == "я" * 200

    results = index.search("query", namespace="code", top_k=4)
    assert [res.path for res in results] == ["a", "d", "f", "c"]


def test_vector_search_scan_memory_bounded_by_top_k(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model", lambda self, name: DummyModel()
    )
    index = VectorIndex(str(tmp_path / "vec.db"))
    embedding = np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes()
    rows = [(f"p{i:05d}", "x" * 5000, embedding, "{}", "code") for i in range(3000)]
    with index.conn:
        index.conn.cursor().executemany(
            "INSERT INTO vectors (path, content, embedding, meta, namespace) "
            "VALUES (?, ?, ?, ?, ?)",
            rows,
        )
    del rows

    tracemalloc.start()
    try:
        results = index.search("query", namespace="code", top_k=5)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(results) == 5
    # fetchall всего namespace давал >15 MB на этом объёме; bounded
    # scan держит одну строку и heap на top_k.
    assert peak < 8 * 1024 * 1024
