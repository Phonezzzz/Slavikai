from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memory.categorized_memory_store import (
    CategorizedFingerprintCollision,
    CategorizedMemoryStore,
)
from shared.memory_category_models import MemoryCategory


def _make_store(tmp_path: Path) -> CategorizedMemoryStore:
    return CategorizedMemoryStore(tmp_path / "mem.db")


def test_add_item_dedup_by_fingerprint(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    first = store.add_item(
        MemoryCategory.INBOX,
        "hello world",
        "agent",
        meta={"trace_id": "t1"},
    )
    second = store.add_item(
        MemoryCategory.INBOX,
        "hello world",
        "agent",
        meta={"trace_id": "t2"},
    )
    assert first.id == second.id
    page = store.list_items(MemoryCategory.INBOX, limit=10)
    assert len(page.items) == 1


def test_cleanup_inbox_respects_max_items(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    base = datetime(2024, 1, 10, 12, 0, tzinfo=UTC)
    for offset in range(5):
        store.add_item(
            MemoryCategory.INBOX,
            f"item-{offset}",
            "agent",
            meta={},
            created_at=base - timedelta(minutes=offset),
        )
    removed = store.cleanup_inbox(max_items=3, ttl_days=30, now=base)
    assert removed == 2
    page = store.list_items(MemoryCategory.INBOX, limit=10)
    assert [item.content for item in page.items] == ["item-0", "item-1", "item-2"]


def test_cleanup_inbox_respects_ttl(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    base = datetime(2024, 1, 10, 12, 0, tzinfo=UTC)
    store.add_item(
        MemoryCategory.INBOX,
        "old",
        "agent",
        meta={},
        created_at=base - timedelta(days=20),
    )
    store.add_item(
        MemoryCategory.INBOX,
        "new",
        "agent",
        meta={},
        created_at=base - timedelta(days=1),
    )
    removed = store.cleanup_inbox(max_items=200, ttl_days=7, now=base)
    assert removed == 1
    page = store.list_items(MemoryCategory.INBOX, limit=10)
    assert [item.content for item in page.items] == ["new"]


def test_list_items_cursor_paginates(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    base = datetime(2024, 1, 10, 12, 0, tzinfo=UTC)
    for offset in range(3):
        store.add_item(
            MemoryCategory.INBOX,
            f"item-{offset}",
            "agent",
            meta={},
            created_at=base - timedelta(minutes=offset),
        )
    first = store.list_items(MemoryCategory.INBOX, limit=2)
    assert len(first.items) == 2
    assert first.next_cursor is not None
    second = store.list_items(MemoryCategory.INBOX, limit=2, cursor=first.next_cursor)
    assert len(second.items) == 1


def test_update_item_collision_does_not_delete_other_item(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    alpha = store.add_item(MemoryCategory.FACTS, "alpha", "agent")
    beta = store.add_item(MemoryCategory.FACTS, "beta", "agent")

    with pytest.raises(CategorizedFingerprintCollision):
        store.update_item(alpha.id, content="beta")

    # Ни одна запись не удалена и не перезаписана молча.
    assert store.get_item(alpha.id) == alpha
    assert store.get_item(beta.id) == beta


def test_update_item_category_move_collision_is_explicit(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    existing = store.add_item(MemoryCategory.FACTS, "same text", "triage")
    inbox = store.add_item(MemoryCategory.INBOX, "same text", "agent")

    with pytest.raises(CategorizedFingerprintCollision):
        store.update_item(inbox.id, category=MemoryCategory.FACTS, source="triage")

    assert store.get_item(existing.id) == existing
    moved = store.get_item(inbox.id)
    assert moved is not None and moved.category is MemoryCategory.INBOX


def test_nfc_nfd_same_fingerprint(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    first = store.add_item(MemoryCategory.INBOX, "caf\u00e9", "agent")
    second = store.add_item(MemoryCategory.INBOX, "cafe\u0301", "agent")
    assert first.id == second.id


def test_same_created_at_ids_do_not_collide(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    when = datetime(2026, 1, 1, tzinfo=UTC)
    first = store.add_item(MemoryCategory.INBOX, "one", "agent", created_at=when)
    second = store.add_item(MemoryCategory.INBOX, "two", "agent", created_at=when)
    assert first.id != second.id


def test_categorized_input_validation_is_explicit(tmp_path: Path) -> None:
    store = CategorizedMemoryStore(tmp_path / "cat.db")
    item = store.add_item(MemoryCategory.INBOX, "hello", "agent")
    with pytest.raises(ValueError):
        store.add_item("inbox", "x", "agent")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.list_items("inbox")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.get_by_fingerprint("inbox", item.fingerprint)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.add_item(MemoryCategory.INBOX, "x", "")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.add_item(MemoryCategory.INBOX, "x", "agent", meta=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.add_item(MemoryCategory.INBOX, "x", "agent", meta={"bad": float("nan")})
    with pytest.raises(ValueError):
        store.update_item(item.id, category="")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.update_item(item.id, source="")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.update_item(item.id, meta=[])  # type: ignore[arg-type]
    unchanged = store.get_item(item.id)
    assert unchanged is not None
    assert unchanged.category is MemoryCategory.INBOX
    assert unchanged.source == "agent"
    assert unchanged.meta == {}
