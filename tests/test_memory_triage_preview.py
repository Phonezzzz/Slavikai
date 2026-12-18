from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from memory.categorized_memory_store import CategorizedMemoryStore
from memory.triage import (
    TriagePlan,
    TriageSuggestion,
    triage_apply,
    triage_preview,
    triage_undo,
)
from shared.memory_category_models import MemoryCategory, MemoryItem


def _make_item(item_id: str, content: str, *, title: str | None = None) -> MemoryItem:
    now = datetime(2025, 1, 1, tzinfo=UTC)
    return MemoryItem(
        id=item_id,
        category=MemoryCategory.INBOX,
        created_at=now,
        updated_at=None,
        title=title,
        content=content,
        tags=[],
        source="agent",
        fingerprint=f"fp-{item_id}",
        meta={},
        triaged_from=None,
        triaged_at=None,
    )


def test_triage_preview_stable_plan() -> None:
    items = [
        _make_item("1", "rule: always run tests"),
        _make_item("2", "preference: concise replies"),
        _make_item("3", "term: MWV означает Manager Worker Verifier"),
        _make_item("4", "note: tool failed in workspace"),
        _make_item("5", "random text without markers"),
    ]
    now = datetime(2025, 2, 1, tzinfo=UTC)
    plan = triage_preview(items, now=now, plan_id="plan-1")

    assert plan.plan_id == "plan-1"
    assert plan.created_at == now
    assert plan.source_category is MemoryCategory.INBOX
    assert plan.counts[MemoryCategory.RULES.value] == 1
    assert plan.counts[MemoryCategory.PREFERENCES.value] == 1
    assert plan.counts[MemoryCategory.GLOSSARY.value] == 1
    assert plan.counts[MemoryCategory.NOTES.value] == 1
    assert plan.counts[MemoryCategory.INBOX.value] == 1

    suggestions = plan.suggestions
    assert suggestions[0].proposed_category is MemoryCategory.RULES
    assert suggestions[0].confidence == "medium"
    assert suggestions[0].dangerous is True
    assert suggestions[1].proposed_category is MemoryCategory.PREFERENCES
    assert suggestions[1].confidence == "medium"
    assert suggestions[1].dangerous is True
    assert suggestions[2].proposed_category is MemoryCategory.GLOSSARY
    assert suggestions[2].confidence == "medium"
    assert suggestions[2].dangerous is False
    assert suggestions[3].proposed_category is MemoryCategory.NOTES
    assert suggestions[3].confidence == "medium"
    assert suggestions[4].proposed_category is MemoryCategory.INBOX
    assert suggestions[4].confidence == "low"

    plan_repeat = triage_preview(items, now=now, plan_id="plan-1")
    assert plan_repeat.suggestions == plan.suggestions
    assert plan_repeat.counts == plan.counts


def test_rules_preferences_not_high_without_marker() -> None:
    items = [
        _make_item("1", "always run tests"),
        _make_item("2", "i prefer tea"),
    ]
    now = datetime(2025, 3, 1, tzinfo=UTC)
    plan = triage_preview(items, now=now, plan_id="plan-2")

    for suggestion in plan.suggestions:
        assert suggestion.proposed_category is MemoryCategory.INBOX
        assert suggestion.confidence != "high"
        assert suggestion.dangerous is False


def _forged_plan(item_id: str, category: MemoryCategory) -> TriagePlan:
    # Клиентский план с выключенным dangerous-флагом для dangerous-категории.
    return TriagePlan(
        plan_id="forged",
        created_at=datetime(2025, 4, 1, tzinfo=UTC),
        suggestions=[
            TriageSuggestion(
                item_id=item_id,
                proposed_category=category,
                confidence="high",
                reason="client",
                dangerous=False,
            )
        ],
    )


def test_triage_dangerous_derived_from_category_not_client_flag(tmp_path: Path) -> None:
    store = CategorizedMemoryStore(tmp_path / "mem.db")
    item = store.add_item(MemoryCategory.INBOX, "always run tests", "agent")
    plan = _forged_plan(item.id, MemoryCategory.RULES)

    assert plan.suggestions[0].dangerous is True
    result = triage_apply(store=store, plan=plan, allow_dangerous=False)
    assert result.applied == []
    assert result.blocked_dangerous == [item.id]
    kept = store.get_item(item.id)
    assert kept is not None and kept.category is MemoryCategory.INBOX

    truthy = triage_apply(store=store, plan=plan, allow_dangerous="false")  # type: ignore[arg-type]
    assert truthy.blocked_dangerous == [item.id]
    allowed = triage_apply(store=store, plan=plan, allow_dangerous=True)
    assert allowed.applied == [item.id]


def test_triage_collision_skips_without_deleting(tmp_path: Path) -> None:
    store = CategorizedMemoryStore(tmp_path / "mem.db")
    existing = store.add_item(MemoryCategory.FACTS, "same text", "triage")
    inbox = store.add_item(MemoryCategory.INBOX, "same text", "agent")
    plan = _forged_plan(inbox.id, MemoryCategory.FACTS)

    result = triage_apply(store=store, plan=plan)

    assert result.applied == []
    assert result.skipped_collision == [inbox.id]
    assert result.to_dict()["skipped_collision"] == [inbox.id]
    assert store.get_item(existing.id) == existing
    kept = store.get_item(inbox.id)
    assert kept is not None and kept.category is MemoryCategory.INBOX


def test_triage_undo_collision_is_named(tmp_path: Path) -> None:
    store = CategorizedMemoryStore(tmp_path / "mem.db")
    inbox = store.add_item(MemoryCategory.INBOX, "same text", "agent")
    plan = _forged_plan(inbox.id, MemoryCategory.FACTS)
    applied = triage_apply(store=store, plan=plan, tx_id="tx-1")
    assert applied.applied == [inbox.id]
    # В inbox появилась запись с тем же fingerprint (исходный source).
    blocker = store.add_item(MemoryCategory.INBOX, "same text", "agent")

    result = triage_undo(store=store, tx_id="tx-1")

    assert result.restored == []
    assert result.skipped_collision == [inbox.id]
    assert result.to_dict()["skipped_collision"] == [inbox.id]
    assert store.get_item(blocker.id) == blocker
    kept = store.get_item(inbox.id)
    assert kept is not None and kept.category is MemoryCategory.FACTS


def test_triage_undo_restores_original_source_and_fingerprint(tmp_path: Path) -> None:
    """Slice 47: undo возвращает исходную идентичность записи."""
    store = CategorizedMemoryStore(tmp_path / "mem.db")
    inbox = store.add_item(MemoryCategory.INBOX, "fact text", "user")
    plan = _forged_plan(inbox.id, MemoryCategory.FACTS)
    triage_apply(store=store, plan=plan, tx_id="tx-2")
    result = triage_undo(store=store, tx_id="tx-2")
    assert result.restored == [inbox.id]
    restored = store.get_item(inbox.id)
    assert restored is not None
    assert restored.source == "user"
    assert restored.fingerprint == inbox.fingerprint
    again = store.add_item(MemoryCategory.INBOX, "fact text", "user")
    assert again.id == inbox.id


def test_triage_reapply_after_undo_can_undo_again(tmp_path: Path) -> None:
    store = CategorizedMemoryStore(tmp_path / "mem.db")
    inbox = store.add_item(MemoryCategory.INBOX, "fact text", "user")
    plan = _forged_plan(inbox.id, MemoryCategory.FACTS)
    triage_apply(store=store, plan=plan, tx_id="tx-1")
    triage_undo(store=store, tx_id="tx-1")
    triage_apply(store=store, plan=plan, tx_id="tx-2")
    result = triage_undo(store=store, tx_id="tx-2")
    assert result.restored == [inbox.id]


def test_categorized_bogus_source_rejected(tmp_path) -> None:
    import pytest

    store = CategorizedMemoryStore(tmp_path / "mem.db")
    with pytest.raises(ValueError):
        store.add_item(MemoryCategory.FACTS, "hello", "bogus")  # type: ignore[arg-type]


def test_triage_padded_tx_undo(tmp_path) -> None:
    from memory.triage import triage_undo

    store = CategorizedMemoryStore(tmp_path / "mem.db")
    item = store.add_item(MemoryCategory.INBOX, "fact: alpha", "agent")
    plan = triage_preview([item])
    result = triage_apply(store=store, plan=plan, tx_id=" tx-1 ")
    assert result.tx_id == "tx-1"
    assert triage_undo(store=store, tx_id=" tx-1 ").restored == [item.id]
