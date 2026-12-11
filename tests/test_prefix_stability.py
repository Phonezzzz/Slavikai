"""Slice 6: prefix stability measurement/construction on fixtures."""

from __future__ import annotations

import pytest

from llm.prefix_stability import (
    PrefixSegment,
    PrefixSnapshot,
    compare_prefixes,
    find_volatile_markers,
    order_for_prefix_stability,
    partition_stable_volatile,
    serialize_tool_schemas,
    tool_schemas_segment,
)
from llm.types import ToolSpec


def _snapshot(*segments: PrefixSegment) -> PrefixSnapshot:
    return PrefixSnapshot(segments=segments)


def _system(text: str = "SYSTEM") -> PrefixSegment:
    return PrefixSegment(name="system", kind="system", text=text, stable=True)


def _slot(name: str, text: str, *, stable: bool = False) -> PrefixSegment:
    return PrefixSegment(name=name, kind="memory_slot", text=text, stable=stable)


def _tools() -> list[ToolSpec]:
    return [
        ToolSpec(name="web", description="search", parameters_schema={"type": "object"}),
        ToolSpec(name="read_file", description="read", parameters_schema={"type": "object"}),
    ]


def test_identical_prefix_when_slots_unchanged() -> None:
    prev = _snapshot(_system(), _slot("canonical_memory", "SLOT-A"), tool_schemas_segment(_tools()))
    curr = _snapshot(_system(), _slot("canonical_memory", "SLOT-A"), tool_schemas_segment(_tools()))
    report = compare_prefixes(prev, curr)
    assert report.cause == "identical"
    assert report.common_prefix_chars == report.current_total_chars
    assert report.current_reuse_ratio == 1.0
    assert report.unit == "chars"
    assert report.divergence_segment is None


def test_append_only_history_growth_keeps_full_prefix() -> None:
    prev = _snapshot(_system(), PrefixSegment("history", "history", "user: hi"))
    curr = _snapshot(_system(), PrefixSegment("history", "history", "user: hi\nassistant: hello"))
    report = compare_prefixes(prev, curr)
    assert report.cause == "append_only"
    assert report.common_prefix_chars == report.previous_total_chars


def test_slot_change_diverges_at_slot_and_breaks_history_prefix() -> None:
    prev = _snapshot(
        _system(),
        _slot("canonical_memory", "SLOT-A"),
        PrefixSegment("history", "history", "HISTORY"),
    )
    curr = _snapshot(
        _system(),
        _slot("canonical_memory", "SLOT-B"),
        PrefixSegment("history", "history", "HISTORY"),
    )
    report = compare_prefixes(prev, curr)
    assert report.cause == "segment_changed"
    assert report.divergence_segment == "canonical_memory"
    assert report.divergence_kind == "memory_slot"
    assert report.common_prefix_chars == len("SYSTEM") + len("SLOT-")
    assert report.current_reuse_ratio < 1.0


def test_policy_append_at_end_is_append_only_but_policy_change_diverges() -> None:
    policy = PrefixSegment("web_search_policy", "policy", "POLICY", stable=True)
    prev = _snapshot(_system(), PrefixSegment("history", "history", "HISTORY"))
    appended = _snapshot(_system(), PrefixSegment("history", "history", "HISTORY"), policy)
    assert compare_prefixes(prev, appended).cause == "append_only"

    changed = _snapshot(
        _system(),
        PrefixSegment("history", "history", "HISTORY"),
        PrefixSegment("web_search_policy", "policy", "OTHER-POLICY", stable=True),
    )
    report = compare_prefixes(appended, changed)
    assert report.cause == "segment_changed"
    assert report.divergence_segment == "web_search_policy"


def test_segment_added_removed_and_reordered_classified() -> None:
    prev = _snapshot(_system(), _slot("prefs", "PREFS"))
    added = _snapshot(_system(), _slot("feedback", "HINT"), _slot("prefs", "PREFS"))
    assert compare_prefixes(prev, added).cause == "segment_added"
    assert compare_prefixes(added, prev).cause == "segment_removed"

    reordered = _snapshot(_slot("prefs", "PREFS"), _system())
    assert compare_prefixes(prev, reordered).cause == "segment_reordered"


def test_tool_schemas_deterministic_and_order_sensitive_as_sent() -> None:
    tools = _tools()
    assert serialize_tool_schemas(tools) == serialize_tool_schemas(list(tools))
    prev = _snapshot(_system(), tool_schemas_segment(tools))
    curr = _snapshot(_system(), tool_schemas_segment(list(reversed(tools))))
    report = compare_prefixes(prev, curr)
    assert report.cause == "tool_order_changed"
    assert report.divergence_kind == "tool_schemas"
    assert serialize_tool_schemas(tools, sort_by_name=True) == serialize_tool_schemas(
        list(reversed(tools)), sort_by_name=True
    )
    sorted_prev = _snapshot(_system(), tool_schemas_segment(tools, sort_by_name=True))
    sorted_curr = _snapshot(
        _system(), tool_schemas_segment(list(reversed(tools)), sort_by_name=True)
    )
    assert compare_prefixes(sorted_prev, sorted_curr).cause == "identical"


def test_tool_schema_key_order_does_not_break_prefix() -> None:
    a = [
        ToolSpec(
            name="t",
            description="d",
            parameters_schema={"type": "object", "properties": {}},
        )
    ]
    b = [
        ToolSpec(
            name="t",
            description="d",
            parameters_schema={"properties": {}, "type": "object"},
        )
    ]
    assert serialize_tool_schemas(a) == serialize_tool_schemas(b)
    assert serialize_tool_schemas(None) == ""
    assert serialize_tool_schemas([]) == ""


def test_timestamp_in_changed_slot_flagged_as_volatile_marker() -> None:
    prev = _snapshot(_system(), _slot("legacy_notes", "note 2026-12-11T10:00:00+00:00"))
    curr = _snapshot(_system(), _slot("legacy_notes", "note 2026-12-11T11:00:00+00:00"))
    report = compare_prefixes(prev, curr)
    assert report.cause == "segment_changed"
    assert report.volatile_markers == ("iso_timestamp",)
    assert find_volatile_markers("plain text") == ()
    assert find_volatile_markers("on 2026-12-11") == ("iso_date",)


def test_order_for_prefix_stability_puts_stable_first_preserving_groups() -> None:
    segments = [
        _slot("canonical_memory", "VOLATILE"),
        _system(),
        _slot("prefs", "STABLE-SLOT", stable=True),
        PrefixSegment("history", "history", "HISTORY"),
        tool_schemas_segment(_tools(), sort_by_name=True),
    ]
    ordered = order_for_prefix_stability(segments)
    assert [s.name for s in ordered] == [
        "system",
        "prefs",
        "tool_schemas",
        "canonical_memory",
        "history",
    ]
    stable, volatile = partition_stable_volatile(segments)
    assert [s.name for s in stable] == ["system", "prefs", "tool_schemas"]
    assert [s.name for s in volatile] == ["canonical_memory", "history"]
    before = PrefixSnapshot(segments=ordered)
    changed = PrefixSnapshot(
        segments=order_for_prefix_stability(
            [
                _slot("canonical_memory", "CHANGED"),
                _system(),
                _slot("prefs", "STABLE-SLOT", stable=True),
                PrefixSegment("history", "history", "HISTORY"),
                tool_schemas_segment(_tools(), sort_by_name=True),
            ]
        )
    )
    report = compare_prefixes(before, changed)
    stable_chars = sum(len(s.text) for s in stable)
    assert report.common_prefix_chars == stable_chars


def test_segment_validation() -> None:
    with pytest.raises(ValueError):
        PrefixSegment(name=" ", kind="system", text="x")
    with pytest.raises(ValueError):
        PrefixSegment(name="x", kind="bogus", text="x")  # type: ignore[arg-type]


def test_slot_removed_before_tool_schemas_is_segment_removed() -> None:
    prev = _snapshot(_system(), _slot("memory", "MEMORY"), tool_schemas_segment(_tools()))
    curr = _snapshot(_system(), tool_schemas_segment(_tools()))
    report = compare_prefixes(prev, curr)
    assert report.cause == "segment_removed"
    assert report.divergence_segment == "memory"
    added = compare_prefixes(curr, prev)
    assert added.cause == "segment_added"
    assert added.divergence_segment == "memory"
