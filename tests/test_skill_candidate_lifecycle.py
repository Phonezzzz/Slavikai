from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from core.skills.candidates import (
    CandidateDraft,
    SkillCandidateWriter,
    sanitize_text,
    suggest_patterns,
)


def _draft(title: str) -> CandidateDraft:
    return CandidateDraft(
        title=title,
        reason="repeated request",
        requests=[title],
        patterns=[title],
        entrypoints=[],
        expected_behavior=[],
        risk="low",
    )


def test_candidate_cap_is_exact_not_max_plus_one(tmp_path: Path) -> None:
    now = datetime(2026, 12, 12, tzinfo=UTC)
    writer = SkillCandidateWriter(
        tmp_path,
        now=lambda: now,
        max_candidates=2,
        ttl_days=30,
        cooldown_seconds=1,
    )
    for index in range(5):
        path = writer.write_once(f"key-{index}", _draft(f"candidate {index}"))
        assert path is not None
        # Age each file so cleanup ordering is deterministic.
        stamp = (now + timedelta(seconds=index)).timestamp()
        os.utime(path, (stamp, stamp))

    assert len(list(tmp_path.glob("*.md"))) == 2
    assert len(list((tmp_path / "_archive").glob("*.md"))) == 3


def test_cooldown_is_anchored_to_existing_file_not_extended(
    tmp_path: Path,
) -> None:
    start = datetime(2026, 12, 12, tzinfo=UTC)
    clock = {"now": start}
    writer = SkillCandidateWriter(
        tmp_path,
        now=lambda: clock["now"],
        max_candidates=10,
        ttl_days=30,
        cooldown_seconds=100,
    )
    first = writer.write_once("key-a", _draft("same candidate"))
    assert first is not None
    os.utime(first, (start.timestamp(), start.timestamp()))

    # A fresh writer (restart) sees the file on disk; checking during
    # cooldown must not push the deadline out.
    restarted = SkillCandidateWriter(
        tmp_path,
        now=lambda: clock["now"],
        max_candidates=10,
        ttl_days=30,
        cooldown_seconds=100,
    )
    clock["now"] = start + timedelta(seconds=90)
    assert restarted.write_once("key-b", _draft("same candidate")) is None
    clock["now"] = start + timedelta(seconds=101)
    assert restarted.write_once("key-c", _draft("same candidate")) is not None


def test_suggest_patterns_non_positive_limit() -> None:
    assert suggest_patterns("deploy the service", limit=0) == []
    assert suggest_patterns("deploy the service", limit=-1) == []


def test_sanitize_text_negative_max_length() -> None:
    with pytest.raises(ValueError, match="max_length"):
        sanitize_text("hello", max_length=-1)
    assert sanitize_text("hello", max_length=0) == "..."
