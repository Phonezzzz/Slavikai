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
    start = datetime(2026, 12, 12, tzinfo=UTC)
    clock = {"now": start}
    writer = SkillCandidateWriter(
        tmp_path,
        now=lambda: clock["now"],
        max_candidates=2,
        ttl_days=30,
        cooldown_seconds=1,
    )
    for index in range(5):
        clock["now"] = start + timedelta(seconds=index * 10)
        path = writer.write_once(f"key-{index}", _draft(f"candidate {index}"))
        assert path is not None
        # Age each file so cleanup ordering is deterministic.
        stamp = clock["now"].timestamp()
        os.utime(path, (stamp, stamp))

    assert len(list(tmp_path.glob("*.md"))) == 2
    assert len(list((tmp_path / "_archive").glob("*.md"))) == 2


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


def test_archive_is_bounded_not_unbounded_retention(tmp_path: Path) -> None:
    start = datetime(2026, 12, 12, tzinfo=UTC)
    clock = {"now": start}
    writer = SkillCandidateWriter(
        tmp_path,
        now=lambda: clock["now"],
        max_candidates=3,
        ttl_days=30,
        cooldown_seconds=1,
    )
    for index in range(30):
        # Advance past the cooldown each write so archived drafts are
        # expired evidence and count pruning applies.
        clock["now"] = start + timedelta(seconds=index * 10)
        path = writer.write_once(f"key-{index}", _draft(f"candidate {index}"))
        assert path is not None
        stamp = clock["now"].timestamp()
        os.utime(path, (stamp, stamp))

    assert len(list(tmp_path.glob("*.md"))) == 3
    # Archive keeps only the newest max_candidates drafts: total
    # retained files are bounded, disk use does not grow per write.
    assert len(list((tmp_path / "_archive").glob("*.md"))) == 3


def test_writer_registries_are_bounded_retention_window(tmp_path: Path) -> None:
    now = datetime(2026, 12, 12, tzinfo=UTC)
    writer = SkillCandidateWriter(
        tmp_path,
        now=lambda: now,
        max_candidates=3,
        ttl_days=30,
        cooldown_seconds=3600,
    )
    for index in range(30):
        assert writer.write_once(f"key-{index}", _draft(f"candidate {index}")) is not None

    assert len(writer._created_keys) == 3
    # Fingerprints are bounded by the cooldown window, not by count:
    # evicting an active one would disable its cooldown.
    assert len(writer._recent_fingerprints) == 30
    # The newest key is still remembered inside the window.
    assert writer.write_once("key-29", _draft("candidate 29")) is None
    # An evicted key is still blocked by the active fingerprint
    # cooldown even though its file already left the live directory.
    assert writer.write_once("key-0", _draft("candidate 0")) is None


def test_expired_fingerprints_are_pruned(tmp_path: Path) -> None:
    start = datetime(2026, 12, 12, tzinfo=UTC)
    clock = {"now": start}
    writer = SkillCandidateWriter(
        tmp_path,
        now=lambda: clock["now"],
        max_candidates=10,
        ttl_days=30,
        cooldown_seconds=100,
    )
    assert writer.write_once("key-a", _draft("first candidate")) is not None
    assert len(writer._recent_fingerprints) == 1

    clock["now"] = start + timedelta(seconds=101)
    assert writer.write_once("key-b", _draft("second candidate")) is not None
    # Only the fresh fingerprint remains; the expired one was pruned
    # instead of being retained for the life of the process.
    assert len(writer._recent_fingerprints) == 1


def test_cooldown_survives_overflow_and_restart_via_archive(tmp_path: Path) -> None:
    start = datetime(2026, 12, 12, tzinfo=UTC)
    writer = SkillCandidateWriter(
        tmp_path,
        now=lambda: start,
        max_candidates=1,
        ttl_days=30,
        cooldown_seconds=3600,
    )
    first = writer.write_once("a", _draft("candidate a"))
    assert first is not None
    os.utime(first, (start.timestamp(), start.timestamp()))
    assert writer.write_once("b", _draft("candidate b")) is not None
    # candidate a was archived by overflow; its cooldown still holds
    # in-process and, via the archived file, after a restart.
    assert writer.write_once("a-again", _draft("candidate a")) is None
    restarted = SkillCandidateWriter(
        tmp_path,
        now=lambda: start,
        max_candidates=1,
        ttl_days=30,
        cooldown_seconds=3600,
    )
    assert restarted.write_once("a-restart", _draft("candidate a")) is None


def test_foreign_markdown_is_not_managed_by_retention(tmp_path: Path) -> None:
    start = datetime(2026, 12, 12, tzinfo=UTC)
    archive = tmp_path / "_archive"
    archive.mkdir()
    old = (start - timedelta(days=90)).timestamp()
    foreign_live = tmp_path / "my-notes.md"
    foreign_live.write_text("# mine\n", encoding="utf-8")
    os.utime(foreign_live, (old, old))
    foreign_archive = []
    for index in range(5):
        path = archive / f"foreign-{index}.md"
        path.write_text("# foreign\n", encoding="utf-8")
        os.utime(path, (old + index, old + index))
        foreign_archive.append(path)
    writer = SkillCandidateWriter(
        tmp_path,
        now=lambda: start,
        max_candidates=2,
        ttl_days=30,
        cooldown_seconds=1,
    )
    assert writer.write_once("key", _draft("new candidate")) is not None
    # Foreign files are not the writer's retention domain: the old
    # live note is not archived away and archived foreign files are
    # not pruned to the candidate cap.
    assert foreign_live.read_text(encoding="utf-8") == "# mine\n"
    assert all(path.exists() for path in foreign_archive)


def test_cooldown_scan_reads_only_fresh_own_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import core.skills.candidates as candidates_module

    start = datetime(2026, 12, 12, tzinfo=UTC)
    archive = tmp_path / "_archive"
    archive.mkdir()
    draft = _draft("bounded candidate")
    fingerprint = candidates_module._fingerprint(draft)  # noqa: SLF001
    # Expired own-shaped evidence with a matching name prefix must be
    # dropped by mtime without being read.
    expired = archive / f"20260101_000000_bounded-candidate_0123abcd_{fingerprint[:8]}.md"
    expired.write_text(f"---\nfingerprint: {fingerprint}\n---\n", encoding="utf-8")
    old = (start - timedelta(days=90)).timestamp()
    os.utime(expired, (old, old))
    # Fresh foreign files are never cooldown evidence, even with a
    # matching front-matter fingerprint.
    for index in range(20):
        foreign = archive / f"foreign-{index}.md"
        foreign.write_text(f"---\nfingerprint: {fingerprint}\n---\n", encoding="utf-8")
        os.utime(foreign, (start.timestamp(), start.timestamp()))
    reads: list[Path] = []
    original = candidates_module._read_fingerprint  # noqa: SLF001

    def counting(path: Path) -> str | None:
        reads.append(path)
        return original(path)

    monkeypatch.setattr(candidates_module, "_read_fingerprint", counting)
    writer = SkillCandidateWriter(
        tmp_path,
        now=lambda: start,
        max_candidates=3,
        ttl_days=30,
        cooldown_seconds=3600,
    )
    assert writer.write_once("key", draft) is not None
    assert reads == []


def test_cooldown_scan_caps_fingerprint_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import core.skills.candidates as candidates_module

    start = datetime(2026, 12, 12, tzinfo=UTC)
    archive = tmp_path / "_archive"
    archive.mkdir()
    draft = _draft("capped candidate")
    fingerprint = candidates_module._fingerprint(draft)  # noqa: SLF001
    # Many fresh own-shaped files share the name prefix but carry a
    # different full fingerprint: reads stay within the retention
    # bound (2 * max_candidates) instead of scaling with the flood.
    for index in range(50):
        path = archive / f"20261212_000000_capped_{index:08x}_{fingerprint[:8]}.md"
        path.write_text("---\nfingerprint: deadbeef\n---\n", encoding="utf-8")
        stamp = start.timestamp() + index
        os.utime(path, (stamp, stamp))
    reads: list[Path] = []
    original = candidates_module._read_fingerprint  # noqa: SLF001

    def counting(path: Path) -> str | None:
        reads.append(path)
        return original(path)

    monkeypatch.setattr(candidates_module, "_read_fingerprint", counting)
    writer = SkillCandidateWriter(
        tmp_path,
        now=lambda: start + timedelta(seconds=100),
        max_candidates=2,
        ttl_days=30,
        cooldown_seconds=3600,
    )
    assert writer.write_once("key", draft) is not None
    assert len(reads) <= 4
