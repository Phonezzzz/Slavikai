"""Bounded session/folder timestamps: persisted stamps return whole
in every session/folder list and export. Message and artifact
created_at were capped at 64 chars, but session created_at/
updated_at/output_updated_at and folder created_at/updated_at were
not, so a transfer import could persist a megabyte created_at and
echo it forever. The cap mirrors the message/artifact bound; an
oversize stamp that names an instant is canonicalized to that same
instant (TTL/sort semantics preserved), oversize garbage falls back
per field. Transfer-parse, hub import and restore all obey it.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from server.http.common.session_transfer import _parse_imported_session
from server.ui_hub import MAX_TIMESTAMP_CHARS, UIHub
from server.ui_session_storage import (
    InMemoryUISessionStorage,
    PersistedFolder,
    PersistedSession,
)

OWNER = "owner@example.com"
EPOCH = datetime.fromtimestamp(0, tz=UTC).isoformat()
GARBAGE = "2026-01-01T00:00:00+00:00" + "x" * 100_000


def _recent() -> str:
    return (datetime.now(UTC) - timedelta(hours=1)).isoformat()


def _persisted(
    *,
    created_at: str,
    updated_at: str,
    output_updated_at: str | None = None,
) -> PersistedSession:
    return PersistedSession(
        session_id="s1",
        principal_id=OWNER,
        created_at=created_at,
        updated_at=updated_at,
        status="ok",
        decision=None,
        messages=[],
        output_text="final",
        output_updated_at=output_updated_at,
    )


def _parse(raw: dict[str, object], report: dict[str, int]) -> PersistedSession:
    parsed = _parse_imported_session(
        raw,
        principal_id=OWNER,
        normalize_policy_profile_fn=lambda _v: "sandbox",
        normalize_tools_state_payload_fn=lambda _v: None,
        normalize_mode_value_fn=lambda _v: "ask",
        normalize_plan_payload_fn=lambda _v: None,
        normalize_task_payload_fn=lambda _v: None,
        normalize_auto_state_fn=lambda _v: None,
        sanitization_report=report,
    )
    assert parsed is not None
    return parsed


def test_transfer_parse_resets_oversize_session_stamps_and_reports() -> None:
    report: dict[str, int] = {}
    parsed = _parse(
        {"session_id": "s1", "created_at": GARBAGE, "updated_at": GARBAGE, "messages": []},
        report,
    )
    assert len(parsed.created_at) <= MAX_TIMESTAMP_CHARS
    assert len(parsed.updated_at) <= MAX_TIMESTAMP_CHARS
    # Reset like missing stamps: created is fresh, updated follows it.
    assert parsed.updated_at == parsed.created_at
    assert report == {"oversize_timestamps_reset": 2}


def test_transfer_parse_keeps_at_cap_and_normal_stamps() -> None:
    report: dict[str, int] = {}
    at_cap = "2026-01-01T00:00:00." + "1" * 38 + "+00:00"
    assert len(at_cap) == MAX_TIMESTAMP_CHARS
    parsed = _parse(
        {"session_id": "s1", "created_at": at_cap, "updated_at": _recent(), "messages": []},
        report,
    )
    assert parsed.created_at == at_cap
    assert report == {}


def test_hub_import_bounds_created_and_output_stamps() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        await hub.import_sessions(
            [_persisted(created_at=GARBAGE, updated_at=GARBAGE, output_updated_at=GARBAGE)],
            principal_id=OWNER,
        )
        exported = await hub.export_sessions(OWNER)
        assert len(exported[0].created_at) <= MAX_TIMESTAMP_CHARS
        assert exported[0].output_updated_at is None
        listed = await hub.list_sessions(OWNER)
        assert len(listed[0]["created_at"]) <= MAX_TIMESTAMP_CHARS

    asyncio.run(run())


def test_restore_bounds_session_and_folder_stamps() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        recent = _recent()
        storage.save_session(
            _persisted(created_at=GARBAGE, updated_at=recent, output_updated_at=GARBAGE)
        )
        storage.save_folder(
            PersistedFolder(
                folder_id="f1",
                name="Folder",
                created_at=GARBAGE,
                updated_at=GARBAGE,
                principal_id=OWNER,
            )
        )
        hub = UIHub(storage=storage)
        exported = await hub.export_sessions(OWNER)
        # Oversize garbage created_at falls back to the bounded updated_at.
        assert exported[0].created_at == recent
        assert exported[0].updated_at == recent
        assert exported[0].output_updated_at is None
        folders = await hub.list_folders(OWNER)
        assert folders[0]["created_at"] == EPOCH
        assert folders[0]["updated_at"] == EPOCH

    asyncio.run(run())


def test_restore_oversize_valid_instant_canonicalizes_same_instant() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        # Valid ISO past the cap only through fractional digits, in a
        # non-UTC offset: the instant must survive, bounded.
        base = datetime.now(UTC) - timedelta(hours=2)
        long_stamp = base.strftime("%Y-%m-%dT%H:%M:%S.") + "123456" + "7" * 100_000 + "+00:00"
        storage.save_session(
            _persisted(created_at=long_stamp, updated_at=long_stamp, output_updated_at=long_stamp)
        )
        hub = UIHub(storage=storage)
        exported = await hub.export_sessions(OWNER)
        for stamp in (
            exported[0].created_at,
            exported[0].updated_at,
            exported[0].output_updated_at,
        ):
            assert stamp is not None
            assert len(stamp) <= MAX_TIMESTAMP_CHARS
            assert datetime.fromisoformat(stamp) == base.replace(microsecond=123456)

    asyncio.run(run())


def test_restore_oversize_garbage_updated_at_still_prunes_by_ttl() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        storage.save_session(_persisted(created_at=GARBAGE, updated_at=GARBAGE))
        hub = UIHub(storage=storage)
        # Garbage updated_at parsed as epoch before the bound and the
        # session pruned on list; the fallback keeps that meaning
        # instead of resurrecting the session with a fresh stamp.
        assert await hub.list_sessions(OWNER) == []
        assert await hub.export_sessions(OWNER) == []

    asyncio.run(run())


def test_restore_normal_stamps_unchanged() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        recent = _recent()
        storage.save_session(
            _persisted(created_at=recent, updated_at=recent, output_updated_at=recent)
        )
        storage.save_folder(
            PersistedFolder(
                folder_id="f1",
                name="Folder",
                created_at=recent,
                updated_at=recent,
                principal_id=OWNER,
            )
        )
        hub = UIHub(storage=storage)
        exported = await hub.export_sessions(OWNER)
        assert exported[0].created_at == recent
        assert exported[0].updated_at == recent
        assert exported[0].output_updated_at == recent
        folders = await hub.list_folders(OWNER)
        assert folders[0]["created_at"] == recent
        assert folders[0]["updated_at"] == recent

    asyncio.run(run())


def test_restore_range_edge_oversize_stamp_falls_back_not_crashes() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        recent = _recent()
        # Parses, but the UTC conversion leaves the datetime range:
        # restore must apply the fallback, not crash hub creation.
        edge = "0001-01-01T00:00:00." + "0" * 65 + "+01:00"
        storage.save_session(_persisted(created_at=edge, updated_at=recent, output_updated_at=edge))
        hub = UIHub(storage=storage)
        exported = await hub.export_sessions(OWNER)
        assert exported[0].created_at == recent
        assert exported[0].output_updated_at is None

    asyncio.run(run())


def test_list_sessions_mixed_naive_and_canonicalized_stamps_sort() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        base = datetime.now(UTC) - timedelta(hours=1)
        naive = base.replace(tzinfo=None).isoformat()
        long_naive = (
            (base + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S.") + "123456" + "7" * 100_000
        )
        storage.save_session(
            PersistedSession(
                session_id="naive",
                principal_id=OWNER,
                created_at=naive,
                updated_at=naive,
                status="ok",
                decision=None,
                messages=[],
            )
        )
        storage.save_session(
            PersistedSession(
                session_id="long",
                principal_id=OWNER,
                created_at=long_naive,
                updated_at=long_naive,
                status="ok",
                decision=None,
                messages=[],
            )
        )
        hub = UIHub(storage=storage)
        listed = await hub.list_sessions(OWNER)
        assert [item["session_id"] for item in listed] == ["long", "naive"]

    asyncio.run(run())


def test_transfer_parse_canonicalizes_oversize_valid_stamp() -> None:
    report: dict[str, int] = {}
    long_stamp = "2020-01-02T03:04:05." + "0" * 65 + "+05:00"
    parsed = _parse(
        {"session_id": "s1", "created_at": long_stamp, "updated_at": long_stamp, "messages": []},
        report,
    )
    # Same instant in UTC, not reset to now, and no sanitization note.
    assert parsed.created_at == "2020-01-01T22:04:05+00:00"
    assert parsed.updated_at == "2020-01-01T22:04:05+00:00"
    assert report == {}


def test_list_folders_mixed_offset_and_canonicalized_stamps_sort() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        # Older folder, bounded stamp in a +05:00 offset (11:00 UTC).
        storage.save_folder(
            PersistedFolder(
                folder_id="older",
                name="Older",
                created_at="2026-01-01T16:00:00+05:00",
                updated_at="2026-01-01T16:00:00+05:00",
                principal_id=OWNER,
            )
        )
        # Newer folder, oversize stamp in the same offset (12:00 UTC),
        # canonicalized to UTC on restore: string sort would invert.
        long_stamp = "2026-01-01T17:00:00." + "0" * 65 + "+05:00"
        storage.save_folder(
            PersistedFolder(
                folder_id="newer",
                name="Newer",
                created_at=long_stamp,
                updated_at=long_stamp,
                principal_id=OWNER,
            )
        )
        hub = UIHub(storage=storage)
        folders = await hub.list_folders(OWNER)
        assert [item["folder_id"] for item in folders] == ["newer", "older"]

    asyncio.run(run())
