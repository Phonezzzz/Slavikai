from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from shared.models import JSONValue


def _artifact(
    artifact_id: str = "art-1",
    content: str = "final",
    *,
    version: int | None = None,
) -> dict[str, JSONValue]:
    record: dict[str, JSONValue] = {
        "id": artifact_id,
        "kind": "output",
        "artifact_kind": "file",
        "title": "result.txt",
        "content": content,
        "file_name": "result.txt",
        "file_ext": "txt",
        "language": "txt",
        "file_content": content,
        "created_at": "2026-12-14T00:00:00+00:00",
        "display_target": "canvas",
    }
    if version is not None:
        record["version"] = version
    return record


def _queued(queue: asyncio.Queue[dict[str, JSONValue]]) -> list[dict[str, JSONValue]]:
    events: list[dict[str, JSONValue]] = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


def test_artifact_append_is_idempotent_and_publishes_must_deliver_once() -> None:
    async def run() -> None:
        hub = UIHub()
        await hub.get_or_create_session("s1", principal_id="legacy")
        queue = await hub.subscribe("s1")
        first = await hub.append_session_artifact("s1", _artifact())
        second = await hub.append_session_artifact("s1", _artifact())
        assert first["version"] == 1
        assert isinstance(first["content_digest"], str) and len(first["content_digest"]) == 64
        assert second == first
        stored = await hub.get_session_artifacts("s1")
        assert stored == [first]
        events = [e for e in _queued(queue) if e["type"] == "artifact.append"]
        assert len(events) == 1
        assert events[0]["payload"]["artifact"] == first  # type: ignore[index]

    asyncio.run(run())


def test_artifact_same_id_new_content_bumps_version_and_stale_replay_is_suppressed() -> None:
    async def run() -> None:
        hub = UIHub()
        await hub.get_or_create_session("s1", principal_id="legacy")
        queue = await hub.subscribe("s1")
        v1 = await hub.append_session_artifact("s1", _artifact(content="one"))
        v2 = await hub.append_session_artifact("s1", _artifact(content="two"))
        assert v2["version"] == 2
        assert v2["content_digest"] != v1["content_digest"]
        # Exact replay of the superseded v1 payload must not roll back.
        replay = await hub.append_session_artifact("s1", dict(v1))
        assert replay == v2
        assert await hub.get_session_artifacts("s1") == [v2]
        events = [e for e in _queued(queue) if e["type"] == "artifact.append"]
        assert len(events) == 2

    asyncio.run(run())


def test_artifact_retention_keeps_newest_100_and_publishes_removed() -> None:
    async def run() -> None:
        hub = UIHub()
        await hub.get_or_create_session("s1", principal_id="legacy")
        queue = await hub.subscribe("s1")
        for index in range(105):
            await hub.append_session_artifact(
                "s1", _artifact(f"art-{index}", content=f"content-{index}")
            )
        stored = await hub.get_session_artifacts("s1")
        assert stored is not None
        assert [item["id"] for item in stored] == [f"art-{i}" for i in range(5, 105)]
        removed = [e for e in _queued(queue) if e["type"] == "artifacts.removed"]
        removed_ids = [
            artifact_id
            for event in removed
            for artifact_id in event["payload"]["artifact_ids"]  # type: ignore[index,union-attr]
        ]
        assert removed_ids == [f"art-{i}" for i in range(5)]

    asyncio.run(run())


def test_artifact_append_rolls_back_when_persist_fails() -> None:
    async def run() -> None:
        class FlakyStorage(InMemoryUISessionStorage):
            fail_next_save = False

            def save_session(self, session, **kwargs) -> None:  # type: ignore[no-untyped-def]
                if self.fail_next_save:
                    self.fail_next_save = False
                    raise OSError("disk full")
                super().save_session(session, **kwargs)

        storage = FlakyStorage()
        hub = UIHub(storage=storage)
        await hub.get_or_create_session("s1", principal_id="legacy")
        queue = await hub.subscribe("s1")
        storage.fail_next_save = True
        with pytest.raises(OSError):
            await hub.append_session_artifact("s1", _artifact())
        assert await hub.get_session_artifacts("s1") == []
        assert [e for e in _queued(queue) if e["type"] == "artifact.append"] == []
        await hub.append_session_artifact("s1", _artifact())
        assert len(await hub.get_session_artifacts("s1") or []) == 1
        assert len([e for e in _queued(queue) if e["type"] == "artifact.append"]) == 1

    asyncio.run(run())


def test_artifact_restore_normalizes_legacy_duplicates_and_invalid() -> None:
    storage = InMemoryUISessionStorage()
    storage.save_session(
        PersistedSession(
            session_id="s1",
            principal_id="legacy",
            created_at="2026-12-14T00:00:00+00:00",
            updated_at="2026-12-14T00:00:00+00:00",
            status="ok",
            decision=None,
            messages=[],
            artifacts=[
                _artifact(content="old"),
                {"id": "", "kind": "output", "content": "junk"},
                {"kind": "output", "content": "no id"},
                _artifact(content="new", version=3),
                _artifact("art-2", content="other"),
            ],
        )
    )
    hub = UIHub(storage=storage)

    async def run() -> None:
        stored = await hub.get_session_artifacts("s1")
        assert stored is not None
        assert [(item["id"], item["version"], item["content"]) for item in stored] == [
            ("art-1", 3, "new"),
            ("art-2", 1, "other"),
        ]
        assert all(isinstance(item["content_digest"], str) for item in stored)

    asyncio.run(run())


def test_artifact_export_import_roundtrip_preserves_identity_version() -> None:
    from server.http_api import _parse_imported_session, _serialize_persisted_session

    exported = _serialize_persisted_session(
        PersistedSession(
            session_id="s1",
            principal_id="legacy",
            created_at="2026-12-14T00:00:00+00:00",
            updated_at="2026-12-14T00:00:00+00:00",
            status="ok",
            decision=None,
            messages=[],
            artifacts=[_artifact(content="old"), _artifact(content="new", version=2)],
        )
    )
    assert exported["artifacts"]
    imported = _parse_imported_session(exported, principal_id="legacy")
    assert imported is not None
    assert [(item["id"], item["version"], item["content"]) for item in imported.artifacts] == [
        ("art-1", 2, "new")
    ]


def test_artifact_builder_emits_version_and_digest() -> None:
    from server.http.common.ui_artifacts import _build_output_artifacts

    artifacts = _build_output_artifacts(
        response_text="```result.txt\nhello\n```",
        display_target="canvas",
        files_from_tools=[],
    )
    assert artifacts
    for artifact in artifacts:
        assert artifact["version"] == 1
        assert isinstance(artifact["content_digest"], str)
        assert len(artifact["content_digest"]) == 64


def test_artifact_append_survives_subscriber_overflow() -> None:
    async def run() -> None:
        hub = UIHub(subscriber_queue_maxsize=2, subscriber_drop_policy="coalesce_deltas")
        await hub.get_or_create_session("s1", principal_id="legacy")
        queue = await hub.subscribe("s1")
        for index in range(2):
            await hub.publish(
                "s1",
                {
                    "type": "chat.stream.delta",
                    "payload": {
                        "session_id": "s1",
                        "stream_id": "stream-1",
                        "delta": str(index),
                        "lane": "chat",
                    },
                },
            )
        await hub.append_session_artifact("s1", _artifact())
        types = [event["type"] for event in _queued(queue)]
        assert "artifact.append" in types

    asyncio.run(run())


def test_chat_send_idempotent_replay_refreshes_artifacts_from_current_projection() -> None:
    """DOT P2 on #377: a stored chat/send payload must not resurrect a
    stale artifact list over the tab's current one."""
    from tests.ui_api.fakes import (
        StreamNamedFileArtifactsAgent,
        _create_client,
        _select_local_model,
    )

    async def run() -> None:
        client = await _create_client(StreamNamedFileArtifactsAgent())
        try:
            status_payload = await (await client.get("/ui/api/status")).json()
            session_id = status_payload["session_id"]
            await _select_local_model(client, session_id)
            headers = {
                "X-Slavik-Session": session_id,
                "Idempotency-Key": "artifact-replay-1",
            }
            body = {"content": "napiši mini app clock.py celikom"}
            first = await client.post("/ui/api/chat/send", json=body, headers=headers)
            assert first.status == 200, await first.text()
            first_payload = await first.json()
            first_ids = [item["id"] for item in first_payload["artifacts"]]
            assert first_ids

            hub = client.app["ui_hub"]
            # A newer final lands after the stored response; retention
            # then trims the original artifact out of the projection.
            for index in range(100):
                await hub.append_session_artifact(
                    session_id, _artifact(f"later-{index}", content=f"later-{index}")
                )
            current = await hub.get_session_artifacts(session_id)
            assert current is not None
            assert first_ids[0] not in [item["id"] for item in current]

            replay = await client.post("/ui/api/chat/send", json=body, headers=headers)
            assert replay.status == 200, await replay.text()
            replay_payload = await replay.json()
            assert [item["id"] for item in replay_payload["artifacts"]] == [
                item["id"] for item in current
            ]
            # The stored display pointed at the trimmed artifact: the
            # replay must not reopen a canvas that no longer exists.
            assert replay_payload["display"]["artifact_id"] is None
            assert replay_payload["display"]["target"] == "chat"
        finally:
            await client.close()

    asyncio.run(run())


async def _fill_past_retention(hub: UIHub, count: int = 105) -> None:
    for index in range(count):
        await hub.append_session_artifact(
            "s1", _artifact(f"art-{index}", content=f"content-{index}")
        )


def test_evicted_artifact_replay_is_suppressed_by_tombstone() -> None:
    async def run() -> None:
        hub = UIHub()
        await hub.get_or_create_session("s1", principal_id="legacy")
        queue = await hub.subscribe("s1")
        await _fill_past_retention(hub)
        _queued(queue)
        live_before = await hub.get_session_artifacts("s1")
        # Exact replay of the evicted delivery (same id/version/digest):
        # no resurrection, no eviction of a live record, no event.
        replay = await hub.append_session_artifact("s1", _artifact("art-0", content="content-0"))
        assert replay["id"] == "art-0"
        assert replay["version"] == 1
        assert replay["removed"] is True
        assert await hub.get_session_artifacts("s1") == live_before
        assert _queued(queue) == []
        # Equal version with different content mirrors the live merge:
        # a new delivery under the same identity, adopted at the next
        # version and retiring the tombstone.
        adopted = await hub.append_session_artifact(
            "s1", _artifact("art-1", content="rewritten", version=1)
        )
        assert adopted["version"] == 2
        assert adopted["content"] == "rewritten"
        live = await hub.get_session_artifacts("s1")
        assert live is not None
        assert live[-1]["id"] == "art-1"
        # Its adoption evicted the then-oldest live record (art-5),
        # which is now tombstoned in turn.
        replay5 = await hub.append_session_artifact("s1", _artifact("art-5", content="content-5"))
        assert replay5["removed"] is True

    asyncio.run(run())


def test_evicted_artifact_newer_version_is_adopted_and_retires_tombstone() -> None:
    async def run() -> None:
        hub = UIHub()
        await hub.get_or_create_session("s1", principal_id="legacy")
        queue = await hub.subscribe("s1")
        # art-0 reaches version 3 before eviction.
        await hub.append_session_artifact("s1", _artifact("art-0", content="one"))
        await hub.append_session_artifact("s1", _artifact("art-0", content="two", version=2))
        v3 = await hub.append_session_artifact("s1", _artifact("art-0", content="three", version=3))
        assert v3["version"] == 3
        for index in range(1, 101):
            await hub.append_session_artifact(
                "s1", _artifact(f"art-{index}", content=f"content-{index}")
            )
        _queued(queue)
        # Same and older versions stay suppressed against the v3 tombstone.
        for version, content in ((3, "three"), (2, "two"), (1, "one")):
            replay = await hub.append_session_artifact(
                "s1", _artifact("art-0", content=content, version=version)
            )
            assert replay["removed"] is True
            assert replay["version"] == 3
        assert _queued(queue) == []
        # A genuinely newer version is a new delivery: adopted as-is,
        # published, and the tombstone is retired.
        v4 = await hub.append_session_artifact("s1", _artifact("art-0", content="four", version=4))
        assert v4["version"] == 4
        assert v4["content"] == "four"
        events = [e for e in _queued(queue) if e["type"] == "artifact.append"]
        assert len(events) == 1
        # Now live again: the v3 replay is suppressed by the live merge.
        replay = await hub.append_session_artifact("s1", dict(v3))
        assert replay == v4

    asyncio.run(run())


def test_artifact_tombstones_are_bounded_and_oldest_forgotten() -> None:
    from server.artifact_records import (
        MAX_ARTIFACT_TOMBSTONES_PER_SESSION,
        normalize_artifact_tombstones,
    )

    raw = [
        {"id": f"art-{index}", "version": 1, "content_digest": "a" * 64}
        for index in range(MAX_ARTIFACT_TOMBSTONES_PER_SESSION + 100)
    ]
    kept = normalize_artifact_tombstones(raw)
    assert len(kept) == MAX_ARTIFACT_TOMBSTONES_PER_SESSION
    assert kept[0]["id"] == "art-100"
    assert kept[-1]["id"] == f"art-{MAX_ARTIFACT_TOMBSTONES_PER_SESSION + 99}"
    # A lower-version duplicate never weakens suppression; malformed
    # entries drop, a malformed digest degrades to version-only.
    merged = normalize_artifact_tombstones(
        [
            {"id": "x", "version": 5, "content_digest": "b" * 64},
            {"id": "x", "version": 2, "content_digest": "c" * 64},
            {"id": "", "version": 1},
            {"version": 1},
            "junk",
            {"id": "y", "version": "nope", "content_digest": "not-hex"},
        ]
    )
    assert merged == [
        {"id": "x", "version": 5, "content_digest": "b" * 64},
        {"id": "y", "version": 1, "content_digest": None},
    ]


def test_tombstone_survives_sqlite_restore(tmp_path: Path) -> None:
    from server.ui_session_storage import SQLiteUISessionStorage

    db_path = tmp_path / "sessions.db"

    async def fill() -> None:
        hub = UIHub(storage=SQLiteUISessionStorage(db_path))
        await hub.get_or_create_session("s1", principal_id="legacy")
        await _fill_past_retention(hub)

    async def replay_after_restart() -> None:
        hub = UIHub(storage=SQLiteUISessionStorage(db_path))
        live_before = await hub.get_session_artifacts("s1")
        assert live_before is not None and len(live_before) == 100
        replay = await hub.append_session_artifact("s1", _artifact("art-0", content="content-0"))
        assert replay["removed"] is True
        assert await hub.get_session_artifacts("s1") == live_before

    asyncio.run(fill())
    asyncio.run(replay_after_restart())


def test_tombstone_export_import_roundtrip_and_legacy_payload() -> None:
    from server.http_api import _parse_imported_session, _serialize_persisted_session

    async def run() -> None:
        hub = UIHub()
        await hub.get_or_create_session("s1", principal_id="legacy")
        await _fill_past_retention(hub)
        exported_sessions = await hub.export_sessions("legacy")
        assert len(exported_sessions) == 1
        payload = _serialize_persisted_session(exported_sessions[0])
        tombstones = payload["artifact_tombstones"]
        assert isinstance(tombstones, list)
        assert [item["id"] for item in tombstones] == [f"art-{i}" for i in range(5)]  # type: ignore[union-attr]
        imported = _parse_imported_session(payload, principal_id="legacy")
        assert imported is not None
        assert [item["id"] for item in imported.artifact_tombstones] == [
            f"art-{i}" for i in range(5)
        ]
        # Importing into a fresh hub keeps suppression.
        hub2 = UIHub()
        await hub2.import_sessions([imported], principal_id="legacy")
        replay = await hub2.append_session_artifact("s1", _artifact("art-0", content="content-0"))
        assert replay["removed"] is True
        # Legacy payload without the field still parses, with no
        # tombstones invented.
        legacy = {key: value for key, value in payload.items() if key != "artifact_tombstones"}
        imported_legacy = _parse_imported_session(legacy, principal_id="legacy")
        assert imported_legacy is not None
        assert imported_legacy.artifact_tombstones == []
        assert len(imported_legacy.artifacts) == 100
        # A present-but-malformed field is refused, not silently dropped.
        malformed = {**payload, "artifact_tombstones": {"id": "art-0"}}
        assert _parse_imported_session(malformed, principal_id="legacy") is None

    asyncio.run(run())


def test_imported_replay_of_tombstoned_artifact_does_not_resurrect() -> None:
    from server.artifact_records import normalize_artifact_state

    artifacts, tombstones = normalize_artifact_state(
        [_artifact("art-0", content="content-0"), _artifact("art-9", content="nine")],
        [{"id": "art-0", "version": 1, "content_digest": "a" * 64}],
    )
    # Equal version + different digest mirrors the live merge (new
    # delivery at v2); the same delivery would need the real digest.
    assert [(item["id"], item["version"]) for item in artifacts] == [
        ("art-0", 2),
        ("art-9", 1),
    ]
    assert tombstones == []

    # Retention trim inside one normalize becomes tombstones.
    many = [_artifact(f"art-{i}", content=f"content-{i}") for i in range(103)]
    artifacts, tombstones = normalize_artifact_state(many)
    assert [item["id"] for item in artifacts] == [f"art-{i}" for i in range(3, 103)]
    assert [item["id"] for item in tombstones] == ["art-0", "art-1", "art-2"]
    assert all(
        isinstance(item["content_digest"], str) and len(item["content_digest"]) == 64
        for item in tombstones
    )


def test_artifact_append_rolls_back_tombstones_when_persist_fails() -> None:
    async def run() -> None:
        class FlakyStorage(InMemoryUISessionStorage):
            fail_next_save = False

            def save_session(self, session, **kwargs) -> None:  # type: ignore[no-untyped-def]
                if self.fail_next_save:
                    self.fail_next_save = False
                    raise OSError("disk full")
                super().save_session(session, **kwargs)

        storage = FlakyStorage()
        hub = UIHub(storage=storage)
        await hub.get_or_create_session("s1", principal_id="legacy")
        for index in range(100):
            await hub.append_session_artifact(
                "s1", _artifact(f"art-{index}", content=f"content-{index}")
            )
        # The append that would evict art-0 fails to persist: art-0
        # stays live and no tombstone suppresses the retry.
        storage.fail_next_save = True
        with pytest.raises(OSError):
            await hub.append_session_artifact("s1", _artifact("art-100", content="c-100"))
        live = await hub.get_session_artifacts("s1")
        assert live is not None
        assert [item["id"] for item in live] == [f"art-{i}" for i in range(100)]
        await hub.append_session_artifact("s1", _artifact("art-100", content="c-100"))
        replay = await hub.append_session_artifact("s1", _artifact("art-0", content="content-0"))
        assert replay["removed"] is True

    asyncio.run(run())
