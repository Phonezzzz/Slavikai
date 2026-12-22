from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from server.artifact_records import (
    MAX_ARTIFACT_CONTENT_CHARS,
    MAX_ARTIFACT_ID_CHARS,
    MAX_ARTIFACT_TITLE_CHARS,
    MAX_ARTIFACT_TOTAL_CHARS_PER_SESSION,
    normalize_artifact,
    normalize_artifact_state,
    normalize_artifact_tombstone,
)
from server.http.common.session_transfer import _parse_imported_message
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from shared.models import JSONValue


def _artifact(artifact_id: str = "art-1", content: str = "final") -> dict[str, JSONValue]:
    return {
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


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "x" * (MAX_ARTIFACT_ID_CHARS + 1)),
        ("title", "t" * (MAX_ARTIFACT_TITLE_CHARS + 1)),
        ("content", "c" * (MAX_ARTIFACT_CONTENT_CHARS + 1)),
        ("file_content", "d" * (MAX_ARTIFACT_CONTENT_CHARS + 1)),
    ],
)
def test_oversize_artifact_record_refused_whole(field: str, value: str) -> None:
    record = _artifact()
    record[field] = value
    assert normalize_artifact(record) is None


def test_artifact_at_caps_accepted_and_oversize_optional_fields_dropped() -> None:
    record = _artifact(content="c" * MAX_ARTIFACT_CONTENT_CHARS)
    record["created_at"] = "z" * 100
    normalized = normalize_artifact(record)
    assert normalized is not None
    assert normalized["created_at"] is None


def test_file_artifact_name_never_silently_dropped() -> None:
    # A nested-path name past 255 is legitimate and kept; an oversize
    # name refuses the record whole instead of keeping a file
    # artifact whose download then fails for a missing name.
    record = _artifact()
    record["file_name"] = "nested/" * 37 + "result.txt"
    normalized = normalize_artifact(record)
    assert normalized is not None
    assert normalized["file_name"] == record["file_name"]
    record["file_name"] = "f" * 513
    assert normalize_artifact(record) is None


def test_oversize_tombstone_id_refused() -> None:
    assert (
        normalize_artifact_tombstone({"id": "x" * (MAX_ARTIFACT_ID_CHARS + 1), "version": 1})
        is None
    )


def test_artifact_state_total_chars_budget_trims_oldest_into_tombstones() -> None:
    chunk = "c" * 1_000_000
    many = [_artifact(f"a{i}", content=chunk) for i in range(20)]
    kept, tombstones = normalize_artifact_state(many)
    total = sum(len(str(item["content"])) + len(str(item["file_content"] or "")) for item in kept)
    assert total <= MAX_ARTIFACT_TOTAL_CHARS_PER_SESSION
    assert kept[-1]["id"] == "a19"
    assert {item["id"] for item in tombstones} == {f"a{i}" for i in range(20 - len(kept))}


def test_hub_delivery_enforces_total_budget_and_publishes_removed() -> None:
    async def run() -> None:
        hub = UIHub()
        await hub.get_or_create_session("s1", principal_id="legacy")
        queue = await hub.subscribe("s1")
        chunk = "c" * 1_000_000
        for index in range(6):
            await hub.append_session_artifact("s1", _artifact(f"a{index}", content=chunk))
        stored = await hub.get_session_artifacts("s1")
        assert stored is not None
        total = sum(
            len(str(item["content"])) + len(str(item["file_content"] or "")) for item in stored
        )
        assert total <= MAX_ARTIFACT_TOTAL_CHARS_PER_SESSION
        assert stored[-1]["id"] == "a5"
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        removed = [e for e in events if e["type"] == "artifacts.removed"]
        assert removed, "budget eviction must publish artifacts.removed"

    asyncio.run(run())


def test_hub_delivery_oversize_artifact_refused() -> None:
    async def run() -> None:
        hub = UIHub()
        await hub.get_or_create_session("s1", principal_id="legacy")
        with pytest.raises(ValueError):
            await hub.append_session_artifact(
                "s1", _artifact(content="c" * (MAX_ARTIFACT_CONTENT_CHARS + 1))
            )
        assert await hub.get_session_artifacts("s1") == []

    asyncio.run(run())


def _imported_message(attachments: list[dict[str, str]]) -> dict[str, object]:
    return {
        "message_id": "m1",
        "role": "user",
        "content": "hi",
        "created_at": "2026-01-01T00:00:00+00:00",
        "attachments": attachments,
    }


def test_imported_attachments_obey_live_chat_bounds() -> None:
    too_many = [{"name": "n", "mime": "m", "content": "x"} for _ in range(9)]
    assert _parse_imported_message(_imported_message(too_many)) is None
    too_big = [{"name": "n", "mime": "m", "content": "x" * 80_001}]
    assert _parse_imported_message(_imported_message(too_big)) is None
    too_total = [{"name": "n", "mime": "m", "content": "x" * 80_000} for _ in range(3)]
    assert _parse_imported_message(_imported_message(too_total)) is None
    long_name = [{"name": "n" * 256, "mime": "m", "content": "x"}]
    assert _parse_imported_message(_imported_message(long_name)) is None
    legit = [{"name": "n", "mime": "m", "content": "x" * 80_000} for _ in range(2)]
    assert _parse_imported_message(_imported_message(legit)) is not None


def test_imported_message_identity_and_content_bounded() -> None:
    message = _imported_message([])
    message["message_id"] = "m" * 257
    assert _parse_imported_message(message) is None
    message = _imported_message([])
    message["content"] = "c" * 1_000_001
    assert _parse_imported_message(message) is None


def _persisted(messages: int) -> PersistedSession:
    return PersistedSession(
        session_id="s1",
        principal_id="legacy",
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
        status="ok",
        decision=None,
        messages=[
            {
                "message_id": f"m{i}",
                "role": "user",
                "lane": "chat",
                "content": f"msg {i}",
                "created_at": "2026-01-01T00:00:00+00:00",
                "trace_id": None,
                "parent_user_message_id": None,
                "attachments": [],
            }
            for i in range(messages)
        ],
        artifacts=[],
        artifact_tombstones=[],
        workspace_root=None,
        policy_profile="index",
        yolo_armed=False,
        yolo_armed_at=None,
        tools_state={},
        mode="ask",
        active_plan=None,
        active_task=None,
        auto_state=None,
        run_stop=None,
        plan_cancel=None,
    )


def test_import_and_restore_messages_trimmed_to_retention() -> None:
    async def run() -> None:
        hub = UIHub(max_messages_per_session=5)
        await hub.import_sessions([_persisted(20)], principal_id="legacy", mode="replace")
        session = await hub.get_session("s1", principal_id="legacy")
        assert session is not None
        messages = session["messages"]
        assert isinstance(messages, list) and len(messages) == 5
        assert messages[-1]["message_id"] == "m19"  # type: ignore[index]

    asyncio.run(run())

    storage = InMemoryUISessionStorage()
    storage.save_session(_persisted(20))
    hub = UIHub(storage=storage, max_messages_per_session=5)

    async def check() -> None:
        session = await hub.get_session("s1", principal_id="legacy")
        assert session is not None
        messages = session["messages"]
        assert isinstance(messages, list) and len(messages) == 5
        assert messages[-1]["message_id"] == "m19"  # type: ignore[index]

    asyncio.run(check())


def test_import_trim_keeps_newest_across_lanes() -> None:
    # Export splits chat/workspace lanes and import parse
    # concatenates them, so list order is not chronological: the
    # trim must keep the newest by created_at, not by position.
    async def run() -> None:
        hub = UIHub(max_messages_per_session=2)
        persisted = replace(
            _persisted(0),
            messages=[
                {
                    "message_id": "chat-new-1",
                    "role": "user",
                    "lane": "chat",
                    "content": "new",
                    "created_at": "2026-01-03T00:00:00+00:00",
                },
                {
                    "message_id": "chat-new-2",
                    "role": "user",
                    "lane": "chat",
                    "content": "newer",
                    "created_at": "2026-01-04T00:00:00+00:00",
                },
                {
                    "message_id": "ws-old-1",
                    "role": "user",
                    "lane": "workspace",
                    "content": "old",
                    "created_at": "2026-01-01T00:00:00+00:00",
                },
                {
                    "message_id": "ws-old-2",
                    "role": "user",
                    "lane": "workspace",
                    "content": "older",
                    "created_at": "2026-01-02T00:00:00+00:00",
                },
            ],
        )
        await hub.import_sessions([persisted], principal_id="legacy", mode="replace")
        session = await hub.get_session("s1", principal_id="legacy")
        assert session is not None
        messages = session["messages"]
        assert isinstance(messages, list)
        assert [m["message_id"] for m in messages] == ["chat-new-1", "chat-new-2"]  # type: ignore[index]

    asyncio.run(run())
