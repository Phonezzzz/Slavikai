"""Bounded live message record: a live append is persisted whole
and returned whole by get_messages/export and the message.append
event, so its bounds mirror the imported-message bounds and the
live chat attachment ingress. Oversize is refused whole with a
typed error, never truncated; foreign/absent sessions stay
indistinguishable (KeyError) even for an oversize message; direct
import and restore drop an oversize record as transfer-parse
does; an idempotent retry of a stored legacy oversize message
still returns the stored copy.
"""

from __future__ import annotations

import asyncio

import pytest

from server.ui_hub import (
    MAX_MESSAGE_ATTACHMENT_CHARS,
    MAX_MESSAGE_ATTACHMENT_MIME_CHARS,
    MAX_MESSAGE_ATTACHMENT_NAME_CHARS,
    MAX_MESSAGE_ATTACHMENTS,
    MAX_MESSAGE_ATTACHMENTS_TOTAL_CHARS,
    MAX_MESSAGE_CONTENT_CHARS,
    MAX_MESSAGE_CREATED_AT_CHARS,
    MAX_MESSAGE_ID_CHARS,
    MessageTooLargeError,
    UIHub,
)
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from shared.identity import principal_id_for_email
from shared.models import JSONValue

OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")
STAMP = "2026-01-01T00:00:00+00:00"


def _message(content: str = "hello", **overrides: JSONValue) -> dict[str, JSONValue]:
    message: dict[str, JSONValue] = {
        "message_id": "m1",
        "role": "user",
        "lane": "chat",
        "content": content,
        "created_at": STAMP,
        "trace_id": None,
        "parent_user_message_id": None,
        "attachments": [],
    }
    message.update(overrides)
    return message


def _persisted(messages: list[dict[str, JSONValue]]) -> PersistedSession:
    return PersistedSession(
        session_id="s1",
        principal_id=OWNER,
        created_at=STAMP,
        updated_at=STAMP,
        status="ok",
        decision=None,
        messages=messages,
        output_text=None,
        output_updated_at=None,
        files=[],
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


def test_bounds_mirror_import_and_chat_ingress() -> None:
    assert MAX_MESSAGE_CONTENT_CHARS == 1_000_000
    assert MAX_MESSAGE_ID_CHARS == 256
    assert MAX_MESSAGE_CREATED_AT_CHARS == 64
    assert MAX_MESSAGE_ATTACHMENTS == 8
    assert MAX_MESSAGE_ATTACHMENT_CHARS == 80_000
    assert MAX_MESSAGE_ATTACHMENTS_TOTAL_CHARS == 160_000
    assert MAX_MESSAGE_ATTACHMENT_NAME_CHARS == 255
    assert MAX_MESSAGE_ATTACHMENT_MIME_CHARS == 128


def test_at_cap_message_kept_whole() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        at_cap = "x" * MAX_MESSAGE_CONTENT_CHARS
        appended = await hub.append_message(sid, _message(at_cap), principal_id=OWNER)
        assert appended["content"] == at_cap
        messages = await hub.get_messages(sid)
        assert messages[0]["content"] == at_cap
        exported = await hub.export_sessions(OWNER)
        assert exported[0].messages[0]["content"] == at_cap

    asyncio.run(run())


def test_oversize_fields_refused_whole_without_mutation() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        await hub.append_message(sid, _message("kept"), principal_id=OWNER)
        oversize_cases: list[dict[str, JSONValue]] = [
            _message("x" * (MAX_MESSAGE_CONTENT_CHARS + 1), message_id="m2"),
            _message(message_id="i" * (MAX_MESSAGE_ID_CHARS + 1)),
            _message(
                message_id="m3",
                role="assistant",
                trace_id="t" * (MAX_MESSAGE_ID_CHARS + 1),
            ),
            _message(
                message_id="m4",
                role="assistant",
                parent_user_message_id="p" * (MAX_MESSAGE_ID_CHARS + 1),
            ),
            _message(message_id="m5", created_at="c" * (MAX_MESSAGE_CREATED_AT_CHARS + 1)),
            _message(
                message_id="m6",
                attachments=[
                    {"name": "a.txt", "mime": "text/plain", "content": "y"}
                    for _ in range(MAX_MESSAGE_ATTACHMENTS + 1)
                ],
            ),
            _message(
                message_id="m7",
                attachments=[
                    {
                        "name": "a.txt",
                        "mime": "text/plain",
                        "content": "y" * (MAX_MESSAGE_ATTACHMENT_CHARS + 1),
                    }
                ],
            ),
            _message(
                message_id="m8",
                attachments=[
                    {
                        "name": "a.txt",
                        "mime": "text/plain",
                        "content": "y" * (MAX_MESSAGE_ATTACHMENTS_TOTAL_CHARS // 2 + 1),
                    },
                    {
                        "name": "b.txt",
                        "mime": "text/plain",
                        "content": "y" * (MAX_MESSAGE_ATTACHMENTS_TOTAL_CHARS // 2 + 1),
                    },
                ],
            ),
            _message(
                message_id="m9",
                attachments=[
                    {
                        "name": "n" * (MAX_MESSAGE_ATTACHMENT_NAME_CHARS + 1),
                        "mime": "text/plain",
                        "content": "y",
                    }
                ],
            ),
            _message(
                message_id="m10",
                attachments=[
                    {
                        "name": "a.txt",
                        "mime": "m" * (MAX_MESSAGE_ATTACHMENT_MIME_CHARS + 1),
                        "content": "y",
                    }
                ],
            ),
        ]
        for case in oversize_cases:
            with pytest.raises(MessageTooLargeError):
                await hub.append_message(sid, case, principal_id=OWNER)
        messages = await hub.get_messages(sid)
        assert [message["content"] for message in messages] == ["kept"]

    asyncio.run(run())


def test_foreign_and_absent_oversize_stay_missing() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        incarnation = hub._sessions[sid].incarnation_id
        oversize = _message("x" * (MAX_MESSAGE_CONTENT_CHARS + 1))
        with pytest.raises(KeyError):
            await hub.append_message(
                sid,
                oversize,
                principal_id=MEMBER,
                expected_incarnation=incarnation,
            )
        with pytest.raises(KeyError):
            await hub.append_message(
                "absent",
                oversize,
                principal_id=OWNER,
                expected_incarnation=incarnation,
            )
        # The legacy unbound absent path refuses the oversize
        # append without creating an empty session.
        with pytest.raises(MessageTooLargeError):
            await hub.append_message("absent-legacy", oversize)
        assert "absent-legacy" not in hub._sessions
        assert await hub.get_messages(sid) == []

    asyncio.run(run())


def test_legacy_oversize_retry_returns_stored_copy() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        legacy = _message("z" * (MAX_MESSAGE_CONTENT_CHARS + 1))
        hub._sessions[sid].messages = [dict(legacy)]
        retried = await hub.append_message(sid, dict(legacy), principal_id=OWNER)
        assert retried["content"] == legacy["content"]
        # A new oversize message is still refused.
        with pytest.raises(MessageTooLargeError):
            await hub.append_message(
                sid,
                _message("z" * (MAX_MESSAGE_CONTENT_CHARS + 1), message_id="m2"),
                principal_id=OWNER,
            )

    asyncio.run(run())


def test_import_and_restore_drop_oversize_keep_at_cap() -> None:
    async def run() -> None:
        oversize = _message("x" * (MAX_MESSAGE_CONTENT_CHARS + 1), message_id="big")
        at_cap = _message("x" * MAX_MESSAGE_CONTENT_CHARS, message_id="cap")
        kept = _message("kept", message_id="kept")

        hub = UIHub(storage=InMemoryUISessionStorage())
        await hub.import_sessions(
            [_persisted([oversize, kept, at_cap])], principal_id=OWNER, mode="merge"
        )
        imported = await hub.get_messages("s1")
        assert [message["message_id"] for message in imported] == ["kept", "cap"]

        storage = InMemoryUISessionStorage()
        storage.save_session(_persisted([oversize, kept, at_cap]))
        restored_hub = UIHub(storage=storage)
        restored = await restored_hub.get_messages("s1")
        assert [message["message_id"] for message in restored] == ["kept", "cap"]

    asyncio.run(run())
