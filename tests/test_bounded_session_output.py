"""Bounded session output: the last chat final is replaced whole
each turn, persists in output_text and returns whole in
get_session_output/get_session/export. The cap mirrors artifact
content and imported message content; an oversize final is refused
whole, never truncated (the assistant message keeps the full
final), and clears the previous output instead of leaving it
stale. Set, import and restore all obey the same bound.
"""

from __future__ import annotations

import asyncio

import pytest

from server.ui_hub import MAX_SESSION_OUTPUT_CHARS, SessionReplacedError, UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession

OWNER = "owner@example.com"
STAMP = "2026-01-01T00:00:00+00:00"


def _persisted(output_text: str | None) -> PersistedSession:
    return PersistedSession(
        session_id="s1",
        principal_id=OWNER,
        created_at=STAMP,
        updated_at=STAMP,
        status="ok",
        decision=None,
        messages=[],
        output_text=output_text,
        output_updated_at=STAMP,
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


def test_at_cap_output_is_kept_whole() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        at_cap = "x" * MAX_SESSION_OUTPUT_CHARS
        await hub.set_session_output(sid, at_cap, principal_id=OWNER)
        output = await hub.get_session_output(sid, principal_id=OWNER)
        assert output is not None
        assert output["content"] == at_cap
        assert output["updated_at"] is not None
        exported = await hub.export_sessions(OWNER)
        assert exported[0].output_text == at_cap

    asyncio.run(run())


def test_oversize_output_refused_whole_and_clears_previous() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        await hub.set_session_output(sid, "previous final", principal_id=OWNER)
        oversize = "y" * (MAX_SESSION_OUTPUT_CHARS + 1)
        await hub.set_session_output(sid, oversize, principal_id=OWNER)
        output = await hub.get_session_output(sid, principal_id=OWNER)
        assert output == {"content": None, "updated_at": None}
        exported = await hub.export_sessions(OWNER)
        assert exported[0].output_text is None
        assert exported[0].output_updated_at is None
        # A later in-bound final records normally again.
        await hub.set_session_output(sid, "next final", principal_id=OWNER)
        output = await hub.get_session_output(sid, principal_id=OWNER)
        assert output is not None
        assert output["content"] == "next final"

    asyncio.run(run())


def test_empty_and_whitespace_output_clear() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        await hub.set_session_output(sid, "  padded final  ", principal_id=OWNER)
        output = await hub.get_session_output(sid, principal_id=OWNER)
        assert output is not None
        assert output["content"] == "padded final"
        await hub.set_session_output(sid, "   ", principal_id=OWNER)
        assert await hub.get_session_output(sid, principal_id=OWNER) == {
            "content": None,
            "updated_at": None,
        }
        await hub.set_session_output(sid, None, principal_id=OWNER)
        assert await hub.get_session_output(sid, principal_id=OWNER) == {
            "content": None,
            "updated_at": None,
        }

    asyncio.run(run())


def test_import_oversize_output_not_carried() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        oversize = "z" * (MAX_SESSION_OUTPUT_CHARS + 1)
        await hub.import_sessions([_persisted(oversize)], principal_id=OWNER, mode="merge")
        assert await hub.get_session_output("s1", principal_id=OWNER) == {
            "content": None,
            "updated_at": None,
        }
        at_cap = "z" * MAX_SESSION_OUTPUT_CHARS
        await hub.import_sessions([_persisted(at_cap)], principal_id=OWNER, mode="merge")
        output = await hub.get_session_output("s1", principal_id=OWNER)
        assert output is not None
        assert output["content"] == at_cap
        assert output["updated_at"] == STAMP

    asyncio.run(run())


def test_restore_oversize_output_not_resurrected() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        oversize = "w" * (MAX_SESSION_OUTPUT_CHARS + 1)
        storage.save_session(_persisted(oversize))
        hub = UIHub(storage=storage)
        assert await hub.get_session_output("s1", principal_id=OWNER) == {
            "content": None,
            "updated_at": None,
        }
        storage2 = InMemoryUISessionStorage()
        at_cap = "w" * MAX_SESSION_OUTPUT_CHARS
        storage2.save_session(_persisted(at_cap))
        hub2 = UIHub(storage=storage2)
        output = await hub2.get_session_output("s1", principal_id=OWNER)
        assert output is not None
        assert output["content"] == at_cap
        assert output["updated_at"] == STAMP

    asyncio.run(run())


def test_bound_write_refusal_does_not_mutate() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        await hub.set_session_output(sid, "kept final", principal_id=OWNER)
        oversize = "v" * (MAX_SESSION_OUTPUT_CHARS + 1)
        with pytest.raises(SessionReplacedError):
            await hub.set_session_output(
                sid,
                oversize,
                principal_id=OWNER,
                expected_incarnation="not-the-incarnation",
            )
        output = await hub.get_session_output(sid, principal_id=OWNER)
        assert output is not None
        assert output["content"] == "kept final"

    asyncio.run(run())
