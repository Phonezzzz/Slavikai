"""Bounded session files: paths extracted from tool calls accumulate
one merge per chat turn, persist in files_json and return whole in
get_session_files/get_session/export. Retention mirrors
messages/artifacts -- newest win, oldest evict, never a refusal (the
producer is internal chat completion); a path past PATH_MAX is not
recorded; merge, import and restore all obey the same bound.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from server.ui_hub import (
    MAX_SESSION_FILE_PATH_CHARS,
    MAX_SESSION_FILES,
    MAX_SESSION_FILES_TOTAL_CHARS,
    UIHub,
)
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession

OWNER = "owner@example.com"
MEMBER = "member@example.com"


def _persisted(files: list[str]) -> PersistedSession:
    return PersistedSession(
        session_id="s1",
        principal_id="legacy",
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
        status="ok",
        decision=None,
        messages=[],
        files=files,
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


def test_merge_count_cap_evicts_oldest_and_keeps_newest() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        paths = [f"/tmp/f{i}.txt" for i in range(MAX_SESSION_FILES + 50)]
        merged = await hub.merge_session_files(sid, paths, principal_id=OWNER)
        assert len(merged) == MAX_SESSION_FILES
        assert merged[0] == "/tmp/f50.txt"
        assert merged[-1] == paths[-1]
        assert await hub.get_session_files(sid, principal_id=OWNER) == merged
        exported = await hub.export_sessions(OWNER)
        assert exported[0].files == merged

    asyncio.run(run())


def test_merge_total_chars_budget_evicts_oldest() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        chunk = "a" * MAX_SESSION_FILE_PATH_CHARS
        paths = [f"{i:04d}{chunk}"[:MAX_SESSION_FILE_PATH_CHARS] for i in range(400)]
        merged = await hub.merge_session_files(sid, paths, principal_id=OWNER)
        assert sum(len(path) for path in merged) <= MAX_SESSION_FILES_TOTAL_CHARS
        assert merged[-1] == paths[-1]
        assert len(merged) < len(paths)

    asyncio.run(run())


def test_oversize_path_not_recorded_at_cap_path_kept() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        at_cap = "x" * MAX_SESSION_FILE_PATH_CHARS
        merged = await hub.merge_session_files(
            sid,
            [at_cap, "y" * (MAX_SESSION_FILE_PATH_CHARS + 1), "  /tmp/ok.txt  ", ""],
            principal_id=OWNER,
        )
        assert merged == [at_cap, "/tmp/ok.txt"]

    asyncio.run(run())


def test_remerge_refreshes_path_to_newest() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        paths = [f"/tmp/f{i}.txt" for i in range(MAX_SESSION_FILES)]
        await hub.merge_session_files(sid, paths, principal_id=OWNER)
        merged = await hub.merge_session_files(sid, [paths[0], "/tmp/new.txt"], principal_id=OWNER)
        assert len(merged) == MAX_SESSION_FILES
        assert paths[1] not in merged  # oldest untouched evicted
        assert merged[-2:] == [paths[0], "/tmp/new.txt"]

    asyncio.run(run())


def test_foreign_and_absent_merge_stay_missing() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        sid = await hub.create_session(OWNER)
        incarnation = hub._sessions[sid].incarnation_id
        with pytest.raises(KeyError):
            await hub.merge_session_files(
                sid,
                ["/tmp/foreign.txt"],
                principal_id=MEMBER,
                expected_incarnation=incarnation,
            )
        with pytest.raises(KeyError):
            await hub.merge_session_files(
                "absent",
                ["/tmp/absent.txt"],
                principal_id=OWNER,
                expected_incarnation=incarnation,
            )
        assert await hub.get_session_files(sid, principal_id=OWNER) == []

    asyncio.run(run())


def test_import_and_restore_files_trimmed_to_retention() -> None:
    over = [f"/tmp/f{i}.txt" for i in range(MAX_SESSION_FILES + 10)]
    over.append("z" * (MAX_SESSION_FILE_PATH_CHARS + 1))

    async def run() -> None:
        hub = UIHub()
        await hub.import_sessions([_persisted(over)], principal_id="legacy", mode="replace")
        files = await hub.get_session_files("s1", principal_id="legacy")
        assert files is not None
        assert len(files) == MAX_SESSION_FILES
        assert files[-1] == f"/tmp/f{MAX_SESSION_FILES + 9}.txt"

    asyncio.run(run())

    storage = InMemoryUISessionStorage()
    storage.save_session(replace(_persisted(over), principal_id="legacy"))
    hub = UIHub(storage=storage)

    async def check() -> None:
        files = await hub.get_session_files("s1", principal_id="legacy")
        assert files is not None
        assert len(files) == MAX_SESSION_FILES
        assert files[-1] == f"/tmp/f{MAX_SESSION_FILES + 9}.txt"

    asyncio.run(check())
