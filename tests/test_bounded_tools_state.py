"""Bounded session tools_state: the bool map persisted in
tools_state_json and returned whole in every session snapshot,
export and security read. The HTTP security endpoint and the CAS
whitelist the seven known keys and transfer-parse filters to them,
but hub set/import/restore and the storage decode accepted an
arbitrary map -- 100k entries with a megabyte key persisted and
echoed forever. One bounded canonicalization
(``bounded_tools_state``) now serves every ingress and egress;
past the entry cap False entries win first so a dropped
restriction never silently re-enables a disabled tool.
"""

from __future__ import annotations

import asyncio
import json

from server.http.common.session_transfer import _serialize_persisted_session
from server.ui_hub import UIHub
from server.ui_session_storage import (
    MAX_TOOLS_STATE_ENTRIES,
    MAX_TOOLS_STATE_KEY_CHARS,
    InMemoryUISessionStorage,
    PersistedSession,
    bounded_tools_state,
)

OWNER = "owner@example.com"
JUNK = {f"k{i}": True for i in range(100_000)}
JUNK["x" * 1_000_000] = False
JUNK["fs"] = False


def _persisted(tools_state: dict[str, bool] | None) -> PersistedSession:
    return PersistedSession(
        session_id="s1",
        principal_id=OWNER,
        created_at="2026-12-23T00:00:00+00:00",
        updated_at="2026-12-23T00:00:00+00:00",
        status="ok",
        decision=None,
        messages=[],
        tools_state=tools_state,
    )


def _assert_bounded(state: dict[str, bool] | None) -> dict[str, bool]:
    assert state is not None
    assert len(state) <= MAX_TOOLS_STATE_ENTRIES
    assert all(0 < len(key) <= MAX_TOOLS_STATE_KEY_CHARS for key in state)
    # The restriction survives the cap; the megabyte key does not.
    assert state["fs"] is False
    assert len(json.dumps(state)) < 16_384
    return state


def test_bounded_tools_state_caps_entries_and_key_length() -> None:
    _assert_bounded(bounded_tools_state(dict(JUNK)))
    at_cap = {f"t{i}": True for i in range(MAX_TOOLS_STATE_ENTRIES)}
    at_cap["k" * MAX_TOOLS_STATE_KEY_CHARS] = False
    bounded = bounded_tools_state(at_cap)
    assert bounded is not None
    # One over the entry cap: the False entry is kept, one True drops.
    assert len(bounded) == MAX_TOOLS_STATE_ENTRIES
    assert bounded["k" * MAX_TOOLS_STATE_KEY_CHARS] is False
    exact = {f"t{i}": i % 2 == 0 for i in range(MAX_TOOLS_STATE_ENTRIES)}
    assert bounded_tools_state(exact) == exact
    assert bounded_tools_state({"k" * (MAX_TOOLS_STATE_KEY_CHARS + 1): True}) is None
    assert bounded_tools_state({"safe_mode": True, "": False, "fs": 1}) is None  # type: ignore[dict-item]
    assert bounded_tools_state(None) is None
    assert bounded_tools_state("fs") is None


def test_set_import_restore_export_and_snapshot_are_bounded() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        await hub.get_or_create_session("s1", principal_id=OWNER)
        await hub.set_session_tools_state("s1", tools_state=dict(JUNK))
        _assert_bounded(await hub.get_session_tools_state("s1"))
        snapshot = await hub.get_session("s1", principal_id=OWNER)
        assert snapshot is not None
        _assert_bounded(snapshot["tools_state"])  # type: ignore[arg-type]
        exported = await hub.export_sessions(OWNER)
        _assert_bounded(exported[0].tools_state)

        imported = UIHub(storage=InMemoryUISessionStorage())
        await imported.import_sessions([_persisted(dict(JUNK))], principal_id=OWNER)
        _assert_bounded(await imported.get_session_tools_state("s1"))

        storage = InMemoryUISessionStorage()
        storage.save_session(_persisted(dict(JUNK)))
        # Storage itself never hands the over-bound map back.
        _assert_bounded(storage.load_sessions()[0].tools_state)
        restored = UIHub(storage=storage)
        _assert_bounded(await restored.get_session_tools_state("s1"))
        security = await restored.get_session_security_snapshot("s1", principal_id=OWNER)
        assert security is not None
        _assert_bounded(security.tools_state)

    asyncio.run(run())


def test_merge_of_two_bounded_maps_stays_bounded_and_keeps_restrictions() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        await hub.get_or_create_session("s1", principal_id=OWNER)
        await hub.set_session_tools_state(
            "s1",
            tools_state={f"a{i}": True for i in range(MAX_TOOLS_STATE_ENTRIES)},
            merge=False,
        )
        merged = await hub.set_session_tools_state(
            "s1",
            tools_state={**{f"b{i}": True for i in range(MAX_TOOLS_STATE_ENTRIES)}, "fs": False},
        )
        _assert_bounded(merged)

    asyncio.run(run())


def test_transfer_export_serializes_bounded_tools_state() -> None:
    payload = _serialize_persisted_session(
        _persisted(dict(JUNK)),
        normalize_policy_profile_fn=lambda _v: "sandbox",
        normalize_mode_value_fn=lambda _v: "ask",
        normalize_plan_payload_fn=lambda _v: None,
        normalize_task_payload_fn=lambda _v: None,
        normalize_auto_state_fn=lambda _v: None,
    )
    _assert_bounded(payload["tools_state"])  # type: ignore[arg-type]


def test_unknown_false_entries_never_crowd_out_known_restriction() -> None:
    # Codex P2 on the first head: 64 unknown False entries before
    # fs=False must not drop the live restriction, on restore or
    # when the restriction is then set through the CAS.
    crowd = {f"u{i}": False for i in range(MAX_TOOLS_STATE_ENTRIES)}
    crowd["fs"] = False
    bounded = bounded_tools_state(dict(crowd))
    assert bounded is not None
    assert bounded["fs"] is False
    assert len(bounded) == MAX_TOOLS_STATE_ENTRIES

    async def run() -> None:
        storage = InMemoryUISessionStorage()
        storage.save_session(_persisted({f"u{i}": False for i in range(MAX_TOOLS_STATE_ENTRIES)}))
        hub = UIHub(storage=storage)
        snapshot = await hub.get_session_security_snapshot("s1", principal_id=OWNER)
        assert snapshot is not None
        updated = await hub.compare_and_set_session_security(
            "s1",
            principal_id=OWNER,
            expected_revision=snapshot.revision,
            tools_state={"fs": False},
        )
        assert updated.tools_state is not None
        assert updated.tools_state["fs"] is False
        assert updated.revision != snapshot.revision

    asyncio.run(run())
