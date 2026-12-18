from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from server.http.common.idempotency import (
    MAX_IDEMPOTENCY_ENTRIES,
    IdempotencyStore,
    idempotency_refusal,
    normalize_idempotency_key,
)


def test_short_keys_are_unchanged_identity() -> None:
    assert normalize_idempotency_key("550e8400-e29b-41d4-a716-446655440000") == (
        "550e8400-e29b-41d4-a716-446655440000"
    )
    assert normalize_idempotency_key("  padded-key  ") == "padded-key"
    assert normalize_idempotency_key("") is None
    assert normalize_idempotency_key("   ") is None
    assert normalize_idempotency_key(None) is None
    exact = "k" * 128
    assert normalize_idempotency_key(exact) == exact


def test_long_keys_do_not_collide_on_shared_prefix() -> None:
    prefix = "k" * 128
    first = normalize_idempotency_key(prefix + "-first-attempt")
    second = normalize_idempotency_key(prefix + "-second-attempt")
    assert first is not None and second is not None
    assert first != second
    assert len(first) <= 128
    # The same long key is the same identity on retry.
    assert normalize_idempotency_key(prefix + "-first-attempt") == first


def test_literal_key_cannot_forge_hashed_long_key_identity() -> None:
    long_key = "k" * 200
    hashed = normalize_idempotency_key(long_key)
    assert hashed is not None
    # A literal short key spelled exactly like the hashed form is a
    # different attempt and must not replay the long key's result.
    assert normalize_idempotency_key(hashed) != hashed


def test_distinct_long_keys_execute_independently() -> None:
    async def run() -> None:
        store = IdempotencyStore()
        prefix = "k" * 128
        first_key = normalize_idempotency_key(prefix + "-a")
        second_key = normalize_idempotency_key(prefix + "-b")
        assert first_key is not None and second_key is not None
        state, _ = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key=first_key, fingerprint="f1"
        )
        assert state == "execute"
        await store.complete(
            endpoint="ui.chat.send",
            session_id="s1",
            key=first_key,
            fingerprint="f1",
            status=200,
            payload={"ok": True},
        )
        # Same payload, different key: a new attempt, not a replay.
        state, replay = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key=second_key, fingerprint="f1"
        )
        assert state == "execute"
        assert replay is None

    asyncio.run(run())


def test_store_capacity_is_fail_closed_without_evicting_live_entries() -> None:
    async def run() -> None:
        store = IdempotencyStore(max_entries=2)
        for index in range(2):
            state, _ = await store.begin(
                endpoint="ui.chat.send",
                session_id="s1",
                key=f"key-{index}",
                fingerprint=f"f{index}",
            )
            assert state == "execute"
        await store.complete(
            endpoint="ui.chat.send",
            session_id="s1",
            key="key-0",
            fingerprint="f0",
            status=200,
            payload={"ok": True},
        )
        # A new attempt is refused typed, never silently unprotected and
        # never by evicting a live entry (eviction would re-execute it).
        state, replay = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key="key-2", fingerprint="f2"
        )
        assert state == "capacity"
        assert replay is None
        # Existing identities keep their semantics at capacity.
        state, replay = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key="key-0", fingerprint="f0"
        )
        assert state == "replay"
        assert replay is not None and replay.payload == {"ok": True}
        state, _ = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key="key-1", fingerprint="other"
        )
        assert state == "conflict"
        state, _ = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key="key-1", fingerprint="f1"
        )
        assert state == "in_progress"
        # Aborting an attempt frees its slot for a new attempt.
        await store.abort(endpoint="ui.chat.send", session_id="s1", key="key-1", fingerprint="f1")
        state, _ = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key="key-2", fingerprint="f2"
        )
        assert state == "execute"

    asyncio.run(run())


def test_expired_entries_free_capacity() -> None:
    async def run() -> None:
        store = IdempotencyStore(max_entries=1)
        state, _ = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key="old", fingerprint="f0"
        )
        assert state == "execute"
        entry = store._entries[("ui.chat.send", "s1", "old")]
        entry.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)  # noqa: UP017
        state, _ = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key="new", fingerprint="f1"
        )
        assert state == "execute"

    asyncio.run(run())


def test_default_capacity_is_bounded() -> None:
    assert 0 < MAX_IDEMPOTENCY_ENTRIES <= 65536
    store = IdempotencyStore(max_entries=0)
    assert store._max_entries == MAX_IDEMPOTENCY_ENTRIES


def test_replay_payload_is_isolated_from_caller_mutation() -> None:
    async def run() -> None:
        store = IdempotencyStore()
        state, _ = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key="k", fingerprint="f"
        )
        assert state == "execute"
        payload = {"messages": [{"content": "hi"}], "artifacts": []}
        await store.complete(
            endpoint="ui.chat.send",
            session_id="s1",
            key="k",
            fingerprint="f",
            status=200,
            payload=payload,
        )
        payload["messages"][0]["content"] = "mutated-after-complete"
        state, replay = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key="k", fingerprint="f"
        )
        assert state == "replay"
        assert replay is not None
        assert replay.payload["messages"][0]["content"] == "hi"
        replay.payload["messages"][0]["content"] = "mutated-replay"
        state, replay = await store.begin(
            endpoint="ui.chat.send", session_id="s1", key="k", fingerprint="f"
        )
        assert state == "replay"
        assert replay is not None
        assert replay.payload["messages"][0]["content"] == "hi"

    asyncio.run(run())


def test_refusal_mapping_is_fail_closed_for_unknown_states() -> None:
    assert idempotency_refusal("execute") is None
    assert idempotency_refusal("replay") is None
    conflict = idempotency_refusal("conflict")
    assert conflict is not None and conflict[0] == 409 and conflict[1] == "idempotency_key_reused"
    in_progress = idempotency_refusal("in_progress")
    assert in_progress is not None and in_progress[1] == "idempotency_in_progress"
    capacity = idempotency_refusal("capacity")
    assert capacity is not None
    assert capacity[0] == 503 and capacity[1] == "idempotency_capacity_exceeded"
    unknown = idempotency_refusal("something_new")
    assert unknown is not None
    assert unknown[0] == 503 and unknown[1] == "idempotency_unavailable"


def test_legacy_key_only_where_identity_changed() -> None:
    from server.http.common.idempotency import legacy_idempotency_key

    assert legacy_idempotency_key("550e8400-e29b-41d4-a716-446655440000") is None
    assert legacy_idempotency_key("") is None
    assert legacy_idempotency_key(None) is None
    long_key = "k" * 128 + "-attempt"
    assert legacy_idempotency_key(long_key) == "k" * 128
    hashed_form = normalize_idempotency_key(long_key)
    assert hashed_form is not None
    # A literal key in hashed form also changed identity at the upgrade.
    assert legacy_idempotency_key(hashed_form) == hashed_form
