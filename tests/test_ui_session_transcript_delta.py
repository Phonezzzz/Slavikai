"""Store-level contract for a bounded hot view and durable original history."""

from __future__ import annotations

import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from server.ui_session_storage import PersistedSession, SQLiteUISessionStorage, TranscriptDelta
from shared.models import JSONValue


def message(mid: str, *, lane: str = "chat", content: str | None = None) -> dict[str, JSONValue]:
    return {
        "message_id": mid,
        "lane": lane,
        "role": "user",
        "content": content if content is not None else f"original-{mid}",
        "created_at": "2026-12-31T00:00:00+00:00",
    }


def session(sid: str = "session-1", owner: str = "owner-1") -> PersistedSession:
    return PersistedSession(
        session_id=sid,
        principal_id=owner,
        created_at="2026-12-31T00:00:00+00:00",
        updated_at="2026-12-31T00:00:00+00:00",
        status="idle",
        decision=None,
        messages=[],
        security_revision="a" * 32,
    )


def make_store(tmp_path: Path) -> tuple[SQLiteUISessionStorage, PersistedSession]:
    store = SQLiteUISessionStorage(tmp_path / "sessions.db")
    state = replace(session(), messages=[message("m0"), message("m1", lane="workspace")])
    store.save_session(state)
    return store, state


def ids(store: SQLiteUISessionStorage, sid: str = "session-1") -> list[str]:
    state = next(s for s in store.load_sessions() if s.session_id == sid)
    return [str(m["message_id"]) for m in state.messages]


def apply(store: SQLiteUISessionStorage, state: PersistedSession, delta: TranscriptDelta) -> str:
    return store.save_session_hot_delta(
        state,
        delta,
        expected_security_revision=state.security_revision,
        expected_transcript_revision=store.get_transcript_revision(
            state.session_id, str(state.principal_id)
        ),
    )


def test_hot_view_omission_is_not_erasure_and_metadata_save_is_atomic(tmp_path: Path) -> None:
    store, original = make_store(tmp_path)
    hot = replace(original, messages=[message("m1", lane="workspace")], title_override="title")
    apply(store, hot, TranscriptDelta(accepted_messages=(message("m2"),)))
    reopened = SQLiteUISessionStorage(tmp_path / "sessions.db")
    assert ids(reopened) == ["m0", "m1", "m2"]
    assert reopened.load_sessions()[0].title_override == "title"
    apply(reopened, replace(hot, messages=[]), TranscriptDelta())
    assert ids(reopened) == ["m0", "m1", "m2"]


def test_exact_duplicate_keeps_original_and_sequence(tmp_path: Path) -> None:
    store, state = make_store(tmp_path)
    prior = store.load_sessions()[0].messages
    apply(store, state, TranscriptDelta(accepted_messages=(message("m0"),)))
    assert store.load_sessions()[0].messages == prior


def test_conflicting_message_rolls_back_whole_delta_and_metadata(tmp_path: Path) -> None:
    store, state = make_store(tmp_path)
    token = store.get_transcript_revision(state.session_id, "owner-1")
    for conflict in (message("m0", content="changed"), message("m0", lane="workspace")):
        candidate = replace(state, title_override="must rollback")
        with pytest.raises(ValueError, match="message conflict"):
            store.save_session_hot_delta(
                candidate,
                TranscriptDelta(
                    accepted_messages=(message("new"), conflict), erased_message_ids=("m1",)
                ),
                expected_security_revision=state.security_revision,
                expected_transcript_revision=token,
            )
        assert ids(store) == ["m0", "m1"]
        assert store.load_sessions()[0].title_override is None
        assert store.get_transcript_revision(state.session_id, "owner-1") == token


def test_explicit_erase_survives_restart_and_old_revision_cannot_resurrect(tmp_path: Path) -> None:
    store, state = make_store(tmp_path)
    stale = store.get_transcript_revision(state.session_id, "owner-1")
    consumed = apply(store, state, TranscriptDelta(erased_message_ids=("m0", "m1")))
    reopened = SQLiteUISessionStorage(tmp_path / "sessions.db")
    assert consumed != stale
    assert ids(reopened) == []
    with sqlite3.connect(tmp_path / "sessions.db") as conn:
        for table in ("chat_messages", "workspace_messages"):
            assert conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE session_id=?", (state.session_id,)
            ).fetchone() == (0,)
    with pytest.raises(ValueError, match="transcript revision conflict"):
        reopened.save_session_hot_delta(
            state,
            TranscriptDelta(accepted_messages=(message("m0"),)),
            expected_security_revision=state.security_revision,
            expected_transcript_revision=stale,
        )
    assert ids(reopened) == []


def test_scope_and_existing_security_cas_preserved(tmp_path: Path) -> None:
    store, state = make_store(tmp_path)
    foreign = replace(
        session("session-2", "owner-2"), messages=[message("foreign", lane="workspace")]
    )
    store.save_session(foreign)
    token = store.get_transcript_revision(state.session_id, "owner-1")
    for sid, owner in ((state.session_id, "owner-2"), ("absent", "owner-1")):
        with pytest.raises(PermissionError):
            store.get_transcript_revision(sid, owner)
    with pytest.raises(PermissionError):
        store.save_session_hot_delta(
            replace(state, principal_id="owner-2"),
            TranscriptDelta(),
            expected_security_revision=state.security_revision,
            expected_transcript_revision=token,
        )
    with pytest.raises(ValueError, match="security revision conflict"):
        store.save_session_hot_delta(
            state,
            TranscriptDelta(),
            expected_security_revision="b" * 32,
            expected_transcript_revision=token,
        )
    with pytest.raises(ValueError, match="message conflict"):
        apply(store, state, TranscriptDelta(accepted_messages=(message("foreign"),)))
    # Explicit erase cannot modify a foreign session, even with its actual message id.
    apply(store, state, TranscriptDelta(erased_message_ids=("foreign",)))
    assert ids(store, "session-2") == ["foreign"]


def test_legacy_full_replace_remains_destructive_and_revises_token(tmp_path: Path) -> None:
    store, state = make_store(tmp_path)
    stale = store.get_transcript_revision(state.session_id, "owner-1")
    store.save_session(replace(state, messages=[message("replacement")]))
    assert ids(store) == ["replacement"]
    assert store.get_transcript_revision(state.session_id, "owner-1") != stale
    with pytest.raises(ValueError, match="transcript revision conflict"):
        store.save_session_hot_delta(
            state,
            TranscriptDelta(),
            expected_security_revision=state.security_revision,
            expected_transcript_revision=stale,
        )
    store.delete_sessions([state.session_id])
    with pytest.raises(PermissionError):
        store.get_transcript_revision(state.session_id, "owner-1")
    store.save_session(state)
    assert store.get_transcript_revision(state.session_id, "owner-1") != stale
    assert ids(store) == ["m0", "m1"]


def test_legacy_unversioned_v4_and_principal_migration(tmp_path: Path) -> None:
    store, state = make_store(tmp_path)
    # Simulate the old v4 writer, which had no revision key at all.
    with sqlite3.connect(tmp_path / "sessions.db") as conn:
        conn.execute("DELETE FROM ui_storage_meta WHERE key LIKE 'transcript_revision:%'")
    assert store.get_transcript_revision(state.session_id, "owner-1") is None
    old = apply(store, state, TranscriptDelta(accepted_messages=(message("legacy-next"),)))
    store.migrate_principals_once(
        migration_id="test", source_principal_ids=["owner-1"], target_principal_id="owner-2"
    )
    assert ids(store) == ["m0", "m1", "legacy-next"]
    with pytest.raises(PermissionError):
        store.get_transcript_revision(state.session_id, "owner-1")
    new = store.get_transcript_revision(state.session_id, "owner-2")
    assert new is not None and new != old
    with sqlite3.connect(tmp_path / "sessions.db") as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM ui_storage_meta WHERE key LIKE 'transcript_revision:%'"
        ).fetchone() == (1,)


def test_conflicting_delta_and_null_cannot_fall_back_to_legacy_replace(tmp_path: Path) -> None:
    store, state = make_store(tmp_path)
    state = replace(state, messages=[])
    for delta in (
        TranscriptDelta(accepted_messages=(message("new"), message("new"))),
        TranscriptDelta(accepted_messages=(message("new"),), erased_message_ids=("new",)),
    ):
        with pytest.raises(ValueError, match="message conflict"):
            apply(store, state, delta)
    with pytest.raises(TypeError, match="TranscriptDelta required"):
        apply(store, state, None)  # type: ignore[arg-type]
    assert ids(store) == ["m0", "m1"]


def test_same_token_concurrent_writers_settle_once(tmp_path: Path) -> None:
    store, state = make_store(tmp_path)
    stale = store.get_transcript_revision(state.session_id, "owner-1")

    def write(mid: str) -> str:
        writer = SQLiteUISessionStorage(tmp_path / "sessions.db")
        try:
            return writer.save_session_hot_delta(
                state,
                TranscriptDelta(accepted_messages=(message(mid),)),
                expected_security_revision=state.security_revision,
                expected_transcript_revision=stale,
            )
        except ValueError as exc:
            assert "transcript revision conflict" in str(exc)
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, ("a", "b")))
    assert results.count("conflict") == 1
    assert len(ids(store)) == 3


def test_numeric_uuid_revision_round_trips_as_text_and_next_cas_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, state = make_store(tmp_path)
    previous = store.get_transcript_revision(state.session_id, "owner-1")
    forced = iter(
        (
            uuid.UUID("00000000000040008000000000000000"),
            uuid.UUID("00000000000040008000000000000001"),
        )
    )
    monkeypatch.setattr("server.ui_session_storage.uuid.uuid4", lambda: next(forced))
    committed = store.save_session_hot_delta(
        state,
        TranscriptDelta(accepted_messages=(message("numeric-one"),)),
        expected_security_revision=state.security_revision,
        expected_transcript_revision=previous,
    )
    reopened = SQLiteUISessionStorage(tmp_path / "sessions.db")
    assert reopened.get_transcript_revision(state.session_id, "owner-1") == committed
    with sqlite3.connect(tmp_path / "sessions.db") as conn:
        assert conn.execute(
            "SELECT typeof(value) FROM ui_storage_meta WHERE key LIKE 'transcript_revision:%'"
        ).fetchone() == ("text",)
    next_revision = reopened.save_session_hot_delta(
        state,
        TranscriptDelta(accepted_messages=(message("numeric-two"),)),
        expected_security_revision=state.security_revision,
        expected_transcript_revision=committed,
    )
    assert next_revision != committed
    assert reopened.get_transcript_revision(state.session_id, "owner-1") == next_revision
    assert ids(reopened) == ["m0", "m1", "numeric-one", "numeric-two"]


def test_existing_unprefixed_revision_can_be_consumed_without_migration(tmp_path: Path) -> None:
    store, state = make_store(tmp_path)
    old = "deadbeefdead4eef8eadbeefdeadbeef"
    with sqlite3.connect(tmp_path / "sessions.db") as conn:
        conn.execute(
            "UPDATE ui_storage_meta SET value=? WHERE key LIKE 'transcript_revision:%'",
            (old,),
        )
    assert store.get_transcript_revision(state.session_id, "owner-1") == old
    new = store.save_session_hot_delta(
        state,
        TranscriptDelta(accepted_messages=(message("after-legacy"),)),
        expected_security_revision=state.security_revision,
        expected_transcript_revision=old,
    )
    assert new.startswith("rev:")
    assert store.get_transcript_revision(state.session_id, "owner-1") == new
    assert ids(store) == ["m0", "m1", "after-legacy"]
