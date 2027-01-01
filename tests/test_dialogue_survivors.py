"""Synthetic original-reference resolution; no model, dispatch or raw persisted copy."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import uuid
from dataclasses import replace
from pathlib import Path

import pytest

from server.ui_hub import UIHub
from server.ui_session_storage import SQLiteUISessionStorage
from shared.dialogue_references import DialogueReferences, InputReference, UIGoalReference
from shared.task_run import RunScope, canonical_json

OWNER = "owner"


def original_ref(original: dict) -> InputReference:
    # Independent canonical fixture digest: exact durable metadata and content.
    digest = hashlib.sha256(
        canonical_json(
            {
                "schema_version": 1,
                "message_id": original["message_id"],
                "lane": original["lane"],
                "role": original["role"],
                "parent_user_message_id": original["parent_user_message_id"],
                "sequence": original["seq"],
                "content": original["content"],
                "created_at": original["created_at"],
                "trace_id": original["trace_id"],
                "attachments": original["attachments"],
            }
        ).encode("utf-8")
    ).hexdigest()
    return InputReference(
        original["message_id"],
        original["lane"],
        original["role"],
        original["parent_user_message_id"],
        original["seq"],
        digest,
    )


async def prepare(store: SQLiteUISessionStorage, *, hot_limit: int = 2):
    hub = UIHub(storage=store, legacy_principal_id=OWNER, max_messages_per_session=hot_limit)
    sid = await hub.create_session(OWNER)
    question = hub.create_message(role="user", content="synthetic π")
    answer = hub.create_message(
        role="assistant",
        content='synthetic "answer"',
        parent_user_message_id=question["message_id"],
    )
    for msg in (question, answer):
        await hub.append_message(sid, msg)
    record = store.load_sessions()[0]
    inputs = tuple(original_ref(original) for original in record.messages)
    refs = DialogueReferences(
        scope=RunScope(OWNER, sid),
        task_run_id=uuid.uuid4().hex,
        task_id=uuid.uuid4().hex,
        task_revision=1,
        attempt_id=uuid.uuid4().hex,
        session_lineage_id=record.lineage_id,
        admission_transcript_cas=store.get_transcript_revision(sid, OWNER),
        admission_request_fingerprint="a" * 64,
        inputs=inputs,
        ui_goal=UIGoalReference(inputs[0].message_id, inputs[0].digest),
    )
    return hub, sid, refs, question, answer


async def resolve(hub: UIHub, refs: DialogueReferences, *, revision: str | None = None, **kwargs):
    return await hub.resolve_surviving_dialogue(
        refs,
        principal_id=kwargs.pop("principal_id", OWNER),
        session_id=kwargs.pop("session_id", refs.scope.session_id),
        expected_current_transcript_cas=revision or refs.admission_transcript_cas,
        **kwargs,
    )


def test_ordered_cold_originals_restart_and_explicit_revalidation(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    store = SQLiteUISessionStorage(path)

    async def run() -> None:
        hub, sid, refs, question, answer = await prepare(store)
        proof = await resolve(hub, refs)
        initial = json.loads(proof.framed_text)
        assert [x["content"] for x in initial["messages"]] == ["synthetic π", 'synthetic "answer"']
        assert proof.transcript_cas == refs.admission_transcript_cas
        assert not proof.revalidated
        assert proof.references_digest == hashlib.sha256(refs.to_json().encode()).hexdigest()
        assert proof.frame_digest == hashlib.sha256(proof.framed_text.encode()).hexdigest()
        assert proof.framed_text not in repr(proof)
        for _ in range(3):
            await hub.append_message(sid, hub.create_message(role="user", content="unrelated"))
        assert question["message_id"] not in [m["message_id"] for m in await hub.get_messages(sid)]
        with pytest.raises(ValueError) as err:
            await resolve(hub, refs)
        assert err.value.code == "stale"
        new_cas = store.get_transcript_revision(sid, OWNER)
        reopened = UIHub(storage=SQLiteUISessionStorage(path), legacy_principal_id=OWNER)
        recovered = await resolve(reopened, refs, revision=new_cas)
        assert recovered.revalidated and recovered.transcript_cas == new_cas
        assert recovered.framed_text == proof.framed_text
        old_incarnation = await hub.capture_owned_session_incarnation(sid, OWNER)
        with pytest.raises(ValueError) as err:
            await resolve(reopened, refs, revision=new_cas, expected_incarnation=old_incarnation)
        assert err.value.code == "replaced"

    asyncio.run(run())


def test_erase_hot_and_cold_parent_refuses_entire_proof(tmp_path: Path) -> None:
    from server.ui_session_storage import TranscriptDelta

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, sid, refs, question, answer = await prepare(store, hot_limit=1)
        # Exact parent is cold; leave its child in storage via the explicit delta.
        before = store.load_sessions()[0]
        store.save_session_hot_delta(
            before,
            TranscriptDelta(erased_message_ids=(question["message_id"],)),
            expected_security_revision=before.security_revision,
            expected_transcript_revision=store.get_transcript_revision(sid, OWNER),
        )
        reopened = UIHub(storage=store, legacy_principal_id=OWNER)
        assert any(
            m["message_id"] == answer["message_id"] for m in store.load_sessions()[0].messages
        )
        with pytest.raises(ValueError) as err:
            await resolve(reopened, refs, revision=store.get_transcript_revision(sid, OWNER))
        assert err.value.code == "erased"

    asyncio.run(run())


def test_replacement_same_id_same_text_cannot_recover(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, sid, refs, _, _ = await prepare(store)
        original = store.load_sessions()[0]
        assert await hub.import_sessions([original], principal_id=OWNER, mode="merge") == 1
        with pytest.raises(ValueError) as err:
            await resolve(hub, refs, revision=store.get_transcript_revision(sid, OWNER))
        assert err.value.code == "replaced"

    asyncio.run(run())


def test_scope_and_current_cas_fail_closed(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, sid, refs, _, _ = await prepare(store)
        for kwargs in ({"principal_id": "foreign"}, {"principal_id": ""}, {"session_id": "other"}):
            with pytest.raises(ValueError) as err:
                await resolve(hub, refs, **kwargs)
            assert err.value.code == "unavailable"
        with pytest.raises(ValueError) as err:
            await resolve(hub, refs, revision="not-canonical")
        assert err.value.code == "malformed"
        forged = replace(refs, inputs=(replace(refs.inputs[0], digest="b" * 64),), ui_goal=None)
        with pytest.raises(ValueError) as err:
            await resolve(hub, forged)
        assert err.value.code == "replaced"
        with pytest.raises(ValueError):
            replace(refs, inputs=(refs.inputs[0], refs.inputs[0]), ui_goal=None)
        with pytest.raises(ValueError):
            replace(refs, session_lineage_id=uuid.uuid4().hex)

    asyncio.run(run())


def test_hot_regeneration_and_missing_old_id_refuse(tmp_path: Path) -> None:
    from server.ui_session_storage import TranscriptDelta

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, sid, refs, question, answer = await prepare(store, hot_limit=5)
        replacement = hub.create_message(
            role="assistant", content="new answer", parent_user_message_id=question["message_id"]
        )
        record = store.load_sessions()[0]
        store.save_session_hot_delta(
            record,
            TranscriptDelta(
                accepted_messages=(replacement,),
                erased_message_ids=(answer["message_id"],),
                replacement_ids=((answer["message_id"], replacement["message_id"]),),
            ),
            expected_security_revision=record.security_revision,
            expected_transcript_revision=store.get_transcript_revision(sid, OWNER),
        )
        reopened = UIHub(storage=store, legacy_principal_id=OWNER)
        with pytest.raises(ValueError) as err:
            await resolve(reopened, refs, revision=store.get_transcript_revision(sid, OWNER))
        assert err.value.code == "erased"
        # Deliberately corrupt a synthetic DB to represent a missing legacy row.
        # No fallback to current answer, by ID or similarity.
        fresh = replace(
            refs,
            inputs=tuple(original_ref(row) for row in store.load_sessions()[0].messages),
            admission_transcript_cas=store.get_transcript_revision(sid, OWNER),
        )
        with sqlite3.connect(store._db_path) as conn:
            conn.execute(
                "DELETE FROM chat_messages WHERE message_id=?", (replacement["message_id"],)
            )
        with pytest.raises(ValueError) as err:
            await resolve(reopened, fresh)
        assert err.value.code == "missing"

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["content", "sequence", "role", "lane", "parent", "metadata"])
def test_any_bound_row_mismatch_refuses_without_substitute(tmp_path: Path, kind: str) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, _, refs, _, answer = await prepare(store)
        # Exact raw row mismatch despite unchanged scope / CAS simulates
        # corrupted storage; do not normalize it into the original proof.
        if kind == "lane":
            with sqlite3.connect(store._db_path) as conn:
                conn.execute(
                    "INSERT INTO workspace_messages SELECT * FROM chat_messages WHERE message_id=?",
                    (answer["message_id"],),
                )
                conn.execute(
                    "DELETE FROM chat_messages WHERE message_id=?", (answer["message_id"],)
                )
        else:
            field, value = {
                "content": ("content", "changed"),
                "sequence": ("seq", 999),
                "role": ("role", "user"),
                "parent": ("parent_user_message_id", uuid.uuid4().hex),
                "metadata": ("created_at", "different timestamp"),
            }[kind]
            with sqlite3.connect(store._db_path) as conn:
                conn.execute(
                    f"UPDATE chat_messages SET {field}=? WHERE message_id=?",
                    (value, answer["message_id"]),
                )
        with pytest.raises(ValueError) as err:
            await resolve(hub, refs)
        assert err.value.code == "replaced"

    asyncio.run(run())


def test_duplicate_legacy_id_in_both_lanes_is_ambiguous(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, _, refs, question, _ = await prepare(store)
        with sqlite3.connect(store._db_path) as conn:
            conn.execute(
                "INSERT INTO workspace_messages SELECT * FROM chat_messages WHERE message_id=?",
                (question["message_id"],),
            )
        with pytest.raises(ValueError) as err:
            await resolve(hub, refs)
        assert err.value.code == "replaced"

    asyncio.run(run())


@pytest.mark.parametrize(
    ("content", "attachments", "expected"),
    [
        ("π" * 9000, [], "overlong"),
        ("\x00" * 3000, [], "overlong"),
        (
            "short",
            [{"name": "synthetic.txt", "mime": "text/plain", "content": "synthetic"}],
            "unsupported",
        ),
    ],
)
def test_raw_utf8_frame_and_attachment_bounds(
    tmp_path: Path, content: str, attachments: list[dict[str, str]], expected: str
) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, sid, refs, _, _ = await prepare(store)
        message = hub.create_message(role="user", content=content, attachments=attachments)
        await hub.append_message(sid, message)
        selected = next(
            row
            for row in store.load_sessions()[0].messages
            if row["message_id"] == message["message_id"]
        )
        ref = original_ref(selected)
        updated = replace(
            refs,
            inputs=(ref,),
            ui_goal=None,
            admission_transcript_cas=store.get_transcript_revision(sid, OWNER),
        )
        with pytest.raises(ValueError) as err:
            await resolve(hub, updated)
        assert err.value.code == expected

    asyncio.run(run())


def test_strict_reference_count_and_order_and_canonical_legacy_refusal(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, sid, refs, _, _ = await prepare(store)
        inputs = tuple(
            InputReference(uuid.uuid4().hex, "chat", "user", None, i, "a" * 64)
            for i in range(1, 98)
        )
        with pytest.raises(ValueError):
            replace(refs, inputs=inputs, ui_goal=None)
        with pytest.raises(ValueError):
            replace(refs, inputs=tuple(reversed(refs.inputs)))
        with pytest.raises(ValueError):
            replace(refs, inputs=(refs.inputs[1],), ui_goal=None)
        with pytest.raises(ValueError) as err:
            await resolve(hub, refs, expected_incarnation="bad")
        assert err.value.code == "malformed"
        foreign_scope = replace(refs, scope=RunScope("foreign", sid))
        with pytest.raises(ValueError) as err:
            store.resolve_surviving_dialogue(
                foreign_scope,
                principal_id="foreign",
                session_id=sid,
                expected_current_transcript_cas=refs.admission_transcript_cas,
            )
        assert err.value.code == "unavailable"
        for bad in ("a" * 32, "4.0008e+19"):
            with pytest.raises(ValueError):
                replace(refs, admission_transcript_cas=bad)

    asyncio.run(run())


def test_query_only_connection_and_readonly_hub_do_not_mutate(tmp_path: Path, monkeypatch) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        _, sid, refs, _, _ = await prepare(store)
        readonly = UIHub(storage=store, legacy_principal_id=OWNER, read_only=True)
        with sqlite3.connect(store._db_path) as conn:
            before = list(conn.iterdump())
        traces: list[str] = []
        original_connect = store._connect

        def observed():
            conn = original_connect()
            conn.set_trace_callback(traces.append)
            return conn

        monkeypatch.setattr(store, "_connect", observed)
        proof = await resolve(readonly, refs)
        assert proof.transcript_cas == refs.admission_transcript_cas
        assert any("query_only=ON" in statement for statement in traces)
        assert not any(
            statement.lstrip()
            .upper()
            .startswith(("INSERT", "UPDATE", "DELETE", "ALTER", "CREATE", "DROP", "REPLACE"))
            for statement in traces
        )
        with sqlite3.connect(store._db_path) as conn:
            assert list(conn.iterdump()) == before

    asyncio.run(run())


def test_one_snapshot_even_if_other_synthetic_writer_commits(tmp_path: Path, monkeypatch) -> None:
    import threading

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, sid, refs, _, answer = await prepare(store)
        entered, release = threading.Event(), threading.Event()
        original = store._assert_not_erased

        def gated(conn, *args):
            original(conn, *args)
            if conn.execute("PRAGMA query_only").fetchone()[0]:
                entered.set()
                assert release.wait(5)

        monkeypatch.setattr(store, "_assert_not_erased", gated)
        pending = asyncio.create_task(resolve(hub, refs))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            # Simulate a prohibited second writer against disposable storage.
            # The existing BEGIN snapshot must not mix old CAS and new content.
            with sqlite3.connect(store._db_path) as conn:
                conn.execute(
                    "UPDATE chat_messages SET content='changed' WHERE message_id=?",
                    (answer["message_id"],),
                )
                conn.execute(
                    "UPDATE ui_storage_meta SET value=? WHERE key LIKE 'transcript_revision:%'",
                    ("rev:" + "f" * 32,),
                )
        finally:
            release.set()
        proof = await asyncio.wait_for(pending, 5)
        assert 'synthetic \\"answer\\"' in proof.framed_text
        with pytest.raises(ValueError) as err:
            await resolve(hub, refs)
        assert err.value.code == "stale"

    asyncio.run(run())


def test_hub_mutation_waits_for_coherent_proof(tmp_path: Path, monkeypatch) -> None:
    import threading

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, sid, refs, _, _ = await prepare(store)
        entered, release = threading.Event(), threading.Event()
        original = store._assert_not_erased

        def gated(conn, *args):
            original(conn, *args)
            if conn.execute("PRAGMA query_only").fetchone()[0]:
                entered.set()
                assert release.wait(5)

        monkeypatch.setattr(store, "_assert_not_erased", gated)
        proof_task = asyncio.create_task(resolve(hub, refs))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            append = asyncio.create_task(
                hub.append_message(sid, hub.create_message(role="user", content="after proof"))
            )
            await asyncio.sleep(0)
            assert not append.done()
        finally:
            release.set()
        proof = await asyncio.wait_for(proof_task, 5)
        assert proof.transcript_cas == refs.admission_transcript_cas
        await asyncio.wait_for(append, 5)
        assert store.get_transcript_revision(sid, OWNER) != proof.transcript_cas

    asyncio.run(run())


def test_malformed_sql_text_refuses_without_driver_payload(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, _, refs, _, answer = await prepare(store)
        with sqlite3.connect(store._db_path) as conn:
            conn.execute(
                "UPDATE chat_messages SET content=CAST(X'FF' AS TEXT) WHERE message_id=?",
                (answer["message_id"],),
            )
        with pytest.raises(ValueError) as err:
            await resolve(hub, refs)
        assert err.value.code == "unavailable"
        assert str(err.value) == "Original reference resolution refused: unavailable"
        assert err.value.__suppress_context__

    asyncio.run(run())


def test_exact_interleaved_chat_workspace_order_and_parents(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, sid, base, _, _ = await prepare(store)
        q_chat = hub.create_message(role="user", lane="chat", content="chat question")
        q_work = hub.create_message(role="user", lane="workspace", content="workspace question")
        a_chat = hub.create_message(
            role="assistant",
            lane="chat",
            content="chat answer",
            parent_user_message_id=q_chat["message_id"],
        )
        a_work = hub.create_message(
            role="assistant",
            lane="workspace",
            content="workspace answer",
            parent_user_message_id=q_work["message_id"],
        )
        synthetic = (q_chat, q_work, a_chat, a_work)
        for msg in synthetic:
            await hub.append_message(sid, msg, lane=msg["lane"])
        selected_ids = {msg["message_id"] for msg in synthetic}
        refs = replace(
            base,
            ui_goal=None,
            admission_transcript_cas=store.get_transcript_revision(sid, OWNER),
            inputs=tuple(
                original_ref(row)
                for row in store.load_sessions()[0].messages
                if row["message_id"] in selected_ids
            ),
        )
        proof = await resolve(hub, refs)
        rows = json.loads(proof.framed_text)["messages"]
        assert [row["message_id"] for row in rows] == [msg["message_id"] for msg in synthetic]
        assert [row["lane"] for row in rows] == ["chat", "workspace", "chat", "workspace"]
        assert rows[2]["parent_user_message_id"] == rows[0]["message_id"]
        assert rows[3]["parent_user_message_id"] == rows[1]["message_id"]
        with pytest.raises(ValueError):
            replace(
                refs,
                inputs=(
                    *refs.inputs[:3],
                    replace(refs.inputs[3], parent_user_message_id=refs.inputs[0].message_id),
                ),
            )

    asyncio.run(run())


def test_exact_max_reference_count_with_cold_originals_is_bounded(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "sessions.db")
        hub, sid, base, _, _ = await prepare(store)
        for _ in range(94):
            await hub.append_message(sid, hub.create_message(role="user", content="x"))
        refs = replace(
            base,
            ui_goal=None,
            admission_transcript_cas=store.get_transcript_revision(sid, OWNER),
            inputs=tuple(original_ref(row) for row in store.load_sessions()[0].messages),
        )
        assert len(refs.inputs) == 96
        proof = await resolve(hub, refs)
        assert len(json.loads(proof.framed_text)["messages"]) == 96
        assert len(proof.framed_text.encode("utf-8")) <= 16 * 1024

    asyncio.run(run())
