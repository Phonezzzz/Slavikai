from __future__ import annotations

import asyncio
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from server.http.common.chat_cancellation import ChatCancellationRegistry
from server.ui_hub import MessageHistoryConflictError, SessionReplacedError, UIHub
from server.ui_session_storage import SQLiteUISessionStorage
from shared.ordinary_ask import OrdinaryAskPublicationClaim
from shared.project_pin import ProjectPin
from shared.task_run import RunScope, sha256_hex


async def setup(tmp_path, *, pin=None, max_messages=500, identity_wired=True, shared_lock=True):
    lock = asyncio.Lock()
    registry = ChatCancellationRegistry(lock=lock)
    store = SQLiteUISessionStorage(tmp_path / "session.db")
    hub = UIHub(
        storage=store,
        lock=lock if shared_lock else asyncio.Lock(),
        active_generation_provider=registry.snapshot_now,
        active_generation_identity=(registry.is_current_generation_now if identity_wired else None),
        max_messages_per_session=max_messages,
    )
    sid = await hub.create_session("owner", connected_pin=pin)
    incarnation = await hub.capture_owned_session_incarnation(sid, "owner")
    request_id = uuid.uuid4().hex
    generation = await registry.start(session_id=sid, stream_id=uuid.uuid4().hex)
    return (
        hub,
        store,
        registry,
        generation,
        dict(
            principal_id="owner",
            session_id=sid,
            expected_incarnation=incarnation,
            request_id=request_id,
            generation=generation,
            deadline_monotonic=time.monotonic() + 30,
        ),
    )


def claim(turn, text):
    return OrdinaryAskPublicationClaim(
        scope=RunScope(turn.principal_id, turn.session_id),
        task_run_id=str(uuid.uuid4()),
        attempt_id=str(uuid.uuid4()),
        submission_id=str(uuid.uuid4()),
        version=2,
        created_at=datetime.now(UTC).isoformat(),
        session_lineage_id=turn.session_lineage_id,
        assistant_message_id=turn.assistant_message_id,
        parent_user_message_id=turn.input_reference.message_id,
        source_transcript_cas=turn.transcript_cas,
        provider_attempt_id=str(uuid.uuid4()),
        request_digest="a" * 64,
        receipt_digest="b" * 64,
        output_digest=sha256_hex(text),
    )


def test_durable_capture_and_publication_are_exact(tmp_path):
    async def run():
        hub, store, _, _, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        assert turn.input_reference.message_id == args["request_id"]
        assert turn.ui_goal.digest == turn.input_reference.digest
        assert turn.input_reference.role == "user"
        assert turn.input_reference.lane == "chat"
        assert turn.source_frame.find("hello") >= 0
        source = store.find_original_message(
            turn.session_id,
            turn.principal_id,
            turn.input_reference.message_id,
            expected_transcript_revision=turn.transcript_cas,
        )
        assert source["content"] == "hello"
        assert source["seq"] == turn.input_reference.sequence
        for content in ("hello", "other"):
            with pytest.raises(MessageHistoryConflictError):
                await hub.capture_ordinary_text_turn(content=content, **args)
        receipt = await hub.publish_ordinary_text_answer(
            turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
        )
        assert receipt.output_digest == sha256_hex("reply")
        assert receipt.source_transcript_cas == turn.transcript_cas
        assert receipt.persisted_transcript_cas != turn.transcript_cas
        messages = await hub.get_messages(turn.session_id)
        assert [(m["role"], m["content"]) for m in messages] == [
            ("user", "hello"),
            ("assistant", "reply"),
        ]
        for response in ("reply", "different"):
            with pytest.raises(MessageHistoryConflictError):
                await hub.publish_ordinary_text_answer(
                    turn, claim(turn, response), response, check_claim_current=lambda: None
                )
        assert len(await hub.get_messages(turn.session_id)) == 2

    asyncio.run(run())


@pytest.mark.parametrize("change", ["stop", "deadline", "history", "parent", "output"])
def test_publication_refuses_changed_fence(tmp_path, change):
    async def run():
        hub, _, registry, _, args = await setup(tmp_path)
        if change == "deadline":
            args["deadline_monotonic"] = time.monotonic() + 0.3
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        publication_claim = claim(turn, "reply")
        if change == "stop":
            await registry.request_cancel(turn.session_id, turn.generation_id)
        elif change == "deadline":
            await asyncio.sleep(max(0, turn.deadline_monotonic - time.monotonic()) + 0.01)
        elif change == "history":
            await hub.append_message(
                turn.session_id, hub.create_message(role="user", content="new")
            )
        elif change == "parent":
            publication_claim = replace(publication_claim, parent_user_message_id=uuid.uuid4().hex)
        elif change == "output":
            publication_claim = replace(publication_claim, output_digest="b" * 64)
        with pytest.raises(MessageHistoryConflictError):
            await hub.publish_ordinary_text_answer(
                turn, publication_claim, "reply", check_claim_current=lambda: None
            )
        assert all(m["role"] != "assistant" for m in await hub.get_messages(turn.session_id))

    asyncio.run(run())


def test_current_source_and_receipt_fence_callback(tmp_path):
    async def run():
        hub, _, _, _, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        calls = []
        assert (
            await hub.run_if_ordinary_text_current(turn, lambda: calls.append("admitted")) is None
        )
        receipt = await hub.publish_ordinary_text_answer(
            turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
        )
        with pytest.raises(MessageHistoryConflictError):
            await hub.run_if_ordinary_text_current(turn, lambda: calls.append("stale"))
        with pytest.raises(MessageHistoryConflictError):
            await hub.run_if_ordinary_text_current(
                turn,
                lambda: calls.append("forged"),
                receipt=replace(receipt, original_digest="f" * 64),
            )
        await hub.run_if_ordinary_text_current(
            turn, lambda: calls.append("accepted"), receipt=receipt
        )
        assert calls == ["admitted", "accepted"]
        await hub.append_message(turn.session_id, hub.create_message(role="user", content="new"))
        with pytest.raises(MessageHistoryConflictError):
            await hub.run_if_ordinary_text_current(
                turn, lambda: calls.append("stale"), receipt=receipt
            )
        assert calls == ["admitted", "accepted"]

    asyncio.run(run())


def test_foreign_pinned_and_stopped_capture_refused(tmp_path):
    async def run():
        hub, _, registry, _, args = await setup(tmp_path, pin=ProjectPin("project", "a" * 64))
        with pytest.raises(KeyError):
            await hub.capture_ordinary_text_turn(
                content="hello", **(args | {"principal_id": "foreign"})
            )
        with pytest.raises(MessageHistoryConflictError):
            await hub.capture_ordinary_text_turn(content="hello", **args)
        assert not await hub.get_messages(args["session_id"])
        hub, _, registry, _, args = await setup(tmp_path / "ordinary")
        await registry.request_cancel(args["session_id"], args["generation"].stream_id)
        with pytest.raises(MessageHistoryConflictError):
            await hub.capture_ordinary_text_turn(content="hello", **args)
        assert not await hub.get_messages(args["session_id"])

    asyncio.run(run())


def test_erased_original_cannot_replay_after_pair_deleted(tmp_path):
    async def run():
        hub, _, registry, generation, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        receipt = await hub.publish_ordinary_text_answer(
            turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
        )
        await hub.delete_last_message_pair(
            turn.session_id,
            expected_assistant_message_id=receipt.assistant_message_id,
            principal_id=turn.principal_id,
            expected_incarnation=turn.incarnation,
        )
        with pytest.raises(MessageHistoryConflictError):
            await hub.run_if_ordinary_text_current(turn, lambda: None, receipt=receipt)
        await registry.finish(generation)
        successor_generation = await registry.start(
            session_id=turn.session_id, stream_id=uuid.uuid4().hex
        )
        with pytest.raises(MessageHistoryConflictError):
            await hub.capture_ordinary_text_turn(
                content="hello", **(args | {"generation": successor_generation})
            )
        assert not await hub.get_messages(args["session_id"])

    asyncio.run(run())


def test_replacement_refuses_stale_publication(tmp_path):
    async def run():
        hub, _, _, _, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        await hub.delete_session(turn.session_id)
        await hub.get_or_create_session(turn.session_id, "owner")
        with pytest.raises(SessionReplacedError):
            await hub.publish_ordinary_text_answer(
                turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
            )
        assert not await hub.get_messages(turn.session_id)

    asyncio.run(run())


def test_deadline_inside_sql_transaction_rolls_back(tmp_path, monkeypatch):
    async def run():
        hub, store, _, _, args = await setup(tmp_path)
        args["deadline_monotonic"] = time.monotonic() + 0.5
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        original = store._persist_hot_transcript_delta
        entered = threading.Event()

        def slow(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            time.sleep(max(0, turn.deadline_monotonic - time.monotonic()) + 0.01)
            return result

        monkeypatch.setattr(store, "_persist_hot_transcript_delta", slow)
        with pytest.raises(MessageHistoryConflictError):
            await hub.publish_ordinary_text_answer(
                turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
            )
        assert entered.is_set(), "the SQL write must have begun before expiry"
        assert [m["role"] for m in await hub.get_messages(turn.session_id)] == ["user"]
        assert (
            store.find_original_message(
                turn.session_id,
                turn.principal_id,
                turn.assistant_message_id,
                expected_transcript_revision=turn.transcript_cas,
            )
            is None
        )

    asyncio.run(run())


def test_stop_serializes_against_publication_and_blocks_acceptance(tmp_path, monkeypatch):
    async def run():
        hub, store, registry, _, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        entered, release = threading.Event(), threading.Event()
        original = store._persist_hot_transcript_delta

        def gate(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            assert release.wait(timeout=5)
            return result

        monkeypatch.setattr(store, "_persist_hot_transcript_delta", gate)
        publishing = asyncio.create_task(
            hub.publish_ordinary_text_answer(
                turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
            )
        )
        assert await asyncio.to_thread(entered.wait, 5)
        stopped = asyncio.create_task(registry.request_cancel(turn.session_id, turn.generation_id))
        await asyncio.sleep(0)
        assert not stopped.done()
        release.set()
        receipt = await publishing
        await stopped
        with pytest.raises(MessageHistoryConflictError):
            await hub.run_if_ordinary_text_current(turn, lambda: None, receipt=receipt)

    asyncio.run(run())


def test_cold_original_is_revalidated_without_hot_tail(tmp_path):
    async def run():
        hub, _, _, _, args = await setup(tmp_path, max_messages=1)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        receipt = await hub.publish_ordinary_text_answer(
            turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
        )
        assert [m["role"] for m in await hub.get_messages(turn.session_id)] == ["assistant"]
        assert await hub.run_if_ordinary_text_current(turn, lambda: "ok", receipt=receipt) == "ok"

    asyncio.run(run())


def test_restart_refuses_stale_incarnation_and_durable_duplicate(tmp_path):
    async def run():
        hub, store, _, _, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        lock = asyncio.Lock()
        registry = ChatCancellationRegistry(lock=lock)
        restarted = UIHub(
            storage=store,
            lock=lock,
            active_generation_provider=registry.snapshot_now,
            active_generation_identity=registry.is_current_generation_now,
        )
        successor_generation = await registry.start(
            session_id=turn.session_id, stream_id=uuid.uuid4().hex
        )
        with pytest.raises(SessionReplacedError):
            await restarted.publish_ordinary_text_answer(
                turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
            )
        successor = await restarted.capture_owned_session_incarnation(
            turn.session_id, turn.principal_id
        )
        with pytest.raises(MessageHistoryConflictError):
            await restarted.capture_ordinary_text_turn(
                content="hello",
                **(args | {"expected_incarnation": successor, "generation": successor_generation}),
            )
        assert [m["role"] for m in await restarted.get_messages(turn.session_id)] == ["user"]

    asyncio.run(run())


def test_reused_stream_id_cannot_revive_finished_generation(tmp_path):
    async def run():
        hub, _, registry, generation, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        await registry.finish(generation)
        await registry.start(session_id=turn.session_id, stream_id=turn.generation_id)
        with pytest.raises(MessageHistoryConflictError):
            await hub.publish_ordinary_text_answer(
                turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
            )
        assert [m["role"] for m in await hub.get_messages(turn.session_id)] == ["user"]

    asyncio.run(run())


def test_run_claim_check_refusal_leaves_only_user_original(tmp_path):
    async def run():
        hub, store, _, _, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)

        def refused():
            raise RuntimeError("Run claim is closed")

        with pytest.raises(RuntimeError, match="claim is closed"):
            await hub.publish_ordinary_text_answer(
                turn, claim(turn, "reply"), "reply", check_claim_current=refused
            )
        with pytest.raises(MessageHistoryConflictError):
            await hub.publish_ordinary_text_answer(
                turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
            )
        assert [m["role"] for m in await hub.get_messages(turn.session_id)] == ["user"]
        assert (
            store.find_original_message(
                turn.session_id,
                turn.principal_id,
                turn.assistant_message_id,
                expected_transcript_revision=turn.transcript_cas,
            )
            is None
        )

    asyncio.run(run())


def test_exact_duplicate_original_does_not_rotate_cas(tmp_path, monkeypatch):
    async def run():
        hub, store, _, _, args = await setup(tmp_path)
        created = datetime.now(UTC).isoformat()
        monkeypatch.setattr("server.ui_hub._utc_iso_now", lambda: created)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        with pytest.raises(MessageHistoryConflictError):
            await hub.capture_ordinary_text_turn(content="hello", **args)
        assert (
            store.find_original_message(
                turn.session_id,
                turn.principal_id,
                turn.request_id,
                expected_transcript_revision=turn.transcript_cas,
            )["created_at"]
            == created
        )
        assert len(await hub.get_messages(turn.session_id)) == 1

    asyncio.run(run())


def test_capture_matches_existing_exact_survivor_contract(tmp_path):
    from shared.dialogue_references import DialogueReferences

    async def run():
        hub, _, _, _, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello\nworld", **args)
        refs = DialogueReferences(
            scope=RunScope(turn.principal_id, turn.session_id),
            task_run_id=uuid.uuid4().hex,
            task_id=uuid.uuid4().hex,
            task_revision=1,
            attempt_id=uuid.uuid4().hex,
            session_lineage_id=turn.session_lineage_id,
            admission_transcript_cas=turn.transcript_cas,
            admission_request_fingerprint="a" * 64,
            inputs=(turn.input_reference,),
            ui_goal=turn.ui_goal,
        )
        proof = await hub.resolve_surviving_dialogue(
            refs,
            principal_id=turn.principal_id,
            session_id=turn.session_id,
            expected_current_transcript_cas=turn.transcript_cas,
            expected_incarnation=turn.incarnation,
        )
        assert proof.framed_text == turn.source_frame

    asyncio.run(run())


def test_counterfeit_generation_with_same_stream_identity_cannot_capture(tmp_path):
    async def run():
        hub, _, registry, generation, args = await setup(tmp_path)
        counterfeit = replace(generation, token=asyncio.Event(), finished=asyncio.Event())
        with pytest.raises(MessageHistoryConflictError):
            await hub.capture_ordinary_text_turn(
                content="hello", **(args | {"generation": counterfeit})
            )
        assert not await hub.get_messages(args["session_id"])
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        await registry.request_cancel(turn.session_id, turn.generation_id)
        assert generation.token.is_set()
        assert not counterfeit.token.is_set()
        with pytest.raises(MessageHistoryConflictError):
            await hub.publish_ordinary_text_answer(
                turn, claim(turn, "reply"), "reply", check_claim_current=lambda: None
            )

    asyncio.run(run())


def test_display_snapshot_without_identity_provider_refuses_ordinary_capture(tmp_path):
    async def run():
        hub, _, _, _, args = await setup(tmp_path, identity_wired=False)
        with pytest.raises(MessageHistoryConflictError):
            await hub.capture_ordinary_text_turn(content="hello", **args)
        assert not await hub.get_messages(args["session_id"])

    asyncio.run(run())


def test_identity_provider_with_wrong_lock_refuses_ordinary_capture(tmp_path):
    async def run():
        hub, _, _, _, args = await setup(tmp_path, shared_lock=False)
        with pytest.raises(MessageHistoryConflictError):
            await hub.capture_ordinary_text_turn(content="hello", **args)
        assert not await hub.get_messages(args["session_id"])

    asyncio.run(run())


def test_constructed_turn_cannot_rebind_original_to_new_active_generation(tmp_path):
    async def run():
        hub, _, registry, generation, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        await registry.finish(generation)
        successor = await registry.start(session_id=turn.session_id, stream_id=uuid.uuid4().hex)
        rebound = replace(turn, generation=successor)
        with pytest.raises(MessageHistoryConflictError):
            await hub.run_if_ordinary_text_current(rebound, lambda: "should not admit")
        with pytest.raises(MessageHistoryConflictError):
            await hub.publish_ordinary_text_answer(
                rebound, claim(rebound, "reply"), "reply", check_claim_current=lambda: None
            )
        assert [m["role"] for m in await hub.get_messages(turn.session_id)] == ["user"]

    asyncio.run(run())


def test_failed_admission_leaves_user_original_without_retry_capability(tmp_path):
    async def run():
        hub, _, _, _, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)

        def refuse_admission():
            raise RuntimeError("Run admission refused")

        with pytest.raises(RuntimeError, match="admission refused"):
            await hub.run_if_ordinary_text_current(turn, refuse_admission)
        with pytest.raises(MessageHistoryConflictError):
            await hub.run_if_ordinary_text_current(turn, lambda: "retry forbidden")
        assert [m["role"] for m in await hub.get_messages(turn.session_id)] == ["user"]

    asyncio.run(run())


def test_cancelled_fenced_publication_installs_committed_state_before_unlock(tmp_path, monkeypatch):
    async def run():
        hub, store, _, _, args = await setup(tmp_path)
        turn = await hub.capture_ordinary_text_turn(content="hello", **args)
        entered, release, fence_exited = threading.Event(), threading.Event(), threading.Event()
        loop_thread = threading.get_ident()
        original = store.save_session_hot_delta

        @contextmanager
        def fence():
            assert threading.get_ident() != loop_thread
            try:
                yield
            finally:
                fence_exited.set()

        def gate(*args, **kwargs):
            entered.set()
            assert release.wait(5)
            assert not fence_exited.is_set()
            return original(*args, **kwargs)

        monkeypatch.setattr(store, "save_session_hot_delta", gate)
        publishing = asyncio.create_task(
            hub.publish_ordinary_text_answer(
                turn,
                claim(turn, "reply"),
                "reply",
                check_claim_current=lambda: None,
                hold_claim_fence=fence,
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            publishing.cancel()
            await asyncio.sleep(0)
            publishing.cancel()
            await asyncio.sleep(0)
            reading = asyncio.create_task(hub.get_messages(turn.session_id))
            await asyncio.sleep(0)
            assert not publishing.done()
            assert not reading.done()
            assert not fence_exited.is_set()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await publishing
            assert fence_exited.is_set()
            assert [m["role"] for m in await reading] == ["user", "assistant"]
            assert [m["role"] for m in store.load_sessions()[0].messages] == ["user", "assistant"]
            with pytest.raises(MessageHistoryConflictError):
                await hub.run_if_ordinary_text_current(turn, lambda: None)
        finally:
            release.set()

    asyncio.run(run())
