"""E06 initial/select/reconnect snapshot: active_generation + run_stop.

Every snapshot path a tab can land on -- session GET (initial load,
select/switch), session create, /ui/api/state, /ui/api/status, the
SSE initial session.workflow event and live workflow events, mode
mutation and runtime-init answers -- carries the live generation
and the run_stop settlement as one pair, read under the shared
hub/registry lock, so the first frame shows the same generation
and unconfirmed STOP as state/status instead of waiting for a
resync. The reconnect subscribe+replay+snapshot section is atomic:
replayed events predate the snapshot, live-queued events postdate
it, none lands in both.
"""

from __future__ import annotations

# ruff: noqa: F403,F405
import asyncio

from .fakes import *

UNCONFIRMED = {
    "attempted": True,
    "settled": False,
    "unconfirmed": True,
    "reason": "unconfirmed_stop",
    "stream_id": "s-1",
    "covers": ["host_bridge_processes"],
}


async def _session(client) -> tuple[str, object]:
    status_resp = await client.get("/ui/api/status")
    session_id = (await status_resp.json())["session_id"]
    assert isinstance(session_id, str)
    return session_id, client.server.app["ui_hub"]


async def _seed_cancelling_with_unconfirmed_stop(client, session_id: str, hub) -> object:
    registry = client.server.app["chat_cancellation_registry"]
    generation = await registry.start(session_id=session_id, stream_id="s-1")
    await hub.claim_run_stop_generation(session_id, "s-1")
    await registry.request_cancel(session_id)
    assert await hub.record_run_stop(session_id, generation_id="s-1", run_stop=dict(UNCONFIRMED))
    return generation


def test_initial_select_and_state_status_carry_the_same_pair() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub = await _session(client)
            generation = await _seed_cancelling_with_unconfirmed_stop(client, session_id, hub)
            expected_active = {"stream_id": "s-1", "cancelling": True}

            # Initial load / session select snapshot.
            resp = await client.get(f"/ui/api/sessions/{session_id}")
            session = (await resp.json())["session"]
            assert session["active_generation"] == expected_active
            assert session["run_stop"] == UNCONFIRMED

            for path in ("/ui/api/state", "/ui/api/status"):
                resp = await client.get(path, headers={"X-Slavik-Session": session_id})
                payload = await resp.json()
                assert payload["active_generation"] == expected_active, path
                assert payload["run_stop"] == UNCONFIRMED, path

            # Mode mutation answer is a workflow snapshot too.
            resp = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "plan"},
            )
            payload = await resp.json()
            assert payload["active_generation"] == expected_active
            assert payload["run_stop"] == UNCONFIRMED

            # Runtime init answer likewise (reset keeps the fact).
            resp = await client.post(
                "/ui/api/runtime/init",
                headers={"X-Slavik-Session": session_id},
                json={"confirm": True, "force": True},
            )
            payload = await resp.json()
            assert payload["active_generation"] == expected_active
            assert payload["run_stop"] == UNCONFIRMED

            registry = client.server.app["chat_cancellation_registry"]
            await registry.finish(generation)
            resp = await client.get(f"/ui/api/sessions/{session_id}")
            session = (await resp.json())["session"]
            assert session["active_generation"] is None
            assert session["run_stop"] == UNCONFIRMED
        finally:
            await client.close()

    asyncio.run(run())


def test_session_create_snapshot_carries_explicit_null_pair() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            resp = await client.post("/ui/api/sessions")
            session = (await resp.json())["session"]
            assert session["active_generation"] is None
            assert session["run_stop"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_sse_initial_and_live_workflow_events_carry_the_pair() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub = await _session(client)
            await _seed_cancelling_with_unconfirmed_stop(client, session_id, hub)

            (
                queue,
                replay,
                stale,
                status_event,
                workflow_event,
            ) = await hub.subscribe_with_initial_snapshot(session_id, last_event_id=None)
            assert replay == [] and stale is False
            payload = workflow_event["payload"]
            assert payload["active_generation"] == {"stream_id": "s-1", "cancelling": True}
            assert payload["run_stop"] == UNCONFIRMED

            # A live workflow write after the snapshot queues strictly
            # after it and carries the same pair.
            await hub.set_session_workflow(session_id, mode="plan")
            live = queue.get_nowait()
            assert live["type"] == "session.workflow"
            assert live["payload"]["active_generation"] == {
                "stream_id": "s-1",
                "cancelling": True,
            }
            assert live["payload"]["run_stop"] == UNCONFIRMED
            await hub.unsubscribe(session_id, queue)
        finally:
            await client.close()

    asyncio.run(run())


def test_reconnect_replay_predates_snapshot_and_live_postdates_it() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub = await _session(client)
            await hub.publish(
                session_id,
                {
                    "id": "anchor-1",
                    "type": "agent.activity",
                    "payload": {"session_id": session_id, "phase": "anchor"},
                },
            )
            await hub.set_session_workflow(session_id, mode="plan")
            (
                queue,
                replay,
                stale,
                _status_event,
                workflow_event,
            ) = await hub.subscribe_with_initial_snapshot(session_id, last_event_id="anchor-1")
            assert stale is False
            # The workflow write before the snapshot is replayed; the
            # snapshot already reflects it, and it is not queued live.
            assert [event["type"] for event in replay] == ["session.workflow"]
            assert workflow_event["payload"]["mode"] == "plan"
            assert queue.empty()
            # An event after the snapshot is live-only, never replayed
            # into a second delivery.
            await hub.publish(
                session_id,
                {
                    "id": "after-1",
                    "type": "agent.activity",
                    "payload": {"session_id": session_id, "phase": "after"},
                },
            )
            live = queue.get_nowait()
            assert live["id"] == "after-1"
            assert queue.empty()
            await hub.unsubscribe(session_id, queue)
        finally:
            await client.close()

    asyncio.run(run())


def test_snapshot_pair_read_under_the_shared_lock() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub = await _session(client)
            registry = client.server.app["chat_cancellation_registry"]
            # One lock for both stores: generation mutations exclude
            # snapshot reads and vice versa.
            assert registry._lock is hub._lock
            seen_locked: list[bool] = []
            original = registry.snapshot_now

            def spying_snapshot_now(sid: str):
                seen_locked.append(hub._lock.locked())
                return original(sid)

            registry.snapshot_now = spying_snapshot_now  # type: ignore[method-assign]
            hub._active_generation_provider = spying_snapshot_now
            await hub.get_session(session_id)
            await hub.get_session_workflow(session_id)
            await hub.get_session_workflow_event(session_id)
            assert seen_locked and all(seen_locked)
        finally:
            await client.close()

    asyncio.run(run())


def test_generation_snapshot_seq_orders_http_and_sse_snapshots() -> None:
    """Codex P2 on #382: delivery order across channels is not
    freshness. The (active_generation, run_stop) pair carries a
    hub-monotonic generation_snapshot_seq assigned under the
    shared lock, so a client can tell a stale SSE initial/replay
    pair from the fresher HTTP load that already restored a live
    generation. Rebuilding an unchanged pair keeps its sequence:
    a snapshot read must not mutate observable state."""

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub = await _session(client)
            headers = {"X-Slavik-Session": session_id}

            async def seqs_across_channels() -> list[int]:
                session = (await (await client.get(f"/ui/api/sessions/{session_id}")).json())[
                    "session"
                ]
                state = await (await client.get("/ui/api/state", headers=headers)).json()
                status = await (await client.get("/ui/api/status", headers=headers)).json()
                workflow_event = await hub.get_session_workflow_event(session_id)
                epochs = {
                    session["generation_snapshot_epoch"],
                    state["generation_snapshot_epoch"],
                    status["generation_snapshot_epoch"],
                    workflow_event["payload"]["generation_snapshot_epoch"],
                }
                assert len(epochs) == 1 and epochs.pop()
                return [
                    session["generation_snapshot_seq"],
                    state["generation_snapshot_seq"],
                    status["generation_snapshot_seq"],
                    workflow_event["payload"]["generation_snapshot_seq"],
                ]

            idle = await seqs_across_channels()
            assert all(isinstance(seq, int) and seq > 0 for seq in idle)
            assert len(set(idle)) == 1
            generation = await _seed_cancelling_with_unconfirmed_stop(client, session_id, hub)
            live = await seqs_across_channels()
            assert len(set(live)) == 1
            assert live[0] > idle[0]
            registry = client.server.app["chat_cancellation_registry"]
            await registry.finish(generation)
            ended = await seqs_across_channels()
            assert len(set(ended)) == 1
            assert ended[0] > live[0]
        finally:
            await client.close()

    asyncio.run(run())


def test_generation_finish_publishes_authoritative_removal() -> None:
    """Early refusal before stream.start: finish + publish drops
    the adopted generation for every tab, sequenced after it."""

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub = await _session(client)
            generation = await _seed_cancelling_with_unconfirmed_stop(client, session_id, hub)
            queue = await hub.subscribe(session_id)
            registry = client.server.app["chat_cancellation_registry"]
            await registry.finish(generation)
            await hub.publish_generation_snapshot(session_id)
            event = queue.get_nowait()
            assert event["type"] == "session.workflow"
            assert event["payload"]["active_generation"] is None
            assert event["payload"]["run_stop"] == UNCONFIRMED
            assert event["payload"]["generation_snapshot_epoch"]
            await hub.unsubscribe(session_id, queue)
        finally:
            await client.close()

    asyncio.run(run())
