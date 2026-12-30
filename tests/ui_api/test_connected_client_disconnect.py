"""A client transport disappearing is not a request to cancel a durable Auto run."""

import asyncio
import json
from threading import Event

from core.task_run_storage import TaskRunStore
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage
from shared.task_run import RunState

from .fakes import TEST_AUTH_HEADERS, _create_client, _read_first_sse_event, _select_local_model
from .test_stream_and_events import _RealStreamingAgent


class DelayedBrain(Brain):
    supports_native_tools = True

    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.calls = 0

    def generate(self, messages, config=None, tools=None):
        self.calls += 1
        self.started.set()
        if not self.release.wait(timeout=5):
            raise AssertionError("Synthetic model not released")
        return LLMResult(usage=LLMUsage(0, 0, 0), text="completed after client disconnected")


def test_real_post_connection_disconnect_keeps_auto_run_and_new_client_can_observe(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    brain = DelayedBrain()
    agent = _RealStreamingAgent(
        brain=brain,
        memory_companion_db_path=str(tmp_path / "companion.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )

    async def run():
        client = await _create_client(agent)
        client.app["task_run_store"] = TaskRunStore(tmp_path / "runs.db")
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            await _select_local_model(client, session)
            await client.app["ui_hub"].set_session_workflow(session, mode="auto")
            key = "disconnect-run"
            body = json.dumps({"content": "execute synthetic task"}).encode()
            reader, writer = await asyncio.open_connection(client.server.host, client.server.port)
            writer.write(
                (
                    "POST /ui/api/chat/send HTTP/1.1\r\n"
                    f"Host: {client.server.host}:{client.server.port}\r\n"
                    f"Cookie: {TEST_AUTH_HEADERS['Cookie']}\r\nX-Slavik-Session: {session}\r\n"
                    f"Origin: http://{client.server.host}:{client.server.port}\r\n"
                    f"Idempotency-Key: {key}\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n"
                ).encode()
                + body
            )
            await writer.drain()
            if not await asyncio.to_thread(brain.started.wait, 3):
                raise AssertionError(await asyncio.wait_for(reader.read(2000), 2))
            # Close TCP while the model is mid-generation; no STOP request.
            writer.close()
            await writer.wait_closed()
            del reader
            await asyncio.sleep(0.05)
            # Reconnect through the actual SSE surface before allowing generation
            # to finish. Its idless/ordinary initial workflow snapshot carries
            # the live stream identity, distinct from the durable run id.
            snapshot = await (await client.get(f"/ui/api/sessions/{session}")).json()
            active = snapshot["session"]["active_generation"]
            assert active and not active["cancelling"]
            stream_id = active["stream_id"]
            live = await client.get(
                f"/ui/api/sessions/{session}/runs/by-request", headers={"Idempotency-Key": key}
            )
            original_run_id = (await live.json())["task_run_id"]
            assert original_run_id != stream_id
            events = await client.get(f"/ui/api/chat/events/{session}")
            try:
                for _ in range(50):
                    event = await asyncio.wait_for(_read_first_sse_event(events), 2)
                    payload = event.get("payload")
                    if isinstance(payload, dict) and payload.get("active_generation") == active:
                        break
                else:
                    raise AssertionError("Reconnect SSE did not expose the active stream")
            finally:
                events.close()
            brain.release.set()
            # A separate client transport looks up the same durable run id.
            for _ in range(100):
                response = await client.get(
                    f"/ui/api/sessions/{session}/runs/by-request",
                    headers={"Idempotency-Key": key},
                )
                assert response.status == 200
                data = await response.json()
                if data.get("state") in {
                    RunState.RESULT_SUBMITTED.value,
                    RunState.ACCEPTED.value,
                    RunState.COMPLETED.value,
                }:
                    break
                await asyncio.sleep(0.05)
            else:
                raise AssertionError(f"Disconnected run did not settle: {data}")
            assert data["task_run_id"] == original_run_id
            assert brain.calls == 1
            for _ in range(100):
                history = (await (await client.get(f"/ui/api/sessions/{session}/history")).json())[
                    "messages"
                ]
                if any(
                    "completed after client disconnected" in (m.get("content") or "")
                    for m in history
                ):
                    break
                await asyncio.sleep(0.05)
            else:
                raise AssertionError("Disconnected result never entered session history")
        finally:
            brain.release.set()
            await client.close()

    asyncio.run(run())
