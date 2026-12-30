"""The real UI admission/dispatch path retains the accepted earlier constraints."""

import asyncio

from core.task_run_storage import TaskRunStore
from tests.test_task_context_capsule import GOAL, PRIOR, RecordingBrain

from .fakes import _create_client, _select_local_model
from .test_stream_and_events import _RealStreamingAgent


def test_ui_auto_dispatch_includes_prior_dialogue(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    brain = RecordingBrain()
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
            status = await (await client.get("/ui/api/status")).json()
            session = status["session_id"]
            await _select_local_model(client, session)
            hub = client.app["ui_hub"]
            await hub.set_session_workflow(session, mode="auto")
            for previous in PRIOR:
                await hub.append_message(
                    session, hub.create_message(role=previous.role, content=previous.content)
                )
            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session},
                json={"content": GOAL},
            )
            assert response.status == 200
            assert brain.observed
            for message in PRIOR:
                assert message in brain.observed[0]
        finally:
            await client.close()

    asyncio.run(run())
