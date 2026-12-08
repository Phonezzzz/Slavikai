"""E05-T04: the durable state is written by the HTTP auto run, not by tests.

One request through the product entry (``/ui/api/chat/send`` in auto mode on a
real ``TaskRunStore``), then a new store instance reads what the run recorded.
"""

from __future__ import annotations

from core.run_outcome import run_outcome_from_state
from core.task_run_storage import TaskRunStore
from shared.task_run import RunScope

from .fakes import _create_client, _select_local_model
from .test_stream_and_events import _RealAgentStreamingBrain, _RealStreamingAgent


def test_http_auto_run_records_policy_and_outcome(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    brain = _RealAgentStreamingBrain()
    brain.supports_native_tools = True
    brain.supports_streaming_tools = True
    agent = _RealStreamingAgent(
        brain=brain,
        memory_companion_db_path=str(tmp_path / "companion.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )

    async def run() -> None:
        import asyncio

        client = await _create_client(agent)  # type: ignore[arg-type]
        path = tmp_path / "runs.db"
        client.app["task_run_store"] = TaskRunStore(path)
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        await _select_local_model(client, session)
        await client.app["ui_hub"].set_session_workflow(session, mode="auto")
        headers = {"X-Slavik-Session": session, "Idempotency-Key": "run-state-request"}
        response = await client.post("/ui/api/chat/send", headers=headers, json={"content": "hi"})
        assert response.status == 200
        await asyncio.sleep(0)

        import sqlite3

        # The admitted run, read straight from the store's own tables.
        with sqlite3.connect(path) as conn:
            row = conn.execute(
                "SELECT r.task_run_id, t.principal_id, t.session_id FROM task_runs r"
                " JOIN task_revisions t ON t.task_id = r.task_id"
                " AND t.revision = r.task_revision"
                " ORDER BY r.rowid DESC LIMIT 1"
            ).fetchone()
        assert row is not None, "the auto run was not admitted"
        store = TaskRunStore(path)
        state = store.run_state(RunScope(row[1], row[2]), row[0])

        assert state.policy is not None
        assert state.policy.projection["mode"] == "auto"
        assert state.outcome is not None
        derived = run_outcome_from_state(state.outcome)
        assert derived.ui_label in {"DONE", "UNVERIFIED"}
        assert derived.ui_label != "BLOCKED"
        assert state.continuation is None

    import asyncio

    asyncio.run(run())
