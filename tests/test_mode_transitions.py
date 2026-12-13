from __future__ import annotations

from server.http.common.mode_transitions import build_mode_transitions


def test_mode_transitions_allow_ask_to_plan() -> None:
    contract = build_mode_transitions(
        current_mode="ask",
        active_plan=None,
        active_task=None,
        auto_state=None,
    )

    assert contract["current_mode"] == "ask"
    assert contract["targets"]["plan"]["allowed"] is True
    assert contract["targets"]["plan"]["reason_code"] is None


def test_mode_transitions_block_plan_to_act_without_approved_plan() -> None:
    contract = build_mode_transitions(
        current_mode="plan",
        active_plan={"status": "draft"},
        active_task=None,
        auto_state=None,
    )

    assert contract["targets"]["act"]["allowed"] is False
    assert contract["targets"]["act"]["reason_code"] == "plan_not_approved"
    assert contract["targets"]["act"]["requires_confirm"] is False


def test_mode_transitions_allow_plan_to_act_with_approved_plan() -> None:
    contract = build_mode_transitions(
        current_mode="plan",
        active_plan={"status": "approved"},
        active_task=None,
        auto_state=None,
    )

    assert contract["targets"]["act"]["allowed"] is True
    assert contract["targets"]["act"]["reason_code"] is None
    assert contract["targets"]["act"]["requires_confirm"] is True


def test_mode_transitions_block_plan_and_act_to_auto_with_active_workflow() -> None:
    plan_contract = build_mode_transitions(
        current_mode="plan",
        active_plan={"status": "approved"},
        active_task=None,
        auto_state=None,
    )
    act_contract = build_mode_transitions(
        current_mode="act",
        active_plan=None,
        active_task={"status": "running"},
        auto_state=None,
    )

    assert plan_contract["targets"]["auto"]["allowed"] is False
    assert plan_contract["targets"]["auto"]["reason_code"] == "mode_transition_not_allowed"
    assert act_contract["targets"]["auto"]["allowed"] is False
    assert act_contract["targets"]["auto"]["reason_code"] == "mode_transition_not_allowed"


def test_mode_transitions_block_auto_to_ask_and_plan_while_auto_run_active() -> None:
    contract = build_mode_transitions(
        current_mode="auto",
        active_plan=None,
        active_task=None,
        auto_state={"status": "planning"},
    )

    assert contract["targets"]["ask"]["allowed"] is False
    assert contract["targets"]["ask"]["reason_code"] == "auto_run_active"
    assert contract["targets"]["plan"]["allowed"] is False
    assert contract["targets"]["plan"]["reason_code"] == "mode_transition_not_allowed"


def test_mode_transitions_mark_same_mode_as_already_active() -> None:
    contract = build_mode_transitions(
        current_mode="plan",
        active_plan=None,
        active_task=None,
        auto_state=None,
    )

    assert contract["targets"]["plan"]["allowed"] is False
    assert contract["targets"]["plan"]["reason_code"] == "already_active"


def test_mode_transitions_presentation_maps_every_mode() -> None:
    expected = {
        "ask": {"intent": "discuss", "target": "chat"},
        "plan": {"intent": "plan", "target": "chat"},
        "act": {"intent": "execute_plan", "target": "chat"},
        "auto": {"intent": "agent", "target": "chat"},
        "desktop": {"intent": "computer", "target": "computer"},
    }
    for mode, presentation in expected.items():
        contract = build_mode_transitions(
            current_mode=mode,
            active_plan=None,
            active_task=None,
            auto_state=None,
        )
        assert contract["current_mode"] == mode
        assert contract["presentation"] == presentation


def test_mode_transitions_messages_use_human_vocabulary() -> None:
    forbidden = ("act", "auto", "desktop", "workflow", "approved", "auto-run", "plan-")
    scenarios = [
        # (current_mode, active_plan, active_task, auto_state)
        ("ask", None, None, None),
        ("plan", {"status": "draft"}, None, None),
        ("plan", {"status": "approved"}, {"status": "running"}, None),
        ("act", None, {"status": "running"}, None),
        ("auto", None, None, {"status": "planning"}),
        ("desktop", None, None, None),
    ]
    for current_mode, active_plan, active_task, auto_state in scenarios:
        contract = build_mode_transitions(
            current_mode=current_mode,
            active_plan=active_plan,
            active_task=active_task,
            auto_state=auto_state,
        )
        for target in contract["targets"].values():
            message = target["message"]
            if message is None:
                continue
            lowered = message.lower()
            for token in forbidden:
                assert token not in lowered, (current_mode, message)


def test_workflow_payload_carries_matching_mode_transitions() -> None:
    """A mode change in another tab must deliver mode + transitions together."""
    import asyncio

    from server.ui_hub import UIHub

    async def scenario() -> None:
        hub = UIHub()
        payload = await hub.set_session_workflow("S", mode="desktop")
        assert payload["mode"] == "desktop"
        transitions = payload["mode_transitions"]
        assert transitions["current_mode"] == "desktop"
        assert transitions["presentation"] == {"intent": "computer", "target": "computer"}
        assert transitions["targets"]["ask"]["allowed"] is True

        event = await hub.get_session_workflow_event("S")
        event_payload = event["payload"]
        assert event_payload["mode"] == "desktop"
        assert event_payload["mode_transitions"]["current_mode"] == "desktop"

        payload = await hub.set_session_workflow("S", mode="ask")
        assert payload["mode_transitions"]["current_mode"] == "ask"
        assert payload["mode_transitions"]["presentation"] == {
            "intent": "discuss",
            "target": "chat",
        }

    asyncio.run(scenario())


def test_mode_transitions_block_desktop_and_exit_while_auto_running() -> None:
    # "running" is the only non-terminal phase the preset emits.
    contract = build_mode_transitions(
        current_mode="auto",
        active_plan=None,
        active_task=None,
        auto_state={"status": "running"},
    )

    assert contract["targets"]["desktop"]["allowed"] is False
    assert contract["targets"]["ask"]["allowed"] is False
    assert contract["targets"]["ask"]["reason_code"] == "auto_run_active"
    assert contract["targets"]["plan"]["allowed"] is False


def test_auto_progress_updates_stored_auto_state_for_snapshots() -> None:
    """Progress must reach snapshot readers, not only live subscribers.

    Resync/initial snapshots derive mode_transitions from the stored
    auto_state; if progress never updates it, a snapshot taken during
    an active run permits Desktop and leaving Auto.
    """
    import asyncio

    from server.ui_hub import UIHub

    async def scenario() -> None:
        hub = UIHub()
        await hub.set_session_workflow("S", mode="auto")
        await hub.publish(
            "S",
            {
                "type": "auto.progress",
                "payload": {
                    "session_id": "S",
                    "auto_state": {
                        "run_id": "run-1",
                        "status": "running",
                        "goal": "goal",
                        "started_at": "",
                        "updated_at": "",
                    },
                },
            },
        )

        workflow = await hub.get_session_workflow("S")
        assert workflow["auto_state"]["run_id"] == "run-1"
        assert workflow["auto_state"]["status"] == "running"
        # Comparable version: progress bumped the revision, and both
        # snapshot shapes carry it for resync freshness checks.
        assert workflow["auto_state_revision"] == 1

        event = await hub.get_session_workflow_event("S")
        assert event["payload"]["auto_state_revision"] == 1
        transitions = event["payload"]["mode_transitions"]
        assert transitions["targets"]["desktop"]["allowed"] is False
        assert transitions["targets"]["ask"]["allowed"] is False

        # A later recorded completion bumps it again, so a client that
        # missed the completion can accept the fresher snapshot.
        await hub.set_session_workflow(
            "S",
            auto_state={
                "run_id": "run-1",
                "status": "completed",
                "goal": "goal",
                "started_at": "",
                "updated_at": "",
            },
        )
        workflow = await hub.get_session_workflow("S")
        assert workflow["auto_state_revision"] == 2

    asyncio.run(scenario())


def test_terminal_auto_progress_publishes_workflow_transitions() -> None:
    """Terminal progress must not suppress the workflow publication.

    Recording terminal progress in the hub makes a later
    set_session_workflow with the same state a no-change, so the
    derived transitions have to travel with the progress itself or
    tabs restored during the run keep Desktop/leaving Auto disabled.
    """
    import asyncio

    from server.ui_hub import UIHub

    async def scenario() -> None:
        hub = UIHub()
        await hub.set_session_workflow("S", mode="auto")
        queue = await hub.subscribe("S")

        def progress(status: str) -> dict:
            return {
                "type": "auto.progress",
                "payload": {
                    "session_id": "S",
                    "auto_state": {
                        "run_id": "run-1",
                        "status": status,
                        "goal": "goal",
                        "started_at": "2026-12-13T00:00:00+00:00",
                        "updated_at": "2026-12-13T00:01:00+00:00",
                    },
                },
            }

        await hub.publish("S", progress("running"))
        running_events = [queue.get_nowait() for _ in range(queue.qsize())]
        # Run start flips the derived active flag, so the workflow
        # pair travels with the first progress too.
        assert [event["type"] for event in running_events] == [
            "auto.progress",
            "session.workflow",
        ]
        start_transitions = running_events[1]["payload"]["mode_transitions"]
        assert start_transitions["targets"]["desktop"]["allowed"] is False
        assert start_transitions["targets"]["ask"]["allowed"] is False

        await hub.publish("S", progress("completed"))
        terminal_events = [queue.get_nowait() for _ in range(queue.qsize())]
        assert [event["type"] for event in terminal_events] == [
            "auto.progress",
            "session.workflow",
        ]
        workflow_payload = terminal_events[1]["payload"]
        assert workflow_payload["auto_state"]["status"] == "completed"
        assert workflow_payload["auto_state_revision"] == 2
        transitions = workflow_payload["mode_transitions"]
        assert transitions["targets"]["desktop"]["allowed"] is True
        assert transitions["targets"]["ask"]["allowed"] is True

        # The completing setter now sees the same state and publishes
        # nothing further; subscribers already have the pair above.
        await hub.set_session_workflow(
            "S",
            auto_state={
                "run_id": "run-1",
                "status": "completed",
                "goal": "goal",
                "started_at": "2026-12-13T00:00:00+00:00",
                "updated_at": "2026-12-13T00:01:00+00:00",
            },
        )
        assert queue.qsize() == 0

    asyncio.run(scenario())


def test_auto_start_progress_publishes_workflow_once_per_active_flip() -> None:
    """A second tab must see Desktop/leaving Auto close at run start.

    auto.progress alone only updates auto_state on clients; without
    the workflow pair at the inactive->active flip, an already open
    tab keeps stale mode_transitions until reload/resync. Ticks that
    keep the run active publish no workflow.
    """
    import asyncio

    from server.ui_hub import UIHub

    async def scenario() -> None:
        hub = UIHub()
        await hub.set_session_workflow("S", mode="auto")
        queue = await hub.subscribe("S")

        def progress(status: str, updated_at: str, run_id: str = "run-1") -> dict:
            return {
                "type": "auto.progress",
                "payload": {
                    "session_id": "S",
                    "auto_state": {
                        "run_id": run_id,
                        "status": status,
                        "goal": "goal",
                        "started_at": "2026-12-13T00:00:00+00:00",
                        "updated_at": updated_at,
                    },
                },
            }

        def drain() -> list[dict]:
            return [queue.get_nowait() for _ in range(queue.qsize())]

        await hub.publish("S", progress("running", "2026-12-13T00:01:00+00:00"))
        events = drain()
        assert [event["type"] for event in events] == [
            "auto.progress",
            "session.workflow",
        ]
        payload = events[1]["payload"]
        assert payload["mode"] == "auto"
        assert payload["auto_state"]["status"] == "running"
        assert payload["mode_transitions"]["targets"]["desktop"]["allowed"] is False
        assert payload["mode_transitions"]["targets"]["ask"]["allowed"] is False
        assert payload["mode_transitions"]["targets"]["plan"]["allowed"] is False

        # Active -> active ticks (including legacy in-flight phases
        # the transitions derivation counts as active) publish no
        # workflow pair.
        await hub.publish("S", progress("verifying", "2026-12-13T00:02:00+00:00"))
        assert [event["type"] for event in drain()] == ["auto.progress"]
        await hub.publish("S", progress("coding", "2026-12-13T00:03:00+00:00"))
        assert [event["type"] for event in drain()] == ["auto.progress"]

        # Finish flips back and reopens the targets in the same pair.
        await hub.publish("S", progress("completed", "2026-12-13T00:04:00+00:00"))
        events = drain()
        assert [event["type"] for event in events] == [
            "auto.progress",
            "session.workflow",
        ]
        transitions = events[1]["payload"]["mode_transitions"]
        assert transitions["targets"]["desktop"]["allowed"] is True
        assert transitions["targets"]["ask"]["allowed"] is True

        # A new run starting from the terminal state flips again.
        await hub.publish("S", progress("running", "2026-12-13T00:05:00+00:00", run_id="run-2"))
        events = drain()
        assert [event["type"] for event in events] == [
            "auto.progress",
            "session.workflow",
        ]
        transitions = events[1]["payload"]["mode_transitions"]
        assert transitions["targets"]["desktop"]["allowed"] is False

    asyncio.run(scenario())


def test_historical_progress_does_not_roll_back_final_auto_state() -> None:
    """Accumulated progress after the final state stays historical.

    The non-stream path records the final auto_state, then publishes
    accumulated progress; an older progress must not roll the
    snapshot back or earn an authoritative revision.
    """
    import asyncio

    from server.ui_hub import UIHub

    async def scenario() -> None:
        hub = UIHub()
        await hub.set_session_workflow("S", mode="auto")
        final = {
            "run_id": "run-1",
            "status": "completed",
            "goal": "goal",
            "started_at": "2026-12-13T00:00:00+00:00",
            "updated_at": "2026-12-13T00:05:00+00:00",
        }
        await hub.set_session_workflow("S", auto_state=final)
        before = await hub.get_session_workflow("S")
        assert before["auto_state_revision"] == 1
        queue = await hub.subscribe("S")

        await hub.publish(
            "S",
            {
                "type": "auto.progress",
                "payload": {
                    "session_id": "S",
                    "auto_state": {
                        "run_id": "run-1",
                        "status": "running",
                        "goal": "goal",
                        "started_at": "2026-12-13T00:00:00+00:00",
                        "updated_at": "2026-12-13T00:01:00+00:00",
                    },
                },
            },
        )

        after = await hub.get_session_workflow("S")
        assert after["auto_state"]["status"] == "completed"
        assert after["auto_state_revision"] == 1
        events = [queue.get_nowait() for _ in range(queue.qsize())]
        assert [event["type"] for event in events] == ["auto.progress"]
        # Subscribers are not rolled back either, and the historical
        # progress carries the authoritative revision, not a new one.
        assert events[0]["payload"]["auto_state"]["status"] == "completed"
        assert events[0]["payload"]["auto_state_revision"] == 1

        # A stale setter likewise cannot roll the final state back.
        await hub.set_session_workflow(
            "S",
            auto_state={
                "run_id": "run-1",
                "status": "running",
                "goal": "goal",
                "started_at": "2026-12-13T00:00:00+00:00",
                "updated_at": "2026-12-13T00:02:00+00:00",
            },
        )
        after = await hub.get_session_workflow("S")
        assert after["auto_state"]["status"] == "completed"
        assert after["auto_state_revision"] == 1

    asyncio.run(scenario())
