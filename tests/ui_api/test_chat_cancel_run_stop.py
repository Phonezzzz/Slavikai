from __future__ import annotations

# ruff: noqa: F403,F405
import asyncio
import threading
from pathlib import Path

from core.bridge_effect_recorder import OUTCOME_NO_EFFECT, OUTCOME_UNKNOWN, RecordOutcome
from host_bridge.client import BridgeClientError
from host_bridge.protocol import CAPABILITY_PROCESS_STOP
from server.bridge_client import BridgeCallResult, RecordedBridgeError
from server.http.common.auth import _principal_id_from_token
from server.http.common.chat_cancellation import ChatCancellationRegistry
from server.http.common.run_stop import (
    REASON_MALFORMED,
    REASON_NO_BOUND_RUN,
    REASON_NOT_CONFIGURED,
    REASON_REFUSED,
    REASON_SETTLED,
    REASON_UNCONFIRMED,
    REASON_UNKNOWN,
    RunStopCaller,
    interpret_stop_result,
    not_attempted,
)

from .fakes import *  # noqa: F403
from .test_chat_cancellation import (  # noqa: F401
    _CancellableStreamingAgent,
    _start_cancellable_send,
)
from .test_desktop_mode import DesktopApprovalAgent

DESKTOP_RUN_ID = "desktop-run-1"


class _FakeBridge:
    """Stand-in for ``server.bridge_client.BridgeClient`` (acall only)."""

    def __init__(
        self,
        *,
        result: dict[str, object] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[dict[str, object]] = []

    async def acall(
        self,
        capability: str,
        *,
        request_id: str | None = None,
        principal_id: str | None = None,
        run_id: str | None = None,
        params: dict[str, object] | None = None,
        timeout: float | None = None,
    ) -> BridgeCallResult:
        self.calls.append(
            {
                "capability": capability,
                "request_id": request_id,
                "principal_id": principal_id,
                "run_id": run_id,
                "params": params,
                "timeout": timeout,
            }
        )
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return BridgeCallResult(result=self.result, record_seq=11, outcome="effect")


def _stop_result(*, stopped: bool, unconfirmed: bool) -> dict[str, object]:
    return {
        "run_id": DESKTOP_RUN_ID,
        "unconfirmed": unconfirmed,
        "desktop": {"stopped": stopped, "unconfirmed": unconfirmed},
    }


def test_run_stop_caller_reports_confirmed_stop() -> None:
    async def run() -> None:
        bridge = _FakeBridge(result=_stop_result(stopped=True, unconfirmed=False))
        caller = RunStopCaller(bridge)

        outcome = await caller.stop(principal_id="owner", run_id=DESKTOP_RUN_ID)

        assert outcome.attempted is True
        assert outcome.settled is True
        assert outcome.unconfirmed is False
        assert outcome.reason == REASON_SETTLED
        assert outcome.desktop == {"stopped": True, "unconfirmed": False}
        assert outcome.effect_seq == 11
        assert outcome.effect_outcome == "effect"
        call = bridge.calls[0]
        assert call["capability"] == CAPABILITY_PROCESS_STOP
        assert call["principal_id"] == "owner"
        assert call["run_id"] == DESKTOP_RUN_ID
        assert call["params"] == {"run_id": DESKTOP_RUN_ID}

    asyncio.run(run())


def test_run_stop_caller_keeps_daemon_unconfirmed_typed() -> None:
    # #358: the daemon's typed unconfirmed kill must stay unconfirmed.
    async def run() -> None:
        bridge = _FakeBridge(result=_stop_result(stopped=False, unconfirmed=True))
        caller = RunStopCaller(bridge)

        outcome = await caller.stop(principal_id="owner", run_id=DESKTOP_RUN_ID)
        payload = outcome.to_payload()

        assert outcome.settled is False
        assert outcome.unconfirmed is True
        assert outcome.reason == REASON_UNCONFIRMED
        assert payload["desktop"] == {"stopped": False, "unconfirmed": True}
        assert payload["settled"] is False
        assert payload["unconfirmed"] is True

    asyncio.run(run())


def test_run_stop_caller_lost_answer_is_unknown_not_settled() -> None:
    # #362 review P2: only the machine code leaves the process.
    async def run() -> None:
        bridge = _FakeBridge(error=BridgeClientError("request_timeout", "secret detail: no answer"))
        caller = RunStopCaller(bridge)

        outcome = await caller.stop(principal_id="owner", run_id=DESKTOP_RUN_ID)

        assert outcome.attempted is True
        assert outcome.settled is False
        assert outcome.unconfirmed is True
        assert outcome.reason == REASON_UNKNOWN
        assert outcome.error == "request_timeout"
        assert "secret detail" not in outcome.error

    asyncio.run(run())


def test_run_stop_caller_refusal_is_not_settled() -> None:
    async def run() -> None:
        bridge = _FakeBridge(error=BridgeClientError("unknown_capability", "desktop unavailable"))
        caller = RunStopCaller(bridge)

        outcome = await caller.stop(principal_id="owner", run_id=DESKTOP_RUN_ID)

        assert outcome.attempted is True
        assert outcome.settled is False
        assert outcome.unconfirmed is True
        assert outcome.reason == REASON_REFUSED
        assert outcome.error == "unknown_capability"

    asyncio.run(run())


def test_run_stop_caller_without_run_id_sends_nothing() -> None:
    async def run() -> None:
        bridge = _FakeBridge(result=_stop_result(stopped=True, unconfirmed=False))
        caller = RunStopCaller(bridge)

        outcome = await caller.stop(principal_id="owner", run_id=None)

        assert outcome.attempted is False
        assert outcome.settled is False
        assert outcome.reason == REASON_NO_BOUND_RUN
        assert bridge.calls == []

    asyncio.run(run())


def test_recorded_unknown_error_is_unknown_outcome() -> None:
    # #362 review P2 (Codex): a daemon internal_error is recorded as
    # unknown; the answer must not downgrade it to a refusal.
    async def run() -> None:
        recorded = RecordedBridgeError(
            BridgeClientError("internal_error", "dispatch raised"),
            RecordOutcome(seq=3, outcome=OUTCOME_UNKNOWN),
        )
        caller = RunStopCaller(_FakeBridge(error=recorded))

        outcome = await caller.stop(principal_id="owner", run_id=DESKTOP_RUN_ID)

        assert outcome.reason == REASON_UNKNOWN
        assert outcome.settled is False
        assert outcome.unconfirmed is True
        assert outcome.error == "internal_error"

    asyncio.run(run())


def test_recorded_no_effect_error_is_refusal() -> None:
    async def run() -> None:
        recorded = RecordedBridgeError(
            BridgeClientError("unknown_capability", "no desktop service"),
            RecordOutcome(seq=4, outcome=OUTCOME_NO_EFFECT),
        )
        caller = RunStopCaller(_FakeBridge(error=recorded))

        outcome = await caller.stop(principal_id="owner", run_id=DESKTOP_RUN_ID)

        assert outcome.reason == REASON_REFUSED
        assert outcome.settled is False

    asyncio.run(run())


def test_plain_internal_error_is_unknown_too() -> None:
    async def run() -> None:
        caller = RunStopCaller(_FakeBridge(error=BridgeClientError("internal_error", "boom")))

        outcome = await caller.stop(principal_id="owner", run_id=DESKTOP_RUN_ID)

        assert outcome.reason == REASON_UNKNOWN

    asyncio.run(run())


def test_run_stop_caller_missing_socket_is_unknown() -> None:
    # #362 review P2: transport text stays in the log, never in the answer.
    async def run() -> None:
        bridge = _FakeBridge(error=FileNotFoundError("/run/user/1000/host-bridge.sock"))
        caller = RunStopCaller(bridge)

        outcome = await caller.stop(principal_id="owner", run_id=DESKTOP_RUN_ID)

        assert outcome.attempted is True
        assert outcome.settled is False
        assert outcome.unconfirmed is True
        assert outcome.reason == REASON_UNKNOWN
        assert outcome.error == "transport"
        assert "host-bridge.sock" not in (outcome.error or "")

    asyncio.run(run())


def test_stop_result_missing_unconfirmed_flag_is_malformed() -> None:
    # #362 review P2: an absent flag is not "false".
    outcome = interpret_stop_result(
        DESKTOP_RUN_ID,
        {"run_id": DESKTOP_RUN_ID, "desktop": {"stopped": True, "unconfirmed": False}},
    )
    assert outcome.settled is False
    assert outcome.unconfirmed is True
    assert outcome.reason == REASON_MALFORMED


def test_stop_result_missing_desktop_unconfirmed_is_malformed() -> None:
    outcome = interpret_stop_result(
        DESKTOP_RUN_ID,
        {"run_id": DESKTOP_RUN_ID, "unconfirmed": False, "desktop": {"stopped": True}},
    )
    assert outcome.settled is False
    assert outcome.reason == REASON_MALFORMED


def test_stop_result_with_other_run_id_is_malformed() -> None:
    # The answer must be about the run that was stopped.
    outcome = interpret_stop_result(
        DESKTOP_RUN_ID, _stop_result(stopped=True, unconfirmed=False) | {"run_id": "other-run"}
    )
    assert outcome.settled is False
    assert outcome.unconfirmed is True
    assert outcome.reason == REASON_MALFORMED


def test_stop_result_with_non_bool_flags_is_malformed() -> None:
    for patch in (
        {"unconfirmed": "false"},
        {"desktop": {"stopped": "true", "unconfirmed": False}},
        {"desktop": {"stopped": True, "unconfirmed": None}},
    ):
        outcome = interpret_stop_result(
            DESKTOP_RUN_ID,
            _stop_result(stopped=True, unconfirmed=False) | patch,
        )
        assert outcome.settled is False, patch
        assert outcome.reason == REASON_MALFORMED, patch


def test_stop_result_without_desktop_block_is_malformed() -> None:
    outcome = interpret_stop_result(
        DESKTOP_RUN_ID, {"run_id": DESKTOP_RUN_ID, "unconfirmed": False}
    )
    assert outcome.settled is False
    assert outcome.unconfirmed is True
    assert outcome.reason == REASON_MALFORMED


class _RecordingCaller:
    """Records ``stop`` calls and answers scripted outcomes in order."""

    def __init__(self, outcomes: list[object]) -> None:
        assert outcomes
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str | None, str | None]] = []

    async def stop(self, *, principal_id: str | None, run_id: str | None):  # noqa: ANN201
        self.calls.append((principal_id, run_id))
        if len(self.outcomes) > 1:
            return self.outcomes.pop(0)
        return self.outcomes[0]


class _BindingDesktopAgent(_CancellableStreamingAgent):
    """Binds a desktop run id at run start, then lets it go stale.

    Mirrors the real Agent: the identity is minted and published into
    the generation's binding synchronously before the run streams, and
    the Agent's own mutable field may afterwards belong to a newer
    generation (#362 review P1).
    """

    def __init__(self, run_ids: list[str]) -> None:
        super().__init__()
        self.run_ids = list(run_ids)

    def respond_stream(self, messages, cancellation_token=None):  # noqa: ANN001,ANN201
        run_id = self.run_ids.pop(0)
        self._active_desktop_run_id = run_id
        self.bind_generation_run(run_id)
        # A later generation may own the Agent's field by cancel time.
        self._active_desktop_run_id = "newer-generation-run"
        yield from super().respond_stream(messages, cancellation_token)


async def _cancelled_payload(
    client: TestClient,
    *,
    agent,  # noqa: ANN001
    caller,  # noqa: ANN001
):  # noqa: ANN201
    session_id, send_task = await _start_cancellable_send(client, agent)
    client.server.app["run_stop_caller"] = caller
    response = await client.post(
        "/ui/api/chat/cancel",
        headers={"X-Slavik-Session": session_id},
    )
    payload = await response.json()
    send_response = await asyncio.wait_for(send_task, timeout=2)
    assert send_response.status == 200
    return response.status, payload


def test_chat_cancel_response_carries_unconfirmed_stop() -> None:
    # #358 seam item 4: the typed unconfirmed result reaches the API.
    async def run() -> None:
        agent = _BindingDesktopAgent([DESKTOP_RUN_ID])
        caller = _RecordingCaller(
            [interpret_stop_result(DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True))]
        )
        client = await _create_client(agent)
        try:
            status, payload = await _cancelled_payload(client, agent=agent, caller=caller)
            assert status == 200
            assert payload["cancelled"] is True
            run_stop = payload["run_stop"]
            assert run_stop["attempted"] is True
            assert run_stop["settled"] is False
            assert run_stop["unconfirmed"] is True
            assert run_stop["reason"] == REASON_UNCONFIRMED
            assert run_stop["desktop"] == {"stopped": False, "unconfirmed": True}
            assert caller.calls == [(_principal_id_from_token(TEST_API_TOKEN), DESKTOP_RUN_ID)]
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_cancel_response_carries_confirmed_stop() -> None:
    async def run() -> None:
        agent = _BindingDesktopAgent([DESKTOP_RUN_ID])
        caller = _RecordingCaller(
            [interpret_stop_result(DESKTOP_RUN_ID, _stop_result(stopped=True, unconfirmed=False))]
        )
        client = await _create_client(agent)
        try:
            status, payload = await _cancelled_payload(client, agent=agent, caller=caller)
            assert status == 200
            assert payload["cancelled"] is True
            run_stop = payload["run_stop"]
            assert run_stop["attempted"] is True
            assert run_stop["settled"] is True
            assert run_stop["unconfirmed"] is False
            assert run_stop["reason"] == REASON_SETTLED
        finally:
            await client.close()

    asyncio.run(run())


def test_cancel_uses_bound_run_id_not_the_agent_field() -> None:
    # #362 review P1: the STOP target is the binding saved for this
    # generation; the Agent's field already belongs to a newer run.
    async def run() -> None:
        agent = _BindingDesktopAgent(["generation-run-A"])
        confirmed = {
            "run_id": "generation-run-A",
            "unconfirmed": False,
            "desktop": {"stopped": True, "unconfirmed": False},
        }
        caller = _RecordingCaller([interpret_stop_result("generation-run-A", confirmed)])
        client = await _create_client(agent)
        try:
            status, payload = await _cancelled_payload(client, agent=agent, caller=caller)
            assert status == 200
            assert payload["run_stop"]["run_id"] == "generation-run-A"
            assert caller.calls == [(_principal_id_from_token(TEST_API_TOKEN), "generation-run-A")]
            assert agent._active_desktop_run_id == "newer-generation-run"
        finally:
            await client.close()

    asyncio.run(run())


def test_generation_binding_is_per_generation_and_first_wins() -> None:
    # A new generation never inherits the old binding, and a later
    # write never replaces the identity saved at run start.
    async def run() -> None:
        registry = ChatCancellationRegistry()
        first = await registry.start(session_id="s", stream_id="stream-1")
        assert first.run_binding.run_id is None
        first.run_binding.bind("run-A")
        first.run_binding.bind("run-B")
        assert first.run_binding.run_id == "run-A"
        await registry.finish(first)

        second = await registry.start(session_id="s", stream_id="stream-2")
        assert second.run_binding.run_id is None
        second.run_binding.bind("run-B")
        assert second.run_binding.run_id == "run-B"
        assert first.run_binding.run_id == "run-A"

        cancelled = await registry.request_cancel("s")
        assert cancelled is not None
        assert cancelled.generation is second
        assert cancelled.generation.run_binding.run_id == "run-B"
        await registry.finish(second)

    asyncio.run(run())


def test_chat_cancel_without_bound_run_reports_not_attempted() -> None:
    # No saved binding (no desktop run for this generation) -> no STOP.
    async def run() -> None:
        agent = _CancellableStreamingAgent()
        expected = interpret_stop_result(
            DESKTOP_RUN_ID, _stop_result(stopped=True, unconfirmed=False)
        )
        caller = _RecordingCaller([expected])
        client = await _create_client(agent)
        try:
            status, payload = await _cancelled_payload(client, agent=agent, caller=caller)
            assert status == 200
            assert payload["cancelled"] is True
            run_stop = payload["run_stop"]
            assert run_stop["attempted"] is False
            assert run_stop["settled"] is False
            assert run_stop["unconfirmed"] is False
            assert run_stop["reason"] == REASON_NO_BOUND_RUN
            assert caller.calls == []
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_cancel_without_bridge_reports_not_configured() -> None:
    async def run() -> None:
        agent = _BindingDesktopAgent([DESKTOP_RUN_ID])
        client = await _create_client(agent)
        try:
            status, payload = await _cancelled_payload(client, agent=agent, caller=None)
            assert status == 200
            assert payload["cancelled"] is True
            run_stop = payload["run_stop"]
            assert run_stop["attempted"] is False
            assert run_stop["settled"] is False
            assert run_stop["reason"] == REASON_NOT_CONFIGURED
        finally:
            await client.close()

    asyncio.run(run())


def test_repeat_cancel_reprobes_retained_unconfirmed_stop() -> None:
    # Slice S retention: a repeat cancel re-probes the same run and may
    # confirm the kill; the idempotent 200 answer is unchanged.
    async def run() -> None:
        agent = _BindingDesktopAgent([DESKTOP_RUN_ID])
        caller = _RecordingCaller(
            [
                interpret_stop_result(
                    DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True)
                ),
                interpret_stop_result(
                    DESKTOP_RUN_ID, _stop_result(stopped=True, unconfirmed=False)
                ),
            ]
        )
        client = await _create_client(agent)
        try:
            status, first_payload = await _cancelled_payload(client, agent=agent, caller=caller)
            assert status == 200
            assert first_payload["run_stop"]["unconfirmed"] is True

            repeat = await client.post(
                "/ui/api/chat/cancel",
                headers={"X-Slavik-Session": first_payload["session_id"]},
            )
            assert repeat.status == 200
            repeat_payload = await repeat.json()
            assert repeat_payload["cancelled"] is True
            assert repeat_payload["stream_id"] == first_payload["stream_id"]
            assert repeat_payload["run_stop"]["settled"] is True
            assert repeat_payload["run_stop"]["unconfirmed"] is False
            assert caller.calls == [
                (_principal_id_from_token(TEST_API_TOKEN), DESKTOP_RUN_ID),
                (_principal_id_from_token(TEST_API_TOKEN), DESKTOP_RUN_ID),
            ]
        finally:
            await client.close()

    asyncio.run(run())


class _SinkRecordingDesktopAgent(DesktopApprovalAgent):
    """Real desktop Agent that records the STOP binding lifecycle."""

    def __init__(self, target: str) -> None:
        self.attach_calls = 0
        self.detach_calls = 0
        self.bound_run_ids: list[str | None] = []
        super().__init__(target)

    def attach_generation_run_sink(self, sink: object) -> None:
        self.attach_calls += 1
        super().attach_generation_run_sink(sink)

    def detach_generation_run_sink(self) -> None:
        self.detach_calls += 1
        super().detach_generation_run_sink()

    def _bind_generation_run(self, run_id: str | None) -> None:
        self.bound_run_ids.append(run_id)
        super()._bind_generation_run(run_id)


def test_desktop_approval_continuation_binds_its_generation(tmp_path: Path, monkeypatch) -> None:
    # Review #362 P2 (Codex): the continuation is a new generation and
    # must carry its own binding, or its cancel cannot STOP anything.
    monkeypatch.chdir(tmp_path)
    target = str(tmp_path / "Downloads" / "continued.iso")
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_text("sensitive fixture")

    async def run() -> None:
        agent = _SinkRecordingDesktopAgent(target)
        client = await _create_client(agent)
        try:
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session_id}
            await _select_local_model(client, session_id)
            await client.post("/ui/api/mode", headers=headers, json={"mode": "desktop"})
            payload = await (
                await client.post(
                    "/ui/api/chat/send",
                    headers=headers,
                    json={"content": "delete the sensitive file"},
                )
            ).json()
            decision = payload["decision"]
            assert decision["status"] == "pending"
            assert agent.attach_calls == 1

            approve = await client.post(
                "/ui/api/decision/respond",
                headers=headers,
                json={
                    "session_id": session_id,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            assert approve.status == 200
            assert agent.completed == 1

            # send + continuation both bound, with the same paused run id
            assert agent.attach_calls == 2
            assert agent.detach_calls == 2
            assert len(agent.bound_run_ids) >= 2
            assert agent.bound_run_ids[0] == agent.bound_run_ids[1]
            assert isinstance(agent.bound_run_ids[1], str) and agent.bound_run_ids[1]
            # the sink is gone again after the continuation finished
            assert agent._generation_run_sink is None
        finally:
            await client.close()

    asyncio.run(run())


class _EchoStopCaller:
    """Answers a confirmed stop for whatever run id it is asked about."""

    def __init__(self) -> None:
        self.calls: list[tuple[str | None, str | None]] = []

    async def stop(self, *, principal_id: str | None, run_id: str | None):  # noqa: ANN201
        self.calls.append((principal_id, run_id))
        return interpret_stop_result(
            str(run_id),
            {
                "run_id": run_id,
                "unconfirmed": False,
                "desktop": {"stopped": True, "unconfirmed": False},
            },
        )


def test_cancel_running_continuation_stops_its_bound_run(tmp_path: Path, monkeypatch) -> None:
    # Cancelling an admitted local Desktop continuation must use the exact
    # generation's local receipt, never substitute a Host Bridge census.
    monkeypatch.chdir(tmp_path)
    target = str(tmp_path / "Downloads" / "running.iso")
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_text("sensitive fixture")

    async def run() -> None:
        agent = _SinkRecordingDesktopAgent(target)
        caller = _EchoStopCaller()
        client = await _create_client(agent)
        try:
            client.server.app["run_stop_caller"] = caller
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session_id}
            await _select_local_model(client, session_id)
            await client.post("/ui/api/mode", headers=headers, json={"mode": "desktop"})
            payload = await (
                await client.post(
                    "/ui/api/chat/send",
                    headers=headers,
                    json={"content": "delete the sensitive file"},
                )
            ).json()
            decision = payload["decision"]
            assert decision["status"] == "pending"

            # Hold the continuation inside the model call so the cancel
            # lands while it is genuinely running.
            gate = threading.Event()
            entered = threading.Event()
            original_generate = agent.brain.generate

            def slow_generate(messages, config=None, tools=None):  # noqa: ANN001,ANN202
                entered.set()
                gate.wait(10)
                return original_generate(messages, config, tools)

            monkeypatch.setattr(agent.brain, "generate", slow_generate)

            approve_task = asyncio.create_task(
                client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session_id,
                        "decision_id": decision["id"],
                        "choice": "approve_once",
                    },
                )
            )
            assert await asyncio.to_thread(entered.wait, 3)

            cancel_task = asyncio.create_task(client.post("/ui/api/chat/cancel", headers=headers))
            asyncio.get_running_loop().call_later(0.3, gate.set)

            cancel_response = await asyncio.wait_for(cancel_task, timeout=10)
            assert cancel_response.status == 200
            cancel_payload = await cancel_response.json()
            assert cancel_payload["cancelled"] is True
            run_stop = cancel_payload["run_stop"]
            assert run_stop["attempted"] is True
            assert run_stop["reason"] != REASON_NO_BOUND_RUN
            assert caller.calls == []
            assert run_stop["covers"] == ["local_desktop_cleanup"]
            assert run_stop["desktop"] is None and run_stop["workspace_processes"] is None
            assert run_stop["local_desktop_cleanup"]["state"] == "confirmed"
            assert isinstance(run_stop["run_id"], str) and run_stop["run_id"]
            # The continuation bound the paused run's identity.
            assert run_stop["run_id"] == agent.bound_run_ids[1]

            approve_response = await asyncio.wait_for(approve_task, timeout=10)
            assert approve_response.status == 200
            assert agent.detach_calls == agent.attach_calls
            assert agent._generation_run_sink is None
        finally:
            await client.close()

    asyncio.run(run())


def test_stop_payload_is_scoped_to_bridge_resources() -> None:
    # Review #362 P2 (Codex): a bridge confirmation covers only the
    # trees the Host Bridge owns. Local Desktop cleanup is reported by
    # the run's own outcome, so the payload must say what it covers.
    payload = interpret_stop_result(
        DESKTOP_RUN_ID, _stop_result(stopped=True, unconfirmed=False)
    ).to_payload()
    assert payload["covers"] == ["host_bridge_processes"]
    assert payload["settled"] is True
    assert "run_settled" not in payload

    idle = not_attempted(None, REASON_NO_BOUND_RUN).to_payload()
    assert idle["covers"] == ["host_bridge_processes"]


def test_cancel_outcome_helpers_are_consistent() -> None:
    # A not-attempted outcome never claims a stop or an unconfirmed kill.
    payload = not_attempted(None, REASON_NO_BOUND_RUN).to_payload()
    assert payload["attempted"] is False
    assert payload["settled"] is False
    assert payload["unconfirmed"] is False
    assert payload["desktop"] is None


def test_cancel_attempted_unconfirmed_records_workflow_fact() -> None:
    # E06: the attempted settlement becomes session workflow state, so
    # resync (/ui/api/state, /ui/api/status) and a second tab restore
    # the unconfirmed stop instead of a clean one.
    async def run() -> None:
        agent = _BindingDesktopAgent([DESKTOP_RUN_ID])
        caller = _RecordingCaller(
            [interpret_stop_result(DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True))]
        )
        client = await _create_client(agent)
        try:
            status, payload = await _cancelled_payload(client, agent=agent, caller=caller)
            assert status == 200
            session_id = payload["session_id"]
            headers = {"X-Slavik-Session": session_id}
            hub = client.server.app["ui_hub"]
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["run_stop"] == payload["run_stop"]
            assert workflow["run_stop"]["unconfirmed"] is True
            # The fact names its generation inside the payload, so a
            # tab restoring the warning from workflow/resync can bind
            # it to the stopped stream (Codex P2 on #371).
            assert payload["run_stop"]["stream_id"] == payload["stream_id"]
            assert payload["stream_id"]
            for endpoint in ("/ui/api/state", "/ui/api/status"):
                snapshot = await (await client.get(endpoint, headers=headers)).json()
                assert snapshot["run_stop"] == payload["run_stop"], endpoint
            event = await hub.get_session_workflow_event(session_id)
            assert event["payload"]["run_stop"] == payload["run_stop"]
        finally:
            await client.close()

    asyncio.run(run())


def test_cancel_not_attempted_keeps_previous_workflow_fact() -> None:
    # A not-attempted answer claims nothing and must not erase the
    # previous attempted settlement from the workflow.
    async def run() -> None:
        agent = _CancellableStreamingAgent()
        caller = _RecordingCaller(
            [interpret_stop_result(DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True))]
        )
        client = await _create_client(agent)
        try:
            session_id, send_task = await _start_cancellable_send(client, agent)
            hub = client.server.app["ui_hub"]
            seeded = interpret_stop_result(
                DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True)
            ).to_payload()
            await hub.set_session_workflow(session_id, run_stop=seeded)
            client.server.app["run_stop_caller"] = caller
            response = await client.post(
                "/ui/api/chat/cancel",
                headers={"X-Slavik-Session": session_id},
            )
            payload = await response.json()
            send_response = await asyncio.wait_for(send_task, timeout=2)
            assert send_response.status == 200
            assert payload["run_stop"]["attempted"] is False
            assert payload["run_stop"]["reason"] == REASON_NO_BOUND_RUN
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["run_stop"] == seeded
        finally:
            await client.close()

    asyncio.run(run())


def test_local_desktop_decision_cancel_reports_scoped_receipt_and_keeps_workflow_fact(
    tmp_path: Path, monkeypatch
) -> None:
    # The canonical pending decision names a local attempt even without an
    # active generation; its scoped receipt must not overwrite an older
    # independent generation's Host Bridge fact.
    monkeypatch.chdir(tmp_path)
    target = str(tmp_path / "Downloads" / "decision.iso")
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_text("sensitive fixture")

    async def run() -> None:
        agent = DesktopApprovalAgent(target)
        client = await _create_client(agent)
        try:
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session_id}
            await _select_local_model(client, session_id)
            await client.post("/ui/api/mode", headers=headers, json={"mode": "desktop"})
            payload = await (
                await client.post(
                    "/ui/api/chat/send",
                    headers=headers,
                    json={"content": "delete the sensitive file"},
                )
            ).json()
            assert payload["decision"]["status"] == "pending"
            hub = client.server.app["ui_hub"]
            seeded = interpret_stop_result(
                DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True)
            ).to_payload()
            await hub.set_session_workflow(session_id, run_stop=seeded)
            response = await client.post("/ui/api/chat/cancel", headers=headers)
            assert response.status == 200
            cancel_payload = await response.json()
            assert cancel_payload["cancelled"] is True
            assert cancel_payload["stream_id"] is None
            run_stop = cancel_payload["run_stop"]
            assert run_stop["attempted"] is True
            assert run_stop["settled"] is True
            assert run_stop["unconfirmed"] is False
            assert run_stop["covers"] == ["local_desktop_cleanup"]
            assert run_stop["local_desktop_cleanup"]["state"] == "confirmed"
            assert (
                run_stop["run_id"]
                == payload["decision"]["context"]["resume_payload"]["desktop_run_id"]
            )
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["run_stop"] == seeded
        finally:
            await client.close()

    asyncio.run(run())


def test_new_send_clears_previous_run_stop_fact() -> None:
    # A new generation supersedes the previous settlement: the stale
    # unconfirmed fact is cleared at generation start.
    async def run() -> None:
        agent = _CancellableStreamingAgent()
        client = await _create_client(agent)
        try:
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = client.server.app["ui_hub"]
            seeded = interpret_stop_result(
                DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True)
            ).to_payload()
            await hub.set_session_workflow(session_id, run_stop=seeded)
            await _select_local_model(client, session_id)
            send_task = asyncio.create_task(
                client.post(
                    "/ui/api/chat/send",
                    json={"content": "write a deliberately long response"},
                    headers={"X-Slavik-Session": session_id},
                )
            )
            assert await asyncio.to_thread(agent.started.wait, 2)
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["run_stop"] is None
            response = await client.post(
                "/ui/api/chat/cancel",
                headers={"X-Slavik-Session": session_id},
            )
            assert response.status == 200
            send_response = await asyncio.wait_for(send_task, timeout=2)
            assert send_response.status == 200
        finally:
            await client.close()

    asyncio.run(run())


class _DelayedStopCaller:
    """Holds the bridge STOP answer until the test releases it."""

    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[tuple[str | None, str | None]] = []

    async def stop(self, *, principal_id: str | None, run_id: str | None):  # noqa: ANN201
        self.calls.append((principal_id, run_id))
        self.entered.set()
        await self.release.wait()
        return self.outcome


async def _late_stop_after_new_generation(outcome) -> None:  # noqa: ANN001
    # DOT P2 scenario: generation A is cancelled, its bridge STOP
    # answer is delayed; A settles and frees the session, generation
    # B starts (claiming/clearing the run_stop slot), and only then
    # does A's settlement arrive. It stays in A's cancel response but
    # must not become B's workflow/SSE/persisted fact.
    agent = _BindingDesktopAgent([DESKTOP_RUN_ID, "desktop-run-2"])
    caller = _DelayedStopCaller(outcome)
    client = await _create_client(agent)
    try:
        session_id, send_a = await _start_cancellable_send(client, agent)
        headers = {"X-Slavik-Session": session_id}
        hub = client.server.app["ui_hub"]
        queue = await hub.subscribe(session_id)
        client.server.app["run_stop_caller"] = caller
        cancel_a = asyncio.create_task(client.post("/ui/api/chat/cancel", headers=headers))
        await asyncio.wait_for(caller.entered.wait(), timeout=2)
        # A has settled (the cancel handler reached the bridge call),
        # so the session is free for generation B.
        send_a_response = await asyncio.wait_for(send_a, timeout=2)
        assert send_a_response.status == 200
        agent.started.clear()
        send_b = asyncio.create_task(
            client.post(
                "/ui/api/chat/send",
                json={"content": "write another deliberately long response"},
                headers=headers,
            )
        )
        assert await asyncio.to_thread(agent.started.wait, 2)
        while not queue.empty():
            queue.get_nowait()

        caller.release.set()
        cancel_response = await asyncio.wait_for(cancel_a, timeout=2)
        assert cancel_response.status == 200
        cancel_payload = await cancel_response.json()
        # A's own answer still carries its settlement.
        assert cancel_payload["cancelled"] is True
        assert cancel_payload["stream_id"]
        assert cancel_payload["run_stop"] == {
            **outcome.to_payload(),
            "stream_id": cancel_payload["stream_id"],
        }
        assert caller.calls == [(_principal_id_from_token(TEST_API_TOKEN), DESKTOP_RUN_ID)]

        workflow = await hub.get_session_workflow(session_id)
        assert workflow["run_stop"] is None
        event = await hub.get_session_workflow_event(session_id)
        assert event["payload"]["run_stop"] is None
        for endpoint in ("/ui/api/state", "/ui/api/status"):
            snapshot = await (await client.get(endpoint, headers=headers)).json()
            assert snapshot["run_stop"] is None, endpoint
        persisted = [item for item in hub._storage.load_sessions() if item.session_id == session_id]
        assert persisted and persisted[0].run_stop is None
        late_events = []
        while not queue.empty():
            late_events.append(queue.get_nowait())
        assert all(
            not (item["type"] == "session.workflow" and item["payload"].get("run_stop") is not None)
            for item in late_events
        )

        client.server.app["run_stop_caller"] = None
        cancel_b = await client.post("/ui/api/chat/cancel", headers=headers)
        assert cancel_b.status == 200
        send_b_response = await asyncio.wait_for(send_b, timeout=2)
        assert send_b_response.status == 200
    finally:
        await client.close()


def test_late_unconfirmed_stop_does_not_become_new_generation_fact() -> None:
    outcome = interpret_stop_result(DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True))
    asyncio.run(_late_stop_after_new_generation(outcome))


def test_late_settled_stop_does_not_become_new_generation_fact() -> None:
    outcome = interpret_stop_result(DESKTOP_RUN_ID, _stop_result(stopped=True, unconfirmed=False))
    asyncio.run(_late_stop_after_new_generation(outcome))


def test_cancel_current_generation_settled_records_workflow_fact() -> None:
    # Positive path: a settlement for the generation that still owns
    # the slot is recorded exactly as before.
    async def run() -> None:
        agent = _BindingDesktopAgent([DESKTOP_RUN_ID])
        caller = _RecordingCaller(
            [interpret_stop_result(DESKTOP_RUN_ID, _stop_result(stopped=True, unconfirmed=False))]
        )
        client = await _create_client(agent)
        try:
            status, payload = await _cancelled_payload(client, agent=agent, caller=caller)
            assert status == 200
            hub = client.server.app["ui_hub"]
            workflow = await hub.get_session_workflow(payload["session_id"])
            assert workflow["run_stop"] == payload["run_stop"]
            assert workflow["run_stop"]["settled"] is True
        finally:
            await client.close()

    asyncio.run(run())


def test_hub_run_stop_slot_claim_refuses_superseded_generation() -> None:
    # The currency check and the write share the hub lock with the
    # claim: after B claims, A's record is refused without an SSE
    # workflow event; B's own record still lands.
    from server.ui_hub import UIHub

    async def run() -> None:
        hub = UIHub()
        fact_a = interpret_stop_result(
            DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True)
        ).to_payload()
        fact_b = interpret_stop_result(
            "desktop-run-2",
            {
                "run_id": "desktop-run-2",
                "unconfirmed": False,
                "desktop": {"stopped": True, "unconfirmed": False},
            },
        ).to_payload()
        await hub.claim_run_stop_generation("S", "stream-a")
        assert await hub.record_run_stop("S", generation_id="stream-a", run_stop=fact_a)
        assert (await hub.get_session_workflow("S"))["run_stop"] == fact_a

        await hub.claim_run_stop_generation("S", "stream-b")
        assert (await hub.get_session_workflow("S"))["run_stop"] is None
        queue = await hub.subscribe("S")
        assert not await hub.record_run_stop("S", generation_id="stream-a", run_stop=fact_a)
        assert (await hub.get_session_workflow("S"))["run_stop"] is None
        assert queue.empty()
        persisted = [item for item in hub._storage.load_sessions() if item.session_id == "S"]
        assert persisted and persisted[0].run_stop is None

        assert await hub.record_run_stop("S", generation_id="stream-b", run_stop=fact_b)
        assert (await hub.get_session_workflow("S"))["run_stop"] == fact_b

    asyncio.run(run())


def _capture_generations(client, monkeypatch) -> list:  # noqa: ANN001,ANN202
    registry = client.server.app["chat_cancellation_registry"]
    captured: list = []
    original_start = registry.start
    original_start_now = registry.start_now

    async def capturing_start(*, session_id: str, stream_id: str):  # noqa: ANN202
        generation = await original_start(session_id=session_id, stream_id=stream_id)
        captured.append(generation)
        return generation

    def capturing_start_now(*, session_id: str, stream_id: str):  # noqa: ANN202
        # Bound chat send registration goes through start_now under
        # the shared hub/registry lock (incarnation admission).
        generation = original_start_now(session_id=session_id, stream_id=stream_id)
        captured.append(generation)
        return generation

    monkeypatch.setattr(registry, "start", capturing_start)
    monkeypatch.setattr(registry, "start_now", capturing_start_now)
    return captured


def _fail_claim(client, monkeypatch):  # noqa: ANN001,ANN202
    """Make the run-stop claim raise like a SQLite write error would."""
    hub = client.server.app["ui_hub"]
    original_claim = hub.claim_run_stop_generation

    async def failing_claim(session_id: str, stream_id: str, **_kwargs: object) -> None:
        raise RuntimeError("sqlite write failed while clearing run_stop")

    monkeypatch.setattr(hub, "claim_run_stop_generation", failing_claim)
    return hub, original_claim


def test_claim_failure_in_approval_continuation_releases_generation(
    tmp_path: Path, monkeypatch
) -> None:
    # Codex P2 (#371): the claim ran before the try/finally that
    # finishes the generation, so a persistence error while clearing
    # the previous run_stop left the session busy forever — later
    # sends answered chat_generation_in_progress and cancel never
    # saw ``finished`` set.
    monkeypatch.chdir(tmp_path)
    target = str(tmp_path / "Downloads" / "claim-fails.iso")
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_text("sensitive fixture")

    async def run() -> None:
        agent = _SinkRecordingDesktopAgent(target)
        client = await _create_client(agent)
        try:
            captured = _capture_generations(client, monkeypatch)
            registry = client.server.app["chat_cancellation_registry"]
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session_id}
            await _select_local_model(client, session_id)
            await client.post("/ui/api/mode", headers=headers, json={"mode": "desktop"})
            payload = await (
                await client.post(
                    "/ui/api/chat/send",
                    headers=headers,
                    json={"content": "delete the sensitive file"},
                )
            ).json()
            decision = payload["decision"]
            assert decision["status"] == "pending"

            hub, original_claim = _fail_claim(client, monkeypatch)
            approve = await client.post(
                "/ui/api/decision/respond",
                headers=headers,
                json={
                    "session_id": session_id,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            assert approve.status == 500
            continuation = captured[-1]
            assert continuation.finished.is_set()
            assert not await registry.is_active(session_id)
            assert agent.detach_calls == agent.attach_calls
            assert agent._generation_run_sink is None

            # The session is usable again: the next send is not
            # refused as chat_generation_in_progress.
            monkeypatch.setattr(hub, "claim_run_stop_generation", original_claim)
            await client.post("/ui/api/mode", headers=headers, json={"mode": "ask"})
            retry = await client.post(
                "/ui/api/chat/send",
                headers=headers,
                json={"content": "hello again"},
            )
            assert retry.status == 200
            assert not await registry.is_active(session_id)
        finally:
            await client.close()

    asyncio.run(run())


def test_claim_failure_in_send_releases_generation(monkeypatch) -> None:
    # Same class on the ordinary send path: a claim failure after
    # registry.start must still finish the generation.
    async def run() -> None:
        agent = DummyAgent()
        client = await _create_client(agent)
        try:
            captured = _capture_generations(client, monkeypatch)
            registry = client.server.app["chat_cancellation_registry"]
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session_id}
            await _select_local_model(client, session_id)

            hub, original_claim = _fail_claim(client, monkeypatch)
            failed = await client.post(
                "/ui/api/chat/send",
                headers=headers,
                json={"content": "hello"},
            )
            assert failed.status == 500
            generation = captured[-1]
            assert generation.finished.is_set()
            assert not await registry.is_active(session_id)
            assert agent._generation_run_sink is None

            monkeypatch.setattr(hub, "claim_run_stop_generation", original_claim)
            retry = await client.post(
                "/ui/api/chat/send",
                headers=headers,
                json={"content": "hello again"},
            )
            assert retry.status == 200
            assert not await registry.is_active(session_id)
        finally:
            await client.close()

    asyncio.run(run())


class _FailingSaveStorage:
    """Storage-boundary double: delegates to real SQLite storage but
    can refuse save_session like a SQLite write error would."""

    def __init__(self, inner) -> None:  # noqa: ANN001
        self._inner = inner
        self.fail_saves = False

    def __getattr__(self, name: str):  # noqa: ANN202
        return getattr(self._inner, name)

    def save_session(self, session, **kwargs) -> None:  # noqa: ANN001
        if self.fail_saves:
            raise RuntimeError("sqlite write failed")
        self._inner.save_session(session, **kwargs)


def _sqlite_hub(tmp_path: Path):  # noqa: ANN202
    from server.ui_hub import UIHub
    from server.ui_session_storage import SQLiteUISessionStorage

    storage = _FailingSaveStorage(SQLiteUISessionStorage(tmp_path / "ui.sqlite3"))
    return UIHub(storage=storage), storage


def _gate_landed_save(storage):  # noqa: ANN001, ANN202
    entered = threading.Event()
    release = threading.Event()
    original_save = storage._inner.save_session

    def slow_save(session, **kwargs) -> None:  # noqa: ANN001
        original_save(session, **kwargs)  # the write lands first
        entered.set()
        release.wait(5)

    storage.save_session = slow_save  # type: ignore[method-assign]
    return entered, release


async def _reload_run_stop(tmp_path: Path):  # noqa: ANN202
    from server.ui_hub import UIHub
    from server.ui_session_storage import SQLiteUISessionStorage

    hub = UIHub(storage=SQLiteUISessionStorage(tmp_path / "ui.sqlite3"))
    return (await hub.get_session_workflow("S"))["run_stop"]


def test_claim_storage_failure_keeps_previous_fact_and_owner(tmp_path: Path) -> None:
    # DOT P2 (#371, 8acbfea7): freeing the generation is not enough —
    # if clearing the previous settlement fails at the storage
    # boundary, memory/resync must keep the previous fact and owner,
    # matching what a restart reloads from SQLite.
    async def run() -> None:
        hub, storage = _sqlite_hub(tmp_path)
        fact_a = interpret_stop_result(
            DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True)
        ).to_payload()
        await hub.claim_run_stop_generation("S", "stream-a")
        assert await hub.record_run_stop("S", generation_id="stream-a", run_stop=fact_a)
        queue = await hub.subscribe("S")

        storage.fail_saves = True
        try:
            await hub.claim_run_stop_generation("S", "stream-b")
        except RuntimeError:
            pass
        else:
            raise AssertionError("claim must propagate the storage failure")
        storage.fail_saves = False

        assert (await hub.get_session_workflow("S"))["run_stop"] == fact_a
        event = await hub.get_session_workflow_event("S")
        assert event["payload"]["run_stop"] == fact_a
        assert queue.empty()
        persisted = [item for item in storage.load_sessions() if item.session_id == "S"]
        assert persisted and persisted[0].run_stop == fact_a
        # A restart reloads the same previous fact, not a cleared one.
        assert await _reload_run_stop(tmp_path) == fact_a

        # The previous owner still owns the slot; the failed claim's
        # generation does not.
        fact_b = interpret_stop_result(
            "desktop-run-2",
            {
                "run_id": "desktop-run-2",
                "unconfirmed": False,
                "desktop": {"stopped": True, "unconfirmed": False},
            },
        ).to_payload()
        assert not await hub.record_run_stop("S", generation_id="stream-b", run_stop=fact_b)
        assert await hub.record_run_stop("S", generation_id="stream-a", run_stop=fact_b)

    asyncio.run(run())


def test_record_storage_failure_keeps_previous_fact_and_owner(tmp_path: Path) -> None:
    # Same boundary on the record path: a refused settlement write
    # must not become the in-memory/resync fact.
    async def run() -> None:
        hub, storage = _sqlite_hub(tmp_path)
        fact_a = interpret_stop_result(
            DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True)
        ).to_payload()
        await hub.claim_run_stop_generation("S", "stream-a")
        queue = await hub.subscribe("S")

        storage.fail_saves = True
        try:
            await hub.record_run_stop("S", generation_id="stream-a", run_stop=fact_a)
        except RuntimeError:
            pass
        else:
            raise AssertionError("record must propagate the storage failure")
        storage.fail_saves = False

        assert (await hub.get_session_workflow("S"))["run_stop"] is None
        assert queue.empty()
        persisted = [item for item in storage.load_sessions() if item.session_id == "S"]
        assert all(item.run_stop is None for item in persisted)
        assert await _reload_run_stop(tmp_path) is None

        # Owner unchanged: the same generation can record once
        # storage recovers.
        assert await hub.record_run_stop("S", generation_id="stream-a", run_stop=fact_a)
        assert (await hub.get_session_workflow("S"))["run_stop"] == fact_a

    asyncio.run(run())


def test_claim_cancelled_after_write_landed_keeps_cleared_fact(tmp_path: Path) -> None:
    # Separate case: cancellation while waiting for a write that
    # actually lands must NOT roll back — memory and SQLite already
    # agree the previous fact is cleared and the new owner holds
    # the slot. The regular session.workflow event is still recorded
    # and delivered before the cancellation propagates (DOT residual
    # P2): GET already serves the cleared fact, so an open tab must
    # not keep the old one until a resync.
    async def run() -> None:
        hub, storage = _sqlite_hub(tmp_path)
        fact_a = interpret_stop_result(
            DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True)
        ).to_payload()
        await hub.claim_run_stop_generation("S", "stream-a")
        assert await hub.record_run_stop("S", generation_id="stream-a", run_stop=fact_a)
        queue = await hub.subscribe("S")

        entered, release = _gate_landed_save(storage)
        claim_task = asyncio.create_task(hub.claim_run_stop_generation("S", "stream-b"))
        assert await asyncio.to_thread(entered.wait, 2)
        claim_task.cancel()
        release.set()
        try:
            await claim_task
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("claim must propagate the cancellation")

        event = queue.get_nowait()
        assert event["type"] == "session.workflow"
        assert event["payload"]["run_stop"] is None
        assert queue.empty()
        assert (await hub.get_session_workflow("S"))["run_stop"] is None
        persisted = [item for item in storage.load_sessions() if item.session_id == "S"]
        assert persisted and persisted[0].run_stop is None
        assert await _reload_run_stop(tmp_path) is None
        # New owner holds the slot despite the cancellation.
        assert not await hub.record_run_stop("S", generation_id="stream-a", run_stop=fact_a)
        assert await hub.record_run_stop("S", generation_id="stream-b", run_stop=fact_a)

    asyncio.run(run())


def test_record_cancelled_after_write_landed_delivers_workflow_event(
    tmp_path: Path,
) -> None:
    # Same boundary on the record path: a settlement whose write
    # landed before the cancellation is the current fact in memory,
    # SQLite and the delivered session.workflow event alike; only
    # then does the cancellation propagate.
    async def run() -> None:
        hub, storage = _sqlite_hub(tmp_path)
        fact_a = interpret_stop_result(
            DESKTOP_RUN_ID, _stop_result(stopped=False, unconfirmed=True)
        ).to_payload()
        await hub.claim_run_stop_generation("S", "stream-a")
        queue = await hub.subscribe("S")

        entered, release = _gate_landed_save(storage)
        record_task = asyncio.create_task(
            hub.record_run_stop("S", generation_id="stream-a", run_stop=fact_a)
        )
        assert await asyncio.to_thread(entered.wait, 2)
        record_task.cancel()
        release.set()
        try:
            await record_task
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("record must propagate the cancellation")

        event = queue.get_nowait()
        assert event["type"] == "session.workflow"
        assert event["payload"]["run_stop"] == fact_a
        assert queue.empty()
        assert (await hub.get_session_workflow("S"))["run_stop"] == fact_a
        persisted = [item for item in storage.load_sessions() if item.session_id == "S"]
        assert persisted and persisted[0].run_stop == fact_a
        assert await _reload_run_stop(tmp_path) == fact_a

    asyncio.run(run())
