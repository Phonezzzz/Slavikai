from __future__ import annotations

# ruff: noqa: F403,F405
import asyncio

from host_bridge.client import BridgeClientError
from host_bridge.protocol import CAPABILITY_PROCESS_STOP
from server.bridge_client import BridgeCallResult
from server.http.common.auth import _principal_id_from_token
from server.http.common.run_stop import (
    REASON_MALFORMED,
    REASON_NO_RUN,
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
    async def run() -> None:
        bridge = _FakeBridge(error=BridgeClientError("request_timeout", "no answer"))
        caller = RunStopCaller(bridge)

        outcome = await caller.stop(principal_id="owner", run_id=DESKTOP_RUN_ID)

        assert outcome.attempted is True
        assert outcome.settled is False
        assert outcome.unconfirmed is True
        assert outcome.reason == REASON_UNKNOWN
        assert outcome.error is not None and "request_timeout" in outcome.error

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

    asyncio.run(run())


def test_run_stop_caller_without_run_id_sends_nothing() -> None:
    async def run() -> None:
        bridge = _FakeBridge(result=_stop_result(stopped=True, unconfirmed=False))
        caller = RunStopCaller(bridge)

        outcome = await caller.stop(principal_id="owner", run_id=None)

        assert outcome.attempted is False
        assert outcome.settled is False
        assert outcome.reason == REASON_NO_RUN
        assert bridge.calls == []

    asyncio.run(run())


def test_run_stop_caller_missing_socket_is_unknown() -> None:
    async def run() -> None:
        bridge = _FakeBridge(error=FileNotFoundError("host-bridge.sock"))
        caller = RunStopCaller(bridge)

        outcome = await caller.stop(principal_id="owner", run_id=DESKTOP_RUN_ID)

        assert outcome.attempted is True
        assert outcome.settled is False
        assert outcome.unconfirmed is True
        assert outcome.reason == REASON_UNKNOWN

    asyncio.run(run())


def test_run_stop_caller_rejects_result_without_desktop_block() -> None:
    def check() -> None:
        outcome = interpret_stop_result(DESKTOP_RUN_ID, {"run_id": DESKTOP_RUN_ID})
        assert outcome.settled is False
        assert outcome.unconfirmed is True
        assert outcome.reason == REASON_MALFORMED

    check()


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


async def _cancelled_payload(
    client: TestClient,
    *,
    agent: _CancellableStreamingAgent,
    caller,  # noqa: ANN001
    desktop_run_id: str | None = DESKTOP_RUN_ID,
):  # noqa: ANN201
    session_id, send_task = await _start_cancellable_send(client, agent)
    agent._active_desktop_run_id = desktop_run_id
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
        agent = _CancellableStreamingAgent()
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
        agent = _CancellableStreamingAgent()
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


def test_chat_cancel_without_desktop_run_reports_not_attempted() -> None:
    async def run() -> None:
        agent = _CancellableStreamingAgent()
        expected = interpret_stop_result(
            DESKTOP_RUN_ID, _stop_result(stopped=True, unconfirmed=False)
        )
        caller = _RecordingCaller([expected])
        client = await _create_client(agent)
        try:
            status, payload = await _cancelled_payload(
                client, agent=agent, caller=caller, desktop_run_id=None
            )
            assert status == 200
            assert payload["cancelled"] is True
            run_stop = payload["run_stop"]
            assert run_stop["attempted"] is False
            assert run_stop["settled"] is False
            assert run_stop["unconfirmed"] is False
            assert run_stop["reason"] == REASON_NO_RUN
            assert caller.calls == []
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_cancel_without_bridge_reports_not_configured() -> None:
    async def run() -> None:
        agent = _CancellableStreamingAgent()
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
        agent = _CancellableStreamingAgent()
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


def test_cancel_outcome_helpers_are_consistent() -> None:
    # A not-attempted outcome never claims a stop or an unconfirmed kill.
    payload = not_attempted(None, REASON_NO_RUN).to_payload()
    assert payload["attempted"] is False
    assert payload["settled"] is False
    assert payload["unconfirmed"] is False
    assert payload["desktop"] is None
