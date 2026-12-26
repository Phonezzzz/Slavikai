from __future__ import annotations

import asyncio

from core.agent_response import AgentResponse, ResponseFailure, ResponseProduced
from core.provider_error import RouteChange
from llm.route_contract import TypedProviderError
from llm.stream_model import Done, Error, TextDelta
from server.http.common.streaming import _publish_chat_protocol_event
from server.http.handlers.ui_chat import _typed_error_payload

# ruff: noqa: F403,F405
from .fakes import *


def _typed_error() -> TypedProviderError:
    return TypedProviderError(
        code="rate_limited",
        provider="deepseek",
        retryable=True,
        dispatch_state="responded",
        outcome_unknown=False,
        status_code=429,
        retry_after_seconds=12.5,
        provider_error_code="rate_limit_exceeded",
    )


class _TypedStreamErrorAgent(DummyAgent):
    def respond_stream(self, messages, cancellation_token=None):  # noqa: ANN001
        del messages, cancellation_token
        typed = _typed_error().to_ui_dict()
        message = "Провайдер ограничил частоту запросов."
        yield Error(message=message, code="provider_model_error", typed_error=typed)
        yield ResponseProduced(
            AgentResponse(
                f"[{message}]",
                failure=ResponseFailure("provider_model_error", message, typed_error=typed),
            )
        )
        yield Done(finish_reason="error")


class _TypedSyncFailureAgent(DummyAgent):
    def respond(self, messages, *, auto_capture=None) -> AgentResponse:
        del messages, auto_capture
        typed = _typed_error().to_ui_dict()
        message = "Провайдер ограничил частоту запросов."
        return AgentResponse(
            f"[{message}]",
            failure=ResponseFailure("provider_model_error", message, typed_error=typed),
        )


class _RouteChangeAgent(DummyAgent):
    def respond_stream(self, messages, cancellation_token=None):  # noqa: ANN001
        del messages, cancellation_token
        change = RouteChange(
            from_provider="deepseek",
            from_model="m1",
            to_provider="openrouter",
            to_model="m2",
            error_code="quota_exhausted",
        )
        yield TextDelta(text="ответ с резервного маршрута")
        yield ResponseProduced(AgentResponse("ответ с резервного маршрута", route_change=change))
        yield Done()


async def _send(client) -> dict:  # noqa: ANN001
    session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
    await _select_local_model(client, session_id)
    response = await client.post(
        "/ui/api/chat/send",
        json={"content": "trigger"},
        headers={"X-Slavik-Session": session_id},
    )
    assert response.status == 200
    return await response.json()


def test_stream_typed_error_reaches_ui_with_all_fields() -> None:
    async def run() -> None:
        client = await _create_client(_TypedStreamErrorAgent())
        try:
            payload = await _send(client)
            typed = payload["generation_error"]["typed_error"]
            assert typed == {
                "code": "rate_limited",
                "provider": "deepseek",
                "retryable": True,
                "dispatch_state": "responded",
                "outcome_unknown": False,
                "status_code": 429,
                "retry_after_seconds": 12.5,
                "provider_error_code": "rate_limit_exceeded",
            }
            assert payload["generation_error"]["code"] == "provider_model_error"
            assert payload["route_change"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_sync_response_failure_reaches_ui_with_typed_error() -> None:
    async def run() -> None:
        client = await _create_client(_TypedSyncFailureAgent())
        try:
            payload = await _send(client)
            assert payload["generation_error"]["typed_error"]["code"] == "rate_limited"
            assert payload["generation_error"]["typed_error"]["provider_error_code"] == (
                "rate_limit_exceeded"
            )
            assert payload["generation_error"]["message"] == (
                "Провайдер ограничил частоту запросов."
            )
        finally:
            await client.close()

    asyncio.run(run())


def test_route_change_reaches_ui_payload() -> None:
    async def run() -> None:
        client = await _create_client(_RouteChangeAgent())
        try:
            payload = await _send(client)
            assert payload["route_change"] == {
                "from": {"provider": "deepseek", "model": "m1"},
                "to": {"provider": "openrouter", "model": "m2"},
                "error_code": "quota_exhausted",
            }
            assert payload["generation_error"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_stream_protocol_error_forwards_full_typed_error() -> None:
    class Hub:
        def __init__(self) -> None:
            self.events: list[dict] = []

        async def publish(self, session_id, event, **kwargs):  # noqa: ANN001
            del session_id, kwargs
            self.events.append(event)

    hub = Hub()
    event = Error(
        message="rate",
        code="provider_model_error",
        typed_error=_typed_error().to_ui_dict(),
    )
    asyncio.run(
        _publish_chat_protocol_event(
            hub,  # type: ignore[arg-type]
            session_id="session",
            stream_id="stream",
            event=event,
        )
    )
    assert hub.events[0]["payload"]["typed_error"] == _typed_error().to_ui_dict()


def test_typed_error_scalar_filter_keeps_exact_types() -> None:
    class Hub:
        def __init__(self) -> None:
            self.events: list[dict] = []

        async def publish(self, session_id, event, **kwargs):  # noqa: ANN001
            del session_id, kwargs
            self.events.append(event)

    class IntSubclass(int):
        pass

    hub = Hub()
    typed = _typed_error().to_ui_dict()
    typed["status_code"] = IntSubclass(429)
    typed["retryable"] = True
    typed["outcome_unknown"] = False
    asyncio.run(
        _publish_chat_protocol_event(
            hub,  # type: ignore[arg-type]
            session_id="session",
            stream_id="stream",
            event=Error(message="rate", code="provider_model_error", typed_error=typed),
        )
    )
    forwarded = hub.events[0]["payload"]["typed_error"]
    assert forwarded["code"] == "rate_limited"
    assert forwarded["provider_error_code"] == "rate_limit_exceeded"
    # Bare isinstance(..., int) would accept the subclass; exact
    # type filter drops it. Bool stays bool, never int.
    assert "status_code" not in forwarded
    assert forwarded["retryable"] is True
    assert type(forwarded["retryable"]) is bool
    assert _typed_error_payload(
        {"code": "rate_limited", "status_code": IntSubclass(429), "retryable": True}
    ) == {"code": "rate_limited", "retryable": True}
