from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from shared.models import LLMMessage
from shared.ordinary_ask import official_route_digest


def _deadline(seconds=5):
    return time.monotonic() + seconds, (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat()


def _response(**changes):
    data = {
        "object": "chat.completion",
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "answer",
                    "reasoning_content": None,
                },
            }
        ],
        # Usage intentionally exceeds the ASCII request size. No token-to-byte
        # inference or estimated billing is permissible on the official route.
        "usage": {"prompt_tokens": 2_000, "completion_tokens": 2, "total_tokens": 2_002},
    }
    data.update(changes)
    return json.dumps(data).encode()


def test_exact_one_shot_prepared_bytes_and_observed_usage():
    from llm.official_deepseek_text import (
        OfficialDeepSeekOneShot,
        OfficialDeepSeekRoute,
        OfficialTextObserved,
        OfficialTextUnknown,
        RawOfficialReply,
        prepare_official_deepseek_text,
    )

    async def run():
        route = OfficialDeepSeekRoute(64, 4096)
        messages = (LLMMessage(role="user", content="привет"),)
        prepared = prepare_official_deepseek_text(route, messages)
        assert prepared.route_digest == official_route_digest(64, 4096)
        assert prepared.request_digest == hashlib.sha256(prepared.body).hexdigest()
        assert json.loads(prepared.body) == {
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "привет"}],
            "thinking": {"type": "disabled"},
            "max_tokens": 64,
            "stream": False,
        }
        calls = []

        async def mock_http(body, *, api_key, deadline_monotonic, deadline_at, cancelled):
            calls.append((body, api_key, deadline_monotonic, deadline_at))
            return RawOfficialReply(200, _response())

        sender = OfficialDeepSeekOneShot(
            route, api_key_provider=lambda: "mock-key", transport=mock_http
        )
        deadline, wall = _deadline()
        args = dict(
            expected_request_digest=prepared.request_digest,
            expected_route_digest=prepared.route_digest,
            deadline_monotonic=deadline,
            deadline_at=wall,
        )
        result = await sender.send(prepared, **args)
        assert type(result) is OfficialTextObserved
        assert result.text == "answer"
        assert result.output_digest == hashlib.sha256(b"answer").hexdigest()
        assert result.response_digest == hashlib.sha256(_response()).hexdigest()
        assert result.usage == (2_000, 2, 2_002)
        assert result.reported_amount == 1
        assert result.billed_amount is None
        assert calls == [(prepared.body, "mock-key", deadline, wall)]
        repeated = await sender.send(prepared, **args)
        assert type(repeated) is OfficialTextUnknown
        assert len(calls) == 1

    asyncio.run(run())


def test_preflight_invalid_wire_cannot_resolve_secret_or_send():
    from llm.official_deepseek_text import (
        OfficialDeepSeekOneShot,
        OfficialDeepSeekRoute,
        OfficialTextRefused,
        prepare_official_deepseek_text,
    )

    async def run():
        route = OfficialDeepSeekRoute(64, 4096)
        prepared = prepare_official_deepseek_text(route, (LLMMessage("user", "hello"),))
        data = json.loads(prepared.body)
        data["tools"] = []
        bad = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        forged = replace(prepared, body=bad, request_digest=hashlib.sha256(bad).hexdigest())

        def forbidden_key():
            pytest.fail("credential was resolved for invalid wire")

        async def forbidden_http(*args, **kwargs):
            pytest.fail("invalid wire was sent")

        sender = OfficialDeepSeekOneShot(
            route, api_key_provider=forbidden_key, transport=forbidden_http
        )
        deadline, wall = _deadline()
        result = await sender.send(
            forged,
            expected_request_digest=forged.request_digest,
            expected_route_digest=prepared.route_digest,
            deadline_monotonic=deadline,
            deadline_at=wall,
        )
        assert type(result) is OfficialTextRefused
        assert result.receipt_kind == "pre_call_refused"

    asyncio.run(run())


@pytest.mark.parametrize(
    "case",
    [
        "timeout",
        "error",
        "redirect",
        "bad_usage",
        "oversize",
        "duplicate",
        "alias_model",
        "cancelled_after_dispatch",
    ],
)
def test_unknown_outcome_never_retries(case):
    from llm.official_deepseek_text import (
        OfficialDeepSeekOneShot,
        OfficialDeepSeekRoute,
        OfficialTextUnknown,
        RawOfficialReply,
        prepare_official_deepseek_text,
    )

    async def run():
        route = OfficialDeepSeekRoute(64, 4096)
        prepared = prepare_official_deepseek_text(route, (LLMMessage("user", "hello"),))
        calls = []

        async def mocked(body, **kwargs):
            calls.append(body)
            if case == "timeout":
                await asyncio.sleep(10)
            if case == "error":
                raise OSError("raw-secret-from-provider")
            if case == "cancelled_after_dispatch":
                raise asyncio.CancelledError
            if case == "alias_model":
                return RawOfficialReply(200, _response(model="deepseek-v4-flash"))
            if case == "redirect":
                return RawOfficialReply(307, b"")
            if case == "bad_usage":
                return RawOfficialReply(200, _response(usage={"prompt_tokens": True}))
            if case == "oversize":
                return RawOfficialReply(200, b"x" * (128 * 1024 + 1))
            return RawOfficialReply(200, b'{"object":"chat.completion","object":"duplicate"}')

        sender = OfficialDeepSeekOneShot(
            route, api_key_provider=lambda: "mock-key", transport=mocked
        )
        deadline, wall = _deadline(0.1 if case == "timeout" else 5)
        args = dict(
            expected_request_digest=prepared.request_digest,
            expected_route_digest=prepared.route_digest,
            deadline_monotonic=deadline,
            deadline_at=wall,
        )
        result = await sender.send(prepared, **args)
        assert type(result) is OfficialTextUnknown
        assert "raw-secret" not in repr(result)
        assert type(await sender.send(prepared, **args)) is OfficialTextUnknown
        assert len(calls) == 1

    asyncio.run(run())


def test_unqualified_response_has_usage_but_no_output_and_429_refused():
    from llm.official_deepseek_text import (
        OfficialDeepSeekOneShot,
        OfficialDeepSeekRoute,
        OfficialTextObserved,
        OfficialTextRefused,
        RawOfficialReply,
        prepare_official_deepseek_text,
    )

    async def run():
        route = OfficialDeepSeekRoute(64, 4096)
        prepared = prepare_official_deepseek_text(route, (LLMMessage("user", "hello"),))

        async def send(reply):
            async def mock(*args, **kwargs):
                return reply

            sender = OfficialDeepSeekOneShot(
                route, api_key_provider=lambda: "mock-key", transport=mock
            )
            deadline, wall = _deadline()
            return await sender.send(
                prepared,
                expected_request_digest=prepared.request_digest,
                expected_route_digest=prepared.route_digest,
                deadline_monotonic=deadline,
                deadline_at=wall,
            )

        result = await send(
            RawOfficialReply(
                200,
                _response(
                    choices=[
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "unqualified",
                                "tool_calls": [{}],
                            },
                        }
                    ]
                ),
            )
        )
        assert type(result) is OfficialTextObserved
        assert result.usage == (2000, 2, 2002)
        assert result.text is None and result.output_digest is None
        refused = await send(RawOfficialReply(429, b"rate limit"))
        assert type(refused) is OfficialTextRefused
        assert refused.receipt_kind == "admission_refused"
        assert refused.status_code == 429
        assert refused.response_digest == hashlib.sha256(b"rate limit").hexdigest()

    asyncio.run(run())


def test_direct_transport_refuses_arbitrary_raw_body_before_network(monkeypatch):
    from llm import official_deepseek_text as module

    async def run():
        def forbidden_resolver(*args, **kwargs):
            pytest.fail("unqualified raw body reached network setup")

        monkeypatch.setattr(module.aiohttp, "AsyncResolver", forbidden_resolver)
        deadline, wall = _deadline()
        with pytest.raises(ValueError):
            await module.send_official_deepseek_http_once(
                b'{"tools":[]}',
                api_key="mock-key",
                deadline_monotonic=deadline,
                deadline_at=wall,
                cancelled=lambda: False,
            )

    asyncio.run(run())


def _mock_aiohttp(monkeypatch, module, case, cancelled_state):
    """No socket, DNS, external credentials or network-backed fake server."""
    calls = {"posts": [], "chunks": 0, "resolver_closed": False}
    tls = object()

    class Resolver:
        def __init__(self, **kwargs):
            calls["resolver"] = kwargs

        async def close(self):
            calls["resolver_closed"] = True

    class Connector:
        def __init__(self, **kwargs):
            calls["connector"] = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

    class Content:
        async def iter_chunked(self, size):
            assert size == 8 * 1024
            chunks = (
                [b"x" * size] * 19 if case == "oversize" else [_response()[:20], _response()[20:]]
            )
            for chunk in chunks:
                calls["chunks"] += 1
                yield chunk

    class Response:
        status = 307 if case == "redirect" else 200
        headers = {"Content-Encoding": "gzip"} if case == "compressed" else {}
        content_length = 128 * 1024 + 1 if case == "oversize_header" else None
        content_type = "text/event-stream" if case == "sse" else "application/json"
        content = Content()

        async def __aenter__(self):
            if case == "slow_headers":
                await asyncio.sleep(10)
            return self

        async def __aexit__(self, *exc):
            return None

    class Session:
        def __init__(self, **kwargs):
            calls["session"] = kwargs

        async def __aenter__(self):
            if case == "stop_before_post":
                cancelled_state[0] = True
            return self

        async def __aexit__(self, *exc):
            return None

        def post(self, url, **kwargs):
            calls["posts"].append((url, kwargs))
            return Response()

    monkeypatch.setattr(module.aiohttp, "AsyncResolver", Resolver)
    monkeypatch.setattr(module.aiohttp, "TCPConnector", Connector)
    monkeypatch.setattr(module.aiohttp, "ClientSession", Session)

    def verify_tls(*, cafile):
        calls["ca"] = cafile
        return tls

    monkeypatch.setattr(module.ssl, "create_default_context", verify_tls)
    return calls, tls


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "redirect",
        "oversize",
        "oversize_header",
        "compressed",
        "sse",
        "slow_headers",
        "stop_before_post",
    ],
)
def test_production_sender_uses_exact_one_http_post_and_bounded_body(monkeypatch, case):
    from llm import official_deepseek_text as module

    async def run():
        stopped = [False]
        calls, tls = _mock_aiohttp(monkeypatch, module, case, stopped)
        route = module.OfficialDeepSeekRoute(64, 4096)
        prepared = module.prepare_official_deepseek_text(route, (LLMMessage("user", "hello"),))
        sender = module.OfficialDeepSeekOneShot(
            route,
            api_key_provider=lambda: "mock-key",
            transport=module.send_official_deepseek_http_once,
            cancelled=lambda: stopped[0],
        )
        deadline, wall = _deadline(0.1 if case == "slow_headers" else 5)
        args = dict(
            expected_request_digest=prepared.request_digest,
            expected_route_digest=prepared.route_digest,
            deadline_monotonic=deadline,
            deadline_at=wall,
        )
        result = await sender.send(prepared, **args)
        if case == "ok":
            assert type(result) is module.OfficialTextObserved and result.text == "answer"
        else:
            assert type(result) is module.OfficialTextUnknown
        # The production sender is fake-transport-tested, never connected.
        assert calls["resolver_closed"]
        assert calls["connector"]["force_close"] is True
        assert calls["connector"]["limit"] == 1
        assert calls["session"]["trust_env"] is False
        assert calls["session"]["auto_decompress"] is False
        assert calls["session"]["timeout"].total <= (0.1 if case == "slow_headers" else 5)
        assert calls["ca"] == module.DEFAULT_CA_BUNDLE_PATH
        if case == "stop_before_post":
            assert calls["posts"] == []
        else:
            assert len(calls["posts"]) == 1
            url, wire = calls["posts"][0]
            assert url == "https://api.deepseek.com/chat/completions"
            assert wire["data"] == prepared.body
            assert "json" not in wire
            assert wire["allow_redirects"] is False
            assert wire["proxy"] is None
            assert wire["ssl"] is tls
            assert wire["headers"]["Accept-Encoding"] == "identity"
            assert wire["headers"]["Authorization"] == "Bearer mock-key"
        if case == "oversize":
            assert calls["chunks"] == 17  # stops at first excessive chunk, not all 19
        if case in ("oversize_header", "compressed", "sse", "slow_headers", "stop_before_post"):
            assert calls["chunks"] == 0
        assert type(await sender.send(prepared, **args)) is module.OfficialTextUnknown
        assert len(calls["posts"]) <= 1

    asyncio.run(run())


@pytest.mark.parametrize("reason", ["expired", "stop", "credential_missing", "invalid_digest"])
def test_known_pre_call_refusal_never_invokes_http(reason):
    from llm import official_deepseek_text as module

    async def run():
        route = module.OfficialDeepSeekRoute(64, 4096)
        prepared = module.prepare_official_deepseek_text(route, (LLMMessage("user", "hello"),))
        key_reads = []

        def key():
            key_reads.append(True)
            return None

        async def http(*args, **kwargs):
            pytest.fail("pre-call refusal invoked HTTP")

        sender = module.OfficialDeepSeekOneShot(
            route, api_key_provider=key, transport=http, cancelled=lambda: reason == "stop"
        )
        deadline, wall = _deadline(-1 if reason == "expired" else 5)
        result = await sender.send(
            prepared,
            expected_request_digest="f" * 64
            if reason == "invalid_digest"
            else prepared.request_digest,
            expected_route_digest=prepared.route_digest,
            deadline_monotonic=deadline,
            deadline_at=wall,
        )
        assert type(result) is module.OfficialTextRefused
        assert result.receipt_kind == "pre_call_refused"
        assert len(key_reads) == (1 if reason == "credential_missing" else 0)

    asyncio.run(run())


@pytest.mark.parametrize(
    "message",
    [
        LLMMessage("tool", "command", tool_call_id="tool"),
        LLMMessage("user", "hello", responses_items=({"role": "user"},)),
        LLMMessage("user", "hello", tool_calls=[]),
        LLMMessage("user", "hello", reasoning_content="hidden"),
        LLMMessage("user", ""),
    ],
)
def test_prepare_refuses_non_text_route_structures(message):
    from llm import official_deepseek_text as module

    with pytest.raises(ValueError):
        module.prepare_official_deepseek_text(module.OfficialDeepSeekRoute(64, 4096), (message,))


def test_deadline_is_rechecked_after_key_resolution():
    from llm import official_deepseek_text as module

    async def run():
        route = module.OfficialDeepSeekRoute(64, 4096)
        prepared = module.prepare_official_deepseek_text(route, (LLMMessage("user", "hello"),))
        reads = []

        def key():
            reads.append(True)
            time.sleep(0.1)
            return "mock-key"

        async def http(*args, **kwargs):
            pytest.fail("expired credential lookup dispatched request")

        sender = module.OfficialDeepSeekOneShot(route, api_key_provider=key, transport=http)
        deadline, wall = _deadline(0.05)
        outcome = await sender.send(
            prepared,
            expected_request_digest=prepared.request_digest,
            expected_route_digest=prepared.route_digest,
            deadline_monotonic=deadline,
            deadline_at=wall,
        )
        assert reads == [True]
        assert type(outcome) is module.OfficialTextRefused
        assert outcome.reason_code == "dispatch_closed"

    asyncio.run(run())


def test_established_endpoint_mismatch_refuses_before_network(monkeypatch):
    from llm import official_deepseek_text as module

    async def run():
        route = module.OfficialDeepSeekRoute(64, 4096)
        prepared = module.prepare_official_deepseek_text(route, (LLMMessage("user", "hello"),))
        monkeypatch.setattr(module, "BRAIN_DEEPSEEK_ENDPOINT", "https://invalid.example/")
        monkeypatch.setattr(
            module.aiohttp,
            "AsyncResolver",
            lambda **kwargs: pytest.fail("endpoint mismatch reached network"),
        )
        deadline, wall = _deadline()
        with pytest.raises(ValueError, match="endpoint mismatch"):
            await module.send_official_deepseek_http_once(
                prepared.body,
                api_key="mock-key",
                deadline_monotonic=deadline,
                deadline_at=wall,
                cancelled=lambda: False,
            )

    asyncio.run(run())


def test_concurrent_calls_only_one_dispatch():
    from llm import official_deepseek_text as module

    async def run():
        route = module.OfficialDeepSeekRoute(64, 4096)
        prepared = module.prepare_official_deepseek_text(route, (LLMMessage("user", "hello"),))
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def mock(body, **kwargs):
            calls.append(body)
            entered.set()
            await release.wait()
            return module.RawOfficialReply(200, _response())

        sender = module.OfficialDeepSeekOneShot(
            route, api_key_provider=lambda: "mock-key", transport=mock
        )
        deadline, wall = _deadline()
        args = dict(
            expected_request_digest=prepared.request_digest,
            expected_route_digest=prepared.route_digest,
            deadline_monotonic=deadline,
            deadline_at=wall,
        )
        first = asyncio.create_task(sender.send(prepared, **args))
        await entered.wait()
        second = await sender.send(prepared, **args)
        assert type(second) is module.OfficialTextUnknown
        release.set()
        assert type(await first) is module.OfficialTextObserved
        assert calls == [prepared.body]

    asyncio.run(run())


def test_reasoning_usage_makes_output_unqualified_without_inventing_bill():
    from llm import official_deepseek_text as module

    async def run():
        route = module.OfficialDeepSeekRoute(64, 4096)
        request = module.prepare_official_deepseek_text(route, (LLMMessage("user", "hello"),))

        async def mock(*args, **kwargs):
            return module.RawOfficialReply(
                200,
                _response(
                    usage={
                        "prompt_tokens": 2000,
                        "completion_tokens": 2,
                        "total_tokens": 2002,
                        "completion_tokens_details": {"reasoning_tokens": 1},
                        "billed_amount": 99,
                    }
                ),
            )

        sender = module.OfficialDeepSeekOneShot(
            route, api_key_provider=lambda: "mock-key", transport=mock
        )
        deadline, wall = _deadline()
        observed = await sender.send(
            request,
            expected_request_digest=request.request_digest,
            expected_route_digest=request.route_digest,
            deadline_monotonic=deadline,
            deadline_at=wall,
        )
        assert type(observed) is module.OfficialTextObserved
        assert observed.usage == (2000, 2, 2002)
        assert observed.text is None and observed.output_digest is None
        assert observed.reported_amount == 1 and observed.billed_amount is None

    asyncio.run(run())
