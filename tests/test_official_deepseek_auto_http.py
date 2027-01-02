from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from time import monotonic
from uuid import uuid4

import pytest

from core.task_run_storage import TaskRunStore
from llm import official_deepseek_auto_http as module
from llm.deepseek_brain import DeepSeekBrain
from llm.diagnostic_deepseek_auto import (
    DiagnosticDeepSeekBrain,
    DiagnosticRefused,
    DiagnosticReply,
    _body,
)
from llm.retry import ProviderRequestError
from llm.types import ToolSpec
from shared.models import LLMMessage
from shared.task_run import RunScope, RunState, TransitionAuthority
from tests.test_diagnostic_deepseek_auto import CONFIG, reply


def _wire():
    data = DeepSeekBrain(api_key_provider=lambda: None).prepare_provider_payload(
        [LLMMessage("user", "synthetic")],
        CONFIG,
        [ToolSpec("workspace_read", "Read fixture", {"type": "object"})],
    )
    data["stream"] = False
    return _body(data)


def _mock_http(monkeypatch, case, stopped):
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
            assert size == 8192
            chunks = [b"x" * size] * 19 if case == "oversize" else [reply().body]
            if case == "echo":
                chunks = [b"fixture-key"]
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
                stopped[0] = True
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
        "echo",
    ],
)
def test_direct_transport_one_fixed_post_bounded_and_no_secrets(monkeypatch, case):
    stopped = [False]
    calls, tls = _mock_http(monkeypatch, case, stopped)
    wire = _wire()
    seconds = 0.05 if case == "slow_headers" else 5

    async def run():
        return await module.send_official_deepseek_auto_http_once(
            wire,
            config=CONFIG,
            api_key="fixture-key",
            deadline_monotonic=monotonic() + seconds,
            deadline=datetime.now(UTC) + timedelta(seconds=seconds),
            cancelled=lambda: stopped[0],
        )

    if case in {"ok", "redirect"}:
        result = asyncio.run(run())
        assert result.status == (200 if case == "ok" else 307)
    else:
        with pytest.raises(RuntimeError, match="Official diagnostic outcome unknown") as error:
            asyncio.run(run())
        assert "fixture-key" not in str(error.value)
    assert calls["resolver_closed"]
    assert calls["connector"]["force_close"] is True
    assert calls["connector"]["limit"] == 1
    assert calls["session"]["trust_env"] is False
    assert calls["session"]["auto_decompress"] is False
    assert calls["ca"] == module.DEFAULT_CA_BUNDLE_PATH
    if case == "stop_before_post":
        assert not calls["posts"]
    else:
        assert len(calls["posts"]) == 1
        url, args = calls["posts"][0]
        assert url == "https://api.deepseek.com/chat/completions"
        assert args["data"] == wire and "json" not in args
        assert args["allow_redirects"] is False and args["proxy"] is None
        assert args["ssl"] is tls and args["headers"]["Accept-Encoding"] == "identity"
    if case == "oversize":
        assert calls["chunks"] == 17


def test_unqualified_body_refused_before_network_setup(monkeypatch):
    monkeypatch.setattr(
        module.aiohttp, "AsyncResolver", lambda **kwargs: pytest.fail("network setup")
    )
    with pytest.raises(ValueError):
        asyncio.run(
            module.send_official_deepseek_auto_http_once(
                b'{"model":"other"}',
                config=CONFIG,
                api_key="fixture-key",
                deadline_monotonic=monotonic() + 5,
                deadline=datetime.now(UTC) + timedelta(seconds=5),
                cancelled=lambda: False,
            )
        )


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_official_gate_uses_existing_ledger_counts_and_exact_refusal(tmp_path, status):
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("fixture-owner", "fixture-session")
    run = store.admit(
        scope, request_key="one", goal="fixture", mode="auto", request_fingerprint="e" * 64
    )
    key_reads = []
    calls = []

    def credential():
        assert store.run_provider_budget_status(scope, run.task_run_id)["pending_attempts"] == 1
        key_reads.append(True)
        return module.BoundDiagnosticCredential(scope, "deepseek", "c" * 64, "fixture-key")

    async def sender(body, **kwargs):
        calls.append(body)
        assert kwargs["api_key"] == "fixture-key"
        return DiagnosticReply(status, b'{"error":{"message":"synthetic refusal"}}')

    grant = module.VerifiedDiagnosticAuthorization(
        grant_id=str(uuid4()),
        scope=scope,
        session_incarnation="fixture-incarnation",
        workspace_root=tmp_path,
        config=CONFIG,
        capability_evidence_digest="a" * 64,
        funding_evidence_digest="b" * 64,
        credential_binding_digest="c" * 64,
        catalog_max_output=393216,
        expires_at=datetime.now(UTC) + timedelta(seconds=60),
        current=lambda: True,
        credential=credential,
    )
    gate = module.OfficialDeepSeekAutoGate(grant, sender=sender)
    binding = gate.enroll(store, run, "fixture-incarnation", CONFIG, tmp_path, current=lambda: True)
    duplicate = module.OfficialDeepSeekAutoGate(grant, sender=sender)
    with pytest.raises(DiagnosticRefused):
        duplicate.enroll(store, run, "fixture-incarnation", CONFIG, tmp_path, current=lambda: True)
    run = store.transition(
        scope,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    brain = DiagnosticDeepSeekBrain(binding, store)
    messages = [LLMMessage("user", "synthetic")]
    with pytest.raises(ProviderRequestError) as error:
        brain.generate_for_run(messages, CONFIG, [], None)
    ledger = store.run_provider_budget_status(scope, run.task_run_id)
    if status == 503:
        assert error.value.outcome_unknown and ledger["pending_attempts"] == 1
    else:
        assert not error.value.outcome_unknown
        assert ledger["conservatively_charged_amount"] == 1
        assert ledger["pending_attempts"] == 0
    with pytest.raises(DiagnosticRefused):
        brain.generate_for_run(messages, CONFIG, [], None)
    assert len(key_reads) == len(calls) == 1


@pytest.mark.parametrize("case", ["wrong_binding", "revoked_after_key", "expired_before_key"])
def test_official_gate_never_sends_after_binding_loss(tmp_path, case):
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("fixture-owner", "fixture-session")
    run = store.admit(
        scope, request_key="one", goal="fixture", mode="auto", request_fingerprint="e" * 64
    )
    live = [True]
    key_reads = []

    def credential():
        key_reads.append(True)
        if case == "revoked_after_key":
            live[0] = False
        binding = "d" * 64 if case == "wrong_binding" else "c" * 64
        return module.BoundDiagnosticCredential(scope, "deepseek", binding, "fixture-key")

    async def forbidden(*args, **kwargs):
        pytest.fail("unqualified credential reached sender")

    grant = module.VerifiedDiagnosticAuthorization(
        grant_id=str(uuid4()),
        scope=scope,
        session_incarnation="fixture-incarnation",
        workspace_root=tmp_path,
        config=CONFIG,
        capability_evidence_digest="a" * 64,
        funding_evidence_digest="b" * 64,
        credential_binding_digest="c" * 64,
        catalog_max_output=393216,
        expires_at=datetime.now(UTC) + timedelta(seconds=60),
        current=lambda: live[0],
        credential=credential,
    )
    gate = module.OfficialDeepSeekAutoGate(grant, sender=forbidden)
    binding = gate.enroll(store, run, "fixture-incarnation", CONFIG, tmp_path, current=lambda: True)
    run = store.transition(
        scope,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    brain = DiagnosticDeepSeekBrain(binding, store)
    if case == "expired_before_key":
        live[0] = False
        with pytest.raises(DiagnosticRefused):
            brain.generate_for_run([LLMMessage("user", "fixture")], CONFIG, [], None)
        assert not key_reads
        assert store.run_provider_budget_status(scope, run.task_run_id)["attempt_count"] == 0
    else:
        with pytest.raises(ProviderRequestError):
            brain.generate_for_run([LLMMessage("user", "fixture")], CONFIG, [], None)
        assert key_reads == [True]
        assert store.run_provider_budget_status(scope, run.task_run_id)["pending_attempts"] == 1


def test_escaped_bearer_refused_from_receipt():
    assert module._contains_bearer(b'{"content":"\\u0066ixture-key"}', "fixture-key")
    assert not module._contains_bearer(b'{"content":"fixture"}', "fixture-key")
