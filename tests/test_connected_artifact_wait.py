"""Authenticated WSS lost-ACK continuity; synthetic device and inert model transport."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from core.approval_policy import ApprovalContext, ApprovalRequired
from core.run_state_stop import UnifiedStop
from core.tool_gateway import AutoFileEffects, ToolGateway
from core.tool_loop import (
    AgentToolLoop,
    ModelUsageSummary,
    ToolLoopContinuation,
    _assistant_message,
)
from executor.device import DeviceExecutor
from executor.files import root_identity
from llm.local_http_brain import LocalHttpBrain
from llm.types import ToolCall, ToolSpec
from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
from server.connected_run_recovery import reconcile_connected_run
from server.connected_session_dispatch import ConnectedSessionDispatch
from shared.executor_protocol import ExecutorBinding
from shared.models import LLMMessage, ToolRequest, ToolResult
from shared.project_pin import ProjectPin
from shared.tool_capture import CaptureBinding
from tests.test_connected_provider_budget import CONFIG, SCOPE, _response, _setup
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry


@pytest.mark.parametrize(
    "scenario",
    [
        "resume",
        "early_reconcile",
        "stop",
        "pin_changed",
        "expired",
        "no_reconcile",
        "receipt_mismatch",
        "nonlast",
    ],
)
def test_artifact_wait_exact_receipt_before_next_model_call(tmp_path: Path, monkeypatch, scenario):
    store, run_id = _setup(tmp_path)
    root = tmp_path / "device-project"
    root.mkdir(mode=0o700)
    key = Ed25519PrivateKey.generate()
    binding = ExecutorBinding(SCOPE.principal_id, "project", "host", "generation", 1, "root")
    pin = ProjectPin("project", binding.digest)
    current_pin = [pin]
    calls = []

    def perform(operation, token):
        calls.append(operation.operation_id)
        output = root / ".result.jsonl"
        with output.open("x") as f:
            f.write("synthetic\n")
        return ToolResult.success(
            {
                "publication": "artifact_only",
                "profile_sha256": operation.args["profile_sha256"],
                "command": operation.args["command"],
                "input_path": operation.args["input_path"],
                "input_sha256": operation.args["expected_input_sha256"],
                "output_path": operation.args["output_path"],
                "output": "synthetic\n",
                "output_sha256": (
                    "f" * 64
                    if scenario == "receipt_mismatch"
                    else hashlib.sha256(output.read_bytes()).hexdigest()
                ),
            },
            meta={"execution_started": True, "workspace_changed_paths": [".result.jsonl"]},
        )

    processes = SimpleNamespace(
        root=root,
        principal_id=SCOPE.principal_id,
        root_inode=root_identity(root),
        artifact=SimpleNamespace(timeout_seconds=40),
        capabilities=lambda: frozenset({"executor_artifact_run"}),
        execute=perform,
    )
    device = DeviceExecutor.create(tmp_path / "device.db", key, binding, root, processes=processes)
    registration = DeviceRegistration(
        binding.machine_id,
        binding.generation,
        device.ledger_id,
        key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
    )
    router = ConnectedExecutorRouter(
        (binding,), (registration,), tmp_path / "router.db", initialize=True
    )
    ready = threading.Event()
    release = threading.Event()
    actual_execute = device.execute

    def pause_receipt(operation, connection=None):
        answer = actual_execute(operation, connection)
        if operation.name == "executor_artifact_run":
            ready.set()
            assert release.wait(5)
        return answer

    device.execute = pause_receipt
    wire = []
    monkeypatch.setattr(
        "llm.local_http_brain.requests.post", lambda *a, **kw: wire.append(kw) or _response()
    )

    async def connected(url):
        task = asyncio.create_task(device.connect_once(url, allow_insecure_loopback=True))
        for _ in range(100):
            if router.available(binding):
                return task
            await asyncio.sleep(0.01)
        raise AssertionError("authentication failed")

    async def exercise():
        app = web.Application()
        router.register_routes(app)
        async with TestServer(app) as server:
            url = str(server.make_url("/executor/v1/connect"))
            device_task = await connected(url)
            adapter = ConnectedSessionDispatch(
                principal_id=SCOPE.principal_id,
                session_id=SCOPE.session_id,
                pin=pin,
                router=router,
                loop=asyncio.get_running_loop(),
                current_pin=lambda: current_pin[0],
            )
            registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "calls.jsonl"))
            registry.register(
                "executor_artifact_run", lambda _: pytest.fail("local fallback"), capability="write"
            )
            effects = AutoFileEffects(3)
            gateway = ToolGateway(
                registry,
                approval_context=ApprovalContext(False, SCOPE.session_id, set()),
                stop_fence=UnifiedStop(store),
                stop_principal_id=SCOPE.principal_id,
                stop_run_id=run_id,
                connected_dispatch=adapter,
                auto_file_effects=effects,
            )
            args = {
                "profile_sha256": "a" * 64,
                "command": ["python", "tools/record.py"],
                "input_path": "report.json",
                "output_path": ".result.jsonl",
                "expected_input_sha256": "b" * 64,
                "expected_output_sha256": None,
            }
            call = ToolCall(id="original-model-call", name="executor_artifact_run", arguments=args)
            with pytest.raises(ApprovalRequired) as approval:
                gateway.call(ToolRequest(call.name, args))
            capture = CaptureBinding(store, store.get(SCOPE, run_id))
            deadline = time.monotonic() + (1.2 if scenario in {"expired", "no_reconcile"} else 10)
            tools = [
                ToolSpec(
                    name=call.name, description="synthetic", parameters_schema={"type": "object"}
                )
            ]
            batch = (
                [
                    call,
                    ToolCall(
                        id="unexecuted", name="workspace_read", arguments={"path": "report.json"}
                    ),
                ]
                if scenario == "nonlast"
                else [call]
            )
            history = [
                LLMMessage(role="user", content="synthetic"),
                _assistant_message(text="", tool_calls=batch, reasoning=None, responses_items=()),
            ]
            continuation = ToolLoopContinuation(
                history,
                [],
                batch,
                approval.value.request,
                "",
                1,
                3,
                tools,
                CONFIG,
                max_tool_calls=3,
                expires_at_monotonic=deadline,
                model_usage=ModelUsageSummary(),
                max_model_tokens=4096,
                capture_binding=capture,
            )
            loop = AgentToolLoop(
                max_iterations=3,
                max_tool_calls=3,
                max_model_tokens=4096,
                expires_at_monotonic=deadline,
            )
            running = asyncio.create_task(
                asyncio.to_thread(
                    loop.run,
                    brain=LocalHttpBrain(CONFIG),
                    gateway=gateway,
                    messages=history,
                    tools=tools,
                    config=CONFIG,
                    continuation=continuation,
                    capture_binding=capture,
                )
            )
            try:
                assert await asyncio.to_thread(ready.wait, 5)
                early = None
                if scenario == "early_reconcile":
                    hub = SimpleNamespace(connected_project_pin_now=lambda *a: current_pin[0])
                    early = await reconcile_connected_run(
                        store,
                        hub,
                        router,
                        principal_id=SCOPE.principal_id,
                        session_id=SCOPE.session_id,
                        run_id=run_id,
                    )
                    assert early["live_waiter_signalled"] is True
                    assert not wire and not running.done()
                await router._links[binding.digest].ws.close()
                release.set()
                await asyncio.wait_for(device_task, 5)
                permit = store.pending_tool_dispatch(SCOPE.principal_id, run_id)
                assert permit == (None if early else calls[0])
                if early:
                    permit = early["operation_id"]
                device_task = await connected(url)
                # No automatic continuation without explicit reconcile.
                await asyncio.sleep(0.1)
                if early is None:
                    assert not wire
                if scenario == "stop":
                    store.request_run_stop(SCOPE.principal_id, run_id)
                elif scenario == "pin_changed":
                    current_pin[0] = None
                elif scenario in {"expired", "no_reconcile"}:
                    await asyncio.sleep(1.3)
                hub = SimpleNamespace(connected_project_pin_now=lambda *a: current_pin[0])
                receipt = early or (
                    {}
                    if scenario == "no_reconcile"
                    else await reconcile_connected_run(
                        store,
                        hub,
                        router,
                        principal_id=SCOPE.principal_id,
                        session_id=SCOPE.session_id,
                        run_id=run_id,
                    )
                )
                result = await asyncio.wait_for(running, 10)
                if scenario in {"resume", "early_reconcile"}:
                    assert receipt["status"] == "receipt_observed"
                    assert receipt["live_waiter_signalled"] is True
                    assert result.error is None, result
                    assert len(wire) == 1
                    messages = result.messages
                    matching = [
                        m for m in messages if m.role == "tool" and m.tool_call_id == call.id
                    ]
                    assert len(matching) == 1 and "synthetic" in matching[0].content
                    assert effects.count == 1
                    assert store.pending_tool_dispatch(SCOPE.principal_id, run_id) is None
                    evidence = store.run_dispatch_evidence(SCOPE, run_id)
                    assert len(evidence) == 1
                    assert (
                        evidence[0]["dispatch_id"] == permit and evidence[0]["status"] == "observed"
                    )
                    assert evidence[0]["result_digest"] == receipt["receipt_sha256"]
                    replay = await reconcile_connected_run(
                        store,
                        hub,
                        router,
                        principal_id=SCOPE.principal_id,
                        session_id=SCOPE.session_id,
                        run_id=run_id,
                    )
                    assert replay["status"] == "no_pending_dispatch"
                else:
                    assert not wire
                    assert result.error is not None
                    if scenario == "no_reconcile":
                        assert store.pending_tool_dispatch(SCOPE.principal_id, run_id) == permit
                    if scenario in {"expired", "nonlast"}:
                        assert receipt.get("live_waiter_signalled") is False
                assert not router._receipt_waiters
                assert len(calls) == 1 and (root / ".result.jsonl").read_text() == "synthetic\n"
            finally:
                release.set()
                device_task.cancel()
                await asyncio.gather(device_task, return_exceptions=True)

    asyncio.run(exercise())
