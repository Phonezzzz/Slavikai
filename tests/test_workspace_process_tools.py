"""E04-T05 slice 2: model tools over the durable registry and Run binding."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from config.http_server_config import HttpAuthConfig
from core.agent import Agent
from core.run_state_stop import (
    RUN_STOP_FENCE_ACTIVE,
    StopTargetState,
    UnifiedStop,
)
from core.task_run_storage import TaskRunStore
from core.tool_gateway import ToolGateway
from core.workspace_process_registry import (
    ProcessIdentity,
    ProcessKillResult,
    ProcessLogTail,
    ProcessProbe,
    ProcessRegistryError,
    ProcessSpawned,
    ProcessSpawnRequest,
    WorkspaceProcessRegistry,
)
from core.workspace_process_service import (
    WORKSPACE_PROCESS_STOP_TARGET_PREFIX,
    ProcessReferenceStoreUnsupported,
    ProcessRunBindingError,
    WorkspaceProcessService,
    stop_workspace_processes,
    workspace_process_stop_target,
)
from host_bridge.daemon import BridgeConfigError
from llm.brain_base import Brain
from llm.types import LLMResult, ModelConfig
from server.agent_provider import AgentScope
from server.bridge_client import BridgeCallResult
from server.http import app as http_app
from server.http.common.run_stop import (
    REASON_SETTLED,
    REASON_UNCONFIRMED,
    RunStopCaller,
)
from server.ui_session_storage import InMemoryUISessionStorage
from shared.models import LLMMessage, ToolRequest, ToolResult
from shared.task_run import RunProcessRef, RunScope, RunState, TransitionAuthority
from shared.tool_capture import CaptureBinding, ToolCaptureContext
from shared.workspace_binding import WorkspaceBinding
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry
from tools.workspace_process_tools import (
    MAX_LOG_BYTES,
    MAX_RESPONSE_BYTES,
    WorkspaceProcessKillTool,
    WorkspaceProcessLogTool,
    WorkspaceProcessPollTool,
    failure_from_registry,
)
from tools.workspace_tools import RunCodeTool, workspace_root_context

SCOPE = RunScope("alice", "session-1")
OTHER_SCOPE = RunScope("bob", "session-2")


@dataclass
class _FakeProcess:
    identity: Any
    state: str = "running"
    exit_code: int | None = None
    signal: int | None = None
    stdout: bytes = b""
    stderr: bytes = b""
    stdout_retained: int = 0
    stderr_retained: int = 0
    final: bool = False


class FakeProcessBackend:
    name = "fake-workspace"

    def __init__(self) -> None:
        self.available = True
        self.processes: dict[str, _FakeProcess] = {}
        self.spawn_calls: list[ProcessSpawnRequest] = []
        self.kill_calls: list[str] = []
        self.kill_error: Exception | None = None
        self.kill_errors: dict[str, Exception] = {}
        self._next_pid = 100

    def is_available(self) -> bool:
        return self.available

    def spawn(self, request: ProcessSpawnRequest) -> ProcessSpawned:
        self.spawn_calls.append(request)
        self._next_pid += 1
        identity = ProcessIdentity(
            pid=self._next_pid,
            start_ticks=1000 + self._next_pid,
            cgroup=f"/user.slice/workspaces/{request.process_id}",
        )
        self.processes[request.process_id] = _FakeProcess(identity)
        return ProcessSpawned(identity=identity)

    def probe(self, record: Any) -> ProcessProbe:
        process = self.processes.get(record.process_id)
        if process is None:
            return ProcessProbe(state="lost", reason_code="process_missing")
        return ProcessProbe(
            state=process.state,  # type: ignore[arg-type]
            identity=process.identity if process.state == "running" else None,
            exit_code=process.exit_code,
            signal=process.signal,
        )

    def kill(self, record: Any) -> ProcessKillResult:
        self.kill_calls.append(record.process_id)
        if record.process_id in self.kill_errors:
            raise self.kill_errors[record.process_id]
        if self.kill_error is not None:
            raise self.kill_error
        process = self.processes.get(record.process_id)
        if process is None:
            return ProcessKillResult(state="lost", reason_code="process_missing")
        if process.identity != record.identity:
            return ProcessKillResult(state="lost", reason_code="process_identity_mismatch")
        process.state = "killed"
        process.signal = 15
        process.final = True
        return ProcessKillResult(state="killed", signal=15)

    def log_tail(self, record: Any, stream: str) -> ProcessLogTail:
        process = self.processes.get(record.process_id)
        if process is None:
            return ProcessLogTail(0, 0, b"", True)
        raw = process.stdout if stream == "stdout" else process.stderr
        retained = process.stdout_retained if stream == "stdout" else process.stderr_retained
        return ProcessLogTail(
            retained_from=retained,
            total_bytes=len(raw),
            tail=raw[retained:],
            final=process.final or process.state != "running",
        )


def _binding(scope: RunScope = SCOPE) -> WorkspaceBinding:
    return WorkspaceBinding("workspace-1", scope.principal_id, scope.session_id, "rev-1", "env-1")


def _store(path: Path) -> TaskRunStore:
    return TaskRunStore(path / "runs.db")


def _running_run(store: TaskRunStore, *, key: str = "req-1", scope: RunScope = SCOPE):
    fingerprint = ("a" if key == "req-1" else "b") * 64
    admitted = store.admit(
        scope,
        request_key=key,
        goal="run detached script",
        mode="auto",
        request_fingerprint=fingerprint,
    )
    return store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )


def _setup(
    tmp_path: Path,
    *,
    backend: FakeProcessBackend | None = None,
):
    actual = backend or FakeProcessBackend()
    store = _store(tmp_path)
    run = _running_run(store)
    registry = WorkspaceProcessRegistry(tmp_path / "processes.sqlite3", backend=actual)
    service = WorkspaceProcessService(registry)
    ws = tmp_path / "ws"
    (ws / "scripts").mkdir(parents=True, exist_ok=True)
    (ws / "scripts" / "run.py").write_text("print('ok')\n", encoding="utf-8")
    return store, run, registry, service, actual, ws


def _capture(store: TaskRunStore, run: Any) -> ToolCaptureContext:
    return ToolCaptureContext(CaptureBinding(store, run), "call-1")


def _launch(
    store: TaskRunStore,
    run: Any,
    service: WorkspaceProcessService,
    ws: Path,
    *,
    binding: WorkspaceBinding | None = None,
) -> ToolResult:
    request = ToolRequest(
        "workspace_run",
        {"path": "scripts/run.py", "detached": True},
        workspace_binding=binding or _binding(run.scope),
        capture=_capture(store, run),
    )
    with workspace_root_context(ws):
        return RunCodeTool(process_service=service).handle(request)


def _response_size(result: ToolResult) -> int:
    payload = {
        "ok": result.ok,
        "data": result.data,
        "error": result.error,
        "meta": result.meta,
    }
    return len(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def test_detached_run_returns_process_id_and_records_run_reference(tmp_path: Path) -> None:
    store, run, registry, service, backend, ws = _setup(tmp_path)
    result = _launch(store, run, service, ws)
    assert result.ok, result
    process_id = result.data["process_id"]
    assert isinstance(process_id, str) and len(process_id) == 32
    assert result.data["state"] == "running"
    assert result.meta["execution_started"] is True
    # No raw PID, container identity or argv fingerprint leaks to the model.
    serialized = json.dumps(result.data, ensure_ascii=False)
    for forbidden in ("pid", "container_id", "cgroup", "start_ticks", "argv_sha256"):
        assert forbidden not in serialized
    assert backend.spawn_calls[0].argv == ("python3", "scripts/run.py")
    record = registry.list_for_run(WorkspaceProcessService.caller_for_run(run), refresh=False)[0]
    assert record.process_id == process_id
    assert record.run_id == run.task_run_id
    assert record.principal_id == run.scope.principal_id

    refs = store.run_state(SCOPE, run.task_run_id).processes
    assert refs == (
        RunProcessRef(
            process_id=process_id,
            owner="workspace_process_registry",
            started_at=record.started_at,
        ),
    )
    # Repeating the same reference is idempotent and appends no new version.
    version = store.record_process_reference(SCOPE, run.task_run_id, refs[0])
    assert version == 1
    assert store.run_state(SCOPE, run.task_run_id).processes == refs
    assert len(store.run_state(SCOPE, run.task_run_id).processes) == 1


def test_poll_and_log_offsets_truncation_and_trusted_context(tmp_path: Path) -> None:
    store, run, _registry, service, backend, ws = _setup(tmp_path)
    process_id = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(process_id, str)
    process = backend.processes[process_id]
    process.stdout = b"abcdefghij"
    process.stderr = b"err"
    capture = _capture(store, run)
    poll = WorkspaceProcessPollTool(service)
    log = WorkspaceProcessLogTool(service)

    first = poll.handle(
        ToolRequest(
            "workspace_poll",
            {"process_id": process_id, "max_bytes": 4},
            capture=capture,
        )
    )
    assert first.ok
    assert first.data["stdout"]["data"] == "abcd"
    assert (first.data["stdout"]["offset"], first.data["stdout"]["next_offset"]) == (0, 4)
    assert first.data["stdout"]["bytes"] == 4
    assert first.data["stdout"]["truncated"] is False
    assert first.data["stderr"]["data"] == "err"
    assert first.data["stderr"]["next_offset"] == 3
    assert first.data["limits"]["max_log_bytes"] == MAX_LOG_BYTES

    second = poll.handle(
        ToolRequest(
            "workspace_poll",
            {
                "process_id": process_id,
                "stdout_offset": first.data["stdout"]["next_offset"],
                "stderr_offset": 3,
                "max_bytes": 4,
            },
            capture=capture,
        )
    )
    assert second.ok
    assert second.data["stdout"]["data"] == "efgh"
    assert second.data["stdout"]["next_offset"] == 8
    assert second.data["stderr"]["data"] == ""
    assert second.data["stderr"]["next_offset"] == 3

    out_of_range = poll.handle(
        ToolRequest(
            "workspace_poll",
            {"process_id": process_id, "stdout_offset": 11},
            capture=capture,
        )
    )
    assert not out_of_range.ok
    assert out_of_range.meta["reason_code"] == "offset_out_of_range"

    process.stdout_retained = 4
    rotated = poll.handle(
        ToolRequest(
            "workspace_poll",
            {"process_id": process_id, "max_bytes": 4},
            capture=capture,
        )
    )
    assert rotated.ok
    assert rotated.data["stdout"]["truncated"] is True
    assert rotated.data["stdout"]["retained_from"] == 4
    assert rotated.data["stdout"]["offset"] == 4
    assert rotated.data["stdout"]["data"] == "efgh"

    process.stdout_retained = 0
    logged = log.handle(
        ToolRequest(
            "workspace_log",
            {"process_id": process_id, "stream": "stdout", "offset": 2, "max_bytes": 3},
            capture=capture,
        )
    )
    assert logged.ok
    assert logged.data["data"] == "cde"
    assert (logged.data["offset"], logged.data["next_offset"]) == (2, 5)
    assert logged.data["total_bytes"] == 10
    bad_stream = log.handle(
        ToolRequest(
            "workspace_log",
            {"process_id": process_id, "stream": "combined"},
            capture=capture,
        )
    )
    assert bad_stream.meta["reason_code"] == "invalid_stream"

    missing_context = poll.handle(ToolRequest("workspace_poll", {"process_id": process_id}))
    assert not missing_context.ok
    assert missing_context.meta["reason_code"] == "trusted_run_context_required"


def test_log_and_poll_responses_stay_within_frame_budget(tmp_path: Path) -> None:
    store, run, _registry, service, backend, ws = _setup(tmp_path)
    process_id = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(process_id, str)
    # Control bytes are the worst case for JSON escaping (6 bytes per byte).
    backend.processes[process_id].stdout = b"\x00" * 20_000
    backend.processes[process_id].stderr = b"\x01" * 20_000
    capture = _capture(store, run)
    poll = WorkspaceProcessPollTool(service).handle(
        ToolRequest(
            "workspace_poll",
            {"process_id": process_id, "max_bytes": 100_000},
            capture=capture,
        )
    )
    assert poll.ok
    assert poll.meta["max_bytes"] == MAX_LOG_BYTES
    assert poll.data["stdout"]["bytes"] == MAX_LOG_BYTES
    assert poll.data["stderr"]["bytes"] == MAX_LOG_BYTES
    assert _response_size(poll) <= MAX_RESPONSE_BYTES
    logged = WorkspaceProcessLogTool(service).handle(
        ToolRequest(
            "workspace_log",
            {"process_id": process_id, "stream": "stderr", "max_bytes": 100_000},
            capture=capture,
        )
    )
    assert logged.ok
    assert logged.data["bytes"] == MAX_LOG_BYTES
    assert _response_size(logged) <= MAX_RESPONSE_BYTES


def test_kill_is_idempotent_and_foreign_process_is_not_found(tmp_path: Path) -> None:
    backend = FakeProcessBackend()
    store, run_a, registry, service, _backend, ws = _setup(tmp_path, backend=backend)
    run_b = _running_run(store, key="req-2", scope=OTHER_SCOPE)
    pid_a = _launch(store, run_a, service, ws).data["process_id"]
    pid_b = _launch(store, run_b, service, ws).data["process_id"]
    assert isinstance(pid_a, str) and isinstance(pid_b, str)
    kill = WorkspaceProcessKillTool(service)
    poll = WorkspaceProcessPollTool(service)

    killed = kill.handle(
        ToolRequest("workspace_kill", {"process_id": pid_a}, capture=_capture(store, run_a))
    )
    assert killed.ok
    assert killed.data["state"] == "killed"
    assert killed.data["kill_confirmed"] is True
    repeat = kill.handle(
        ToolRequest("workspace_kill", {"process_id": pid_a}, capture=_capture(store, run_a))
    )
    assert repeat.ok
    assert repeat.data == killed.data
    assert backend.kill_calls == [pid_a]

    for tool, handler in (
        ("workspace_kill", kill),
        ("workspace_poll", poll),
        (
            "workspace_log",
            WorkspaceProcessLogTool(service),
        ),
    ):
        args = {"process_id": pid_a}
        if tool == "workspace_log":
            args["stream"] = "stdout"
        result = handler.handle(ToolRequest(tool, args, capture=_capture(store, run_b)))
        assert not result.ok
        assert result.meta["reason_code"] == "process_not_found"
    # Tool arguments cannot override the trusted caller pair.
    forged = kill.handle(
        ToolRequest(
            "workspace_kill",
            {
                "process_id": pid_b,
                "principal_id": SCOPE.principal_id,
                "run_id": run_b.task_run_id,
            },
            capture=_capture(store, run_a),
        )
    )
    assert not forged.ok
    assert forged.meta["reason_code"] == "process_not_found"
    assert (
        registry.list_for_run(WorkspaceProcessService.caller_for_run(run_b), refresh=False)[
            0
        ].process_id
        == pid_b
    )
    assert (
        registry.list_for_run(WorkspaceProcessService.caller_for_run(run_a), refresh=False)[0].state
        == "killed"
    )
    assert backend.processes[pid_b].state == "running"


def test_stop_run_kills_own_processes_and_does_not_touch_foreign(tmp_path: Path) -> None:
    backend = FakeProcessBackend()
    store, run_a, registry, service, _backend, ws = _setup(tmp_path, backend=backend)
    run_b = _running_run(store, key="req-2", scope=OTHER_SCOPE)
    pid_a = _launch(store, run_a, service, ws).data["process_id"]
    pid_b = _launch(store, run_b, service, ws).data["process_id"]
    assert isinstance(pid_a, str) and isinstance(pid_b, str)
    stop = UnifiedStop(store)

    result = stop_workspace_processes(stop, registry, SCOPE.principal_id, run_a.task_run_id)
    assert result.requested is True
    assert result.stopped is True
    assert result.unconfirmed is False
    target = workspace_process_stop_target(pid_a)
    assert result.expected_targets == (target,)
    assert [record.target for record in result.targets] == [target]
    assert result.targets[0].state is StopTargetState.CONFIRMED
    assert result.targets[0].evidence.startswith("workspace_process_registry:killed")
    assert backend.kill_calls == [pid_a]
    assert backend.processes[pid_a].state == "killed"
    assert backend.processes[pid_b].state == "running"
    assert target.startswith(WORKSPACE_PROCESS_STOP_TARGET_PREFIX)
    # Durable STOP records stay in the common store and survive restart.
    restarted = TaskRunStore(store.path)
    records = restarted.run_stop_records(SCOPE.principal_id, run_a.task_run_id)
    assert [(record.target, record.state) for record in records] == [
        (target, StopTargetState.CONFIRMED)
    ]
    assert restarted.run_stop_records(OTHER_SCOPE.principal_id, run_b.task_run_id) == ()


def test_stop_with_unavailable_backend_stays_unconfirmed(tmp_path: Path) -> None:
    store, run, registry, service, backend, ws = _setup(tmp_path)
    process_id = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(process_id, str)
    backend.available = False
    stop = UnifiedStop(store)
    result = stop_workspace_processes(stop, registry, SCOPE.principal_id, run.task_run_id)
    assert result.requested is True
    assert result.stopped is False
    assert result.unconfirmed is True
    assert result.targets[0].state is StopTargetState.UNCONFIRMED
    assert "process_unavailable" in result.targets[0].evidence
    assert backend.processes[process_id].state == "running"
    assert backend.kill_calls == []

    # After the backend returns, a repeat STOP confirms and the record upgrades.
    backend.available = True
    repeated = stop_workspace_processes(stop, registry, SCOPE.principal_id, run.task_run_id)
    assert repeated.stopped is True
    assert repeated.targets[0].state is StopTargetState.CONFIRMED
    assert backend.processes[process_id].state == "killed"


def test_stop_kill_unconfirmed_is_not_recorded_as_confirmed(tmp_path: Path) -> None:
    backend = FakeProcessBackend()
    store, run, registry, service, _backend, ws = _setup(tmp_path, backend=backend)
    process_id = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(process_id, str)
    backend.kill_error = RuntimeError("engine answer lost")
    stop = UnifiedStop(store)
    result = stop_workspace_processes(stop, registry, SCOPE.principal_id, run.task_run_id)
    assert result.stopped is False
    assert result.unconfirmed is True
    assert result.targets[0].state is StopTargetState.UNCONFIRMED
    assert "process_kill_unconfirmed" in result.targets[0].evidence
    assert backend.processes[process_id].state == "running"


def test_restart_preserves_run_binding_and_process_controls(tmp_path: Path) -> None:
    store, run, registry, service, backend, ws = _setup(tmp_path)
    process_id = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(process_id, str)
    backend.processes[process_id].stdout = b"after-restart"
    del registry, service

    restarted_store = TaskRunStore(store.path)
    restarted_registry = WorkspaceProcessRegistry(tmp_path / "processes.sqlite3", backend=backend)
    restarted_service = WorkspaceProcessService(restarted_registry)
    restarted_run = restarted_store.get(SCOPE, run.task_run_id)
    refs = restarted_store.run_state(SCOPE, run.task_run_id).processes
    assert [ref.process_id for ref in refs] == [process_id]
    assert [ref.owner for ref in refs] == ["workspace_process_registry"]
    polled = WorkspaceProcessPollTool(restarted_service).handle(
        ToolRequest(
            "workspace_poll",
            {"process_id": process_id},
            capture=_capture(restarted_store, restarted_run),
        )
    )
    assert polled.ok
    assert polled.data["stdout"]["data"] == "after-restart"
    killed = WorkspaceProcessKillTool(restarted_service).handle(
        ToolRequest(
            "workspace_kill",
            {"process_id": process_id},
            capture=_capture(restarted_store, restarted_run),
        )
    )
    assert killed.ok
    assert killed.data["state"] == "killed"


def test_process_tools_go_through_gateway_and_stop_fence(tmp_path: Path) -> None:
    store, run, _registry, service, backend, ws = _setup(tmp_path)
    process_id = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(process_id, str)
    tool_registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "calls.jsonl"))
    tool_registry.register(
        "workspace_poll",
        WorkspaceProcessPollTool(service),
        capability="read",
    )
    stop = UnifiedStop(store)
    gateway = ToolGateway(
        registry=tool_registry,
        stop_fence=stop,
        stop_principal_id=SCOPE.principal_id,
        stop_run_id=run.task_run_id,
    )
    capture = _capture(store, run)
    request = ToolRequest("workspace_poll", {"process_id": process_id}, capture=capture)
    assert gateway.call(request).ok
    stop.stop(SCOPE.principal_id, run.task_run_id, expected_targets=())
    refused = gateway.call(request)
    assert not refused.ok
    assert refused.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    # The gateway refused before the handler: the process was not refreshed/killed.
    assert backend.processes[process_id].state == "running"


class _SimpleBrain(Brain):
    def generate(self, messages: list[LLMMessage], config: ModelConfig | None = None) -> LLMResult:
        return LLMResult(text="ok")


def test_agent_publishes_process_tools_only_with_registry(tmp_path: Path) -> None:
    common = {
        "brain": _SimpleBrain(),
        "memory_companion_db_path": str(tmp_path / "mc.db"),
        "memory_inbox_db_path": str(tmp_path / "inbox.db"),
        "memory_db_path": str(tmp_path / "memory.db"),
        "vectors_db_path": str(tmp_path / "vectors.db"),
        "canonical_atoms_db_path": str(tmp_path / "atoms.db"),
    }
    without = Agent(**common)  # type: ignore[arg-type]
    hidden = {spec.name for spec in without.tool_registry.list_tool_specs()}
    assert not {"workspace_poll", "workspace_log", "workspace_kill"} & hidden
    backend = FakeProcessBackend()
    registry = WorkspaceProcessRegistry(tmp_path / "processes.sqlite3", backend=backend)
    with_registry = Agent(process_registry=registry, **common)  # type: ignore[arg-type]
    published = {spec.name for spec in with_registry.tool_registry.list_tool_specs()}
    assert {"workspace_poll", "workspace_log", "workspace_kill"} <= published
    backend.available = False
    degraded = {spec.name for spec in with_registry.tool_registry.list_tool_specs()}
    assert not {"workspace_poll", "workspace_log", "workspace_kill"} & degraded
    backend.available = True
    safe = Agent(
        process_registry=registry,
        enable_tools={"safe_mode": True},
        **common,  # type: ignore[arg-type]
    )
    assert {"workspace_poll", "workspace_log", "workspace_kill"} <= {
        spec.name for spec in with_registry.tool_registry.list_tool_specs()
    }
    (tmp_path / "safe").mkdir(mode=0o700, exist_ok=True)
    store, run, _registry, _service, _backend, ws = _setup(tmp_path / "safe")
    process_id = _launch(store, run, _service, ws).data["process_id"]
    assert isinstance(process_id, str)
    capture = _capture(store, run)
    for tool_name, args in (
        ("workspace_run", {"path": "scripts/run.py", "detached": True}),
        ("workspace_poll", {"process_id": process_id}),
        ("workspace_log", {"process_id": process_id, "stream": "stdout"}),
        ("workspace_kill", {"process_id": process_id}),
    ):
        refused = safe.tool_registry.call(ToolRequest(tool_name, args, capture=capture))
        assert not refused.ok
        assert refused.error == "Safe mode: инструмент отключён"


class _FailingRefStore:
    """Run store whose process reference write fails; other methods unused."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    def record_process_reference(self, scope: object, task_run_id: str, ref: object) -> int:
        del scope, task_run_id, ref
        self.calls += 1
        raise self.error


def test_record_failure_after_launch_is_unknown_and_keeps_process_id(tmp_path: Path) -> None:
    store, run, registry, service, backend, ws = _setup(tmp_path)
    failing = _FailingRefStore(RuntimeError("run state write failed"))
    with pytest.raises(ProcessRunBindingError) as excinfo:
        service.launch_script(
            run=run,
            store=failing,
            binding=_binding(run.scope),
            relative_path="scripts/run.py",
        )
    exc = excinfo.value
    assert failing.calls == 1
    process_id = exc.process_id
    assert isinstance(process_id, str) and len(process_id) == 32
    assert backend.spawn_calls, "process was launched before the reference write"
    assert backend.kill_calls == [process_id]
    assert backend.processes[process_id].state == "killed"
    # No false "not started": the outcome is unknown and the id is kept.
    result = failure_from_registry(exc)
    assert not result.ok
    assert result.meta["reason_code"] == "process_run_binding_failed"
    assert result.data["process_id"] == process_id
    assert "execution_started" not in result.meta
    assert store.run_state(SCOPE, run.task_run_id).processes == ()


def test_record_failure_keeps_process_id_when_best_effort_kill_fails(tmp_path: Path) -> None:
    _store_obj, run, registry, service, backend, _ws = _setup(tmp_path)
    backend.kill_error = RuntimeError("engine answer lost")
    failing = _FailingRefStore(RuntimeError("run state write failed"))
    with pytest.raises(ProcessRunBindingError) as excinfo:
        service.launch_script(
            run=run,
            store=failing,
            binding=_binding(run.scope),
            relative_path="scripts/run.py",
        )
    exc = excinfo.value
    process_id = exc.process_id
    assert isinstance(process_id, str) and len(process_id) == 32
    assert backend.kill_calls == [process_id]
    assert backend.processes[process_id].state == "running"
    result = failure_from_registry(exc)
    assert result.meta["reason_code"] == "process_run_binding_failed"
    assert result.data["process_id"] == process_id
    assert "execution_started" not in result.meta
    caller = WorkspaceProcessService.caller_for_run(run)
    assert [record.process_id for record in registry.list_for_run(caller, refresh=False)] == [
        process_id
    ]


def test_unsupported_ref_store_refuses_before_launch(tmp_path: Path) -> None:
    _store_obj, run, registry, service, backend, _ws = _setup(tmp_path)
    with pytest.raises(ProcessReferenceStoreUnsupported) as excinfo:
        service.launch_script(
            run=run,
            store=object(),
            binding=_binding(run.scope),
            relative_path="scripts/run.py",
        )
    assert backend.spawn_calls == []
    result = failure_from_registry(excinfo.value)
    assert result.meta["reason_code"] == "process_reference_store_unsupported"
    assert result.meta["execution_started"] is False
    assert registry.list_for_run(WorkspaceProcessService.caller_for_run(run), refresh=False) == ()


def test_stop_partial_kill_reports_confirmed_and_unconfirmed(tmp_path: Path) -> None:
    backend = FakeProcessBackend()
    store, run, registry, service, _backend, ws = _setup(tmp_path, backend=backend)
    pid_a = _launch(store, run, service, ws).data["process_id"]
    pid_b = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(pid_a, str) and isinstance(pid_b, str)
    backend.kill_errors[pid_b] = RuntimeError("engine answer lost")
    stop = UnifiedStop(store)
    result = stop_workspace_processes(stop, registry, SCOPE.principal_id, run.task_run_id)
    assert result.stopped is False
    assert result.unconfirmed is True
    by_target = {record.target: record for record in result.targets}
    target_a = workspace_process_stop_target(pid_a)
    target_b = workspace_process_stop_target(pid_b)
    assert by_target[target_a].state is StopTargetState.CONFIRMED
    assert by_target[target_b].state is StopTargetState.UNCONFIRMED
    assert "process_kill_unconfirmed" in by_target[target_b].evidence
    assert backend.processes[pid_a].state == "killed"
    assert backend.processes[pid_b].state == "running"
    assert set(result.expected_targets) == {target_a, target_b}


def test_stop_catches_process_added_after_first_census(tmp_path: Path, monkeypatch: Any) -> None:
    backend = FakeProcessBackend()
    store, run, registry, service, _backend, ws = _setup(tmp_path, backend=backend)
    pid_a = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(pid_a, str)
    original = registry.list_for_run
    calls: dict[str, int] = {"n": 0}

    def racing_list(caller: Any, *, refresh: bool = True):
        calls["n"] += 1
        records = original(caller, refresh=refresh)
        if calls["n"] == 1:
            # Simulate the first snapshot before a late process was inserted.
            return tuple(record for record in records if record.process_id == pid_a)
        return records

    monkeypatch.setattr(registry, "list_for_run", racing_list)
    pid_b = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(pid_b, str)
    backend.kill_errors[pid_b] = RuntimeError("late process kill lost")
    stop = UnifiedStop(store)
    result = stop_workspace_processes(stop, registry, SCOPE.principal_id, run.task_run_id)
    assert calls["n"] == 2
    assert result.stopped is False
    assert result.unconfirmed is True
    by_target = {record.target: record for record in result.targets}
    assert by_target[workspace_process_stop_target(pid_a)].state is StopTargetState.CONFIRMED
    late = by_target[workspace_process_stop_target(pid_b)]
    assert late.state is StopTargetState.UNCONFIRMED
    assert "process_kill_unconfirmed" in late.evidence
    assert backend.processes[pid_b].state == "running"


def test_stop_enumeration_failure_still_writes_durable_fence(
    tmp_path: Path, monkeypatch: Any
) -> None:
    store, run, registry, service, backend, ws = _setup(tmp_path)
    pid = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(pid, str)

    def broken_list(caller: Any, *, refresh: bool = True):
        del caller, refresh
        raise ProcessRegistryError("registry unreadable")

    monkeypatch.setattr(registry, "list_for_run", broken_list)
    stop = UnifiedStop(store)
    result = stop_workspace_processes(stop, registry, SCOPE.principal_id, run.task_run_id)
    assert result.requested is True
    assert result.stopped is False
    assert result.unconfirmed is True
    assert stop.dispatch_denied(SCOPE.principal_id, run.task_run_id) is True
    assert store.run_stop_requested(SCOPE.principal_id, run.task_run_id) is True
    assert backend.kill_calls == []
    assert backend.processes[pid].state == "running"


class _CaptureAgentFactory:
    """Captures Agent constructor kwargs from the server composition root."""

    def __init__(self) -> None:
        self.kwargs: dict[str, Any] | None = None

    def __call__(self, **kwargs: Any) -> object:
        self.kwargs = kwargs
        return object()


def _app_factory_stub(monkeypatch: Any) -> _CaptureAgentFactory:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)
    factory = _CaptureAgentFactory()

    class _ModuleStub:
        Agent = factory

    monkeypatch.setattr(http_app.importlib, "import_module", lambda _name: _ModuleStub)
    monkeypatch.setattr(
        http_app.api,
        "_load_embeddings_settings",
        lambda: type(
            "Embeddings",
            (),
            {
                "provider": "local",
                "local_model": "all-MiniLM-L6-v2",
                "openai_model": "text-embedding-3-small",
            },
        )(),
    )
    return factory


def test_app_factory_creates_one_registry_and_passes_it_to_agent(
    tmp_path: Path, monkeypatch: Any
) -> None:
    factory = _app_factory_stub(monkeypatch)
    store = TaskRunStore(tmp_path / "runs.db")
    backend = FakeProcessBackend()
    app = http_app.create_app(
        task_run_store=store,
        process_backend=backend,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )
    registry = app["workspace_process_registry"]
    assert isinstance(registry, WorkspaceProcessRegistry)
    assert registry is not None
    assert registry.backend is backend
    assert registry.path == tmp_path / "processes" / "registry.sqlite3"
    asyncio.run(
        app["agent_provider"].get_for_current_task(
            AgentScope(principal_id="local_unauth", session_id="s1"),
            ModelConfig(provider="local", model="test-model", api_key="test-key"),
        )
    )
    assert factory.kwargs is not None
    assert factory.kwargs["process_registry"] is registry
    assert factory.kwargs["run_stop_store"] is store
    caller = app["run_stop_caller"]
    assert isinstance(caller, RunStopCaller)
    assert caller.workspace_stop_configured is True
    # Explicit registry and backend together are refused: no second owner.
    with pytest.raises(ValueError, match="not both"):
        http_app.create_app(
            task_run_store=store,
            process_registry=registry,
            process_backend=backend,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
        )


def test_app_default_registry_is_present_but_backend_honestly_unavailable(
    tmp_path: Path, monkeypatch: Any
) -> None:
    class _StubAgent:
        pass

    app = http_app.create_app(
        agent=_StubAgent(),  # type: ignore[arg-type]
        task_run_store=TaskRunStore(tmp_path / "runs.db"),
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )
    registry = app["workspace_process_registry"]
    assert isinstance(registry, WorkspaceProcessRegistry)
    assert registry.backend.name == "unavailable"
    assert registry.is_available() is False
    store, run, _registry, _service, _backend, _ws = _setup(tmp_path / "launch")
    with pytest.raises(ProcessRegistryError) as excinfo:
        WorkspaceProcessService(registry).launch_script(
            run=run,
            store=store,
            binding=_binding(run.scope),
            relative_path="scripts/run.py",
        )
    result = failure_from_registry(excinfo.value)
    assert result.meta["reason_code"] == "process_unavailable"
    assert result.meta["reason_code"] != "workspace_process_registry_unavailable"
    assert result.meta["execution_started"] is False


def test_process_tools_without_registry_report_unavailable(tmp_path: Path) -> None:
    store, run, _registry, _service, _backend, ws = _setup(tmp_path)
    capture = _capture(store, run)
    for tool_name, handler, args in (
        (
            "workspace_poll",
            WorkspaceProcessPollTool(None),
            {"process_id": "missing"},
        ),
        (
            "workspace_log",
            WorkspaceProcessLogTool(None),
            {"process_id": "missing", "stream": "stdout"},
        ),
        (
            "workspace_kill",
            WorkspaceProcessKillTool(None),
            {"process_id": "missing"},
        ),
    ):
        result = handler.handle(ToolRequest(tool_name, args, capture=capture))
        assert not result.ok
        assert result.meta["reason_code"] == "workspace_process_registry_unavailable"
    request = ToolRequest(
        "workspace_run",
        {"path": "scripts/run.py", "detached": True},
        workspace_binding=_binding(run.scope),
        capture=capture,
    )
    with workspace_root_context(ws):
        launched = RunCodeTool(process_service=None).handle(request)
    assert not launched.ok
    assert launched.meta["reason_code"] == "workspace_process_registry_unavailable"


def test_run_stop_caller_stops_own_workspace_processes_and_not_foreign(tmp_path: Path) -> None:
    backend = FakeProcessBackend()
    store, run_a, registry, service, _backend, ws = _setup(tmp_path, backend=backend)
    run_b = _running_run(store, key="req-2", scope=OTHER_SCOPE)
    pid_a = _launch(store, run_a, service, ws).data["process_id"]
    pid_b = _launch(store, run_b, service, ws).data["process_id"]
    assert isinstance(pid_a, str) and isinstance(pid_b, str)
    caller = RunStopCaller(None, task_run_store=store, process_registry=registry)
    outcome = asyncio.run(caller.stop(principal_id=SCOPE.principal_id, run_id=run_a.task_run_id))
    assert outcome.attempted is True
    assert outcome.settled is True
    assert outcome.unconfirmed is False
    assert outcome.desktop is None
    payload = outcome.to_payload()
    workspace = payload["workspace_processes"]
    assert isinstance(workspace, dict)
    assert workspace["stopped"] is True
    assert workspace["unconfirmed"] is False
    assert workspace["expected_targets"] == [workspace_process_stop_target(pid_a)]
    assert backend.kill_calls == [pid_a]
    assert backend.processes[pid_a].state == "killed"
    assert backend.processes[pid_b].state == "running"
    assert store.run_stop_requested(SCOPE.principal_id, run_a.task_run_id) is True
    assert store.run_stop_requested(OTHER_SCOPE.principal_id, run_b.task_run_id) is False
    assert store.run_stop_records(OTHER_SCOPE.principal_id, run_b.task_run_id) == ()


def test_run_stop_caller_unconfirmed_workspace_stop_is_not_settled(tmp_path: Path) -> None:
    store, run, registry, service, backend, ws = _setup(tmp_path)
    pid = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(pid, str)
    backend.available = False
    caller = RunStopCaller(None, task_run_store=store, process_registry=registry)
    outcome = asyncio.run(caller.stop(principal_id=SCOPE.principal_id, run_id=run.task_run_id))
    assert outcome.attempted is True
    assert outcome.settled is False
    assert outcome.unconfirmed is True
    workspace = outcome.to_payload()["workspace_processes"]
    assert isinstance(workspace, dict)
    assert workspace["unconfirmed"] is True
    assert backend.processes[pid].state == "running"
    assert store.run_stop_requested(SCOPE.principal_id, run.task_run_id) is True


class _StopBridge:
    """Minimal BridgeClient stand-in returning a fixed host STOP result."""

    def __init__(self, *, stopped: bool, unconfirmed: bool) -> None:
        self.stopped = stopped
        self.unconfirmed = unconfirmed

    async def acall(
        self,
        capability: str,
        *,
        principal_id: str | None = None,
        run_id: str | None = None,
        params: dict[str, object] | None = None,
        **kwargs: Any,
    ) -> BridgeCallResult:
        del capability, principal_id, params, kwargs
        return BridgeCallResult(
            result={
                "run_id": run_id,
                "unconfirmed": self.unconfirmed,
                "desktop": {"stopped": self.stopped, "unconfirmed": self.unconfirmed},
            },
            record_seq=7,
            outcome="effect",
        )


def _empty_census_caller(
    tmp_path: Path, *, bridge: _StopBridge | None
) -> tuple[TaskRunStore, Any, RunStopCaller]:
    store = _store(tmp_path)
    run = _running_run(store)
    registry = WorkspaceProcessRegistry(
        tmp_path / "processes.sqlite3", backend=FakeProcessBackend()
    )
    caller = RunStopCaller(
        bridge,  # type: ignore[arg-type]
        task_run_store=store,
        process_registry=registry,
    )
    return store, run, caller


def test_run_stop_caller_empty_workspace_census_with_bridge_settles(tmp_path: Path) -> None:
    store, run, caller = _empty_census_caller(
        tmp_path, bridge=_StopBridge(stopped=True, unconfirmed=False)
    )
    outcome = asyncio.run(caller.stop(principal_id=SCOPE.principal_id, run_id=run.task_run_id))
    assert outcome.attempted is True
    assert outcome.settled is True
    assert outcome.unconfirmed is False
    assert outcome.reason == REASON_SETTLED
    assert outcome.covers == ("host_bridge_processes", "workspace_processes")
    payload = outcome.to_payload()
    assert payload["covers"] == ["host_bridge_processes", "workspace_processes"]
    assert payload["desktop"] == {"stopped": True, "unconfirmed": False}
    workspace = payload["workspace_processes"]
    assert isinstance(workspace, dict)
    assert workspace["reason_code"] == "no_targets"
    assert workspace["census_complete"] is True
    assert workspace["expected_targets"] == []
    assert store.run_stop_requested(SCOPE.principal_id, run.task_run_id) is True


def test_run_stop_caller_empty_workspace_census_without_bridge_settles(tmp_path: Path) -> None:
    _store_obj, run, caller = _empty_census_caller(tmp_path, bridge=None)
    outcome = asyncio.run(caller.stop(principal_id=SCOPE.principal_id, run_id=run.task_run_id))
    assert outcome.attempted is True
    assert outcome.settled is True
    assert outcome.unconfirmed is False
    assert outcome.reason == REASON_SETTLED
    assert outcome.covers == ("workspace_processes",)
    assert outcome.to_payload()["covers"] == ["workspace_processes"]
    assert outcome.desktop is None


def test_production_caller_empty_registry_settles_cancel(tmp_path: Path, monkeypatch: Any) -> None:
    _app_factory_stub(monkeypatch)

    def no_socket() -> Path:
        raise BridgeConfigError("no socket")

    monkeypatch.setattr(http_app, "resolve_socket_path", no_socket)
    store = TaskRunStore(tmp_path / "runs.db")
    run = _running_run(store)
    app = http_app.create_app(
        task_run_store=store,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )
    caller = app["run_stop_caller"]
    assert isinstance(caller, RunStopCaller)
    assert caller.workspace_stop_configured is True
    assert caller.bridge_configured is False
    outcome = asyncio.run(caller.stop(principal_id=SCOPE.principal_id, run_id=run.task_run_id))
    assert outcome.attempted is True
    assert outcome.settled is True
    assert outcome.unconfirmed is False
    assert outcome.reason == REASON_SETTLED
    assert outcome.to_payload()["covers"] == ["workspace_processes"]
    assert store.run_stop_requested(SCOPE.principal_id, run.task_run_id) is True


def test_run_stop_caller_bridge_settled_workspace_unconfirmed_stays_unconfirmed(
    tmp_path: Path,
) -> None:
    backend = FakeProcessBackend()
    store, run, registry, service, _backend, ws = _setup(tmp_path, backend=backend)
    pid = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(pid, str)
    backend.available = False
    caller = RunStopCaller(
        _StopBridge(stopped=True, unconfirmed=False),  # type: ignore[arg-type]
        task_run_store=store,
        process_registry=registry,
    )
    outcome = asyncio.run(caller.stop(principal_id=SCOPE.principal_id, run_id=run.task_run_id))
    assert outcome.attempted is True
    assert outcome.settled is False
    assert outcome.unconfirmed is True
    assert outcome.reason == REASON_UNCONFIRMED
    assert outcome.covers == ("host_bridge_processes", "workspace_processes")
    assert outcome.desktop == {"stopped": True, "unconfirmed": False}
    workspace = outcome.to_payload()["workspace_processes"]
    assert isinstance(workspace, dict)
    assert workspace["unconfirmed"] is True
    assert workspace["census_complete"] is True
    assert workspace["expected_targets"] == [workspace_process_stop_target(pid)]
    assert backend.processes[pid].state == "running"


def test_run_stop_caller_bridge_unconfirmed_workspace_settled_stays_unconfirmed(
    tmp_path: Path,
) -> None:
    backend = FakeProcessBackend()
    store, run, registry, service, _backend, ws = _setup(tmp_path, backend=backend)
    pid = _launch(store, run, service, ws).data["process_id"]
    assert isinstance(pid, str)
    caller = RunStopCaller(
        _StopBridge(stopped=False, unconfirmed=True),  # type: ignore[arg-type]
        task_run_store=store,
        process_registry=registry,
    )
    outcome = asyncio.run(caller.stop(principal_id=SCOPE.principal_id, run_id=run.task_run_id))
    assert outcome.attempted is True
    assert outcome.settled is False
    assert outcome.unconfirmed is True
    assert outcome.reason == REASON_UNCONFIRMED
    assert outcome.desktop == {"stopped": False, "unconfirmed": True}
    workspace = outcome.to_payload()["workspace_processes"]
    assert isinstance(workspace, dict)
    assert workspace["stopped"] is True
    assert workspace["unconfirmed"] is False
    assert backend.processes[pid].state == "killed"


def test_run_stop_does_not_claim_settlement_with_pending_provider(tmp_path: Path) -> None:
    store, run, caller = _empty_census_caller(tmp_path, bridge=None)
    attempt = store.reserve_provider_attempt(
        SCOPE, run.task_run_id, route_digest="b" * 64, token_cap=4096, reserved_tokens=2048
    )
    outcome = asyncio.run(caller.stop(principal_id=SCOPE.principal_id, run_id=run.task_run_id))
    assert outcome.attempted and outcome.unconfirmed and not outcome.settled
    payload = outcome.to_payload()["workspace_processes"]
    assert payload["pending_provider_attempts"] == 1
    assert payload["census_complete"] is True
    store.finish_provider_attempt(SCOPE, run.task_run_id, attempt, reported_tokens=100)
    outcome = asyncio.run(caller.stop(principal_id=SCOPE.principal_id, run_id=run.task_run_id))
    assert outcome.settled and not outcome.unconfirmed
