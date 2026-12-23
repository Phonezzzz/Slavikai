"""E04-T06 real workspace E2E on rootless Podman, opt-in only.

Runs only with ``SLAVIK_RUN_QUALIFIED_EXECUTION_E2E=1`` and a real rootless
Podman host; otherwise every test skips with an explicit reason.

The scenario goes through the canonical Run path (``TaskRunStore`` ->
``CaptureBinding`` -> ``AgentToolLoop`` -> ``ToolGateway`` -> registered
workspace tools) with the real E04-T05 process registry and
``RootlessPodmanWorkspaceProcessBackend``:

1. the model creates the project input and an executable workspace script
   with ``workspace_write``;
2. starts the script as a detached workspace process with
   ``workspace_run(detached=true)``;
3. observes it with ``workspace_poll`` and ``workspace_log``;
4. confirms the terminal state with ``workspace_kill``;
5. re-reads the canonical input file with ``workspace_read``.

Inside the started container the script proves that it is a real isolated
rootless process: its cwd is the staged ``/workspace``, the staged workspace
is writable, the container root filesystem is read-only (EROFS, Errno 30 from
the OS), and the run reference is durable in the Run state. The staged
workspace is a snapshot: writes inside the container do not appear in the
canonical workspace.

Mirror of ``tests/test_tool_qualification_e2e.py`` (E04-T04), which uses the
same flag and state helper for the synchronous ``workspace_run`` Gateway path.
"""

from __future__ import annotations

import errno
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from core.approval_policy import ApprovalContext
from core.managed_workspace import ManagedWorkspace, WorkspaceAccess, WorkspaceLimits
from core.task_run_storage import TaskRunStore
from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop
from core.workspace_podman_process_backend import RootlessPodmanWorkspaceProcessBackend
from core.workspace_process_registry import WorkspaceProcessRegistry
from core.workspace_process_service import WorkspaceProcessService
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from shared.models import LLMMessage
from shared.task_run import RunScope, RunState, TransitionAuthority
from shared.tool_capture import CaptureBinding
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry
from tools.workspace_process_tools import (
    WorkspaceProcessKillTool,
    WorkspaceProcessLogTool,
    WorkspaceProcessPollTool,
)
from tools.workspace_tools import (
    ReadFileTool,
    RunCodeTool,
    WriteFileTool,
    workspace_root_context,
)

E2E_FLAG = "SLAVIK_RUN_QUALIFIED_EXECUTION_E2E"
SCOPE = RunScope("e2e", "chat-e2e")

INPUT_TEXT = "E04-T06-real\n"
RELEASE_FLAG = "release.flag"
# Precheck mirrors the qualified rootless profile in core/rootless_podman.py:
# qualification pins these exact fixed paths, so a host with alt paths skips.
QUALIFIED_BINARIES = ("/usr/bin/podman", "/usr/bin/runc", "/usr/bin/conmon")
RELEASE_EXEC_ATTEMPTS = 20
RELEASE_EXEC_RETRY_DELAY_S = 0.25
# One shared execution budget for the probe and the whole model loop.
# - Probe: waits at most PROBE_RELEASE_TIMEOUT_S for release.flag.
# - Poll: MAX_POLL_RETRIES * POLL_INTERVAL_S = 150 * 0.2 = 30 s.
# - Loop: AgentToolLoop counts every generate call, not only polls:
#   3 setup calls (write, write, run) + 1 initial poll request
#   + MAX_POLL_RETRIES retry requests + 4 settle/read calls
#   (log stdout, log stderr, kill, read) + 1 final text answer
#   = 9 + MAX_POLL_RETRIES = LOOP_MAX_ITERATIONS.
PROBE_RELEASE_TIMEOUT_S = 120
POLL_INTERVAL_S = 0.2
MAX_POLL_RETRIES = 150
POLL_BUDGET_S = MAX_POLL_RETRIES * POLL_INTERVAL_S
FIXED_LOOP_ITERATIONS = 9
LOOP_MAX_ITERATIONS = FIXED_LOOP_ITERATIONS + MAX_POLL_RETRIES
PROBE_SCRIPT = f"""import errno
import os
import sys
import time
from pathlib import Path

# Stay alive until the test releases the probe after spawn identity proof.
deadline = time.monotonic() + {PROBE_RELEASE_TIMEOUT_S}
while not Path("release.flag").exists():
    if time.monotonic() >= deadline:
        sys.exit(5)
    time.sleep(0.05)

text = Path("input.txt").read_text(encoding="utf-8").strip()
print("input=" + text, flush=True)
print("cwd=" + os.getcwd(), flush=True)
Path("stage.txt").write_text("staged", encoding="utf-8")
print("stage_write=" + Path("stage.txt").read_text(encoding="utf-8"), flush=True)
try:
    with open("/slavikai-e04-t06-ro.txt", "w", encoding="utf-8") as handle:
        handle.write("x")
except OSError as exc:
    print(f"rootfs_errno={{exc.errno}}", flush=True)
    if exc.errno != errno.EROFS:
        sys.exit(3)
else:
    print("rootfs_errno=none", flush=True)
    sys.exit(4)
print("err_marker", file=sys.stderr, flush=True)
print("probe=done", flush=True)
"""


def _e2e_skip_reason(environ: dict[str, str] | None = None) -> str | None:
    env = os.environ if environ is None else environ
    if env.get(E2E_FLAG) != "1":
        return (
            "E04-T06 real workspace E2E is opt-in: set "
            f"{E2E_FLAG}=1 and provide real rootless Podman"
        )
    if sys.platform != "linux":
        return "rootless Podman is unavailable: Linux is required"
    if os.geteuid() == 0:
        return "rootless Podman is unavailable: a non-root user is required"
    for binary in QUALIFIED_BINARIES:
        if not os.access(binary, os.X_OK):
            return f"rootless Podman is unavailable: {binary} is missing or not executable"
    return None


def test_workspace_real_e2e_skip_reason_is_explicit_without_flag_or_podman(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reason = _e2e_skip_reason({})
    assert reason is not None and E2E_FLAG in reason
    env = {E2E_FLAG: "1"}
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    assert _e2e_skip_reason(env) == ("rootless Podman is unavailable: a non-root user is required")
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)
    monkeypatch.setattr(os, "access", lambda path, mode: mode == os.X_OK)
    assert _e2e_skip_reason(env) is None
    for missing_path in QUALIFIED_BINARIES:
        monkeypatch.setattr(
            os,
            "access",
            lambda path, mode, target=missing_path: path != target and mode == os.X_OK,
        )
        missing = _e2e_skip_reason(env)
        assert missing is not None
        assert missing == (
            f"rootless Podman is unavailable: {missing_path} is missing or not executable"
        )


def test_probe_and_loop_budgets_are_consistent() -> None:
    assert QUALIFIED_BINARIES == ("/usr/bin/podman", "/usr/bin/runc", "/usr/bin/conmon")
    assert POLL_BUDGET_S == 30.0
    assert LOOP_MAX_ITERATIONS == FIXED_LOOP_ITERATIONS + MAX_POLL_RETRIES == 159
    assert PROBE_RELEASE_TIMEOUT_S > POLL_BUDGET_S


def test_late_process_settlement_fits_inside_the_loop_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm.types import ToolSpec
    from shared.models import ToolResult

    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    poll_results = 0

    class StubGateway:
        def call(self, request):  # noqa: ANN001
            nonlocal poll_results
            if request.name == "workspace_write":
                return ToolResult.success({})
            if request.name == "workspace_run":
                return ToolResult.success({"process_id": "a" * 32, "state": "running"})
            if request.name == "workspace_poll":
                poll_results += 1
                if poll_results <= MAX_POLL_RETRIES:
                    return ToolResult.success({"state": "running", "stdout": {"eof": False}})
                return ToolResult.success({"state": "exited", "stdout": {"eof": True}})
            if request.name == "workspace_log":
                return ToolResult.success({"data": "out", "eof": True})
            if request.name == "workspace_kill":
                return ToolResult.success(
                    {"state": "exited", "exit_code": 0, "kill_confirmed": True}
                )
            if request.name == "workspace_read":
                return ToolResult.success({"output": INPUT_TEXT})
            raise AssertionError(f"unexpected tool call: {request.name}")

    names = (
        "workspace_write",
        "workspace_run",
        "workspace_poll",
        "workspace_log",
        "workspace_kill",
        "workspace_read",
    )
    brain = _WorkspaceRunBrain()
    result = AgentToolLoop(max_iterations=LOOP_MAX_ITERATIONS).run(
        brain=brain,
        gateway=StubGateway(),  # type: ignore[arg-type]
        messages=[LLMMessage(role="user", content="synthetic late settlement")],
        tools=[
            ToolSpec(name=name, description="", parameters_schema={"type": "object"})
            for name in names
        ],
    )

    assert result.error is None, result.error
    assert result.text == "Готово"
    assert brain.polls == MAX_POLL_RETRIES
    assert brain.poll_states == ["running"] * MAX_POLL_RETRIES + ["exited"]
    assert brain.calls == LOOP_MAX_ITERATIONS


def _state_helper():
    from tests import qualified_e2e_state

    return qualified_e2e_state


class _WorkspaceRunBrain(Brain):
    """Scripted model for the E04-T06 real workspace Run.

    It uses only model-facing tools through the loop: write the project files,
    start the detached workspace process, poll it to a terminal state, read
    both log streams, confirm with kill, re-read the canonical input, done.
    """

    supports_native_tools = True

    def __init__(self) -> None:
        self.calls = 0
        self.process_id: str | None = None
        self.phase = "start"
        self.polls = 0
        self.poll_states: list[str] = []
        self.spawn_data: dict[str, object] | None = None
        self.stdout_meta: dict[str, object] | None = None
        self.stdout = ""
        self.stderr = ""
        self.kill_data: dict[str, object] | None = None
        self.read_data: dict[str, object] | None = None
        self.on_spawn: Callable[[str], None] | None = None

    @staticmethod
    def _result(messages, *, call: ToolCall | None = None, text: str = "") -> LLMResult:
        tool_calls = [call] if call is not None else []
        return LLMResult(usage=LLMUsage(0, 0, 0), text=text, tool_calls=tool_calls)

    def generate(self, messages, config=None, tools=None):  # noqa: ANN001
        del config, tools
        self.calls += 1
        if self.calls == 1:
            return self._result(
                messages,
                call=ToolCall(
                    id="write-input-1",
                    name="workspace_write",
                    arguments={"path": "input.txt", "content": INPUT_TEXT},
                ),
            )
        if self.calls == 2:
            return self._result(
                messages,
                call=ToolCall(
                    id="write-script-1",
                    name="workspace_write",
                    arguments={"path": "e2e_probe.py", "content": PROBE_SCRIPT},
                ),
            )
        if self.calls == 3:
            return self._result(
                messages,
                call=ToolCall(
                    id="run-detached-1",
                    name="workspace_run",
                    arguments={"path": "e2e_probe.py", "detached": True},
                ),
            )
        assert messages[-1].role == "tool"
        projection = json.loads(messages[-1].content)
        assert projection["ok"] is True, projection
        data = projection["data"]
        if self.phase == "start":
            self.spawn_data = data
            self.process_id = str(data["process_id"])
            if self.on_spawn is not None:
                self.on_spawn(self.process_id)
            self.phase = "poll"
            return self._result(
                messages,
                call=ToolCall(
                    id="poll-1",
                    name="workspace_poll",
                    arguments={"process_id": self.process_id, "max_bytes": 2048},
                ),
            )
        if self.phase == "poll":
            self.poll_states.append(str(data["state"]))
            if (
                data["state"] in {"exited", "killed", "timed_out", "lost", "unknown"}
                and data["stdout"]["eof"]
            ):
                self.phase = "log_stdout"
                return self._result(
                    messages,
                    call=ToolCall(
                        id="log-stdout-1",
                        name="workspace_log",
                        arguments={
                            "process_id": self.process_id,
                            "stream": "stdout",
                            "offset": 0,
                            "max_bytes": 2048,
                        },
                    ),
                )
            if self.polls >= MAX_POLL_RETRIES:
                raise AssertionError(f"process did not settle: {self.poll_states}")
            self.polls += 1
            time.sleep(POLL_INTERVAL_S)
            return self._result(
                messages,
                call=ToolCall(
                    id=f"poll-{self.polls + 1}",
                    name="workspace_poll",
                    arguments={"process_id": self.process_id, "max_bytes": 2048},
                ),
            )
        if self.phase == "log_stdout":
            self.stdout_meta = data
            self.stdout = str(data["data"])
            self.phase = "log_stderr"
            return self._result(
                messages,
                call=ToolCall(
                    id="log-stderr-1",
                    name="workspace_log",
                    arguments={
                        "process_id": self.process_id,
                        "stream": "stderr",
                        "offset": 0,
                        "max_bytes": 2048,
                    },
                ),
            )
        if self.phase == "log_stderr":
            self.stderr = str(data["data"])
            self.phase = "kill"
            return self._result(
                messages,
                call=ToolCall(
                    id="kill-1",
                    name="workspace_kill",
                    arguments={"process_id": self.process_id},
                ),
            )
        if self.phase == "kill":
            self.kill_data = data
            self.phase = "read"
            return self._result(
                messages,
                call=ToolCall(
                    id="read-input-1",
                    name="workspace_read",
                    arguments={"path": "input.txt"},
                ),
            )
        if self.phase == "read":
            self.read_data = data
            self.phase = "done"
            return self._result(messages, text="Готово")
        raise AssertionError(f"unexpected phase: {self.phase}")


def _register_tools(registry: ToolRegistry, service: WorkspaceProcessService) -> None:
    registry.register(
        "workspace_write",
        WriteFileTool().handle,
        description="Write a workspace file",
        parameters_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
        capability="write",
    )
    registry.register(
        "workspace_read",
        ReadFileTool().handle,
        description="Read a workspace file",
        parameters_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        capability="read",
    )
    registry.register(
        "workspace_run",
        RunCodeTool(process_service=service),
        description="Run a workspace script",
        parameters_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "detached": {"type": "boolean"},
            },
            "required": ["path"],
        },
        capability="exec",
        risk_classes=["execute"],
    )
    registry.register(
        "workspace_poll",
        WorkspaceProcessPollTool(service),
        description="Poll a workspace process",
        parameters_schema={
            "type": "object",
            "properties": {
                "process_id": {"type": "string"},
                "max_bytes": {"type": "integer"},
            },
            "required": ["process_id"],
        },
        capability="read",
    )
    registry.register(
        "workspace_log",
        WorkspaceProcessLogTool(service),
        description="Read a workspace process log",
        parameters_schema={
            "type": "object",
            "properties": {
                "process_id": {"type": "string"},
                "stream": {"type": "string"},
                "offset": {"type": "integer"},
                "max_bytes": {"type": "integer"},
            },
            "required": ["process_id", "stream"],
        },
        capability="read",
    )
    registry.register(
        "workspace_kill",
        WorkspaceProcessKillTool(service),
        description="Kill a workspace process",
        parameters_schema={
            "type": "object",
            "properties": {"process_id": {"type": "string"}},
            "required": ["process_id"],
        },
        capability="exec",
        risk_classes=["execute"],
    )


def _running_run(store: TaskRunStore):
    admitted = store.admit(
        SCOPE,
        request_key="e04-t06-real-e2e",
        goal="create files, run detached workspace process, read result",
        mode="auto",
        request_fingerprint="c" * 64,
    )
    return store.transition(
        SCOPE,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )


@pytest.mark.e2e
def test_run_through_workspace_process_executes_in_rootless_container(
    tmp_path: Path,
) -> None:
    reason = _e2e_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    profile, pool = _state_helper().qualify_run_with_pool()
    try:
        parent = tmp_path / "managed"
        parent.mkdir(mode=0o700)
        workspace = ManagedWorkspace.create(parent, principal_id=SCOPE.principal_id)
        limits = WorkspaceLimits(1024, 65536, 50, 8)
        backend = RootlessPodmanWorkspaceProcessBackend(
            profile,
            limits=limits,
            staging_pool=pool,
            workspace=workspace,
            max_log_bytes=65536,
            identity_timeout_s=15.0,
        )
        process_registry = WorkspaceProcessRegistry(tmp_path / "processes.sqlite3", backend=backend)
        service = WorkspaceProcessService(process_registry)
        tools = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "tools.jsonl"))
        _register_tools(tools, service)
        store = TaskRunStore(tmp_path / "runs.db")
        run = _running_run(store)
        capture_binding = CaptureBinding(store, run)
        gateway = ToolGateway(
            registry=tools,
            approval_context=ApprovalContext(
                safe_mode=False,
                session_id=SCOPE.session_id,
                approved_categories={"EXEC_ARBITRARY"},
            ),
            workspace_access=WorkspaceAccess(
                workspace,
                SCOPE.principal_id,
                SCOPE.session_id,
                pool.execution_revision,
            ),
        )
        brain = _WorkspaceRunBrain()

        def _release_probe(process_id: str) -> None:
            binding = backend._stage_ledger.get(process_id)
            assert binding is not None
            signal = None
            diagnostics: list[str] = []
            for attempt in range(1, RELEASE_EXEC_ATTEMPTS + 1):
                signal = profile.control(
                    [
                        "exec",
                        binding.container_id,
                        "python3",
                        "-c",
                        f"open('/workspace/{RELEASE_FLAG}', 'w').write('go')",
                    ],
                    timeout=30,
                )
                if signal.returncode == 0:
                    return
                stderr = signal.stderr.decode("utf-8", errors="replace").strip()
                diagnostics.append(f"attempt {attempt}: exit={signal.returncode} stderr={stderr!r}")
                if attempt < RELEASE_EXEC_ATTEMPTS:
                    time.sleep(RELEASE_EXEC_RETRY_DELAY_S)
            raise AssertionError(
                "podman exec did not release the probe after "
                f"{RELEASE_EXEC_ATTEMPTS} attempts: " + "; ".join(diagnostics)
            )

        brain.on_spawn = _release_probe
        with workspace_root_context(workspace.root):
            specs = tools.list_tool_specs(policy=gateway.run_policy)
            loop_result = AgentToolLoop(max_iterations=LOOP_MAX_ITERATIONS).run(
                brain=brain,
                gateway=gateway,
                messages=[
                    LLMMessage(role="system", content="Выполни задачу инструментами."),
                    LLMMessage(
                        role="user",
                        content="Создай файлы, запусти e2e_probe.py и прочитай результат.",
                    ),
                ],
                tools=specs,
                config=None,
                capture_binding=capture_binding,
            )

        assert loop_result.error is None, loop_result.error
        assert loop_result.text == "Готово"
        names = [executed.call.name for executed in loop_result.tool_calls]
        assert names[:3] == ["workspace_write", "workspace_write", "workspace_run"]
        assert "workspace_poll" in names
        assert "workspace_log" in names
        assert "workspace_kill" in names
        assert names[-1] == "workspace_read"
        for executed in loop_result.tool_calls:
            assert executed.result.ok is True, (executed.call.name, executed.result)

        assert brain.spawn_data is not None
        assert brain.spawn_data["state"] == "running"
        assert brain.process_id is not None and len(brain.process_id) == 32
        assert brain.poll_states[-1] == "exited"
        assert brain.stdout_meta is not None
        assert brain.stdout_meta["eof"] is True
        assert brain.stdout_meta["truncated"] is False
        assert "input=E04-T06-real\n" in brain.stdout
        assert "cwd=/workspace\n" in brain.stdout
        assert "stage_write=staged\n" in brain.stdout
        assert f"rootfs_errno={errno.EROFS}\n" in brain.stdout
        assert "probe=done\n" in brain.stdout
        assert "err_marker\n" in brain.stderr
        assert brain.kill_data is not None
        assert brain.kill_data["state"] == "exited"
        assert brain.kill_data["exit_code"] == 0
        assert brain.kill_data["kill_confirmed"] is True
        assert brain.read_data is not None
        assert brain.read_data["output"] == INPUT_TEXT

        refs = store.run_state(SCOPE, run.task_run_id).processes
        assert [(ref.process_id, ref.owner) for ref in refs] == [
            (brain.process_id, "workspace_process_registry")
        ]
        caller = WorkspaceProcessService.caller_for_run(run)
        records = process_registry.list_for_run(caller, refresh=False)
        assert len(records) == 1
        record = records[0]
        assert record.process_id == brain.process_id
        assert record.state == "exited"
        assert record.exit_code == 0
        assert record.backend == "podman-rootless"
        assert record.identity is not None
        container_id = record.identity.container_id
        assert isinstance(container_id, str) and len(container_id) == 64
        assert record.identity.pid > 0
        assert record.identity.start_ticks > 0
        assert f"libpod-{container_id}.scope" in record.identity.cgroup
        assert pool.principal_blocked(SCOPE.principal_id) is False  # type: ignore[attr-defined]

        # The canonical workspace keeps only the files the model wrote; the
        # staged write inside the container is not published back.
        assert (workspace.root / "input.txt").read_text(encoding="utf-8") == INPUT_TEXT
        assert (workspace.root / "e2e_probe.py").is_file()
        assert not (workspace.root / "stage.txt").exists()

        # The container was removed after the confirmed terminal settlement.
        exists = profile.control(["container", "exists", container_id])
        assert exists.returncode != 0
        listing = profile.control(["ps", "--all", "--format", "{{.Names}}"])
        assert listing.returncode == 0
        assert "slavikai-workspace-" not in listing.stdout.decode("utf-8", errors="replace")
    finally:
        try:
            pool.close()  # type: ignore[attr-defined]
        finally:
            _state_helper().release_run(profile.state_root)
