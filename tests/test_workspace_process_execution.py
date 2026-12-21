"""E04-T03 S5 — qualified generic process backend on rootless Podman.

Unit tests use the real managed workspace and stage state machine with a
recording staging pool and a fake engine boundary; no engine is contacted.
The opt-in E2E at the bottom needs a real rootless Podman engine
(``SLAVIK_RUN_QUALIFIED_PROCESS_E2E=1``) and skips with an explicit reason
otherwise, including a host without Podman binaries.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.managed_workspace import (
    ManagedWorkspace,
    WorkspaceAccess,
    WorkspaceLimits,
)
from core.rootless_podman import (
    QUALIFIED_COMMAND_IMAGE,
    QUALIFIED_PYTHON_IMAGE,
    EngineProcessIdentity,
    PreparedProcessContainer,
    QualifiedProcessProfile,
    RootlessPodmanProfile,
    normalize_process_cwd,
)
from core.rootless_staging import BoundedStage
from core.workspace_process_execution import (
    ProcessHandle,
    RootlessProcessExecutor,
    argv_sha256,
    signal_from_exit_code,
)
from shared.workspace_binding import (
    ProcessCommandNotAllowlisted,
    ProcessCwdInvalid,
    ProcessProfileNotAllowlisted,
    WorkspaceAdmissionUnconfirmed,
    WorkspaceUnavailable,
)
from tests import qualified_e2e_state

OK_CMD = ("python", "-c", "print('ok')")
OTHER_CMD = ("python", "-c", "print('other')")
EXIT7_CMD = (
    "python",
    "-c",
    "import os,sys;print('out');sys.stderr.write('err');print(os.getcwd());sys.exit(7)",
)
SLEEP_CMD = ("python", "-c", "import time;time.sleep(30)")
RO_PROBE_CMD = ("python", "-c", "open('/slavikai-ro-probe.txt','w').write('x')")
CAP_DROP = [
    "CAP_CHOWN",
    "CAP_DAC_OVERRIDE",
    "CAP_FOWNER",
    "CAP_FSETID",
    "CAP_KILL",
    "CAP_NET_BIND_SERVICE",
    "CAP_SETFCAP",
    "CAP_SETGID",
    "CAP_SETPCAP",
    "CAP_SETUID",
    "CAP_SYS_CHROOT",
]

PROCESS_E2E_FLAG = "SLAVIK_RUN_QUALIFIED_PROCESS_E2E"


def _process_e2e_skip_reason(environ: dict[str, str] | None = None) -> str | None:
    env = os.environ if environ is None else environ
    if env.get(PROCESS_E2E_FLAG) != "1":
        return (
            "qualified process E2E is opt-in: set "
            f"{PROCESS_E2E_FLAG}=1 and provide real rootless Podman"
        )
    if sys.platform != "linux":
        return "rootless Podman is unavailable: Linux is required"
    if os.geteuid() == 0:
        return "rootless Podman is unavailable: a non-root user is required"
    for binary in ("/usr/bin/podman", "/usr/bin/runc", "/usr/bin/conmon"):
        if not os.access(binary, os.X_OK):
            return f"rootless Podman is unavailable: {binary} is missing or not executable"
    return None


_PROCESS_E2E_SKIP = _process_e2e_skip_reason()


def _engine_profile(tmp_path: Path) -> RootlessPodmanProfile:
    return RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "python-rev", (), ())


def _workspace(tmp_path: Path) -> ManagedWorkspace:
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700, exist_ok=True)
    return ManagedWorkspace.create(parent, principal_id="alice")


def _limits() -> WorkspaceLimits:
    return WorkspaceLimits(1024, 4096, 20, 8)


class _RecordingPool:
    def __init__(self, profile: RootlessPodmanProfile, env_revision: str = "env-rev") -> None:
        self.profile = profile
        self._env = env_revision
        self.prepared = 0
        self.current_error: Exception | None = None
        self.released_unstarted: list[BoundedStage] = []
        self.released_unpublished: list[BoundedStage] = []

    @property
    def execution_revision(self) -> str:
        return self._env

    def check_current(self) -> None:
        if self.current_error is not None:
            raise self.current_error

    def check_stage(self, bounded: BoundedStage) -> None:
        return None

    def prepare(self, workspace: ManagedWorkspace, snapshot: object) -> BoundedStage:
        self.prepared += 1
        stage = workspace.stage(snapshot)  # type: ignore[arg-type]
        info = stage.root.stat()
        return BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))

    def release_unstarted(self, bounded: BoundedStage) -> None:
        self.released_unstarted.append(bounded)

    def release_unpublished(self, bounded: BoundedStage) -> None:
        self.released_unpublished.append(bounded)


def _binding(workspace: ManagedWorkspace) -> object:
    return WorkspaceAccess(workspace, "alice", "chat-a", "env-rev").bind()


def _forbidden_engine(*args: object, **kwargs: object) -> None:
    raise AssertionError("engine must not be contacted")


class _FakeProc:
    returncode = 0

    def poll(self) -> None:
        return None


def _fake_create(
    self: RootlessPodmanProfile,
    bounded: BoundedStage,
    argv: tuple[str, ...] | list[str],
    *,
    cwd: str,
    process_profile: QualifiedProcessProfile,
    process_id: str,
) -> PreparedProcessContainer:
    working_dir = "/workspace" if cwd == "." else f"/workspace/{cwd}"
    return PreparedProcessContainer(
        "c" * 64,
        f"slavikai-workspace-{process_id}",
        bounded,
        process_id,
        tuple(argv),
        cwd,
        working_dir,
        process_profile.profile_id,
        process_profile.revision,
        self.revision,
    )


# --- trusted process profile / allowlist -----------------------------------


def test_process_profile_is_closed_exact_argv_allowlist() -> None:
    first = QualifiedProcessProfile("smoke", (OK_CMD,))
    assert first.image == QUALIFIED_PYTHON_IMAGE
    assert first.permits(OK_CMD)
    assert not first.permits(OTHER_CMD)
    assert not first.permits((*OK_CMD, "extra"))
    changed = QualifiedProcessProfile("smoke", (OK_CMD, OTHER_CMD))
    assert changed.revision != first.revision
    assert QualifiedProcessProfile("smoke", (OK_CMD,)).revision == first.revision


def test_process_profile_rejects_shell_verifier_image_and_malformed_entries() -> None:
    with pytest.raises(ValueError, match="shell executables"):
        QualifiedProcessProfile("smoke", (("sh", "-c", "id"),))
    with pytest.raises(ValueError, match="shell executables"):
        QualifiedProcessProfile("smoke", (("/bin/bash", "-c", "id"),))
    with pytest.raises(ValueError, match="unqualified process image"):
        QualifiedProcessProfile("smoke", (OK_CMD,), image=QUALIFIED_COMMAND_IMAGE)
    with pytest.raises(ValueError, match="closed allowlist"):
        QualifiedProcessProfile("smoke", ())
    with pytest.raises(ValueError, match="duplicate"):
        QualifiedProcessProfile("smoke", (OK_CMD, OK_CMD))
    with pytest.raises(ValueError, match="invalid process profile id"):
        QualifiedProcessProfile("Bad Id", (OK_CMD,))
    with pytest.raises(ValueError, match="invalid process allowlist entry"):
        QualifiedProcessProfile("smoke", (("python", "-c", "x\ny"),))
    with pytest.raises(ValueError, match="invalid process allowlist entry"):
        QualifiedProcessProfile("smoke", ((),))


def test_normalize_process_cwd_stays_inside_workspace() -> None:
    assert normalize_process_cwd(".") == "."
    assert normalize_process_cwd("sub") == "sub"
    assert normalize_process_cwd("a/./b/") == "a/b"
    for value in ("/etc", "../escape", "sub/../../escape", "", "a\x00b", "a\\b"):
        with pytest.raises(ProcessCwdInvalid):
            normalize_process_cwd(value)


def test_argv_sha256_and_signal_mapping() -> None:
    assert argv_sha256(OK_CMD) == argv_sha256(tuple(OK_CMD))
    assert argv_sha256(OK_CMD) != argv_sha256(OTHER_CMD)
    assert signal_from_exit_code(137) == 9
    assert signal_from_exit_code(143) == 15
    assert signal_from_exit_code(0) is None
    assert signal_from_exit_code(1) is None
    assert signal_from_exit_code(128) is None
    assert signal_from_exit_code(None) is None


# --- pre-engine refusals ----------------------------------------------------


def test_process_profile_outside_executor_allowlist_refused_before_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _engine_profile(tmp_path)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda self: None)
    workspace = _workspace(tmp_path)
    pool = _RecordingPool(profile)
    allowed = QualifiedProcessProfile("smoke", (OK_CMD,))
    other = QualifiedProcessProfile("other", (OK_CMD,))
    tampered = QualifiedProcessProfile("smoke", (OTHER_CMD,))
    executor = RootlessProcessExecutor(
        profile, workspace, _limits(), 1024, profiles=(allowed,), staging_pool=pool
    )
    monkeypatch.setattr("subprocess.run", _forbidden_engine)
    monkeypatch.setattr("subprocess.Popen", _forbidden_engine)
    for candidate in (other, tampered):
        outcome = executor.execute_process(
            _binding(workspace), OK_CMD, process_profile=candidate, timeout=3
        )
        assert outcome.state == "unavailable"
        assert outcome.reason_code == "process_profile_not_allowlisted"
        assert outcome.execution_started is False
        assert outcome.publication == "none"
        assert outcome.process_id is None
        assert outcome.handle is None
    assert pool.prepared == 0


def test_process_command_outside_allowlist_refused_before_stage_or_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _engine_profile(tmp_path)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda self: None)
    workspace = _workspace(tmp_path)
    pool = _RecordingPool(profile)
    process_profile = QualifiedProcessProfile("smoke", (OK_CMD,))
    executor = RootlessProcessExecutor(
        profile, workspace, _limits(), 1024, profiles=(process_profile,), staging_pool=pool
    )
    monkeypatch.setattr("subprocess.run", _forbidden_engine)
    monkeypatch.setattr("subprocess.Popen", _forbidden_engine)
    for argv in (OTHER_CMD, ("sh", "-c", "id"), (*OK_CMD, "extra"), ()):
        outcome = executor.execute_process(
            _binding(workspace), argv, process_profile=process_profile, timeout=3
        )
        assert outcome.state == "unavailable"
        assert outcome.reason_code == "process_command_not_allowlisted"
        assert outcome.execution_started is False
        assert outcome.publication == "none"
        assert outcome.handle is None
    assert pool.prepared == 0


def test_process_cwd_outside_workspace_refused_before_stage_or_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _engine_profile(tmp_path)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda self: None)
    workspace = _workspace(tmp_path)
    (workspace.root / "sub").mkdir()
    pool = _RecordingPool(profile)
    process_profile = QualifiedProcessProfile("smoke", (OK_CMD,))
    executor = RootlessProcessExecutor(
        profile, workspace, _limits(), 1024, profiles=(process_profile,), staging_pool=pool
    )
    monkeypatch.setattr("subprocess.run", _forbidden_engine)
    monkeypatch.setattr("subprocess.Popen", _forbidden_engine)
    binding = WorkspaceAccess(workspace, "alice", "chat-a", executor.environment_revision).bind()
    for cwd in ("/etc", "../escape", "missing", "sub/../x", ""):
        outcome = executor.execute_process(
            binding, OK_CMD, process_profile=process_profile, cwd=cwd, timeout=3
        )
        assert outcome.state == "unavailable"
        assert outcome.reason_code == "process_cwd_invalid"
        assert outcome.execution_started is False
        assert outcome.publication == "none"
        assert outcome.handle is None
    assert pool.prepared == 0


def test_process_executor_refuses_when_rootless_podman_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _engine_profile(tmp_path)

    def unavailable(self: RootlessPodmanProfile) -> None:
        raise WorkspaceUnavailable("rootless engine unavailable")

    monkeypatch.setattr(RootlessPodmanProfile, "check_current", unavailable)
    workspace = _workspace(tmp_path)
    pool = _RecordingPool(profile)
    process_profile = QualifiedProcessProfile("smoke", (OK_CMD,))
    executor = RootlessProcessExecutor(
        profile, workspace, _limits(), 1024, profiles=(process_profile,), staging_pool=pool
    )
    monkeypatch.setattr("subprocess.run", _forbidden_engine)
    monkeypatch.setattr("subprocess.Popen", _forbidden_engine)
    outcome = executor.execute_process(
        _binding(workspace), OK_CMD, process_profile=process_profile, timeout=3
    )
    assert executor.is_available() is False
    assert outcome.state == "unavailable"
    assert outcome.reason_code == "sandbox_execution_unavailable"
    assert outcome.execution_started is False
    assert outcome.publication == "none"
    assert outcome.handle is None
    assert pool.prepared == 0


def test_process_executor_requires_live_matching_staging_pool_before_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _engine_profile(tmp_path)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda self: None)
    workspace = _workspace(tmp_path)
    process_profile = QualifiedProcessProfile("smoke", (OK_CMD,))
    capture_calls: list[int] = []

    def capture(self: ManagedWorkspace, *args: object, **kwargs: object) -> object:
        capture_calls.append(1)
        raise AssertionError("capture must not run when staging pool is unavailable")

    monkeypatch.setattr(ManagedWorkspace, "capture", capture)
    monkeypatch.setattr("subprocess.run", _forbidden_engine)
    monkeypatch.setattr("subprocess.Popen", _forbidden_engine)

    healthy_pool = _RecordingPool(profile)
    dead_pool = _RecordingPool(profile)
    dead_pool.current_error = WorkspaceUnavailable("staging helper is unavailable")
    wrong_profile_pool = _RecordingPool(_engine_profile(tmp_path))

    for staging_pool in (None, dead_pool, wrong_profile_pool):
        executor = RootlessProcessExecutor(
            profile,
            workspace,
            _limits(),
            1024,
            profiles=(process_profile,),
            staging_pool=staging_pool,
        )
        assert executor.is_available() is False
        outcome = executor.execute_process(
            _binding(workspace), OK_CMD, process_profile=process_profile, timeout=3
        )
        assert outcome.state == "unavailable"
        assert outcome.reason_code == "sandbox_execution_unavailable"
        assert outcome.execution_started is False
        assert outcome.publication == "none"
        assert outcome.handle is None

    assert capture_calls == []
    assert healthy_pool.prepared == 0
    assert dead_pool.prepared == 0
    assert wrong_profile_pool.prepared == 0
    healthy_executor = RootlessProcessExecutor(
        profile,
        workspace,
        _limits(),
        1024,
        profiles=(process_profile,),
        staging_pool=healthy_pool,
    )
    assert healthy_executor.is_available() is True


# --- container admission / verification / identity / STOP ------------------


def _bounded_stage(tmp_path: Path) -> tuple[RootlessPodmanProfile, BoundedStage]:
    owner = _workspace(tmp_path)
    (owner.root / "sub").mkdir()
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat"), environment_revision="env-rev"
    )
    snapshot = owner.capture(binding, limits=_limits())
    stage = owner.stage(snapshot)
    profile = _engine_profile(tmp_path)

    class Pool:
        def __init__(self) -> None:
            self.profile = profile
            self.execution_revision = "env-rev"

        def check_stage(self, bounded: BoundedStage) -> None:
            return None

    info = stage.root.stat()
    return profile, BoundedStage(stage, Pool(), stage.root, stage.root, (info.st_dev, info.st_ino))


def test_create_process_container_refuses_unallowlisted_profile_argv_and_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, bounded = _bounded_stage(tmp_path)
    monkeypatch.setattr("subprocess.run", _forbidden_engine)
    process_profile = QualifiedProcessProfile("smoke", (OK_CMD,))
    with pytest.raises(ProcessProfileNotAllowlisted):
        profile.create_process_container(
            bounded,
            OK_CMD,
            cwd=".",
            process_profile=SimpleNamespace(profile_id="smoke"),  # type: ignore[arg-type]
            process_id="a" * 32,
        )
    with pytest.raises(ProcessCommandNotAllowlisted):
        profile.create_process_container(
            bounded,
            OTHER_CMD,
            cwd=".",
            process_profile=process_profile,
            process_id="a" * 32,
        )
    with pytest.raises(ProcessCwdInvalid):
        profile.create_process_container(
            bounded,
            OK_CMD,
            cwd="/etc",
            process_profile=process_profile,
            process_id="a" * 32,
        )
    with pytest.raises(WorkspaceUnavailable, match="process identity"):
        profile.create_process_container(
            bounded,
            OK_CMD,
            cwd=".",
            process_profile=process_profile,
            process_id="short",
        )


def test_verify_created_process_uses_qualified_image_workdir_and_process_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, bounded = _bounded_stage(tmp_path)
    process_profile = QualifiedProcessProfile("smoke", (OK_CMD,))
    prepared = PreparedProcessContainer(
        "c" * 64,
        "slavikai-workspace-" + "a" * 32,
        bounded,
        "a" * 32,
        OK_CMD,
        "sub",
        "/workspace/sub",
        process_profile.profile_id,
        process_profile.revision,
        profile.revision,
    )
    calls: list[tuple[object, ...]] = []

    def fake_verify(
        self: RootlessPodmanProfile,
        candidate: PreparedProcessContainer,
        *,
        profile_revision: str | None,
        image: str,
        command: list[str],
        working_dir: str = "/workspace",
        process_id: str | None = None,
    ) -> None:
        calls.append((candidate, profile_revision, image, command, working_dir, process_id))

    monkeypatch.setattr(RootlessPodmanProfile, "_verify_created", fake_verify)
    profile.verify_created_process(prepared)
    assert calls == [
        (
            prepared,
            profile.revision,
            QUALIFIED_PYTHON_IMAGE,
            list(OK_CMD),
            "/workspace/sub",
            "a" * 32,
        )
    ]


def _process_record(
    *,
    prepared: PreparedProcessContainer,
    status: str,
    running: bool,
    pid: int,
) -> dict[str, object]:
    return {
        "Id": prepared.container_id,
        "Name": prepared.name,
        "Config": {
            "Labels": {
                "slavikai.workspace.operation": prepared.name,
                "slavikai.process.id": prepared.process_id,
            }
        },
        "State": {"Status": status, "Running": running, "Pid": pid},
    }


def _prepared_for_identity(
    tmp_path: Path,
) -> tuple[RootlessPodmanProfile, PreparedProcessContainer]:
    profile, bounded = _bounded_stage(tmp_path)
    process_profile = QualifiedProcessProfile("smoke", (OK_CMD,))
    return profile, PreparedProcessContainer(
        "c" * 64,
        "slavikai-workspace-" + "a" * 32,
        bounded,
        "a" * 32,
        OK_CMD,
        ".",
        "/workspace",
        process_profile.profile_id,
        process_profile.revision,
        profile.revision,
    )


def _fake_proc_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pid: int,
    cgroup_path: str,
    start_ticks: int = 4242,
) -> None:
    root = tmp_path / "proc"
    proc = root / str(pid)
    proc.mkdir(parents=True)
    fields = " ".join(["0"] * 18)
    (proc / "stat").write_text(f"{pid} (python) S {fields} {start_ticks}\n")
    (proc / "cgroup").write_text(f"0::{cgroup_path}\n")
    monkeypatch.setattr("core.rootless_podman._PROC_ROOT", root)


def _container_scope(container_id: str) -> str:
    return f"/user.slice/user-1000.slice/user@1000.service/user.slice/libpod-{container_id}.scope"


def test_running_identity_reads_owner_bound_proc_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, prepared = _prepared_for_identity(tmp_path)
    pid = 4242
    scope = _container_scope(prepared.container_id)
    _fake_proc_identity(tmp_path, monkeypatch, pid=pid, cgroup_path=scope)
    record = _process_record(prepared=prepared, status="running", running=True, pid=pid)
    calls: list[list[str]] = []

    def control(self: RootlessPodmanProfile, args: list[str]) -> list[dict[str, object]]:
        calls.append(list(args))
        return [record]

    monkeypatch.setattr(RootlessPodmanProfile, "json_control", control)
    identity = profile.running_identity(prepared)
    assert identity.container_id == prepared.container_id
    assert identity.container_name == prepared.name
    assert identity.engine_revision == profile.revision
    assert identity.host_pid == pid
    assert identity.start_ticks == 4242
    assert identity.cgroup_path == scope
    assert calls == [["inspect", prepared.container_id], ["inspect", prepared.container_id]]

    for status, running, pid_value in (
        ("created", False, 0),
        ("exited", False, 0),
        ("running", True, 0),
    ):
        monkeypatch.setattr(
            RootlessPodmanProfile,
            "json_control",
            lambda self, args, s=status, r=running, p=pid_value: [
                _process_record(prepared=prepared, status=s, running=r, pid=p)
            ],
        )
        with pytest.raises(WorkspaceUnavailable, match="not running"):
            profile.running_identity(prepared)


def test_running_identity_rejects_cgroup_of_another_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, prepared = _prepared_for_identity(tmp_path)
    pid = 4242
    _fake_proc_identity(
        tmp_path,
        monkeypatch,
        pid=pid,
        cgroup_path=_container_scope("d" * 64),
    )
    record = _process_record(prepared=prepared, status="running", running=True, pid=pid)
    monkeypatch.setattr(RootlessPodmanProfile, "json_control", lambda self, args: [record])
    with pytest.raises(WorkspaceUnavailable, match="cgroup mismatch"):
        profile.running_identity(prepared)


def test_running_identity_rejects_reused_pid_when_container_exited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, prepared = _prepared_for_identity(tmp_path)
    pid = 4242
    _fake_proc_identity(
        tmp_path,
        monkeypatch,
        pid=pid,
        cgroup_path=_container_scope(prepared.container_id),
    )
    running = _process_record(prepared=prepared, status="running", running=True, pid=pid)
    exited = _process_record(prepared=prepared, status="exited", running=False, pid=0)
    calls: list[list[str]] = []

    def control(self: RootlessPodmanProfile, args: list[str]) -> list[dict[str, object]]:
        calls.append(list(args))
        return [running] if len(calls) == 1 else [exited]

    monkeypatch.setattr(RootlessPodmanProfile, "json_control", control)
    with pytest.raises(WorkspaceUnavailable, match="identity changed"):
        profile.running_identity(prepared)
    assert calls == [["inspect", prepared.container_id], ["inspect", prepared.container_id]]


def test_stop_owned_confirms_engine_stop_and_returns_typed_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, prepared = _prepared_for_identity(tmp_path)
    running = _process_record(prepared=prepared, status="running", running=True, pid=4242)
    exited = _process_record(prepared=prepared, status="exited", running=False, pid=0)
    calls: list[list[str]] = []
    import json

    def control(
        self: RootlessPodmanProfile, args: list[str], *, timeout: float = 15
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append(list(args))
        if args[0] == "inspect":
            payload = json.dumps([running if len(calls) == 1 else exited]).encode()
            return subprocess.CompletedProcess(args, 0, payload, b"")
        if args[0] == "stop":
            return subprocess.CompletedProcess(args, 0, b"", b"")
        raise AssertionError(f"unexpected engine call: {args}")

    monkeypatch.setattr(RootlessPodmanProfile, "control", control)
    assert profile.stop_owned(prepared) is True
    assert [args[0] for args in calls] == ["inspect", "stop", "inspect"]
    assert calls[1] == ["stop", "--time", "1", prepared.container_id]

    def failed_stop(
        self: RootlessPodmanProfile, args: list[str], *, timeout: float = 15
    ) -> subprocess.CompletedProcess[bytes]:
        if args[0] == "inspect":
            payload = json.dumps([running]).encode()
            return subprocess.CompletedProcess(args, 0, payload, b"")
        if args[0] == "stop":
            return subprocess.CompletedProcess(args, 1, b"", b"stop failed")
        raise AssertionError(f"unexpected engine call: {args}")

    monkeypatch.setattr(RootlessPodmanProfile, "control", failed_stop)
    assert profile.stop_owned(prepared) is False

    def warned_stop(
        self: RootlessPodmanProfile, args: list[str], *, timeout: float = 15
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append(list(args))
        if args[0] == "inspect":
            payload = json.dumps([running if len(calls) == 1 else exited]).encode()
            return subprocess.CompletedProcess(args, 0, payload, b"")
        if args[0] == "stop":
            return subprocess.CompletedProcess(
                args,
                0,
                b"",
                b'level=warning msg="StopSignal SIGTERM failed to stop container; '
                b'resorting to SIGKILL"',
            )
        raise AssertionError(f"unexpected engine call: {args}")

    calls.clear()
    monkeypatch.setattr(RootlessPodmanProfile, "control", warned_stop)
    assert profile.stop_owned(prepared) is True
    assert [args[0] for args in calls] == ["inspect", "stop", "inspect"]

    def still_running_stop(
        self: RootlessPodmanProfile, args: list[str], *, timeout: float = 15
    ) -> subprocess.CompletedProcess[bytes]:
        if args[0] == "inspect":
            payload = json.dumps([running]).encode()
            return subprocess.CompletedProcess(args, 0, payload, b"")
        if args[0] == "stop":
            return subprocess.CompletedProcess(args, 0, b"", b"")
        raise AssertionError(f"unexpected engine call: {args}")

    monkeypatch.setattr(RootlessPodmanProfile, "control", still_running_stop)
    assert profile.stop_owned(prepared) is False


# --- executor lifecycle through the fake engine -----------------------------


def _executor_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[
    ManagedWorkspace,
    RootlessPodmanProfile,
    _RecordingPool,
    RootlessProcessExecutor,
    QualifiedProcessProfile,
    object,
]:
    profile = _engine_profile(tmp_path)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda self: None)
    workspace = _workspace(tmp_path)
    (workspace.root / "sub").mkdir()
    pool = _RecordingPool(profile)
    process_profile = QualifiedProcessProfile("smoke", (OK_CMD, EXIT7_CMD, SLEEP_CMD))
    executor = RootlessProcessExecutor(
        profile, workspace, _limits(), 1024, profiles=(process_profile,), staging_pool=pool
    )
    return (
        workspace,
        profile,
        pool,
        executor,
        process_profile,
        WorkspaceAccess(workspace, "alice", "chat-a", "env-rev").bind(),
    )


def _stub_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    *,
    attached: object,
    finished_exit: int | None = 7,
    stop: bool = True,
    remove: bool = True,
    popen_fault: BaseException | None = None,
) -> dict[str, list[str]]:
    events: dict[str, list[str]] = {"calls": []}
    monkeypatch.setattr(RootlessPodmanProfile, "create_process_container", _fake_create)
    monkeypatch.setattr(
        RootlessPodmanProfile, "verify_created_process", lambda self, prepared: None
    )
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "running_identity",
        lambda self, prepared: EngineProcessIdentity(
            prepared.container_id,
            prepared.name,
            self.revision,
            host_pid=1234,
            start_ticks=5678,
            cgroup_path="/user.slice/libpod.scope",
        ),
    )
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "finished_exit",
        lambda self, prepared, *, cli_returncode: finished_exit,
    )

    def stop_owned(self: RootlessPodmanProfile, prepared: PreparedProcessContainer) -> bool:
        events["calls"].append("stop")
        return stop

    def remove_owned(self: RootlessPodmanProfile, prepared: PreparedProcessContainer) -> bool:
        events["calls"].append("remove")
        return remove

    monkeypatch.setattr(RootlessPodmanProfile, "stop_owned", stop_owned)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", remove_owned)

    def popen(*args: object, **kwargs: object) -> object:
        if popen_fault is not None:
            raise popen_fault
        return _FakeProc()

    monkeypatch.setattr("subprocess.Popen", popen)
    monkeypatch.setattr(
        "core.workspace_process_execution._collect", lambda *args, **kwargs: attached
    )
    return events


def _process_inspect_record(
    profile: RootlessPodmanProfile, prepared: PreparedProcessContainer
) -> dict[str, object]:
    return {
        "Id": prepared.container_id,
        "Name": prepared.name,
        "Image": QUALIFIED_PYTHON_IMAGE,
        "OCIRuntime": "runc",
        "State": {"Status": "created", "Running": False, "Pid": 0},
        "Config": {
            "WorkingDir": prepared.working_dir,
            "User": f"{profile.uid}:{profile.gid}",
            "Cmd": list(prepared.argv),
            "Tty": False,
            "OpenStdin": False,
            "AttachStdin": False,
            "Entrypoint": None,
            "Volumes": None,
            "Labels": {
                "slavikai.workspace.operation": prepared.name,
                "slavikai.process.id": prepared.process_id,
            },
            "Env": [
                "PATH=/usr/local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "container=podman",
                "GPG_KEY=7169605F62C751356D054A26A821E680E5FA6305",
                "PYTHON_VERSION=3.12.16",
                "PYTHON_SHA256=b5796915dc45ff745cfb4e990a7e7c93d6f546328a102ce31448d69ebc37575c",
                "LANG=C.UTF-8",
                "HOME=/tmp/home",
            ],
        },
        "HostConfig": {
            "NetworkMode": "none",
            "PortBindings": {},
            "PublishAllPorts": False,
            "Privileged": False,
            "ReadonlyRootfs": True,
            "PidMode": "private",
            "IpcMode": "private",
            "UTSMode": "private",
            "CgroupMode": "private",
            "UsernsMode": "private",
            "Devices": [],
            "CapAdd": [],
            "CapDrop": list(CAP_DROP),
            "GroupAdd": [],
            "VolumesFrom": None,
            "Links": None,
            "Memory": 268435456,
            "PidsLimit": 64,
            "SecurityOpt": ["no-new-privileges"],
            "RestartPolicy": {"Name": "no", "MaximumRetryCount": 0},
            "AutoRemove": False,
            "LogConfig": {"Type": "none"},
            "Tmpfs": {"/tmp": "rw,nosuid,nodev,noexec,size=32m,rprivate,tmpcopyup"},
        },
        "Mounts": [
            {
                "Type": "bind",
                "Source": str(prepared.bounded.engine_root),
                "Destination": "/workspace",
                "RW": True,
                "Propagation": "rprivate",
                "Options": ["nosuid", "nodev", "rbind"],
            }
        ],
        "EffectiveCaps": None,
        "BoundingCaps": None,
    }


def test_create_process_container_builds_qualified_argv_and_verifies_effective_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, bounded = _bounded_stage(tmp_path)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda self: None)
    process_profile = QualifiedProcessProfile("smoke", (OK_CMD,))
    process_id = "a" * 32
    container_id = "c" * 64
    name = f"slavikai-workspace-{process_id}"
    expected_prepared = PreparedProcessContainer(
        container_id,
        name,
        bounded,
        process_id,
        OK_CMD,
        "sub",
        "/workspace/sub",
        process_profile.profile_id,
        process_profile.revision,
        profile.revision,
    )
    record = _process_inspect_record(profile, expected_prepared)
    calls: list[list[str]] = []

    def control(
        self: RootlessPodmanProfile, args: list[str], *, timeout: float = 15
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append(list(args))
        if args[0] == "create":
            return subprocess.CompletedProcess(args, 0, (container_id + "\n").encode(), b"")
        if args[0] == "inspect":
            return subprocess.CompletedProcess(args, 0, json.dumps([record]).encode(), b"")
        raise AssertionError(f"unexpected engine call: {args}")

    monkeypatch.setattr(RootlessPodmanProfile, "control", control)
    prepared = profile.create_process_container(
        bounded,
        OK_CMD,
        cwd="sub",
        process_profile=process_profile,
        process_id=process_id,
    )
    assert prepared == expected_prepared
    assert len(calls) == 2
    assert calls[0] == [
        "create",
        "--name",
        name,
        "--label",
        f"slavikai.workspace.operation={name}",
        "--label",
        f"slavikai.process.id={process_id}",
        "--pull=never",
        "--log-driver=none",
        "--network=none",
        "--pid=private",
        "--ipc=private",
        "--uts=private",
        "--userns=keep-id",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=32m",
        "--pids-limit=64",
        "--memory=256m",
        "--workdir=/workspace/sub",
        "--env=HOME=/tmp/home",
        "--http-proxy=false",
        "--image-volume=ignore",
        "--mount",
        f"type=bind,src={bounded.engine_root},dst=/workspace,rw,nosuid,nodev",
        QUALIFIED_PYTHON_IMAGE,
        *OK_CMD,
    ]
    assert calls[1] == ["inspect", container_id]


def test_create_process_container_discards_container_when_effective_spec_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, bounded = _bounded_stage(tmp_path)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda self: None)
    process_profile = QualifiedProcessProfile("smoke", (OK_CMD,))
    process_id = "b" * 32
    container_id = "d" * 64
    expected = PreparedProcessContainer(
        container_id,
        f"slavikai-workspace-{process_id}",
        bounded,
        process_id,
        OK_CMD,
        ".",
        "/workspace",
        process_profile.profile_id,
        process_profile.revision,
        profile.revision,
    )
    record = _process_inspect_record(profile, expected)
    host = record["HostConfig"]
    assert isinstance(host, dict)
    host["ReadonlyRootfs"] = False
    calls: list[list[str]] = []

    def control(
        self: RootlessPodmanProfile, args: list[str], *, timeout: float = 15
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append(list(args))
        if args[0] == "create":
            return subprocess.CompletedProcess(args, 0, (container_id + "\n").encode(), b"")
        if args[0] == "inspect":
            return subprocess.CompletedProcess(args, 0, json.dumps([record]).encode(), b"")
        if args[0] == "rm":
            return subprocess.CompletedProcess(args, 0, b"", b"")
        raise AssertionError(f"unexpected engine call: {args}")

    monkeypatch.setattr(RootlessPodmanProfile, "control", control)
    with pytest.raises(WorkspaceUnavailable, match="differs from qualified profile"):
        profile.create_process_container(
            bounded,
            OK_CMD,
            cwd=".",
            process_profile=process_profile,
            process_id=process_id,
        )
    assert [args[0] for args in calls] == ["create", "inspect", "rm"]
    assert calls[-1] == ["rm", "--force", "--time=1", "--ignore", container_id]


def test_verify_created_process_accepts_and_rejects_effective_spec_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, prepared = _prepared_for_identity(tmp_path)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda self: None)
    valid = _process_inspect_record(profile, prepared)
    calls: list[list[str]] = []
    active: dict[str, object] = {"record": valid}

    def control(
        self: RootlessPodmanProfile, args: list[str], *, timeout: float = 15
    ) -> subprocess.CompletedProcess[bytes]:
        calls.append(list(args))
        return subprocess.CompletedProcess(args, 0, json.dumps([active["record"]]).encode(), b"")

    monkeypatch.setattr(RootlessPodmanProfile, "control", control)
    profile.verify_created_process(prepared)
    assert calls == [["inspect", prepared.container_id]]

    def mutated(path: tuple[str | int, ...], value: object) -> dict[str, object]:
        candidate: object = json.loads(json.dumps(valid))
        target = candidate
        for key in path[:-1]:
            target = target[key]  # type: ignore[index]
        target[path[-1]] = value  # type: ignore[index]
        assert isinstance(candidate, dict)
        return candidate

    cases = [
        ("working_dir", mutated(("Config", "WorkingDir"), "/workspace/other")),
        ("process_label", mutated(("Config", "Labels", "slavikai.process.id"), "b" * 32)),
        ("cmd", mutated(("Config", "Cmd"), list(OTHER_CMD))),
        ("image", mutated(("Image",), QUALIFIED_COMMAND_IMAGE)),
        ("read_only", mutated(("HostConfig", "ReadonlyRootfs"), False)),
        ("network", mutated(("HostConfig", "NetworkMode"), "bridge")),
        ("cap_add", mutated(("HostConfig", "CapAdd"), ["NET_RAW"])),
        ("cap_drop_extra", mutated(("HostConfig", "CapDrop"), [*CAP_DROP, "CAP_SYS_ADMIN"])),
        ("cap_drop_missing", mutated(("HostConfig", "CapDrop"), CAP_DROP[:-1])),
        ("mount", mutated(("Mounts", 0, "Source"), str(tmp_path))),
    ]
    for name, record in cases:
        active["record"] = record
        with pytest.raises(WorkspaceUnavailable, match="differs from qualified profile"):
            profile.verify_created_process(prepared)
        assert calls[-1] == ["inspect", prepared.container_id], name


def test_running_identity_uses_prepared_profile_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, prepared = _prepared_for_identity(tmp_path)
    profile = replace(profile, command_revision="command-rev")
    prepared = replace(prepared, profile_revision="command-rev")
    pid = 4242
    _fake_proc_identity(
        tmp_path,
        monkeypatch,
        pid=pid,
        cgroup_path=_container_scope(prepared.container_id),
    )
    record = _process_record(prepared=prepared, status="running", running=True, pid=pid)
    monkeypatch.setattr(RootlessPodmanProfile, "json_control", lambda self, args: [record])
    identity = profile.running_identity(prepared)
    assert identity.engine_revision == "command-rev"


def test_execute_process_happy_path_returns_handle_and_releases_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, profile, pool, executor, process_profile, binding = _executor_fixture(
        tmp_path, monkeypatch
    )
    from core.workspace_process_execution import _AttachedCapture

    events = _stub_lifecycle(
        monkeypatch, attached=_AttachedCapture(b"out", b"err", 7, None), finished_exit=7
    )
    outcome = executor.execute_process(
        binding, EXIT7_CMD, process_profile=process_profile, cwd="sub", timeout=30
    )
    assert events["calls"] == ["remove"]
    assert outcome.state == "exited"
    assert outcome.exit_code == 7
    assert outcome.signal is None
    assert outcome.stdout == b"out"
    assert outcome.stderr == b"err"
    assert outcome.execution_started is True
    assert outcome.reason_code is None
    assert outcome.publication == "none"
    assert outcome.retained_stage is None
    assert outcome.process_id is not None and len(outcome.process_id) == 32
    handle = outcome.handle
    assert isinstance(handle, ProcessHandle)
    assert handle.process_id == outcome.process_id
    assert handle.principal_id == "alice"
    assert handle.session_id == "chat-a"
    assert handle.workspace_id == workspace._workspace_id
    assert handle.workspace_revision == binding.revision
    assert handle.environment_revision == "env-rev"
    assert handle.argv_sha256 == argv_sha256(EXIT7_CMD)
    assert handle.cwd == "sub"
    assert handle.state == "exited"
    assert handle.exit_code == 7
    assert handle.signal is None
    assert handle.started_at and handle.finished_at
    assert handle.started_monotonic > 0
    assert handle.finished_monotonic >= handle.started_monotonic
    assert handle.deadline_monotonic == pytest.approx(handle.started_monotonic + 30, abs=0.001)
    assert handle.process_profile_id == "smoke"
    assert handle.process_profile_revision == process_profile.revision
    assert handle.engine_identity.container_id == "c" * 64
    assert handle.engine_identity.container_name == f"slavikai-workspace-{outcome.process_id}"
    assert handle.engine_identity.engine_revision == profile.revision
    assert handle.engine_identity.host_pid == 1234
    assert handle.engine_identity.start_ticks == 5678
    assert handle.engine_identity.cgroup_path == "/user.slice/libpod.scope"
    assert len(pool.released_unpublished) == 1
    assert pool.released_unpublished[0].stage._state == "settled"
    assert pool.released_unstarted == []


def test_execute_process_timeout_budget_includes_identity_polling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _workspace_, _profile, pool, executor, process_profile, binding = _executor_fixture(
        tmp_path, monkeypatch
    )
    from core.workspace_process_execution import _AttachedCapture

    _stub_lifecycle(
        monkeypatch,
        attached=_AttachedCapture(b"", b"", None, "workspace_process_timeout"),
        finished_exit=None,
        stop=True,
        remove=True,
    )

    def slow_identity(
        self: RootlessPodmanProfile, prepared: PreparedProcessContainer
    ) -> EngineProcessIdentity:
        time.sleep(0.08)
        raise ValueError("identity not ready")

    monkeypatch.setattr(RootlessPodmanProfile, "running_identity", slow_identity)
    collected: dict[str, float] = {}

    def fake_collect(
        process: object,
        *,
        timeout: float,
        limit: int,
        capture: object = None,
    ) -> _AttachedCapture:
        collected["timeout"] = timeout
        return _AttachedCapture(b"", b"", None, "workspace_process_timeout")

    monkeypatch.setattr("core.workspace_process_execution._collect", fake_collect)
    outcome = executor.execute_process(
        binding, OK_CMD, process_profile=process_profile, timeout=0.05
    )
    assert collected["timeout"] == 0.0
    assert outcome.state == "timed_out"
    assert outcome.reason_code == "workspace_process_timeout"
    assert outcome.handle is not None
    assert outcome.handle.state == "timed_out"
    assert outcome.handle.deadline_monotonic == pytest.approx(
        outcome.handle.started_monotonic + 0.05, abs=0.001
    )
    assert len(pool.released_unpublished) == 1


def test_execute_process_timeout_stops_real_container_then_removes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _workspace_, _profile, pool, executor, process_profile, binding = _executor_fixture(
        tmp_path, monkeypatch
    )
    from core.workspace_process_execution import _AttachedCapture

    events = _stub_lifecycle(
        monkeypatch,
        attached=_AttachedCapture(b"", b"", None, "workspace_process_timeout"),
        finished_exit=None,
        stop=True,
        remove=True,
    )
    outcome = executor.execute_process(
        binding, SLEEP_CMD, process_profile=process_profile, timeout=1
    )
    assert events["calls"] == ["stop", "remove"]
    assert outcome.state == "timed_out"
    assert outcome.reason_code == "workspace_process_timeout"
    assert outcome.execution_started is True
    assert outcome.exit_code is None
    assert outcome.publication == "none"
    assert outcome.retained_stage is None
    assert outcome.handle is not None and outcome.handle.state == "timed_out"
    assert len(pool.released_unpublished) == 1
    assert pool.released_unpublished[0].stage._state == "settled"


def test_execute_process_timeout_with_unconfirmed_removal_is_unknown_and_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _workspace_, _profile, pool, executor, process_profile, binding = _executor_fixture(
        tmp_path, monkeypatch
    )
    from core.workspace_process_execution import _AttachedCapture

    events = _stub_lifecycle(
        monkeypatch,
        attached=_AttachedCapture(b"", b"", None, "workspace_process_timeout"),
        finished_exit=None,
        stop=False,
        remove=False,
    )
    outcome = executor.execute_process(
        binding, SLEEP_CMD, process_profile=process_profile, timeout=1
    )
    assert events["calls"] == ["stop", "remove"]
    assert outcome.state == "unknown"
    assert outcome.reason_code == "workspace_process_timeout"
    assert outcome.publication == "retained"
    assert outcome.retained_stage is not None
    assert outcome.container_id == "c" * 64
    assert outcome.retained_operation == f"slavikai-workspace-{outcome.process_id}"
    assert outcome.handle is not None and outcome.handle.state == "unknown"
    assert pool.released_unpublished == []


def test_execute_process_timeout_without_confirmed_stop_is_unknown_and_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _workspace_, _profile, pool, executor, process_profile, binding = _executor_fixture(
        tmp_path, monkeypatch
    )
    from core.workspace_process_execution import _AttachedCapture

    events = _stub_lifecycle(
        monkeypatch,
        attached=_AttachedCapture(b"", b"", None, "workspace_process_timeout"),
        finished_exit=None,
        stop=False,
        remove=True,
    )
    outcome = executor.execute_process(
        binding, SLEEP_CMD, process_profile=process_profile, timeout=1
    )
    assert events["calls"] == ["stop", "remove"]
    assert outcome.state == "unknown"
    assert outcome.reason_code == "workspace_process_timeout"
    assert outcome.execution_started is True
    assert outcome.publication == "retained"
    assert outcome.retained_stage is not None
    assert outcome.container_id is None
    assert outcome.retained_operation is None
    assert outcome.handle is not None and outcome.handle.state == "unknown"
    assert pool.released_unpublished == []


def test_execute_process_normal_exit_with_unconfirmed_removal_is_unknown_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _workspace_, _profile, pool, executor, process_profile, binding = _executor_fixture(
        tmp_path, monkeypatch
    )
    from core.workspace_process_execution import _AttachedCapture

    _stub_lifecycle(
        monkeypatch,
        attached=_AttachedCapture(b"out", b"", 0, None),
        finished_exit=0,
        stop=True,
        remove=False,
    )
    outcome = executor.execute_process(binding, OK_CMD, process_profile=process_profile, timeout=5)
    assert outcome.state == "unknown"
    assert outcome.reason_code == "workspace_settlement_unknown"
    assert outcome.publication == "retained"
    assert outcome.exit_code is None
    assert outcome.container_id == "c" * 64
    assert outcome.handle is not None and outcome.handle.state == "unknown"


def test_execute_process_output_limit_stops_container_and_retains_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _workspace_, _profile, pool, executor, process_profile, binding = _executor_fixture(
        tmp_path, monkeypatch
    )
    from core.workspace_process_execution import _AttachedCapture

    events = _stub_lifecycle(
        monkeypatch,
        attached=_AttachedCapture(b"out", b"", None, "workspace_output_limit"),
        finished_exit=None,
        stop=True,
        remove=True,
    )
    outcome = executor.execute_process(binding, OK_CMD, process_profile=process_profile, timeout=5)
    assert events["calls"] == ["stop", "remove"]
    assert outcome.state == "unknown"
    assert outcome.reason_code == "workspace_output_limit"
    assert outcome.publication == "retained"
    assert outcome.retained_stage is not None
    assert outcome.container_id is None
    assert outcome.handle is not None and outcome.handle.state == "unknown"
    assert pool.released_unpublished == []


def test_execute_process_spawn_oserror_is_typed_refusal_and_releases_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _workspace_, _profile, pool, executor, process_profile, binding = _executor_fixture(
        tmp_path, monkeypatch
    )
    from core.workspace_process_execution import _AttachedCapture

    _stub_lifecycle(
        monkeypatch,
        attached=_AttachedCapture(b"", b"", None, "workspace_transport_unknown"),
        finished_exit=None,
        remove=True,
        popen_fault=OSError("no podman binary"),
    )
    outcome = executor.execute_process(binding, OK_CMD, process_profile=process_profile, timeout=5)
    assert outcome.state == "unavailable"
    assert outcome.reason_code == "sandbox_execution_unavailable"
    assert outcome.execution_started is False
    assert outcome.publication == "none"
    assert outcome.retained_stage is None
    assert outcome.handle is None
    assert len(pool.released_unstarted) == 1


def test_execute_process_admission_unconfirmed_retains_stage_with_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _workspace_, _profile, pool, executor, process_profile, binding = _executor_fixture(
        tmp_path, monkeypatch
    )

    def admission(self: RootlessPodmanProfile, *args: object, **kwargs: object) -> None:
        raise WorkspaceAdmissionUnconfirmed(
            "container removal unconfirmed",
            operation="slavikai-workspace-own",
            container_id="d" * 64,
        )

    monkeypatch.setattr(RootlessPodmanProfile, "create_process_container", admission)
    outcome = executor.execute_process(binding, OK_CMD, process_profile=process_profile, timeout=5)
    assert outcome.state == "unavailable"
    assert outcome.execution_started is False
    assert outcome.publication == "retained"
    assert outcome.retained_stage is not None
    assert outcome.retained_operation == "slavikai-workspace-own"
    assert outcome.container_id == "d" * 64
    assert outcome.handle is None
    assert pool.released_unstarted == []


# --- opt-in real rootless Podman E2E ----------------------------------------


def test_process_e2e_skip_reason_is_explicit_without_flag_or_podman(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reason = _process_e2e_skip_reason({})
    assert reason is not None and PROCESS_E2E_FLAG in reason
    env = {PROCESS_E2E_FLAG: "1"}
    if sys.platform == "linux" and os.geteuid() != 0:
        monkeypatch.setattr("os.access", lambda path, mode: False)
        missing = _process_e2e_skip_reason(env)
        assert missing is not None and "rootless Podman is unavailable" in missing


@pytest.mark.skipif(_PROCESS_E2E_SKIP is not None, reason=_PROCESS_E2E_SKIP or "")
def test_qualified_process_executor_e2e_os_refusal_and_real_stop(tmp_path: Path) -> None:
    try:
        profile, pool = qualified_e2e_state.qualify_run_with_pool()
    except (WorkspaceUnavailable, OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"rootless Podman qualification unavailable: {exc}")
    try:
        process_profile = QualifiedProcessProfile(
            "e2e-process", (EXIT7_CMD, SLEEP_CMD, RO_PROBE_CMD, OK_CMD)
        )
        parent = tmp_path / "managed"
        parent.mkdir(mode=0o700)
        workspace = ManagedWorkspace.create(parent, principal_id="e2e")
        (workspace.root / "sub").mkdir()
        executor = RootlessProcessExecutor(
            profile,
            workspace,
            WorkspaceLimits(1024, 65536, 50, 8),
            65536,
            profiles=(process_profile,),
            staging_pool=pool,
        )
        binding = WorkspaceAccess(
            workspace, "e2e", "chat-e2e", executor.environment_revision
        ).bind()

        strict = executor.execute_process(
            binding, EXIT7_CMD, process_profile=process_profile, cwd="sub", timeout=60
        )
        assert strict.state == "exited", strict
        assert strict.exit_code == 7
        assert b"out\n" in strict.stdout
        assert b"/workspace/sub\n" in strict.stdout
        assert strict.stderr == b"err"
        assert strict.publication == "none"
        assert strict.handle is not None
        assert strict.handle.cwd == "sub"
        assert strict.handle.engine_identity.container_id
        assert strict.handle.engine_identity.container_name == (
            f"slavikai-workspace-{strict.process_id}"
        )
        assert strict.handle.engine_identity.engine_revision == profile.revision
        assert pool.principal_blocked("e2e") is False

        # Write to the container read-only root is refused by the OS/kernel
        # inside the started process (EROFS), not by a Python registry check:
        # the exact command is allowlisted and execution_started is True.
        ro = executor.execute_process(
            binding, RO_PROBE_CMD, process_profile=process_profile, timeout=60
        )
        assert ro.execution_started is True
        assert ro.state == "exited"
        assert ro.exit_code != 0
        assert b"Read-only file system" in ro.stderr
        assert b"Errno 30" in ro.stderr
        assert ro.handle is not None and ro.handle.state == "exited"

        # Real STOP: a long-running process is timed out, stopped through the
        # engine with confirmation, its container is removed and the process
        # is gone; the staging slot is released after the confirmed settlement.
        started = time.monotonic()
        timed_out = executor.execute_process(
            binding, SLEEP_CMD, process_profile=process_profile, timeout=2
        )
        elapsed = time.monotonic() - started
        assert elapsed < 30
        assert timed_out.state == "timed_out", timed_out
        assert timed_out.reason_code == "workspace_process_timeout"
        assert timed_out.execution_started is True
        assert timed_out.publication == "none"
        assert timed_out.handle is not None and timed_out.handle.state == "timed_out"
        identity = timed_out.handle.engine_identity
        assert identity.host_pid is not None and identity.host_pid > 0
        assert identity.start_ticks is not None and identity.start_ticks > 0
        assert identity.cgroup_path is not None and identity.cgroup_path.startswith("/")
        assert not Path(f"/proc/{identity.host_pid}").exists()
        assert pool.principal_blocked("e2e") is False

        # One unique process_id and one container per run; no leftovers.
        first = executor.execute_process(
            binding, OK_CMD, process_profile=process_profile, timeout=60
        )
        second = executor.execute_process(
            binding, OK_CMD, process_profile=process_profile, timeout=60
        )
        assert first.state == second.state == "exited"
        assert first.process_id and second.process_id
        assert first.process_id != second.process_id
        assert first.handle is not None and second.handle is not None
        assert (
            first.handle.engine_identity.container_name
            != second.handle.engine_identity.container_name
        )
        listing = profile.control(["ps", "--all", "--format", "{{.Names}}"])
        assert listing.returncode == 0
        assert "slavikai-workspace-" not in listing.stdout.decode("utf-8", errors="replace")
    finally:
        try:
            pool.close()
        finally:
            qualified_e2e_state.release_run(profile.state_root)
