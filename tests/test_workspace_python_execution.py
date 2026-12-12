from __future__ import annotations

import os

import pytest

from core.managed_workspace import ManagedWorkspace, WorkspaceLimits
from core.rootless_podman import RootlessPodmanProfile
from core.workspace_python_execution import RootlessPythonExecutor


def test_stale_workspace_refuses_before_any_engine_command(tmp_path, monkeypatch):
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('original')")
    binding = owner.bind(principal_id="alice", session_id="chat-a")
    with owner.mutation(binding):
        (owner.root / "script.py").write_text("print('replacement')")
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "not-a-proof", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), max_output_bytes=1024
    )
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("stale workspace must not contact engine")

    monkeypatch.setattr("subprocess.run", forbidden)
    monkeypatch.setattr("subprocess.Popen", forbidden)
    result = executor.execute_python(binding, "script.py", timeout=3)
    assert result.reason_code == "workspace_conflict"
    assert result.execution_started is False
    assert result.exit_code is None
    assert result.stdout == result.stderr == b""
    assert calls == []


def test_unqualified_python_backend_refuses_before_capture_staging_or_engine(tmp_path, monkeypatch):
    """E04-T03 §9 negative: without a qualified backend the Python path must
    answer with the typed ``sandbox_execution_unavailable`` before capture
    admission, staging or the engine — exactly like ``execute_command``."""
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('original')")
    binding = owner.bind(principal_id="alice", session_id="chat-a")
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "not-a-proof", (), ())
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), max_output_bytes=1024
    )
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("an unqualified backend must not contact the engine")

    monkeypatch.setattr("subprocess.run", forbidden)
    monkeypatch.setattr("subprocess.Popen", forbidden)
    monkeypatch.setattr(RootlessPythonExecutor, "_execute_python", forbidden)
    result = executor.execute_python(binding, "script.py", timeout=3)
    assert executor.is_available() is False
    assert result.state == "unavailable"
    assert result.reason_code == "sandbox_execution_unavailable"
    assert result.execution_started is False
    assert result.exit_code is None
    assert result.stdout == result.stderr == b""
    assert result.publication == "none"
    assert calls == []


def test_unexpected_engine_inspection_fault_cleans_own_container_without_publication(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    from core.rootless_podman import PreparedPythonContainer
    from core.rootless_staging import BoundedStage, RootlessStagePool, StagingLimits

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('original')")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat-a"),
        environment_revision="synthetic-bounded-environment",
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    pool = RootlessStagePool(profile, StagingLimits(4096, 32, 2))
    # Только fault propagation/cleanup: OS staging и engine здесь заменены boundary stubs.
    monkeypatch.setattr(
        RootlessStagePool,
        "execution_revision",
        property(lambda self: "synthetic-bounded-environment"),
    )

    def prepare(self, workspace, snapshot):
        stage = workspace.stage(snapshot)
        info = stage.root.stat()
        return BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))

    monkeypatch.setattr(RootlessStagePool, "prepare", prepare)
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), max_output_bytes=1024, staging_pool=pool
    )
    prepared_containers = []
    removed = []

    def create(self, stage, script):
        prepared = PreparedPythonContainer(
            "synthetic-cid", "synthetic-own", stage, script, "revision"
        )
        prepared_containers.append(prepared)
        return prepared

    def inspect_fault(self, prepared):
        raise RuntimeError("synthetic control decoding fault")

    def remove(self, prepared):
        removed.append(prepared.container_id)
        return True

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", inspect_fault)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", remove)
    result = executor.execute_python(binding, "script.py", timeout=3)
    assert result.state == "unavailable"
    assert result.execution_started is False
    assert result.exit_code is None
    assert result.publication == "retained"
    assert result.reason_code == "workspace_transport_unknown"
    assert removed == ["synthetic-cid"]
    assert (owner.root / "script.py").read_text() == "print('original')"
    import pytest

    from shared.workspace_binding import WorkspaceUnavailable

    with pytest.raises(WorkspaceUnavailable):
        with prepared_containers[0].stage.publication():
            pytest.fail("unknown stage must not publish")


@pytest.mark.parametrize("intent_fault", ["raise", "missing"])
def test_capture_intent_failure_prevents_start_and_cleans_prepared_container(
    tmp_path, monkeypatch, intent_fault
):
    from dataclasses import replace

    import pytest

    from core.rootless_podman import PreparedPythonContainer
    from core.rootless_staging import BoundedStage, RootlessStagePool, StagingLimits
    from core.task_run_storage import TaskRunStore
    from shared.task_run import RunScope, RunState, TransitionAuthority
    from shared.tool_capture import CaptureBinding, ToolCaptureContext, ToolCaptureFault

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('synthetic')")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat"), environment_revision="environment"
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    pool = RootlessStagePool(profile, StagingLimits(4096, 32, 1))
    monkeypatch.setattr(
        RootlessStagePool, "execution_revision", property(lambda self: "environment")
    )

    def prepare(self, workspace, snapshot):
        stage = workspace.stage(snapshot)
        info = stage.root.stat()
        return BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))

    monkeypatch.setattr(RootlessStagePool, "prepare", prepare)
    monkeypatch.setattr(RootlessStagePool, "check_stage", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    checked = []
    removed = []
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "create_python_container",
        lambda self, stage, script: PreparedPythonContainer(
            "own", "own", stage, script, "revision"
        ),
    )
    monkeypatch.setattr(
        RootlessPodmanProfile, "verify_created", lambda *args: checked.append("effective-spec")
    )
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "remove_owned",
        lambda self, prepared: removed.append(prepared.container_id) or True,
    )
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "chat")
    admitted = store.admit(
        scope, request_key="key", goal="synthetic", mode="auto", request_fingerprint="e" * 64
    )
    run = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )

    def fail_intent(*args, **kwargs):
        assert checked == ["effective-spec"]
        if intent_fault == "raise":
            raise OSError("synthetic intent write fault")
        return None

    monkeypatch.setattr(store, "begin_tool_operation", fail_intent)
    monkeypatch.setattr(
        "subprocess.Popen", lambda *args, **kwargs: pytest.fail("intent failure must prevent start")
    )
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), 1024, pool
    )
    with pytest.raises(ToolCaptureFault, match="intent_"):
        executor.execute_python(
            binding,
            "script.py",
            timeout=3,
            capture=ToolCaptureContext(CaptureBinding(store, run), "label"),
        )
    assert removed == ["own"]


@pytest.mark.parametrize("principal,session", [("bob", "chat"), ("alice", "other-chat")])
def test_foreign_capture_binding_refuses_before_any_engine_command(
    tmp_path, monkeypatch, principal, session
):
    from core.task_run_storage import TaskRunStore
    from shared.task_run import RunScope, RunState, TransitionAuthority
    from shared.tool_capture import CaptureBinding, ToolCaptureContext, ToolCaptureFault

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope(principal, session)
    admitted = store.admit(
        scope, request_key="key", goal="synthetic", mode="auto", request_fingerprint="f" * 64
    )
    run = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "unqualified", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    executor = RootlessPythonExecutor(profile, owner, WorkspaceLimits(1024, 4096, 20, 8), 1024)

    def forbidden(*args, **kwargs):
        pytest.fail("foreign capture binding must not contact engine")

    monkeypatch.setattr("subprocess.run", forbidden)
    monkeypatch.setattr("subprocess.Popen", forbidden)
    with pytest.raises(ToolCaptureFault, match="scope_mismatch"):
        executor.execute_python(
            binding,
            "emit.py",
            timeout=3,
            capture=ToolCaptureContext(CaptureBinding(store, run), "label"),
        )


@pytest.mark.parametrize("cleanup_fault", ["refused", "exception"])
def test_capture_preserves_observed_child_exit_when_settlement_is_unknown(
    tmp_path, monkeypatch, cleanup_fault
):
    from dataclasses import replace
    from types import SimpleNamespace

    from core.rootless_podman import PreparedPythonContainer
    from core.rootless_staging import BoundedStage, RootlessStagePool, StagingLimits
    from core.task_run_storage import TaskRunStore
    from shared.task_run import RunScope, RunState, TransitionAuthority
    from shared.tool_capture import CaptureBinding, ToolCaptureContext

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("# synthetic; never executed on host")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat"), environment_revision="environment"
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    pool = RootlessStagePool(profile, StagingLimits(4096, 32, 1))
    monkeypatch.setattr(
        RootlessStagePool, "execution_revision", property(lambda self: "environment")
    )

    def prepare(self, workspace, snapshot):
        stage = workspace.stage(snapshot)
        info = stage.root.stat()
        return BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))

    monkeypatch.setattr(RootlessStagePool, "prepare", prepare)
    monkeypatch.setattr(RootlessStagePool, "check_stage", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", lambda *args: None)
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "create_python_container",
        lambda self, stage, script: PreparedPythonContainer(
            "own", "own", stage, script, "revision"
        ),
    )
    monkeypatch.setattr(RootlessPodmanProfile, "finished_exit", lambda *args, **kwargs: 23)

    def remove(*args):
        if cleanup_fault == "exception":
            raise OSError("synthetic cleanup fault")
        return False

    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", remove)

    def start(*args, **kwargs):
        streams = []
        for raw in (b"raw\xff\r\n", b"err\x00"):
            read_fd, write_fd = os.pipe()
            os.write(write_fd, raw)
            os.close(write_fd)
            streams.append(os.fdopen(read_fd, "rb"))
        return SimpleNamespace(
            stdout=streams[0],
            stderr=streams[1],
            returncode=23,
            poll=lambda: 23,
            wait=lambda **kwargs: 23,
        )

    monkeypatch.setattr("subprocess.Popen", start)
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "chat")
    admitted = store.admit(
        scope, request_key="key", goal="synthetic", mode="auto", request_fingerprint="a" * 64
    )
    run = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), 1024, pool
    )
    outcome = executor.execute_python(
        binding,
        "script.py",
        timeout=3,
        capture=ToolCaptureContext(CaptureBinding(store, run), "label"),
    )
    assert outcome.state == "unknown" and outcome.exit_code is None
    assert outcome.publication == "retained"
    assert outcome.capture_receipt is not None
    receipt = outcome.capture_receipt
    saved = TaskRunStore(store.path).get_tool_observation(
        scope, run.task_run_id, receipt.operation.operation_id, receipt.operation.tool_attempt_id
    )
    assert saved.observation.exit_code == 23
    assert saved.observation.capture_error == "cleanup_incomplete"
    assert saved.observation.stdout == b"raw\xff\r\n"
    assert saved.observation.stderr == b"err\x00"
    assert saved.observation.stdout_eof and saved.observation.stderr_eof
    assert store.get(scope, run.task_run_id) == run


def test_settlement_failure_after_start_is_unknown_not_never_started(tmp_path, monkeypatch):
    """E04-T03 fix-pass #1 (DOT FINDING 09:01): ``WorkspaceUnavailable``
    from ``stage.mark_settled()`` leaves the runner after the process
    started — the outcome must stay unknown, never a typed "never
    started". The process output is preserved; nothing is published."""
    from dataclasses import replace
    from types import SimpleNamespace

    from core.managed_workspace import WorkspaceStage
    from core.rootless_podman import PreparedPythonContainer
    from core.rootless_staging import BoundedStage, RootlessStagePool, StagingLimits
    from shared.workspace_binding import WorkspaceUnavailable

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("# synthetic; never executed on host")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat"), environment_revision="environment"
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    pool = RootlessStagePool(profile, StagingLimits(4096, 32, 1))
    monkeypatch.setattr(
        RootlessStagePool, "execution_revision", property(lambda self: "environment")
    )

    def prepare(self, workspace, snapshot):
        stage = workspace.stage(snapshot)
        info = stage.root.stat()
        return BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))

    monkeypatch.setattr(RootlessStagePool, "prepare", prepare)
    monkeypatch.setattr(RootlessStagePool, "check_stage", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", lambda *args: None)
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "create_python_container",
        lambda self, stage, script: PreparedPythonContainer(
            "own", "own", stage, script, "revision"
        ),
    )
    monkeypatch.setattr(RootlessPodmanProfile, "finished_exit", lambda *args, **kwargs: 23)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", lambda *args: True)

    def settle_fault(self):
        raise WorkspaceUnavailable("workspace process outcome is not settled")

    monkeypatch.setattr(WorkspaceStage, "mark_settled", settle_fault)

    def start(*args, **kwargs):
        streams = []
        for raw in (b"raw\xff\r\n", b"err\x00"):
            read_fd, write_fd = os.pipe()
            os.write(write_fd, raw)
            os.close(write_fd)
            streams.append(os.fdopen(read_fd, "rb"))
        return SimpleNamespace(
            stdout=streams[0],
            stderr=streams[1],
            returncode=23,
            poll=lambda: 23,
            wait=lambda **kwargs: 23,
        )

    monkeypatch.setattr("subprocess.Popen", start)
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), 1024, pool
    )
    outcome = executor.execute_python(binding, "script.py", timeout=3)
    assert outcome.state == "unknown"
    assert outcome.execution_started is None
    assert outcome.exit_code is None
    assert outcome.reason_code == "workspace_settlement_unknown"
    assert outcome.publication == "retained"
    assert outcome.stdout == b"raw\xff\r\n"
    assert outcome.stderr == b"err\x00"
    assert (owner.root / "script.py").read_text() == "# synthetic; never executed on host"


def test_executor_forwards_trusted_publication_file_budget(tmp_path, monkeypatch):
    from core.workspace_python_execution import WorkspacePythonOutcome

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "not-a-proof", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), max_output_bytes=1024
    )
    seen = []

    def stub(self, bound, script, *, timeout, capture, max_files_touched, already_touched):
        seen.append((bound, script, timeout, capture, max_files_touched, already_touched))
        return WorkspacePythonOutcome("unavailable", b"", b"", None, False, "no_engine", "none")

    monkeypatch.setattr(RootlessPythonExecutor, "_execute_python", stub)
    result = executor.execute_python(
        binding,
        "script.py",
        timeout=2,
        max_files_touched=3,
        already_touched=frozenset({"prior.txt"}),
    )
    assert result.reason_code == "no_engine"
    assert seen == [(binding, "script.py", 2, None, 3, frozenset({"prior.txt"}))]


@pytest.mark.parametrize(
    "limit,expected,cleanup_fault",
    [(0, "none", False), (0, "retained", True), (1, "published", False), (1, "published", True)],
)
def test_executor_file_budget_fences_staged_publication(
    tmp_path, monkeypatch, limit, expected, cleanup_fault
):
    from dataclasses import replace
    from types import SimpleNamespace

    from core.rootless_podman import PreparedPythonContainer
    from core.rootless_staging import BoundedStage, RootlessStagePool, StagingLimits
    from core.task_run_storage import TaskRunStore
    from shared.task_run import RunScope, RunState, TransitionAuthority
    from shared.tool_capture import CaptureBinding, ToolCaptureContext

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("# before")
    (owner.root / "script.py").chmod(0o600)
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat"), environment_revision="env"
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    pool = RootlessStagePool(profile, StagingLimits(4096, 32, 1))
    monkeypatch.setattr(RootlessStagePool, "execution_revision", property(lambda self: "env"))

    def prepare(self, workspace, snapshot):
        stage = workspace.stage(snapshot)
        (stage.root / "script.py").write_text("# after")
        info = stage.root.stat()
        bounded = BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))
        self._allocations[stage.root] = bounded
        return bounded

    monkeypatch.setattr(RootlessStagePool, "prepare", prepare)
    monkeypatch.setattr(RootlessStagePool, "check_stage", lambda *args: None)

    def release(*args):
        if cleanup_fault:
            raise OSError("synthetic stage cleanup failure")

    if limit != 0:
        monkeypatch.setattr(RootlessStagePool, "release", release)
    elif cleanup_fault:
        monkeypatch.setattr("core.rootless_staging._private_directory", release)
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", lambda *args: None)
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "create_python_container",
        lambda self, stage, script: PreparedPythonContainer(
            "own", "own", stage, script, "revision"
        ),
    )
    monkeypatch.setattr(RootlessPodmanProfile, "finished_exit", lambda *args, **kwargs: 0)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", lambda *args: True)
    monkeypatch.setattr(RootlessPodmanProfile, "argv", lambda *args: ["synthetic-podman"])
    monkeypatch.setattr(RootlessPodmanProfile, "environment", lambda *args: {})

    def start(*args, **kwargs):
        streams = []
        for raw in (b"hello", b""):
            read_fd, write_fd = os.pipe()
            os.write(write_fd, raw)
            os.close(write_fd)
            streams.append(os.fdopen(read_fd, "rb"))
        return SimpleNamespace(
            stdout=streams[0],
            stderr=streams[1],
            returncode=0,
            poll=lambda: 0,
            wait=lambda **kw: 0,
        )

    monkeypatch.setattr("subprocess.Popen", start)
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), 1024, pool
    )
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "chat")
    admitted = store.admit(
        scope, request_key="run", goal="run script", mode="auto", request_fingerprint="a" * 64
    )
    running = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=admitted.version,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    outcome = executor.execute_python(
        binding,
        "script.py",
        timeout=3,
        max_files_touched=limit,
        capture=ToolCaptureContext(CaptureBinding(store, running), "call"),
    )
    assert outcome.capture_receipt is not None
    operation = outcome.capture_receipt.operation
    stored = TaskRunStore(store.path).get_tool_observation(
        scope, running.task_run_id, operation.operation_id, operation.tool_attempt_id
    )
    marker = owner.publication_marker()
    assert (marker is not None) is (expected == "published")
    assert (stored.publication is not None) is (expected == "published")
    if stored.publication is not None:
        assert marker is not None
        assert (marker.operation_id, marker.tool_attempt_id) == (
            operation.operation_id,
            operation.tool_attempt_id,
        )
        assert marker.snapshot_sha256 is not None
        assert stored.publication.snapshot_sha256 == marker.snapshot_sha256
        assert stored.publication.cleanup_warning is cleanup_fault
    assert outcome.publication == expected
    if limit == 0:
        assert bool(pool._allocations) is cleanup_fault
        assert (outcome.retained_stage is not None) is cleanup_fault
        assert outcome.cleanup_warning is cleanup_fault
        assert outcome.reason_code == "workspace_file_budget_exhausted"
        assert outcome.changed_paths is None
        assert (owner.root / "script.py").read_text() == "# before"
        assert owner.bind(principal_id="alice", session_id="chat").revision == binding.revision
    else:
        assert outcome.state == "finished" and outcome.changed_paths == frozenset({"script.py"})
        assert outcome.cleanup_warning is cleanup_fault
        assert (outcome.retained_stage is not None) is cleanup_fault
        assert (owner.root / "script.py").read_text() == "# after"


def test_directory_named_like_script_is_refused_before_stage_allocation(tmp_path, monkeypatch):
    """P2: валидация скрипта — до pool.prepare().

    Каталог ``directory.py`` проходит прежние проверки RunCodeTool
    (суффикс + exists), но не является файлом: отказ обязан случиться
    до выделения stage, иначе слот остаётся занятым и блокирует
    следующие запуски principal.
    """
    from dataclasses import replace

    from core.rootless_staging import RootlessStagePool, StagingLimits

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "directory.py").mkdir()
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat-a"),
        environment_revision="env",
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    pool = RootlessStagePool(profile, StagingLimits(4096, 32, 1))
    monkeypatch.setattr(RootlessStagePool, "execution_revision", property(lambda self: "env"))
    prepared = []
    monkeypatch.setattr(
        RootlessStagePool,
        "prepare",
        lambda self, workspace, snapshot: prepared.append(snapshot)
        or (_ for _ in ()).throw(AssertionError("prepare must not run for an invalid script")),
    )
    monkeypatch.setattr(RootlessStagePool, "check_stage", lambda *args: None)
    monkeypatch.setattr(
        "subprocess.run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("engine must not be contacted")
        ),
    )
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), 1024, pool
    )
    outcome = executor.execute_python(binding, "directory.py", timeout=3)
    assert outcome.state == "unavailable"
    assert outcome.reason_code == "workspace_unavailable"
    assert outcome.execution_started is False
    assert outcome.publication == "none"
    assert outcome.retained_stage is None
    assert prepared == []
    assert not pool._allocations


def test_failed_spawn_releases_the_staged_snapshot_instead_of_blocking_the_principal(
    tmp_path, monkeypatch
):
    """E04-T03 §6 spawn-fail: exec failed, so the staged snapshot is a copy of
    an environment in which nothing ran.

    Marking it ``unknown``/retained left the principal's staging slot occupied:
    the next run died in ``RootlessStagePool.prepare`` with 'principal has
    active or retained staging' (core/rootless_staging.py:283) while the refusal
    itself named no way to clear it. The pre-prepare validation exists for the
    same reason, so the released slot must be visible in the refusal instead.
    """
    from dataclasses import replace
    from pathlib import Path

    from core.rootless_podman import PreparedPythonContainer
    from core.rootless_staging import BoundedStage
    from shared.workspace_binding import WorkspaceConflict, WorkspaceUnavailable

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('original')")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat-a"),
        environment_revision="synthetic-bounded-environment",
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)

    class SlottedPool:
        """Staging pool contract: one live allocation per principal."""

        def __init__(self):
            self.profile = profile
            self.allocations: set[Path] = set()
            self.released: list[Path] = []

        @property
        def execution_revision(self):
            return "synthetic-bounded-environment"

        def prepare(self, workspace, snapshot):
            if self.allocations:
                raise WorkspaceConflict("principal has active or retained staging")
            stage = workspace.stage(snapshot)
            info = stage.root.stat()
            bounded = BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))
            self.allocations.add(bounded.operation_root)
            return bounded

        def check_stage(self, bounded):
            return None

        def release_unstarted(self, bounded):
            if bounded.operation_root not in self.allocations:
                raise WorkspaceUnavailable("bounded staging ownership unavailable")
            self.allocations.discard(bounded.operation_root)
            self.released.append(bounded.operation_root)

    pool = SlottedPool()
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), max_output_bytes=1024, staging_pool=pool
    )

    def create(self, stage, script):
        return PreparedPythonContainer("synthetic-cid", "synthetic-own", stage, script, "revision")

    def spawn(*args, **kwargs):
        raise FileNotFoundError("engine binary unavailable")

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", lambda *args: True)
    monkeypatch.setattr("subprocess.Popen", spawn)

    first = executor.execute_python(binding, "script.py", timeout=3)

    assert first.state == "unavailable"
    assert first.reason_code == "sandbox_execution_unavailable"
    assert first.publication == "none"
    assert first.retained_stage is None
    assert pool.released and not pool.allocations

    second = executor.execute_python(binding, "script.py", timeout=3)

    assert second.state == "unavailable"
    assert second.reason_code == "sandbox_execution_unavailable"
    assert second.publication == "none"


def test_failed_spawn_keeps_the_stage_when_container_removal_is_unconfirmed(tmp_path, monkeypatch):
    """Review finding on 3bdf8663 (P1): releasing the stage is only safe once
    the container is confirmed gone.

    When ``remove_owned`` reports an unconfirmed removal, the stage is the last
    handle to a container that may still exist, so the refusal must keep it:
    publication ``retained``, the container identity preserved, and the
    allocation untouched.
    """
    from dataclasses import replace
    from pathlib import Path

    from core.rootless_podman import PreparedPythonContainer
    from core.rootless_staging import BoundedStage
    from shared.workspace_binding import WorkspaceConflict, WorkspaceUnavailable

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('original')")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat-a"),
        environment_revision="synthetic-bounded-environment",
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)

    class SlottedPool:
        def __init__(self):
            self.profile = profile
            self.allocations: set[Path] = set()
            self.released: list[Path] = []

        @property
        def execution_revision(self):
            return "synthetic-bounded-environment"

        def prepare(self, workspace, snapshot):
            if self.allocations:
                raise WorkspaceConflict("principal has active or retained staging")
            stage = workspace.stage(snapshot)
            info = stage.root.stat()
            bounded = BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))
            self.allocations.add(bounded.operation_root)
            return bounded

        def check_stage(self, bounded):
            return None

        def release_unstarted(self, bounded):
            if bounded.operation_root not in self.allocations:
                raise WorkspaceUnavailable("bounded staging ownership unavailable")
            self.allocations.discard(bounded.operation_root)
            self.released.append(bounded.operation_root)

    pool = SlottedPool()
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), max_output_bytes=1024, staging_pool=pool
    )

    def create(self, stage, script):
        return PreparedPythonContainer("synthetic-cid", "synthetic-own", stage, script, "revision")

    def spawn(*args, **kwargs):
        raise FileNotFoundError("engine binary unavailable")

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", lambda *args: False)
    monkeypatch.setattr("subprocess.Popen", spawn)

    result = executor.execute_python(binding, "script.py", timeout=3)

    assert result.state == "unavailable"
    assert result.reason_code == "sandbox_execution_unavailable"
    assert result.publication == "retained"
    assert result.retained_stage is not None
    assert result.container_id == "synthetic-cid"
    assert pool.released == []
    assert pool.allocations


def test_prelaunch_admission_fault_releases_the_staged_snapshot(tmp_path, monkeypatch):
    """E04-T03 §6: the spawn failure was not the only refusal that leaves a
    planned-but-unstarted stage behind.

    Any fault after ``pool.prepare`` but before a process exists (here a failed
    container verification) also holds a snapshot of an environment nothing ran
    in. Retaining it spends the principal's staging slot, and the next run then
    dies in ``RootlessStagePool.prepare`` ('principal has active or retained
    staging', core/rootless_staging.py:283) instead of reaching the engine at
    all. The refusal must release it and say ``publication="none"``.
    """
    from dataclasses import replace
    from pathlib import Path

    from core.rootless_podman import PreparedPythonContainer
    from core.rootless_staging import BoundedStage
    from shared.workspace_binding import WorkspaceConflict, WorkspaceUnavailable

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('original')")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat-a"),
        environment_revision="synthetic-bounded-environment",
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)

    class SlottedPool:
        def __init__(self):
            self.profile = profile
            self.allocations: set[Path] = set()
            self.released: list[Path] = []

        @property
        def execution_revision(self):
            return "synthetic-bounded-environment"

        def prepare(self, workspace, snapshot):
            if self.allocations:
                raise WorkspaceConflict("principal has active or retained staging")
            stage = workspace.stage(snapshot)
            info = stage.root.stat()
            bounded = BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))
            self.allocations.add(bounded.operation_root)
            return bounded

        def check_stage(self, bounded):
            # Первый вызов — admission до процесса; последующие (release) — чисты.
            if self.fail_next_check:
                self.fail_next_check -= 1
                raise WorkspaceUnavailable("bounded staging binding changed")
            return None

        def release_unstarted(self, bounded):
            if bounded.operation_root not in self.allocations:
                raise WorkspaceUnavailable("bounded staging ownership unavailable")
            self.allocations.discard(bounded.operation_root)
            self.released.append(bounded.operation_root)

        fail_next_check = 1

    pool = SlottedPool()
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), max_output_bytes=1024, staging_pool=pool
    )

    def create(self, stage, script):
        return PreparedPythonContainer("synthetic-cid", "synthetic-own", stage, script, "revision")

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", lambda *args: True)
    monkeypatch.setattr(
        "subprocess.Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("engine must not be contacted")
        ),
    )

    result = executor.execute_python(binding, "script.py", timeout=3)

    assert result.state == "unavailable"
    assert result.reason_code == "workspace_unavailable"
    assert result.execution_started is False
    assert result.publication == "none"
    assert result.retained_stage is None
    assert pool.released and not pool.allocations


def test_process_spawn_failure_is_a_typed_refusal_not_an_unknown_outcome(tmp_path, monkeypatch):
    """E04-T03 §6 spawn-fail: when exec itself fails (engine binary missing or
    unexecutable) nothing has started, so the Python path must answer the typed
    ``sandbox_execution_unavailable`` refusal with ``execution_started=False``
    instead of ``unknown``/``workspace_transport_unknown``, which asks the
    operator to review an environment for a process that never existed."""
    from dataclasses import replace

    from core.rootless_podman import PreparedPythonContainer
    from core.rootless_staging import BoundedStage, RootlessStagePool, StagingLimits

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('original')")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat-a"),
        environment_revision="synthetic-bounded-environment",
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    pool = RootlessStagePool(profile, StagingLimits(4096, 32, 2))
    monkeypatch.setattr(
        RootlessStagePool,
        "execution_revision",
        property(lambda self: "synthetic-bounded-environment"),
    )

    def prepare(self, workspace, snapshot):
        stage = workspace.stage(snapshot)
        info = stage.root.stat()
        return BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))

    monkeypatch.setattr(RootlessStagePool, "prepare", prepare)
    monkeypatch.setattr(RootlessStagePool, "check_stage", lambda *args: None)
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), max_output_bytes=1024, staging_pool=pool
    )
    removed = []

    def create(self, stage, script):
        return PreparedPythonContainer("synthetic-cid", "synthetic-own", stage, script, "revision")

    def remove(self, prepared):
        removed.append(prepared.container_id)
        return True

    def spawn(*args, **kwargs):
        raise FileNotFoundError("engine binary unavailable")

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", remove)
    monkeypatch.setattr("subprocess.Popen", spawn)

    result = executor.execute_python(binding, "script.py", timeout=3)

    assert result.state == "unavailable"
    assert result.reason_code == "sandbox_execution_unavailable"
    assert result.execution_started is False
    assert result.exit_code is None
    assert result.stdout == result.stderr == b""
    assert removed == ["synthetic-cid"]
    assert (owner.root / "script.py").read_text() == "print('original')"


def _single_slot_staging(profile):
    """Staging-pool contract double: one live allocation per principal.

    ``release_unstarted`` освобождает stage, в котором не начинался процесс, и
    отказывается от состояния с неразрешённым исходом процесса.
    """
    from pathlib import Path

    from core.rootless_staging import BoundedStage
    from shared.workspace_binding import WorkspaceConflict, WorkspaceUnavailable

    class SingleSlotStaging:
        def __init__(self):
            self.profile = profile
            self.allocations: set[Path] = set()
            self.released: list[Path] = []
            self.bounded: BoundedStage | None = None

        @property
        def execution_revision(self):
            return "synthetic-bounded-environment"

        def prepare(self, workspace, snapshot):
            if self.allocations:
                raise WorkspaceConflict("principal has active or retained staging")
            stage = workspace.stage(snapshot)
            info = stage.root.stat()
            bounded = BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))
            self.allocations.add(bounded.operation_root)
            self.bounded = bounded
            return bounded

        def check_stage(self, bounded):
            return None

        def release_unstarted(self, bounded):
            if bounded.stage._state not in {"fresh", "running", "settled"}:
                raise WorkspaceUnavailable("staging state does not authorize cleanup")
            if bounded.operation_root not in self.allocations:
                raise WorkspaceUnavailable("bounded staging ownership unavailable")
            self.allocations.discard(bounded.operation_root)
            self.released.append(bounded.operation_root)

    return SingleSlotStaging()


def _python_execution_case(tmp_path, monkeypatch):
    from dataclasses import replace

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('original')")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat-a"),
        environment_revision="synthetic-bounded-environment",
    )
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "revision", (), ())
    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda *args: None)
    pool = _single_slot_staging(profile)
    executor = RootlessPythonExecutor(
        profile, owner, WorkspaceLimits(1024, 4096, 20, 8), max_output_bytes=1024, staging_pool=pool
    )
    return owner, binding, profile, pool, executor


def test_admission_refusal_releases_the_fresh_stage_instead_of_blocking_the_principal(
    tmp_path, monkeypatch
):
    """E04-T03 §6: admission может отказать уже после pool.prepare.

    ``create_*_container`` до обращения к engine проверяет вход, а engine может
    отказать в создании; контейнера после такого отказа нет. Stage при этом
    остаётся ``fresh``: ``mark_settled`` требует ``running``, поэтому ни один
    путь его не освобождал и предзапусковой отказ навсегда занимал
    единственный slot principal ('principal has active or retained staging').
    """
    from shared.workspace_binding import WorkspaceUnavailable

    owner, binding, profile, pool, executor = _python_execution_case(tmp_path, monkeypatch)
    admissions: list[str] = []

    def create(self, bounded, script):
        admissions.append(script)
        raise WorkspaceUnavailable("isolated container creation failed; execution not started")

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(
        "subprocess.Popen", lambda *args, **kwargs: pytest.fail("nothing may start")
    )

    outcome = executor.execute_python(binding, "script.py", timeout=3)

    assert outcome.state == "unavailable"
    assert outcome.reason_code == "workspace_unavailable"
    assert outcome.execution_started is False
    assert outcome.publication == "none"
    assert outcome.retained_stage is None
    assert pool.released and not pool.allocations

    second = executor.execute_python(binding, "script.py", timeout=3)

    assert second.reason_code == "workspace_unavailable"
    assert admissions == ["script.py", "script.py"]
    assert (owner.root / "script.py").read_text() == "print('original')"


def test_unconfirmed_container_removal_after_admission_keeps_the_stage_for_review(
    tmp_path, monkeypatch, caplog
):
    """Наоборот: если admission создал контейнер и не смог его удалить, stage —
    единственная связь с ним. Отказ обязан удержать его и сказать ``retained``,
    а не выдавать освобождённый slot за подтверждённый.

    DOT P2 на #262: запись обязана содержать точную привязку — имя операции и
    подтверждённый ID контейнера. Без них удержанный slot нечем сверить.
    """
    from shared.workspace_binding import WorkspaceAdmissionUnconfirmed

    owner, binding, profile, pool, executor = _python_execution_case(tmp_path, monkeypatch)

    def create(self, bounded, script):
        raise WorkspaceAdmissionUnconfirmed(
            "isolated container removal after admission is unconfirmed",
            operation="slavikai-workspace-synthetic",
            container_id="synthetic-cid",
        )

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(
        "subprocess.Popen", lambda *args, **kwargs: pytest.fail("nothing may start")
    )

    with caplog.at_level("WARNING", logger="core.workspace_python_execution"):
        outcome = executor.execute_python(binding, "script.py", timeout=3)

    assert outcome.state == "unavailable"
    assert outcome.reason_code == "workspace_unavailable"
    assert outcome.execution_started is False
    assert outcome.publication == "retained"
    assert outcome.retained_stage is not None
    assert outcome.retained_operation == "slavikai-workspace-synthetic"
    assert outcome.container_id == "synthetic-cid"
    assert pool.bounded is not None
    records = [
        record.getMessage()
        for record in caplog.records
        if "Retained workspace stage" in record.getMessage()
    ]
    assert any(
        str(pool.bounded.stage.root) in message
        and "slavikai-workspace-synthetic" in message
        and "synthetic-cid" in message
        for message in records
    ), records
    assert pool.released == []
    assert pool.allocations
    assert pool.bounded is not None and pool.bounded.stage._state == "unknown"


def test_failed_container_verification_releases_the_fresh_stage(tmp_path, monkeypatch):
    """Verify созданного контейнера выполняется до ``begin_process``.

    Отказ на этой проверке оставляет stage ``fresh``; контейнер к этому моменту
    удалён (admission удаляет его сам), поэтому удерживать копию среды, где
    ничего не запускалось, нечем оправдать.
    """
    from core.rootless_podman import PreparedPythonContainer
    from shared.workspace_binding import WorkspaceUnavailable

    owner, binding, profile, pool, executor = _python_execution_case(tmp_path, monkeypatch)

    def create(self, bounded, script):
        return PreparedPythonContainer(
            "synthetic-cid", "synthetic-own", bounded, script, "revision"
        )

    def verify(self, prepared):
        raise WorkspaceUnavailable("effective container differs from qualified profile")

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", verify)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", lambda *args: True)
    monkeypatch.setattr(
        "subprocess.Popen", lambda *args, **kwargs: pytest.fail("nothing may start")
    )

    outcome = executor.execute_python(binding, "script.py", timeout=3)

    assert outcome.state == "unavailable"
    assert outcome.reason_code == "workspace_unavailable"
    assert outcome.execution_started is False
    assert outcome.publication == "none"
    assert outcome.retained_stage is None
    assert pool.released and not pool.allocations


def test_capture_intent_fault_after_begin_process_settles_the_stage(tmp_path, monkeypatch):
    """Исключение capture не описывается outcome, но stage всё равно обязан быть
    урегулирован: иначе он остаётся в ``running`` с занятым slot, и следующий
    запуск principal падает на 'principal has active or retained staging'.
    """
    from core.rootless_podman import PreparedPythonContainer
    from core.task_run_storage import TaskRunStore
    from shared.task_run import RunScope, RunState, TransitionAuthority
    from shared.tool_capture import CaptureBinding, ToolCaptureContext, ToolCaptureFault

    owner, binding, profile, pool, executor = _python_execution_case(tmp_path, monkeypatch)

    def create(self, bounded, script):
        return PreparedPythonContainer(
            "synthetic-cid", "synthetic-own", bounded, script, "revision"
        )

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", lambda *args: True)
    monkeypatch.setattr(
        "subprocess.Popen", lambda *args, **kwargs: pytest.fail("intent failure must prevent start")
    )
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "chat-a")
    admitted = store.admit(
        scope, request_key="key", goal="synthetic", mode="auto", request_fingerprint="e" * 64
    )
    run = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )

    def fail_intent(*args, **kwargs):
        raise OSError("synthetic intent write fault")

    monkeypatch.setattr(store, "begin_tool_operation", fail_intent)

    with pytest.raises(ToolCaptureFault, match="intent"):
        executor.execute_python(
            binding,
            "script.py",
            timeout=3,
            capture=ToolCaptureContext(CaptureBinding(store, run), "label"),
        )

    assert pool.released and not pool.allocations


@pytest.mark.parametrize(
    "phase", ["before_begin_process", "after_begin_process", "capture_begin_fault"]
)
@pytest.mark.parametrize("removal_confirmed", [True, False])
def test_unstarted_refusal_matrix_reports_start_slot_and_caller_separately(
    tmp_path, monkeypatch, caplog, phase, removal_confirmed
):
    """Один набор по классу (DOT ts 1796723829): отказ до ``begin_process``,
    отказ после него и ``ToolCaptureFault`` из ``capture.begin()`` — каждый с
    подтверждённым и неподтверждённым удалением контейнера.

    Три факта проверяются по отдельности, а не сливаются в «тест прошёл»:
    стартовал ли процесс, освобождён ли staging slot и что получила
    вызывающая сторона. Ни один случай не проходит за счёт имитации запуска:
    ``subprocess.Popen`` падает при любом вызове, а capture-ошибка в третьей
    фазе обязана выйти наружу, а не превратиться в outcome.
    """
    from core.rootless_podman import PreparedPythonContainer
    from core.task_run_storage import TaskRunStore
    from shared.task_run import RunScope, RunState, TransitionAuthority
    from shared.tool_capture import CaptureBinding, ToolCaptureContext, ToolCaptureFault
    from shared.workspace_binding import WorkspaceUnavailable

    owner, binding, profile, pool, executor = _python_execution_case(tmp_path, monkeypatch)
    started: list[str] = []

    def spawn(*args, **kwargs):
        started.append("start")
        raise AssertionError("no process may start in this scenario")

    def create(self, bounded, script):
        return PreparedPythonContainer(
            "synthetic-cid", "synthetic-own", bounded, script, "revision"
        )

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", lambda *args: removal_confirmed)
    monkeypatch.setattr("subprocess.Popen", spawn)

    if phase == "before_begin_process":

        def refuse_verify(self, prepared):
            raise WorkspaceUnavailable("effective container differs from qualified profile")

        monkeypatch.setattr(RootlessPodmanProfile, "verify_created", refuse_verify)
    else:
        monkeypatch.setattr(RootlessPodmanProfile, "verify_created", lambda *args: None)

    if phase == "after_begin_process":
        # prepare() уже отработал; этот вызов идёт сразу после begin_process().
        def refuse_after_begin(bounded):
            raise WorkspaceUnavailable("bounded staging binding changed")

        pool.check_stage = refuse_after_begin

    capture = None
    if phase == "capture_begin_fault":
        store = TaskRunStore(tmp_path / "runs.db")
        scope = RunScope("alice", "chat-a")
        admitted = store.admit(
            scope,
            request_key="key",
            goal="synthetic",
            mode="auto",
            request_fingerprint="c" * 64,
        )
        run = store.transition(
            scope,
            admitted.task_run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="started",
        )

        def fail_intent(*args, **kwargs):
            raise OSError("synthetic intent write fault")

        monkeypatch.setattr(store, "begin_tool_operation", fail_intent)
        capture = ToolCaptureContext(CaptureBinding(store, run), "label")

    outcome = None
    raised: ToolCaptureFault | None = None
    with caplog.at_level("WARNING", logger="core.workspace_python_execution"):
        try:
            outcome = executor.execute_python(binding, "script.py", timeout=3, capture=capture)
        except ToolCaptureFault as exc:
            raised = exc

    # 1. Процесс не стартовал ни в одном случае.
    assert started == []

    # 2. Staging slot: освобождён только при подтверждённом удалении.
    if removal_confirmed:
        assert pool.released and not pool.allocations
    else:
        assert pool.released == []
        assert pool.allocations
        assert pool.bounded is not None and pool.bounded.stage._state == "unknown"

    if not removal_confirmed:
        # Доверенная запись привязки удержанного stage к контейнеру создаётся
        # самим исполнением, независимо от кода отказа и фазы; одна и та же
        # запись обязана содержать stage, имя операции и подтверждённый ID.
        assert pool.bounded is not None
        records = [
            record.getMessage()
            for record in caplog.records
            if "Retained workspace stage" in record.getMessage()
        ]
        assert records, "retention must be recorded"
        assert any(
            str(pool.bounded.stage.root) in message
            and "synthetic-own" in message
            and "synthetic-cid" in message
            for message in records
        ), records

    # 3. Что получила вызывающая сторона.
    if phase == "capture_begin_fault":
        assert outcome is None
        assert raised is not None and raised.code == "workspace_capture_intent_failed"
        return

    assert outcome is not None
    assert outcome.execution_started is False
    assert outcome.exit_code is None
    assert outcome.state == "unavailable"
    assert outcome.reason_code == "workspace_unavailable"
    if removal_confirmed:
        assert outcome.publication == "none"
        assert outcome.retained_stage is None
        assert outcome.container_id is None
        assert outcome.retained_operation is None
    else:
        assert outcome.publication == "retained"
        assert outcome.retained_stage is not None
        assert outcome.retained_operation == "synthetic-own"
        assert outcome.container_id == "synthetic-cid"


def test_collect_bounds_the_attached_run_and_names_the_timeout_outcome():
    """#257 follow-up: ``_collect`` deadline — единственный wall-clock бюджет
    attached-run. По его истечении исход обязан быть типизирован как
    ``workspace_process_timeout``, клиент — снят, а завершение скрипта остаётся
    неподтверждённым (контейнер этим kill не затрагивается).
    """
    import subprocess
    import sys
    import time

    from core.workspace_python_execution import _collect

    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    started = time.monotonic()
    result = _collect(process, timeout=0.5, limit=1024)
    elapsed = time.monotonic() - started

    assert result.reason == "workspace_process_timeout"
    assert result.returncode is not None
    assert process.poll() is not None
    assert elapsed < 30


@pytest.mark.parametrize(
    "cause",
    [
        "settlement_failure",
        "publish_failure",
        "budget_cleanup",
        "release_cleanup",
        "no_publish_release",
        "release_unexpected",
        "publish_unexpected",
    ],
)
def test_every_retention_branch_records_the_stage(tmp_path, monkeypatch, caplog, cause):
    """Класс удержания: ни одна ветка не остаётся без служебной записи.

    Матрица отказов покрывает удержание до процесса; здесь — удержание после
    исполнения, где контейнер уже удалён, а слот всё равно занят: сбой
    ``mark_settled``, сбой публикации, отказ освободить бюджетный stage, сбой
    ``release``/``release_unpublished``. Каждая ветка обязана оставить запись
    со ссылкой на stage, иначе слот невозможно найти.
    """
    import os

    from core.managed_workspace import ManagedWorkspace, WorkspaceStage
    from core.rootless_podman import PreparedPythonContainer
    from shared.workspace_binding import WorkspaceFileBudgetExceeded, WorkspaceUnavailable

    owner, binding, profile, pool, executor = _python_execution_case(tmp_path, monkeypatch)

    def create(self, bounded, script):
        return PreparedPythonContainer(
            "synthetic-cid", "synthetic-own", bounded, script, "revision"
        )

    class FinishedProcess:
        """Attached CLI, который сразу завершился с кодом 0."""

        def __init__(self):
            out_r, out_w = os.pipe()
            err_r, err_w = os.pipe()
            os.close(out_w)
            os.close(err_w)
            self.stdout = os.fdopen(out_r, "rb", buffering=0)
            self.stderr = os.fdopen(err_r, "rb", buffering=0)
            self.returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            return None

    monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", create)
    monkeypatch.setattr(RootlessPodmanProfile, "verify_created", lambda *args: None)
    monkeypatch.setattr(RootlessPodmanProfile, "remove_owned", lambda *args: True)
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "finished_exit",
        lambda self, prepared, cli_returncode: 0,
    )
    monkeypatch.setattr("subprocess.Popen", lambda *args, **kwargs: FinishedProcess())

    def refuse(*args, **kwargs):
        raise WorkspaceUnavailable("synthetic retention fault")

    if cause == "settlement_failure":
        monkeypatch.setattr(WorkspaceStage, "mark_settled", refuse)
    elif cause == "publish_failure":
        monkeypatch.setattr(ManagedWorkspace, "publish_bounded", refuse)
    elif cause == "budget_cleanup":
        monkeypatch.setattr(
            ManagedWorkspace,
            "publish_bounded",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                WorkspaceFileBudgetExceeded("synthetic budget denial")
            ),
        )
        pool.discard_budget_rejected = refuse
        monkeypatch.setattr(
            ManagedWorkspace,
            "publish_bounded",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                WorkspaceFileBudgetExceeded("synthetic budget denial")
            ),
        )
    elif cause == "release_cleanup":
        pool.release = refuse
    elif cause == "no_publish_release":
        pool.release_unpublished = refuse
    elif cause == "release_unexpected":
        # Публикация уже прошла; неожиданный сбой освобождения не должен
        # превращаться в исключение из finally вместо типизированного исхода.
        def explode(bounded):
            raise ValueError("synthetic unexpected release fault")

        pool.release = explode
    elif cause == "publish_unexpected":

        def explode_publish(*args, **kwargs):
            raise ValueError("synthetic unexpected publication fault")

        monkeypatch.setattr(ManagedWorkspace, "publish_bounded", explode_publish)

    with caplog.at_level("WARNING", logger="core.workspace_python_execution"):
        if cause == "no_publish_release":
            outcome = executor._runner()._execute_isolated(  # noqa: SLF001
                binding,
                timeout=3,
                capture=None,
                admit=lambda snapshot, bounded: create(profile, bounded, "script.py"),
                publish=False,
            )
        else:
            outcome = executor.execute_python(binding, "script.py", timeout=3)

    assert pool.bounded is not None
    stage_root = str(pool.bounded.stage.root)
    records = [
        record.getMessage()
        for record in caplog.records
        if "Retained workspace stage" in record.getMessage()
    ]
    assert any(stage_root in message for message in records), records
    assert pool.allocations, "a retained stage must keep its slot"
    if cause in {"release_cleanup", "no_publish_release"}:
        # Освобождение не удалось после исполнения: результат есть, но слот
        # удержан — это cleanup_warning, а не «опубликовано/удержано».
        assert outcome.cleanup_warning
        assert outcome.retained_stage is not None
    elif cause == "release_unexpected":
        # Неожиданный сбой освобождения после состоявшейся публикации: результат
        # сохраняется, слот удержан и записан, голое исключение не уходит.
        assert outcome.state == "finished"
        assert outcome.publication == "published"
        assert outcome.cleanup_warning
        assert outcome.retained_stage is not None
    elif cause == "publish_unexpected":
        # Неожиданный сбой публикации — типизированный исход, а не исключение.
        assert outcome.state == "unavailable"
        assert outcome.reason_code == "workspace_publication_unavailable"
        assert outcome.publication == "retained"
        assert outcome.retained_stage is not None
    else:
        assert outcome.publication == "retained"
        assert outcome.retained_stage is not None


@pytest.mark.parametrize("stage_allocated", [False, True])
def test_unexpected_prelaunch_fault_stays_typed(tmp_path, monkeypatch, caplog, stage_allocated):
    """Предзапусковой контур: неожиданный сбой — типизированный отказ, не исключение.

    ``stage_allocated=False`` — сбой до выделения stage (``capture``/``prepare``):
    удерживать нечего, слот не занят. ``stage_allocated=True`` — сбой внутри
    admission уже после выделения stage: неизвестно, создан ли контейнер, поэтому
    слот удерживается с записью о stage, а не выдаётся за чистый отказ.
    """
    owner, binding, profile, pool, executor = _python_execution_case(tmp_path, monkeypatch)

    def unexpected(*args, **kwargs):
        raise RuntimeError("synthetic unexpected pre-launch fault")

    if stage_allocated:
        monkeypatch.setattr(RootlessPodmanProfile, "create_python_container", unexpected)
    else:
        pool.prepare = unexpected

    with caplog.at_level("WARNING", logger="core.workspace_python_execution"):
        outcome = executor.execute_python(binding, "script.py", timeout=3)

    assert outcome.state == "unavailable"
    assert outcome.reason_code == "workspace_transport_unknown"
    assert outcome.execution_started is False
    records = [
        record.getMessage()
        for record in caplog.records
        if "Retained workspace stage" in record.getMessage()
    ]
    if stage_allocated:
        assert outcome.publication == "retained"
        assert outcome.retained_stage is not None
        assert pool.allocations
        assert any(str(outcome.retained_stage) in message for message in records), records
    else:
        assert outcome.publication == "none"
        assert outcome.retained_stage is None
        assert not pool.allocations
        assert not records


def test_a_blocked_principal_sees_its_own_reason_code(tmp_path, monkeypatch):
    """DOT OBLIGATION P2: отказ заблокированному principal'у должен быть различим.

    Раньше второй запуск приходил с общим ``workspace_conflict`` и текстом
    «изменения не опубликованы», хотя этот запуск ничего не публиковал: причина —
    активный или удержанный stage этого principal. Исполнитель обязан сохранить
    отдельный код причины, а не свернуть его в общий конфликт.
    """
    from shared.workspace_binding import WorkspaceConflict, WorkspacePrincipalStageBusy

    owner, binding, profile, pool, executor = _python_execution_case(tmp_path, monkeypatch)

    def busy(workspace, snapshot):
        raise WorkspacePrincipalStageBusy(
            "principal already holds an active or retained staging stage (operation-aaa-bbb)"
        )

    monkeypatch.setattr(pool, "prepare", busy)

    outcome = executor.execute_python(binding, "script.py", timeout=3)

    assert outcome.state == "conflict"
    assert outcome.reason_code == "workspace_principal_stage_busy"
    assert outcome.reason_code != "workspace_conflict"
    assert outcome.execution_started is False
    assert outcome.publication == "none"
    assert isinstance(WorkspacePrincipalStageBusy("x"), WorkspaceConflict), (
        "the staging fence stays a conflict for every existing caller"
    )


def test_the_refusal_names_the_stage_that_blocks_the_principal() -> None:
    """Идентификатор удержанного stage попадает в отказ principal'а."""
    from core.rootless_staging import principal_stage_refusal
    from shared.workspace_binding import WorkspacePrincipalStageBusy

    prefix = "operation-" + "a" * 64 + "-"
    blocking = prefix + "b" * 16

    assert principal_stage_refusal(["other-entry"], prefix=prefix) is None
    refusal = principal_stage_refusal([blocking, "other-entry"], prefix=prefix)
    assert isinstance(refusal, WorkspacePrincipalStageBusy)
    assert refusal.reason_code == "workspace_principal_stage_busy"
    assert blocking in str(refusal)


def _run_code_backend(tmp_path, *, stage: dict, reads: list[str], unknown: bool = False):
    """A real container backend whose stage answer is counted."""
    from types import SimpleNamespace

    from core.container_computer_backend import ContainerComputerBackend
    from core.rootless_podman import QUALIFIED_PYTHON_IMAGE

    profile = SimpleNamespace()

    class _Pool:
        def principal_blocked(self, principal_id: str) -> bool:
            del principal_id
            reads.append("stage")
            return stage["blocked"]

    def _is_available() -> bool:
        if unknown:
            raise RuntimeError("probe cannot answer")
        return True

    executor = SimpleNamespace(
        profile=profile,
        workspace=SimpleNamespace(root=tmp_path),
        is_available=_is_available,
        staging_pool=SimpleNamespace(
            profile=profile,
            check_current=lambda: None,
            principal_blocked=_Pool().principal_blocked,
        ),
        execute_python=lambda *_a, **_k: None,
    )
    return ContainerComputerBackend(
        image=QUALIFIED_PYTHON_IMAGE,
        project_root=tmp_path,
        runtime="podman",
        python_executor=executor,
    )


def _run_code_workspace(tmp_path):
    from tools.workspace_tools import workspace_root_context

    workspace_dir = tmp_path / "project"
    (workspace_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (workspace_dir / "scripts" / "run.py").write_text("print('x')\n", encoding="utf-8")
    return workspace_root_context(workspace_dir)


def test_a_busy_stage_is_not_reported_as_a_lost_environment(tmp_path):
    """DOT P2 on #342: a healthy backend with a retained stage says so."""
    from shared.models import ToolRequest
    from tools.workspace_tools import RunCodeTool

    reads: list[str] = []
    stage = {"blocked": True}
    backend = _run_code_backend(tmp_path, stage=stage, reads=reads)

    with _run_code_workspace(tmp_path):
        result = RunCodeTool(backend=backend, principal_id="alice").handle(  # type: ignore[arg-type]
            ToolRequest(name="workspace_run", args={"path": "scripts/run.py"})
        )

    assert result.ok is False
    assert result.meta["reason_code"] == "workspace_principal_stage_busy"
    assert result.meta["execution_started"] is False
    assert result.meta["execution_review_required"] is True
    assert reads == ["stage"], "one stage reading for the refusal"


def test_a_healthy_free_backend_still_asks_for_the_binding(tmp_path):
    """The binding refusal keeps its own code when nothing blocks the stage."""
    from shared.models import ToolRequest
    from tools.workspace_tools import RunCodeTool

    reads: list[str] = []
    backend = _run_code_backend(tmp_path, stage={"blocked": False}, reads=reads)

    with _run_code_workspace(tmp_path):
        result = RunCodeTool(backend=backend, principal_id="alice").handle(  # type: ignore[arg-type]
            ToolRequest(name="workspace_run", args={"path": "scripts/run.py"})
        )

    assert result.ok is False
    assert result.meta["reason_code"] == "workspace_binding_required"
    assert result.meta["execution_started"] is False
    assert reads == ["stage"]


def test_an_unverified_probe_keeps_its_own_code(tmp_path):
    from shared.models import ToolRequest
    from tools.workspace_tools import RunCodeTool

    reads: list[str] = []
    backend = _run_code_backend(tmp_path, stage={"blocked": True}, reads=reads, unknown=True)

    with _run_code_workspace(tmp_path):
        result = RunCodeTool(backend=backend, principal_id="alice").handle(  # type: ignore[arg-type]
            ToolRequest(name="workspace_run", args={"path": "scripts/run.py"})
        )

    assert result.ok is False
    assert result.meta["reason_code"] == "sandbox_execution_unverified"
    assert result.meta["execution_started"] is False
