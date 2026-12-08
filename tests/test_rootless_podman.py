from __future__ import annotations

import os

import pytest

from core.managed_workspace import ManagedWorkspace, WorkspaceLimits
from core.rootless_podman import RootlessPodmanProfile
from shared.workspace_binding import WorkspaceUnavailable


def test_rootful_identity_rejected_before_engine_command(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("os.geteuid", lambda: 0)

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("engine must not be contacted")

    monkeypatch.setattr("subprocess.run", forbidden)
    with pytest.raises(WorkspaceUnavailable, match="rootless"):
        RootlessPodmanProfile.qualify(tmp_path)
    assert calls == []


def test_stale_environment_binding_cannot_create_container(tmp_path, monkeypatch):
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace = ManagedWorkspace.create(parent, principal_id="alice")
    (workspace.root / "script.py").write_text("print('synthetic')")
    binding = workspace.bind(principal_id="alice", session_id="chat-a")
    snapshot = workspace.capture(
        binding, limits=WorkspaceLimits(file_bytes=1024, total_bytes=4096, entries=20, depth=8)
    )
    stage = workspace.stage(snapshot)
    # Ни identity, ни private stage не заменяют environment qualification binding.
    profile = RootlessPodmanProfile(
        tmp_path, os.geteuid(), os.getegid(), "profile-revision", (), ()
    )
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("stale binding must refuse before any engine call")

    monkeypatch.setattr("subprocess.run", forbidden)
    with pytest.raises(WorkspaceUnavailable, match="environment"):
        profile.create_python_container(stage, "script.py")
    assert calls == []


def test_plain_host_stage_is_not_a_bounded_execution_backing_store(tmp_path, monkeypatch):
    from dataclasses import replace

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('synthetic')")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat"), environment_revision="profile"
    )
    snapshot = owner.capture(binding, limits=WorkspaceLimits(1024, 4096, 20, 8))
    stage = owner.stage(snapshot)
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "profile", (), ())

    def forbidden(*args, **kwargs):
        pytest.fail("plain host staging must be rejected before contacting engine")

    monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda self: None)
    monkeypatch.setattr("subprocess.run", forbidden)
    with pytest.raises(WorkspaceUnavailable, match="bounded"):
        profile.create_python_container(stage, "script.py")


def _bounded_python_stage(tmp_path):
    """Stage + pool double, проходящий проверки привязки admission."""
    from dataclasses import replace

    from core.rootless_staging import BoundedStage

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "script.py").write_text("print('synthetic')")
    binding = replace(
        owner.bind(principal_id="alice", session_id="chat"), environment_revision="profile"
    )
    snapshot = owner.capture(binding, limits=WorkspaceLimits(1024, 4096, 20, 8))
    stage = owner.stage(snapshot)
    profile = RootlessPodmanProfile(tmp_path, os.geteuid(), os.getegid(), "profile", (), ())

    class Pool:
        def __init__(self):
            self.profile = profile

        @property
        def execution_revision(self):
            return "profile"

        def check_stage(self, bounded):
            return None

    info = stage.root.stat()
    bounded = BoundedStage(stage, Pool(), stage.root, stage.root, (info.st_dev, info.st_ino))
    return profile, bounded


def _control_double(calls, *, create_result=None, create_fault=None, remove_code=0):
    import subprocess

    def control(self, args, *, timeout=15):
        calls.append(list(args))
        if args[0] == "create":
            if create_fault is not None:
                raise create_fault
            return subprocess.CompletedProcess(args, 0, create_result or b"", b"")
        if args[0] == "rm":
            return subprocess.CompletedProcess(args, remove_code, b"", b"")
        raise AssertionError(f"unexpected engine call: {args[0]}")

    return control


def test_container_identity_fault_removes_the_created_container(tmp_path, monkeypatch):
    """Create вернул 0, но идентичность непригодна: контейнер существует.

    Прежний код просто отказывал, не удаляя его, — контейнер оставался без
    владельца и без записи в stage.
    """
    profile, bounded = _bounded_python_stage(tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "control",
        _control_double(calls, create_result=b"short-identity"),
    )

    with pytest.raises(WorkspaceUnavailable, match="identity"):
        profile.create_python_container(bounded, "script.py")

    removals = [args for args in calls if args[0] == "rm"]
    assert len(removals) == 1
    assert removals[0][-1].startswith("slavikai-workspace-")


def test_unconfirmed_container_removal_after_admission_is_a_typed_fault(tmp_path, monkeypatch):
    """Admission удаляет свой контейнер сам; если удаление не подтверждено,
    вызывающая сторона обязана узнать это отдельным типом, а не освобождать
    stage, который остаётся единственной связью с контейнером."""
    from shared.workspace_binding import WorkspaceAdmissionUnconfirmed

    profile, bounded = _bounded_python_stage(tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "control",
        _control_double(calls, create_result=b"short-identity", remove_code=1),
    )

    with pytest.raises(WorkspaceAdmissionUnconfirmed, match="removal"):
        profile.create_python_container(bounded, "script.py")


def test_engine_creation_timeout_is_a_typed_unconfirmed_admission(tmp_path, monkeypatch):
    """Таймаут engine create не даёт знания, создан ли контейнер."""
    import subprocess

    from shared.workspace_binding import WorkspaceAdmissionUnconfirmed

    profile, bounded = _bounded_python_stage(tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "control",
        _control_double(
            calls, create_fault=subprocess.TimeoutExpired(cmd=["podman", "create"], timeout=15)
        ),
    )

    with pytest.raises(WorkspaceAdmissionUnconfirmed, match="unknown") as raised:
        profile.create_python_container(bounded, "script.py")

    assert [args[0] for args in calls] == ["create"]
    # Имя операции известно до вызова engine: без него таймаут не оставляет
    # привязки к контейнеру, который engine мог успеть создать.
    assert raised.value.operation is not None
    assert raised.value.operation.startswith("slavikai-workspace-")
    assert calls[0][calls[0].index("--name") + 1] == raised.value.operation
    assert raised.value.container_id is None


def test_unconfirmed_removal_after_admission_records_operation_and_container_id(
    tmp_path, monkeypatch
):
    """DOT P2 на #262: удержанный stage бесполезен без точной привязки.

    Admission создал контейнер, его идентификатор подтверждён engine, но
    удаление не подтверждено. Отказ обязан вернуть имя операции и ID: иначе
    staged snapshot — единственная связь с контейнером, который нельзя найти
    повторно, не освобождая слот наугад.
    """
    from shared.workspace_binding import WorkspaceAdmissionUnconfirmed

    profile, bounded = _bounded_python_stage(tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "control",
        _control_double(calls, create_result=b"a" * 64, remove_code=1),
    )
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "verify_created",
        lambda self, prepared: (_ for _ in ()).throw(
            WorkspaceUnavailable("effective container differs from qualified profile")
        ),
    )

    with pytest.raises(WorkspaceAdmissionUnconfirmed) as raised:
        profile.create_python_container(bounded, "script.py")

    operation = raised.value.operation
    assert operation is not None and operation.startswith("slavikai-workspace-")
    assert raised.value.container_id == "a" * 64
    assert calls[0][calls[0].index("--name") + 1] == operation
    removals = [args for args in calls if args[0] == "rm"]
    assert removals and removals[0][-1] == "a" * 64


def test_unconfirmed_removal_after_invalid_identity_still_names_the_operation(
    tmp_path, monkeypatch
):
    """Create вернул 0, но ID непригоден: контейнер есть, ID записать нечем.

    Отказ обязан сохранить хотя бы имя операции, по которому его можно найти.
    """
    from shared.workspace_binding import WorkspaceAdmissionUnconfirmed

    profile, bounded = _bounded_python_stage(tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "control",
        _control_double(calls, create_result=b"short-identity", remove_code=1),
    )

    with pytest.raises(WorkspaceAdmissionUnconfirmed) as raised:
        profile.create_python_container(bounded, "script.py")

    assert raised.value.operation is not None
    assert raised.value.operation.startswith("slavikai-workspace-")
    assert raised.value.container_id is None
    assert calls[0][calls[0].index("--name") + 1] == raised.value.operation


def test_unconfirmed_command_admission_carries_the_same_binding(tmp_path, monkeypatch):
    """Command admission — тот же класс: verifier-контейнер тоже нельзя терять."""
    from dataclasses import replace

    from core.rootless_podman import CANONICAL_CHECK_COMMAND
    from core.rootless_staging import BoundedStage
    from shared.workspace_binding import WorkspaceAdmissionUnconfirmed

    profile, bounded = _bounded_python_stage(tmp_path)
    profile = replace(profile, command_revision="command-profile")

    class CommandPool:
        def __init__(self) -> None:
            self.profile = profile

        @property
        def execution_revision(self) -> str:
            return "profile"

        def check_stage(self, bounded: object) -> None:
            return None

    info = bounded.stage.root.stat()
    bounded = BoundedStage(
        bounded.stage,
        CommandPool(),
        bounded.engine_root,
        bounded.operation_root,
        (info.st_dev, info.st_ino),
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "control",
        _control_double(calls, create_result=b"b" * 64, remove_code=1),
    )
    monkeypatch.setattr(
        RootlessPodmanProfile,
        "verify_created_command",
        lambda self, prepared: (_ for _ in ()).throw(
            WorkspaceUnavailable("effective container differs from qualified profile")
        ),
    )

    with pytest.raises(WorkspaceAdmissionUnconfirmed) as raised:
        profile.create_command_container(bounded, list(CANONICAL_CHECK_COMMAND))

    assert raised.value.operation is not None
    assert raised.value.container_id == "b" * 64
