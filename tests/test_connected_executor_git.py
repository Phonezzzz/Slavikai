"""Synthetic unit proof of the metadata-only publication boundary (not Git execution)."""

from pathlib import Path

import pytest

from core.managed_workspace import WorkspaceLimits, _snapshot_sha256
from core.workspace_python_execution import OwnerCommandCancelled
from shared.workspace_binding import WorkspacePublicationScopeExceeded


def fixture(root: Path) -> None:
    root.mkdir(mode=0o700)
    for name in (".git", ".git/refs", ".git/refs/heads"):
        (root / name).mkdir(mode=0o700)
    for name, content in {
        ".git/HEAD": "ref: refs/heads/master\n",
        ".git/refs/heads/master": "a" * 40 + "\n",
        ".git/config": (
            "[core]\n\trepositoryformatversion = 0\n[user]\n"
            "\tname = Synthetic\n\temail = synthetic@example.invalid\n"
        ),
        ".git/index": "synthetic original index",
        "source.py": "original source",
    }.items():
        path = root / name
        path.write_text(content)
        path.chmod(0o600)


def test_git_intent_exact_paths_and_protected_names() -> None:
    from executor.git_mutation import GitMutationIntent

    args = {"paths": ["src/main.py"], "expected_snapshot_sha256": "a" * 64}
    intent = GitMutationIntent.parse("workspace_git_stage", args)
    assert intent.paths == ("src/main.py",)
    for bad in (
        ".git/config",
        ".npmrc",
        "src/../other.py",
        "./src/main.py",
        "src/",
        "../foreign",
        "src//main.py",
        "/etc/passwd",
    ):
        with pytest.raises(ValueError):
            GitMutationIntent.parse("workspace_git_stage", {**args, "paths": [bad]})
    with pytest.raises(ValueError):
        GitMutationIntent.parse("workspace_git_commit", {**args, "message": "", "force": True})
    with pytest.raises(ValueError):
        GitMutationIntent.parse(
            "workspace_git_stage", {**args, "paths": ["src/main.py", "src/main.py"]}
        )


def test_git_only_publication_preserves_root_and_source_inode(tmp_path: Path) -> None:
    from core.managed_workspace import ManagedWorkspace
    from executor.files import root_identity
    from executor.git_mutation import GitMutationIntent, GitPublicationWorkspace

    root = tmp_path / "project"
    fixture(root)
    identity = root_identity(root)
    limits = WorkspaceLimits(10000, 100000, 100, 8)
    reader = ManagedWorkspace(
        root, principal_id="owner", identity=identity, parent_identity=root_identity(tmp_path)
    )
    before = reader.capture(reader.bind(principal_id="owner", session_id="run"), limits=limits)
    intent = GitMutationIntent.parse(
        "workspace_git_stage",
        {"paths": ["source.py"], "expected_snapshot_sha256": _snapshot_sha256(before)},
    )
    workspace = GitPublicationWorkspace(
        root,
        principal_id="owner",
        identity=identity,
        parent_identity=root_identity(tmp_path),
        intent=intent,
    )
    binding = workspace.bind(principal_id="owner", session_id="run")
    snapshot = workspace.capture(binding, limits=limits)
    stage = workspace.stage(snapshot)
    (stage.root / ".git/index").write_text("synthetic new index")
    source_inode = (root / "source.py").stat().st_ino
    _, changed, digest = workspace._publish(
        snapshot, stage, limits=limits, pre_exchange_guard=lambda: None
    )
    assert changed == frozenset({".git/index"}) and digest is not None
    assert root_identity(root) == identity
    assert (root / "source.py").stat().st_ino == source_inode
    assert (root / "source.py").read_text() == "original source"
    assert (root / ".git/index").read_text() == "synthetic new index"
    workspace.discard_retired(snapshot, stage)
    assert not stage.root.exists()


def test_git_publication_negative_content_delta_and_stop(tmp_path: Path) -> None:
    from core.managed_workspace import ManagedWorkspace
    from executor.files import root_identity
    from executor.git_mutation import GitMutationIntent, GitPublicationWorkspace

    root = tmp_path / "project"
    fixture(root)
    identity = root_identity(root)
    limits = WorkspaceLimits(10000, 100000, 100, 8)
    reader = ManagedWorkspace(
        root, principal_id="owner", identity=identity, parent_identity=root_identity(tmp_path)
    )
    before = reader.capture(reader.bind(principal_id="owner", session_id="run"), limits=limits)
    intent = GitMutationIntent.parse(
        "workspace_git_stage",
        {"paths": ["source.py"], "expected_snapshot_sha256": _snapshot_sha256(before)},
    )
    workspace = GitPublicationWorkspace(
        root,
        principal_id="owner",
        identity=identity,
        parent_identity=root_identity(tmp_path),
        intent=intent,
    )
    binding = workspace.bind(principal_id="owner", session_id="run")
    snapshot = workspace.capture(binding, limits=limits)
    stage = workspace.stage(snapshot)
    (stage.root / "source.py").write_text("unauthorized source mutation")
    with pytest.raises(WorkspacePublicationScopeExceeded):
        workspace._publish(snapshot, stage, limits=limits, pre_exchange_guard=lambda: None)
    assert (root / "source.py").read_text() == "original source"
    (stage.root / "source.py").write_text("original source")
    (stage.root / ".git/index").write_text("new index")

    def veto() -> None:
        raise OwnerCommandCancelled("STOP before Git metadata publication")

    with pytest.raises(OwnerCommandCancelled):
        workspace._publish(snapshot, stage, limits=limits, pre_exchange_guard=veto)
    assert (root / ".git/index").read_text() == "synthetic original index"
    assert root_identity(root) == identity


def test_git_operations_require_qualified_writable_device_not_file_handler(tmp_path: Path) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from executor.device import DeviceExecutor
    from shared.executor_protocol import ExecutorBinding, Operation

    root = tmp_path / "project"
    fixture(root)
    binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
    device = DeviceExecutor.create(
        tmp_path / "device.db", Ed25519PrivateKey.generate(), binding, root
    )
    args = {"paths": ["source.py"], "expected_snapshot_sha256": "a" * 64}
    denied = device.execute(Operation(binding, "run", "stage", "workspace_git_stage", args))
    assert denied.meta["execution_started"] is False
    assert denied.meta["reason_code"] == "executor_process_unavailable"
    assert "workspace_git_stage" not in device.capabilities()
    assert (root / ".git/index").read_text() == "synthetic original index"
    file_bypass = device.execute(
        Operation(
            binding,
            "run",
            "file",
            "workspace_write",
            {"path": ".git/index.txt", "content": "unauthorized"},
        )
    )
    assert not file_bypass.ok and file_bypass.meta["execution_started"] is False
    assert not (root / ".git/index.txt").exists()
