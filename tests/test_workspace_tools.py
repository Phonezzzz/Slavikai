from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import tools.terminal_tool as terminal_tool_module
import tools.workspace_tools as workspace_tools_module
from config.shell_config import ShellConfig
from core.managed_workspace import ManagedWorkspace
from shared.models import ToolRequest
from shared.workspace_binding import WorkspaceUnavailable
from tools.workspace_tools import (
    MAX_TREE_ENTRIES,
    WORKSPACE_ROOT,
    ApplyPatchTool,
    CreateFileTool,
    DeleteFileTool,
    ListFilesTool,
    MoveFileTool,
    ReadFileTool,
    RenameFileTool,
    RunCodeTool,
    WorkspaceTerminalRunTool,
    WriteFileTool,
    workspace_root_context,
)


def _make_request(name: str, args: dict[str, object]) -> ToolRequest:
    return ToolRequest(name=name, args=args)


def test_read_write_and_list_files() -> None:
    (WORKSPACE_ROOT / "nested").mkdir(parents=True, exist_ok=True)
    write = WriteFileTool()
    target_path = "nested/sample.txt"
    content = "line1\nline2\n"
    write_result = write.handle(
        _make_request("workspace_write", {"path": target_path, "content": content})
    )
    assert write_result.ok

    read = ReadFileTool().handle(_make_request("workspace_read", {"path": target_path}))
    assert read.ok
    assert read.data["output"] == content

    tree_result = ListFilesTool().handle(_make_request("workspace_list", {"recursive": True}))
    assert tree_result.ok
    paths = _flatten_paths(tree_result.data["tree"])
    assert target_path in paths


def test_workspace_read_returns_bounded_utf8_prefix() -> None:
    target_path = "bounded.txt"
    (WORKSPACE_ROOT / target_path).write_text("ab€tail", encoding="utf-8")

    result = ReadFileTool().handle(
        _make_request("workspace_read", {"path": target_path, "max_bytes": 4})
    )

    assert result.ok
    assert result.data["output"] == "ab"
    assert result.data["bytes_read"] == 2
    assert result.data["truncated"] is True


def test_workspace_read_rejects_invalid_utf8_prefix() -> None:
    target_path = "invalid.txt"
    (WORKSPACE_ROOT / target_path).write_bytes(b"ok\xffbad")

    result = ReadFileTool().handle(
        _make_request("workspace_read", {"path": target_path, "max_bytes": 6})
    )

    assert not result.ok
    assert "UTF-8" in (result.error or "")


def test_apply_patch_dry_run_and_apply() -> None:
    file_path = "patch_me.txt"
    WriteFileTool().handle(
        _make_request("workspace_write", {"path": file_path, "content": "hello\nworld\n"})
    )
    patch_text = "@@ -1,2 +1,2 @@\n-hello\n+HELLO\n world\n"
    tool = ApplyPatchTool()

    dry = tool.handle(
        _make_request(
            "workspace_patch",
            {"path": file_path, "patch": patch_text, "dry_run": True},
        )
    )
    assert dry.ok
    assert dry.data["dry_run"] is True
    # Файл не меняется после dry-run
    still_original = ReadFileTool().handle(_make_request("workspace_read", {"path": file_path}))
    assert still_original.data["output"].startswith("hello")

    applied = tool.handle(
        _make_request(
            "workspace_patch",
            {"path": file_path, "patch": patch_text, "dry_run": False},
        )
    )
    assert applied.ok
    updated = ReadFileTool().handle(_make_request("workspace_read", {"path": file_path}))
    assert updated.data["output"].startswith("HELLO")


def test_apply_patch_rejects_escape() -> None:
    tool = ApplyPatchTool()
    result = tool.handle(
        _make_request(
            "workspace_patch",
            {"path": "../etc/passwd", "patch": "@@ -1,1 +1,1 @@\n-a\n+b\n"},
        )
    )
    assert not result.ok
    assert "рабочей" in (result.error or "").lower()


def test_workspace_write_rejects_sibling_prefix_escape() -> None:
    sibling = WORKSPACE_ROOT.parent / f"{WORKSPACE_ROOT.name}2"
    sibling.mkdir(parents=True, exist_ok=True)
    target = sibling / "escape.txt"
    if target.exists():
        target.unlink()
    result = WriteFileTool().handle(
        _make_request("workspace_write", {"path": f"../{sibling.name}/escape.txt", "content": "x"})
    )
    assert not result.ok
    assert not target.exists()


def test_apply_patch_rejects_multifile_contract() -> None:
    file_path = "single_file.txt"
    WriteFileTool().handle(
        _make_request("workspace_write", {"path": file_path, "content": "one\ntwo\n"})
    )
    multi_file_patch = (
        "diff --git a/a.txt b/a.txt\n"
        "--- a/a.txt\n"
        "+++ b/a.txt\n"
        "@@ -1,1 +1,1 @@\n"
        "-a\n"
        "+A\n"
        "diff --git a/b.txt b/b.txt\n"
        "--- a/b.txt\n"
        "+++ b/b.txt\n"
        "@@ -1,1 +1,1 @@\n"
        "-b\n"
        "+B\n"
    )
    result = ApplyPatchTool().handle(
        _make_request(
            "workspace_patch",
            {"path": file_path, "patch": multi_file_patch},
        )
    )
    assert not result.ok
    assert "single-file" in (result.error or "").lower()


def test_workspace_scripts_are_unavailable_without_isolation(tmp_path: Path) -> None:
    # E04-T03 fix-pass #1: the script lives in an isolated tmp workspace —
    # never in the shared WORKSPACE_ROOT, which other tests rely on.
    workspace = tmp_path / "project"
    scripts_dir = workspace / "scripts"
    scripts_dir.mkdir(parents=True)
    good_script = scripts_dir / "hello.py"
    good_script.write_text("print('hi')\n", encoding="utf-8")

    with workspace_root_context(workspace):
        result_ok = RunCodeTool(timeout=2).handle(
            _make_request("workspace_run", {"path": "scripts/hello.py"})
        )
        assert not result_ok.ok
        assert result_ok.meta["reason_code"] == "sandbox_execution_unavailable"

        slow_script = scripts_dir / "sleepy.py"
        slow_script.write_text("import time\n\ntime.sleep(5)\n", encoding="utf-8")
        result_timeout = RunCodeTool(timeout=1).handle(
            _make_request("workspace_run", {"path": "scripts/sleepy.py"})
        )
        assert not result_timeout.ok
        assert result_timeout.meta["reason_code"] == "sandbox_execution_unavailable"


def test_run_code_reports_unknown_outcome_when_the_executor_phase_is_unestablished(
    tmp_path: Path,
) -> None:
    """E04-T03 fix-pass #1 (DOT FINDING 09:01): a ``WorkspaceUnavailable``
    escaping ``execute_python`` carries no phase — the same type also
    leaves ``stage.mark_settled()`` after the process started. The tool
    must not infer "never started" from the exception type: the outcome
    stays unknown and asks for an environment review. A genuine
    pre-launch refusal arrives as an outcome with reason
    ``sandbox_execution_unavailable`` (see the §9 negative test), never
    as a bare exception. The script lives in an isolated tmp workspace,
    never in the shared WORKSPACE_ROOT."""
    workspace = tmp_path / "project"
    scripts_dir = workspace / "scripts"
    scripts_dir.mkdir(parents=True)
    script = scripts_dir / "refused.py"
    script.write_text("print('hi')\n", encoding="utf-8")

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")

    class RefusingBackend:
        def execute_python(self, *args: object, **kwargs: object) -> object:
            raise WorkspaceUnavailable("bounded staging environment unavailable")

    with workspace_root_context(workspace):
        result = RunCodeTool(timeout=2, backend=RefusingBackend()).handle(
            ToolRequest(
                name="workspace_run",
                args={"path": "scripts/refused.py"},
                workspace_binding=binding,
            )
        )
    assert not result.ok
    assert result.meta["reason_code"] == "workspace_transport_unknown"
    assert result.meta["execution_started"] is None
    assert result.meta["execution_review_required"] is True


def test_run_code_reports_a_retained_stage_on_a_prelaunch_refusal(tmp_path: Path) -> None:
    """E04-T03 §6: a pre-launch refusal can still retain its staged snapshot.

    That happens when the container removal or the stage release was not
    confirmed, and a retained stage refuses every later run of the principal
    ('principal has active or retained staging', core/rootless_staging.py:283).
    The tool answered the bare ``sandbox_execution_failure()`` for this
    outcome, so the model saw a clean refusal with no review flag while the
    lane was in fact blocked.
    """
    from core.workspace_python_execution import WorkspacePythonOutcome

    workspace = tmp_path / "project"
    scripts_dir = workspace / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "refused.py").write_text("print('hi')\n", encoding="utf-8")

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")

    class RetainingBackend:
        def execute_python(self, *args: object, **kwargs: object) -> object:
            return WorkspacePythonOutcome(
                "unavailable", b"", b"", None, False, "sandbox_execution_unavailable", "retained"
            )

    with workspace_root_context(workspace):
        result = RunCodeTool(backend=RetainingBackend()).handle(
            ToolRequest(
                name="workspace_run",
                args={"path": "scripts/refused.py"},
                workspace_binding=binding,
            )
        )

    assert not result.ok
    assert result.meta["execution_review_required"] is True
    assert result.meta["publication"] == "retained"
    assert result.meta["execution_started"] is False
    assert "удержан" in (result.error or "")


def test_run_code_flags_a_retained_stage_without_a_started_process(tmp_path: Path) -> None:
    """E04-T03 §6: retention always spends the principal's staging slot.

    ``execution_review_required`` used to require ``execution_started is not
    False``, so an unstarted refusal that kept a retained stage told the model
    that no review was needed while the next run could not be admitted.
    """
    from core.workspace_python_execution import WorkspacePythonOutcome

    workspace = tmp_path / "project"
    scripts_dir = workspace / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "refused.py").write_text("print('hi')\n", encoding="utf-8")

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")

    class RetainingBackend:
        def execute_python(self, *args: object, **kwargs: object) -> object:
            return WorkspacePythonOutcome(
                "unavailable", b"", b"", None, False, "workspace_unavailable", "retained"
            )

    with workspace_root_context(workspace):
        result = RunCodeTool(backend=RetainingBackend()).handle(
            ToolRequest(
                name="workspace_run",
                args={"path": "scripts/refused.py"},
                workspace_binding=binding,
            )
        )

    assert not result.ok
    assert result.meta["execution_review_required"] is True
    assert result.meta["publication"] == "retained"
    assert result.meta["reason_code"] == "workspace_unavailable"


def test_run_code_default_timeout_fits_the_isolated_executor_lane(tmp_path: Path) -> None:
    """E04-T03 §6: the model-facing ``workspace_run`` must not expire on an
    ordinary script.

    With a 3 s default any run longer than three seconds produced a timeout
    outcome: ``unknown`` plus a retained staging slot, blocking the principal
    until a manual environment review. The executor lane's own budgets are
    larger (15 s per engine CLI call, 60 s for the container runner), so the
    default uses that budget and is forwarded to the backend unchanged.
    """
    from core.workspace_python_execution import WorkspacePythonOutcome

    workspace = tmp_path / "project"
    scripts_dir = workspace / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "slow.py").write_text("print('slow')\n", encoding="utf-8")

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")
    seen: list[object] = []

    class RecordingBackend:
        def execute_python(self, bound: object, script: object, **kwargs: object) -> object:
            seen.append(kwargs.get("timeout"))
            return WorkspacePythonOutcome("unavailable", b"", b"", None, False, "no_engine", "none")

    tool = RunCodeTool(backend=RecordingBackend())
    with workspace_root_context(workspace):
        result = tool.handle(
            ToolRequest(
                name="workspace_run",
                args={"path": "scripts/slow.py"},
                workspace_binding=binding,
            )
        )

    assert tool.timeout == 60
    assert seen == [60]
    assert not result.ok


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("workspace_output_limit", "лимит"),
        ("workspace_process_timeout", "таймаут"),
    ],
)
def test_run_code_names_a_known_stop_cause_instead_of_a_bare_unknown(
    tmp_path: Path, reason: str, expected: str
) -> None:
    """E04-T03 §6: ``unknown`` + retained stage stays the outcome, but the
    executor's own stop cause is known and must reach the model.

    Before this, an output-limit or timeout answer read as an unattributed
    "результат неизвестен", so the caller could not tell a bounded stop from
    a lost transport. Environment review and the retained stage are unchanged.
    """
    from core.workspace_python_execution import WorkspacePythonOutcome

    workspace = tmp_path / "project"
    scripts_dir = workspace / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "noisy.py").write_text("print('x' * 10)\n", encoding="utf-8")

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")

    class StoppedBackend:
        def execute_python(self, bound: object, script: object, **kwargs: object) -> object:
            return WorkspacePythonOutcome(
                "unknown", b"partial", b"", None, None, reason, "retained"
            )

    with workspace_root_context(workspace):
        result = RunCodeTool(backend=StoppedBackend()).handle(
            ToolRequest(
                name="workspace_run",
                args={"path": "scripts/noisy.py"},
                workspace_binding=binding,
            )
        )

    assert not result.ok
    assert expected in (result.error or "")
    assert "Результат исполнения неизвестен" not in (result.error or "")
    assert result.meta["reason_code"] == reason
    assert result.meta["execution_review_required"] is True
    assert result.meta["execution_started"] is None


def test_run_code_keeps_the_generic_unknown_when_the_cause_is_unknown(
    tmp_path: Path,
) -> None:
    from core.workspace_python_execution import WorkspacePythonOutcome

    workspace = tmp_path / "project"
    scripts_dir = workspace / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "lost.py").write_text("print('hi')\n", encoding="utf-8")

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")

    class LostBackend:
        def execute_python(self, bound: object, script: object, **kwargs: object) -> object:
            return WorkspacePythonOutcome(
                "unknown", b"", b"", None, None, "workspace_settlement_unknown", "retained"
            )

    with workspace_root_context(workspace):
        result = RunCodeTool(backend=LostBackend()).handle(
            ToolRequest(
                name="workspace_run",
                args={"path": "scripts/lost.py"},
                workspace_binding=binding,
            )
        )

    assert not result.ok
    assert "Результат исполнения неизвестен" in (result.error or "")
    assert result.meta["reason_code"] == "workspace_settlement_unknown"


def test_run_code_rejects_symlink_escape(tmp_path: Path) -> None:
    # E04-T03 fix-pass #1: isolated tmp workspace — the shared
    # WORKSPACE_ROOT must never be written to (or deleted) by a test.
    workspace = tmp_path / "project"
    scripts_dir = workspace / "scripts"
    scripts_dir.mkdir(parents=True)
    outside = tmp_path / "outside.py"
    outside.write_text("print('LEAK')\n", encoding="utf-8")
    link = scripts_dir / "escape_link.py"
    try:
        link.symlink_to(outside)
    except OSError:
        return
    with workspace_root_context(workspace):
        result = RunCodeTool(timeout=2).handle(
            _make_request("workspace_run", {"path": "scripts/escape_link.py"})
        )
    assert not result.ok
    assert "вне рабочей директории" in (result.error or "")


def test_workspace_create_rename_move_delete_file() -> None:
    create_result = CreateFileTool().handle(
        _make_request(
            "workspace_create",
            {"path": "ops/new_file.txt", "content": "hello", "overwrite": False},
        )
    )
    assert create_result.ok

    rename_result = RenameFileTool().handle(
        _make_request(
            "workspace_rename",
            {"old_path": "ops/new_file.txt", "new_path": "ops/renamed_file.txt"},
        )
    )
    assert rename_result.ok

    move_result = MoveFileTool().handle(
        _make_request(
            "workspace_move",
            {"from_path": "ops/renamed_file.txt", "to_path": "ops/moved/file.txt"},
        )
    )
    assert move_result.ok

    moved_read = ReadFileTool().handle(
        _make_request("workspace_read", {"path": "ops/moved/file.txt"})
    )
    assert moved_read.ok
    assert moved_read.data.get("output") == "hello"

    delete_result = DeleteFileTool().handle(
        _make_request("workspace_delete", {"path": "ops/moved/file.txt", "recursive": False})
    )
    assert delete_result.ok

    read_deleted = ReadFileTool().handle(
        _make_request("workspace_read", {"path": "ops/moved/file.txt"})
    )
    assert not read_deleted.ok


def test_workspace_rename_move_reject_extensionless_targets() -> None:
    """Rename/Move must not bypass the extension policy enforced by Create/Write."""
    shutil.rmtree(WORKSPACE_ROOT / "ext_policy", ignore_errors=True)
    src = "ext_policy/source.py"
    CreateFileTool().handle(
        _make_request("workspace_create", {"path": src, "content": "x", "overwrite": False})
    )

    rename_extensionless = RenameFileTool().handle(
        _make_request("workspace_rename", {"old_path": src, "new_path": "ext_policy/README"})
    )
    assert not rename_extensionless.ok
    assert "Расширение файла запрещено" in (rename_extensionless.error or "")

    move_extensionless = MoveFileTool().handle(
        _make_request("workspace_move", {"from_path": src, "to_path": "ext_policy/notes"})
    )
    assert not move_extensionless.ok
    assert "Расширение файла запрещено" in (move_extensionless.error or "")

    read_still = ReadFileTool().handle(_make_request("workspace_read", {"path": src}))
    assert read_still.ok

    rename_allowed = RenameFileTool().handle(
        _make_request("workspace_rename", {"old_path": src, "new_path": "ext_policy/notes.md"})
    )
    assert rename_allowed.ok
    assert (WORKSPACE_ROOT / "ext_policy" / "notes.md").exists()


def test_workspace_rename_move_dir_without_extension_allowed() -> None:
    """Directory rename/move targets keep arbitrary names (extension policy is for files)."""
    shutil.rmtree(WORKSPACE_ROOT / "ext_policy_dir", ignore_errors=True)
    shutil.rmtree(WORKSPACE_ROOT / "appdir", ignore_errors=True)
    (WORKSPACE_ROOT / "ext_policy_dir" / "nested").mkdir(parents=True, exist_ok=True)
    CreateFileTool().handle(
        _make_request(
            "workspace_create",
            {"path": "ext_policy_dir/nested/inner.txt", "content": "x", "overwrite": False},
        )
    )

    rename_dir = RenameFileTool().handle(
        _make_request(
            "workspace_rename",
            {"old_path": "ext_policy_dir", "new_path": "appdir"},
        )
    )
    assert rename_dir.ok
    assert (WORKSPACE_ROOT / "appdir" / "nested" / "inner.txt").exists()

    move_dir = MoveFileTool().handle(
        _make_request(
            "workspace_move",
            {"from_path": "appdir/nested", "to_path": "appdir/data"},
        )
    )
    assert move_dir.ok
    assert (WORKSPACE_ROOT / "appdir" / "data" / "inner.txt").exists()


def test_workspace_delete_rejects_root_and_allows_recursive_dir_delete() -> None:
    nested_dir = WORKSPACE_ROOT / "ops" / "to_remove"
    shutil.rmtree(nested_dir, ignore_errors=True)
    nested_dir.mkdir(parents=True, exist_ok=True)
    (nested_dir / "tmp.txt").write_text("x", encoding="utf-8")

    root_delete = DeleteFileTool().handle(
        _make_request("workspace_delete", {"path": ".", "recursive": True})
    )
    assert not root_delete.ok
    assert "корня workspace" in (root_delete.error or "")
    assert WORKSPACE_ROOT.exists()

    dir_delete = DeleteFileTool().handle(
        _make_request("workspace_delete", {"path": "ops/to_remove", "recursive": True})
    )
    assert dir_delete.ok
    assert not nested_dir.exists()


def test_workspace_terminal_cwd_does_not_qualify_execution(monkeypatch) -> None:
    monkeypatch.setattr(
        terminal_tool_module,
        "load_shell_config",
        lambda path: ShellConfig(
            allowed_commands=["echo"],
            timeout_seconds=5,
            max_output_chars=2000,
            sandbox_root="sandbox",
        ),
    )
    command_result = WorkspaceTerminalRunTool().handle(
        _make_request("workspace_terminal_run", {"command": "echo ok", "cwd_mode": "session_root"})
    )
    assert not command_result.ok
    assert command_result.meta["reason_code"] == "sandbox_execution_unavailable"
    assert "exit_code" not in command_result.data


def test_workspace_list_returns_tree_meta_and_truncates_by_max_entries(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(workspace_tools_module, "WORKSPACE_ROOT", tmp_path)
    workspace_tools_module.set_workspace_root(None)
    monkeypatch.setattr(workspace_tools_module, "MAX_TREE_ENTRIES", 5)
    monkeypatch.setattr(workspace_tools_module, "MAX_CHILDREN_PER_DIR", 100)
    for idx in range(10):
        (tmp_path / f"f{idx}.txt").write_text("x", encoding="utf-8")

    result = ListFilesTool().handle(_make_request("workspace_list", {"recursive": False}))
    assert result.ok
    tree = result.data.get("tree")
    assert isinstance(tree, list)
    assert len(tree) == 5
    tree_meta = result.data.get("tree_meta")
    assert isinstance(tree_meta, dict)
    assert tree_meta.get("truncated") is True
    reasons = tree_meta.get("truncated_reasons")
    assert isinstance(reasons, list)
    assert "max_entries" in reasons
    assert tree_meta.get("returned_entries") == 5
    assert tree_meta.get("max_entries") == 5


def test_workspace_list_marks_children_truncated_per_dir(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(workspace_tools_module, "WORKSPACE_ROOT", tmp_path)
    workspace_tools_module.set_workspace_root(None)
    monkeypatch.setattr(workspace_tools_module, "MAX_TREE_ENTRIES", MAX_TREE_ENTRIES)
    monkeypatch.setattr(workspace_tools_module, "MAX_CHILDREN_PER_DIR", 2)

    nested = tmp_path / "many"
    nested.mkdir(parents=True, exist_ok=True)
    for idx in range(3):
        (nested / f"child{idx}.txt").write_text("x", encoding="utf-8")

    result = ListFilesTool().handle(_make_request("workspace_list", {"recursive": True}))
    assert result.ok
    tree = result.data.get("tree")
    assert isinstance(tree, list)
    many_node = next(
        (item for item in tree if isinstance(item, dict) and item.get("name") == "many"),
        None,
    )
    assert isinstance(many_node, dict)
    assert many_node.get("children_truncated") is True
    children = many_node.get("children")
    assert isinstance(children, list)
    assert len(children) == 2
    tree_meta = result.data.get("tree_meta")
    assert isinstance(tree_meta, dict)
    assert tree_meta.get("truncated") is True
    reasons = tree_meta.get("truncated_reasons")
    assert isinstance(reasons, list)
    assert "max_children_per_dir" in reasons
    assert tree_meta.get("max_children_per_dir") == 2


def test_workspace_list_respects_max_depth() -> None:
    base = WORKSPACE_ROOT / "depth_test"
    shutil.rmtree(base, ignore_errors=True)
    nested = base / "a" / "b"
    nested.mkdir(parents=True, exist_ok=True)
    (nested / "leaf.txt").write_text("leaf", encoding="utf-8")

    result = ListFilesTool().handle(
        _make_request("workspace_list", {"path": "depth_test", "recursive": True, "max_depth": 0})
    )
    assert result.ok
    tree = result.data.get("tree")
    assert isinstance(tree, list)
    a_node = next(
        (item for item in tree if isinstance(item, dict) and item.get("name") == "a"),
        None,
    )
    assert isinstance(a_node, dict)
    children = a_node.get("children")
    assert children is None or children == []
    tree_meta = result.data.get("tree_meta")
    assert isinstance(tree_meta, dict)
    assert tree_meta.get("max_depth_applied") == 0
    shutil.rmtree(base, ignore_errors=True)


def test_workspace_root_context_isolation(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(workspace_tools_module, "WORKSPACE_ROOT", tmp_path / "default")
    default_root = workspace_tools_module.WORKSPACE_ROOT
    default_root.mkdir(parents=True, exist_ok=True)
    isolated = tmp_path / "isolated"
    isolated.mkdir(parents=True, exist_ok=True)

    assert workspace_tools_module.get_workspace_root() == default_root
    with workspace_root_context(isolated):
        assert workspace_tools_module.get_workspace_root() == isolated
    assert workspace_tools_module.get_workspace_root() == default_root


def _flatten_paths(tree: list[dict[str, object]]) -> set[str]:
    collected: set[str] = set()
    for node in tree:
        if node.get("type") == "file":
            path = str(node.get("path") or "")
            collected.add(path)
        for child in node.get("children", []) or []:
            collected.update(_flatten_paths([child]))
    return collected


def test_workspace_git_operations_are_unavailable_without_spawning(tmp_path, monkeypatch):
    from server.http.common.workspace_git import git_commit, git_stage, git_status, git_unstage

    calls = []
    monkeypatch.setattr("subprocess.run", lambda *a, **k: calls.append(a))
    status = git_status(tmp_path)
    assert status["ok"] is False
    assert "изолированная среда" in status["error"]
    for operation in (git_stage, git_unstage):
        assert operation(tmp_path, ["-name with spaces.txt"])[0] is False
        assert operation(tmp_path, all_files=True)[0] is False
    assert git_commit(tmp_path, "commit")[0] is False
    assert calls == []


def test_parse_git_operation_paths_preserves_exact_filename() -> None:
    from server.http.common.workspace_git import parse_git_operation_paths

    paths, all_flag = parse_git_operation_paths([" leading.txt", "trailing.txt "], None)
    assert all_flag is False
    assert paths == [" leading.txt", "trailing.txt "]


def test_parse_git_operation_paths_whitespace_only_rejected() -> None:
    from server.http.common.workspace_git import parse_git_operation_paths

    try:
        parse_git_operation_paths(["   "], None)
        raise AssertionError("whitespace-only path must be rejected")
    except ValueError:
        pass


def test_parse_git_operation_paths_all_true_requires_no_paths() -> None:
    from server.http.common.workspace_git import parse_git_operation_paths

    paths, all_flag = parse_git_operation_paths(None, True)
    assert all_flag is True
    assert paths is None

    try:
        parse_git_operation_paths(["a.txt"], True)
        raise AssertionError("all=true with paths must be rejected")
    except ValueError:
        pass


def test_parse_git_operation_paths_strict_all_validation() -> None:
    from server.http.common.workspace_git import parse_git_operation_paths

    for bad_all in ("yes", 1):
        try:
            parse_git_operation_paths(None, bad_all)
            raise AssertionError("non-bool all must be rejected")
        except ValueError:
            pass
    for payload_paths, payload_all in ((None, None), (None, False)):
        try:
            parse_git_operation_paths(payload_paths, payload_all)
            raise AssertionError("missing paths and all=false must be rejected")
        except ValueError:
            pass
    paths, all_flag = parse_git_operation_paths(["a.txt", "b.txt"], False)
    assert all_flag is False
    assert paths == ["a.txt", "b.txt"]


def test_workspace_write_create_report_existed() -> None:
    # F1 (Codex round 12): write/create results report whether the
    # path existed before the effect — the trusted fact the binder
    # needs to tell a fresh creation from a replacement.
    shutil.rmtree(WORKSPACE_ROOT / "r12_facts", ignore_errors=True)
    fresh = WriteFileTool().handle(
        _make_request("workspace_write", {"path": "r12_facts/w.txt", "content": "first"})
    )
    assert fresh.ok
    assert fresh.data["existed"] is False
    replaced = WriteFileTool().handle(
        _make_request("workspace_write", {"path": "r12_facts/w.txt", "content": "second"})
    )
    assert replaced.ok
    assert replaced.data["existed"] is True
    created = CreateFileTool().handle(
        _make_request("workspace_create", {"path": "r12_facts/c.txt", "content": "one"})
    )
    assert created.ok
    assert created.data["existed"] is False
    recreated = CreateFileTool().handle(
        _make_request(
            "workspace_create",
            {"path": "r12_facts/c.txt", "content": "two", "overwrite": True},
        )
    )
    assert recreated.ok
    assert recreated.data["existed"] is True
    shutil.rmtree(WORKSPACE_ROOT / "r12_facts", ignore_errors=True)


def test_workspace_rename_move_report_destination_facts() -> None:
    # F1 (Codex round 12): rename/move results report the
    # destination's trusted effect-time facts — it never pre-existed
    # (the handler fails when it does) and what type the moved
    # object is — so the binder never has to infer the kind from
    # bind-time state.
    shutil.rmtree(WORKSPACE_ROOT / "r12_facts", ignore_errors=True)
    (WORKSPACE_ROOT / "r12_facts").mkdir(parents=True)
    (WORKSPACE_ROOT / "r12_facts" / "a.txt").write_text("x", encoding="utf-8")
    (WORKSPACE_ROOT / "r12_facts" / "dir").mkdir()
    (WORKSPACE_ROOT / "r12_facts" / "dir" / "inner.txt").write_text("y", encoding="utf-8")

    renamed = RenameFileTool().handle(
        _make_request(
            "workspace_rename",
            {"old_path": "r12_facts/a.txt", "new_path": "r12_facts/b.txt"},
        )
    )
    assert renamed.ok
    assert renamed.data["destination_existed"] is False
    assert renamed.data["destination_is_dir"] is False

    moved_dir = MoveFileTool().handle(
        _make_request(
            "workspace_move",
            {"from_path": "r12_facts/dir", "to_path": "r12_facts/moved_dir"},
        )
    )
    assert moved_dir.ok
    assert moved_dir.data["destination_existed"] is False
    assert moved_dir.data["destination_is_dir"] is True
    assert (WORKSPACE_ROOT / "r12_facts" / "moved_dir" / "inner.txt").exists()
    shutil.rmtree(WORKSPACE_ROOT / "r12_facts", ignore_errors=True)


@pytest.mark.parametrize(
    ("reason", "cause"),
    [
        ("workspace_output_limit", "лимиту вывода"),
        ("workspace_process_timeout", "таймаут"),
    ],
)
def test_run_code_names_the_stop_cause_and_keeps_termination_unconfirmed_separate(
    tmp_path: Path, reason: str, cause: str
) -> None:
    """DOT P2 на #258: «скрипт прерван» — утверждение о процессе, которого у
    сборщика вывода нет.

    Таймаут ``_collect`` снимает attached-клиент, а не контейнер; лимит вывода
    прекращает запись. Поэтому ответ обязан назвать причину остановки и
    отдельно — что завершение скрипта не подтверждено.
    """
    from core.workspace_python_execution import WorkspacePythonOutcome

    workspace = tmp_path / "project"
    scripts_dir = workspace / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "noisy.py").write_text("print('x' * 10)\n", encoding="utf-8")

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")

    class StoppedBackend:
        def execute_python(self, bound: object, script: object, **kwargs: object) -> object:
            return WorkspacePythonOutcome(
                "unknown", b"partial", b"", None, None, reason, "retained"
            )

    with workspace_root_context(workspace):
        result = RunCodeTool(backend=StoppedBackend()).handle(
            ToolRequest(
                name="workspace_run",
                args={"path": "scripts/noisy.py"},
                workspace_binding=binding,
            )
        )

    error = result.error or ""
    assert not result.ok
    assert cause in error
    assert "не подтверждено" in error
    assert "прерван" not in error
    assert result.meta["reason_code"] == reason
    assert result.meta["execution_review_required"] is True


@pytest.mark.parametrize(
    "reason",
    ["workspace_unavailable", "sandbox_execution_unavailable"],
)
def test_run_code_keeps_the_retained_container_binding_out_of_the_model_answer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, reason: str
) -> None:
    """DOT P2 на #262: привязку удержанного stage к контейнеру получает
    служебный журнал, а не модель.

    Имя операции и подтверждённый ID нужны для сверки с engine; в ``data`` и
    ``meta`` ответа инструмента их быть не должно. Оба кода проверяются
    отдельно: реальный ``WorkspaceAdmissionUnconfirmed`` несёт
    ``workspace_unavailable``, и запись не должна зависеть от типа отказа
    (Codex finding P2 на #263).
    """
    from core.workspace_python_execution import WorkspacePythonOutcome

    workspace = tmp_path / "project"
    scripts_dir = workspace / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "refused.py").write_text("print('hi')\n", encoding="utf-8")

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")

    class RetainingBackend:
        def execute_python(self, bound: object, script: object, **kwargs: object) -> object:
            return WorkspacePythonOutcome(
                "unavailable",
                b"",
                b"",
                None,
                False,
                reason,
                "retained",
                tmp_path / "retained-stage",
                container_id="synthetic-cid",
                retained_operation="slavikai-workspace-operation",
            )

    with caplog.at_level("WARNING", logger="SlavikAI.Workspace"):
        with workspace_root_context(workspace):
            result = RunCodeTool(backend=RetainingBackend()).handle(
                ToolRequest(
                    name="workspace_run",
                    args={"path": "scripts/refused.py"},
                    workspace_binding=binding,
                )
            )

    assert not result.ok
    assert result.meta["publication"] == "retained"
    answer = f"{result.error or ''}{result.data}{result.meta}"
    assert "synthetic-cid" not in answer
    assert "slavikai-workspace-operation" not in answer
    assert "slavikai-workspace-operation" in caplog.text
    assert "synthetic-cid" in caplog.text
