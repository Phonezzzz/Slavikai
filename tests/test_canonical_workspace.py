"""E04-T02: canonical workspace filesystem — acceptance tests.

Covers the contractual slice S1–S6 (docs/refinement/E04-T02.md §14) and the
mandatory tests of §10. DEC-E04-T02-Q1-001: the canonical backend is
ManagedWorkspace; without a binding a file operation is refused with a typed
error and never executes. workspace_run keeps its own fail-closed path
(RunCodeTool returns sandbox_execution_failure without a backend/binding)
and is not part of the file scope.
"""

from __future__ import annotations

import errno
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest

from core.approval_policy import ApprovalContext
from core.managed_workspace import ManagedWorkspace, WorkspaceAccess, WorkspaceLimits
from core.tool_gateway import (
    _CONNECTED_GIT,
    _CONNECTED_ONLY,
    _WORKSPACE_OPERATIONS,
    _WORKSPACE_READERS,
    _WORKSPACE_WRITERS,
    AutoFileEffects,
    ToolGateway,
)
from shared.models import ToolRequest, ToolResult
from shared.workspace_binding import WorkspaceConflict, WorkspaceUnavailable
from tools.tool_descriptors import TOOL_METADATA
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry
from tools.workspace_tools import (
    ApplyPatchTool,
    CreateFileTool,
    DeleteFileTool,
    ListFilesTool,
    MoveFileTool,
    ReadFileTool,
    RenameFileTool,
    RunCodeTool,
    SearchFilesTool,
    WriteFileTool,
    workspace_root_context,
)

LIMITS = WorkspaceLimits(file_bytes=1024, total_bytes=4096, entries=20, depth=8)

WRITERS = (
    "workspace_write",
    "workspace_create",
    "workspace_rename",
    "workspace_move",
    "workspace_delete",
    "workspace_patch",
)
READERS = ("workspace_read", "workspace_list", "workspace_search")


def _make_workspace(tmp_path: Path, principal: str = "alice"):
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace = ManagedWorkspace.create(parent, principal_id=principal)
    access = WorkspaceAccess(workspace, principal, "chat-a")
    return workspace, access


def _registry(tmp_path: Path, *, with_run: bool = False) -> ToolRegistry:
    registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "tools.log"))
    registry.register("workspace_list", ListFilesTool(), capability="read")
    registry.register("workspace_read", ReadFileTool(), capability="read")
    registry.register("workspace_write", WriteFileTool(), capability="write")
    registry.register("workspace_create", CreateFileTool(), capability="write")
    registry.register("workspace_rename", RenameFileTool(), capability="write")
    registry.register("workspace_move", MoveFileTool(), capability="write")
    registry.register(
        "workspace_delete",
        DeleteFileTool(),
        capability="write",
        risk_classes=["write", "destructive"],
    )
    registry.register("workspace_patch", ApplyPatchTool(), capability="write")
    registry.register("workspace_search", SearchFilesTool(), capability="read")
    if with_run:
        registry.register(
            "workspace_run", RunCodeTool(), capability="exec", risk_classes=["execute"]
        )
    registry.set_execution_policy(mode="auto")
    return registry


def _gateway(
    registry: ToolRegistry,
    *,
    access: WorkspaceAccess | None = None,
    session: str = "chat-a",
    effects: AutoFileEffects | None = None,
) -> ToolGateway:
    return ToolGateway(
        registry,
        approval_context=ApprovalContext(False, session, set()),
        workspace_access=access,
        auto_file_effects=effects,
    )


def _assert_unavailable(result: ToolResult) -> None:
    assert not result.ok
    assert (result.meta or {}).get("reason_code") == "workspace_unavailable"
    assert (result.meta or {}).get("execution_started") is False


# --- S4 / §9.3: no binding -> typed refusal, no effect -----------------------


def test_write_without_binding_refused_and_file_absent(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    gateway = _gateway(registry)
    with workspace_root_context(tmp_path):
        result = gateway.call(ToolRequest("workspace_write", {"path": "nope.txt", "content": "x"}))
    _assert_unavailable(result)
    assert not (tmp_path / "nope.txt").exists()


@pytest.mark.parametrize("name", READERS)
def test_readers_without_binding_refused(tmp_path: Path, name: str) -> None:
    registry = _registry(tmp_path)
    gateway = _gateway(registry)
    with workspace_root_context(tmp_path):
        result = gateway.call(ToolRequest(name, {"path": "x.txt"}))
    _assert_unavailable(result)


@pytest.mark.parametrize("name", WRITERS)
def test_all_writers_refused_without_binding(tmp_path: Path, name: str) -> None:
    registry = _registry(tmp_path)
    gateway = _gateway(registry)
    args: dict[str, object] = {"path": "x.txt", "content": "x"}
    if name == "workspace_rename":
        args = {"old_path": "x.txt", "new_path": "y.txt"}
    elif name == "workspace_move":
        args = {"from_path": "x.txt", "to_path": "y.txt"}
    elif name == "workspace_patch":
        args = {"path": "x.txt", "patch": "@@ -1 +1 @@\n-a\n+b\n"}
    elif name == "workspace_delete":
        args = {"path": "x.txt"}
    with workspace_root_context(tmp_path):
        result = gateway.call(ToolRequest(name, args))
    _assert_unavailable(result)


def test_write_with_foreign_session_root_refused(tmp_path: Path) -> None:
    """The exact defect: session root != managed root -> binding None -> refuse.

    Before the fix the call reached the registry without guard, revision or
    budget and wrote the file. Now it is a typed refusal and nothing is
    written.
    """
    workspace, access = _make_workspace(tmp_path)
    other = tmp_path / "elsewhere"
    other.mkdir()
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with workspace_root_context(other):
        result = gateway.call(ToolRequest("workspace_write", {"path": "evil.txt", "content": "x"}))
    _assert_unavailable(result)
    assert not (other / "evil.txt").exists()
    assert not (workspace.root / "evil.txt").exists()


def test_overlapping_session_root_refused(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    # Session root is the parent of the managed root: overlap protection.
    with workspace_root_context(tmp_path / "managed"):
        result = gateway.call(ToolRequest("workspace_write", {"path": "evil.txt", "content": "x"}))
    _assert_unavailable(result)


def test_ui_style_write_without_binding_refused(tmp_path: Path) -> None:
    """_call_workspace_tool delegates to agent.call_tool (raw_input 'ui:...').

    The UI write path goes through the same gateway.call, so without a
    managed workspace it is refused and nothing is written.
    """
    from core.agent import Agent
    from llm.brain_base import Brain
    from llm.types import LLMResult, ModelConfig
    from shared.models import LLMMessage

    class StaticBrain(Brain):
        def generate(
            self, messages: list[LLMMessage], config: ModelConfig | None = None
        ) -> LLMResult:
            del messages, config
            return LLMResult(text="ok")

    agent = Agent(
        brain=StaticBrain(),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
    )
    agent.memory.get_recent = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.memory.get_user_prefs = lambda: []  # type: ignore[attr-defined]
    agent.vectors.search = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.runtime_mode = "act"
    agent.set_session_context("s", {"FS_DELETE_OVERWRITE"})
    with workspace_root_context(tmp_path):
        result = agent.call_tool(
            "workspace_write",
            {"path": "ui.txt", "content": "hi\n"},
            raw_input="ui:workspace_write ui.txt",
        )
    _assert_unavailable(result)
    assert not (tmp_path / "ui.txt").exists()


# --- S1/S2: binding comes only from the server -------------------------------


class _CapturingRegistry:
    """Records the request the gateway forwards (and its effect guard)."""

    def __init__(self) -> None:
        self.calls: list[tuple[ToolRequest, object]] = []

    def call(
        self,
        request: ToolRequest,
        *,
        bypass_safe_mode: bool = False,
        confirmed_decision: bool = False,
        effect_guard: object | None = None,
        policy: object = None,
    ) -> ToolResult:
        del bypass_safe_mode, confirmed_decision, policy
        # Mirror the real registry (tool_registry.py): the guard is entered
        # around the handler, so a mutation guard actually bumps revision.
        guard = effect_guard if effect_guard is not None else nullcontext()
        with guard:
            self.calls.append((request, effect_guard))
            return ToolResult.success({"ok": True})

    def get_descriptor(self, name: str) -> None:
        del name
        return None

    def get_risk_classes(self, name: str) -> set[str]:
        del name
        return set()

    def get_capability(self, name: str) -> str:
        del name
        return "read"


def test_forged_binding_args_do_not_change_binding(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _CapturingRegistry()
    gateway = ToolGateway(
        registry,  # type: ignore[arg-type]
        approval_context=ApprovalContext(False, "chat-a", set()),
        workspace_access=access,
    )
    forged = {"workspace_id": "forged", "revision": "forged"}
    # Capture the expected binding before the call: the mutation guard
    # bumps the revision, so a bind() taken afterwards would differ.
    expected = access.bind()
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_write",
                {
                    "path": "x.txt",
                    "content": "x",
                    "workspace_id": "forged",
                    "revision": "forged",
                    "workspace_binding": forged,
                },
            )
        )
    assert result.ok
    assert len(registry.calls) == 1
    forwarded, guard = registry.calls[0]
    assert guard is not None
    assert forwarded.workspace_binding == expected
    assert forwarded.workspace_binding is not None
    assert forwarded.workspace_binding.workspace_id == expected.workspace_id


def test_foreign_session_context_refused(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    # Approval context session differs from the access session.
    gateway = _gateway(registry, access=access, session="chat-other")
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_write", {"path": "x.txt", "content": "x"}))
    _assert_unavailable(result)
    assert not (workspace.root / "x.txt").exists()


# --- S3 / §9.4: revision semantics -------------------------------------------


def test_mutation_bumps_revision_on_success_and_on_error(tmp_path: Path) -> None:
    workspace, _ = _make_workspace(tmp_path)
    first = workspace.bind(principal_id="alice", session_id="chat-a")
    with workspace.mutation(first):
        (workspace.root / "a.txt").write_text("a")
    second = workspace.bind(principal_id="alice", session_id="chat-a")
    assert second.revision != first.revision
    with pytest.raises(RuntimeError, match="boom"):
        with workspace.mutation(second):
            raise RuntimeError("boom")
    third = workspace.bind(principal_id="alice", session_id="chat-a")
    assert third.revision != second.revision


def test_inspection_does_not_bump_revision(tmp_path: Path) -> None:
    workspace, _ = _make_workspace(tmp_path)
    first = workspace.bind(principal_id="alice", session_id="chat-a")
    with workspace.inspection(first):
        pass
    second = workspace.bind(principal_id="alice", session_id="chat-a")
    assert second.revision == first.revision


def test_no_binding_refusal_does_not_bump_revision(tmp_path: Path) -> None:
    workspace, _ = _make_workspace(tmp_path)
    before = workspace.bind(principal_id="alice", session_id="chat-a")
    registry = _registry(tmp_path)
    gateway = _gateway(registry)
    with workspace_root_context(tmp_path):
        result = gateway.call(ToolRequest("workspace_write", {"path": "x.txt", "content": "x"}))
    _assert_unavailable(result)
    after = workspace.bind(principal_id="alice", session_id="chat-a")
    assert after.revision == before.revision


def test_publish_bumps_revision_and_invalidates_old_binding(tmp_path: Path) -> None:
    workspace, _ = _make_workspace(tmp_path)
    binding = workspace.bind(principal_id="alice", session_id="chat-a")
    snapshot = workspace.capture(binding, limits=LIMITS)
    stage = workspace.stage(snapshot)
    (stage.root / "new.txt").write_text("new")
    published = workspace.publish(snapshot, stage, limits=LIMITS)
    assert published.revision != binding.revision
    with pytest.raises(WorkspaceConflict, match="revision"):
        workspace.capture(binding, limits=LIMITS)


# --- guard on every operation (§10) ------------------------------------------


def test_each_operation_passes_through_guard(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _CapturingRegistry()
    gateway = ToolGateway(
        registry,  # type: ignore[arg-type]
        approval_context=ApprovalContext(False, "chat-a", set()),
        workspace_access=access,
    )
    before = workspace.bind(principal_id="alice", session_id="chat-a").revision
    calls: dict[str, dict[str, object]] = {
        "workspace_list": {"path": ""},
        "workspace_read": {"path": "x.txt"},
        "workspace_search": {"query": "x"},
        "workspace_write": {"path": "x.txt", "content": "x"},
        "workspace_create": {"path": "x.txt", "content": "x"},
        "workspace_rename": {"old_path": "x.txt", "new_path": "y.txt"},
        "workspace_move": {"from_path": "x.txt", "to_path": "y.txt"},
        "workspace_delete": {"path": "x.txt"},
        "workspace_patch": {"path": "x.txt", "patch": "@@ -1 +1 @@\n-a\n+b\n"},
    }
    with workspace_root_context(workspace.root):
        for name, args in calls.items():
            result = gateway.call(ToolRequest(name, args))
            assert result.ok, (name, result.error)
    assert [request.name for request, _ in registry.calls] == list(calls)
    assert all(guard is not None for _, guard in registry.calls)
    # Writers went through the mutation guard (revision bumped).
    after = workspace.bind(principal_id="alice", session_id="chat-a").revision
    assert after != before


def test_readers_do_not_bump_revision_through_gateway(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "x.txt").write_text("hello\n")
    before = workspace.bind(principal_id="alice", session_id="chat-a").revision
    with workspace_root_context(workspace.root):
        assert gateway.call(ToolRequest("workspace_read", {"path": "x.txt"})).ok
        assert gateway.call(ToolRequest("workspace_list", {"path": ""})).ok
        assert gateway.call(ToolRequest("workspace_search", {"query": "hello"})).ok
    after = workspace.bind(principal_id="alice", session_id="chat-a").revision
    assert after == before


# --- S5 / §9 negative 3: containment -----------------------------------------


@pytest.mark.parametrize("bad_path", ["../outside.txt", "/etc/passwd", "a/../../outside.txt"])
@pytest.mark.parametrize("name", ["workspace_write", "workspace_patch", "workspace_delete"])
def test_path_traversal_rejected(tmp_path: Path, bad_path: str, name: str) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "a.txt").write_text("a\n")
    args: dict[str, object] = {"path": bad_path, "content": "x"}
    if name == "workspace_patch":
        args = {"path": bad_path, "patch": "@@ -1 +1 @@\n-a\n+b\n"}
    elif name == "workspace_delete":
        args = {"path": bad_path}
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest(name, args))
    assert not result.ok
    assert not (tmp_path / "outside.txt").exists()


def test_symlink_escape_rejected(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (workspace.root / "link.txt").symlink_to(outside)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with workspace_root_context(workspace.root):
        write = gateway.call(
            ToolRequest("workspace_write", {"path": "link.txt", "content": "pwned"})
        )
        assert not write.ok
        read = gateway.call(ToolRequest("workspace_read", {"path": "link.txt"}))
        assert not read.ok
    assert outside.read_text() == "secret"


def test_move_destination_escape_rejected(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    (workspace.root / "a.txt").write_text("a\n")
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_move", {"from_path": "a.txt", "to_path": "../escaped.txt"})
        )
    assert not result.ok
    assert (workspace.root / "a.txt").exists()
    assert not (tmp_path / "escaped.txt").exists()


# --- S5 GAP-WALK fix (DOT P1, PR #234): list/search must not follow links out
# --- of the root; one common path check for list/search, incl. start path ---


def _tree_names(tree: list) -> set[str]:
    names: set[str] = set()
    for node in tree:
        if isinstance(node, dict):
            names.add(str(node.get("name")))
            children = node.get("children")
            if isinstance(children, list):
                names |= _tree_names(children)
    return names


def _tree_paths(tree: list) -> set[str]:
    paths: set[str] = set()
    for node in tree:
        if isinstance(node, dict):
            paths.add(str(node.get("path")))
            children = node.get("children")
            if isinstance(children, list):
                paths |= _tree_paths(children)
    return paths


def _list_tree(workspace, access, tmp_path: Path, **args) -> list:
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_list", args))
    assert result.ok, result.error
    tree = result.data.get("tree")
    assert isinstance(tree, list)
    return tree


def test_list_skips_symlink_dir_escape(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("topsecret\n")
    (workspace.root / "escape").symlink_to(outside, target_is_directory=True)
    (workspace.root / "real.txt").write_text("real\n")
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    assert _tree_names(tree) == {"real.txt"}
    assert not any("escape" in p for p in _tree_paths(tree))


def test_list_has_children_ignores_symlink_escape(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("topsecret\n")
    parent = workspace.root / "p"
    parent.mkdir()
    (parent / "escape").symlink_to(outside, target_is_directory=True)
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=False)
    nodes = {n["name"]: n for n in tree if isinstance(n, dict)}
    assert nodes["p"]["has_children"] is False


def test_list_skips_symlink_file_escape(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("topsecret\n")
    (workspace.root / "link.txt").symlink_to(outside)
    (workspace.root / "real.txt").write_text("real\n")
    tree = _list_tree(workspace, access, tmp_path, path="")
    assert _tree_names(tree) == {"real.txt"}


def test_list_follows_symlink_inside_root(tmp_path: Path) -> None:
    # S5 is containment by resolution, not a blanket symlink ban: a link
    # whose target stays inside the root is visible as its target kind.
    workspace, access = _make_workspace(tmp_path)
    real = workspace.root / "real"
    real.mkdir()
    (real / "inner.txt").write_text("inner\n")
    (workspace.root / "alias").symlink_to(real, target_is_directory=True)
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    names = _tree_names(tree)
    assert "alias" in names and "real" in names and "inner.txt" in names


def test_list_follows_symlink_with_dotdot_inside_root(tmp_path: Path) -> None:
    # A link whose absolute target contains ".." but stays inside the root
    # is visible as its target kind (the ".." is normalised lexically).
    workspace, access = _make_workspace(tmp_path)
    real = workspace.root / "real"
    real.mkdir()
    (real / "inner.txt").write_text("inner\n")
    sub = workspace.root / "sub"
    sub.mkdir()
    (sub / "alias").symlink_to(workspace.root / "real" / ".." / "real", target_is_directory=True)
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    names = _tree_names(tree)
    assert "alias" in names and "real" in names and "inner.txt" in names


def test_list_symlink_loop_does_not_hang(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    (workspace.root / "loop").symlink_to(workspace.root / "loop", target_is_directory=True)
    (workspace.root / "real.txt").write_text("real\n")
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    assert _tree_names(tree) == {"real.txt"}


def test_list_symlink_parent_loop_terminates(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    sub = workspace.root / "a"
    sub.mkdir()
    (sub / "up").symlink_to(workspace.root, target_is_directory=True)
    (workspace.root / "real.txt").write_text("real\n")
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    assert "real.txt" in _tree_names(tree)


def test_search_skips_symlink_escape(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside.txt"
    outside.write_text("topsecret-needle\n")
    (workspace.root / "link.txt").symlink_to(outside)
    (workspace.root / "real.txt").write_text("nothing\n")
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "topsecret"}))
    assert result.ok
    assert result.data.get("matches") == []


def test_search_follows_symlink_inside_root(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    real = workspace.root / "real"
    real.mkdir()
    (real / "inner.txt").write_text("inside-needle\n")
    (workspace.root / "alias").symlink_to(real, target_is_directory=True)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "inside-needle"}))
    assert result.ok
    matches = result.data.get("matches") or []
    assert any(m.get("path") == "alias/inner.txt" for m in matches)


# --- S5 TOCTOU fix (DOT RESEARCH 16:55): opens are bound to the pinned root
# --- descriptor; a link swapped after classification cannot redirect the
# --- open outside the root. These tests re-point the link on the first
# --- pinned open of the entry and assert no outside content leaks. ---


def _swap_link_on_first_pinned_open(monkeypatch, link: Path, target: Path, rel: Path) -> dict:
    """Re-point ``link`` at ``target`` on the first pinned open of ``rel``.

    Monkeypatches _PinnedWorkspace.open so the swap happens inside the
    traversal, between the entry being listed and the open that uses it.
    Returns the ``swapped`` flag dict; tests assert it to prove the swap
    was actually exercised (a test that never swaps proves nothing).
    """
    from tools import workspace_tools as wt

    orig_open = wt._PinnedWorkspace.open
    swapped = {"done": False}

    def swapping_open(self, r: Path):
        if r == rel and not swapped["done"]:
            swapped["done"] = True
            link.unlink()
            link.symlink_to(target)
        return orig_open(self, r)

    monkeypatch.setattr(wt._PinnedWorkspace, "open", swapping_open)
    return swapped


def test_search_read_uses_pinned_open_not_swapped_link(monkeypatch, tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside.txt"
    outside.write_text("topsecret-needle\n")
    (workspace.root / "real.txt").write_text("nothing\n")
    link = workspace.root / "link.txt"
    link.symlink_to(workspace.root / "real.txt")
    swapped = _swap_link_on_first_pinned_open(monkeypatch, link, outside, Path("link.txt"))
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "topsecret-needle"}))
    assert result.ok
    assert result.data.get("matches") == []
    assert swapped["done"], "the link swap must have been exercised"
    assert link.resolve() == outside


def test_list_recursion_uses_pinned_open_not_swapped_link(monkeypatch, tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "evil.txt").write_text("topsecret\n")
    real = workspace.root / "real"
    real.mkdir()
    (real / "inner.txt").write_text("inner\n")
    alias = workspace.root / "alias"
    alias.symlink_to(real, target_is_directory=True)
    swapped = _swap_link_on_first_pinned_open(monkeypatch, alias, outside, Path("alias"))
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    assert "evil.txt" not in _tree_names(tree)
    assert not any("evil" in p for p in _tree_paths(tree))
    assert "real" in _tree_names(tree) and "inner.txt" in _tree_names(tree)
    assert swapped["done"], "the link swap must have been exercised"
    assert alias.resolve() == outside


def test_read_uses_pinned_open_not_swapped_link(monkeypatch, tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside.txt"
    outside.write_text("topsecret\n")
    (workspace.root / "real.txt").write_text("real\n")
    link = workspace.root / "link.txt"
    link.symlink_to(workspace.root / "real.txt")
    swapped = _swap_link_on_first_pinned_open(monkeypatch, link, outside, Path("link.txt"))
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_read", {"path": "link.txt"}))
    assert not result.ok
    assert "topsecret" not in (result.error or "")
    assert swapped["done"], "the link swap must have been exercised"
    assert link.resolve() == outside


def test_read_via_in_root_link(tmp_path: Path) -> None:
    # Regression: an in-root link is still readable as its target kind.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    real = workspace.root / "real"
    real.mkdir()
    (real / "inner.txt").write_text("inner\n")
    (workspace.root / "alias").symlink_to(real, target_is_directory=True)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_read", {"path": "alias/inner.txt"}))
    assert result.ok, result.error
    assert result.data.get("output") == "inner\n"


def test_search_symlink_cycle_terminates(tmp_path: Path) -> None:
    # Two branches both link back to the root and there are no files at
    # all: without a visited set the traversal never grows files_searched
    # or matches and loops forever (review finding, PR #234 fix-pass).
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    for branch in ("a", "b"):
        sub = workspace.root / branch
        sub.mkdir()
        (sub / "up").symlink_to(workspace.root, target_is_directory=True)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "zzz-no-such-needle"}))
    assert result.ok
    assert result.data.get("matches") == []


# --- S5 FIFO fix (DOT FINDING P1, PR #234): the pinned open used a blocking
# --- O_RDONLY before any type check, so a FIFO in the tree hung list/search/
# --- read (including the synchronous HTTP tree). The open must not block on
# --- special files: metadata is checked on the obtained descriptor and only
# --- a regular file or a directory is accepted. A FIFO has no writer here,
# --- so each test below would hang forever on the unfixed code. ---


def test_list_skips_fifo_without_hanging(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    os.mkfifo(workspace.root / "pipe")
    (workspace.root / "real.txt").write_text("real\n")
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    assert _tree_names(tree) == {"real.txt"}


def test_list_skips_fifo_in_subdir_without_hanging(tmp_path: Path) -> None:
    # One level down: recursion and has_children must not hang either.
    workspace, access = _make_workspace(tmp_path)
    sub = workspace.root / "sub"
    sub.mkdir()
    os.mkfifo(sub / "pipe")
    (sub / "inner.txt").write_text("inner\n")
    (workspace.root / "real.txt").write_text("real\n")
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    names = _tree_names(tree)
    assert "pipe" not in names
    assert {"sub", "inner.txt", "real.txt"} <= names


def test_search_skips_fifo_without_hanging(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    os.mkfifo(workspace.root / "pipe")
    (workspace.root / "real.txt").write_text("needle-here\n")
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "needle-here"}))
    assert result.ok
    matches = result.data.get("matches") or []
    assert [m.get("path") for m in matches] == ["real.txt"]


def test_read_fifo_rejected_without_hanging(tmp_path: Path) -> None:
    # Explicit read of a FIFO is refused, not hung: a FIFO is not a file.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    os.mkfifo(workspace.root / "pipe")
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_read", {"path": "pipe"}))
    assert not result.ok


def test_list_skips_symlink_to_fifo_without_hanging(tmp_path: Path) -> None:
    # The FIFO is reached through an in-root link: the pinned walk resolves
    # the link and must reject the FIFO target without hanging.
    workspace, access = _make_workspace(tmp_path)
    os.mkfifo(workspace.root / "pipe")
    (workspace.root / "alias").symlink_to(workspace.root / "pipe")
    (workspace.root / "real.txt").write_text("real\n")
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    assert _tree_names(tree) == {"real.txt"}


@pytest.mark.parametrize("bad_start", [".hidden", "node_modules"])
def test_list_start_path_hidden_or_ignored_rejected(tmp_path: Path, bad_start: str) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / ".hidden").mkdir(exist_ok=True)
    (workspace.root / "node_modules").mkdir(exist_ok=True)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_list", {"path": bad_start}))
    assert not result.ok


@pytest.mark.parametrize("bad_start", [".hidden", "node_modules"])
def test_search_start_path_hidden_or_ignored_rejected(tmp_path: Path, bad_start: str) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / ".hidden").mkdir(exist_ok=True)
    (workspace.root / "node_modules").mkdir(exist_ok=True)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "x", "path": bad_start}))
    assert not result.ok


def test_search_start_path_symlink_escape_rejected(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("topsecret\n")
    (workspace.root / "escape").symlink_to(outside, target_is_directory=True)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_search", {"query": "topsecret", "path": "escape"})
        )
    assert not result.ok


@pytest.mark.parametrize("hidden_dir", [".hidden", "node_modules"])
def test_list_start_path_symlink_into_hidden_or_ignored_rejected(
    tmp_path: Path, hidden_dir: str
) -> None:
    # The start path itself is a link into a hidden/ignored directory:
    # _check_start_path inspects the resolved path, so it is rejected too.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    target = workspace.root / hidden_dir
    target.mkdir(exist_ok=True)
    (target / "real.txt").write_text("real\n")
    (workspace.root / "link").symlink_to(target, target_is_directory=True)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_list", {"path": "link"}))
    assert not result.ok


@pytest.mark.parametrize("hidden_dir", [".hidden", "node_modules"])
def test_search_start_path_symlink_into_hidden_or_ignored_rejected(
    tmp_path: Path, hidden_dir: str
) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    target = workspace.root / hidden_dir
    target.mkdir(exist_ok=True)
    (target / "real.txt").write_text("real\n")
    (workspace.root / "link").symlink_to(target, target_is_directory=True)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "real", "path": "link"}))
    assert not result.ok


# --- aliases: create/write, rename/move (§9.1, §12 Q3) -----------------------


def test_create_with_overwrite_matches_write(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with workspace_root_context(workspace.root):
        assert gateway.call(ToolRequest("workspace_write", {"path": "a.txt", "content": "one"})).ok
        assert gateway.call(
            ToolRequest(
                "workspace_create",
                {"path": "a.txt", "content": "two", "overwrite": True},
            )
        ).ok
        assert (workspace.root / "a.txt").read_text() == "two"
        refused = gateway.call(
            ToolRequest("workspace_create", {"path": "a.txt", "content": "three"})
        )
        assert not refused.ok
        assert (workspace.root / "a.txt").read_text() == "two"


def test_rename_matches_move(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with workspace_root_context(workspace.root):
        (workspace.root / "a.txt").write_text("a\n")
        (workspace.root / "b.txt").write_text("b\n")
        assert gateway.call(
            ToolRequest("workspace_rename", {"old_path": "a.txt", "new_path": "a2.txt"})
        ).ok
        assert gateway.call(
            ToolRequest("workspace_move", {"from_path": "b.txt", "to_path": "b2.txt"})
        ).ok
    assert (workspace.root / "a2.txt").read_text() == "a\n"
    assert (workspace.root / "b2.txt").read_text() == "b\n"
    assert not (workspace.root / "a.txt").exists()
    assert not (workspace.root / "b.txt").exists()


# --- search (§9.6): canonical read-only operation ----------------------------


def test_search_finds_content_and_filename(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with workspace_root_context(workspace.root):
        assert gateway.call(
            ToolRequest("workspace_write", {"path": "notes.txt", "content": "alpha\nbeta\n"})
        ).ok
        assert gateway.call(
            ToolRequest("workspace_write", {"path": "needle.md", "content": "nothing\n"})
        ).ok
        result = gateway.call(ToolRequest("workspace_search", {"query": "beta"}))
    assert result.ok
    matches = result.data.get("matches") or []
    assert any(m.get("path") == "notes.txt" and m.get("line") == 2 for m in matches)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "needle"}))
    assert result.ok
    matches = result.data.get("matches") or []
    assert any(m.get("path") == "needle.md" for m in matches)


def test_search_respects_bounds_and_ignores(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / ".hidden.txt").write_text("mark\n")
    (workspace.root / "skip.bin").write_bytes(b"mark")
    ignored = workspace.root / "node_modules"
    ignored.mkdir()
    (ignored / "lib.txt").write_text("mark\n")
    (workspace.root / "visible.txt").write_text("mark\n")
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "mark", "max_matches": 1}))
    assert result.ok
    matches = result.data.get("matches") or []
    assert len(matches) == 1
    assert matches[0].get("path") == "visible.txt"
    assert result.data.get("truncated") is True


# --- workspace_run keeps its own fail-closed path (§9 negative 4) ------------


def test_workspace_run_without_binding_keeps_sandbox_failure(tmp_path: Path) -> None:
    registry = _registry(tmp_path, with_run=True)
    gateway = _gateway(registry)
    with workspace_root_context(tmp_path):
        result = gateway.call(ToolRequest("workspace_run", {"path": "script.py"}))
    assert not result.ok
    assert (result.meta or {}).get("execution_started") is False
    # The refusal is the exec fence, not the file fail-closed.
    assert (result.meta or {}).get("reason_code") != "workspace_unavailable"


# --- file-effects budget (§10 regression) -------------------------------------


def test_file_budget_exhausted_on_gateway(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    effects = AutoFileEffects(limit=1)
    gateway = _gateway(registry, access=access, effects=effects)
    with workspace_root_context(workspace.root):
        first = gateway.call(ToolRequest("workspace_write", {"path": "a.txt", "content": "A"}))
        assert first.ok
        second = gateway.call(ToolRequest("workspace_write", {"path": "b.txt", "content": "B"}))
    assert not second.ok
    assert (second.meta or {}).get("reason_code") == "workspace_file_budget_exhausted"
    assert (second.meta or {}).get("execution_started") is False
    assert not (workspace.root / "b.txt").exists()


def test_budget_counts_distinct_files_not_rewrites(tmp_path: Path) -> None:
    """The budget lives in gateway.call — the single gate — and counts
    distinct file effects (pre-existing AutoFileEffects semantics):
    re-writing an already-touched file is the same effect and stays free,
    but a new file through the same budgeted gateway is refused once the
    limit is exhausted. A re-issued call cannot smuggle a new effect past
    the budget.
    """
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    effects = AutoFileEffects(limit=1)
    gateway = _gateway(registry, access=access, effects=effects)
    with workspace_root_context(workspace.root):
        assert gateway.call(ToolRequest("workspace_write", {"path": "a.txt", "content": "A"})).ok
        rewrite = gateway.call(ToolRequest("workspace_write", {"path": "a.txt", "content": "A2"}))
        assert rewrite.ok
        assert (workspace.root / "a.txt").read_text() == "A2"
        new_file = gateway.call(ToolRequest("workspace_write", {"path": "b.txt", "content": "B"}))
    assert not new_file.ok
    assert (new_file.meta or {}).get("reason_code") == "workspace_file_budget_exhausted"
    assert (new_file.meta or {}).get("execution_started") is False
    assert not (workspace.root / "b.txt").exists()


# --- DEC-E04-T02-BUDGET-001: the Auto file-effects budget is a server-side
# --- property of the Auto run's gateway (auto_preset.py:443 sets
# --- auto_file_effects on a gateway built for the run); the manual path
# --- builds its gateway without it (_build_tool_gateway never sets it),
# --- and the gateway overwrites workspace_binding/workspace_file_budget in
# --- every request (tool_gateway.py:228), so model args cannot smuggle
# --- either. A manual write must not consume the Auto budget, and an agent
# --- Auto call must not bypass the budget through the manual path. ---


def test_manual_write_does_not_consume_auto_budget(tmp_path: Path) -> None:
    """A manual write (fresh unbudgeted gateway, as _call_tool_logged builds
    it) succeeds and leaves the Auto run's budget untouched; the Auto budget
    still refuses the next Auto write once exhausted."""
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    effects = AutoFileEffects(limit=1)
    auto_gateway = _gateway(registry, access=access, effects=effects)
    manual_gateway = _gateway(registry, access=access)
    with workspace_root_context(workspace.root):
        assert auto_gateway.call(
            ToolRequest("workspace_write", {"path": "a.txt", "content": "A"})
        ).ok
        assert effects.touched_paths == {"a.txt"}
        manual = manual_gateway.call(
            ToolRequest("workspace_write", {"path": "b.txt", "content": "B"})
        )
        assert manual.ok
        assert (workspace.root / "b.txt").read_text() == "B"
        # The manual write did not touch the Auto budget.
        assert effects.touched_paths == {"a.txt"}
        assert effects.count == 1
        second_auto = auto_gateway.call(
            ToolRequest("workspace_write", {"path": "c.txt", "content": "C"})
        )
    assert not second_auto.ok
    assert (second_auto.meta or {}).get("reason_code") == "workspace_file_budget_exhausted"
    assert (second_auto.meta or {}).get("execution_started") is False
    assert not (workspace.root / "c.txt").exists()


def test_forged_budget_in_request_cannot_bypass_auto_budget(tmp_path: Path) -> None:
    """Model args cannot smuggle a budget: the gateway overwrites
    workspace_file_budget (and workspace_binding) in every request, so a
    forged budget in the ToolRequest does not lift the exhausted Auto
    budget."""
    from shared.workspace_binding import WorkspaceFileBudget

    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    effects = AutoFileEffects(limit=1)
    gateway = _gateway(registry, access=access, effects=effects)
    with workspace_root_context(workspace.root):
        assert gateway.call(ToolRequest("workspace_write", {"path": "a.txt", "content": "A"})).ok
        forged = ToolRequest(
            "workspace_write",
            {"path": "b.txt", "content": "B"},
            workspace_file_budget=WorkspaceFileBudget(100, frozenset()),
        )
        refused = gateway.call(forged)
    assert not refused.ok
    assert (refused.meta or {}).get("reason_code") == "workspace_file_budget_exhausted"
    assert (refused.meta or {}).get("execution_started") is False
    assert not (workspace.root / "b.txt").exists()


def test_build_tool_gateway_never_sets_auto_file_effects(tmp_path: Path) -> None:
    """The manual path builds its gateway without a file budget: Agent
    ._build_tool_gateway never sets auto_file_effects (only auto_preset
    sets it, on the Auto run's own gateway). A manual call therefore
    cannot inherit an Auto budget, and an Auto call cannot lose its own
    by being routed through the manual gateway — the gateway is chosen by
    the server-side entrypoint, not by model args."""
    from core.agent import Agent
    from llm.brain_base import Brain
    from llm.types import LLMResult, ModelConfig
    from shared.models import LLMMessage

    class StaticBrain(Brain):
        def generate(
            self, messages: list[LLMMessage], config: ModelConfig | None = None
        ) -> LLMResult:
            del messages, config
            return LLMResult(text="ok")

    agent = Agent(
        brain=StaticBrain(),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
    )
    assert agent._build_tool_gateway().auto_file_effects is None


# --- S5 write-side special files (DEC-E04-T02-BUDGET-001): the read side
# --- rejects FIFO/socket/device before any read (O_NONBLOCK + fstat), but
# --- write_text opened the path with a blocking open and no type check at
# --- all — so a manual write to a FIFO hung the handler, and a write to a
# --- device would have had an effect before any check. The write-side
# --- choke point _write_text_file opens O_NONBLOCK and fstats the obtained
# --- descriptor; only a regular file is accepted, before any byte is
# --- written. A FIFO here has no writer, so each test below would hang
# --- forever on the unfixed code (proven by timeout-124 repro). ---


def test_write_fifo_rejected_without_hanging(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    os.mkfifo(workspace.root / "pipe.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "pipe.txt", "content": "x\n"})
        )
    assert not result.ok


def test_create_fifo_rejected_without_hanging(tmp_path: Path) -> None:
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    os.mkfifo(workspace.root / "pipe.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_create",
                {"path": "pipe.txt", "content": "x\n", "overwrite": True},
            )
        )
    assert not result.ok


def test_write_symlink_to_fifo_rejected_without_hanging(tmp_path: Path) -> None:
    # The FIFO is reached through an in-root link: the write follows the
    # link to the FIFO target and must reject it without hanging.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    os.mkfifo(workspace.root / "pipe.txt")
    (workspace.root / "alias.txt").symlink_to(workspace.root / "pipe.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "alias.txt", "content": "x\n"})
        )
    assert not result.ok


def test_patch_fifo_rejected_without_hanging(tmp_path: Path) -> None:
    # The patch original is read from the pinned root: a FIFO is rejected
    # by the pinned fstat before any read, so the patch fails, not hangs.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    os.mkfifo(workspace.root / "pipe.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_patch",
                {"path": "pipe.txt", "patch": "@@ -1,2 +1,2 @@\n-hello\n+HELLO\n world\n"},
            )
        )
    assert not result.ok


def test_patch_symlink_to_regular_file_still_works(tmp_path: Path) -> None:
    # The pinned patch read preserves in-root-link behaviour: patching
    # through a link to a regular file reads the target and writes it back.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "real.txt").write_text("hello\nworld\n")
    (workspace.root / "alias.txt").symlink_to(workspace.root / "real.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_patch",
                {"path": "alias.txt", "patch": "@@ -1,2 +1,2 @@\n-hello\n+HELLO\n world\n"},
            )
        )
    assert result.ok
    assert (workspace.root / "real.txt").read_text().startswith("HELLO")


def test_rename_and_delete_fifo_do_not_hang(tmp_path: Path) -> None:
    # Rename/move/delete never open the entry (rename/unlink only), so a
    # FIFO is renamed and deleted without hanging and without any effect.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    os.mkfifo(workspace.root / "pipe.txt")
    with workspace_root_context(workspace.root):
        renamed = gateway.call(
            ToolRequest("workspace_rename", {"old_path": "pipe.txt", "new_path": "moved.txt"})
        )
        assert renamed.ok
        assert (workspace.root / "moved.txt").exists()
        assert not (workspace.root / "pipe.txt").exists()
        deleted = gateway.call(ToolRequest("workspace_delete", {"path": "moved.txt"}))
        assert deleted.ok
        assert not (workspace.root / "moved.txt").exists()


# --- S5 write TOCTOU fix (DOT FINDING 20:03): the write open is bound to
# --- the pinned root descriptor; a link swapped after the path check cannot
# --- redirect the write outside the root, and the type check happens before
# --- any truncation (no O_TRUNC on the open). ---


def _swap_file_for_link_on_first_write_open(
    monkeypatch, target_file: Path, outside: Path, name: str
) -> dict:
    """Replace ``target_file`` with a symlink to ``outside`` on the first write open of ``name``.

    Monkeypatches _PinnedWorkspace._open_write_final so the swap happens
    inside the write traversal, between the path check and the write open
    that uses it. Returns the ``swapped`` flag dict; tests assert it to
    prove the swap was actually exercised (a test that never swaps proves
    nothing).
    """
    from tools import workspace_tools as wt

    orig_final = wt._PinnedWorkspace._open_write_final
    swapped = {"done": False}

    # **kwargs keeps the wrapper transparent across the _open_write_final
    # signature (the seventh fix-pass added `exclusive`): the caller
    # decides which keyword arguments exist, the wrapper forwards them.
    def swapping_final(self, parent_fd, parent_rel, n, *, create, depth=0, **kwargs):
        if n == name and not swapped["done"]:
            swapped["done"] = True
            target_file.unlink()
            target_file.symlink_to(outside)
        return orig_final(self, parent_fd, parent_rel, n, create=create, depth=depth, **kwargs)

    monkeypatch.setattr(wt._PinnedWorkspace, "_open_write_final", swapping_final)
    return swapped


def test_write_uses_pinned_open_not_swapped_link(monkeypatch, tmp_path: Path) -> None:
    # The target file is swapped for a symlink to an outside file between
    # the path check and the write open. On the unfixed code the outside
    # file is truncated and overwritten (repro: result.ok=True,
    # outside='pwned\n'); the pinned write open rejects the escape and
    # leaves the outside file untouched.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside.txt"
    outside.write_text("topsecret\n")
    real = workspace.root / "real.txt"
    real.write_text("real\n")
    swapped = _swap_file_for_link_on_first_write_open(monkeypatch, real, outside, "real.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "real.txt", "content": "pwned\n"})
        )
    assert not result.ok
    # Never truncated, never written: the type check and the root binding
    # happen before any truncation (no O_TRUNC on the open).
    assert outside.read_text() == "topsecret\n"
    assert swapped["done"], "the link swap must have been exercised"
    assert real.is_symlink() and real.resolve() == outside


def test_create_uses_pinned_open_not_swapped_link(monkeypatch, tmp_path: Path) -> None:
    # Same swap as the write test, through the create tool (overwrite).
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside.txt"
    outside.write_text("topsecret\n")
    real = workspace.root / "real.txt"
    real.write_text("real\n")
    swapped = _swap_file_for_link_on_first_write_open(monkeypatch, real, outside, "real.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_create",
                {"path": "real.txt", "content": "pwned\n", "overwrite": True},
            )
        )
    assert not result.ok
    assert outside.read_text() == "topsecret\n"
    assert swapped["done"], "the link swap must have been exercised"
    assert real.is_symlink() and real.resolve() == outside


def test_patch_uses_pinned_open_not_swapped_link(monkeypatch, tmp_path: Path) -> None:
    # The patch original is read from the pinned root; the swap happens on
    # the write open that stores the patched result, so the outside file
    # must stay untouched even though the read succeeded.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside.txt"
    outside.write_text("topsecret\n")
    real = workspace.root / "real.txt"
    real.write_text("hello\nworld\n")
    swapped = _swap_file_for_link_on_first_write_open(monkeypatch, real, outside, "real.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_patch",
                {"path": "real.txt", "patch": "@@ -1,2 +1,2 @@\n-hello\n+HELLO\n world\n"},
            )
        )
    assert not result.ok
    assert outside.read_text() == "topsecret\n"
    assert swapped["done"], "the link swap must have been exercised"
    assert real.is_symlink() and real.resolve() == outside


def test_write_through_in_root_link_still_works(tmp_path: Path) -> None:
    # The pinned write open preserves in-root-link behaviour: writing
    # through a link to a regular file writes the target, as before.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "real.txt").write_text("hello\n")
    (workspace.root / "alias.txt").symlink_to(workspace.root / "real.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "alias.txt", "content": "new\n"})
        )
    assert result.ok, result.error
    assert (workspace.root / "real.txt").read_text() == "new\n"


def test_write_nested_new_path_still_works(tmp_path: Path) -> None:
    # Parents are created before the pinned write open; a nested new file
    # is created through the pinned parent walk.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "sub/dir/new.txt", "content": "x\n"})
        )
    assert result.ok, result.error
    assert (workspace.root / "sub/dir/new.txt").read_text() == "x\n"


# --- S5 mkdir/rename/move/delete containment (DOT FINDING P1 20:44): the
# --- fifth fix-pass bound only the write open to the pinned root; parent
# --- creation, rename/move and delete still ran on path strings after a
# --- separate check. A link swapped after the check could create a folder,
# --- move a file or delete an entry outside the root. All three are bound
# --- to verified parent-directory descriptors now; where a guarantee
# --- cannot be provided the operation refuses before the first effect. ---


def _swap_on_admit(monkeypatch, swap) -> dict:
    """Run ``swap`` inside _admit_workspace_write, after the path check and before the effect.

    Monkeypatches tools.workspace_tools._admit_workspace_write so the
    swap happens in the TOCTOU window between the handler's path check
    (``_ensure_in_workspace``) and the mutation (mkdir/rename/delete):
    the budget/mount checks have already passed on the pre-swap state,
    and the pinned mutation runs after the swap. Returns the ``swapped``
    flag dict; tests assert it to prove the swap was actually exercised.
    Both the old (string-path) and the new (pinned) code call
    _admit_workspace_write, so the same swap is a true negative control:
    on the unfixed code the mutation follows the swapped link outside
    the root; on the fixed code the pinned mutation refuses.
    """
    from tools import workspace_tools as wt

    orig_admit = wt._admit_workspace_write
    swapped = {"done": False}

    def swapping_admit(request, path, **kwargs):
        result = orig_admit(request, path, **kwargs)
        if not swapped["done"]:
            swapped["done"] = True
            swap()
        return result

    monkeypatch.setattr(wt, "_admit_workspace_write", swapping_admit)
    return swapped


def _replace_dir_with_link(tmp_path: Path, path: Path, target: Path) -> Path:
    """Move the directory ``path`` aside (outside the workspace) and put a
    symlink to ``target`` in its place.

    Returns the backup path. The swap is what an external actor does
    between the handler's path check and the mutation.
    """
    backup = tmp_path / (path.name + "-backup")
    path.rename(backup)
    path.symlink_to(target)
    return backup


def test_write_mkdir_does_not_follow_swapped_parent_link(monkeypatch, tmp_path: Path) -> None:
    # The parent directory is swapped for a symlink to an outside
    # directory between the path check and the parent creation. On the
    # unfixed code the string-path mkdir follows the link and creates
    # the folder outside (and the write lands there too); the pinned
    # mkdir refuses the escape and creates nothing, inside or outside.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside"
    outside.mkdir()
    sub = workspace.root / "sub"
    sub.mkdir()
    swapped = _swap_on_admit(monkeypatch, lambda: _replace_dir_with_link(tmp_path, sub, outside))
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "sub/deep/new.txt", "content": "x\n"})
        )
    assert not result.ok
    assert not (outside / "deep").exists()
    assert swapped["done"], "the link swap must have been exercised"
    assert sub.is_symlink() and sub.resolve() == outside


def test_create_mkdir_does_not_follow_swapped_parent_link(monkeypatch, tmp_path: Path) -> None:
    # Same swap as the write test, through the create tool.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside"
    outside.mkdir()
    sub = workspace.root / "sub"
    sub.mkdir()
    swapped = _swap_on_admit(monkeypatch, lambda: _replace_dir_with_link(tmp_path, sub, outside))
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_create", {"path": "sub/deep/new.txt", "content": "x\n"})
        )
    assert not result.ok
    assert not (outside / "deep").exists()
    assert swapped["done"], "the link swap must have been exercised"
    assert sub.is_symlink() and sub.resolve() == outside


def test_rename_does_not_follow_swapped_dest_parent_link(monkeypatch, tmp_path: Path) -> None:
    # The destination parent is swapped for a symlink to an outside
    # directory between the path check and the rename. On the unfixed
    # code the string-path mkdir creates the folder outside and the
    # rename moves the file there; the pinned rename refuses the escape
    # and the source stays in place.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace.root / "src.txt").write_text("data\n")
    dest = workspace.root / "dest"
    dest.mkdir()
    swapped = _swap_on_admit(monkeypatch, lambda: _replace_dir_with_link(tmp_path, dest, outside))
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_rename", {"old_path": "src.txt", "new_path": "dest/sub/moved.txt"}
            )
        )
    assert not result.ok
    assert (workspace.root / "src.txt").read_text() == "data\n"
    assert not (outside / "sub").exists()
    assert swapped["done"], "the link swap must have been exercised"
    assert dest.is_symlink() and dest.resolve() == outside


def test_rename_does_not_follow_swapped_existing_dest_parent_link(
    monkeypatch, tmp_path: Path
) -> None:
    # The destination parent already exists, so the mkdir is a no-op and
    # the swap targets the rename itself: the parent is swapped for a
    # symlink to an outside directory between the check and the rename.
    # On the unfixed code the string-path rename follows the link and
    # moves the file outside; the pinned rename refuses and the source
    # stays in place.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace.root / "src.txt").write_text("data\n")
    dest = workspace.root / "dest"
    dest.mkdir()
    swapped = _swap_on_admit(monkeypatch, lambda: _replace_dir_with_link(tmp_path, dest, outside))
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_rename", {"old_path": "src.txt", "new_path": "dest/moved.txt"})
        )
    assert not result.ok
    assert (workspace.root / "src.txt").read_text() == "data\n"
    assert not (outside / "moved.txt").exists()
    assert swapped["done"], "the link swap must have been exercised"
    assert dest.is_symlink() and dest.resolve() == outside


def test_move_does_not_follow_swapped_dest_parent_link(monkeypatch, tmp_path: Path) -> None:
    # Same swap as the rename test, through the move tool.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace.root / "src.txt").write_text("data\n")
    dest = workspace.root / "dest"
    dest.mkdir()
    swapped = _swap_on_admit(monkeypatch, lambda: _replace_dir_with_link(tmp_path, dest, outside))
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_move", {"from_path": "src.txt", "to_path": "dest/moved.txt"})
        )
    assert not result.ok
    assert (workspace.root / "src.txt").read_text() == "data\n"
    assert not (outside / "moved.txt").exists()
    assert swapped["done"], "the link swap must have been exercised"
    assert dest.is_symlink() and dest.resolve() == outside


def test_delete_does_not_follow_swapped_parent_link(monkeypatch, tmp_path: Path) -> None:
    # The parent directory of the deleted file is swapped for a symlink
    # to an outside directory between the path check and the unlink. On
    # the unfixed code the string-path unlink follows the link and
    # deletes the outside file; the pinned delete refuses the escape
    # and the outside file stays untouched.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim.txt").write_text("topsecret\n")
    sub = workspace.root / "sub"
    sub.mkdir()
    (sub / "victim.txt").write_text("mine\n")
    swapped = _swap_on_admit(monkeypatch, lambda: _replace_dir_with_link(tmp_path, sub, outside))
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_delete", {"path": "sub/victim.txt"}))
    assert not result.ok
    assert (outside / "victim.txt").read_text() == "topsecret\n"
    assert swapped["done"], "the link swap must have been exercised"
    assert sub.is_symlink() and sub.resolve() == outside


def test_delete_dir_does_not_follow_swapped_parent_link(monkeypatch, tmp_path: Path) -> None:
    # A recursive directory delete whose parent is swapped for a symlink
    # to an outside directory between the check and the delete. On the
    # unfixed code the string-path rmtree follows the link and deletes
    # the outside tree; the pinned delete refuses the escape and the
    # outside tree stays untouched.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside"
    (outside / "b").mkdir(parents=True)
    (outside / "b" / "victim.txt").write_text("topsecret\n")
    a = workspace.root / "a"
    (a / "b").mkdir(parents=True)
    (a / "b" / "victim.txt").write_text("mine\n")
    swapped = _swap_on_admit(monkeypatch, lambda: _replace_dir_with_link(tmp_path, a, outside))
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_delete", {"path": "a/b", "recursive": True}))
    assert not result.ok
    assert (outside / "b" / "victim.txt").read_text() == "topsecret\n"
    assert swapped["done"], "the link swap must have been exercised"
    assert a.is_symlink() and a.resolve() == outside


def test_rename_to_nested_new_path_still_works(tmp_path: Path) -> None:
    # The pinned rename creates the destination parent (pinned) when it
    # is missing; a nested new destination is created and the file moved.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "src.txt").write_text("data\n")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_rename", {"old_path": "src.txt", "new_path": "newdir/sub/moved.txt"}
            )
        )
    assert result.ok, result.error
    assert (workspace.root / "newdir/sub/moved.txt").read_text() == "data\n"
    assert not (workspace.root / "src.txt").exists()
    assert result.data.get("destination_is_dir") is False


def test_move_to_nested_new_path_still_works(tmp_path: Path) -> None:
    # Same as the rename test, through the move tool.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "src.txt").write_text("data\n")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_move", {"from_path": "src.txt", "to_path": "newdir/sub/moved.txt"}
            )
        )
    assert result.ok, result.error
    assert (workspace.root / "newdir/sub/moved.txt").read_text() == "data\n"
    assert not (workspace.root / "src.txt").exists()
    assert result.data.get("destination_is_dir") is False


def test_delete_dir_recursive_still_works(tmp_path: Path) -> None:
    # The pinned recursive delete removes a directory tree (files,
    # subdirectories and an in-root symlink) and leaves the rest alone.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    tree = workspace.root / "tree"
    (tree / "inner").mkdir(parents=True)
    (tree / "a.txt").write_text("a\n")
    (tree / "inner" / "b.txt").write_text("b\n")
    (tree / "alias.txt").symlink_to(tree / "a.txt")
    (workspace.root / "keep.txt").write_text("keep\n")
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_delete", {"path": "tree", "recursive": True}))
    assert result.ok, result.error
    assert not (workspace.root / "tree").exists()
    assert (workspace.root / "keep.txt").read_text() == "keep\n"


def test_write_nested_through_in_root_parent_link_still_works(tmp_path: Path) -> None:
    # The pinned mkdir follows an in-root parent link: writing under an
    # alias of an in-root directory creates the child inside the target.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    real = workspace.root / "real"
    real.mkdir()
    (workspace.root / "alias").symlink_to(real)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "alias/deep/new.txt", "content": "x\n"})
        )
    assert result.ok, result.error
    assert (real / "deep/new.txt").read_text() == "x\n"


def test_rename_through_in_root_parent_link_still_works(tmp_path: Path) -> None:
    # The pinned rename follows an in-root destination parent link: the
    # file lands in the link target, inside the root.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    real = workspace.root / "real"
    real.mkdir()
    (workspace.root / "alias").symlink_to(real)
    (workspace.root / "src.txt").write_text("data\n")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_rename", {"old_path": "src.txt", "new_path": "alias/moved.txt"})
        )
    assert result.ok, result.error
    assert (real / "moved.txt").read_text() == "data\n"
    assert not (workspace.root / "src.txt").exists()


def test_delete_through_in_root_parent_link_still_works(tmp_path: Path) -> None:
    # The pinned delete follows an in-root parent link: the entry inside
    # the link target is removed, the link itself stays.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    real = workspace.root / "real"
    real.mkdir()
    (real / "victim.txt").write_text("gone\n")
    (workspace.root / "alias").symlink_to(real)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_delete", {"path": "alias/victim.txt"}))
    assert result.ok, result.error
    assert not (real / "victim.txt").exists()
    assert (workspace.root / "alias").is_symlink()


def test_write_fifo_refusal_creates_no_parent(tmp_path: Path) -> None:
    # A refused write leaves no side change behind: the target is a FIFO
    # (rejected by the fstat check before any truncation) and its parent
    # already exists, so the pinned mkdir is a no-op and the workspace
    # tree is byte-for-byte the same after the refusal.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    sub = workspace.root / "sub"
    sub.mkdir()
    os.mkfifo(sub / "pipe.txt")
    before = {str(p.relative_to(workspace.root)) for p in workspace.root.rglob("*")}
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "sub/pipe.txt", "content": "x\n"})
        )
    assert not result.ok
    after = {str(p.relative_to(workspace.root)) for p in workspace.root.rglob("*")}
    assert before == after


# --- S5 no-overwrite under concurrent change (DOT FINDING 21:27): the
# --- sixth fix-pass bound rename/create to pinned parent fds, but the
# --- absence check stayed separate from the operation: a destination (or
# --- file) created between the check and the rename (or write) was
# --- silently overwritten. No-overwrite is a property of the operation
# --- itself now: rename uses renameat2 RENAME_NOREPLACE, create without
# --- overwrite opens O_CREAT|O_EXCL. A refusal leaves the tree
# --- byte-for-byte unchanged apart from what the concurrent actor
# --- created. ---


def _tree_snapshot(root: Path) -> dict[str, str]:
    """Snapshot the workspace tree: relative path -> file content, "dir", or "link:<target>"."""
    snapshot: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_symlink():
            snapshot[rel] = f"link:{os.readlink(path)}"
        elif path.is_dir():
            snapshot[rel] = "dir"
        else:
            snapshot[rel] = path.read_text()
    return snapshot


def _race_destination_into_existence(monkeypatch, dest_abs: Path, name: str) -> dict:
    """Create ``dest_abs`` when the rename destination absence check runs.

    Monkeypatches ``os.lstat`` so the destination file appears in the
    window between the absence check and the rename: the first lstat for
    ``name`` (a single component, with a dir_fd — the pinned destination
    parent) that finds nothing creates the file, exactly as an external
    actor would. Returns the ``created`` flag dict; tests assert it to
    prove the race was actually exercised. Both the old (check-then-
    rename) and the new (check-then-renameat2) code call the lstat, so
    the same hook is a true negative control: on the unfixed code the
    plain rename overwrites the raced-in file; on the fixed code
    RENAME_NOREPLACE refuses it.
    """
    orig_lstat = os.lstat
    created = {"done": False}

    def racing_lstat(path, *, dir_fd=None):
        try:
            return orig_lstat(path, dir_fd=dir_fd)
        except FileNotFoundError:
            if not created["done"] and str(path) == name and dir_fd is not None:
                created["done"] = True
                dest_abs.write_text("concurrent\n")
            raise

    monkeypatch.setattr(os, "lstat", racing_lstat)
    return created


def test_rename_refuses_destination_created_in_race_window(monkeypatch, tmp_path: Path) -> None:
    # A concurrent actor creates the destination between the absence
    # check and the rename. On the unfixed code the plain rename
    # silently overwrites it (and reports success); on the fixed code
    # RENAME_NOREPLACE refuses, the raced-in file keeps its content,
    # the source stays in place, and the tree is unchanged apart from
    # the raced-in file.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "src.txt").write_text("source\n")
    dest = workspace.root / "dest"
    dest.mkdir()
    before = _tree_snapshot(workspace.root)
    created = _race_destination_into_existence(monkeypatch, dest / "moved.txt", "moved.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_rename", {"old_path": "src.txt", "new_path": "dest/moved.txt"})
        )
    assert not result.ok
    assert "уже существует" in (result.error or "")
    assert created["done"], "the raced-in destination must have been created"
    assert (dest / "moved.txt").read_text() == "concurrent\n"
    assert (workspace.root / "src.txt").read_text() == "source\n"
    after = _tree_snapshot(workspace.root)
    assert after == {**before, "dest/moved.txt": "concurrent\n"}


def test_move_refuses_destination_created_in_race_window(monkeypatch, tmp_path: Path) -> None:
    # Same race as the rename test, through the move tool (same pinned
    # rename underneath).
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "src.txt").write_text("source\n")
    dest = workspace.root / "dest"
    dest.mkdir()
    before = _tree_snapshot(workspace.root)
    created = _race_destination_into_existence(monkeypatch, dest / "moved.txt", "moved.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_move", {"from_path": "src.txt", "to_path": "dest/moved.txt"})
        )
    assert not result.ok
    assert "уже существует" in (result.error or "")
    assert created["done"], "the raced-in destination must have been created"
    assert (dest / "moved.txt").read_text() == "concurrent\n"
    assert (workspace.root / "src.txt").read_text() == "source\n"
    after = _tree_snapshot(workspace.root)
    assert after == {**before, "dest/moved.txt": "concurrent\n"}


def test_rename_to_missing_parent_refuses_raced_destination(monkeypatch, tmp_path: Path) -> None:
    # Same race, but the destination parent does not exist yet: our own
    # mkdir creates it before the rename, and the concurrent actor
    # creates the destination inside it. The rename still refuses and
    # the raced-in file keeps its content; the created parent remains
    # only because it now holds the raced-in file — the rollback
    # (``_remove_created_dirs``) removes only empty directories, so a
    # populated one is left alone (S5, DOT FINDING 22:11).
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "src.txt").write_text("source\n")
    dest = workspace.root / "dest"
    created = _race_destination_into_existence(monkeypatch, dest / "moved.txt", "moved.txt")
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_rename", {"old_path": "src.txt", "new_path": "dest/moved.txt"})
        )
    assert not result.ok
    assert "уже существует" in (result.error or "")
    assert created["done"], "the raced-in destination must have been created"
    assert (dest / "moved.txt").read_text() == "concurrent\n"
    assert (workspace.root / "src.txt").read_text() == "source\n"
    after = _tree_snapshot(workspace.root)
    assert after == {"src.txt": "source\n", "dest": "dir", "dest/moved.txt": "concurrent\n"}


def test_create_refuses_file_created_in_race_window(monkeypatch, tmp_path: Path) -> None:
    # A concurrent actor creates the file between the existence check
    # and the write. On the unfixed code the O_CREAT open truncates it
    # (and reports success); on the fixed code O_CREAT|O_EXCL refuses,
    # the raced-in file keeps its content, and the tree is unchanged
    # apart from the raced-in file.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    target = workspace.root / "new.txt"
    before = _tree_snapshot(workspace.root)
    swapped = _swap_on_admit(monkeypatch, lambda: target.write_text("concurrent\n"))
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_create", {"path": "new.txt", "content": "created\n"})
        )
    assert not result.ok
    assert "уже существует" in (result.error or "")
    assert swapped["done"], "the raced-in file must have been created"
    assert target.read_text() == "concurrent\n"
    after = _tree_snapshot(workspace.root)
    assert after == {**before, "new.txt": "concurrent\n"}


def test_create_to_missing_parent_refuses_raced_file(monkeypatch, tmp_path: Path) -> None:
    # Same race, but the parent does not exist yet: the concurrent actor
    # creates the parent and the file between the check and the write.
    # The create still refuses and the raced-in file keeps its content;
    # our own mkdir is a no-op (the parent already exists by then), so
    # the tree is unchanged apart from the raced-in parent and file.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    sub = workspace.root / "sub"
    target = sub / "new.txt"
    before = _tree_snapshot(workspace.root)

    def _race() -> None:
        sub.mkdir()
        target.write_text("concurrent\n")

    swapped = _swap_on_admit(monkeypatch, _race)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_create", {"path": "sub/new.txt", "content": "created\n"})
        )
    assert not result.ok
    assert "уже существует" in (result.error or "")
    assert swapped["done"], "the raced-in file must have been created"
    assert target.read_text() == "concurrent\n"
    after = _tree_snapshot(workspace.root)
    assert after == {**before, "sub": "dir", "sub/new.txt": "concurrent\n"}


def test_create_with_overwrite_still_replaces_raced_file(monkeypatch, tmp_path: Path) -> None:
    # overwrite=true is an explicit permission to replace: the same
    # race must NOT refuse — the create succeeds and the file gets the
    # new content. This proves O_EXCL is applied only when the file
    # must not already exist.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    target = workspace.root / "new.txt"
    swapped = _swap_on_admit(monkeypatch, lambda: target.write_text("concurrent\n"))
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_create",
                {"path": "new.txt", "content": "created\n", "overwrite": True},
            )
        )
    assert result.ok, result.error
    assert swapped["done"], "the raced-in file must have been created"
    assert target.read_text() == "created\n"


def test_create_new_file_with_exclusive_open_still_works(tmp_path: Path) -> None:
    # A genuinely new create (no race) succeeds: O_EXCL refuses only an
    # existing file, it does not block creation.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_create", {"path": "new.txt", "content": "created\n"})
        )
    assert result.ok, result.error
    assert (workspace.root / "new.txt").read_text() == "created\n"


# --- S5 refusal without changes (DOT FINDING 22:11): the no-overwrite
# --- fix made the operation itself refuse, but a refusal could still
# --- leave a partial effect behind: the rename created the destination
# --- parent before the renameat2, the writer created the parents before
# --- the open, a failed write left a truncated file, and a failed
# --- recursive delete left removed entries unreported. A refusal now
# --- either leaves the tree exactly as before (created parents are
# --- rolled back) or reports the actual partial effect in the result
# --- (data + meta), so the revision accounts for it. ---


def test_rename_refusal_rolls_back_created_parent(monkeypatch, tmp_path: Path) -> None:
    # The destination parent does not exist: our own mkdir creates it,
    # then the rename itself fails. On the unfixed code the created
    # parent stays behind; on the fixed code the refusal rolls it back
    # and the tree is exactly as before.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "src.txt").write_text("source\n")
    before = _tree_snapshot(workspace.root)
    from tools import workspace_tools as wt

    calls = {"n": 0}

    def failing_rename(src_dir_fd, src_name, dst_dir_fd, dst_name):
        calls["n"] += 1
        raise OSError(errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(wt, "_rename_noreplace", failing_rename)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_rename", {"old_path": "src.txt", "new_path": "dest/moved.txt"})
        )
    assert not result.ok
    assert calls["n"] == 1, "the rename must have been attempted"
    assert _tree_snapshot(workspace.root) == before


def test_write_refusal_rolls_back_created_parent(monkeypatch, tmp_path: Path) -> None:
    # The parents do not exist: the first open fails with
    # FileNotFoundError, the parents are created, and the retry open
    # fails. On the unfixed code the parents are created before the
    # (only) open, so the refusal leaves them behind; on the fixed code
    # the refusal rolls them back and the tree is exactly as before.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "keep.txt").write_text("keep\n")
    before = _tree_snapshot(workspace.root)
    from tools import workspace_tools as wt

    orig_open = wt._PinnedWorkspace.open_for_write

    def failing_open(self, rel, **kwargs):
        if (workspace.root / rel.parent).exists():
            raise PermissionError("simulated open failure after parent creation")
        return orig_open(self, rel, **kwargs)

    monkeypatch.setattr(wt._PinnedWorkspace, "open_for_write", failing_open)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "a/b/c.txt", "content": "x\n"})
        )
    assert not result.ok
    assert "simulated open failure" in (result.error or "")
    assert _tree_snapshot(workspace.root) == before


def test_mkdir_partial_failure_rolls_back_created_parents(monkeypatch, tmp_path: Path) -> None:
    # The parent creation itself fails partway: the first component is
    # created, the second mkdir fails. On the unfixed code the first
    # component stays behind; on the fixed code the creation rolls it
    # back and the tree is exactly as before.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "keep.txt").write_text("keep\n")
    before = _tree_snapshot(workspace.root)
    orig_mkdir = os.mkdir
    calls = {"n": 0}

    def failing_mkdir(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise PermissionError("simulated mkdir failure")
        return orig_mkdir(path, *args, **kwargs)

    # Installed after setup: Path.mkdir above uses os.mkdir too.
    monkeypatch.setattr(os, "mkdir", failing_mkdir)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "x/y/z.txt", "content": "x\n"})
        )
    assert not result.ok
    assert calls["n"] == 2, "the second mkdir must have been attempted"
    assert _tree_snapshot(workspace.root) == before


def test_delete_partial_reports_deleted_paths(monkeypatch, tmp_path: Path) -> None:
    # A recursive delete removes one entry and then fails. The failure
    # must report exactly which paths were actually deleted (and the
    # revision must account for them), instead of pretending nothing
    # happened. The removed set is compared as a set: scandir order is
    # not deterministic.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    tree = workspace.root / "tree"
    tree.mkdir()
    (tree / "a.txt").write_text("a\n")
    (tree / "b.txt").write_text("b\n")
    (tree / "c.txt").write_text("c\n")
    before = _tree_snapshot(workspace.root)
    orig_unlink = os.unlink
    calls = {"n": 0}

    def failing_unlink(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(errno.EIO, "simulated unlink failure")
        return orig_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", failing_unlink)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_delete", {"path": "tree", "recursive": True}))
    assert not result.ok
    assert calls["n"] == 2, "the second unlink must have been attempted"
    assert result.data.get("partial_effect") == "delete"
    deleted = result.data.get("deleted_paths")
    assert isinstance(deleted, list) and deleted
    after = _tree_snapshot(workspace.root)
    gone = set(before) - set(after)
    assert set(deleted) == gone, "reported deletions must match the actual effect"
    assert set((result.meta or {}).get("workspace_changed_paths", [])) == gone
    assert (workspace.root / "tree").is_dir(), "the directory itself must remain"


def test_write_partial_reports_truncated_file(monkeypatch, tmp_path: Path) -> None:
    # The write truncates the file and then fails (disk full). The
    # failure must report the truncated file as the actual effect,
    # instead of pretending nothing happened.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    target = workspace.root / "note.txt"
    target.write_text("original\n")
    orig_fdopen = os.fdopen

    def failing_fdopen(fd, mode="r", *args, **kwargs):
        if mode == "w":
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_fdopen(fd, mode, *args, **kwargs)

    monkeypatch.setattr(os, "fdopen", failing_fdopen)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "note.txt", "content": "replacement\n"})
        )
    assert not result.ok
    assert result.data.get("partial_effect") == "write"
    assert result.data.get("affected_paths") == ["note.txt"]
    assert (result.meta or {}).get("workspace_changed_paths") == ["note.txt"]
    assert target.read_text() == "", "the file was truncated before the write failed"


# --- S5 partial-effect accounting (tenth fix-pass, DOT FINDING 22:58, PR
# --- #234, 2026-12-07): AutoFileEffects read the changed paths only on
# --- success — a partial failure marked the accounting incomplete instead
# --- of confirming the paths, and a failed rollback of created parent
# --- directories was silent (_remove_created_dirs swallowed the error
# --- and returned nothing). The observer now records the paths a partial
# --- failure reports, and a failed rollback is reported as a remaining
# --- effect. ---


def test_partial_write_observed_by_auto_file_effects(monkeypatch, tmp_path: Path) -> None:
    # The write truncates the file and then fails (disk full). The
    # failure must report the truncated file — and the Auto budget
    # observer must record exactly that path and keep the accounting
    # complete, so the run can continue: on the unfixed code the
    # observer marked the accounting incomplete and the next write in
    # the same run was refused with workspace_file_effects_unknown.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    effects = AutoFileEffects(limit=10)
    gateway = _gateway(registry, access=access, effects=effects)
    target = workspace.root / "note.txt"
    target.write_text("original\n")
    before_revision = workspace.bind(principal_id="alice", session_id="chat-a").revision
    orig_fdopen = os.fdopen

    def failing_fdopen(fd, mode="r", *args, **kwargs):
        if mode == "w":
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_fdopen(fd, mode, *args, **kwargs)

    monkeypatch.setattr(os, "fdopen", failing_fdopen)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "note.txt", "content": "replacement\n"})
        )
        assert not result.ok
        assert result.data.get("partial_effect") == "write"
        assert (result.meta or {}).get("workspace_changed_paths") == ["note.txt"]
        assert target.read_text() == "", "the file was truncated before the write failed"
        # The observer confirmed the exact effect: the accounting stays
        # complete, and the run can continue with the next write.
        assert effects.touched_paths == {"note.txt"}
        assert effects.complete is True
        assert effects.count == 1
        after_revision = workspace.bind(principal_id="alice", session_id="chat-a").revision
        assert after_revision != before_revision, "the revision must account for the effect"
        monkeypatch.setattr(os, "fdopen", orig_fdopen)
        followup = gateway.call(
            ToolRequest("workspace_write", {"path": "other.txt", "content": "ok\n"})
        )
    assert followup.ok, followup.error
    assert effects.touched_paths == {"note.txt", "other.txt"}


def test_partial_delete_observed_by_auto_file_effects(monkeypatch, tmp_path: Path) -> None:
    # A recursive delete removes some entries and then fails. The
    # failure must report exactly which paths were deleted — and the
    # observer must record exactly those paths and keep the accounting
    # complete, so the run can continue.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    effects = AutoFileEffects(limit=10)
    gateway = _gateway(registry, access=access, effects=effects)
    tree = workspace.root / "tree"
    tree.mkdir()
    (tree / "a.txt").write_text("a\n")
    (tree / "b.txt").write_text("b\n")
    (tree / "c.txt").write_text("c\n")
    before = _tree_snapshot(workspace.root)
    orig_unlink = os.unlink
    calls = {"n": 0}

    def failing_unlink(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(errno.EIO, "simulated unlink failure")
        return orig_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", failing_unlink)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_delete", {"path": "tree", "recursive": True}))
    assert not result.ok
    assert calls["n"] == 2, "the second unlink must have been attempted"
    assert result.data.get("partial_effect") == "delete"
    deleted = result.data.get("deleted_paths")
    assert isinstance(deleted, list) and deleted
    after = _tree_snapshot(workspace.root)
    gone = set(before) - set(after)
    assert set(deleted) == gone, "reported deletions must match the actual effect"
    assert set((result.meta or {}).get("workspace_changed_paths", [])) == gone
    assert effects.touched_paths == gone, "the observer must record exactly the deleted paths"
    assert effects.complete is True
    assert effects.count == len(gone)


def test_failed_rollback_reports_remaining_dirs(monkeypatch, tmp_path: Path) -> None:
    # The parent creation fails partway (second mkdir), and the rollback
    # of the first created component fails too (rmdir refuses). The
    # refusal must report the directory left behind as a remaining
    # effect instead of pretending the refusal left nothing — and the
    # observer must record it.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    effects = AutoFileEffects(limit=10)
    gateway = _gateway(registry, access=access, effects=effects)
    (workspace.root / "keep.txt").write_text("keep\n")
    orig_mkdir = os.mkdir
    mkdir_calls = {"n": 0}

    def failing_mkdir(path, *args, **kwargs):
        mkdir_calls["n"] += 1
        if mkdir_calls["n"] == 2:
            raise PermissionError("simulated mkdir failure")
        return orig_mkdir(path, *args, **kwargs)

    def failing_rmdir(path, *args, **kwargs):
        raise OSError(errno.EACCES, "simulated rmdir failure")

    monkeypatch.setattr(os, "mkdir", failing_mkdir)
    monkeypatch.setattr(os, "rmdir", failing_rmdir)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "x/y/z.txt", "content": "x\n"})
        )
    assert not result.ok
    assert mkdir_calls["n"] == 2, "the second mkdir must have been attempted"
    assert result.data.get("partial_effect") == "rollback"
    assert result.data.get("remaining_paths") == ["x"]
    assert (result.meta or {}).get("workspace_changed_paths") == ["x"]
    assert (workspace.root / "x").is_dir(), "the unrolled-back directory stays behind"
    assert not (workspace.root / "x" / "y").exists()
    assert effects.touched_paths == {"x"}
    assert effects.complete is True


def test_failed_rollback_on_rename_reports_remaining_dirs(monkeypatch, tmp_path: Path) -> None:
    # A rename to a nested new path creates the destination parents and
    # then the rename itself fails. The rollback of the created parents
    # fails too: the refusal must report the directories left behind.
    from tools import workspace_tools as wt

    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    effects = AutoFileEffects(limit=10)
    gateway = _gateway(registry, access=access, effects=effects)
    (workspace.root / "a.txt").write_text("a\n")
    calls = {"n": 0}

    def failing_rename(*args, **kwargs):
        calls["n"] += 1
        raise OSError(errno.EIO, "simulated rename failure")

    def failing_rmdir(path, *args, **kwargs):
        raise OSError(errno.EACCES, "simulated rmdir failure")

    monkeypatch.setattr(wt, "_rename_noreplace", failing_rename)
    monkeypatch.setattr(os, "rmdir", failing_rmdir)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_rename", {"old_path": "a.txt", "new_path": "x/y/b.txt"})
        )
    assert not result.ok
    assert calls["n"] == 1, "the rename must have been attempted"
    assert result.data.get("partial_effect") == "rollback"
    # Root-relative paths: the created parents are "x" and "x/y".
    assert result.data.get("remaining_paths") == ["x", "x/y"]
    assert (result.meta or {}).get("workspace_changed_paths") == ["x", "x/y"]
    assert (workspace.root / "a.txt").read_text() == "a\n", "the source must be untouched"
    assert (workspace.root / "x" / "y").is_dir(), "the unrolled-back directories stay behind"
    assert effects.touched_paths == {"x", "x/y"}
    assert effects.complete is True


def test_successful_rollback_reports_no_effect(monkeypatch, tmp_path: Path) -> None:
    # The parent creation fails partway and the rollback succeeds: the
    # refusal leaves nothing behind, so it must report no partial
    # effect at all — a successful rollback must not invent one.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "keep.txt").write_text("keep\n")
    before = _tree_snapshot(workspace.root)
    orig_mkdir = os.mkdir
    calls = {"n": 0}

    def failing_mkdir(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise PermissionError("simulated mkdir failure")
        return orig_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", failing_mkdir)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_write", {"path": "x/y/z.txt", "content": "x\n"})
        )
    assert not result.ok
    assert calls["n"] == 2, "the second mkdir must have been attempted"
    assert result.data.get("partial_effect") is None
    assert (result.meta or {}).get("workspace_changed_paths") is None
    assert _tree_snapshot(workspace.root) == before


# --- S6: publication is atomic and verifies the principal --------------------


def test_bind_with_foreign_principal_refused(tmp_path: Path) -> None:
    workspace, _ = _make_workspace(tmp_path)
    with pytest.raises(WorkspaceUnavailable):
        workspace.bind(principal_id="bob", session_id="chat-b")


def test_publish_with_own_stage_succeeds(tmp_path: Path) -> None:
    workspace, _ = _make_workspace(tmp_path)
    binding = workspace.bind(principal_id="alice", session_id="chat-a")
    snapshot = workspace.capture(binding, limits=LIMITS)
    stage = workspace.stage(snapshot)
    (stage.root / "new.txt").write_text("new")
    published = workspace.publish(snapshot, stage, limits=LIMITS)
    assert published.revision != binding.revision
    assert (workspace.root / "new.txt").read_text() == "new"


def test_publish_with_foreign_stage_binding_refused(tmp_path: Path) -> None:
    # A stage bound to another principal cannot publish into this
    # workspace: _publish checks stage.binding against snapshot.binding.
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    alice_ws = ManagedWorkspace.create(parent, principal_id="alice")
    bob_ws = ManagedWorkspace.create(parent, principal_id="bob")
    alice_binding = alice_ws.bind(principal_id="alice", session_id="chat-a")
    alice_snapshot = alice_ws.capture(alice_binding, limits=LIMITS)
    bob_binding = bob_ws.bind(principal_id="bob", session_id="chat-b")
    bob_snapshot = bob_ws.capture(bob_binding, limits=LIMITS)
    bob_stage = bob_ws.stage(bob_snapshot)
    (bob_stage.root / "evil.txt").write_text("evil")
    with pytest.raises(WorkspaceUnavailable):
        alice_ws.publish(alice_snapshot, bob_stage, limits=LIMITS)
    assert not (alice_ws.root / "evil.txt").exists()


def test_every_workspace_file_tool_is_fail_closed_guarded() -> None:
    # Review minor 1: fail-closed rests on the gateway's explicit name
    # sets; a future workspace_* file tool registered without joining
    # them would silently bypass the guard. Pin the sets against the
    # canonical descriptors (workspace_run has its own fence,
    # workspace_terminal_run is not a file op, and the process tools
    # workspace_poll/workspace_log/workspace_kill use trusted run capture
    # over the durable process registry instead of the file binding).
    guarded = _WORKSPACE_WRITERS | _WORKSPACE_READERS
    non_file_tools = {
        "workspace_run",
        "workspace_terminal_run",
        "workspace_poll",
        "workspace_log",
        "workspace_kill",
    }
    # Connected-only Git metadata mutation is a distinct exact-intent lane;
    # neither generic backend file mutation nor local Git fallback is valid.
    # Name the exceptional descriptors explicitly so future workspace_*
    # registrations still fail this coverage test unless independently gated.
    connected_git = {"workspace_git_stage", "workspace_git_commit"}
    assert _CONNECTED_GIT == connected_git
    assert connected_git <= _CONNECTED_ONLY
    assert connected_git <= _WORKSPACE_OPERATIONS
    assert connected_git <= TOOL_METADATA.keys()
    assert not (guarded & connected_git)
    file_tools = {
        name
        for name in TOOL_METADATA
        if name.startswith("workspace_") and name not in (non_file_tools | connected_git)
    }
    assert file_tools, "no workspace file tools found in descriptors"
    assert file_tools == guarded, f"unguarded workspace file tools: {file_tools - guarded}"


@pytest.mark.parametrize("name", ["workspace_git_stage", "workspace_git_commit"])
def test_connected_git_never_uses_legacy_workspace_binding(tmp_path: Path, name: str) -> None:
    workspace, access = _make_workspace(tmp_path)
    (workspace.root / "source.py").write_text("unchanged")
    registry = _registry(tmp_path)
    registry.register(
        name, lambda _: pytest.fail("connected Git used a local handler"), capability="write"
    )
    gateway = _gateway(registry, access=access)
    args = {"paths": ["source.py"], "expected_snapshot_sha256": "a" * 64}
    if name == "workspace_git_commit":
        args["message"] = "Synthetic commit"
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest(name, args))
    _assert_unavailable(result)
    assert (workspace.root / "source.py").read_text() == "unchanged"


# --- S5 exclusive create through a symlink (Gemini high, PR #234,
# --- 2026-12-07): the seventh fix-pass made no-overwrite a property of
# --- the open (O_CREAT|O_EXCL), but `_open_write_final` resolved a
# --- symlink final component with readlink and recursed to the target
# --- without checking `exclusive` first — so an exclusive create
# --- (overwrite=False) on a path occupied by a DANGLING symlink created
# --- the link's target instead of refusing. The path is already occupied
# --- by the link itself, so the exclusive create must refuse before any
# --- recursion. NOTE on the setup: the handler resolves the requested
# --- path (`_ensure_in_workspace`) before the pinned open, so a link
# --- that already exists at call time is resolved away and never reaches
# --- `_open_write_final` — the link must appear in the TOCTOU window
# --- between the path check and the open, i.e. via `_swap_on_admit`,
# --- exactly like the raced-file tests. ---


def test_create_exclusive_refuses_dangling_symlink(monkeypatch, tmp_path: Path) -> None:
    # A concurrent actor plants a dangling symlink at the create path
    # between the handler's existence check and the pinned open: the
    # exclusive create (overwrite=False, the default) must refuse with
    # "already exists" and create nothing — neither the target nor any
    # parent. On the unfixed code the open raises EEXIST on the link,
    # the except branch readlinks it and recurses, and the target file
    # is created — bypassing overwrite=False.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    before = _tree_snapshot(workspace.root)

    def _plant() -> None:
        (workspace.root / "new.txt").symlink_to("missing.txt")

    swapped = _swap_on_admit(monkeypatch, _plant)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_create", {"path": "new.txt", "content": "created\n"})
        )
    assert not result.ok
    assert "уже существует" in (result.error or "")
    assert swapped["done"], "the link swap must have been exercised"
    assert not (workspace.root / "missing.txt").exists()
    assert _tree_snapshot(workspace.root) == {**before, "new.txt": "link:missing.txt"}


def test_create_exclusive_refuses_symlink_to_existing_file(monkeypatch, tmp_path: Path) -> None:
    # Same window, but the planted link points at an existing file: the
    # exclusive create must refuse and leave the target untouched. This
    # already held on the unfixed code (O_EXCL on the target open) — the
    # test pins the behaviour so the fix cannot regress it.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "real.txt").write_text("original\n")
    before = _tree_snapshot(workspace.root)

    def _plant() -> None:
        (workspace.root / "new.txt").symlink_to("real.txt")

    swapped = _swap_on_admit(monkeypatch, _plant)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_create", {"path": "new.txt", "content": "created\n"})
        )
    assert not result.ok
    assert "уже существует" in (result.error or "")
    assert swapped["done"], "the link swap must have been exercised"
    assert (workspace.root / "real.txt").read_text() == "original\n"
    assert _tree_snapshot(workspace.root) == {**before, "new.txt": "link:real.txt"}


def test_exclusive_create_refuses_symlink_chain(monkeypatch, tmp_path: Path) -> None:
    # A chain of links to a missing target must refuse at the FIRST
    # link: the exclusive check fires before any recursion, so no link
    # in the chain is followed and nothing is created. On the unfixed
    # code the chain is walked to the missing target and the file is
    # created there.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "second.txt").symlink_to("missing.txt")
    before = _tree_snapshot(workspace.root)

    def _plant() -> None:
        (workspace.root / "new.txt").symlink_to("second.txt")

    swapped = _swap_on_admit(monkeypatch, _plant)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest("workspace_create", {"path": "new.txt", "content": "created\n"})
        )
    assert not result.ok
    assert "уже существует" in (result.error or "")
    assert swapped["done"], "the link swap must have been exercised"
    assert not (workspace.root / "missing.txt").exists()
    assert _tree_snapshot(workspace.root) == {**before, "new.txt": "link:second.txt"}


def test_overwrite_create_through_dangling_symlink_works(monkeypatch, tmp_path: Path) -> None:
    # Non-exclusive (overwrite=True) is an explicit permission to
    # create through the link: the fix must not refuse following a
    # symlink on the normal path. This already held on the unfixed code
    # — the test pins the behaviour so the fix cannot be too broad.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)

    def _plant() -> None:
        (workspace.root / "new.txt").symlink_to("missing.txt")

    swapped = _swap_on_admit(monkeypatch, _plant)
    with workspace_root_context(workspace.root):
        result = gateway.call(
            ToolRequest(
                "workspace_create",
                {"path": "new.txt", "content": "created\n", "overwrite": True},
            )
        )
    assert result.ok, result.error
    assert swapped["done"], "the link swap must have been exercised"
    assert (workspace.root / "missing.txt").read_text() == "created\n"


# --- 11th fix-pass (Greptile + Gemini findings, PR #234) ----------------------
# 1. Read/write agree on ".." after a symlink (Greptile P1 :930).
# 2. A write/rename/delete under a 0300 parent works (Greptile P2 :319).
# 3. Search has a traversal budget (Greptile :1894/:1903/:1927/:1956).
# 4. O_NONBLOCK is cleared after the fstat type check (Gemini :400/:888).
# 5. CDLL(None) failure is ENOSYS, not a crash (Gemini :202).


def test_read_dotdot_after_symlink_agrees_with_write(tmp_path: Path) -> None:
    # Greptile P1 (PR #234): read, list and search stripped ".." lexically
    # before resolving symlinks, so "a/link/../note.txt" read "a/note.txt"
    # while the write path (real resolve) targeted "b/note.txt".
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    a = workspace.root / "a"
    b = workspace.root / "b"
    (b / "c").mkdir(parents=True)
    a.mkdir()
    (a / "link").symlink_to("../b/c", target_is_directory=True)
    (a / "note.txt").write_text("from-a\n")
    (b / "note.txt").write_text("from-b\n")
    with workspace_root_context(workspace.root):
        read = gateway.call(ToolRequest("workspace_read", {"path": "a/link/../note.txt"}))
        assert read.ok, read.error
        assert read.data.get("output") == "from-b\n"
        # The same path through the write handler targets the same file.
        written = gateway.call(
            ToolRequest("workspace_write", {"path": "a/link/../note.txt", "content": "written\n"})
        )
        assert written.ok, written.error
    assert (b / "note.txt").read_text() == "written\n"
    assert (a / "note.txt").read_text() == "from-a\n"


def test_read_dotdot_escape_still_refused(tmp_path: Path) -> None:
    # ".." is resolved component-wise now, but ".." at the root is still an
    # escape attempt — and a plain ".." inside the root still works.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    outside = tmp_path / "outside.txt"
    outside.write_text("topsecret\n")
    (workspace.root / "a").mkdir()
    (workspace.root / "a" / "note.txt").write_text("inside\n")
    with workspace_root_context(workspace.root):
        for bad in ("../outside.txt", "a/../../outside.txt"):
            result = gateway.call(ToolRequest("workspace_read", {"path": bad}))
            assert not result.ok
        ok = gateway.call(ToolRequest("workspace_read", {"path": "a/../a/note.txt"}))
        assert ok.ok, ok.error
        assert ok.data.get("output") == "inside\n"
    assert outside.read_text() == "topsecret\n"


@contextmanager
def _unreadable_dir(path: Path):
    """A directory with write+execute but no read (0300), restored after."""
    path.mkdir()
    os.chmod(path, 0o300)
    try:
        yield path
    finally:
        os.chmod(path, 0o700)


def test_write_into_unreadable_parent_dir(tmp_path: Path) -> None:
    # Greptile P2 (PR #234): open_for_write opened every parent with
    # O_RDONLY, so a write into a 0300 directory was refused even though
    # creating a file there needs only write+execute.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with _unreadable_dir(workspace.root / "drop"):
        with workspace_root_context(workspace.root):
            result = gateway.call(
                ToolRequest("workspace_write", {"path": "drop/note.txt", "content": "x\n"})
            )
        assert result.ok, result.error
    assert (workspace.root / "drop" / "note.txt").read_text() == "x\n"


def test_write_creates_parents_under_unreadable_dir(tmp_path: Path) -> None:
    # Same class as above, for the mkdir walk: creating parents under a
    # 0300 directory needs no read permission on it either.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with _unreadable_dir(workspace.root / "drop"):
        with workspace_root_context(workspace.root):
            result = gateway.call(
                ToolRequest("workspace_write", {"path": "drop/sub/note.txt", "content": "x\n"})
            )
        assert result.ok, result.error
    assert (workspace.root / "drop" / "sub" / "note.txt").read_text() == "x\n"


def test_rename_into_unreadable_parent_dir(tmp_path: Path) -> None:
    # Same class: rename opens both parents only as dir_fd for renameat2.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    (workspace.root / "src.txt").write_text("data\n")
    with _unreadable_dir(workspace.root / "drop"):
        with workspace_root_context(workspace.root):
            result = gateway.call(
                ToolRequest(
                    "workspace_rename", {"old_path": "src.txt", "new_path": "drop/moved.txt"}
                )
            )
        assert result.ok, result.error
    assert (workspace.root / "drop" / "moved.txt").read_text() == "data\n"
    assert not (workspace.root / "src.txt").exists()


def test_delete_file_in_unreadable_parent_dir(tmp_path: Path) -> None:
    # Same class: unlink/rmdir need only a dir_fd for the parent.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    with _unreadable_dir(workspace.root / "drop") as drop:
        (drop / "note.txt").write_text("x\n")
        with workspace_root_context(workspace.root):
            result = gateway.call(ToolRequest("workspace_delete", {"path": "drop/note.txt"}))
        assert result.ok, result.error
    assert not (workspace.root / "drop" / "note.txt").exists()


def test_search_dir_budget_truncates(monkeypatch, tmp_path: Path) -> None:
    # Greptile :1894/:1903/:1927/:1956: search had no directory cap — a
    # tree of empty directories was walked in full. Mirrors ListFilesTool.
    from tools import workspace_tools as wt

    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    for idx in range(10):
        (workspace.root / f"d{idx}").mkdir()
    monkeypatch.setattr(wt, "MAX_TREE_DIRS", 3)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "zzz_no_hit"}))
    assert result.ok, result.error
    assert result.data.get("truncated") is True
    assert "max_dirs" in (result.data.get("truncated_reasons") or [])
    assert result.data.get("dirs_visited", 0) <= 3
    assert result.data.get("dirs_skipped", 0) >= 1


def test_search_bytes_budget_truncates(tmp_path: Path) -> None:
    # Same root cause, read side: 6 files x 1.9 MB exceed MAX_SEARCH_BYTES
    # (10 MB), so the last file's content is not read and the search
    # reports truncated with the reason and the skipped count.
    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    for idx in range(6):
        (workspace.root / f"big{idx}.txt").write_text("x" * 1_900_000, encoding="utf-8")
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "zzz_no_hit"}))
    assert result.ok, result.error
    assert result.data.get("truncated") is True
    assert "max_bytes" in (result.data.get("truncated_reasons") or [])
    assert result.data.get("files_skipped", 0) >= 1
    assert result.data.get("bytes_read", 0) <= 10_000_000


def test_list_probe_skips_hidden_names_without_open(monkeypatch, tmp_path: Path) -> None:
    # Greptile :1894, second point: _dir_has_visible_children and _walk
    # opened every entry before classifying it. Hidden names are invisible
    # whatever they point at, so they must not cost a pinned open each.
    from tools import workspace_tools as wt

    workspace, access = _make_workspace(tmp_path)
    sub = workspace.root / "d"
    sub.mkdir()
    for idx in range(60):
        (sub / f".hidden{idx}.txt").write_text("x\n")
    (sub / "visible.txt").write_text("v\n")
    opens = {"n": 0}
    orig_open = wt._PinnedWorkspace.open

    def counting_open(self, rel):
        opens["n"] += 1
        return orig_open(self, rel)

    monkeypatch.setattr(wt._PinnedWorkspace, "open", counting_open)
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    assert _tree_names(tree) == {"d", "visible.txt"}
    # Root + d + the one visible file + its has_children probe: the 60
    # hidden entries must not cost a pinned open each (old code: ~120).
    assert opens["n"] <= 10


def test_pinned_open_clears_nonblock_after_type_check(tmp_path: Path) -> None:
    # Gemini high (PR #234): the read fd kept O_NONBLOCK after the fstat
    # type check, so a later read on NFS/FUSE could fail with EAGAIN.
    import fcntl

    from tools.workspace_tools import _PinnedWorkspace

    workspace, _access = _make_workspace(tmp_path)
    (workspace.root / "note.txt").write_text("hello\n")
    with _PinnedWorkspace(workspace.root) as pinned:
        fd, _resolved = pinned.open(Path("note.txt"))
        try:
            assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_NONBLOCK == 0
        finally:
            os.close(fd)


def test_pinned_write_open_clears_nonblock_after_type_check(tmp_path: Path) -> None:
    # Gemini high (PR #234): same, for the write fd.
    import fcntl

    from tools.workspace_tools import _PinnedWorkspace

    workspace, _access = _make_workspace(tmp_path)
    (workspace.root / "note.txt").write_text("hello\n")
    with _PinnedWorkspace(workspace.root) as pinned:
        fd, _resolved = pinned.open_for_write(Path("note.txt"), create=False)
        try:
            assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_NONBLOCK == 0
        finally:
            os.close(fd)


def test_rename_noreplace_cdll_failure_is_enosys(monkeypatch, tmp_path: Path) -> None:
    # Gemini medium (PR #234): CDLL(None) raises TypeError on Windows and
    # may raise OSError elsewhere; both must become fail-closed ENOSYS.
    import ctypes

    from tools.workspace_tools import _rename_noreplace

    def _boom(*args, **kwargs):
        raise TypeError("DLL name must be a string")

    monkeypatch.setattr(ctypes, "CDLL", _boom)
    with pytest.raises(OSError) as excinfo:
        _rename_noreplace(0, "a.txt", 0, "b.txt")
    assert excinfo.value.errno == errno.ENOSYS


def test_pinned_traverse_refuses_enosys_without_o_path(monkeypatch, tmp_path: Path) -> None:
    # Gemini medium (PR #234): os.O_PATH is Linux-only; on macOS the
    # pinned traverse open raised AttributeError instead of refusing.
    # The traverse walk is open_parent (the read walk opens parents with
    # O_RDONLY, not O_PATH); the write path reaches it for every parent.
    from tools import workspace_tools as wt
    from tools.workspace_tools import _PinnedWorkspace

    workspace, _access = _make_workspace(tmp_path)
    (workspace.root / "sub").mkdir()
    monkeypatch.setattr(wt, "_O_PATH", None, raising=False)
    with _PinnedWorkspace(workspace.root) as pinned:
        with pytest.raises(OSError) as excinfo:
            pinned.open_parent(Path("sub"))
    assert excinfo.value.errno == errno.ENOSYS


def test_pinned_mkdir_walk_refuses_enosys_without_o_path(monkeypatch, tmp_path: Path) -> None:
    # Same class, mkdir walk: parent creation opens each component with
    # O_PATH, so it must refuse the same way — and create nothing.
    from tools import workspace_tools as wt
    from tools.workspace_tools import _PinnedWorkspace

    workspace, _access = _make_workspace(tmp_path)
    monkeypatch.setattr(wt, "_O_PATH", None, raising=False)
    with _PinnedWorkspace(workspace.root) as pinned:
        with pytest.raises(OSError) as excinfo:
            pinned.ensure_parent_dirs(Path("new/note.txt"))
    assert excinfo.value.errno == errno.ENOSYS
    assert not (workspace.root / "new").exists()


@pytest.mark.skipif(not hasattr(os, "O_PATH"), reason="O_PATH is Linux-only")
def test_open_pinned_component_opens_directory(tmp_path: Path) -> None:
    # Guard: on a platform with O_PATH the helper still opens a real
    # directory fd (the happy path the two refusal tests disable).
    import stat

    from tools import workspace_tools as wt
    from tools.workspace_tools import _PinnedWorkspace

    workspace, _access = _make_workspace(tmp_path)
    (workspace.root / "sub").mkdir()
    with _PinnedWorkspace(workspace.root) as pinned:
        fd = wt._open_pinned_component("sub", dir_fd=pinned.fd)
        try:
            assert stat.S_ISDIR(os.fstat(fd).st_mode)
        finally:
            os.close(fd)


def test_search_dir_enumeration_cap_truncates(monkeypatch, tmp_path: Path) -> None:
    # DOT FINDING (PR #234 remainder, 12th fix-pass): search collected and
    # sorted every name in a directory before the traversal budgets
    # applied. Every seen entry — including skipped ones — must count
    # toward a per-directory enumeration cap, and the search must report
    # truncated when it fires.
    from tools import workspace_tools as wt

    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    for idx in range(60):
        (workspace.root / f".hidden{idx}.txt").write_text("x\n")
    (workspace.root / "visible.txt").write_text("needle\n")
    # raising=False: the constant is new, so on unfixed code this only
    # creates it and the assertions below must fail on behaviour.
    monkeypatch.setattr(wt, "MAX_DIR_ENTRIES", 3, raising=False)
    opens = {"n": 0}
    orig_open = wt._PinnedWorkspace.open

    def counting_open(self, rel):
        opens["n"] += 1
        return orig_open(self, rel)

    monkeypatch.setattr(wt._PinnedWorkspace, "open", counting_open)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "needle"}))
    assert result.ok, result.error
    assert result.data.get("truncated") is True
    assert "max_dir_entries" in (result.data.get("truncated_reasons") or [])
    # Base + root dir + at most 3 enumerated entries: the 60 hidden files
    # must not cost a pinned open each (old code: ~60+ opens).
    assert opens["n"] <= 10


def test_search_dir_enumeration_keeps_sorted_order(monkeypatch, tmp_path: Path) -> None:
    # Guard: bounding the enumeration must not drop the sorted order of
    # the entries that are examined.
    from tools import workspace_tools as wt

    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    for name in ("c.txt", "a.txt", "b.txt"):
        (workspace.root / name).write_text("needle\n")
    monkeypatch.setattr(wt, "MAX_DIR_ENTRIES", 10, raising=False)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_search", {"query": "needle"}))
    assert result.ok, result.error
    paths = [m["path"] for m in (result.data.get("matches") or [])]
    assert paths == sorted(paths)
    assert result.data.get("truncated") is False


def test_list_dir_enumeration_cap_truncates(monkeypatch, tmp_path: Path) -> None:
    # Same class in _walk: the listing collected and sorted every entry
    # before the per-directory children cap applied. Enumeration stops at
    # the cap; the node reports children_truncated with the reason.
    from tools import workspace_tools as wt

    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    gateway = _gateway(registry, access=access)
    sub = workspace.root / "many"
    sub.mkdir()
    for idx in range(60):
        (sub / f".hidden{idx}.txt").write_text("x\n")
    for idx in range(5):
        (sub / f"f{idx}.txt").write_text("x\n")
    monkeypatch.setattr(wt, "MAX_DIR_ENTRIES", 3, raising=False)
    with workspace_root_context(workspace.root):
        result = gateway.call(ToolRequest("workspace_list", {"path": "", "recursive": True}))
    assert result.ok, result.error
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
    assert len(children) <= 3
    tree_meta = result.data.get("tree_meta")
    assert isinstance(tree_meta, dict)
    assert tree_meta.get("truncated") is True
    assert "max_dir_entries" in (tree_meta.get("truncated_reasons") or [])


def test_dir_has_visible_children_conservative_on_cap(monkeypatch, tmp_path: Path) -> None:
    # _dir_has_visible_children has no truncated channel: when the
    # enumeration cap fires before a visible child is found, the directory
    # is reported as possibly having children rather than as a leaf.
    from tools import workspace_tools as wt

    workspace, access = _make_workspace(tmp_path)
    sub = workspace.root / "hid"
    sub.mkdir()
    for idx in range(60):
        (sub / f".hidden{idx}.txt").write_text("x\n")
    monkeypatch.setattr(wt, "MAX_DIR_ENTRIES", 3, raising=False)
    tree = _list_tree(workspace, access, tmp_path, path="", recursive=True)
    hid_node = next(
        (item for item in tree if isinstance(item, dict) and item.get("name") == "hid"),
        None,
    )
    assert isinstance(hid_node, dict)
    assert hid_node.get("has_children") is True
    assert hid_node.get("children") == []
    assert hid_node.get("children_truncated") is True


def test_owner_terminal_expected_binding_is_checked_at_gateway_dispatch(tmp_path):
    from shared.models import OwnerTerminalIntent

    workspace, access = _make_workspace(tmp_path)
    registry = _registry(tmp_path)
    observed = []

    class Terminal:
        def handle(self, request):
            observed.append(request.workspace_binding)
            return ToolResult.success()

    registry.register(
        "workspace_terminal_run", Terminal(), capability="exec", risk_classes=["execute"]
    )
    gateway = _gateway(registry, access=access)
    original_binding = access.bind()

    def request(expected):
        return ToolRequest(
            "workspace_terminal_run",
            {"command": "pwd", "cwd_mode": "session_root"},
            owner_terminal_intent=OwnerTerminalIntent(
                "alice", "chat-a", "pwd", lambda: False, expected
            ),
        )

    # A different session publishes after the UI checked the target but before
    # the worker obtains its scoped Gateway binding.
    with workspace.mutation(original_binding):
        (workspace.root / "change.txt").write_text("another session")
    with workspace_root_context(workspace.root):
        refused = gateway.call(request(original_binding))
        assert not refused.ok
        assert refused.meta["reason_code"] == "workspace_conflict"
        assert refused.meta["execution_started"] is False
        assert observed == []
        current_binding = access.bind()
        assert gateway.call(request(current_binding)).ok
        assert observed == [current_binding]
