"""E04-T02: canonical workspace filesystem — acceptance tests.

Covers the contractual slice S1–S6 (docs/refinement/E04-T02.md §14) and the
mandatory tests of §10. DEC-E04-T02-Q1-001: the canonical backend is
ManagedWorkspace; without a binding a file operation is refused with a typed
error and never executes. workspace_run keeps its own fail-closed path
(RunCodeTool returns sandbox_execution_failure without a backend/binding)
and is not part of the file scope.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import pytest

from core.approval_policy import ApprovalContext
from core.managed_workspace import ManagedWorkspace, WorkspaceAccess, WorkspaceLimits
from core.tool_gateway import (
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
    # canonical descriptors (workspace_run has its own fence and
    # workspace_terminal_run is not a file op).
    guarded = _WORKSPACE_WRITERS | _WORKSPACE_READERS
    file_tools = {
        name
        for name in TOOL_METADATA
        if name.startswith("workspace_") and name not in {"workspace_run", "workspace_terminal_run"}
    }
    assert file_tools, "no workspace file tools found in descriptors"
    assert file_tools == guarded, f"unguarded workspace file tools: {file_tools - guarded}"
