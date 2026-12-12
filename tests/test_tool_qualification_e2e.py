"""E04-T04 E2E acceptance on a real engine, opt-in only.

Runs only with ``SLAVIK_RUN_QUALIFIED_EXECUTION_E2E=1``; without it every test
here skips, so the default ``make check`` behaviour and coverage are unchanged.

What this file proves when the flag is set, on a real rootless Podman engine:
the registered ``workspace_run`` tool goes through ``ToolGateway`` to a real
``ContainerComputerBackend``, runs a temporary script, then loses its staging
helper for real (``RootlessStagePool.close``), refuses the next call before the
launch with the exact reason and ``execution_started=False``, and runs again
after a fresh pool restores the environment.

State root: a fresh root per run under ``SLAVIK_VERIFIER_E2E_STATE`` with its
own images, so cleanup of this run cannot touch a parallel run (DOT on #329).

Qualification prerequisite found by running it: ``core/rootless_stage_helper.py``
must not be group/world-writable (``chmod 644``); otherwise
``RootlessStagePool.open`` refuses with "staging helper file is unqualified".
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from core.approval_policy import ApprovalContext
from core.computer_backend import python_execution_availability
from core.container_computer_backend import ContainerComputerBackend
from core.managed_workspace import ManagedWorkspace, WorkspaceAccess, WorkspaceLimits
from core.rootless_podman import QUALIFIED_PYTHON_IMAGE, RootlessPodmanProfile
from core.rootless_staging import RootlessStagePool, StagingLimits
from core.tool_gateway import ToolGateway
from core.tool_loop import _availability_lost
from core.workspace_python_execution import RootlessPythonExecutor
from shared.models import ToolRequest, ToolResult
from shared.tool_availability import ToolAvailability
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry
from tools.workspace_tools import RunCodeTool, workspace_root_context

E2E_FLAG = "SLAVIK_RUN_QUALIFIED_EXECUTION_E2E"

# Реальный инкремент исполнения: каждый успешный запуск пишет в workspace
# следующее число. Счётчик — результат работы скрипта, не наблюдение теста.
COUNT_SCRIPT = """from pathlib import Path
path = Path("runs.txt")
count = int(path.read_text()) if path.exists() else 0
path.write_text(str(count + 1))
print(count + 1)
"""


def _requires_flag():
    return pytest.mark.skipif(
        os.environ.get(E2E_FLAG) != "1",
        reason=f"E04-T04 E2E needs a real qualified engine (opt-in {E2E_FLAG}=1)",
    )


def _state_helper():
    sys.path.insert(0, str(Path(__file__).parent))
    from tests import qualified_e2e_state

    return qualified_e2e_state


def _qualified_state() -> RootlessPodmanProfile:
    """A per-run state root on the shared image cache.

    ``tests/qualified_e2e_state.py`` links the immutable image layers and
    copies the writable engine metadata, so cleanup of this run cannot stop a
    container of a parallel run (DOT finding on #329).
    """
    sys.path.insert(0, str(Path(__file__).parent))
    from tests import qualified_e2e_state

    return qualified_e2e_state.qualify_run()


def _staging_limits() -> StagingLimits:
    return StagingLimits(16 * 1024 * 1024, 1024, 2)


def _runs(workspace: ManagedWorkspace) -> int:
    path = workspace.root / "runs.txt"
    if not path.exists():
        return 0
    return int(path.read_text(encoding="utf-8").strip())


@_requires_flag()
def test_registered_workspace_run_through_gateway_follows_the_engine(
    tmp_path: Path,
) -> None:
    """success -> real helper loss refusal -> success after a fresh pool."""
    profile, pool = _state_helper().qualify_run_with_pool()
    try:
        limits = WorkspaceLimits(1024, 65536, 50, 8)
        parent = tmp_path / "managed"
        parent.mkdir(mode=0o700)
        workspace = ManagedWorkspace.create(parent, principal_id="e2e")
        (workspace.root / "scripts").mkdir(exist_ok=True)
        (workspace.root / "scripts" / "count.py").write_text(COUNT_SCRIPT, encoding="utf-8")

        executor = RootlessPythonExecutor(profile, workspace, limits, 65536, staging_pool=pool)
        backend = ContainerComputerBackend(
            image=QUALIFIED_PYTHON_IMAGE,
            project_root=workspace.root,
            runtime="podman",
            python_executor=executor,
        )
        registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "tools.log"))
        # The listing probe is the same backend fact the dispatch gate reads, so a
        # real engine loss changes both the catalog and the call.
        registry.register(
            "workspace_run",
            RunCodeTool(backend=backend),
            capability="exec",
            availability=lambda: python_execution_availability(backend, principal_id="e2e"),
        )
        registry.set_execution_policy(mode="auto")

        # Production wiring: the scoped Gateway issues the Python binding itself
        # (``core/tool_gateway.py``), it never comes from tool arguments.
        def scoped_gateway(executor: RootlessPythonExecutor) -> ToolGateway:
            # Production wiring: the scoped Gateway issues the Python binding
            # itself (``core/tool_gateway.py``) and checks the run context whose
            # session owns the workspace access.
            return ToolGateway(
                registry=registry,
                workspace_access=WorkspaceAccess(
                    workspace, "e2e", "chat-e2e", executor.environment_revision
                ),
                approval_context=ApprovalContext(
                    safe_mode=False,
                    session_id="chat-e2e",
                    approved_categories={"EXEC_ARBITRARY"},
                ),
            )

        gateway = scoped_gateway(executor)

        def listed() -> set[str]:
            return {spec.name for spec in registry.list_tool_specs()}

        def call(current: ToolGateway) -> ToolResult:
            with workspace_root_context(workspace.root):
                request = ToolRequest(name="workspace_run", args={"path": "scripts/count.py"})
                return current.call(request)

        # 1. Healthy: the tool is published and the real engine runs the script.
        assert backend.python_availability(principal_id="e2e") is ToolAvailability.AVAILABLE
        assert "workspace_run" in listed()
        first = call(gateway)
        assert first.ok is True, first.error
        assert _runs(workspace) == 1

        # 2. Real loss: the staging helper of this pool is shut down, exactly
        #    what a dead helper looks like to the listing probe.
        pool.close()
        assert backend.python_availability(principal_id="e2e") is ToolAvailability.UNAVAILABLE
        assert "workspace_run" not in listed()
        refused = call(gateway)
        assert refused.ok is False
        # With a binding already issued the tool dispatches, and the real
        # executor refuses in ``prepare``: the pool is closed, so the refusal
        # carries ``workspace_unavailable`` from the typed exception, still
        # before any process.
        assert refused.meta["reason_code"] == "workspace_unavailable"
        assert refused.meta["execution_started"] is False
        assert _availability_lost(refused) is True
        assert _runs(workspace) == 1, "the refusal must not reach the engine"

        # 3. Restored: a fresh real pool on the same backend object. The
        #    executor is frozen, so recovery builds a new one from the same
        #    profile and workspace, and the backend keeps serving the same
        #    registered tool.
        pool = RootlessStagePool.open(profile, _staging_limits())
        executor = RootlessPythonExecutor(profile, workspace, limits, 65536, staging_pool=pool)
        backend.python_executor = executor
        assert backend.python_availability(principal_id="e2e") is ToolAvailability.AVAILABLE
        assert "workspace_run" in listed()
        gateway = scoped_gateway(executor)
        again = call(gateway)
        assert again.ok is True, again.error
        assert _runs(workspace) == 2
    finally:
        pool.close()
        _state_helper().release_run(profile.state_root)
