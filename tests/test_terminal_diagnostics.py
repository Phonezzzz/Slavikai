from dataclasses import replace
from types import SimpleNamespace

from core.workspace_process_execution import RootlessProcessExecutor, WorkspaceProcessOutcome
from shared.models import ToolRequest
from shared.workspace_binding import WorkspaceBinding
from tools.workspace_tools import TERMINAL_DIAGNOSTIC_PROFILE, WorkspaceTerminalRunTool


def test_managed_terminal_diagnostics_exact_argv_and_honest_outcome(monkeypatch):
    binding = WorkspaceBinding("workspace", "principal", "session", "revision", "environment")
    seen = []
    outcome = WorkspaceProcessOutcome(
        state="exited",
        stdout=b"/workspace\n",
        stderr=b"",
        exit_code=0,
        signal=None,
        execution_started=True,
        reason_code=None,
        publication="none",
    )

    def execute(self, actual_binding, argv, **kwargs):
        assert actual_binding == binding
        assert kwargs["process_profile"] == TERMINAL_DIAGNOSTIC_PROFILE
        assert kwargs["cwd"] == "."
        seen.append(argv)
        return outcome

    monkeypatch.setattr(RootlessProcessExecutor, "execute_process", execute)
    tool = WorkspaceTerminalRunTool(
        python_executor=SimpleNamespace(
            profile=object(),
            workspace=object(),
            limits=object(),
            max_output_bytes=1000,
            staging_pool=None,
        )
    )
    request = replace(
        ToolRequest("workspace_terminal_run", {"command": "pwd"}), workspace_binding=binding
    )
    result = tool.handle(request)
    assert result.ok
    assert result.data["output"] == "/workspace\n"
    assert result.data["exit_code"] == 0
    assert seen == [("pwd",)]

    for invalid in ("pwd /etc", "ls -la /", "pwd; ls", "bash -c pwd", "rm file"):
        refusal = tool.handle(replace(request, args={"command": invalid}))
        assert not refusal.ok
        assert refusal.meta["execution_started"] is False
    assert seen == [("pwd",)]

    outcome = replace(
        outcome,
        state="unknown",
        exit_code=None,
        publication="retained",
        reason_code="workspace_transport_unknown",
    )
    unknown = tool.handle(request)
    assert not unknown.ok
    assert "exit_code" not in unknown.data
    assert unknown.meta["execution_review_required"] is True
