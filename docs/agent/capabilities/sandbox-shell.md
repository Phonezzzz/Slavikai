---
id: sandbox-shell
title: "Legacy sandbox shell fence"
summary: "Recognize the registered legacy shell as validation-only, not a working subprocess executor."
read_when: ["User asks for shell execution", "Shell policy/config refuses a command"]
related_tools: ["shell"]
dependencies: ["shell tool flag", "ShellConfig validation", "isolated execution absent in this legacy handler"]
related_docs: ["docs/agent/capabilities/workspace-terminal.md", "docs/agent/capabilities/workspace-python-processes.md", "docs/agent/capabilities/workspace-files.md"]
---

# Legacy sandbox shell fence

The tool schema is {"command":"..."}; policy loads allowed commands and validates syntax, dangerous commands, chains, absolute paths and traversal, configured root. After successful validation, handle_shell returns sandbox_execution_failure unconditionally. Example `{"command":"ls"}` may pass allowlist validation but cannot execute here.

For file investigation use workspace_list/read/search. If execution is unavoidable and the user authorized it, choose a qualified workspace Python run or manual terminal in the appropriate mode, not a host fallback. Do not modify config or approval to overcome the fence. Verify the actual tool result, not command acceptance. If unavailable, report refusal; no stdout, exit code or host effect may be claimed.

## Evidence at source baseline

- `tools/shell_tool.py:handle_shell`
- `tools/shell_tool.py:_validate_args`
- `config/shell_config.py:ShellConfig`
- `core/agent.py:register_tool`
- `shared/sandbox_execution.py:sandbox_execution_failure`

Existing test references (some included in the targeted suite below; others not executed):
- `tests/test_shell_tool_edges.py:test_shell_cannot_spawn_even_a_known_safe_command`
- `tests/test_shell_tool_edges.py:test_allowed_shell_command_requires_isolation`
- `tests/test_shell_tool_no_policy_mutation.py`
- `tests/test_sandbox_execution_fence.py`

Targeted synthetic tests: Combined synthetic workspace suite at exact 735bc579 in disposable git archive with pinned dependencies, PYTHONDONTWRITEBYTECODE=1: 137 passed, 2 deselected (real rootless/qualified opt-in), 107 warnings, 2.58s, exit 0. No live backend qualification.

Command: `python -m pytest -o addopts='' -p no:cacheprovider -q tests/test_github_import_target.py tests/test_shell_tool_edges.py tests/test_owner_terminal_execution.py tests/test_project_tool_index.py tests/test_managed_workspace.py tests/test_git_observation.py tests/test_workspace_process_tools.py -k 'not real_rootless and not real_qualified'`

No live deployment or backend qualification is asserted.
