---
id: workspace-terminal
title: "Workspace terminal and STOP"
summary: "Select bounded managed diagnostics, approved owner managed argv execution, or Desktop host action; legacy PTY is disabled."
read_when: ["Execute a manual terminal command", "Understand unavailable terminal or STOP result", "Distinguish managed command runner from real Desktop and PTY"]
related_tools: ["workspace_terminal_run", "desktop_shell", "workspace_kill"]
dependencies: ["selected session mode and security profile", "qualified managed rootless executor or separately admitted Desktop runtime/physical lease and typed host handler", "owner exact command intent and actual policy approval when required"]
related_docs: ["docs/agent/capabilities/workspace-python-processes.md", "docs/agent/capabilities/sandbox-shell.md", "docs/agent/capabilities/workspace-files.md", "docs/agent/capabilities/desktop-system-processes.md", "docs/agent/capabilities/desktop-approvals.md", "docs/agent/capabilities/run-stop-recovery.md", "docs/agent/capabilities/tool-gateway.md", "docs/agent/capabilities/approvals.md", "docs/agent/capabilities/host-bridge-runtime.md"]
---

# Workspace terminal and STOP

Choose the correct environment before showing a command. Discuss/Ask and Plan cannot run the manual terminal (409 terminal_mode_read_only); Act/Auto without owner general command lane permits only pwd, ls, ls -la in qualified selected managed snapshot. A safe first diagnostic is `{"command":"pwd","cwd_mode":"session_root"}` through authenticated POST `/ui/api/workspace/terminal/run`; request body is `command` and `cwd_mode`, optional `expected_target` (prefer exact fresh owner target when supported). HTTP 202 is pending approval, not output. Diagnostic timeout is 10s; do not use cwd_mode sandbox to escape root.

Owner Act/Auto + YOLO + qualified managed backend uses exact trusted command intent, session/workspace binding and exact trusted manual user intent; ask only when the current policy actually requests approval (YOLO can allow without a separate pending dialog). Command string parsed to argv, no shell; general managed runner timeout 60s. Pipelines, redirection, shell interpreters and command wrappers, and dangerous commands denied; binary availability and policy still determine execution. No arbitrary network or host execution. A UI owner expected_target must match actual selection/revision; it cannot provide Git digest on this endpoint. Release/cancel relies on cancellation fences and verified process settlement; do not assume STOP means cancelled if unconfirmed. Manual terminal registers a live stream identity (`manual_terminal=True`), not necessarily a durable canonical TaskRun. Use the same session and POST `/ui/api/chat/cancel` with `expected_stream_id` for the active manual terminal; `/ui/api/plan/cancel` only applies to the matching plan. Never use an unrelated historical run as STOP authority.

Explicit Desktop mode selects real host typed desktop_shell with argv/cwd, owner role, Desktop policy, physical lease and approval. It is not a fallback from Sandbox and cannot target protected managed namespace. Cross-check Desktop capability documentation for host effects. Verify UI shows actual environment, stdout/stderr, exit code and cwd; unavailable/unknown exit cannot be filled with guessed values.

The legacy /ui/api/terminal create/input is a separate PTY API: requires YOLO but TerminalTool.create_or_get and write_input always raise SandboxExecutionUnavailable, returning 503. Get/stream/resize/close manage observation/lifecycle; SSE is not proof of an executing PTY. TerminalTool.run_oneshot also refuses after legacy validation.

If terminal_command_not_available, choose allowed diagnostic or request proper mode/authorization; if sandbox_execution_unavailable or target changed, check qualification/current target and do not retry a command against another environment. Review raw HTTP/tool evidence including publication (none/published/retained), execution_review_required, changed_paths and actual exit where present. Web helper currently parses only the command status, stdout/stderr/exit/cwd/error (not all publication fields); do not say UI rendered evidence it does not display. Then reconcile any unknown effect; unknown state requires inspection, not another potentially destructive run. A successful read-only pwd/ls should not imply published changes. Do not turn model-hidden terminal into a generic model capability.

## Evidence at source baseline

- `core/agent.py:register_tool`
- `tools/workspace_tools.py:WorkspaceTerminalRunTool`
- `tools/workspace_tools.py:WorkspaceTerminalRunTool._run_owner_terminal`
- `server/http/handlers/workspace.py:_call_workspace_tool`
- `server/http/handlers/workspace.py:handle_ui_workspace_terminal_run`
- `server/http/handlers/terminal.py:handle_ui_terminal_create`
- `tools/terminal_tool.py:TerminalTool`
- `core/workspace_python_execution.py`

Existing test references (some included in the targeted suite below; others not executed):
- `tests/test_owner_terminal_execution.py:test_owner_terminal_general_argv_requires_exact_trusted_intent`
- `tests/test_owner_terminal_execution.py:test_owner_terminal_cancellation_never_publishes_and_retains_unknown`
- `tests/test_owner_terminal_execution.py:test_owner_terminal_real_rootless_publication_and_stop`
- `tests/test_incarnation_terminal.py`
- `tests/test_sandbox_execution_fence.py:test_manual_terminal_does_not_spawn_or_accept_input`

Targeted synthetic tests: Combined synthetic workspace suite at exact 735bc579 in disposable git archive with pinned dependencies, PYTHONDONTWRITEBYTECODE=1: 137 passed, 2 deselected (real rootless/qualified opt-in), 107 warnings, 2.58s, exit 0. No live backend qualification.

Command: `python -m pytest -o addopts='' -p no:cacheprovider -q tests/test_github_import_target.py tests/test_shell_tool_edges.py tests/test_owner_terminal_execution.py tests/test_project_tool_index.py tests/test_managed_workspace.py tests/test_git_observation.py tests/test_workspace_process_tools.py -k 'not real_rootless and not real_qualified'`

No live deployment or backend qualification is asserted.

## Connected executor (conditional S1)

In an explicitly pinned connected project, and only while a qualified device advertises it, `workspace_terminal_run` can be model-visible in Auto. It accepts fixed allowlisted commands on an isolated no-publication stage, never arbitrary shell or a basement subprocess. See [connected executor](connected-executor.md). Legacy manual workspace/terminal endpoints refuse in connected-only mode.
