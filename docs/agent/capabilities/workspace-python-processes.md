---
id: workspace-python-processes
title: "Qualified workspace Python and durable processes"
summary: "Run scoped Python scripts synchronously or in a durable detached process only with verified isolated execution."
read_when: ["Execute task script in selected managed workspace", "Poll or cancel a detached process", "Understand file-only vs process-qualified workspace"]
related_tools: ["workspace_run", "workspace_poll", "workspace_log", "workspace_kill"]
dependencies: ["qualified rootless Podman backend and pinned profile", "managed workspace binding, revision and process staging", "durable WorkspaceProcessService and trusted run capture for detached"]
related_docs: ["docs/agent/capabilities/workspace-terminal.md", "docs/agent/capabilities/workspace-files.md", "docs/agent/capabilities/sandbox-shell.md", "docs/agent/capabilities/host-bridge-runtime.md", "docs/agent/capabilities/run-stop-recovery.md"]
---

# Qualified workspace Python and durable processes

When the goal actually requires Python execution, not just file edits, check that workspace_run is available in the active runtime. Prepare and read script relative to selected project (only .py allowed), e.g. `{"path":"scripts/check.py","detached":false}`. Running code is execution, requires permitted mode and approval policy; tool arguments never grant new scope or backend qualification. Rootless private stages bind principal/session/workspace/revision/environment; process output is bounded and changed files publish only under settlement and validation rules. No network or host fallback presumed.

The UI /ui/api/workspace/run dispatch accepts path only (synchronous); its response provides path/stdout/stderr/exit_code, not the full durable process result. For background work, if process service available and bound to a trusted run, `{"path":"scripts/check.py","detached":true}` returns process_id. Use workspace_poll with process_id/stdout_offset/stderr_offset/max_bytes; workspace_log with stream stdout or stderr, offset/max_bytes; at most 2048 raw bytes per stream per call. Give exactly one selector: process_id for a detached process, or result_id (capture.result_id from the brief workspace_run view) for a bounded text fragment of the stored synchronous capture in the same trusted run; the fragment is not digest-verified evidence. workspace_log stays published without a detached registry, but its process_id route then refuses; poll/kill still require the registry. Continue from returned offsets, respect truncation; process_id is not system PID or permission to other principal's processes. workspace_kill targets one process, repeated calls for terminal process idempotent. STOP fences further launches and attempts to stop only own run processes; unconfirmed kill or incomplete census is unconfirmed cancellation, not settled STOP.

Availability distinguishes backend unavailable, failed/unknown probe and principal stage busy/retained; never substitute unisolated Python. On sandbox_execution_unavailable/workspace_binding_required/process_unavailable, inspect availability, ownership and mode; on workspace_principal_stage_busy/review-required or unknown launch (process_spawn_unconfirmed), operator reconciliation is needed before another execution. Staged data may be retained, no automatic copy/publish or repeated run. Verify actual exit state/code, bounded stdout/stderr and publication/changed paths; inspect expected resulting file. Detached controls work only with service, stable scope and valid process record.

Direct HTTP `/ui/api/workspace/run` consumes a path; it is not a universal Idempotency-Key or expected_target-safe command lane. Lost response is not retry authority: check current scope, process/output/files and actual publication/changed paths; if uncertain, stop and reconcile manually.

## Evidence at source baseline

- `core/agent.py:_workspace_run_availability`
- `tools/workspace_tools.py:RunCodeTool`
- `tools/workspace_process_tools.py`
- `core/workspace_python_execution.py`
- `core/workspace_process_service.py:WorkspaceProcessService`
- `core/workspace_podman_process_backend.py`
- `core/workspace_process_registry.py`
- `server/http/handlers/workspace.py:handle_ui_workspace_run`

Existing test references (some included in the targeted suite below; others not executed):
- `tests/test_workspace_process_tools.py:test_detached_run_returns_process_id_and_records_run_reference`
- `tests/test_workspace_process_tools.py:test_kill_is_idempotent_and_foreign_process_is_not_found`
- `tests/test_workspace_process_tools.py:test_stop_kill_unconfirmed_is_not_recorded_as_confirmed`
- `tests/test_workspace_process_tools.py:test_agent_publishes_process_tools_only_with_registry`
- `tests/test_workspace_python_execution.py`
- `tests/test_workspace_podman_process_backend.py`
- `tests/test_sandbox_execution_fence.py:test_approved_sandbox_run_cannot_spawn_host_process`

Targeted synthetic tests: Combined synthetic workspace suite at exact 735bc579 in disposable git archive with pinned dependencies, PYTHONDONTWRITEBYTECODE=1: 137 passed, 2 deselected (real rootless/qualified opt-in), 107 warnings, 2.58s, exit 0. No live backend qualification.

Command: `python -m pytest -o addopts='' -p no:cacheprovider -q tests/test_github_import_target.py tests/test_shell_tool_edges.py tests/test_owner_terminal_execution.py tests/test_project_tool_index.py tests/test_managed_workspace.py tests/test_git_observation.py tests/test_workspace_process_tools.py -k 'not real_rootless and not real_qualified'`

No live deployment or backend qualification is asserted.
