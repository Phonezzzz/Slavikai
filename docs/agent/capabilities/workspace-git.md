---
id: workspace-git
title: "Qualified local Git observation and mutation"
summary: "Observe local status/diff and perform exact approved stage/unstage/commit in a qualified managed workspace."
read_when: ["Check local repo changes or staging", "Stage, unstage or commit approved paths", "Handle stale Git target and ticket"]
related_tools: ["workspace_read", "workspace_search", "workspace_terminal_run"]
dependencies: ["qualified managed workspace Git observer and mutation service", "owned session and current snapshot", "owner YOLO outside Plan for writes", "EXEC_ARBITRARY approval"]
related_docs: ["docs/agent/capabilities/workspace-files.md", "docs/agent/capabilities/github-import.md", "docs/agent/capabilities/workspace-terminal.md", "docs/agent/capabilities/github-public-research.md"]
---

# Qualified local Git observation and mutation

Use /ui/api/workspace/git/status and git-diff to inspect actual local staged/unstaged changes. Status is local snapshot, not remote branch status. Return write_available and the observed target when qualification and policy allow. Without qualified observer, status/diff cannot be inferred. Do not equate unavailable, malformed observation or empty failure with clean.

Write admission: owner, owned YOLO workspace outside Plan, qualified mutation service, fresh observed target with workspace revision/environment, session incarnation and snapshot_sha256. Stage/unstage accepts explicit paths or structured all; prefer exact paths. Commit requires message. Verify chosen staged changes before commit. The server captures bounded snapshot, validates exact operation and issues a single-use ticket; approval typically requires EXEC_ARBITRARY and a ticketed decision exposes approve_once/reject. Client-supplied target is never new authorization. No mutation by editing .git or invoking a host shell.

Submit the freshly observed target to stage paths such as ["notes.md"]; approve the exact ticket if pending, refresh status and inspect staged diff. Commit only expected changes with an approved message. Qualified implementation uses isolated Git execution on a private snapshot with publication guard that protects ordinary file bytes/modes and unrelated metadata. Check returned result and freshly observed status/diff/commit identity; a guessed success or local UI notification is insufficient.

If target changed (409), ticket consumed/stale or git_mutation_unavailable, refresh observation and reconfirm; do not retry an approved stale effect. Partial or unknown effects require inspecting actual state, revision and cleanup before retry. A qualified test path does not imply the running deployment enables it. Remote branch state and import are different capabilities.

## Evidence at source baseline

- `server/http/common/workspace_git.py:observe_workspace_git`
- `server/http/common/workspace_git.py:GitMutationService`
- `server/http/handlers/workspace.py:handle_ui_workspace_git_status`
- `server/http/handlers/workspace.py:_prepare_git_mutation`
- `server/http/handlers/workspace.py:_check_git_write_approval`
- `core/git_publication_guard.py`
- `core/git_observation_command.py`
- `server/http/common/workspace_target.py:ExpectedWorkspaceTarget`

Existing test references (some included in the targeted suite below; others not executed):
- `tests/test_git_observation.py:test_git_mutation_ticket_is_scoped_exact_and_consumed_once`
- `tests/test_git_observation.py:test_expected_git_snapshot_and_revision_refused_before_ticket`
- `tests/test_git_observation.py:test_git_mutations_publish_only_metadata_and_preserve_file_mode`
- `tests/test_git_observation.py:test_real_qualified_git_observer_opt_in`
- `tests/test_sandbox_execution_fence.py:test_manual_git_and_container_do_not_bypass_fence`

Targeted synthetic tests: Combined synthetic workspace suite at exact 735bc579 in disposable git archive with pinned dependencies, PYTHONDONTWRITEBYTECODE=1: 137 passed, 2 deselected (real rootless/qualified opt-in), 107 warnings, 2.58s, exit 0. No live backend qualification.

Command: `python -m pytest -o addopts='' -p no:cacheprovider -q tests/test_github_import_target.py tests/test_shell_tool_edges.py tests/test_owner_terminal_execution.py tests/test_project_tool_index.py tests/test_managed_workspace.py tests/test_git_observation.py tests/test_workspace_process_tools.py -k 'not real_rootless and not real_qualified'`

No live deployment or backend qualification is asserted.
