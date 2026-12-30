---
id: workspace-files
title: "Workspace files and root selection"
summary: "Read and edit the selected, principal-owned project without executing code."
read_when: ["Inspect project files or apply a bounded edit", "Choose or recover a workspace root", "Understand file-only workspace and revision conflicts"]
related_tools: ["workspace_list", "workspace_read", "workspace_write", "workspace_create", "workspace_rename", "workspace_move", "workspace_delete", "workspace_patch", "workspace_search"]
dependencies: ["owned session and workspace root", "ToolGateway and workspace file budgets", "managed workspace pool when configured"]
related_docs: ["docs/agent/capabilities/sandbox-files.md", "docs/agent/capabilities/workspace-python-processes.md", "docs/agent/capabilities/workspace-project-index.md", "docs/agent/capabilities/workspace-git.md", "docs/agent/capabilities/workspace-terminal.md", "docs/agent/capabilities/desktop-files.md"]
---

# Workspace files and root selection

## Select the right surface

Use the workspace tools for a selected repository or project rather than legacy fs, an index or a terminal. First list with `{"path":".","recursive":false}`; search literal substring with `{"query":"class Example","path":"src","max_matches":20}`; read `{"path":"src/example.py","start_line":40,"max_lines":60,"max_bytes":4096}`. These operations observe the selected root, not GitHub or the real Desktop. Ask/chat exposes list/read/search, subject to runtime policy.

Use search result LF line numbers to read just the relevant range. Model sees at most 4096 UTF-8 bytes per read and 20 search matches; admitted arguments and raw results remain intact. `offset` (UTF-8 byte boundary) and `start_line` (one-based LF) are mutually exclusive. Continue with the returned `next_offset` and `expected_version` (SHA256 of observed file bytes); null next_offset means EOF, not that every line was inspected. On `workspace_file_changed` restart the read from the new version rather than combining old/new fragments. Narrow path/query when search reports truncation or skipped files. Model result projection may shorten a page further; its cursor is based only on delivered bytes. The owner UI retains its existing file-size limit.

File-only managed workspaces are real workspaces even without a qualified process backend. Root selection is session scope, not access to arbitrary directories. The owner legacy fallback is sandbox/project; a member has a distinct principal root. Managed pool resolves current and same-principal retired roots; retired roots are read-only, not moved or merged. Managed namespace is protected from Desktop and foreign principals. In Plan root changes and indexing are blocked; YOLO root selection can require FS_OUTSIDE_WORKSPACE approval. UI: Workspace root/browse/tree and session security routes; root response distinguishes file_operations managed, desktop and legacy_read_only. Check selected mode/profile and actual root; legacy fallback is not permission to write an unmanaged workspace.

## Mutations and constraints

- `workspace_write {"path":"notes.md","content":"new text"}` creates or replaces; prefer create with `overwrite:false` when replacement is unintended.
- rename takes old_path/new_path; move takes from_path/to_path. Target must not exist. Delete directory requires recursive:true, use explicit permission for destructive change.
- Patch a single text file using unified hunks without file headers; e.g. `{"path":"notes.md","patch":"@@ -1 +1 @@\n-old\n+new","dry_run":true}`. Dry-run validates without writing; re-read then apply actual authorized patch.
- Scope all paths within selected root. Pinned filesystem walks, path restrictions, constrained extensions, budgets, private runtime and symlink/mount checks apply. Workspace 2 MB per-file limit and bounded listing/search (2500 entries, 200 requested matches max) are not unrestricted archive access. Listing can omit ignored dirs such as .git and node_modules; read/search output may be truncated.
- ToolGateway enforces capability, approval and workspace revision. The editor uses content version for overwrite conflicts; the owner client can pass exact observed expected_target for index, commands and Git. It includes root, session incarnation, selection/security revision, mode and managed workspace/environment revision; Git also uses snapshot digest. Target is a precondition, not an authority grant.

## Failure and verification

On workspace_target_changed/409 or replaced session, refresh the root, mode, selection and file content; ask again before applying a changed effect. Foreign/absent session is handled as not found. On denial do not choose a different root to evade policy. A failed write, recursive delete or rollback can report partial_effect/affected_paths: inspect actual paths before recovery instead of re-running blindly. Verify exact content via workspace_read or UI file GET and observed changed paths/version; dry-run alone does not mean a change. Do not equate tree completeness or HTTP success with file contents.

## Evidence at source baseline

- `core/agent.py:register_tool`
- `core/tool_gateway.py:ToolGateway`
- `core/managed_workspace.py:ManagedWorkspacePool`
- `tools/workspace_tools.py:ListFilesTool`
- `tools/workspace_tools.py:ReadFileTool`
- `tools/workspace_tools.py:WriteFileTool`
- `tools/workspace_tools.py:ApplyPatchTool`
- `server/http/handlers/workspace.py:handle_ui_workspace_root_select`
- `server/http/handlers/workspace.py:handle_ui_workspace_file_put`
- `server/http/common/workspace_target.py:ExpectedWorkspaceTarget`

Existing test references (some included in the targeted suite below; others not executed):
- `tests/test_managed_workspace.py:test_once_approval_cannot_follow_workspace_revision_change`
- `tests/test_incarnation_workspace.py:test_workspace_reads_refuse_successors_during_root_resolution`
- `tests/test_workspace_tools.py`
- `tests/test_workspace_capture_projection.py`

Targeted synthetic tests: Combined synthetic workspace suite at exact 735bc579 in disposable git archive with pinned dependencies, PYTHONDONTWRITEBYTECODE=1: 137 passed, 2 deselected (real rootless/qualified opt-in), 107 warnings, 2.58s, exit 0. No live backend qualification.

Command: `python -m pytest -o addopts='' -p no:cacheprovider -q tests/test_github_import_target.py tests/test_shell_tool_edges.py tests/test_owner_terminal_execution.py tests/test_project_tool_index.py tests/test_managed_workspace.py tests/test_git_observation.py tests/test_workspace_process_tools.py -k 'not real_rootless and not real_qualified'`

No live deployment or backend qualification is asserted.
