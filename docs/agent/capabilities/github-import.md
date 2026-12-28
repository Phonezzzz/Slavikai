---
id: github-import
title: "GitHub import: fenced clone surface"
summary: "Recognize GitHub import requests and the current disabled clone path; choose permitted read-only research instead."
read_when: ["Inspect a remote public GitHub repository", "Clone/import a GitHub repository", "Determine why import cannot run"]
related_tools: ["project", "web", "desktop_browser"]
dependencies: ["authenticated UI session and selected model", "NETWORK_RISK and EXEC_ARBITRARY approval", "isolated clone executor currently absent"]
related_docs: ["docs/agent/capabilities/workspace-project-index.md", "docs/agent/capabilities/workspace-git.md", "docs/agent/capabilities/sandbox-shell.md", "docs/agent/capabilities/workspace-files.md", "docs/agent/capabilities/github-public-research.md", "docs/agent/capabilities/web-search-http.md", "docs/agent/capabilities/desktop-browser.md"]
---

# GitHub import: fenced clone surface

For a public remote repository, use enabled web search/fetch or the explicitly available browser capability to inspect GitHub pages and source; distinguish remote branch/commit from a local checkout, verify exact publicly observed commit when necessary. Do not claim a GitHub API connector exists. Do not substitute Desktop or shell commands to overcome the sandbox fence. If you have an authorized local checkout, use workspace reads and qualified local Git observation instead.

The UI command `/project github_import https://github.com/example/sample main` (POST /ui/api/tools/project with command github_import and args string) accepts URL and optional branch. It checks NETWORK_RISK and EXEC_ARBITRARY approval categories; it constructs a principal fallback project destination under github/owner/repo, not arbitrary supplied host or selected managed directories. Existing names receive a suffix; only http(s) github.com/www.github.com accepted, owner/repo segments bounded, symlinks/dot segments refused. A selected model/session is still required by handler.

**Do not recommend import as currently usable.** The helper clone_github_repository unconditionally returns False and SANDBOX_EXECUTION_MESSAGE. Directory preparation can already create parent directories. Approval alone never enables host clone. The response exposes github_import.cloned and indexed separately (indexing is attempted only if clone succeeds); an HTTP response or approval banner is not a downloaded repository. For a future functioning clone path, verify clone status, destination, observed checkout SHA and indexing stats independently. In current code report the typed refusal and propose read-only alternatives, not another clone attempt.

## Evidence at source baseline

- `server/http/common/github_import.py:clone_github_repository`
- `server/http/common/github_import.py:resolve_github_target`
- `server/http/handlers/project.py:handle_ui_project_command`
- `server/http_api.py:UI_GITHUB_REQUIRED_CATEGORIES`
- `tools/tool_descriptors.py:TOOL_METADATA`

Existing test references (some included in the targeted suite below; others not executed):
- `tests/test_github_import_target.py:test_symlinked_github_root_refused_without_outside_creation`
- `tests/test_github_import_target.py:test_existing_target_gets_suffix`
- `tests/test_sandbox_execution_fence.py:test_workspace_import_diff_and_direct_container_runner_cannot_spawn`
- `tests/test_incarnation_project_command.py`

Targeted synthetic tests: Combined synthetic workspace suite at exact 735bc579 in disposable git archive with pinned dependencies, PYTHONDONTWRITEBYTECODE=1: 137 passed, 2 deselected (real rootless/qualified opt-in), 107 warnings, 2.58s, exit 0. No live backend qualification.

Command: `python -m pytest -o addopts='' -p no:cacheprovider -q tests/test_github_import_target.py tests/test_shell_tool_edges.py tests/test_owner_terminal_execution.py tests/test_project_tool_index.py tests/test_managed_workspace.py tests/test_git_observation.py tests/test_workspace_process_tools.py -k 'not real_rootless and not real_qualified'`

No live deployment or backend qualification is asserted.
