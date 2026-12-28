---
id: workspace-project-index
title: "Project indexing and semantic search"
summary: "Index supported local project files and search semantic vectors, separately from literal source reads."
read_when: ["Semantic discovery of relevant project snippets", "Index existing local workspace", "Understand local vs OpenAI embeddings dependencies"]
related_tools: ["project"]
dependencies: ["selected workspace and principal vector DB", "configured embeddings route and runtime", "provider delegation for OpenAI"]
related_docs: ["docs/agent/capabilities/workspace-files.md", "docs/agent/capabilities/github-import.md"]
---

# Project indexing and semantic search

Use workspace_search for exact substring matches or direct read first when the location is known. Project semantic index is optional. The persistent default project flag is true; availability and execution still depend on current mode, configuration and authorization. Index only the intended local directory; e.g. `{"cmd":"index","args":["src"]}`, then `{"cmd":"find","args":["terminal","approval"]}`. Index separates code/doc namespaces and returns counts/skips; find returns scored path/snippets. Results are pointers; open current files to verify. No assumption of index freshness or complete repository coverage.

The User interface supports /project index and /project find through /ui/api/tools/project and a direct /ui/api/workspace/index to index the selected root. The latter separately gates Plan and supports expected_target, holding a managed inspection revision where applicable. These are not Git imports. Index writes vector state and may send file contents to configured embeddings provider; owner OpenAI key is gated, local embeddings do not need that key. Do not index confidential/foreign files or initiate paid calls without user authority.

On disabled/unavailable embeddings, provider_key_delegation_required, an empty query or invalid relative path, stop and use exact workspace reads if sufficient. On workspace_index_failed after indexing began, effects may have occurred: check counts/index state first rather than repeat a potentially billable operation. Verify by checking index result counts/skipped, find a known term, and read the matching current file. A semantic score is not a Git SHA or code execution proof.

## Evidence at source baseline

- `tools/project_tool.py:handle_project_request`
- `tools/project_tool.py:_dispatch_project_command`
- `server/http/handlers/project.py:handle_ui_project_command`
- `server/http/handlers/workspace.py:handle_ui_workspace_index_run`
- `server/http/common/workspace_index.py:index_workspace_root`
- `memory/vector_index.py:VectorIndex`

Existing test references (some included in the targeted suite below; others not executed):
- `tests/test_project_tool_index.py:test_project_index_rejects_symlink_escape`
- `tests/test_project_tool_stub.py`
- `tests/test_workspace_index.py`
- `tests/test_incarnation_project_command.py`

Targeted synthetic tests: Combined synthetic workspace suite at exact 735bc579 in disposable git archive with pinned dependencies, PYTHONDONTWRITEBYTECODE=1: 137 passed, 2 deselected (real rootless/qualified opt-in), 107 warnings, 2.58s, exit 0. No live backend qualification.

Command: `python -m pytest -o addopts='' -p no:cacheprovider -q tests/test_github_import_target.py tests/test_shell_tool_edges.py tests/test_owner_terminal_execution.py tests/test_project_tool_index.py tests/test_managed_workspace.py tests/test_git_observation.py tests/test_workspace_process_tools.py -k 'not real_rootless and not real_qualified'`

No live deployment or backend qualification is asserted.
