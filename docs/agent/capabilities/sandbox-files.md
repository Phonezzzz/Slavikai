---
id: sandbox-files
title: "Legacy general sandbox files"
summary: "List/read/write UTF-8 data within the caller’s general sandbox, distinct from selected project files."
read_when: ["Need a non-project sandbox artifact", "Distinguish fs from workspace_read/write or Desktop file tools"]
related_tools: ["fs"]
dependencies: ["principal fallback sandbox root", "fs tool enabled and execution policy"]
related_docs: ["docs/agent/capabilities/workspace-files.md", "docs/agent/capabilities/sandbox-shell.md", "docs/agent/capabilities/desktop-files.md"]
---

# Legacy general sandbox files

Prefer workspace tools for project tasks. For a known general sandbox artifact when enabled, call fs with op:list and path:".", op:read with relative path, or op:write with relative path and content. The Agent binds a principal fallback sandbox (owner sandbox/, member separate sandbox-principals root); standalone helper defaults are not grants for session callers. The persistent default fs flag is true, but this is an exec-class registry entry even for reads, not an ordinary Ask/Plan read tool. Actual session flag and current policy still govern dispatch.

Absolute/escaping paths are rejected by sandbox normalization; UTF-8/size/invalid-operation and missing-path failures are returned rather than execution. Write creates parent directories and replaces a file; confirm before overwriting. Verify with a fresh fs read. A successful fs operation proves only the sandbox artifact, not a Desktop file or managed workspace publication.

## Evidence at source baseline

- `tools/filesystem_tool.py:handle_filesystem`
- `tools/filesystem_tool.py:FilesystemTool`
- `core/agent.py:register_tool`
- `shared/sandbox.py:normalize_sandbox_path`

Existing tests (not executed in this lane):
- `tests/test_sandbox_execution_fence.py`
- `tests/test_workspace_tools.py`

Source inspection only; no live deployment or backend qualification is asserted.
