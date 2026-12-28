---
id: desktop-files
title: "Real-host files and archives"
summary: "Search, read, create, transfer, trash and extract actual host files using typed Desktop tools, not sandbox paths."
read_when: ["Find or change real-host files", "Extract ZIP/TAR safely", "Verify file changes on Desktop"]
related_tools: ["desktop_file_search", "desktop_file_read", "desktop_file_write", "desktop_file_transfer", "desktop_file_delete", "desktop_archive_extract", "desktop_verify"]
dependencies: ["Desktop target", "DesktopPathSecurity", "ToolGateway and Desktop policy"]
related_docs: ["docs/agent/capabilities/desktop-approvals.md", "docs/agent/capabilities/workspace-files.md", "docs/agent/capabilities/desktop-system-processes.md"]
---

# Real-host files and archives

Search, read, create, transfer, trash and extract actual host files using typed Desktop tools, not sandbox paths.

**Access:** Registered model tools only in an authorized Desktop-target run. Owner Desktop mode; runtime policy and approvals apply.

## Selection and examples

- Search by root, query, modified_after and limit; inspect exact returned path using `desktop_file_read {path:"~/Documents/notes.txt"}`.
- Create using `desktop_file_write {path:"~/Documents/example.txt",content:"draft",overwrite:false}`; read back the bytes/text or use `desktop_verify {check:"file_contains",path:"~/Documents/example.txt",expected:"draft"}`.
- Move/copy/rename with operation, source, destination and overwrite. Policy checks both source and destination. After move verify destination and source absence; after copy examine retained source too.
- For archive extraction choose an ordinary destination and use typed extract, not a shell unzip. Check extracted member list and actual destination before claiming success.

## Policy and verification

Explicit denies cannot be overridden; ordinary paths default safe, sensitive system paths ask. Approvals are separate from postcondition evidence. `desktop_verify` also supports path_exists, path_missing and process_running (with expected identity); a generic success message is not sufficient when the run verifier reports unknown effects.

## Limits and failure handling
- Ordinary host paths are not managed workspace paths. Never cross into credential or protected runtime/config roots; recursive operations also inspect descendants and mounts.
- Existing files need explicit overwrite and approval. Delete is recoverable trash, not permanent purge.
- UTF-8 text reads are bounded; search is approximate name/time, not arbitrary content indexing. Archive formats limited to ZIP/TAR, with path/size/member checks.
- If transfer fails or verification cannot establish expected final state, inspect both source and destination; do not blindly retry overwrite.

## Evidence at source revision 735bc579

Code:
- `core/agent.py:desktop_tools`
- `tools/desktop_tools.py:DesktopFileSearchTool`
- `tools/desktop_tools.py:DesktopFileReadTool`
- `tools/desktop_tools.py:DesktopFileWriteTool`
- `tools/desktop_tools.py:DesktopFileTransferTool`
- `tools/desktop_tools.py:DesktopFileDeleteTool`
- `tools/desktop_tools.py:DesktopArchiveExtractTool`
- `tools/desktop_tools.py:DesktopVerifyTool`
- `core/desktop_security.py:DesktopPathSecurity`
- `core/approval_policy.py:decide_request`
- `core/postcondition_binding.py`

Tests (source evidence, not live qualification):
- `tests/test_desktop_tools.py:test_file_vertical_slice_write_read_move_verify_and_trash`
- `tests/test_desktop_tools.py:test_archive_extraction_blocks_path_traversal`
- `tests/test_desktop_tools.py:test_directory_copy_checks_protected_descendants_before_writes`
- `tests/test_desktop_tools.py:test_transfer_overwrite_restores_original_after_copy_failure`
