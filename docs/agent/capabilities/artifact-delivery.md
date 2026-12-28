---
id: artifact-delivery
title: "Canvas, output artifacts and file download"
summary: "Distinguish persisted response artifacts from session-listed workspace files and actual downloadable bytes."
read_when: ["Need a downloadable answer, named code files, Canvas or artifact ZIP", "Troubleshoot missing file/artifact, stale version or download"]
related_tools: ["workspace_read", "workspace_list", "workspace_write"]
dependencies: ["session ownership and incarnation", "artifact record persistence", "workspace file list/root for binary files", "UI transport and artifact panel"]
related_docs: ["docs/agent/capabilities/document-generation.md"]
---

# Canvas, output artifacts and file download

## How to choose
For a short downloadable text report, use a named fence with a recognized extension, e.g. a line `report.md` followed by a markdown fenced block. Builder recognizes nearby filename markers (220-character window before each fence), deduplicates sanitized names, and creates file artifacts with id/version/digest. Recognized extensions include txt/md/csv/json/html/css, many source/config formats (exact allowlist in ui_artifacts); ordinary canvas text is a different artifact kind. Artifact identity/version/digest protect replay and UI deduplication (retention tests cover newest 100).

For a real binary file use permitted workspace tool/workflow and verify that file appears in session's file list; do not claim output merely because a path was mentioned. Authenticated GET session output/files routes return JSON; GET files/download?path= uses explicit list membership plus current owned session/incarnation, workspace root, no-symlink pinned fd, regular-file checks, private-path restrictions, 5,000,000-byte cap. Actual bytes served with sanitized filename and inferred MIME. GET artifacts/{id}/download accepts file artifact, encodes stored content as UTF-8; GET artifacts/download-all includes downloadable file artifacts only; without format=zip and with exactly one file it returns that file itself, not a ZIP. UI distinguishes source artifact, session file, and local text blob fallbacks.

## Failures and verification
404 file/record not found, 400 invalid path or non-file artifact; replacement refuses rather than lending successor workspace. Don't bypass path listing or fallback to unrelated root. Refresh owned session output and verify source kind, filename, content, length or checksum as appropriate, then use actual download route. Binary file MIME fallback is text/plain for unrecognized extension; inspect actual signature/type with authorized reader. Browser download automation (see browser capability) is a separate action; it does not automatically make a session artifact.

## Evidence

Code:
- `server/http/common/ui_artifacts.py:_build_output_artifacts`
- `server/http/common/ui_artifacts.py:_extract_named_files_from_output`
- `server/http/handlers/sessions.py:handle_ui_session_file_download`
- `server/http/handlers/sessions.py:handle_ui_session_artifact_download`
- `server/http/handlers/sessions.py:handle_ui_session_artifacts_download_all`
- `server/http/common/workspace_runtime.py:_read_workspace_file_bytes`
- `server/http/common/workspace_runtime.py:_artifact_file_payload`
- `server/http_api.py:MAX_DOWNLOAD_BYTES`
- `server/artifact_records.py:normalize_artifact`
- `ui/src/app/App.tsx:handleDownloadArtifact`
- `ui/src/app/App.tsx:handleDownloadAllArtifacts`

Existing tests (source inspected; not executed here):
- `tests/test_artifact_delivery.py:test_artifact_builder_emits_version_and_digest`
- `tests/test_artifact_delivery.py:test_artifact_append_is_idempotent_and_publishes_must_deliver_once`
- `tests/test_artifact_delivery.py:test_artifact_retention_keeps_newest_100_and_publishes_removed`
- `tests/ui_api/test_auth_and_session.py:test_ui_chat_send_named_files_create_file_artifacts_and_canvas`
- `tests/test_download_filename_contract.py`
- `tests/test_download_range_contract.py`

## Limitations

- Named fenced file artifacts are UTF-8 text and extension-allowlisted (not arbitrary binary documents).
- Tool-produced file paths are not embedded into the artifact builder: files_from_tools is explicitly discarded there. Session file download requires membership in the session files list.
- Canvas presentation alone says nothing about successful execution or verified deliverable.
- Bulk ZIP includes file artifacts, not every workspace file or ordinary text artifact.
