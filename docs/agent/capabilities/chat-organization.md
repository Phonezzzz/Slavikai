---
id: chat-organization
title: "Folders and chat export/import"
summary: "Organize chats within the current principal, and transfer chat history through explicit JSON export/import with sanitized privileges."
read_when: ["Rename or group chats", "Export chat history", "Import a chat archive"]
related_tools: []
dependencies: ["browser-auth", "session-history"]
related_docs: ["docs/agent/capabilities/session-history.md", "docs/agent/capabilities/artifact-delivery.md", "docs/agent/capabilities/browser-auth.md"]
---

# Folders and chat export/import

## Operation

GET/POST /ui/api/folders list/create, PATCH/DELETE folders/{folder_id} rename/delete; PUT sessions/{id}/folder moves an owned session. Check current folder and chat list after mutation. Foreign folder/session must not be resolved by guessing IDs.

GET /ui/api/settings/chats/export returns exported_at, count, sessions for that identity. Treat chat content and metadata as private, check recipient before any sharing. Import only trusted user-provided JSON: POST /ui/api/settings/chats/import with sessions array and explicit mode merge or replace. Validate complete archive first, prefer merge if user wants retention. Server parses against current principal, strips/downgrades privileges and reports sanitized counts. Capacity/oversize refusal leaves existing sessions unchanged. An exported permission or old decision grants no new privilege.

## Example

To move a chat, create/choose a folder then update that session's folder only; verify refreshed list. To restore a chat archive without deleting current chats, explicitly select merge, inspect imported and sanitized counts and verify named chats in list.


## Evidence at source baseline

Code:
- `server/http/handlers/sessions.py:handle_ui_folders_create`
- `server/http/handlers/sessions.py:handle_ui_folder_rename`
- `server/http/handlers/sessions.py:handle_ui_folder_delete`
- `server/http/handlers/sessions.py:handle_ui_session_folder_update`
- `server/http/handlers/sessions.py:handle_ui_chats_export`
- `server/http/handlers/sessions.py:handle_ui_chats_import`
- `server/http_api.py:_parse_imported_session`
- `server/ui_hub.py`

Regression tests (source references, not an execution claim):
- `tests/test_bounded_folders.py`
- `tests/test_folder_rename_delete.py`
- `tests/ui_api/test_settings_and_import_export.py:test_ui_chats_export_import_endpoints`
- `tests/test_ui_session_storage_persist.py`

Limitations:
- Archive is chat transfer, not full system backup, provider credential export, or a mechanism to import host authority.
- Default import mode is replace, which can remove existing sessions; require explicit intent and safe export before using it.
