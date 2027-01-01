---
id: session-history
title: "Sessions, history and regeneration"
summary: "Create, select and read principal-scoped history; distinguish the legacy browser replace flow from atomic ordinary Ask regeneration."
read_when: ["Create or switch a chat", "Regenerate a previous answer", "Find history after restart or stale target"]
related_tools: []
dependencies: ["browser-auth"]
related_docs: ["docs/architecture/ATOMIC_CHAT_REGENERATION.md", "docs/architecture/TASK_RUN_STORAGE_CONTRACT.md", "docs/agent/capabilities/chat-delivery.md", "docs/agent/capabilities/run-stop-recovery.md", "docs/agent/capabilities/chat-organization.md", "docs/agent/capabilities/android-client.md"]
---

# Sessions, history and regeneration

## Selection

Use GET/POST /ui/api/sessions to list/create; GET sessions/{id} for owned session snapshot, PATCH sessions/{id}/title for title, DELETE only when explicitly intended. GET sessions/{id}/history?lane=chat or lane=workspace returns messages and opaque history_revision. Never merge chat and workspace messages or treat IDs as portable across principals. Foreign/absent session yields 404; stale incarnation/read can return 409, requiring fresh authorized selection. Session creation can refuse capacity.

The server's explicit primary chat designation is a per-principal pointer, not a new conversation or execution grant. GET /ui/api/primary-session returns session_id and revision (null initially). To designate an existing owned ordinary (unpinned) session, PUT the same route with session_id, expected_revision from that GET, and expected_target_history_revision from the target's authenticated GET /sessions/{id}. A stale selection conflicts; refresh and ask for an explicit new choice, never silently retry or rebind. Null session_id with null expected_target_history_revision explicitly clears the designation. The selected session is protected against automatic TTL/quota eviction, still counts toward quota, and retains its permissions. Pinned project sessions cannot be designated; the pointer grants no computer or host binding. Permitted explicit deletion or replacement clears the pointer, without recreating the session. Clients are not automatically switched by this API.

The hot history above is not a full transcript. For durable SQLite originals, GET /ui/api/sessions/{id}/history/originals?lane=chat&limit=50 returns messages in that lane's original order and next_cursor (null at the end). Follow the returned cursor with the same owned session and lane; limit is 1–100 with a separate 8 MiB raw-row page budget. Do not construct or modify cursors. A changed revision/incarnation requires starting again; foreign/missing sessions remain 404. An oversized original is explicitly refused (413), never silently omitted. This read does not expand model context, provide full archive export, or enable automatic UI paging.

For native/contract-aware atomic regeneration, read exact last assistant ID, original parent user ID, opaque revision and original content/attachments. Send a SINGLE POST /ui/api/chat/send, exact existing session and new action key, with original content/attachments and regenerate:{assistant_message_id,parent_user_message_id,history_revision}. No DELETE first. Original remains until typed provider success + final CAS. Refusal/STOP before CAS preserves old answer; replay is bound to the exact key/incarnation. Receipt regeneration.status=replaced contains message/run identities and separate run_completion_confirmed. Verify current history and canonical Run if ACK lost. Never silently fall back to legacy deletion.

Current browser implementation is different: If-Match last assistant DELETE, then POST. Its CAS guards the selected pair, not the gap between operations. Warn user about interrupted replacement rather than promise atomic behavior.

## Example

Read an ordinary Ask turn, confirm the exact old assistant and parent/revision, submit one replacement. A stale revision must be reobserved and explicitly reconfirmed; a timeout requires read reconciliation, not a second model send.


## Evidence at source baseline

Code:
- `server/http/handlers/sessions.py:handle_ui_sessions_create`
- `server/http/handlers/sessions.py:handle_ui_session_get`
- `server/http/handlers/sessions.py:handle_ui_session_history_get`
- `server/http/handlers/sessions.py:handle_ui_session_messages_last_delete`
- `server/http/handlers/sessions.py:handle_ui_session_delete`
- `server/http/handlers/sessions.py:handle_ui_session_title_update`
- `server/ui_session_storage.py`
- `server/ui_hub.py`
- `ui/src/app/use-session-transport.ts:1826`
- `server/http/handlers/ui_chat.py:_handle_ui_send_impl`

Regression tests (source references, not an execution claim):
- `tests/ui_api/test_auth_and_session.py:test_ui_sessions_api_create_send_get_history`
- `tests/ui_api/test_auth_and_session.py:test_ui_sessions_persist_after_restart`
- `tests/ui_api/test_auth_and_session.py:test_foreign_session_returns_404_consistently`
- `tests/test_incarnation_session_reads.py`
- `tests/ui_api/test_atomic_regeneration.py`
- `tests/test_session_drop_cleanup.py`

Limitations:
- Web retains legacy two-request DELETE + send regeneration, so interrupted send can leave the old pair removed.
- Atomic replacement is limited to ordinary Ask; no generic Auto/Plan/Act/Desktop regeneration or canvas artifact regeneration.
- History revision invalidates across history changes, import, restart; atomic history commit and Run acceptance are separate.
