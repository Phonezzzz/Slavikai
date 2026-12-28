---
id: chat-delivery
title: "Interactive chat delivery, cancellation and reconnection"
summary: "Send a scoped chat request, distinguish pending decision/stream from accepted history and reconcile unknown delivery without duplicate execution."
read_when: ["Send or cancel a message", "Reconnect after timeout", "Avoid duplicate tool/model calls", "Verify run delivery"]
related_tools: []
dependencies: ["browser-auth", "session-history", "model-routes"]
related_docs: ["docs/architecture/TASK_RUN_STORAGE_CONTRACT.md", "docs/architecture/TASK_RUN_LIFECYCLE_CONTRACT.md", "docs/agent/capabilities/session-history.md", "docs/agent/capabilities/run-stop-recovery.md", "docs/agent/capabilities/chat-attachments.md", "docs/agent/capabilities/artifact-delivery.md", "docs/agent/capabilities/model-routes.md"]
---

# Interactive chat delivery, cancellation and reconnection

## Operation

- Create/select the correct owned session, keep the exact X-Slavik-Session header. POST /ui/api/chat/send with JSON content, optional validated attachments and supported routing modifiers. UI uses Idempotency-Key and a pending fingerprint; a different pending intent is not a retry.
- Inspect actual /ui/api/state, /status and session history; open GET /ui/api/chat/events/{session_id} for the current scoped live stream; a snapshot, declaration of active_generation and stream ID are different from durable canonical Run ID. Event replay is bounded; resync_required demands a fresh snapshot, not invented missing messages. Distinguish temporary deltas from persisted messages.
- Approval/decision is not success. Resolve only the current server decision with allowed choice; no repeat of the original request to get past it. On lost ACK of the original chat/send use GET /ui/api/sessions/{id}/runs/by-request with the original Idempotency-Key and canonical Run projection/evidence. This is read-only, scoped; correlation does not itself prove displayed answer or effect.
- POST /ui/api/chat/cancel with expected_stream_id set to the current stream identity if known; inspect cancellation and run-stop scope/settlement separately. STOP can be unconfirmed; never call a bridge-only outcome proof that every host process stopped.
- For a lost connection, reconcile session + history + Run + stream. Keep uncertain state; no automatic new key, no automatic dispatch after reconnect. Ask continuation uses the live Ask binding in canonical Run and exact decision identity; restart cannot create a replacement live agent. Read the TaskRun storage contract before implementing recovery.

## Example

A model request timed out while a tool was waiting for permission. Reopen the session, read its live decision and canonical Run with the initial key. If they cannot be matched, stop and show uncertain instead of re-sending the prompt. Verify recorded delivery and effects independently.


A lost acknowledgement from decision/respond or direct workspace command is not covered by the original durable ui.chat.send key lookup; use its own exact current state and effect readback. Missing correlation stays unknown.

## Evidence at source baseline

Code:
- `server/http/handlers/ui_chat.py:handle_ui_chat_send`
- `server/http/handlers/ui_chat.py:handle_ui_chat_cancel`
- `server/http/handlers/ui_chat.py:_handle_ui_send_impl`
- `server/http/handlers/events.py:handle_ui_chat_events_stream`
- `ui/src/app/use-session-transport.ts:1824`
- `ui/src/app/client-send-request.ts:prepareClientSend`
- `server/ui_hub.py`

Regression tests (source references, not an execution claim):
- `tests/ui_api/test_idempotency_http.py`
- `tests/ui_api/test_durable_submission.py`
- `tests/ui_api/test_run_request_correlation.py`
- `tests/ui_api/test_chat_cancel_run_stop.py`
- `tests/ui_api/test_initial_snapshot_generation.py`
- `tests/test_sse_replay_boundary.py`
- `ui/src/app/__tests__/session-transport-delivery.test.ts`
- `ui/src/app/__tests__/client-send-request.test.ts`

Limitations:
- Legacy non-TaskRun sends have bounded live cache, not universal restart-safe exactly-once operation.
- An unknown response, SSE disconnect or HTTP 200 does not alone prove model completion, no effect, or accepted Run.
- The web UI can discard a prior pending key only by explicit warning/confirmation; new key may cause duplicate work.

## Актуализация после смены main

`7c509d2f8bbb9562d67e65b8ffaa9cd0a2cc9a70` сохранил статический registry/routes и дополнил settlement: и decision/respond, и chat/cancel для durable Auto pause теперь используют общий finish_auto_rejection (exact scope, unclaimed pause, ABORTED + terminal cancelled, recheck workflow/incarnation). Claimed/unsettled STOP/invalid durable identity остаются typed 409; новое доказанное Auto rejection может быть завершено без Agent после restart; Ask resume — нет, но exact ранее записанного Ask rejection receipt можно распознать. Ask rejection сохраняет conservative state_changing=true и verification unknown (предыдущие approved effects могли произойти); точный retry ранее записанного false receipt распознаётся, но не доказывает отсутствия эффектов. 81 целевой синтетический тест на новом main прошёл, без live provider/host.
