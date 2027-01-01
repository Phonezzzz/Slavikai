---
id: run-stop-recovery
title: "STOP, durable recovery and correlation"
summary: "Stop an identified run, reconcile its durable state, and resume only a verified paused operation."
read_when: ["A run seems stuck or you need to stop it", "SSE disconnected, browser refreshed, or a request might already have executed", "Recovering an approval following process restart"]
related_tools: ["desktop_cleanup_unverified_launches", "workspace_kill", "workspace_poll", "desktop_process"]
dependencies: ["tool-gateway", "approvals", "run-workflow"]
related_docs: ["docs/WORKFLOW.md", "docs/USABLE.md", "docs/SOURCE_OF_TRUTH.md", "docs/agent/capabilities/run-workflow.md", "docs/agent/capabilities/approvals.md", "docs/agent/capabilities/run-observability.md", "docs/agent/capabilities/workspace-terminal.md", "docs/agent/capabilities/chat-delivery.md", "docs/agent/capabilities/android-client.md", "docs/agent/capabilities/host-bridge-runtime.md"]
---

# STOP, durable recovery and correlation

Non-authoritative catalog; inspected source at `735bc579117fac7c52defbe2cf09e7da0e1535fa`. No live deployment or runtime test claimed.

## Route selection
Use current session workflow cancellation (chat cancel or plan cancel) with matching operation identity. GET /ui/api/sessions/{session_id}/runs/recovery lists recovery records, /runs/by-request resolves only durable `ui.chat.send` admission by the original short unambiguous `Idempotency-Key` HTTP header (not body/query or new key), /runs/{run_id}/projection gives correlation/state, and /runs/{run_id}/recovery-evidence gives reconciliation evidence. The recovery handler requires owned session and canonical cursor/UUID where specified. A missing lookup is unknown, not proof of no effects. Lost ACK of an approval or manual workspace command is a different lane: re-read exact pending decision/current stream/run and target/output, verify actual effects/qualification. Direct workspace_run HTTP accepts a path and has no general durable by-request correlation or expected_target contract; never infer replay safety. If evidence is insufficient, keep uncertain and ask for operator review. Manual terminal STOP uses live stream identity, see workspace-terminal.

UnifiedStop stores a durable principal/run fence first, then target outcomes. The expected target census must be explicit, not inferred from whatever results arrived. Missing census or evidence means unconfirmed; confirmed target evidence alone is insufficient while an admitted dispatch receipt is unresolved. STOP request remains a permanent dispatch ban even when settled. Gateway atomically fences dispatch admission against STOP, records exact bounded receipt evidence, and refuses replay while a dispatch outcome remains unknown. Gateway refuses missing scope or unavailable fence before dispatch/retry.

Recovery validates stored scope, payload integrity and frozen policy digest. Durable restored Auto pause reconstructs previously recorded goal, operation/approval, budget, effects and postconditions; unknown/missing proof fails closed. Ask has a distinct live-only binding: context.resume_payload.canonical_run_id, waiting_for_source=live_ask and exact waiting_decision_id, not Auto durable_run_id. It can recover from client network interruption while the same admitted server continuation survives; after server restart or lost Agent the Ask decision cannot be resumed from historical IDs. Rejected Auto unclaimed pause settles the original Run through the durable versioned transition; unknown prior effects remain unknown. It does not silently reinterpret an old run under new policy. Use original identity and verify current record before resuming; if unsupported reconcile and start fresh only after assessing risk of duplicated effects.

Internal desktop_cleanup_unverified_launches is registered enabled, exec, desktop-only, model_exposed=False, with empty parameter object. Desktop runtime invokes it via gateway as rollback of launches belonging to the failed run and traces success/failure. It is not a user-facing general process killer or model tool. Inspect result; cleanup failure or unknown launch settlement is not success.

An exact tool-bearing Ask receipt may prove result submitted/delivered, not accepted or DONE. Do not invent acceptance from 200 or history alone.

Example: “Stop this run now. Tell me whether all targets actually stopped and whether it made changes before stopping. Do not repeat the operation until we reconcile.”

## Evidence
Code:
- `core/run_state_stop.py:UnifiedStop.stop`
- `core/run_state_stop.py:UnifiedStop.dispatch_denied`
- `core/tool_gateway.py:ToolGateway._stop_fence_refusal`
- `core/run_state_recovery.py:read_durable_pause`
- `core/run_state_recovery.py:restore_pause`
- `core/agent_tools.py:AgentToolsMixin.resume_restarted_auto_run`
- `core/task_run_storage.py`
- `server/http/handlers/recovery.py:handle_recovery_evidence`
- `server/http/handlers/recovery.py:handle_recovery_runs`
- `server/http/handlers/recovery.py:handle_run_by_request`
- `server/http/handlers/recovery.py:handle_run_projection`
- `server/http/handlers/ui_chat.py:handle_ui_chat_cancel`
- `core/agent.py:970`
- `core/desktop_runtime.py:_cleanup_unverified_launches`
- `tools/desktop_system_tools.py:DesktopUnverifiedLaunchCleanupTool`

Existing tests to consult (not executed here):
- `tests/test_run_state_stop.py`
- `tests/test_run_state_recovery.py`
- `tests/test_task_run_storage.py`
- `tests/test_m12_stop_responses.py`
- `tests/test_desktop_agent_registration.py`
- `tests/test_desktop_runtime.py`
- `tests/test_desktop_system_tools.py`

## Limitations
- STOP settlement is not a rollback guarantee and never lifts dispatch ban for the stopped run.
- No claim that any actual OS process has stopped absent target-specific evidence.
- Recovery GET surfaces report facts, not permission to rerun an operation; records may be absent, corrupt or unresumable.

## Актуализация после смены main

`7c509d2f8bbb9562d67e65b8ffaa9cd0a2cc9a70` сохранил статический registry/routes и дополнил settlement: и decision/respond, и chat/cancel для durable Auto pause теперь используют общий finish_auto_rejection (exact scope, unclaimed pause, ABORTED + terminal cancelled, recheck workflow/incarnation). Claimed/unsettled STOP/invalid durable identity остаются typed 409; новое доказанное Auto rejection может быть завершено без Agent после restart; Ask resume — нет, но exact ранее записанного Ask rejection receipt можно распознать. Ask rejection сохраняет conservative state_changing=true и verification unknown (предыдущие approved effects могли произойти); точный retry ранее записанного false receipt распознаётся, но не доказывает отсутствия эффектов. 81 целевой синтетический тест на новом main прошёл, без live provider/host.
