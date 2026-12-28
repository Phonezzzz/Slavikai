---
id: approvals
title: "Approvals, security and continuation"
summary: "Use exact pending decisions and scoped grants; distinguish hard deny, safe mode and manual authorization."
read_when: ["A run asks permission or a user must log in", "A tool is blocked by policy or an approval expired"]
related_tools: []
dependencies: ["tool-gateway"]
related_docs: ["docs/WORKFLOW.md", "docs/USABLE.md", "docs/SOURCE_OF_TRUTH.md", "docs/agent/capabilities/tool-gateway.md", "docs/agent/capabilities/run-stop-recovery.md", "docs/agent/capabilities/desktop-approvals.md", "docs/agent/capabilities/memory-save.md"]
---

# Approvals, security and continuation

Non-authoritative catalog; inspected source at `735bc579117fac7c52defbe2cf09e7da0e1535fa`. No live deployment or runtime test claimed.

## Route selection
For a pending UI decision use POST /ui/api/decision/respond in the original authenticated session, with the current decision identity and a valid offered response. This handler resolves tool, plan, agent, manual authentication and other typed decisions; memory and Git decisions have their own domain semantics. Do not send a new ordinary chat message as a substitute for approval. Automation-only POST /slavik/approve-session is admin-bearer authentication and separately scoped to the automation principal/session and recognized categories.

Sandbox action intents and risk classes drive allow / require_approval / block. HARD_DENY precedes safe-mode disablement. Desktop policy is independently resolved against canonical actions, hard defaults and scoped rules; browser editing origin comes from the trusted live page provider, not model-supplied URL. One-use rules are consumed on allow. A once continuation compares canonical request JSON and session ID with the approved subject, rechecks workspace binding and policy; Desktop rules remain authoritative rather than injecting category grants. Manual login completion resumes the corresponding auth attempt and reobserves the actual page; a user saying finished is not evidence of login.

## Constraints and recovery
Reject ambiguous, expired, wrong-session, replayed or replaced decisions. A changed subject, workspace or model/policy invalidates continuation where checked; ask for a fresh decision rather than trying altered arguments. A claimed approval is not proof of success. Inspect the actual tool result, run outcome and effect/readback; distinguish no dispatch from unknown settlement. If irreversible effects may already have occurred, reconcile before retry.

Example: “Show me the exact pending action and its consequences. Wait for my confirmation, then execute only that action and verify the result.”

## Evidence
Code:
- `core/approval_policy.py:decide_action`
- `core/approval_policy.py:decide_request`
- `core/approval_policy.py:build_approval_request`
- `core/tool_gateway.py:ToolGateway.call_approved_once`
- `core/tool_gateway.py:ToolGateway.call_user_auth_resumed`
- `core/agent_tools.py:AgentToolsMixin.resume_chat_approval`
- `server/http/handlers/decision.py:handle_ui_decision_respond`
- `server/http/handlers/decision.py:_complete_ui_decision`
- `server/http/handlers/slavik.py:handle_approve_session`

Existing tests to consult (not executed here):
- `tests/test_approval_policy.py`
- `tests/test_approval_gate.py`
- `tests/test_approval_grants.py`
- `tests/test_incarnation_approval_continue.py`
- `tests/test_incarnation_decision_answer.py`
- `tests/test_desktop_policy.py`

## Limitations
- Safe mode disabled is not universal permission; hard denial, execution membership, STOP, target policy and isolation remain separate.
- Automation admin session categories do not grant UI Desktop actions.

## Актуализация после смены main

`7c509d2f8bbb9562d67e65b8ffaa9cd0a2cc9a70` сохранил статический registry/routes и дополнил settlement: и decision/respond, и chat/cancel для durable Auto pause теперь используют общий finish_auto_rejection (exact scope, unclaimed pause, ABORTED + terminal cancelled, recheck workflow/incarnation). Claimed/unsettled STOP/invalid durable identity остаются typed 409; новое доказанное Auto rejection может быть завершено без Agent после restart; Ask resume — нет, но exact ранее записанного Ask rejection receipt можно распознать. Ask rejection сохраняет conservative state_changing=true и verification unknown (предыдущие approved effects могли произойти); точный retry ранее записанного false receipt распознаётся, но не доказывает отсутствия эффектов. 81 целевой синтетический тест на новом main прошёл, без live provider/host.
