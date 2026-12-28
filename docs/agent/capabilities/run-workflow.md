---
id: run-workflow
title: "Run workflow, planning and verification"
summary: "Inspect workflow state, draft/approve/edit/execute a structured plan, and distinguish verified completion from textual responses."
read_when: ["Starting an execution task or choosing a workflow mode", "A plan is approved, edited, blocked, cancelled or appears finished"]
related_tools: []
dependencies: ["tool-gateway", "approvals"]
related_docs: ["docs/WORKFLOW.md", "docs/USABLE.md", "docs/SOURCE_OF_TRUTH.md", "docs/agent/capabilities/tool-gateway.md", "docs/agent/capabilities/approvals.md", "docs/agent/capabilities/run-stop-recovery.md", "docs/agent/capabilities/run-observability.md", "docs/agent/capabilities/skills-runtime.md"]
---

# Run workflow, planning and verification

Non-authoritative catalog; inspected source at `735bc579117fac7c52defbe2cf09e7da0e1535fa`. No live deployment or runtime test claimed.

## Route selection
GET /ui/api/state or /ui/api/status gives authenticated session state: mode, plan/task, auto revision, pending decision, generation snapshot, STOP and transitions. Use POST /ui/api/mode only when permitted by the current mode transition and POST /ui/api/runtime/init for runtime readiness. Ask for explanation/read-only inspection; Plan for structured proposal. POST /ui/api/plan/draft compiles a plan, /approve confirms its identity, /edit changes the plan, /execute admits approved steps, /cancel requests cancellation. Re-read the current plan/task before execution or after editing; never assume previously approved content remains approved.

Plan validation and step guards bind plan/task identity and current allowed tool set. Per-step loops and continuations preserve execution state through approval pauses. Auto uses typed run budget/policy and outcomes rather than assuming unlimited retries. Verification is separate from narrative: applicable postconditions, verifier result, observed tool failures and uncertain effects feed canonical RunOutcome. A proven informational read may not require a repository verifier; if a mandatory verifier fails or is missing, do not claim verified completion. Auto pins a trusted criterion or repository obligation before the loop. A changed, missing or rejected pinned criterion/mandatory repository verifier is an explicit failure, and a Makefile planted mid-run does not become an authorized verifier. Empty output with no observable result fails; actual pinned verifier execution is staged and hash-rechecked. Unknown effects remain unverified.

## Failure and verification
If the plan is stale or no longer permitted, re-read state and draft/approve under the current identity. A failed or paused execution should retain its actual evidence instead of restarting in a different mode. Check actual files/tool data and applicable criteria, not the presence of a final message. Cancelled or UNVERIFIED output is not DONE. Use STOP and recovery surfaces for interruption and reconciliation, not plan continuation by guessing.

Example: “Draft a three-step plan to inspect and fix a reproducible defect. Do not start until I approve. After execution show actual checks and identify any unverified result.”

## Evidence
Code:
- `server/http/handlers/workflow.py:handle_ui_status`
- `server/http/handlers/workflow.py:handle_ui_mode`
- `server/http/handlers/workflow.py:handle_ui_runtime_init`
- `server/http/handlers/plan.py:handle_ui_plan_draft`
- `server/http/handlers/plan.py:handle_ui_plan_approve`
- `server/http/handlers/plan.py:handle_ui_plan_edit`
- `server/http/handlers/plan.py:handle_ui_plan_execute`
- `core/plan_compiler.py:compile_structured_plan_steps`
- `core/plan_execute.py:validate_approved_plan`
- `core/plan_execute.py:execute_approved_plan`
- `core/plan_execute.py:resume_approved_plan`
- `core/run_outcome.py:RunOutcome`
- `core/mwv/verifier_runtime.py`
- `core/auto_preset.py:AutoPresetRunner`
- `core/auto_preset.py:1922`
- `core/run_contract.py:RunBudget`

Existing tests to consult (not executed here):
- `tests/test_plan_compiler.py`
- `tests/test_plan_execute.py`
- `tests/test_plan_readonly_audit.py`
- `tests/test_plan_quota_lock.py`
- `tests/test_incarnation_plan_execute.py`
- `tests/test_incarnation_workflow.py`
- `tests/test_workflow_runtime.py`
- `tests/test_mode_transitions.py`
- `tests/test_run_outcome.py`
- `tests/test_ask_stateless.py`
- `tests/test_auto_native_continuation.py`

## Limitations
- An approved plan is not execution evidence. Legacy steps without inputs.tool_args are name-guarded rather than exact-argument guarded.
- Outcome full_done requires canonical disposition/verification; text alone is not sufficient. No live run or provider credential exercised.

## Актуализация после смены main

`7c509d2f8bbb9562d67e65b8ffaa9cd0a2cc9a70` сохранил статический registry/routes и дополнил settlement: и decision/respond, и chat/cancel для durable Auto pause теперь используют общий finish_auto_rejection (exact scope, unclaimed pause, ABORTED + terminal cancelled, recheck workflow/incarnation). Claimed/unsettled STOP/invalid durable identity остаются typed 409; новое доказанное Auto rejection может быть завершено без Agent после restart; Ask resume — нет, но exact ранее записанного Ask rejection receipt можно распознать. Ask rejection сохраняет conservative state_changing=true и verification unknown (предыдущие approved effects могли произойти); точный retry ранее записанного false receipt распознаётся, но не доказывает отсутствия эффектов. 81 целевой синтетический тест на новом main прошёл, без live provider/host.
