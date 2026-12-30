---
id: tool-gateway
title: "Tool discovery, dispatch and policy"
summary: "Distinguish registration, publication and authorized execution; choose the correct run mode and target."
read_when: ["A tool is missing, denied, unavailable or unexpectedly blocked", "Choosing Ask, Plan, Act, Auto or Desktop before a task"]
related_tools: ["capability_lookup"]
dependencies: []
related_docs: ["docs/WORKFLOW.md", "docs/USABLE.md", "docs/SOURCE_OF_TRUTH.md", "docs/agent/capabilities/approvals.md", "docs/agent/capabilities/run-workflow.md", "docs/agent/capabilities/server-operations.md"]
---

# Tool discovery, dispatch and policy

Non-authoritative catalog; inspected source at `735bc579117fac7c52defbe2cf09e7da0e1535fa`. No live deployment or runtime test claimed.

## Route selection
Ask model calls permit only read-capability tools; Plan drafts/reviews and its model calls permit only read-capability tool execution. Separately confirmed server-internal Memory decisions are not model calls and use the explicit confirmed-decision exception (ToolRegistry._mode_policy_error). UI Speak also uses a separate explicit act-mode call; do not conclude Ask enables normal exec tools. Act and Auto execute against sandbox by default. Desktop is a separate execution target, not a way to bypass approval; choose only when physical desktop access is needed and allowed. An immutable RunSpec/RunPolicy snapshots mode, target, active plan/task, step guard and budget. A guarded Act/Auto step requires matching plan ID+hash and current step, allowed tool name, and exact tool arguments when the step declares them.

A registered descriptor has separate enabled, chat_exposed, model_exposed, confirmed_decision_only, target, capability, risk and health fields. The model-facing snapshot filters disabled, hidden, target-ineligible, policy-denied and unqualified tools. Probe UNKNOWN or exception hides, never enables. Hidden-reason detail comes from the same probe result, not a second speculative check. Model dispatch checks the names actually supplied to the model against the batch snapshot before calling the gateway. ToolRegistry.call enforces execution restrictions but does not independently check model_exposed or re-probe availability; it also serves trusted Python-internal callers. Backend admission remains separately required at execution; ToolGateway additionally binds approval, workspace context and STOP, and runs before/after evidence hooks. Known read/write/execute and operation enum classify effects; unknown names/operations are not proven read-only.

## Reference discovery during a task

If a new capability is needed in the middle of a task, use `capability_lookup {"query":"workspace_read"}` or natural-language need. It reads a page from the existing maintained capability catalog, not arbitrary paths. Continue with returned capability_id as query, next_offset (characters), expected_sha256; a stale source or changed document is refused rather than silently mixing versions. The reference does not grant skills, policies or access. Compare related names with the actual published tool list and live restrictions.

The model receives a bounded tool-result projection, while raw execution receipts remain separate. A truncated generic preview is incomplete evidence: use read-only retrieval or retained references, never blindly repeat a mutation.

## Permission and recovery
Do not prompt the model to invent an absent tool, call a hidden cleanup tool, weaken safe mode, or switch targets to evade denial. Distinguish tool_disabled_by_user, model_tool_not_exposed, sandbox_execution_unavailable/unverified and plan guard failures. Re-read current workflow status, verify enabled/target/health and if necessary request proper approval or replan; don't repeat an unchanged denied operation. A tool response with ok=false and execution_started=false is a refusal, not proof a command ran. For a changing operation require returned effects and applicable independent readback/postconditions.

Example: “Inspect the repository without changing it; if writes are required, tell me what permission and execution mode are needed.”

## Evidence
Code:
- `tools/capability_lookup_tool.py:CapabilityLookupTool`
- `llm/tool_result_projection.py:project_tool_result`
- `tools/tool_registry.py:ToolDescriptor`
- `tools/tool_registry.py:ToolRegistry.list_tool_specs_snapshot`
- `tools/tool_registry.py:ToolRegistry.call`
- `tools/tool_registry.py:ToolRegistry._plan_guard_error`
- `core/tool_gateway.py:ToolGateway`
- `core/run_contract.py:RunPolicy`
- `core/run_contract.py:build_run_spec`
- `core/agent_tools.py:AgentToolsMixin._build_tool_gateway`
- `core/tool_loop.py:_dispatch_model_tool_call`

Existing tests to consult (not executed here):
- `tests/test_tool_registry.py`
- `tests/test_tool_registry_listing.py`
- `tests/test_tool_gateway.py`
- `tests/test_tool_gateway_gate.py`
- `tests/test_run_contract.py`

## Limitations
- Model exposure is not a permission rule for trusted Python calls; use only the authorized consumer for each tool.
- Catalog registration does not prove availability on an actual run, installation, role or target.
- Legacy policy-less listing is sandbox catalog for plan drafting, not permission to execute all listed tools.
- Read-only operation classification for mixed tools does not imply publication in Ask/Plan: registry mode filter uses tool-level capability.
