---
id: connected-executor
title: "Connected project executor"
summary: "Work only on the pinned connected computer; verify capabilities, recover receipts and never execute on the backend as fallback."
read_when: ["A project is pinned to a connected computer", "An executor is offline or an operation has an unknown outcome", "Need qualified project testing or Git observation"]
related_tools: ["workspace_list", "workspace_read", "workspace_search", "workspace_write", "workspace_patch", "workspace_terminal_run", "capability_lookup"]
dependencies: ["Verified principal and immutable project binding", "Authenticated device generation and qualified capability", "Admitted canonical Run and exact ToolGateway approval"]
related_docs: ["docs/architecture/connected-executor-s1.md", "docs/architecture/S1_DISPATCH_BUDGET_CONTRACT.md", "docs/agent/capabilities/workspace-files.md", "docs/agent/capabilities/workspace-terminal.md", "docs/agent/capabilities/run-stop-recovery.md"]
---

# Connected project executor

Reference, not authority. Applies to an explicitly configured S1 candidate. Production enrollment, general multi-machine transfer, watchdog after daemon loss, and full user qualification are not yet proved.

- A project card identifies its immutable machine/binding, state and exact live capabilities. Select the project at session creation (not a path or a machine switch in the chat). Reconnect must retain the binding; offline or unqualified means wait or ask for help. The server never substitutes its own filesystem or process execution.
- This first connected lane supports only the qualified Auto route. Use workspace search, bounded read pages and list pages before touching files. If tree projection omits a page, retry the same cursor with a lower limit or narrow the directory. Read Makefile as reference; do not modify the pinned acceptance criterion. Write/patch obey exact approval and file budgets. Dry-run is still a tool subject; it does not publish an edit.
- Qualified terminal commands are exact allowlisted operations in isolated no-publication stages, not arbitrary shell. An internal pinned Makefile verification runs only at the trusted Auto verification step, not as a model-callable tool. A zero exit or result text is not proof of user acceptance. Report actual receipts and remaining unknowns.
- On STOP, new admissions are fenced first and the device returns confirmed/unconfirmed evidence. Pending provider attempts or pending tools preclude settlement. Do not retry an uncertain operation. The authenticated recovery endpoint can query the exact prior receipt without model args and update evidence, never resend the command or restart a run automatically.
- A refusal, missing link or stale project is not a request to change computers, use legacy filesystem/terminal APIs, or install software without permission. Ask for the specific necessary access if it cannot be resolved from the published capabilities.

Example: Read and search a test project on its pinned machine; after a scoped edit run a permitted isolated test, inspect the actual receipt and exact verification, report the result. If the machine disconnects, preserve task and do not repeat an ambiguous effect.

Evidence: server/connected_executor.py, server/connected_session_dispatch.py, server/connected_run_stop.py, server/connected_run_recovery.py, server/http/handlers/connected.py, core/tool_gateway.py, core/task_run_storage.py, executor/files.py, executor/processes.py. Tests: tests/test_connected_executor.py, tests/test_connected_dispatch_adapter.py, tests/test_connected_provider_budget.py, tests/ui_api/test_connected_project_routes.py. Individual device and synthetic path tests are not the two required actual autonomous S1 tasks.
