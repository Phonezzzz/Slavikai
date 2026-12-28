---
id: desktop-approvals
title: "Desktop permissions and saved rules"
summary: "Manage scoped Desktop approval rules through Owner Settings; hard-deny, approval, effect verification and access are independent."
read_when: ["Desktop approval required or rejected", "View saved Desktop rules", "Recover invalid approval store"]
related_tools: ["desktop_browser", "desktop_shell"]
dependencies: ["Owner authentication", "Desktop target", "DesktopPolicyStore", "ToolGateway"]
related_docs: ["docs/agent/capabilities/desktop-browser.md", "docs/agent/capabilities/desktop-files.md", "docs/agent/capabilities/desktop-services-packages.md", "docs/agent/capabilities/desktop-system-processes.md", "docs/agent/capabilities/desktop-session-gui.md"]
---

# Desktop permissions and saved rules

Manage scoped Desktop approval rules through Owner Settings; hard-deny, approval, effect verification and access are independent.

**Access:** No standalone model approval-management tool; approval requests arise through runtime. Settings and approval flow are gated by owner role, not verified-owner identity: loopback local bypass carries owner role and passes this gate; the stricter verified-owner gate applies only to diagnostics/metrics/target-state.

## Practical use

Use Owner Settings Desktop approvals for list, create, update and delete. The API routes are GET/POST /ui/api/desktop/approvals, PATCH/DELETE /ui/api/desktop/approvals/{rule_id}, and POST /ui/api/desktop/approvals/reset-invalid. The owner settings projection is private/sanitized at refresh, not a permission promise.

Respond to an actual approval request with an exact grant appropriate to the action; once/session/persistent scope is policy-limited. Never retry by changing targets or broadening a rule just to evade denial. For editing scope, actual origin is derived from the browser, not the model's URL. If grant expires or origin changes, obtain a new authorized scope. A malformed store requires explicit recovery rather than permissive fallback.

After approval, execute only the scoped action; read back the real result. No model tool creates persistent Desktop rules.

## Limits and failure handling
- Owner-only routes; member cannot select Desktop mode. Settings view is projection of saved rules, not effective authority, ephemeral grants or proof of execution.
- Rules are scoped by tool/action/target/risk and possibly exact command or exact origin/run. Invalid store fails closed; explicit reset confirmation required; never edit on disk to evade the gate.
- Persistent allow unsupported for shell, browser, GUI, launch, clipboard, apt changes, enable/disable, notify/lock and command-scoped rules. Hard path denies and explicit denies take priority.
- Approval does not grant capabilities missing on host and does not establish postcondition success.

## Evidence at source revision 735bc579

Code:
- `server/http/handlers/desktop.py:handle_desktop_approval_rules_list`
- `server/http/handlers/desktop.py:_settings_read_view`
- `server/http/handlers/desktop.py:handle_desktop_approval_rule_create`
- `server/http/handlers/desktop.py:handle_desktop_approval_rule_update`
- `server/http/handlers/desktop.py:handle_desktop_approval_rule_delete`
- `server/http/handlers/desktop.py:handle_desktop_approval_rules_reset_invalid`
- `server/http/common/desktop_approval_read_view.py:project_saved_desktop_rule`
- `core/desktop_policy.py:DesktopApprovalScope`
- `core/approval_policy.py:decide_request`
- `server/http/handlers/workflow.py:255`

Tests (source evidence, not live qualification):
- `tests/ui_api/test_desktop_approval_read_view.py:test_owner_desktop_read_view_is_private_sanitized_and_never_rewrites_store`
- `tests/ui_api/test_desktop_mode.py:test_desktop_invalid_approval_store_has_explicit_owner_recovery`
- `tests/test_principal_isolation_gates.py:test_member_cannot_switch_to_desktop_mode`
- `tests/test_desktop_policy.py`
