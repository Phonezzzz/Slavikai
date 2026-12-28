---
id: desktop-services-packages
title: "Linux services and Ubuntu package management"
summary: "Typed systemd and APT operations with structured status and verified state after mutations."
read_when: ["Read a service’s status or journal", "Check whether a package is installed", "Request service/package changes"]
related_tools: ["desktop_systemd", "desktop_package"]
dependencies: ["systemd/journalctl for services", "Ubuntu apt/dpkg", "Desktop policy", "OS privileges"]
related_docs: ["docs/agent/capabilities/desktop-system-processes.md", "docs/agent/capabilities/desktop-approvals.md"]
---

# Linux services and Ubuntu package management

Typed systemd and APT operations with structured status and verified state after mutations.

**Access:** Registered model tools only in an authorized Desktop-target run. Owner Desktop mode; runtime policy and approvals apply.

## Selection, approval and verification

Read first: `desktop_systemd {operation:"status",unit:"example.service",scope:"user"}` or logs with bounded limit. After explicit authorized change, tool runs fixed systemctl argv and queries resulting unit state. Enabled and active are distinct; inspect both.

Query `desktop_package {operation:"query",package:"example"}` or search package name. For authorized install/remove the handler runs fixed apt-get argv, queries installed state and compares to expected. Metadata refresh is separate. If the operation returned success but the readback mismatched, report failure and re-query; no system upgrades, no privilege escalation.

## Limits and failure handling
- System/user scope is explicit; unit/package names validated. No arbitrary service-manager command or system upgrade.
- Start/stop/restart/enable/disable ask; package install/remove/update_metadata ask and persistent allow is disallowed for the latter and service enable/disable.
- APT operations can fail for insufficient OS privileges, unavailable package or locks; do not elevate or substitute arbitrary shell.
- Metadata update verifies existence of list state, not independent freshness of every repository.

## Evidence at source revision 735bc579

Code:
- `tools/desktop_system_tools.py:DesktopSystemdTool`
- `tools/desktop_system_tools.py:_systemd_expected`
- `tools/desktop_system_tools.py:DesktopPackageTool`
- `tools/desktop_system_tools.py:_apt_metadata_state`
- `core/desktop_policy.py:desktop_actions_from_request`
- `core/approval_policy.py:_desktop_default`

Tests (source evidence, not live qualification):
- `tests/test_desktop_system_tools.py:test_systemd_state_change_uses_fixed_argv_and_verifies`
- `tests/test_desktop_system_tools.py:test_package_install_uses_typed_argv_and_verifies_installed_state`
- `tests/test_desktop_system_tools.py:test_real_package_query_and_unavailable_desktop_session_are_honest`
