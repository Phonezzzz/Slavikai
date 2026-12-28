---
id: desktop-system-processes
title: "Host system information, processes and shell"
summary: "Inspect host resources, manage processes with PID identity, or run a bounded real-host argv only when typed tools cannot do it."
read_when: ["Check owner host hardware/resources", "Launch or stop a known process", "Use a real Desktop command, not sandbox shell"]
related_tools: ["desktop_system_info", "desktop_process", "desktop_shell"]
dependencies: ["Desktop target", "psutil/host process APIs", "Desktop execution control", "Desktop policy"]
related_docs: ["docs/agent/capabilities/desktop-files.md", "docs/agent/capabilities/desktop-services-packages.md", "docs/agent/capabilities/desktop-approvals.md", "docs/agent/capabilities/workspace-terminal.md", "docs/agent/capabilities/host-bridge-runtime.md"]
---

# Host system information, processes and shell

Inspect host resources, manage processes with PID identity, or run a bounded real-host argv only when typed tools cannot do it.

**Access:** Registered model tools only in an authorized Desktop-target run. Owner Desktop mode; runtime policy and approvals apply.

## Selection and verification

Use `desktop_system_info {operation:"summary"}` or cpu, memory, disks, mounts, network, processes, session; query/offset/limit paginate. For a known process use list/find/inspect/status, then wait or explicit terminate/kill only with returned identity and approval. Launch accepts argv/cwd and returns tracked process identity; verify with status or desktop_verify.

Only if no typed lane fits, e.g. `desktop_shell {argv:["pwd"],cwd:"~/Documents",timeout_seconds:10}`. This is real host execution, bounded duration 1–120s; output/exit/cwd and STOP matter. It is not a general shell parser: no pipes, redirection or command substitution. Report nonzero, timeout, cancellation and truncation rather than treating an invocation as success.

## Limits and failure handling
- No shell indirection, privilege escalation, disk/boot actions. Unknown, network, mutation and project execution commands ask; typed system/process/package commands must use their own tools.
- Host permissions still limit execution; tool registration does not grant system privilege.
- Stop/kill requires expected_create_time identity; protected processes and PID reuse must not be bypassed.
- A launch with unverified outcome may be rolled back by internal cleanup; confirm actual PID and identity before reporting a process is running.

## Evidence at source revision 735bc579

Code:
- `tools/desktop_system_tools.py:DesktopSystemInfoTool`
- `tools/desktop_system_tools.py:DesktopProcessTool`
- `tools/desktop_tools.py:DesktopShellTool`
- `tools/desktop_tools.py:DesktopLaunchTool`
- `tools/desktop_tools.py:_communicate_bounded`
- `core/desktop_policy.py:classify_command`
- `core/desktop_runtime.py:DesktopExecutionControl`

Tests (source evidence, not live qualification):
- `tests/test_desktop_system_tools.py:test_real_system_information_is_structured_and_paginated`
- `tests/test_desktop_system_tools.py:test_real_process_launch_inspect_verify_and_terminate`
- `tests/test_desktop_tools.py:test_shell_reports_nonzero_timeout_and_cancellation`
- `tests/test_desktop_system_tools.py:test_generic_shell_refuses_typed_service_package_and_process_actions`
