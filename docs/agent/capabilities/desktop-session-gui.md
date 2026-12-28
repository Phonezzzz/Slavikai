---
id: desktop-session-gui
title: "Desktop session, clipboard, opening and GUI"
summary: "Discover desktop capabilities and use the least invasive session or GUI operation; prefer typed tools and semantic browser over visual interaction."
read_when: ["Read or update clipboard with approval", "Open host application or URL", "Inspect or interact with native UI", "Lock or notify desktop session"]
related_tools: ["desktop_session", "desktop_clipboard", "desktop_open", "desktop_gui"]
dependencies: ["Desktop target", "AT-SPI where available", "Wayland/X11 clipboard and screenshot/input binaries", "DBus/loginctl/openers"]
related_docs: ["docs/agent/capabilities/desktop-browser.md", "docs/agent/capabilities/desktop-approvals.md", "docs/agent/capabilities/desktop-system-processes.md", "docs/agent/capabilities/host-bridge-runtime.md"]
---

# Desktop session, clipboard, opening and GUI

Discover desktop capabilities and use the least invasive session or GUI operation; prefer typed tools and semantic browser over visual interaction.

**Access:** Registered model tools only in an authorized Desktop-target run. Owner Desktop mode; runtime policy and approvals apply.

## Selection and verification

Call desktop_session capabilities or desktop_gui capabilities. Use desktop_clipboard with operation read/write/clear; writing and clearing perform readback. Input may contain private content; never read it without authorization.

Use desktop_open with target existing host file or HTTP(S) URL to open, not to read content. For a web page prefer semantic browser navigation. For native UI use windows, active_window, observe and then the exact observed accessible_path with focus/invoke/set_text. If no semantic route is available use screenshot/OCR and fresh coordinates; never guess. Re-observe after each action and supply expected_text when an observable state is known.

Lock via typed desktop_session lock and check LockedHint; notify title/body uses freedesktop notifications. Do not equate opening an app or submitting a notification with completion of the user's underlying task.

## Limits and failure handling
- Clipboard read is sensitive; read/write/clear ask and are not persistent allow. GUI observations (windows, active window, observe, screenshot) are sensitive; GUI input and desktop_gui capabilities mapped to UI-interaction risk ask; desktop_session capabilities is read-risk. Opening and session changes ask.
- Backend availability depends on current real desktop session; headless/unavailable errors are legitimate.
- Only fixed session notification and lock operations, not arbitrary DBus. Notification submission does not prove a human saw it.
- GUI expected_text is observation evidence, not proof of arbitrary external outcome. Visual fallback screenshots/OCR and coordinate interactions may be incomplete.

## Evidence at source revision 735bc579

Code:
- `tools/desktop_system_tools.py:DesktopClipboardTool`
- `tools/desktop_system_tools.py:detect_clipboard_backend`
- `tools/desktop_system_tools.py:DesktopSessionTool`
- `tools/desktop_tools.py:DesktopOpenTool`
- `tools/desktop_gui_tool.py:DesktopGuiTool`
- `tools/desktop_gui_tool.py:PyAtspiAdapter`
- `core/desktop_policy.py:desktop_actions_from_request`

Tests (source evidence, not live qualification):
- `tests/test_desktop_system_tools.py:test_clipboard_write_read_clear_are_verified`
- `tests/test_desktop_system_tools.py:test_real_package_query_and_unavailable_desktop_session_are_honest`
- `tests/test_desktop_gui_tool.py:test_headless_gui_capabilities_and_observation_fail_honestly`
- `tests/test_desktop_gui_tool.py:test_gui_action_does_not_claim_verification_without_expected_state`
