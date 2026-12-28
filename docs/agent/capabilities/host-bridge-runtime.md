---
id: host-bridge-runtime
title: "Host Bridge, broker and actual adoption boundary"
summary: "Separate internal daemon/broker methods from model tools, actual diagnostics/STOP consumers and qualified execution."
read_when: ["Host or desktop execution is unavailable", "Determine whether Host Bridge operation is a model tool", "Diagnose unconfirmed host STOP or journal gap"]
related_tools: ["desktop_gui", "desktop_shell", "desktop_process", "workspace_run", "workspace_kill"]
dependencies: ["tool-gateway", "approvals", "run-stop-recovery", "authorized installation and qualified local socket"]
related_docs: ["docs/architecture/decisions/ADR-0013-owner-host-bridge-trust-model.md", "docs/agent/capabilities/server-operations.md", "docs/agent/capabilities/workspace-python-processes.md", "docs/agent/capabilities/desktop-session-gui.md", "docs/agent/capabilities/run-observability.md"]
---

# Host Bridge, broker and actual adoption boundary

The Host Bridge is a separate Owner-host process and Unix-socket protocol, not a model connector. The versioned `host_bridge/protocol.py:CAPABILITIES` lists 31 method names: bridge ping/version/capabilities, bounded filesystem, approved-profile process lifecycle, diagnostics, and observe/control Desktop operations. `host_bridge/broker.py:BrokerCapability` contains 11 narrower broker methods for the confined worker (including process spawn/stop, CUL stdio and GDBus); no browser API or agent tool provides arbitrary calls to them. Do not copy their wire schemas into prompts. The caller must be trusted by server-side policy; principal/run strings alone are attribution, not an auth proof.

## Select the right path

For workspace Python use the qualified managed process service and workspace tools. For a requested real Desktop use only the actually exposed `desktop_*` tools and authorized Desktop mode (see corresponding instruction). For an installation operator, `python -m host_bridge` boots configured roots/profiles and desktop service, validates socket location, default-on confinement and separate broker. The broker is a separate process without its own OS filesystem boundary: the split narrows the spawn surface, it does not isolate the broker from owner files. Confinement and broker have explicit env opt-outs (SLAVIK_HOST_BRIDGE_CONFINEMENT=disabled / SLAVIK_HOST_BRIDGE_BROKER=disabled); with an opt-out set, no confinement guarantee exists. `bridge.capabilities` filters process profile and desktop readiness; configured does not mean available. A real diagnostics query from verified Owner UI shows host state and process aggregates, not credentials or unrestricted control. Do not start/reconfigure a daemon merely to gain access.

Important adoption distinction at inspected SHA: `server/http/app.py:_build_bridge_client` is consumed by `RunStopCaller`, `DesktopHealthReader`, `HostProcessesReader`, and `HostDiagReader`. DesktopHealthReader actually queries `host.desktop.stop_state`, not a new probing health call; HostDiagReader separately calls host.diag.service_status/disk/host, and HostProcessesReader host.diag.process_list. Mutating bridge call responses go through `server/bridge_client.py:BridgeClient` and journal; a lost answer becomes unknown/audit gap. The registered Desktop file/shell/browser/gui handlers are separate implementations (`tools/desktop_tools.py`, `tools/desktop_browser_tool.py`, `tools/desktop_gui_tool.py`); do not infer every tool is routed via daemon protocol or strongly confined from the existence of bridge methods, and do not call the daemon to circumvent policy. Remaining Host Bridge consumer adoption must be verified before claims of a unified host boundary.

## Failure, recovery and verification

If `not_configured`, probe unknown, socket missing, confinement/lease or profile unavailable, refuse access-dependent work and use an actually admitted non-host alternative when it satisfies the request. For STOP keep the original run/principal, inspect per-target stop state and journal record; missing or uncertain state stays unconfirmed. Verify expected path/target, actual returned bytes/process/observed effect and current readiness; never use a successful ping, registration, or empty journal as effect proof. Protocol/desktop/broker tests use simulated or opt-in real components; no live host qualification in the catalog.

Example: “The command on the host appears stuck. Stop that run, not all processes.” Use the authenticated original Run STOP path, inspect target settlement and durable fence. If the bridge is not configured say exactly that; do not spawn a new shell or resend STOP as an unrelated run.

## Sources
- `host_bridge/protocol.py:CAPABILITIES`, `host_bridge/daemon.py:HostBridgeDaemon._dispatch`, `host_bridge/broker.py:BrokerCapability`, `host_bridge/broker_server.py:BrokerServer.dispatch`
- `host_bridge/__main__.py:main`, `server/http/app.py:_build_bridge_client`, `server/http/common/run_stop.py`, `server/http/common/desktop_health.py`, `server/http/common/host_diag.py`, `server/http/common/host_processes.py`, `server/bridge_client.py`
- `tools/desktop_tools.py:DesktopShellTool`, `tools/desktop_browser_tool.py:DesktopBrowserTool`, `tools/desktop_gui_tool.py:DesktopGuiTool`
- `tests/test_host_bridge_protocol.py`, `tests/test_host_bridge_fs.py`, `tests/test_host_bridge_process.py`, `tests/test_host_bridge_broker.py`, `tests/ui_api/test_host_processes_diagnostics.py` (source fixtures; not real host qualification).
