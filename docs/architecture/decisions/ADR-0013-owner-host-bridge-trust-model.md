# ADR-0013 — Owner Host Bridge trust model: AF_UNIX, non-root, bounded capabilities

- **Status:** accepted (E03-T01; owner decisions recorded 2026-11-23); amended E03-T10 (owner decision 2026-12-02 03:04, APPROVED FOR IMPLEMENTATION; claim `runtime.host_bridge.daemon` v7 → v8, status stays partial until T11)
- **Date:** 2026-11-23
- **Decision owner:** SlavikAI product/architecture owner
- **Affected domains:** host execution boundary, ToolGateway/DesktopPolicy,
  desktop tools, process execution, audit/effect log, systemd deployment

## Context and problem

Today SlavikAI reaches the owner's host **in-process**: the server runs as the
owner's UID and desktop tools execute directly in that process
(`tools/desktop_tools.py` — file search/read/write/transfer/delete, archive
extract, `DesktopShellTool`; `tools/desktop_system_tools.py` — system info and
launches). Path safety is enforced by `core/desktop_security.py`
(`DesktopPathSecurity`: normal/ask/deny classification, protected prefixes,
credential/secret-file denial, mount-topology checks), command safety by
`shared/command_safety.py` (`classify_command`: `privilege_escalation`,
`disk_boot`, `shell_indirection` denied; package/service/process management
must use typed capabilities), and subprocess environment by an allowlist
(`_desktop_subprocess_env`). Policy decisions (ask/deny/grants per
`subject_principal_id`) live in `core/desktop_policy.py` behind the single
execution gate `core/tool_gateway.py`. The sandbox lane is separate
(`shared/sandbox.py`, `tools/filesystem_tool.py`, container backend via
rootless podman in `core/container_computer_backend.py`).

There is **no IPC layer**: no `AF_UNIX`, no `SO_PEERCRED`, no socket code
anywhere in `core/`, `tools/`, `shared/`, `server/`. Consequences of the
in-process model:

- Any code execution inside the server process (model-driven tool bug,
  compromised dependency, prompt-injection-driven tool misuse) inherits the
  full authority of the owner's UID with only in-process checks between it
  and the host.
- Host effects are not attributable to a bounded, independently hardened
  component; the server cannot be sandboxed (systemd hardening, restricted
  filesystem view) without breaking desktop tools.
- There is no transport-level identity: nothing distinguishes "the SlavikAI
  server" from any other process of the same UID at the host boundary.

Epic E03 introduces an **Owner Host Bridge** (Desktop Commander): a separate
daemon the server talks to over a local socket, so host authority becomes a
bounded, auditable capability instead of ambient process authority. This ADR
fixes the trust model **before** any daemon code (E03-T02+), per the ticket
rule "Не начинать daemon до решения trust model".

## Decision

1. **Transport: AF_UNIX stream socket, no TCP.** The bridge listens only on a
   Unix socket in a private directory (mode `0700`, socket mode `0600`).
   World-writable or group-writable socket is impossible by construction
   (E03-T02 negative case). No network listener is opened by the daemon.
   Socket location: `$XDG_RUNTIME_DIR/slavikai/host-bridge.sock`
   (owner decision 2026-11-23). There is no persistent fallback in v1:
   if `XDG_RUNTIME_DIR` is unavailable the daemon does not start
   (fail-closed).

2. **Non-root v1.** The daemon runs as the owner's UID under a systemd
   **user** service. A root bridge is explicitly out of scope for v1; any
   future root variant requires a separate owner gate and a new ADR
   (ticket owner gate). The daemon never invokes `sudo`, `pkexec`, or setuid
   helpers.

### 2a. GNOME Shell extension `computer-use-linux@avifenesh.dev` v3 (E03-T10)

Window targeting and exact focus verification for `host.desktop.control` require the upstream GNOME Shell extension (D-Bus `dev.avifenesh.ComputerUseLinux.WindowControl`: `ListWindows`, `ActivateWindow`, `MoveWindow`, `ResizeWindow`, `ShowIndicator`, `HideIndicator`, `GetIndicatorState`, `GetMonitorLayout`). The extension is code running in the compositor process (same UID as the daemon, outside the bridge). Installation is an owner action (`computer-use-linux setup-window-targeting` + logout/login); the daemon never installs or enables it. Daemon install must set `org.gnome.shell disable-user-extensions=false` (Ubuntu default `true` silently blocks the extension even when enabled; rollback is the same command with `true`). The daemon verifies before the first control call of a run: extension present + enabled + D-Bus owner present + `doctor` with no blockers; any failure makes `desktop.control` unavailable (fail-closed). **In addition, before EVERY control call the daemon re-checks: the on-screen indicator is active (`GetIndicatorState`) and the target window still belongs to an allowlisted application and still matches the call's `snapshot_id`/`screenshot_id`.** Any failure is a typed error before any input is sent. The extension's D-Bus methods are callable by any process of the same UID (upstream ships no D-Bus policy file) — accepted residual, attacker class 5 (§8): the methods expose only window list/activate/move/resize/indicator, no window content and no input.

**ADR-A14 (rev.3, owner decision 2026-12-02 02:42):** the MANDATORY per-call indicator is the GNOME Shell extension pill (`GetIndicatorState` via the extension): before EVERY control call the daemon verifies the pill is active, and the pill names the agent (MCP client name) and the operation, visible in the top bar next to the clock for the whole call. The pill was present and correct in every run of the consent experiment series. The indicator software cursor (lavender, RGB(155,140,255), drawn ~350 ms before dispatch at the exact click target, invisible to screenshots) is BEST-EFFORT only: it is a useful pre-dispatch visibility property when the indicator binary happens to be running, but it is NOT part of the safety guarantee — it can idle-exit and nothing respawns it automatically, and a control call must never depend on its presence. If the extension pill is not active, `desktop.control` is unavailable (fail-closed); the software cursor's absence alone is not a failure.

3. **Transport principal: SO_PEERCRED.** On every connection the daemon reads
   peer credentials (`SO_PEERCRED`) and accepts only the expected UID (the
   owner's UID, equal to the daemon's own UID). Any other local user gets a
   deterministic refusal before any protocol bytes are processed. This is
   the only authentication the bridge performs; it authenticates *a local
   process of the owner*, not a human user.

4. **Application principal stays in SlavikAI.** Requests carry the SlavikAI
   principal (`principal_id` from the verified Cloudflare Access identity,
   `server/http/common/auth.py`) and a run ID for attribution and audit
   (E03-T08), but the bridge does **not** authorize users. Whether a run may
   use the `owner_host` target at all — owner vs member vs automation lane —
   is decided by ToolGateway/DesktopPolicy before the request is sent.
   **v1: only owner-role runs may target `owner_host`**; member and
   automation (`/v1` bearer) lanes are excluded (owner decision
   2026-11-23).

   Run authorization is **not** taken from request JSON: `principal_id`
   and run ID in a request are attribution/audit data only, never
   authorization input. The right of a connection to act for a specific
   owner-run must be confirmed by the trusted runtime independently of
   those fields (owner decision 2026-11-23). The mechanism (for example
   binding the peer process to the supervised SlavikAI server, or
   short-lived per-run tokens issued over the authenticated connection)
   is a T02/T03 design point inside this constraint; a request that
   merely *claims* an owner principal or run ID gains nothing.

5. **The bridge is an execution backend, not a policy engine.** It plugs in
   as `execution_target="owner_host"` next to the existing `desktop` and
   sandbox/container targets (`core/desktop_policy.py`,
   `core/computer_backend.py`). ToolGateway remains the single policy gate;
   DesktopPolicyRuntime rules (ask/deny/scoped grants, deny/ask over grants —
   E02-T09 semantics) apply unchanged. Bridge-side checks are **hard safety
   bounds**, not policy: allowed roots, forbidden operations, frame limits,
   timeouts. The bridge never asks the user anything; a request is either
   inside the bounds and executes, or is rejected deterministically with a
   typed error. No second policy engine is created (consistent with E02
   decisions).

6. **Capabilities are enumerated, versioned, and mapped to tickets.** The
   daemon exposes only the capabilities below; unknown capability or unknown
   protocol version is a deterministic rejection (E03-T03). Unknown request
   fields never become command arguments.

   | Capability | Ticket | Notes |
   | --- | --- | --- |
   | `bridge.ping`, `bridge.version`, `bridge.capabilities` | T02 | lifecycle/auth proof, no dangerous operations |
   | (protocol validation: versioned schema, frame limit, request ID, timeout) | T03 | applies to every request |
   | `host.fs.stat/list/read/write/patch/move/delete/search` | T04 | only inside allowed roots; reuses `DesktopPathSecurity` internals |
   | `host.process.run/poll/kill` | T05 | approved command profiles only (see Decision §10a); no network for spawned processes in v1; stable process ID; stdout/stderr/exit/timing |
   | run-scoped STOP (kill only processes of the same run) | T06 | process refs bound to run ID |
   | `host.diag.service_status/process_list/disk/host` (read-only) | T07 | `service.restart` does not exist in the registry |
   | structured effect records returned per request | T08 | SlavikAI persists request metadata + effect + observation |
   | `desktop.click` / `desktop.type` / `desktop.action` / `desktop.window` / `desktop.key` effect kinds (metadata-only) + read-audit of observations | T10 | Effect records: capability, target (app_id/window_id/selector, snapshot_id, screenshot_id for coordinate clicks, scale, coordinates), asserted route, verified/failed — never tree text, screenshots, or typed text (same boundary as T08 condition 6). Read-audit: principal + run + time + app/window viewed, metadata-only — never element names or window titles (they may contain sensitive content), never tree text or screenshots. |
   | systemd hardening profile | T09 | `NoNewPrivileges`, restricted FS view, `PrivateDevices`, address-family limits, explicit writable paths; verified by `systemd-analyze security` + runtime tests |
   | `host.desktop.observe` / `host.desktop.control` (split) | T10 | Implemented via the `DesktopBackend` contract (E03-T10 schema proposal §4.1, rev.2 — hybrid: semantic AT-SPI + visual screenshot-bound coordinate clicks through the existing CUL backend; AT-SPI is not a mandatory condition). Backend #1 is `cul-gnome`: computer-use-linux v0.7.62 (pinned, SHA256-pinned) as a daemon-side subprocess, stdio MCP, portal-first, route enforced pre-dispatch by environment pins (§ADR-A12). `observe` may be granted without `control` (ticket acceptance). `control` requires the owner gate (this amendment) + the GNOME Shell extension (§ADR-A5) + the app allowlist (§ADR-A4) + a live on-screen indicator checked before every control call (§ADR-A5). No unbounded coordinate input, no text input without a tree, no `/dev/uinput` input, no standalone MCP server (variant A rejected), no VNC. |

7. **Assets** (what the bridge must protect):

   - Owner files inside allowed roots — integrity and confidentiality.
   - Credential material on the host: SSH/GPG keys, browser session stores
     (the owner's real browser profiles and the SlavikAI persistent browser
     profiles under `~/.local/state/slavikai/`), ChatGPT plan grants,
     `.env` files, API keys. These stay **outside** bridge reach even though
     the daemon shares the owner's UID — enforced by root bounds and
     secret-file denial, not by UID separation.
   - Host integrity: no persistence mechanisms (systemd units, cron,
     autostart entries, shell rc files) may be created or modified through
     the bridge.
   - Availability: bounded frames, timeouts, output caps, and per-run
     process ownership prevent runaway processes and disk exhaustion.
   - Audit trail integrity: every effect is attributable to principal + run
     (E03-T08); stdout secrets are redacted, raw environment is never logged.
   - On-screen content: text exposed by the AT-SPI accessibility tree of the owner's session (documents, chats, mail, browser tabs). Reading it is `host.desktop.observe` (`sensitive_read`); password fields expose only a masked representation and are never readable back, but field names, the presence of a password, and the fact of input are visible. Typing into password fields is forbidden in v1 (login uses the E02-T04 manual-handoff pattern instead). In visual mode without a tree, text input is forbidden entirely (schema §4.10); only screenshot-bound clicks are allowed, inside the target window's bounds from a fresh screenshot.

8. **Attacker classes** (who the bounds must hold against):

   1. **Other local users** on the host (including sandboxed apps under a
      different UID) — stopped by socket permissions + `SO_PEERCRED`.
   2. **The model as confused deputy** — prompt injection via web content,
      files, or tool results steering the agent into hostile tool calls.
      Stopped by ToolGateway/DesktopPolicy (ask/deny) **and** by bridge hard
      bounds (roots, forbidden operations) even if policy is bypassed.
   3. **Malicious web content** driving the E02 browser agent and pivoting
      from browser capabilities to host capabilities — same bounds as (2);
      browser and host capabilities remain separate grants.
   4. **Compromised bridge client** (the SlavikAI server process itself) —
      the daemon still enforces roots/forbidden operations/frame limits, so
      server compromise does not silently become arbitrary host compromise.
   5. **Malware running as the owner's UID** — `SO_PEERCRED` cannot
      distinguish it from the real client. Mitigated only partially (private
      socket directory, capability scoping, audit); residual risk is
      accepted and documented: same-UID malware already owns the owner's
      files without the bridge.
   6. **Supply-chain payloads** — a malicious binary/script placed inside an
      allowed root and then executed via `host.process.run`. Mitigation is
      an owner decision (exec restrictions — see Open questions).

9. **Allowed roots (owner decision 2026-11-23).** The daemon resolves
   every path against this list after canonicalization; `../`, absolute
   escape, symlink escape, and destination escape are rejected (E03-T04
   negatives).

   - **Default and only built-in root:** `~/.local/share/slavikai/host-workspace`
     — read/write (also the E2E test root for E03-T11).
   - The owner may explicitly allow **specific subdirectories** under
     `~/Project`, `~/Documents`, and `~/Downloads`, each with its own
     access mode (read-only or read/write). The parent directories
     themselves are never roots.
   - **Write-excluded even inside an allowed root:** SlavikAI checkouts,
     the bridge's own launch files (systemd unit, daemon config), the
     policy store, and runtime state. A root grant never makes the
     agent's own code, policy, or state writable through the bridge.
   - Secret-file denial applies **on top of** the allowlist (§10): an
     allowed root does not make credential material readable.
   - Explicitly **never** roots: `~/.ssh`, `~/.gnupg`, `~/.config` (real
     browser profiles), `~/.local/state/slavikai` (browser profiles, leases,
     ChatGPT grants — already private runtime paths per E02-T07), `/etc`,
     `/usr`, `/root`, the home directory as a whole, and any ancestor of the
     daemon's own config/policy store. Note: `DesktopPathSecurity`
     classifies `/etc` as `ask`; the bridge bound is stricter — `/etc`
     is a hard daemon-side deny, recorded explicitly so the in-process
     classification cannot leak into bridge behavior.

### 9a. Desktop scope: app allowlist (owner decision 2026-12-02, E03-T10)

Desktop control is scoped by an app allowlist in daemon config (owner-managed), deny-all by default. The owner adds applications explicitly by `app_id` (e.g. `org.gnome.TextEditor`); wildcards are forbidden (same rule as E02-T09 origin grants: exact identifier only). The model never declares the allowlist. Every control call checks, daemon-side, that the target window belongs to an allowlisted application. System dialogs (sudo/pkexec/polkit) are never allowlistable. v1 allowlist: GNOME Text Editor (acceptance application) + VS Code (Electron hybrid-verification target; enters the production allowlist only by a separate explicit owner decision after verification — its use in the experiment is not a production grant). `host.desktop.observe` is not allowlist-gated per application in v1 (it is `sensitive_read`, gated by the capability itself + read-audit); if observation of a specific application must be excluded, that is a separate owner decision.

10. **Forbidden operations (owner decision 2026-11-23).** Enforced
    daemon-side regardless of client requests:

    - Privilege escalation: `sudo`, `pkexec`, setuid/setgid binaries,
      capability manipulation.
    - Shell interpretation: no `/bin/sh -c`, no shell strings; process API
      is argv-only (E03-T05). Environment is an allowlist (starting point:
      the existing `_desktop_subprocess_env` set), never full inheritance.
    - Writes outside allowed roots; mount/bind operations; device access. `/dev/uinput` specifically: no input may ever be delivered through it from the daemon (route disabled by `CU_DISABLE_ABS_POINTER=1` + `COMPUTER_USE_LINUX_FORCE_PORTAL_POINTER=1`, asserted in daemon code, verified by a host strace test under the production T09 profile: zero `UI_*` ioctls, zero input events). The CUL binary probe-opens the device once per server process at `doctor` time even with the route disabled; that probe-open is a documented residual (owner decision Q-UINPUT (i), 2026-12-02). Its source is proven, not assumed: the diagnostics writability check (`doctor_report()` → `input_report()` → `read_write_path_check`, CUL v0.7.62 `diagnostics.rs:294/992/1000`, `open(O_RDWR)` + immediate close — re-verified 2026-12-02 from `/tmp/cul-strace-*.log`: one open per process, fd closed and reused 53 µs later, zero `UI_*` ioctls in all logs). The device builder (`AbsPointer::create`, `abs_pointer.rs:166`) is never reached with the flag set (`ensure_abs_pointer` returns early, `server.rs:1600`); the virtual pen (`virtual_pen.rs`) is not used by any v1 operation. The probe-open is NOT hidden by the merged T09 unit file: `DevicePolicy`/`DeviceAllow` lines in `deploy/slavikai-host-bridge.service.example` are commented out (directors' Q4 — the device filter does not bind for user services on this host), and `PrivateDevices=true` breaks daemon start (T09 F10). No OS-level device isolation is claimed for T10. No other device access is introduced by T10.
    - Package management and service control (`systemctl
      start/stop/restart`, `apt`, …) — diagnostics are read-only (T07).
    - Reading credential material: secret-file denial reuses
      `DesktopPathSecurity` classification (credential/secret/private-key
      files denied even inside allowed roots — e.g. `.env`, `*.pem`,
      `id_rsa*`).
    - Killing processes not started by the same run (T06); signalling the
      daemon itself or the SlavikAI server.
    - GUI control (`host.desktop.control`) — allowed ONLY through the `DesktopBackend` contract (E03-T10): daemon-side CUL subprocess, ToolGateway authorization, app allowlist, effect journal, STOP, pre-dispatch route pins (§ADR-A12). Forbidden in all other forms: coordinate input without a bound screenshot (`screenshot_id` + in-window bounds + freshness — schema §4.10), text input without an accessibility tree, direct MCP access by the model (variant A), input to password fields, input to privilege-elevation prompts (sudo/pkexec/polkit), `press_key` outside the key allowlist (v1 allowlist: Enter, Tab, Escape, Backspace, Delete, arrows, Home, End, PageUp, PageDown; no Super/Alt/Ctrl chords, no F-keys — owner agreement 2026-12-02 01:30 (Q-KEYS-LIST — yes, as proposed)), `drag`/`scroll`/`move_window`/`resize_window`/`run_batch` in v1. Observation (`host.desktop.observe`, AT-SPI tree + portal screenshot) is allowed under its own capability, independently of `control`. Residual: a modal dialog appearing between the per-call focus check and a coordinate click dispatch cannot be excluded mechanically at this layer (schema §4.10, Q-VISUAL-RESIDUAL); the fail-closed alternative is to leave visual mode unavailable until a separate owner decision.
    - Network listeners opened by the daemon; **spawned processes have
      no network access in v1** (see §10a).
    - Persistence: writing systemd units, cron entries, autostart files, or
      shell rc files (outside allowed roots by construction; named here so
      a future root change cannot silently enable it).

10a. **Exec model (owner decision 2026-11-23).** `host.process.run`
    executes only **approved command profiles**. Each profile fixes: the
    absolute binary path, the allowed argument patterns, the working
    directory (inside allowed roots), and a minimal environment. An
    `argv[0]` allowlist alone is explicitly insufficient. Spawned
    processes run **without network** in v1 and under OS-level
    file-access restrictions; if the execution environment cannot
    enforce those restrictions, `host.process.run` is unavailable
    (fail-closed — the capability is not offered degraded). Runtime cap
    is 120 s. stdout/stderr are bounded **during collection** (streaming
    cap), not truncated after the fact. On STOP or timeout the daemon
    terminates the **entire process tree** of the run.

The CUL backend subprocess is NOT a `host.process.run` profile process. It is a child of the daemon itself: spawned fresh for each run that uses desktop calls (at run start, or lazily at the first desktop call of the run, after `doctor`), speaking MCP over stdio with a clean environment (no `COMPUTER_USE_LINUX_ENABLE_SHELL`, no `ENABLE_REPL`, no `COMPUTER_USE_LINUX_PERSIST_REMOTE_DESKTOP`, `CU_DISABLE_ABS_POINTER=1`, `COMPUTER_USE_LINUX_FORCE_PORTAL_KEYBOARD=1`, `COMPUTER_USE_LINUX_FORCE_PORTAL_POINTER=1`, `XDG_SESSION_TYPE=wayland` asserted, `COMPUTER_USE_LINUX_SCREENSHOT_BACKEND=portal`), never with `--listen` (no socket, no HTTP), never with `COMPUTER_USE_LINUX_FORCE_XDOTOOL_KEYBOARD` / `FORCE_YDOTOOL_KEYBOARD` / `FORCE_YDOTOOL_POINTER` set. The daemon asserts these invariants at spawn and refuses to start CUL if any is violated (fail-closed). The daemon owns the subprocess lifecycle and kills its whole tree on STOP or timeout (same discipline as run-scoped STOP, §6/T06). An already-sent but not-yet-delivered input event cannot be retracted by killing the subprocess: STOP guarantees that nothing further is sent, never that sent input is undone; a STOP-interrupted call is reported as `cancelled` (+ `unverified` if its effect was not confirmed by re-observation). Each run uses a fresh CUL process (no portal-session cache leaking across runs — the portal session is cached per server process upstream). The subprocess never accepts connections and never acts except on daemon requests; it is a backend, not a principal (§3: it is not separately authenticated, because it never receives requests except from the daemon     over its own stdio).

### 10b. Consent model for remote-desktop prompts (owner decision 2026-12-02, E03-T10)

The portal prompt is NOT the mechanism the trust model relies on; it is one of five independent layers, and the claim is about the behavior of the pinned backend in the verified environment, not about the portal in general:

1. **Pre-dispatch route assertion** — the dispatch can only go through the portal route: `XDG_SESSION_TYPE=wayland` + `COMPUTER_USE_LINUX_FORCE_PORTAL_*` (1) + `CU_DISABLE_ABS_POINTER=1` (§ADR-A12). Without a portal route, `desktop.control` is unavailable.
2. **Environment guarantee** — the daemon runs as a systemd **user service** (its own unit with the T09 profile); it is in this context that the portal prompts deterministically (11/11 control prompts in the experiment series — the desktop-service context was the ONLY one that prompted consistently).
3. **No silent fallback** — CUL's portal-branch error produces a typed error, never a fallthrough to xdotool (proven by source inspection: the portal branch returns an error on Cancel; the xdotool fallback lives in a separate code path reached only when `XDG_SESSION_TYPE` is NOT `wayland`).
4. **ToolGateway pre-authorization + post-grant exact-focus verification** — every `desktop.*` action requires a granted capability with its scope. The focus/window/geometry checks are fresh immediately before the CALL. AFTER the portal grant, pinned CUL v0.7.62 itself re-verifies the target window's identity before dispatch (`focus_target_for_input`, `server.rs:8229`): it re-activates the target window and verifies the focused `window_id` matches the requested one — or nothing is sent (fail-closed). This verification DEPENDS on the GNOME extension (activation goes through the extension's `ActivateWindow`; without the extension the check degrades to passive verification) and gives NO guarantee that the window's geometry or content is unchanged: the click point is computed pre-grant and is NOT re-checked against the target window's bounds after the grant (only against monitor bounds). A window that moved/resized, or content that shifted, during the consent wait is the remaining residual — gate #2 stays PARTIAL / OPEN on the geometry half. Post-action re-observation (`unverified + window_changed`) is an additional defensive layer that detects a window change after the action; it is NOT enforcement and cannot undo an already-executed action.
5. **Audit** — the prompt decision is recorded in the effect record as an `unverified` control outcome: an unanswered prompt is `cancelled`, a denied prompt is `denied` (typed error) with STOP of the run.

**Experiment evidence (2026-12-02, 00:52–02:39, owner live at the screen; protocol: screenshot the dialog first, then IMMEDIATELY Cancel; the owner never presses a dialog without being told in advance what to press):**

| Run | Setup | Dialog? | Owner action | Result |
| --- | --- | --- | --- | --- |
| S1 | screenshot ×2 (GUI session) | NO | — | screenshot returned, no prompt |
| R1/R1b/R1c | `type_text` from GUI session ×3 | YES each time (before delivery, but delivery did NOT wait for it) | Cancel ×3 (typed error) / Cancel ×2 (ok=true, input delivered anyway) | GUI context: prompt appears BUT the xdotool delivery ignores it — ok=true while the dialog is open; NO delivery was ever observed within 90 s of pressing Cancel. Conclusion: **fail-OPEN in GUI context.** |
| R2 | `type_text` from temporary systemd service (T09 profile) | YES (before delivery) | Cancel → typed error `RemoteDesktop Start denied or cancelled` | Nothing was sent. Conclusion: **fail-closed in service context.** |
| S2 | screenshot from service | NO | — | screenshot returned, no prompt |
| C1 | screenshot from GUI after suspend/resume | NO | — | no prompt |
| E1 | `type_text` from service | YES | Cancel | typed error, nothing sent |
| E2 | `type_text` from service | YES | Cancel | typed error, nothing sent |
| K1 | `press_key` from service | YES | Cancel | typed error, nothing sent |
| D1 | pointer `type_text` from service | YES (with screen picker) | Share + toggle OFF | **Share + OFF is impossible at the UI level** (Share button disabled until the toggle is ON) |
| D2 | pointer `type_text` from service | YES (with screen picker) | Share + toggle ON | **DELIVERED — first service input delivered.** Caret moved 6→13 in Text Editor. |
| D3 | pointer `click_at` from service | YES (with screen picker) | Share + toggle OFF | View-only: the click was NOT sent (the service could see the screen but not inject input). |
| D4 | pointer `click_at` from service | YES (with screen picker) | Share + toggle ON | **DELIVERED — first service click.** Caret moved 10→4 at (931,515); the click was verified in the tree (caret_offset 10→4) and the screenshot — coordinates are screen pixels (D4 point (465,257)→(930,514) at scale 2.0). |
| R3a/b/c | repeat after suspend/resume (same session; the "relogin" was an accidental suspend, not logout/login) | YES for type (R3b) / NO for screenshot (R3a) | Cancel | same as R2: typed error, nothing sent |
| S3a/b/c | strict R3: real logout/login (gnome-shell pid 538773) | NO for screenshot (S3a) / YES for type (S3b) and press_key (S3c) | Cancel / Escape-Cancel (S3c, 4.6 s — fastest Cancel of the series) | typed error, nothing sent — **identical in a fresh session** |

**Deny/Cancel behavior (the 02:42 decision):** the portal dialog has Cancel/Share + a toggle "Allow Remote Interaction" (OFF by default). Cancel is not cached and the grant is not saved (the store never changed in any check — 6 flatpak/db hashes = baseline 00:52:34); every fresh portal session prompts again (11/11 service control prompts, 0/5 screenshots). A denied prompt is a typed error and stops the run (fail-closed in the service context); in the GUI context the prompt does NOT stop xdotool (fail-OPEN — the GUI context is never used for control, §ADR-A12).

**DIALOG IN THE GAP (residual, §4.10):** a modal dialog appearing between the per-call focus check and the coordinate-click dispatch cannot be excluded mechanically at this layer. The focus re-check (before every control call, §2a) reduces the window to the prompt's own lifetime; it does not eliminate it. If the owner does not accept this residual, visual mode stays unavailable until a separate owner decision (Q-VISUAL-RESIDUAL — YES as proposed, 2026-12-02 01:30, with the residual explicitly accepted for v1).

**Consent is OBSERVED BEHAVIOR of the pinned backend (CUL v0.7.62) in the verified environment (Ubuntu 26.04.1 LTS, GNOME/Wayland, host ki), NOT a universal portal guarantee** (owner decision 2026-12-02 02:42). The portal prompt is not a general guarantee: the GUI context proves a prompt can appear without stopping delivery. Any future CUL upgrade, portal change, or environment change re-opens this section.

**ADR-A13 (§4.10 п.5 wording, rev.3):** an EXPECTED portal dialog (the run's own control call is waiting for the owner's decision) is not an error: the run waits, and on Deny the call is reported `denied` (typed error) with STOP of the run. An UNEXPECTED dialog (any dialog that is not the portal prompt for the run's own current call, including a password/elevation prompt, or a portal prompt for a call the run did not make) is a STOP condition: the call is `unverified` + `window_changed`, the run stops, and no input is sent. The hard-deny path for password/elevation dialogs was NOT exercised in the experiment (no elevation dialog was ever shown without the owner); it is covered by test A19 in the implementation PR and is not claimed as proven by the experiment.

### 10c. Pre-dispatch route enforcement (owner decision 2026-12-02, E03-T10)

The trust model for `host.desktop.control` is enforced in three layers; the daemon asserts all three before any input is sent:

1. **Pre-dispatch environment pins (daemon-side, asserted at spawn).** The CUL subprocess environment is constructed by the daemon (`desktop_subprocess_env()`): `XDG_SESSION_TYPE=wayland` (asserted — if the daemon's own session is not Wayland, `desktop.control` is unavailable), `COMPUTER_USE_LINUX_FORCE_PORTAL_KEYBOARD=1`, `COMPUTER_USE_LINUX_FORCE_PORTAL_POINTER=1`, `CU_DISABLE_ABS_POINTER=1`, `COMPUTER_USE_LINUX_SCREENSHOT_BACKEND=portal`. Forbidden variables (asserted absent): `COMPUTER_USE_LINUX_FORCE_XDOTOOL_KEYBOARD`, `FORCE_YDOTOOL_KEYBOARD`, `FORCE_YDOTOOL_POINTER`, `COMPUTER_USE_LINUX_PERSIST_REMOTE_DESKTOP`, `COMPUTER_USE_LINUX_ENABLE_SHELL`, `COMPUTER_USE_LINUX_ENABLE_REPL`. The spawn is refused if any pin is missing or any forbidden variable is present (fail-closed). The pins are necessary, not sufficient: they pin the *backend's* route choice, they do not prove the *window's* route.
2. **Window route check (daemon-side, per call, before dispatch).** The daemon reads the target window's `client_type` (`wayland` / `x11` / `unknown`) from the extension's `ListWindows` (or the CUL `list_windows` output, whichever the backend returns) and requires `client_type == "wayland"` for every portal-routed operation (`click_at`, `type_text_focused`, `press_key`). An X11/XWayland window or an unknown client type is refused pre-dispatch (typed error `route_not_guaranteed`), never attempted. Semantic AT-SPI operations (`click`, `set_value`) are allowed on X11 windows: they do not go through the pointer route at all (they act on the accessibility tree), so the portal-route guarantee does not apply to them — but they still require the per-call indicator + scope checks (§2a) and the app allowlist (§9a).
3. **Post-dispatch route assertion (daemon-side, from the result message).** The route is a property of the *message text* returned by CUL, not a structured field: `ActionOutput` has no route field (CUL v0.7.62 `server.rs:6622`), and `PointerRoute` is internal-only (`server.rs:353`, never serialized). The daemon parses the message against the pinned v0.7.62 strings (`_route_from_message()`): `portal` (keyboard/pointer via portal), `xdotool`, `ydotool`, `uinput`, `atspi` (AT-SPI fallback inside the portal branch on GNOME keymap-validation failure — pre-dispatch, element-scoped; accepted as `route=atspi`), `none`. A control result whose message does not assert an allowed route for its operation is rejected as `route_unverified` (the effect is recorded as `unverified`, the run stops). The route assertion is checked after every control call; a route change between calls is caught at the next call's pre-dispatch check.

**Why three layers (and why env pins alone are insufficient):** the pins control the backend's route *choice*, but the window's windowing system decides which route can actually deliver input: an X11 window under a Wayland session receives pointer input via XWayland/xdotool even with the portal pins set (E1 corollary — the X11-Electron window case). Only the per-window `client_type` check (layer 2) closes that gap, and only the message assertion (layer 3) catches a backend that silently took a different route. The three layers are independent: any one failing stops the call.

**Gate 2 (PARTIAL — flagged explicitly, not silently weakened):** the literal two-phase check (portal grant → daemon re-check of focus/window/geometry → dispatch) is impossible over MCP: no CUL tool starts or inspects a portal session without sending input (verified 2026-12-02 by source inspection + the experiment series — the portal session is created inside the input call itself). What the daemon does instead: (a) a fresh pre-dispatch check immediately before the call (focus, window, geometry, indicator, scope — §2a), (b) CUL's in-call exact-focus verification, asserted from the result message, (c) post-action re-observation (fresh tree/screenshot) that reports `unverified` and stops the run if the window changed. The grant can take 4–87 s; the window may change during that wait, and the daemon cannot re-check inside the wait. This gap is disclosed to the owner (gate 2, 2026-12-02 03:04) and is accepted as a partial implementation pending a backend that exposes session inspection.

11. **Delete semantics (owner decision 2026-11-23).** `host.fs.delete`
    moves to trash only (existing `DesktopFileDeleteTool` already has a
    `trash_root`); hard delete is not exposed in v1.

12. **Adoption rule (delete-vs-wrap).** The bridge FS API reuses
    `DesktopPathSecurity` internals (E03-T04 note). Once `owner_host` is
    adopted, the direct in-process desktop filesystem/shell tools are
    **removed**, not kept as a parallel path — one host boundary, one
    implementation (project anti-duplicate-path rule). The sandbox lane
    (`shared/sandbox.py`, container backend) is unaffected: it remains the
    target for untrusted-code execution, the bridge is the target for
    owner-host work.

The same rule covers desktop GUI control: once the bridge `host.desktop.*` capabilities pass parity tests against `tools/desktop_gui_tool.py` (`DesktopGuiTool`), the in-process tool and its `desktop_gui` registration are removed. Parity is a separate step after the T10 merge (schema proposal §10, step 10); without parity, the old tool is not removed. The sandbox lane is unaffected by this paragraph. The parallel path is real and working, not hypothetical: `DesktopGuiTool` (579 lines) has a visual path — `_visual_observation` (screenshot+OCR), `_visual_click`, `_visual_type` — sending coordinate input via `x11-xdotool` / `wayland-ydotool`, bypassing the portal entirely (registered `core/agent.py:597,653-654`, `tools/tool_descriptors.py:607`, classified `core/desktop_policy.py:777-787`). From the moment `host.desktop.*` is live for `owner_host`, ToolGateway must not grant `desktop_gui` to `owner_host` runs: one host boundary, one implementation. Keeping the code until parity is allowed; bypassing the boundary through it is not.

## Alternatives considered

- **Keep in-process desktop tools, add more checks:** rejected; leaves host
  authority ambient in the server process, blocks server sandboxing, and
  gives no transport identity or independent hardening boundary.
- **TCP loopback daemon with a bearer token:** rejected; a token is a
  copyable secret usable by any local process that reads it, while
  `SO_PEERCRED` binds identity to the connecting process; loopback TCP also
  invites accidental exposure via forwarding.
- **Root daemon with capability dropping per request:** rejected for v1;
  the ticket's owner gate reserves root for a separate decision, and no
  v1 capability needs privileges beyond the owner's UID.
- **Bridge as second policy engine (bridge decides ask/deny):** rejected;
  duplicates DesktopPolicyRuntime, splits the audit/policy story, and
  contradicts the E02 scoped-authorization decision (one policy engine,
  grants in ToolGateway/RunPolicy).
- **AF_UNIX + SO_PEERCRED, non-root, hard bounds daemon-side, policy in
  ToolGateway:** selected.

## Consequences and boundaries

- Owner decisions are recorded (2026-11-23); E03-T02 may start. T02
  implements lifecycle/auth only (`ping/version/capabilities`).
- The server gains a new failure mode (daemon down → `owner_host` target
  unavailable, typed error, no silent fallback to in-process desktop tools —
  fail-closed per project rules).
- Desktop tools migration is a later, separately reviewed step (T04
  delete-vs-wrap); until adoption completes, both paths exist and the ADR
  does not claim the in-process path is already removed.
- Same-UID malware remains out of scope for transport auth (attacker class
  5); the bridge does not make a compromised owner account safe.
- Exact wire schema, frame limits, and timeout values are T03 decisions
  within this model; root list and forbidden-operations list changes after
  v1 require an ADR amendment, not a config tweak.

- E03-T10 adds the `DesktopBackend` contract and the CUL subprocess to the daemon (claim `runtime.host_bridge.daemon` v7 → v8, status stays partial until T11). The daemon gains a new failure mode (CUL subprocess down → `host.desktop.*` unavailable, typed error, no silent fallback to in-process desktop tools).
- Desktop control is Linux/GNOME-only in v1 by owner decision. The contract is backend-agnostic (`DesktopBackend` interface); other Linux backends implement the same interface later; other platforms are out of scope and require a new owner decision, not a config change.
- The daemon install gains two owner actions: installing/enabling the GNOME extension and setting `org.gnome.shell disable-user-extensions=false` (rollback: `true`). Both are install-time, not run-time.
- Same-UID malware (attacker class 5) gains two new ambient surfaces from T10: the extension's D-Bus methods and the CUL binary's `/dev/uinput` probe-open. Both are documented residuals (§2a, §ADR-A3), not mitigations: same-UID malware already owns the owner's files without the bridge, and neither surface creates a new privilege — but both are recorded so a future hardening step can address them.
- The claim separates guarantees (amendment 2): enforcement is the pre-dispatch environment pins + the upstream dispatch order + the per-call indicator/scope checks (§ADR-A12, §ADR-A5); strace is per-run evidence of one run (test A8), not a runtime guarantee. No claim in this ADR rests on strace alone.
- Visual mode carries a disclosed residual (schema §4.10): a modal dialog appearing between the per-call focus check and a coordinate-click dispatch cannot be excluded mechanically at this layer. If the owner does not accept it, visual mode stays unavailable until a separate decision (schema §8, Q-VISUAL-RESIDUAL).
- Consent claims in this amendment describe OBSERVED BEHAVIOR of the pinned backend (CUL v0.7.62) in the verified environment (Ubuntu 26.04.1 LTS, GNOME/Wayland, host ki), not a universal guarantee of the portal (§ADR-A7 rev.3). The §4.7 per-call indicator is the GNOME Extension pill (mandatory, §ADR-A14); the indicator software cursor is best-effort and is not part of the safety guarantee.

## Owner decisions (2026-11-23)

All nine forks from the proposed draft are resolved:

1. **Allowed roots** — default only `~/.local/share/slavikai/host-workspace`
   (RW); owner explicitly allows specific subdirectories of `~/Project`,
   `~/Documents`, `~/Downloads` with per-subdirectory mode; SlavikAI
   checkouts, bridge launch files, policy, and runtime state are
   write-excluded even inside a root; secret denial applies over the
   allowlist; `/etc` is a hard bridge deny (stricter than the in-process
   `ask` classification).
2. **Exec** — approved command profiles only (binary path, argument
   patterns, working directory, minimal environment); `argv[0]`
   allowlist alone is insufficient; spawned processes have no network
   in v1 and run under OS-level file restrictions, else
   `host.process.run` is unavailable; 120 s cap; stdout/stderr bounded
   during collection; STOP/timeout kills the whole process tree.
3. **Lanes** — owner-role runs only in v1.
4. **GUI** — none in v1; separate owner decision in T10.
5. **Socket** — `$XDG_RUNTIME_DIR`, closed permissions, `SO_PEERCRED`;
   run authorization confirmed by the trusted runtime independently of
   `principal`/`run_id` in request JSON.
6. **Delete** — trash-only.
7. **Secret-file denial inside roots** — yes, by `DesktopPathSecurity`
   classification.
8. **Process limits** — 120 s cap and bounded output as in §10a.
9. **Daemon lifecycle** — systemd user service, non-root. (T10: the CUL backend subprocess lifecycle is fresh-process-per-run, §10a — not a daemon-startup process.)

## Owner decisions (2026-12-02, E03-T10)

**00:33 — variant B (architecture, Q1):** the target is a **universal Agent Computer** — browser + native applications. SlavikAI's computer-use is an **additional daemon-side backend in the Host Bridge** (ToolGateway: permissions, audit, STOP), portal-first, semantic AT-SPI, **without** extending scope to full visual control; a minimal backend contract without a GNOME binding, Linux/GNOME-only implementation, other platforms not developed. `/dev/uinput` probe does not block the pilot; production runs without access to it (verified under the T09 profile). VNC is NOT installed. Consent is re-verified by a controlled experiment with separate fixation of permissions. After the contract is agreed: implementation PR, then return to the main roadmap.

**00:49 — hybrid (architecture refinement, Q-UINPUT/Q-KEYS/Q-READ-AUDIT/Q-APP-LIST/Q-INDICATOR):** **hybrid** Computer Use (semantic AT-SPI + visual screenshot/coordinate through the existing CUL backend; a second backend is not created; AT-SPI is not a mandatory condition — Semantic and Visual are equal in a single contract). Q-UINPUT: variant (i) — probe-open as a documented residual, no input through uinput, no OS-level isolation claimed that T09 does not provide. Q-KEYS: a limited allowlist, no arbitrary system shortcuts. Q-READ-AUDIT: yes, metadata-only, taking into account that element names and window titles may contain sensitive content. Q-APP-LIST: Text Editor for acceptance + Electron for hybrid-mode verification, production allowlist owner-managed, deny-all. Q-INDICATOR: yes, fail-closed. VNC: no. 9 mandatory amendments to the contract (route assertion ≠ enforcement + verification of CUL v0.7.62 sources before dispatch; strace ≠ runtime enforcement; hybrid in `DesktopBackend` without duplicating CUL; hard bounds for visual mode without a tree, otherwise visual is unavailable; separation of app observation vs full-desktop capture; STOP for already-sent events + CUL lifecycle; indicator and scope check before every control action; do not leave a parallel `DesktopGuiTool` for `owner_host`; expand Stage 0 and the consent experiment, Deny per prompt type, do not derive a silent grant from the absence of files). Target environment: Ubuntu 26.04.1 LTS, GNOME/Wayland. Only refinement and controlled experiments; implementation PR only after agreement of rev.2 and results.

**01:30 — all four §8 questions YES:** Q-KEYS-LIST — yes, the proposed allowlist (no modifiers, no system shortcuts). Q-VISUAL-RESIDUAL — yes, hybrid remains the target scope of T10, the residual "dialog in the gap" is in principle acceptable with minimization of the race window, verification of the target immediately before dispatch, and stopping input on window change/unexpected dialog; no absolute guarantee of input isolation is claimed; final acceptance of the boundaries only after review of §4.10 and the experiments. Q-SCREENSHOT-PIN — yes, strictly portal-only, no silent fallback. Q-EXPERIMENT — yes, the whole set (S2/C1/E1/E2/K1/D/R3). Gate: implementation does NOT start until the experiment results and final agreement of the contract.

**02:42 — experiment accepted as complete:** the experiment is accepted as complete, the indicator amendment is accepted, consent is observed behavior, no new research is required, scope is frozen. Next: final architectural agreement → implementation PR.

**03:04 — APPROVED FOR IMPLEMENTATION + 7 residual gates:** the hybrid `DesktopBackend` through pinned CUL v0.7.62; the §4.10 boundaries incl. п.5 and the disclosed residual "dialog in the gap"; portal-only screenshot and the allowed portal routes; probe-open `/dev/uinput` as a residual; the pill as the mandatory indicator, the cursor as best-effort; consent as observed behavior; all previously agreed decisions (scope, allowlist, audit, STOP, lifecycle). 7 residual requirements — acceptance gates before merge, in the implementation PR: (1) X11/XWayland — the route is not guaranteed before dispatch → pre-dispatch refusal, env pins alone do not prove portal-only for X11 windows; (2) re-verification of focus/window/geometry AFTER the portal grant, immediately before dispatch; (3) full-desktop capture — a separate explicitly authorized scope, verification of window-targeted capture with overlapping windows; (4) A14 — a SUCCESSFUL coordinate click in Electron without accessibility, not only a correct Deny; (5) fix the A13 mismatch between ADR and schema, password/elevation hard-deny — a separate negative test, A18 — mapping and binding, not intent-from-coordinates; (6) explicitly exclude `press_key` as a bypass of the text-input ban and of password/elevation in visual-only mode; (7) synchronize the stale wordings of ADR and schema (pending, semantic-only, startup vs fresh-process-per-run, consent per-call vs per-fresh-session). No new pilots and no new iteration of agreement are required; scope is frozen.
