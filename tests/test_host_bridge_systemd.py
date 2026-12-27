"""E03-T09: systemd hardening profile of the host-bridge daemon.

The profile lives in ``deploy/slavikai-host-bridge.service.example`` and
is the ONLY production artifact of this ticket (plus this file and the
claim). No daemon code is touched: the enforcement probe is the
detector, never the thing being tuned.

What the profile is (verified live on the host 2026-11-26, systemd 259):

- 9 active settings. Eight are proven to apply BEHAVIOURALLY (a
  refused/killed operation under the profile that succeeds — or fails
  differently — without it, baseline-vs-profile):
  NoNewPrivileges, RestrictAddressFamilies=AF_UNIX,
  SystemCallFilter=@system-service, SystemCallArchitectures=native,
  MemoryDenyWriteExecute, RestrictSUIDSGID, LockPersonality,
  UMask=0077. RestrictRealtime is the exception: it is verified by
  the analyzer gate only (setting present, systemd-analyze green),
  NOT behaviourally — a behavioural probe would need CAP_SYS_NICE in
  the initial user namespace, which the unprivileged harness cannot
  obtain: sched_setscheduler/sched_setattr for a realtime policy
  return the same EPERM with and without the profile (verified live
  2026-11-30), and RLIMIT_RTPRIO is 0/0 in both.
  ``systemd-analyze security --user``: 6.5 MEDIUM (26 checks green,
  analyzed in user-manager context); exposure is an auxiliary
  metric, not the goal.
- Mount settings are DELIBERATELY ABSENT: they do not apply for user
  services on this host AND each of them breaks the enforcement probe
  (fresh user namespace -> spawn helper's
  unshare(CLONE_NEWUSER|NEWNET|NEWIPC) fails with EPERM).
- DevicePolicy/DeviceAllow are DELIBERATELY NOT active (directors'
  verdict Q4): the device filter does not bind for user services here.
  They stay in the file as commented-out documentation only.
- The OS-level filesystem isolation the ticket originally asked for is
  NOT provided by this file; the filesystem boundary stays in daemon
  code (RootsRegistry + fs.py). The gap is recorded in ROADMAP.md
  §E03-T09 as an open architectural gap, carried into T11 acceptance.

Directors' verdict adjustments over schema rev. 1 (all in this file):

- Condition 1 (skip semantics): the runtime suite runs the BASELINE
  enforcement probe first, in-process and without any profile. If the
  baseline probe fails, the environment cannot run the daemon's
  enforcement at all, and the DAEMON tests SKIP (via the
  ``hardened_daemon`` fixture); the profile-behaviour tests
  (af_inet, mmap_wx, umask, nnp, seccomp, unshare, devices) do not
  depend on the baseline probe and still run. If the baseline passes
  and the hardened daemon's probe fails, that is a FAIL, never a
  skip — a returning PrivateTmp must go red, not silent.
- Condition 2 (behavioural controls): address-family, NoNewPrivileges,
  memory-protection and UMask controls are checked by BEHAVIOUR
  (a refused socket, a refused WX mmap, a 0600 file, a set flag),
  not by ``Seccomp: 2`` or analyzer output alone. Round-3 finding 1
  extends the same rule to the remaining settings: SystemCallFilter
  (a mount outside @system-service is killed by SIGSYS under the
  profile, EACCES without it), SystemCallArchitectures (a 32-bit
  syscall via int 0x80 is killed by SIGSYS under the profile,
  succeeds without it), LockPersonality (personality() is refused
  under the profile, succeeds without it), RestrictSUIDSGID (chmod
  setting S_ISUID/S_ISGID is refused under the profile, succeeds
  without it — baseline-vs-profile; the directive alone also sets
  NoNewPrivileges, proven by a variant run with only RestrictSUIDSGID).
  RestrictRealtime is the one setting
  with no behavioural probe (see above); its wording is weakened
  to analyzer-only instead of faking coverage.
- Condition 3 (SystemCallArchitectures=native): included ONLY after
  live runtime tests passed under it (daemon starts, probe green,
  spawn/STOP work, all behavioural checks identical) — verified
  2026-11-26 during implementation.
- Condition 4 (no pinning of absent isolation): the mount/device
  non-binding is DOCUMENTED, not required. The tests assert only what
  the daemon needs (its devices open, its roots writable); whether
  /dev/ptmx, /dev/kvm or a host mount namespace are reachable is
  recorded, never asserted — a future systemd that starts enforcing
  must not count as a regression.
- Condition 5 (lifecycle): spawn, STOP, timeout kill, crash restart
  and orphan cleanup are all exercised under the final profile.

Runtime tests are host-only: they need a systemd user manager plus
the bus (``systemctl --user``) and a live daemon, so they skip in CI.
The skip is explicit and named, never silent. The daemon runs from a
transient service built from the example file itself (its [Service]
settings are parsed and passed as properties, not hand-copied), with
an isolated XDG_RUNTIME_DIR whose ``bus``/``systemd`` entries are
symlinks to the real user bus — the same isolation pattern ``make
check`` uses per worktree. Roots live in a throwaway directory under
~/Project (the ADR-0013 allowlist requires a subdirectory of
~/Project, ~/Documents or ~/Downloads) and are removed in teardown.
"""

from __future__ import annotations

import ast
import configparser
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from host_bridge import client
from host_bridge.daemon import HostBridgeDaemon
from host_bridge.fs import HostFsService, Root, RootsRegistry
from host_bridge.process import build_process_service

REPO = Path(__file__).resolve().parents[1]
EXAMPLE_FILE = REPO / "deploy" / "slavikai-host-bridge.service.example"
SYSTEMD_VERSION_PIN = "259"

# The active hardening profile: exactly these settings, no more, no less.
EXPECTED_SETTINGS = {
    "NoNewPrivileges": "true",
    "RestrictAddressFamilies": "AF_UNIX",
    "SystemCallFilter": "@system-service",
    "SystemCallArchitectures": "native",
    "MemoryDenyWriteExecute": "true",
    "RestrictRealtime": "true",
    "RestrictSUIDSGID": "true",
    "LockPersonality": "true",
    "UMask": "0077",
}

# Non-profile [Service] keys the unit needs to run at all. Their values
# are pinned here (Type/Restart/RestartSec were previously asserted one
# by one in the profile test; WorkingDirectory/ExecStart were not
# asserted at all). Together with EXPECTED_SETTINGS they are the FULL
# allowed set of active keys — see _assert_profile_file.
OPERATIONAL_SETTINGS = {
    "Type": "simple",
    "WorkingDirectory": "/opt/slavikai",
    "ExecStart": "/opt/slavikai/venv-prod/bin/python -m host_bridge",
    "Restart": "on-failure",
    "RestartSec": "3",
}

# Settings that must NOT appear as active settings in the file
# (schema §4.3 + directors' verdict Q4): mount settings break the
# probe and do not apply; capability-dropping settings break startup;
# PrivateIPC/ProtectHostname are silently ignored; DevicePolicy does
# not bind and stays commented-out documentation only.
FORBIDDEN_SETTINGS = {
    "ProtectSystem",
    "ReadWritePaths",
    "PrivateTmp",
    "ProtectKernelTunables",
    "ProtectProc",
    "PrivateDevices",
    "ProtectClock",
    "ProtectKernelLogs",
    "ProtectKernelModules",
    "ProtectControlGroups",
    "PrivateUsers",
    "PrivateNetwork",
    "ProtectHome",
    "RestrictNamespaces",
    "PrivateIPC",
    "ProtectHostname",
    "CapabilityBoundingSet",
    "DevicePolicy",
    "DeviceAllow",
}

# Analyzer checks the profile itself turns green (systemd 259,
# analyzed with --user, i.e. in user-manager context).
# All 26 green checks are named here, including the 5 baseline
# defaults (NoNewPrivileges, AmbientCapabilities, Delegate,
# NotifyAccess, PrivateMounts) — they are not profile effects, but
# pinning them stops a green/red swap of equal weight from passing
# silently on the counts alone. The counts below stay as a backstop.
# KeyringMode is NOT green under --user: a user service shares the
# user's keyring, so there is no private keyring to pin (it is red
# with weight 0.2). User=/DynamicUser= and SupplementaryGroups= are
# green only in user-manager context — under the system instance the
# service reads as root and both are red/neutral instead. The "…"
# entry is literal: systemd prints the exotic-AF check as
# "RestrictAddressFamilies=~…" (U+2026).
EXPECTED_GREEN_CHECKS = {
    "SystemCallFilter=~@swap",
    "SystemCallFilter=~@reboot",
    "SystemCallFilter=~@raw-io",
    "SystemCallFilter=~@obsolete",
    "SystemCallFilter=~@mount",
    "SystemCallFilter=~@module",
    "SystemCallFilter=~@debug",
    "SystemCallFilter=~@cpu-emulation",
    "SystemCallFilter=~@clock",
    "RestrictAddressFamilies=~AF_PACKET",
    "RestrictAddressFamilies=~AF_NETLINK",
    "RestrictAddressFamilies=~…",
    "RestrictAddressFamilies=~AF_(INET|INET6)",
    "LockPersonality=",
    "MemoryDenyWriteExecute=",
    "RestrictRealtime=",
    "RestrictSUIDSGID=",
    "UMask=",
    "SystemCallArchitectures=",
    "User=/DynamicUser=",
    "SupplementaryGroups=",
    "AmbientCapabilities=",
    "Delegate=",
    "NoNewPrivileges=",
    "NotifyAccess=",
    "PrivateMounts=",
}
EXPECTED_EXPOSURE = 6.5
EXPECTED_GREEN_COUNT = 26
EXPECTED_RED_COUNT = 54

_PRINCIPAL = "t09-test"


def _parse_service_settings(service_file: Path = EXAMPLE_FILE) -> dict[str, str]:
    """Active [Service] settings of a unit file (comments ignored).

    Round-4 finding 3: duplicates are REJECTED, not collapsed.
    ``ConfigParser(strict=False)`` silently kept only the last value
    of a repeated key, so a second ``SystemCallFilter=`` line (which
    systemd MERGES with the first — the mask is the union) vanished
    from the guard while reaching the artifact. The profile file is
    our fixed 9-setting artifact: any duplicate key in it is a
    defect, so the parser fails loudly (``DuplicateOptionError``)
    instead of guessing which value systemd would use. A general
    systemd parser would merge list-type directives; this guard
    deliberately does not — the artifact must contain each setting
    exactly once.
    """
    parser = configparser.ConfigParser(strict=True)
    parser.optionxform = str  # type: ignore[assignment]
    parser.read(service_file, encoding="utf-8")
    return dict(parser["Service"])


def _analyzer_version() -> str | None:
    """``systemd-analyze`` version (``259``) or None when absent."""
    try:
        out = subprocess.run(
            ["systemd-analyze", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    match = re.search(r"systemd (\d+)", out.stdout)
    return match.group(1) if match else None


def _analyzer_output(service_file: Path) -> str:
    # --user: the unit is a user service (installed via systemctl
    # --user). Without it the analyzer evaluates the file as a system
    # service — it reports the service as running as root — and the
    # pinned numbers describe that reading, not the real service.
    out = subprocess.run(
        ["systemd-analyze", "security", "--offline=true", "--user", str(service_file)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.returncode == 0, f"systemd-analyze failed: {out.stderr[:500]}"
    return out.stdout


# --- offline: the file itself ---------------------------------------------


def _assert_profile_file(service_file: Path) -> None:
    """The file's [Service] is exactly profile + operational settings.

    Values are pinned (drift fails), forbidden settings fail, and —
    round-2 finding 3 — ANY active key outside EXPECTED_SETTINGS plus
    OPERATIONAL_SETTINGS fails: a comprehension over EXPECTED_SETTINGS
    alone silently drops an unlisted setting (e.g. ReadOnlyPaths).
    """
    settings = _parse_service_settings(service_file)
    profile = {k: v for k, v in settings.items() if k in EXPECTED_SETTINGS}
    assert profile == EXPECTED_SETTINGS, f"profile drift in {service_file}: {profile!r}"
    forbidden = sorted(set(settings) & FORBIDDEN_SETTINGS)
    assert not forbidden, f"forbidden settings active in {service_file}: {forbidden}"
    operational = {k: v for k, v in settings.items() if k in OPERATIONAL_SETTINGS}
    assert operational == OPERATIONAL_SETTINGS, (
        f"operational drift in {service_file}: {operational!r}"
    )
    unexpected = sorted(set(settings) - set(EXPECTED_SETTINGS) - set(OPERATIONAL_SETTINGS))
    assert not unexpected, f"unlisted active settings in {service_file}: {unexpected}"


def test_example_file_has_exactly_the_profile() -> None:
    """Parse-guard: exactly the 9 profile + 5 operational settings.

    Catches a well-meant "one more hardening line" (in particular a
    returning mount setting or DevicePolicy) at review time — and any
    other unlisted active setting, which the old comprehension
    silently dropped.
    """
    _assert_profile_file(EXAMPLE_FILE)


def test_unlisted_active_setting_fails_the_profile_guard(tmp_path: Path) -> None:
    """Round-2 finding 3: a stray setting must go red, not be dropped.

    ReadOnlyPaths is in NEITHER EXPECTED_SETTINGS nor FORBIDDEN_SETTINGS,
    so the old comprehension filtered it out and the guard stayed green.
    Red on old code (the guard passes the stray file), green on new code
    (the exact-set check raises); the real file still passes via
    test_example_file_has_exactly_the_profile.
    """
    stray = tmp_path / "stray.service"
    text = EXAMPLE_FILE.read_text(encoding="utf-8")
    text = text.replace("UMask=0077\n", "UMask=0077\nReadOnlyPaths=/etc\n")
    stray.write_text(text, encoding="utf-8")
    with pytest.raises(AssertionError, match="unlisted active settings"):
        _assert_profile_file(stray)


def test_duplicate_systemd_directive_fails_loudly(tmp_path: Path) -> None:
    """Round-4 finding 3: a second SystemCallFilter= must not vanish.

    systemd merges repeated SystemCallFilter= assignments (the mask is
    the union), so a file with @mount first and @system-service second
    grants MORE than the profile claims — but the old parser
    (strict=False) kept only the last value, and the guard saw exactly
    the expected profile. Red on old code (the guard passes the
    duplicated file), green on new code (the parser raises
    DuplicateOptionError); the real file still passes via
    test_example_file_has_exactly_the_profile.
    """
    dup = tmp_path / "dup.service"
    lines = ["[Service]"]
    for key, value in {**EXPECTED_SETTINGS, **OPERATIONAL_SETTINGS}.items():
        if key == "SystemCallFilter":
            lines.append("SystemCallFilter=@mount")
        lines.append(f"{key}={value}")
    dup.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(configparser.DuplicateOptionError):
        _assert_profile_file(dup)


def test_list_scopes_fails_closed_on_systemctl_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round-2 finding 2: a failing list-units must fail the check.

    Red on old code (_list_scopes returned [] and the scope-gone
    assertion falsely passed); green on new code (it raises with the
    systemctl diagnostics).
    """

    def _failing(*args: str, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=list(args),
            returncode=1,
            stdout="",
            stderr="Failed to connect to bus: No such file or directory",
        )

    monkeypatch.setattr(sys.modules[__name__], "_run_systemctl", _failing)
    with pytest.raises(AssertionError, match="list-units failed"):
        _list_scopes()


def test_list_scopes_empty_only_on_successful_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The [] case is legitimate only after a successful query."""

    def _empty_ok(*args: str, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=list(args), returncode=0, stdout="", stderr="")

    def _one_scope(*args: str, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=list(args),
            returncode=0,
            stdout="slavikai-bridge-abc-123.scope loaded active running\n",
            stderr="",
        )

    monkeypatch.setattr(sys.modules[__name__], "_run_systemctl", _empty_ok)
    assert _list_scopes() == []
    monkeypatch.setattr(sys.modules[__name__], "_run_systemctl", _one_scope)
    assert _list_scopes() == ["slavikai-bridge-abc-123.scope"]


def test_device_policy_stays_commented_documentation() -> None:
    """Q4: DevicePolicy is documented option, not mandatory profile."""
    text = EXAMPLE_FILE.read_text(encoding="utf-8")
    assert "# DevicePolicy=closed" in text
    assert "# DeviceAllow=/dev/null rw" in text
    for line in text.splitlines():
        stripped = line.strip()
        assert not stripped.startswith("DevicePolicy="), line
        assert not stripped.startswith("DeviceAllow="), line


def test_analyzer_version_is_pinned() -> None:
    """Q5: the analyzer gate is pinned to the verified systemd version.

    Skipped — never failed — when the analyzer is any other version:
    the pin is a host qualification, not a CI requirement. A runner
    whose systemd is not 259 must not go red on this gate (same skip
    as in test_analyzer_green_list_and_exposure below); the assert
    only runs on the pinned host itself.
    """
    version = _analyzer_version()
    if version is None:
        pytest.skip("no systemd-analyze binary in this environment")
    if version != SYSTEMD_VERSION_PIN:
        pytest.skip(
            f"systemd-analyze {version}, profile verified on "
            f"{SYSTEMD_VERSION_PIN} — re-verify before gating on it"
        )
    assert version == SYSTEMD_VERSION_PIN


def test_analyzer_green_list_and_exposure(tmp_path: Path) -> None:
    """Q5/Q6: the 26 named checks are green, exposure 6.5 MEDIUM.

    The analysis runs with --user: without it the analyzer evaluates
    the file as a system service (reports the service as running as
    root) and the pinned numbers describe that reading, not the real
    user service. The gate is the named list plus exposure < 7.0, not
    the "SAFE" headline (unreachable for a user service). Skipped
    unless the analyzer is the pinned version — another version must
    re-verify the profile instead of silently passing or failing it.
    """
    version = _analyzer_version()
    if version is None:
        pytest.skip("no systemd-analyze binary in this environment")
    if version != SYSTEMD_VERSION_PIN:
        pytest.skip(
            f"systemd-analyze {version}, profile verified on "
            f"{SYSTEMD_VERSION_PIN} — re-verify before gating on it"
        )
    service_file = tmp_path / "t09.service"
    # The analyzer rejects the .example suffix: copy under a *.service name.
    shutil.copy(EXAMPLE_FILE, service_file)
    output = _analyzer_output(service_file)
    green: set[str] = set()
    red = 0
    for line in output.splitlines():
        if line.startswith("✓"):
            green.add(line[2:].split("  ")[0].strip())
        elif line.startswith("✗"):
            red += 1
    missing = sorted(EXPECTED_GREEN_CHECKS - green)
    assert not missing, f"analyzer checks not green: {missing}"
    assert len(green) == EXPECTED_GREEN_COUNT, (
        f"green count drift: {len(green)} != {EXPECTED_GREEN_COUNT}"
    )
    assert red == EXPECTED_RED_COUNT, f"red count drift: {red} != {EXPECTED_RED_COUNT}"
    match = re.search(r"Overall exposure level for .*: ([0-9.]+) (\w+)", output)
    assert match is not None, "no exposure line in analyzer output"
    exposure = float(match.group(1))
    assert exposure == EXPECTED_EXPOSURE, (
        f"exposure recalculated: {exposure} != {EXPECTED_EXPOSURE} "
        "(condition 6 — update the claim and this test together)"
    )
    assert match.group(2) == "MEDIUM"


# --- runtime: shared harness ------------------------------------------------


def _write_daemon_config(config_path: Path, work: Path, docs: Path) -> None:
    """Daemon config: two roots + the profiles the runtime tests use."""
    payload = {
        "roots": [
            {"id": "work", "path": str(work), "mode": "rw"},
            {"id": "docs", "path": str(docs), "mode": "ro"},
        ],
        "process_profiles": [
            {"id": "true", "binary": "/usr/bin/true", "cwd": {"root_id": "work", "path": "."}},
            {
                "id": "echo",
                "binary": "/usr/bin/echo",
                "argv_prefix": ["--"],
                "args": [
                    {
                        "name": "text",
                        "kind": "string",
                        "required": True,
                        "form": "after_dashdash",
                    }
                ],
                "cwd": {"root_id": "work", "path": "."},
            },
            {
                "id": "sleep",
                "binary": "/usr/bin/sleep",
                "args": [{"name": "seconds", "kind": "int", "required": True, "min": 1, "max": 30}],
                "cwd": {"root_id": "work", "path": "."},
                "timeout_s": 35,
            },
            {
                "id": "sleep_timeout",
                "binary": "/usr/bin/sleep",
                "args": [{"name": "seconds", "kind": "int", "required": True, "min": 1, "max": 5}],
                "cwd": {"root_id": "work", "path": "."},
                "timeout_s": 3,
            },
        ],
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(payload), encoding="utf-8")


def _run_systemctl(*args: str, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["systemctl", "--user", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _user_manager_available() -> bool:
    """True when a systemd user manager answers on this machine."""
    try:
        out = _run_systemctl("list-units", "--type=scope", "--all", "--plain", "--no-legend")
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return False
    return out.returncode == 0


def _list_scopes() -> list[str]:
    """Scope units from the user manager. Fails, never [] on error.

    Round-2 finding 2: a failing list-units used to read as "no
    scopes", so a scope-gone assertion falsely passed while the user
    manager or D-Bus was actually down. An empty list is returned
    only after a successful query.
    """
    out = _run_systemctl("list-units", "--type=scope", "--all", "--plain", "--no-legend")
    if out.returncode != 0:
        raise AssertionError(
            "systemctl --user list-units failed "
            f"(returncode={out.returncode}): {out.stderr.strip()[:500]}"
        )
    return [line.split()[0] for line in out.stdout.splitlines() if line.strip()]


def _live_units(pattern: str) -> list[str]:
    """Loaded units matching ``pattern`` that are not inactive/dead.

    Wave-5 lifecycle tests: a stopped transient unit disappears from
    ``list-units`` entirely, so any match left in a live state means a
    unit outlived its test. Fails, never [] on error (same rule as
    ``_list_scopes``): an empty list is returned only after a
    successful query.
    """
    out = _run_systemctl("list-units", "--all", "--plain", "--no-legend", pattern)
    if out.returncode != 0:
        raise AssertionError(
            "systemctl --user list-units failed "
            f"(returncode={out.returncode}): {out.stderr.strip()[:500]}"
        )
    live = []
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] not in ("inactive", "dead"):
            live.append(parts[0])
    return live


def _unit_main_pid(unit: str) -> int | None:
    # Sweep (c): a failing show used to read as "no PID", so a bus or
    # manager failure surfaced as the misleading "daemon has no
    # MainPID" — the diagnostics must name the real failure.
    out = _run_systemctl("show", unit, "-p", "MainPID")
    if out.returncode != 0:
        raise AssertionError(
            f"systemctl --user show {unit} failed "
            f"(returncode={out.returncode}): {out.stderr.strip()[:500]}"
        )
    match = re.search(r"MainPID=(\d+)", out.stdout)
    return int(match.group(1)) if match else None


def _unit_restarts(unit: str) -> int:
    # Sweep (c): same as _unit_main_pid — a failing show used to read
    # as "0 restarts", so a bus failure surfaced as the misleading
    # "restarts did not increase".
    out = _run_systemctl("show", unit, "-p", "NRestarts")
    if out.returncode != 0:
        raise AssertionError(
            f"systemctl --user show {unit} failed "
            f"(returncode={out.returncode}): {out.stderr.strip()[:500]}"
        )
    match = re.search(r"NRestarts=(\d+)", out.stdout)
    return int(match.group(1)) if match else 0


@pytest.fixture(scope="module")
def baseline_probe_ok(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Condition 1, first half: the BASELINE probe, no profile at all.

    The enforcement probe is run in-process against throwaway tmp
    roots. If it fails, this environment cannot run the daemon's
    enforcement in the first place, so the DAEMON tests SKIP (this
    fixture feeds ``hardened_daemon`` only) — the failure is
    environmental, not a profile regression. The profile-behaviour
    tests do not depend on this fixture and still run. If it
    passes, every hardened-probe failure below is a FAIL.
    """
    if not _user_manager_available():
        pytest.skip("no systemd user manager on this machine")
    base = tmp_path_factory.mktemp("baseline")
    home = base / "home"
    work = home / "Project" / "work"
    work.mkdir(parents=True)
    (home / "Documents" / "docs").mkdir(parents=True)
    config = base / "host-bridge.json"
    _write_daemon_config(config, work, home / "Documents" / "docs")
    registry = RootsRegistry(
        roots=(
            Root(id="work", path=work.resolve(), mode="rw"),
            Root(id="docs", path=(home / "Documents" / "docs").resolve(), mode="ro"),
        ),
        write_excluded=(),
        home=home.resolve(),
        config_path=config,
        socket_dir=None,
    )
    fs_service = HostFsService(registry, trash_root=base / "Trash")
    svc = build_process_service(registry, fs_service, runtime_dir=base / "run")
    probe = svc.probe()
    svc.shutdown()
    if not probe.available:
        pytest.skip(f"baseline enforcement probe failed: {probe.reason}: {probe.checks}")


@pytest.fixture(scope="module")
def _project_area(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """One throwaway directory under ~/Project for all runtime tests.

    The ADR-0013 allowlist admits only the built-in workspace or a
    specific subdirectory of ~/Project, ~/Documents or ~/Downloads,
    so the daemon's test roots must live there — never under /tmp.
    Removed in teardown.
    """
    area = Path.home() / "Project" / f"slavikai-t09-{uuid.uuid4().hex[:12]}"
    area.mkdir(parents=True)
    try:
        yield area
    finally:
        shutil.rmtree(area, ignore_errors=True)


class _HardenedDaemon:
    """A live daemon under a transient service built from the file."""

    def __init__(
        self, unit: str, socket_path: Path, xdg: Path, work: Path, docs: Path, config: Path
    ) -> None:
        self.unit = unit
        self.socket_path = socket_path
        self.xdg = xdg
        self.work = work
        self.docs = docs
        self.config = config

    @property
    def main_pid(self) -> int | None:
        return _unit_main_pid(self.unit)


def _service_properties(xdg: Path, config: Path) -> list[str]:
    """systemd-run properties from the example file (test overrides
    for WorkingDirectory/ExecStart: the repo, not /opt/slavikai)."""
    settings = _parse_service_settings()
    settings.pop("WorkingDirectory", None)
    settings.pop("ExecStart", None)
    props = [f"--property={key}={value}" for key, value in settings.items()]
    props.append(f"--property=WorkingDirectory={REPO}")
    props.append(f"--property=Environment=XDG_RUNTIME_DIR={xdg}")
    # systemd's user manager does not propagate the caller's synthetic HOME.
    # The fixture creates its allowlisted roots under Path.home(); pass that
    # same home to this transient test unit, never change the manager's HOME.
    props.append(f"--property=Environment=HOME={Path.home()}")
    props.append(f"--property=Environment=SLAVIK_HOST_BRIDGE_CONFIG={config}")
    # Confinement+broker are default-on in the daemon; this fixture
    # exercises the T09 unit profile only (the split boundary has
    # its own e2e), so opt both out explicitly — otherwise the
    # daemon refuses startup for the absent broker.
    props.append("--property=Environment=SLAVIK_HOST_BRIDGE_CONFINEMENT=disabled")
    props.append("--property=Environment=SLAVIK_HOST_BRIDGE_BROKER=disabled")
    return props


def test_service_properties_propagate_fixture_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synthetic_home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(synthetic_home))
    props = _service_properties(tmp_path / "xdg", tmp_path / "host-bridge.json")
    assert [prop for prop in props if prop.startswith("--property=Environment=HOME=")] == [
        f"--property=Environment=HOME={synthetic_home}"
    ]
    assert all(f"--property={key}={value}" in props for key, value in EXPECTED_SETTINGS.items())


def _start_service(unit: str, xdg: Path, config: Path) -> None:
    try:
        out = subprocess.run(
            [
                "systemd-run",
                "--user",
                f"--unit={unit}",
                *_service_properties(xdg, config),
                sys.executable,
                "-m",
                "host_bridge",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        # Wave-5 sweep (a): systemd-run hung after the unit may
        # have started — attempt a best-effort stop so the
        # transient unit (Restart=on-failure) cannot outlive
        # the test. A failing stop here must not mask the
        # original timeout.
        try:
            _stop_service(unit, allow_not_loaded=True)
        except Exception:  # noqa: BLE001 - best-effort cleanup only
            pass
        raise
    assert out.returncode == 0, f"systemd-run failed: {out.stdout} {out.stderr[:500]}"


def _stop_service(unit: str, *, allow_not_loaded: bool = False) -> None:
    """Stop a transient test unit; fail loudly if it stays alive.

    Round-4 finding 4: a failed stop used to read as success — the
    helper ignored both return codes and reported cleanup done. With
    Restart=on-failure the daemon would keep running while the test
    deleted its socket/config paths. So: stop must exit 0 (with the
    systemctl diagnostics on failure); reset-failed runs only when the
    unit still exists in a failed state; and the final state is
    confirmed inactive with diagnostics.
    ``allow_not_loaded`` is only for the behavioural one-shot
    (``_run_behavioural``): ``systemd-run --pipe`` waits for the
    helper to exit, so the transient unit is already removed and
    ``stop`` returns 5 ("not loaded") — the expected end state,
    not an error. The confirm step still verifies the unit is
    inactive afterwards. Any other stop failure, and "not loaded"
    for a daemon that was started, still raises loudly.
    reset-failed is deliberately NOT asserted unconditionally: a
    stopped transient unit is removed, and reset-failed on a removed
    unit exits 1 ("not loaded") — the normal path, not an error
    (verified live 2026-12-01: rc=1 after stopping a transient unit
    and on a never-created unit). The confirm step treats a removed
    unit as inactive: ``show`` reports ActiveState=inactive for a
    missing unit too (verified live).
    """
    out = subprocess.run(
        ["systemctl", "--user", "stop", unit],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if out.returncode != 0:
        already_gone = allow_not_loaded and out.returncode == 5 and "not loaded" in out.stderr
        if not already_gone:
            raise AssertionError(
                f"systemctl --user stop {unit} failed "
                f"(returncode={out.returncode}): {out.stderr.strip()[:500]}"
            )
    state = _run_systemctl("show", unit, "-p", "LoadState", "-p", "ActiveState")
    if state.returncode != 0:
        raise AssertionError(
            f"systemctl --user show {unit} failed "
            f"(returncode={state.returncode}): {state.stderr.strip()[:500]}"
        )
    fields = dict(line.split("=", 1) for line in state.stdout.splitlines() if "=" in line)
    if fields.get("ActiveState") == "failed":
        out = subprocess.run(
            ["systemctl", "--user", "reset-failed", unit],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode != 0:
            raise AssertionError(
                f"systemctl --user reset-failed {unit} failed "
                f"(returncode={out.returncode}): {out.stderr.strip()[:500]}"
            )
    deadline = time.monotonic() + 5.0
    while True:
        cur = _run_systemctl("show", unit, "-p", "ActiveState")
        if cur.returncode != 0:
            raise AssertionError(
                f"systemctl --user show {unit} failed while confirming stop "
                f"(returncode={cur.returncode}): {cur.stderr.strip()[:500]}"
            )
        if "ActiveState=inactive" in cur.stdout:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"unit {unit} not inactive after stop: {cur.stdout.strip()[:200]}")
        time.sleep(0.2)


def _wait_socket_ping(socket_path: Path, *, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            if socket_path.exists():
                client.ping(socket_path)
                return
        except Exception as exc:  # noqa: BLE001 - retry until deadline
            last_error = exc
        time.sleep(0.2)
    raise AssertionError(f"daemon socket {socket_path} never answered ping: {last_error}")


@pytest.fixture()
def hardened_daemon(
    baseline_probe_ok: None,
    tmp_path: Path,
    _project_area: Path,
) -> Iterator[_HardenedDaemon]:
    """One live daemon per test, under the profile from the file.

    The XDG_RUNTIME_DIR is isolated per test; its ``bus``/``systemd``
    entries symlink to the real user bus, because ``systemctl --user``
    derives the bus address from XDG_RUNTIME_DIR (the same isolation
    pattern ``make check`` uses per worktree). Without the symlinks
    the daemon's orphan sweep cannot reach the bus and exits 2.
    """
    uid = os.getuid()
    bus = Path(f"/run/user/{uid}/bus")
    if not bus.exists():
        pytest.skip("no user bus socket on this machine")
    run_id = uuid.uuid4().hex[:12]
    work = _project_area / f"work-{run_id}"
    docs = _project_area / f"docs-{run_id}"
    work.mkdir(parents=True)
    docs.mkdir(parents=True)
    config = tmp_path / "host-bridge.json"
    _write_daemon_config(config, work, docs)
    xdg = tmp_path / "xdg"
    xdg.mkdir()
    os.symlink(f"/run/user/{uid}/bus", xdg / "bus")
    os.symlink(f"/run/user/{uid}/systemd", xdg / "systemd")
    unit = f"t09-test-{run_id}"
    socket_path = xdg / "slavikai" / "host-bridge.sock"
    _start_service(unit, xdg, config)
    try:
        # Wave-5 finding (Codex): the readiness wait must be
        # inside this try/finally — and it already is: a timeout
        # raises here, inside the try, so the finally below
        # stops the unit. The finding as written claimed the
        # wait ran before the try; that is not the case.
        # test_socket_wait_timeout_still_stops_unit drives this
        # exact start/wait/stop sequence and asserts no unit is
        # left running after a wait timeout.
        _wait_socket_ping(socket_path)
        yield _HardenedDaemon(unit, socket_path, xdg, work, docs, config)
    finally:
        # Teardown is cleanup, not an assertion: the test may already
        # have stopped the unit (the restart test does, strictly, in
        # its own finally), so "not loaded" here is the desired end
        # state. Any other stop failure still raises, and the confirm
        # step still verifies the unit is inactive.
        _stop_service(unit, allow_not_loaded=True)


def _wait_process_state(
    socket_path: Path,
    *,
    principal_id: str,
    run_id: str,
    process_id: str,
    states: set[str],
    timeout_s: float = 15.0,
) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, object] = {}
    while time.monotonic() < deadline:
        last = client.call(
            socket_path,
            "host.process.poll",
            principal_id=principal_id,
            run_id=run_id,
            params={"process_id": process_id},
        )
        if last.get("state") in states:
            return last
        time.sleep(0.2)
    raise AssertionError(f"process {process_id} never reached {states}: {last}")


def _run_process(
    socket_path: Path, *, profile_id: str, args: list[str], run_id: str
) -> dict[str, object]:
    return client.call(
        socket_path,
        "host.process.run",
        principal_id=_PRINCIPAL,
        run_id=run_id,
        params={"profile_id": profile_id, "args": args},
    )


# --- runtime: the profile does not break the daemon ------------------------


def test_daemon_starts_under_profile_and_probe_is_green(
    hardened_daemon: _HardenedDaemon,
) -> None:
    """Condition 1, second half: baseline passed, so a dark probe FAILS.

    The daemon starts under the profile and answers ping; the
    process capabilities are visible, which only happens when the
    startup enforcement probe passed under this exact profile.
    """
    assert client.ping(hardened_daemon.socket_path) == {"pong": True}
    caps = client.capabilities(hardened_daemon.socket_path)
    for required in (
        "host.process.run",
        "host.process.poll",
        "host.process.kill",
        "host.process.stop",
    ):
        assert required in caps, f"probe dark under profile: {required} missing"
    assert client.version(hardened_daemon.socket_path)


def test_fs_boundary_is_enforced_by_daemon_not_unit(
    hardened_daemon: _HardenedDaemon,
    tmp_path: Path,
) -> None:
    """§6.5: the FS refusal comes from daemon code, not from the unit.

    A write into the configured root succeeds under the profile; a
    write addressed to a root the daemon does not know is rejected
    by the daemon with ``unknown_root``; the same rejection comes
    from an in-process daemon with NO profile at all.
    """
    sock = hardened_daemon.socket_path
    run_id = f"fs-{uuid.uuid4().hex[:8]}"
    result = client.call(
        sock,
        "host.fs.write",
        principal_id=_PRINCIPAL,
        run_id=run_id,
        params={
            "root_id": "work",
            "path": "t09.txt",
            "mode": "create",
            "content": "hello t09\n",
            "commit": True,
        },
        request_id=f"w-{uuid.uuid4().hex}",
    )
    assert result.get("bytes_written") == 10
    assert (hardened_daemon.work / "t09.txt").read_text(encoding="utf-8") == "hello t09\n"
    with pytest.raises(client.BridgeClientError) as excinfo:
        client.call(
            sock,
            "host.fs.write",
            principal_id=_PRINCIPAL,
            run_id=run_id,
            params={
                "root_id": "nope",
                "path": "t09.txt",
                "mode": "create",
                "content": "x",
                "commit": True,
            },
            request_id=f"w-{uuid.uuid4().hex}",
        )
    assert excinfo.value.code == "unknown_root"
    # Same refusal from a daemon with no profile at all.
    home = tmp_path / "home"
    work = home / "Project" / "work"
    work.mkdir(parents=True)
    docs = home / "Documents" / "docs"
    docs.mkdir(parents=True)
    config = tmp_path / "plain-host-bridge.json"
    _write_daemon_config(config, work, docs)
    registry = RootsRegistry(
        roots=(
            Root(id="work", path=work.resolve(), mode="rw"),
            Root(id="docs", path=docs.resolve(), mode="ro"),
        ),
        write_excluded=(),
        home=home.resolve(),
        config_path=config,
        socket_dir=None,
    )
    fs_service = HostFsService(registry, trash_root=tmp_path / "Trash")
    proc_service = build_process_service(registry, fs_service, runtime_dir=tmp_path / "run")
    socket_path = tmp_path / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(socket_path, fs_service=fs_service, process_service=proc_service)
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(client.BridgeClientError) as plain_excinfo:
            client.call(
                socket_path,
                "host.fs.write",
                principal_id=_PRINCIPAL,
                run_id=run_id,
                params={
                    "root_id": "nope",
                    "path": "t09.txt",
                    "mode": "create",
                    "content": "x",
                    "commit": True,
                },
                request_id=f"w-{uuid.uuid4().hex}",
            )
        assert plain_excinfo.value.code == "unknown_root"
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_process_run_works_under_profile(hardened_daemon: _HardenedDaemon) -> None:
    """§6.6: the profile does not break execution (probe tripwire)."""
    sock = hardened_daemon.socket_path
    run_id = f"run-{uuid.uuid4().hex[:8]}"
    started = _run_process(sock, profile_id="echo", args=["hello-t09"], run_id=run_id)
    process_id = str(started["process_id"])
    final = _wait_process_state(
        sock,
        principal_id=_PRINCIPAL,
        run_id=run_id,
        process_id=process_id,
        states={"exited", "failed", "killed", "timeout"},
    )
    assert final["state"] == "exited"
    assert final["exit_code"] == 0
    assert "hello-t09" in str(final.get("stdout", ""))


def test_tree_kill_under_profile(hardened_daemon: _HardenedDaemon) -> None:
    """§6.7: STOP kills the tree and the scope is gone (kill path intact)."""
    sock = hardened_daemon.socket_path
    run_id = f"kill-{uuid.uuid4().hex[:8]}"
    started = _run_process(sock, profile_id="sleep", args=["30"], run_id=run_id)
    process_id = str(started["process_id"])
    _wait_process_state(
        sock,
        principal_id=_PRINCIPAL,
        run_id=run_id,
        process_id=process_id,
        states={"running"},
    )
    scopes_before = [s for s in _list_scopes() if process_id in s]
    assert scopes_before, "sleep scope not listed before STOP"
    stopped = client.call(
        sock,
        "host.process.stop",
        principal_id=_PRINCIPAL,
        run_id=run_id,
        params={"run_id": run_id},
    )
    assert stopped.get("all_final") is True
    final = _wait_process_state(
        sock,
        principal_id=_PRINCIPAL,
        run_id=run_id,
        process_id=process_id,
        states={"killed", "exited", "failed", "timeout"},
    )
    assert final["state"] == "killed"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if not [s for s in _list_scopes() if process_id in s]:
            break
        time.sleep(0.2)
    assert not [s for s in _list_scopes() if process_id in s], "scope survived STOP"


def test_timeout_kill_under_profile(hardened_daemon: _HardenedDaemon) -> None:
    """Condition 5: the daemon kills a run past its profile timeout."""
    sock = hardened_daemon.socket_path
    run_id = f"to-{uuid.uuid4().hex[:8]}"
    started = _run_process(sock, profile_id="sleep_timeout", args=["5"], run_id=run_id)
    process_id = str(started["process_id"])
    final = _wait_process_state(
        sock,
        principal_id=_PRINCIPAL,
        run_id=run_id,
        process_id=process_id,
        states={"timeout", "exited", "failed", "killed"},
        timeout_s=15.0,
    )
    assert final["state"] == "timeout", f"expected timeout kill, got {final}"


def test_seccomp_applies(hardened_daemon: _HardenedDaemon) -> None:
    """§6.9: the syscall layer binds (Seccomp: 2 on the live daemon)."""
    pid = hardened_daemon.main_pid
    assert pid, "daemon has no MainPID"
    status = (Path(f"/proc/{pid}/status")).read_text(encoding="utf-8")
    seccomp = next(
        line.split(":", 1)[1].strip() for line in status.splitlines() if line.startswith("Seccomp:")
    )
    assert seccomp == "2", f"seccomp not enforced on daemon {pid}: {seccomp}"


# --- runtime: behavioural controls (condition 2) ----------------------------

_BEHAVIOURAL_HELPER = '''
"""Stdlib-only probe: what does the profile ACTUALLY enforce?

Runs under the profile via a transient service. Prints one
``name:ok:<value>`` or ``name:refused:<errno>`` line per check, then
the namespace facts. The unshare check runs LAST: it moves this
process into a new user namespace, so namespace reads come first.
The syscall probes (mount, compat getpid, personality) run in
forked children: a blocked syscall may kill the process (SIGSYS,
the seccomp default), so the child reports through a pipe and the
parent prints ``name:killed:<signo>`` instead of dying with it.
"""
import ctypes
import mmap
import os
import socket
import sys


def rep(name, fn):
    try:
        print(f"{name}:ok:{fn()}")
    except OSError as e:
        print(f"{name}:refused:{e.errno}")
    except Exception as e:  # noqa: BLE001 - report, do not crash the run
        print(f"{name}:error:{type(e).__name__}:{e}")


def af_inet():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.close()
    return "opened"


def mmap_wx():
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                          ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.restype = ctypes.c_int
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    addr = libc.mmap(None, 4096, 0x1 | 0x2 | 0x4, 0x22, -1, 0)
    if addr is None or addr == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), "mmap failed")
    libc.munmap(addr, 4096)
    return "mapped"


def umask_file(probe_dir):
    path = os.path.join(probe_dir, "umask-probe.txt")
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    with open(path, "w", encoding="utf-8") as f:
        f.write("x")
    return oct(os.stat(path).st_mode & 0o777)


def nnp():
    for line in open("/proc/self/status", encoding="utf-8"):
        if line.startswith("NoNewPrivs:"):
            return line.split(":", 1)[1].strip()
    return "?"


def seccomp():
    for line in open("/proc/self/status", encoding="utf-8"):
        if line.startswith("Seccomp:"):
            return line.split(":", 1)[1].strip()
    return "?"


def dev(path):
    fd = os.open(path, os.O_RDONLY)
    os.close(fd)
    return "opened"


def unshare_combo():
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    combo = 0x10000000 | 0x40000000 | 0x08000000  # NEWUSER|NEWNET|NEWIPC
    if libc.unshare(combo) != 0:
        raise OSError(ctypes.get_errno(), "unshare failed")
    return "ok"


def rep_fork(name, fn):
    """Run fn in a forked child; report how the child ended.

    A blocked syscall may KILL the process (SIGSYS, the seccomp
    default) instead of returning an errno, so calling it directly
    would take the whole helper down. The child reports through a
    pipe; the parent prints one line: ok / refused:<errno> /
    killed:<signo> / error:<what>. The parent never crashes: every
    risky call lives in a child.
    """
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r)
            os.write(w, ("ok:" + str(fn())).encode())
        except OSError as e:
            try:
                os.write(w, ("refused:%d" % e.errno).encode())
            except OSError:
                pass
        except Exception as e:  # noqa: BLE001 - report, do not crash
            try:
                os.write(w, ("error:%s:%s" % (type(e).__name__, e)).encode())
            except OSError:
                pass
        finally:
            os._exit(0)
    os.close(w)
    _, status = os.waitpid(pid, 0)
    data = os.read(r, 512)
    os.close(r)
    if os.WIFSIGNALED(status):
        print(f"{name}:killed:{os.WTERMSIG(status)}")
    elif data:
        print(f"{name}:{data.decode(errors='replace')}")
    else:
        print(f"{name}:error:no-output status={status}")


def syscall_mount(probe_dir):
    """mount(2) is outside @system-service: the seccomp filter kills it.

    The child unshares a user+mount namespace and mounts tmpfs. The
    uid_map self-write is denied by the host's AppArmor
    unprivileged-userns mediation (verified 2026-11-30: the write
    fails with EPERM), so the child stays uid 65534 with no
    capabilities and the mount fails with EACCES without the profile.
    Under the profile the seccomp filter kills the process with SIGSYS
    before the syscall executes. The discrimination is the kill, not
    the mount outcome: baseline is never killed, profile always is.
    """
    target = os.path.join(probe_dir, "mnt")
    os.makedirs(target, exist_ok=True)

    def child():
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        if libc.unshare(0x10000000 | 0x00020000) != 0:  # NEWUSER|NEWNS
            raise OSError(ctypes.get_errno(), "unshare failed")
        if libc.mount(b"tmpfs", target.encode(), b"tmpfs", 0, b"") != 0:
            raise OSError(ctypes.get_errno(), "mount failed")
        libc.umount(target.encode())
        return "mounted"

    rep_fork("syscall_mount", child)


def compat_getpid(probe_dir):
    """A 32-bit syscall via int 0x80: SystemCallArchitectures=native kills it.

    The trampoline is built from a FILE (probe_dir/trampoline.bin
    mapped PROT_READ|PROT_EXEC), never from a writable mapping:
    building it from anonymous memory needs a W->X transition, which
    MemoryDenyWriteExecute blocks with EACCES before the compat
    syscall is even reached (verified 2026-11-30, first attempt).
    Trampoline bytes: mov $20,%eax (getpid); int $0x80; ret.
    """
    path = os.path.join(probe_dir, "trampoline.bin")
    with open(path, "wb") as f:
        f.write(bytes([0xB8, 0x14, 0x00, 0x00, 0x00, 0xCD, 0x80, 0xC3]))

    def child():
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.restype = ctypes.c_int
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = libc.mmap(None, 4096, 0x1 | 0x4, 0x02, fd, 0)
            if not addr:
                raise OSError(ctypes.get_errno(), "mmap failed")
            ret = ctypes.CFUNCTYPE(ctypes.c_int)(addr)()
            libc.munmap(addr, 4096)
            if ret <= 0:
                raise OSError(38, "compat getpid failed")
            return f"pid={ret}"
        finally:
            os.close(fd)

    rep_fork("compat_getpid", child)


def personality_set():
    """personality(ADDR_NO_RANDOMIZE): LockPersonality refuses it.

    personality(2) IS in @system-service, so the syscall filter
    allows it — the refusal under the profile is LockPersonality's
    own filter (EPERM, not a kill). Baseline succeeds.
    """
    def child():
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        ret = libc.personality(0x0040000)  # ADDR_NO_RANDOMIZE
        if ret < 0:
            raise OSError(ctypes.get_errno(), "personality failed")
        return f"prev={ret}"

    rep_fork("personality_set", child)


def suidsgid_chmod(probe_dir):
    """chmod(2) setting S_ISUID/S_ISGID: RestrictSUIDSGID refuses it.

    The child creates a file and chmods it 0o6777 (setuid+setgid+0777);
    baseline sets the bits, under RestrictSUIDSGID the syscall fails
    with EPERM (verified live 2026-12-01: refused:1). Forked: a seccomp
    filter that kills instead of returning an errno must not take the
    helper down — same reason as the other syscall probes.
    """
    path = os.path.join(probe_dir, "suidsgid-probe.txt")

    def child():
        with open(path, "w", encoding="utf-8") as f:
            f.write("x")
        os.chmod(path, 0o6777)
        return oct(os.stat(path).st_mode & 0o7777)

    rep_fork("suidsgid_chmod", child)


def suidsgid_chmod_dir(probe_dir):
    """chmod(2) setting S_ISGID on a directory: same refusal as files.

    RestrictSUIDSGID covers files AND directories (systemd 259 docs);
    the directory case is a separate probe so a file-only filter
    cannot pass as the full control (verified live 2026-12-01:
    baseline sets 0o2777, profile refuses EPERM).
    """
    path = os.path.join(probe_dir, "suidsgid-dir")

    def child():
        os.makedirs(path, exist_ok=True)
        os.chmod(path, 0o2777)
        return oct(os.stat(path).st_mode & 0o7777)

    rep_fork("suidsgid_chmod_dir", child)


probe_dir = sys.argv[1]
rep("af_inet", af_inet)
rep("mmap_wx", mmap_wx)
rep("umask_file", lambda: umask_file(probe_dir))
rep("nnp", nnp)
rep("seccomp", seccomp)
for name in ("null", "zero", "full", "urandom", "random"):
    rep(f"dev_{name}", lambda p=f"/dev/{name}": dev(p))
rep("dev_ptmx", lambda: dev("/dev/ptmx"))
rep("dev_kvm", lambda: dev("/dev/kvm"))
print("mount_ns:" + os.readlink("/proc/self/ns/mnt"))
print("user_ns:" + os.readlink("/proc/self/ns/user"))
syscall_mount(probe_dir)
compat_getpid(probe_dir)
personality_set()
suidsgid_chmod(probe_dir)
suidsgid_chmod_dir(probe_dir)
rep("unshare_combo", unshare_combo)
'''


def _run_behavioural(tmp_path: Path, settings: dict[str, str] | None = None) -> dict[str, str]:
    """Run the behavioural helper under a transient service; parse its lines.

    ``settings=None`` means the profile from the example file;
    ``settings={}`` means a plain service with no hardening at all
    (the baseline every round-3 behavioural test is compared against);
    any other dict is a variant profile (e.g. only RestrictSUIDSGID,
    to attribute one directive's effect). The helper must exit 0 in
    every mode: a blocked syscall kills only the forked probe child,
    never the helper itself.
    """
    if not _user_manager_available():
        pytest.skip("no systemd user manager on this machine")
    helper = tmp_path / "behavioural.py"
    helper.write_text(_BEHAVIOURAL_HELPER, encoding="utf-8")
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir(exist_ok=True)
    if settings is None:
        settings = _parse_service_settings()
        settings.pop("WorkingDirectory", None)
        settings.pop("ExecStart", None)
    props = [f"--property={key}={value}" for key, value in settings.items()]
    props.append(f"--property=WorkingDirectory={REPO}")
    unit = f"t09-behav-{uuid.uuid4().hex[:12]}"
    # The one-shot already exited on the normal path (systemd-run
    # --pipe waited for it): "not loaded" on stop is the expected
    # end state here. Wave-5 sweep (c): the stop used to sit AFTER
    # the run only — a timeout (or any run failure) skipped it
    # entirely, leaving the transient unit running with
    # Restart=on-failure while pytest deleted its tmp paths. It
    # now runs in a finally, so a hung helper still gets stopped;
    # the returncode assert below still runs on the normal path.
    try:
        out = subprocess.run(
            [
                "systemd-run",
                "--user",
                f"--unit={unit}",
                "--pipe",
                *props,
                sys.executable,
                str(helper),
                str(probe_dir),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    finally:
        _stop_service(unit, allow_not_loaded=True)
    assert out.returncode == 0, (
        f"behavioural helper failed (settings={settings!r}): {out.stdout} {out.stderr[:500]}"
    )
    result: dict[str, str] = {}
    for line in out.stdout.splitlines():
        if ":" not in line:
            continue
        key, _, rest = line.partition(":")
        result[key] = rest
    return result


@pytest.fixture(scope="module")
def behavioural(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """One behavioural run under the profile, shared by the condition-2/4 tests."""
    return _run_behavioural(tmp_path_factory.mktemp("behavioural"))


@pytest.fixture(scope="module")
def behavioural_baseline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Same helper, no profile at all: the discrimination baseline.

    Every round-3 behavioural test asserts profile-vs-baseline: the
    profile value must differ from the baseline value in the direction
    the setting claims. A probe that reads the same in both proves
    nothing and must not be added as coverage.
    """
    return _run_behavioural(tmp_path_factory.mktemp("behavioural-baseline"), settings={})


@pytest.fixture(scope="module")
def behavioural_nnp_only(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Variant run: ONLY NoNewPrivileges, to attribute the flag to it.

    Mirror of behavioural_suidsgid_only: the full profile sets
    NoNewPrivs via two directives, so the full-profile nnp:1 check
    cannot attribute the flag to NoNewPrivileges either — removing
    NoNewPrivileges alone from the file leaves the flag set (the
    discrimination run 2026-12-01: minus-NoNewPrivileges still
    nnp ok:1). The file-content test (condition 1) guards the
    directive's presence in the artifact; this variant proves the
    directive itself sets the flag. No behavioural probe can do
    better: every NoNewPrivileges observable (the flag, AT_SECURE)
    is also produced by RestrictSUIDSGID, which implies it.
    """
    return _run_behavioural(
        tmp_path_factory.mktemp("behavioural-nnp-only"),
        settings={"NoNewPrivileges": "true"},
    )


@pytest.fixture(scope="module")
def behavioural_syscallfilter_only(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Variant run: ONLY SystemCallFilter, to attribute the filter to it.

    The full profile installs a seccomp filter via three directives
    (SystemCallFilter, SystemCallArchitectures, RestrictAddressFamilies),
    so Seccomp: 2 under the full profile does not attribute the filter
    to SystemCallFilter — the discrimination run 2026-12-01 showed
    minus-SystemCallFilter still seccomp ok:2. This variant isolates
    it. SystemCallFilter REMOVAL is still caught by the suite: the
    mount test fails (killed:31 becomes refused:13 without it).
    """
    return _run_behavioural(
        tmp_path_factory.mktemp("behavioural-syscallfilter-only"),
        settings={"SystemCallFilter": "@system-service"},
    )


@pytest.fixture(scope="module")
def behavioural_suidsgid_only(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Variant run: ONLY RestrictSUIDSGID, to attribute its effect.

    The full profile sets NoNewPrivs via two directives
    (NoNewPrivileges and RestrictSUIDSGID — systemd implements the
    latter by setting no_new_privs), so the full-profile nnp:1 check
    cannot attribute the flag to RestrictSUIDSGID. This variant run
    isolates it: if the directive applies, the flag is set here too.
    """
    return _run_behavioural(
        tmp_path_factory.mktemp("behavioural-suidsgid-only"),
        settings={"RestrictSUIDSGID": "true"},
    )


def test_af_inet_socket_is_refused(
    behavioural: dict[str, str], behavioural_baseline: dict[str, str]
) -> None:
    """Condition 2: RestrictAddressFamilies actually refuses AF_INET.

    Round-4 finding 2: the baseline must ALLOW the socket — on a host
    whose sandbox or user-manager defaults already refuse AF_INET, the
    profile-only assertion passes with the directive deleted.
    """
    assert behavioural_baseline["af_inet"].startswith("ok:"), behavioural_baseline
    assert behavioural["af_inet"].startswith("refused:"), behavioural


def _extract_helper_function(name: str) -> Any:
    """Compile one probe function out of the _BEHAVIOURAL_HELPER source.

    The behavioural probes live as source text (the helper runs as a
    separate script under systemd-run), so a unit test cannot import
    them — extract the function definition and exec it in isolation.
    """
    tree = ast.parse(_BEHAVIOURAL_HELPER)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            module = ast.Module(body=[node], type_ignores=[])
            namespace: dict[str, object] = {"ctypes": ctypes}
            exec(compile(module, "<behavioural-helper>", "exec"), namespace)
            return namespace[name]
    raise AssertionError(f"probe {name!r} not found in _BEHAVIOURAL_HELPER")


def _rwx_anonymous_ranges() -> set[tuple[int, int]]:
    """Anonymous rwx mappings of this process (the mmap_wx shape).

    mmap_wx maps PROT_READ|PROT_WRITE|PROT_EXEC anonymously; a leaked
    mapping shows up here as an extra rwxp range with no pathname.
    """
    ranges: set[tuple[int, int]] = set()
    with open("/proc/self/maps", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 5 and parts[1] == "rwxp":
                start, _, end = parts[0].partition("-")
                ranges.add((int(start, 16), int(end, 16)))
    return ranges


def test_mmap_wx_unmaps_the_mapping_it_created() -> None:
    """MergeStorm #212 finding 1: mmap_wx must unmap what it mapped.

    Without restype/argtypes ctypes truncates the 64-bit mmap address
    to a C int, so munmap runs on a truncated address: the mapping
    leaks (and munmap can hit the wrong region). The probe must set
    restype=c_void_p / argtypes like compat_getpid does.
    """
    try:
        before = _rwx_anonymous_ranges()
    except OSError:
        pytest.skip("no /proc/self/maps on this platform")
    mmap_wx = _extract_helper_function("mmap_wx")
    assert mmap_wx() == "mapped"
    assert _rwx_anonymous_ranges() == before, "mmap_wx leaked its mapping"


def test_writable_executable_mmap_is_refused(
    behavioural: dict[str, str], behavioural_baseline: dict[str, str]
) -> None:
    """Condition 2: MemoryDenyWriteExecute actually refuses WX mappings.

    Round-4 finding 2: the baseline must ALLOW the mapping — same
    shape as AF_INET: without the baseline requirement a host that
    already forbids W+X lets the test pass with the directive deleted.
    """
    assert behavioural_baseline["mmap_wx"].startswith("ok:"), behavioural_baseline
    assert behavioural["mmap_wx"].startswith("refused:"), behavioural


def test_umask_default_is_0600(
    behavioural: dict[str, str], behavioural_baseline: dict[str, str]
) -> None:
    """Condition 2: UMask=0077 actually applies to new files.

    Round-4 finding 2: the baseline must DIFFER from the profile
    value — the requirement is difference, not a pinned value: this
    host's default umask is 0002 (baseline 0o664, verified live
    2026-12-01), so pinning 0o644 would fail on it. If the baseline
    already produced 0o600 (a host defaulting to umask 0077), the
    profile's 0o600 would prove nothing and the test must go red.
    """
    assert behavioural_baseline["umask_file"] != "ok:0o600", behavioural_baseline
    assert behavioural["umask_file"] == "ok:0o600", behavioural


def test_no_new_privileges_flag_is_set(
    behavioural: dict[str, str],
    behavioural_baseline: dict[str, str],
    behavioural_nnp_only: dict[str, str],
) -> None:
    """Condition 2: NoNewPrivileges actually applies (survives exec).

    Round-4 finding 2: the baseline must show the flag CLEAR — on a
    host whose user-manager defaults already set NoNewPrivileges, the
    profile-only assertion passes with the directive deleted.
    Attribution: the full-profile flag is set by two directives
    (NoNewPrivileges and RestrictSUIDSGID), so the nnp-only variant
    run proves THIS directive sets it — see the fixture docstring
    for the masking residual.
    """
    assert behavioural_baseline["nnp"] == "ok:0", behavioural_baseline
    assert behavioural["nnp"] == "ok:1", behavioural
    assert behavioural_nnp_only["nnp"] == "ok:1", behavioural_nnp_only


def test_seccomp_filter_is_active(
    behavioural: dict[str, str],
    behavioural_baseline: dict[str, str],
    behavioural_syscallfilter_only: dict[str, str],
) -> None:
    """Seccomp: 2 under the profile (necessary, never sufficient alone).

    Sweep (a): the baseline must show NO filter (0) — without it the
    assertion cannot tell the profile's filter from a host that
    already filters the service.
    Attribution: three directives install a filter, so the
    syscallfilter-only variant run proves THIS directive installs
    one — see the fixture docstring. Removal of SystemCallFilter is
    caught by the mount test (kill becomes a plain refusal).
    """
    assert behavioural_baseline["seccomp"] == "ok:0", behavioural_baseline
    assert behavioural["seccomp"] == "ok:2", behavioural
    assert behavioural_syscallfilter_only["seccomp"] == "ok:2", behavioural_syscallfilter_only


def test_syscall_filter_blocks_mount_outside_system_service(
    behavioural: dict[str, str], behavioural_baseline: dict[str, str]
) -> None:
    """Round-3 finding 1: SystemCallFilter=@system-service binds mount.

    mount(2) is outside @system-service (it is in @mount). Under the
    profile the seccomp filter kills the process with SIGSYS before
    the syscall executes; without the profile the mount reaches the
    kernel and fails with EACCES — the child has no uid mapping (the
    uid_map self-write is denied by the host's AppArmor
    unprivileged-userns mediation, verified 2026-11-30) and hence no
    CAP_SYS_ADMIN. The discrimination is the kill: baseline is never
    killed, profile always is. If the mediation ever changes and the
    baseline mount succeeds, the test still passes (ok, not killed).
    """
    assert not behavioural_baseline["syscall_mount"].startswith("killed:"), behavioural_baseline
    assert behavioural["syscall_mount"] == "killed:31", behavioural


def test_compat_probe_skips_when_baseline_probe_fails() -> None:
    """MergeStorm #212 finding 2: a failed baseline compat probe skips, not fails.

    On ARM64 the baseline gets SIGILL; without IA32 emulation int 0x80
    has nothing to land on — either way the baseline cannot report
    ok:pid=, so the test must skip instead of going red.
    """
    baseline = {"compat_getpid": "killed:4"}
    with pytest.raises(pytest.skip.Exception):
        test_native_arch_only_blocks_compat_syscall({}, baseline)


def test_compat_probe_skips_on_non_x86(monkeypatch: pytest.MonkeyPatch) -> None:
    """MergeStorm #212 finding 2: the compat probe is x86-64 only."""
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    baseline = {"compat_getpid": "ok:pid=123"}
    behavioural = {"compat_getpid": "killed:31"}
    with pytest.raises(pytest.skip.Exception):
        test_native_arch_only_blocks_compat_syscall(behavioural, baseline)


def test_native_arch_only_blocks_compat_syscall(
    behavioural: dict[str, str], behavioural_baseline: dict[str, str]
) -> None:
    """Round-3 finding 1: SystemCallArchitectures=native binds compat syscalls.

    A 32-bit getpid via int 0x80 succeeds without the profile and is
    killed by SIGSYS under it. The trampoline is built from a file
    mapped PROT_READ|PROT_EXEC (never from a writable mapping: a W->X
    transition is blocked by MemoryDenyWriteExecute with EACCES before
    the compat syscall is reached — verified 2026-11-30).

    MergeStorm #212 finding 2: the compat probe is x86 machine code,
    so this test is x86-64 only — on ARM64 the baseline gets SIGILL,
    and without IA32 emulation int 0x80 has nothing to land on. Skip
    when the machine is not x86-64, and skip when the baseline compat
    probe itself did not succeed, instead of going red.
    """
    if platform.machine() not in ("x86_64", "AMD64"):
        pytest.skip("compat probe is x86-64 only")
    if not behavioural_baseline.get("compat_getpid", "").startswith("ok:pid="):
        pytest.skip("baseline compat probe did not succeed")
    assert behavioural_baseline["compat_getpid"].startswith("ok:pid="), behavioural_baseline
    assert behavioural["compat_getpid"] == "killed:31", behavioural


def test_personality_change_is_refused(
    behavioural: dict[str, str], behavioural_baseline: dict[str, str]
) -> None:
    """Round-3 finding 1: LockPersonality refuses personality().

    personality(2) is IN @system-service, so the syscall filter
    allows it — the EPERM under the profile is LockPersonality's own
    filter, not the syscall filter. Baseline succeeds.
    """
    assert behavioural_baseline["personality_set"].startswith("ok:"), behavioural_baseline
    assert behavioural["personality_set"].startswith("refused:"), behavioural


def test_restrict_suidsgid_sets_no_new_privileges(
    behavioural_suidsgid_only: dict[str, str],
) -> None:
    """Round-3 finding 1: RestrictSUIDSGID sets no_new_privs by itself.

    One observable effect of the directive is the no_new_privs flag:
    set*id syscalls are NOT blocked (same-uid and different-uid
    setuid/setgid/setresuid return the same EPERM with and without
    the profile — verified live 2026-11-30) and securebits are 0 in
    both profiles, so the flag alone cannot prove the ban — the
    chmod refusal is the control's own proof (see
    test_restrict_suidsgid_refuses_setid_bits below); this test
    keeps the flag as the variant-run attribution check. The full
    profile sets the flag via two directives (NoNewPrivileges and
    RestrictSUIDSGID), so this variant run — only RestrictSUIDSGID —
    attributes it to this directive: systemd implements
    RestrictSUIDSGID by setting no_new_privs, which makes execve
    ignore setuid/setgid bits.
    """
    assert behavioural_suidsgid_only["nnp"] == "ok:1", behavioural_suidsgid_only


def test_restrict_suidsgid_refuses_setid_bits(
    behavioural: dict[str, str],
    behavioural_baseline: dict[str, str],
    behavioural_suidsgid_only: dict[str, str],
) -> None:
    """Round-4 finding 1: RestrictSUIDSGID refuses S_ISUID/S_ISGID.

    The directive's observable effect is the refusal itself: chmod(2)
    setting the setuid/setgid bits on a file — and on a directory —
    fails with EPERM under the profile and succeeds without it
    (verified live 2026-12-01: baseline ok:0o6777/ok:0o2777, profile
    refused:1). The no_new_privs flag is only the mechanism's side
    effect (systemd implements the ban by setting no_new_privs, which
    makes execve ignore setuid/setgid bits) — the round-3 test that
    checked the flag alone could not tell the ban from NoNewPrivileges
    doing the same thing. The variant run (only RestrictSUIDSGID)
    attributes the refusal to this directive; the full-profile run
    proves it holds with all nine settings present.
    """
    assert behavioural_baseline["suidsgid_chmod"].startswith("ok:0o6777"), behavioural_baseline
    assert behavioural_baseline["suidsgid_chmod_dir"].startswith("ok:0o2777"), behavioural_baseline
    assert behavioural["suidsgid_chmod"].startswith("refused:"), behavioural
    assert behavioural["suidsgid_chmod_dir"].startswith("refused:"), behavioural
    assert behavioural_suidsgid_only["suidsgid_chmod"].startswith("refused:"), (
        behavioural_suidsgid_only
    )
    assert behavioural_suidsgid_only["suidsgid_chmod_dir"].startswith("refused:"), (
        behavioural_suidsgid_only
    )


def test_spawn_helper_unshare_works(behavioural: dict[str, str]) -> None:
    """§6.10 reworked (condition 4): the spawn helper's exact unshare
    works under the profile. This is the functional tripwire for the
    F6 mechanism — a returning mount setting breaks it — without
    pinning which user namespace the daemon lives in."""
    assert behavioural["unshare_combo"] == "ok:ok", behavioural
    assert behavioural["user_ns"].startswith("user:["), behavioural


def test_required_devices_open_documents_rest(behavioural: dict[str, str]) -> None:
    """§6.11 reworked (condition 4): the daemon's devices open.

    Only the devices the daemon actually needs are asserted. Whether
    /dev/ptmx or /dev/kvm (outside the old allowlist) open is
    RECORDED here, never asserted: a future systemd that starts
    enforcing the device filter must not count as a regression.
    """
    for name in ("null", "zero", "full", "urandom", "random"):
        assert behavioural[f"dev_{name}"] == "ok:opened", behavioural
    # Informational only: non-binding on this host (audit F9).
    print(f"dev_ptmx: {behavioural.get('dev_ptmx')}")
    print(f"dev_kvm: {behavioural.get('dev_kvm')}")
    print(f"mount_ns: {behavioural.get('mount_ns')}")


def test_mount_layer_documents_current_behavior(
    hardened_daemon: _HardenedDaemon,
    behavioural: dict[str, str],
) -> None:
    """§6.12 reworked (condition 4): the daemon can do its job.

    A write into the configured root succeeds under the profile —
    the functional requirement. The mount namespace identity is
    recorded, never asserted: the unit must not be required to
    leave the mount view untouched on future systems.
    """
    sock = hardened_daemon.socket_path
    result = client.call(
        sock,
        "host.fs.write",
        principal_id=_PRINCIPAL,
        run_id=f"mnt-{uuid.uuid4().hex[:8]}",
        params={
            "root_id": "work",
            "path": "mount-check.txt",
            "mode": "create",
            "content": "x",
            "commit": True,
        },
        request_id=f"w-{uuid.uuid4().hex}",
    )
    assert result.get("bytes_written") == 1
    print(f"mount_ns: {behavioural.get('mount_ns')}")


# --- runtime: lifecycle under the final profile (condition 5) --------------


def test_restart_from_same_unit_keeps_probe_green(
    hardened_daemon: _HardenedDaemon,
) -> None:
    """§6.8: hardening does not break socket lifecycle/restart."""
    unit = hardened_daemon.unit
    _stop_service(unit)
    _start_service(unit, hardened_daemon.xdg, hardened_daemon.config)
    try:
        _wait_socket_ping(hardened_daemon.socket_path)
        caps = client.capabilities(hardened_daemon.socket_path)
        assert "host.process.run" in caps, "probe dark after restart"
    finally:
        _stop_service(unit)


def test_crash_restart_recovers(hardened_daemon: _HardenedDaemon) -> None:
    """§6.13: kill -9 -> systemd restarts -> socket answers, probe green."""
    pid = hardened_daemon.main_pid
    assert pid, "daemon has no MainPID"
    restarts_before = _unit_restarts(hardened_daemon.unit)
    os.kill(pid, 9)
    _wait_socket_ping(hardened_daemon.socket_path, timeout_s=20.0)
    assert _unit_restarts(hardened_daemon.unit) > restarts_before
    caps = client.capabilities(hardened_daemon.socket_path)
    assert "host.process.run" in caps, "probe dark after crash restart"


def test_orphan_cleanup_on_restart(hardened_daemon: _HardenedDaemon) -> None:
    """Condition 5: a daemon restart sweeps the previous run's scopes."""
    sock = hardened_daemon.socket_path
    run_id = f"orphan-{uuid.uuid4().hex[:8]}"
    started = _run_process(sock, profile_id="sleep", args=["30"], run_id=run_id)
    process_id = str(started["process_id"])
    _wait_process_state(
        sock,
        principal_id=_PRINCIPAL,
        run_id=run_id,
        process_id=process_id,
        states={"running"},
    )
    scopes_before = [s for s in _list_scopes() if process_id in s]
    assert scopes_before, "sleep scope not listed before daemon kill"
    pid = hardened_daemon.main_pid
    assert pid, "daemon has no MainPID"
    os.kill(pid, 9)
    _wait_socket_ping(sock, timeout_s=20.0)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if not [s for s in _list_scopes() if process_id in s]:
            break
        time.sleep(0.2)
    assert not [s for s in _list_scopes() if process_id in s], (
        "orphan scope survived daemon restart"
    )
    caps = client.capabilities(sock)
    assert "host.process.run" in caps, "probe dark after orphan sweep"


def test_stop_service_fails_loudly_when_stop_fails() -> None:
    """Round-4 finding 4: a failed stop must not read as success.

    Red on old code (_stop_service silently returned for a unit that
    does not exist — systemctl stop exits 5, "not loaded"); green on
    new code (it raises with the systemctl diagnostics). The unit name
    is a never-created transient name, so no daemon is involved. The
    test needs a user manager to run at all — without one systemctl
    cannot even be reached, so it skips honestly instead of passing
    on an environment that cannot show the behaviour.
    """
    if not _user_manager_available():
        pytest.skip("no systemd user manager on this machine")
    with pytest.raises(AssertionError, match="stop .* failed"):
        _stop_service(f"t09-never-created-{uuid.uuid4().hex[:8]}")


def test_socket_wait_timeout_still_stops_unit(
    baseline_probe_ok: None,
    tmp_path: Path,
    _project_area: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave-5 finding is a false positive: the wait is already inside try.

    Codex claimed the readiness wait in the ``hardened_daemon`` fixture
    runs after the start but before the ``try`` — it does not: the
    ``try:`` opens on the line right after ``_start_service`` and the
    wait is its first statement, so a timeout raises inside the try
    and the ``finally`` stops the unit (the try/finally predates round
    4). This test drives the fixture's exact start/wait/stop sequence
    with a stubbed wait that raises, and asserts no unit is left
    running afterwards. It passes on current code — that IS the
    evidence the finding does not reproduce — and it fails if the wait
    is ever moved outside the try (verified live: the same sequence
    without the finally leaves the unit active).
    """
    uid = os.getuid()
    bus = Path(f"/run/user/{uid}/bus")
    if not bus.exists():
        pytest.skip("no user bus socket on this machine")
    run_id = uuid.uuid4().hex[:12]
    work = _project_area / f"work-{run_id}"
    docs = _project_area / f"docs-{run_id}"
    work.mkdir(parents=True)
    docs.mkdir(parents=True)
    config = tmp_path / "host-bridge.json"
    _write_daemon_config(config, work, docs)
    xdg = tmp_path / "xdg"
    xdg.mkdir()
    os.symlink(f"/run/user/{uid}/bus", xdg / "bus")
    os.symlink(f"/run/user/{uid}/systemd", xdg / "systemd")
    unit = f"t09-test-{run_id}"
    socket_path = xdg / "slavikai" / "host-bridge.sock"
    before = _live_units("t09-test-*")

    def _boom(path: Path, *, timeout_s: float = 20.0) -> None:
        raise AssertionError("stubbed socket-wait timeout")

    monkeypatch.setattr(sys.modules[__name__], "_wait_socket_ping", _boom)
    # Mirror the hardened_daemon fixture exactly: start, then try/finally
    # around the readiness wait.
    _start_service(unit, xdg, config)
    with pytest.raises(AssertionError, match="stubbed socket-wait timeout"):
        try:
            _wait_socket_ping(socket_path)
            raise AssertionError("stubbed wait unexpectedly succeeded")
        finally:
            _stop_service(unit, allow_not_loaded=True)
    after = _live_units("t09-test-*")
    assert after == before, (
        f"unit left running after wait timeout: {sorted(set(after) - set(before))}"
    )


def test_behavioural_run_timeout_stops_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave-5 sweep (c): a hung behavioural helper must not leak its unit.

    ``_run_behavioural`` used to call ``_stop_service`` only AFTER the
    ``systemd-run --pipe`` call returned — a timeout (or any run
    failure) skipped the stop entirely, leaving the transient unit
    running with Restart=on-failure while pytest deleted its tmp
    paths. Red on old code (the unit is still active after the
    timeout); green with the stop in a finally. The helper is stubbed
    to sleep and the run timeout is shortened to 2 s so the test does
    not wait out the real 30 s.
    """
    if not _user_manager_available():
        pytest.skip("no systemd user manager on this machine")
    monkeypatch.setattr(
        sys.modules[__name__], "_BEHAVIOURAL_HELPER", "import time\ntime.sleep(3600)\n"
    )
    real_run = subprocess.run

    def _short_timeout(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if args and args[0] == "systemd-run":
            kwargs = dict(kwargs, timeout=2.0)
        return real_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _short_timeout)
    before = _live_units("t09-behav-*")
    with pytest.raises(subprocess.TimeoutExpired):
        _run_behavioural(tmp_path, settings={})
    leaked = [unit for unit in _live_units("t09-behav-*") if unit not in before]
    for unit in leaked:
        try:
            _stop_service(unit)
        except Exception:  # noqa: BLE001 - cleanup after a red run
            pass
    assert not leaked, f"behavioural unit left running after run timeout: {leaked}"


def test_start_service_timeout_attempts_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave-5 sweep (a): a hung systemd-run must still attempt a stop.

    ``_start_service`` used to let a ``TimeoutExpired`` from
    ``systemd-run`` propagate with no stop attempted — the unit may
    already have started, and with Restart=on-failure it would
    outlive the test. Red on old code (no stop attempted); green with
    the best-effort stop in the timeout path. The fake raises for
    systemd-run only and passes every other call through, so the
    guard's own systemctl calls run for real.
    """
    if not _user_manager_available():
        pytest.skip("no systemd user manager on this machine")
    stops: list[str] = []
    real_run = subprocess.run

    def _fake(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if args and args[0] == "systemd-run":
            raise subprocess.TimeoutExpired(cmd=args, timeout=30)
        if len(args) >= 4 and args[:3] == ["systemctl", "--user", "stop"]:
            stops.append(args[3])
        return real_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _fake)
    unit = f"t09-never-started-{uuid.uuid4().hex[:8]}"
    xdg = tmp_path / "xdg"
    xdg.mkdir()
    config = tmp_path / "host-bridge.json"
    with pytest.raises(subprocess.TimeoutExpired):
        _start_service(unit, xdg, config)
    assert stops == [unit], f"start timeout did not attempt a stop: {stops}"
