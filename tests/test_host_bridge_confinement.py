"""Worker confinement + broker contract (E03-T11 split, slice 1).

Design: docs/refinement/e03-t11-daemon-fs-boundary-design.md §5/§9.1.
Confinement+broker are default-on since the §9.3 owner-live proof;
opting out is explicit (``=disabled``). The
real-Landlock integration runs in a subprocess against isolated tmp
roots/socket/home — never against the owner's live session.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from host_bridge import client
from host_bridge.__main__ import main
from host_bridge.broker import (
    BrokerError,
    BrokerHandleRegistry,
    HandleKind,
    reconcile_live_handles,
    validate_broker_request,
)
from host_bridge.confinement import (
    CONFINEMENT_ENV_VAR,
    ConfinementError,
    ConfinementState,
    apply_worker_confinement,
    audit_single_thread,
    build_grant_matrix,
    landlock_abi,
    parse_confinement_env,
)
from host_bridge.daemon import BridgeConfigError, HostBridgeDaemon
from host_bridge.fs import CONFIG_ENV_VAR, HostFsService, Root, RootsRegistry, load_registry
from host_bridge.process import HostProcessService

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NAMESPACE = "abc123def456"
_UNIT = f"slavikai-bridge-{_NAMESPACE}-proc-1.scope"


def _registry(tmp_path: Path, **overrides: object) -> RootsRegistry:
    home = tmp_path / "home"
    rw_root = home / "Project" / "ws"
    ro_root = home / "Documents" / "docs"
    for path in (rw_root, ro_root, home / ".ssh"):
        path.mkdir(parents=True, exist_ok=True)
    socket_dir = tmp_path / "run" / "slavikai"
    socket_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, object] = {
        "roots": (
            Root(id="ws", path=rw_root, mode="rw"),
            Root(id="docs", path=ro_root, mode="ro"),
        ),
        "write_excluded": (rw_root / "secret",),
        "home": home,
        "config_path": home / ".config" / "slavikai" / "host-bridge.json",
        "socket_dir": socket_dir,
    }
    kwargs.update(overrides)
    return RootsRegistry(**kwargs)  # type: ignore[arg-type]


# --- grant matrix -------------------------------------------------------


def test_grant_matrix_is_exactly_the_worker_surface(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    grants = build_grant_matrix(registry)
    by_kind: dict[str, list] = {}
    for grant in grants:
        by_kind.setdefault(grant.kind, []).append(grant)
    assert sorted(by_kind) == ["proc", "root", "socket_dir", "trash"]
    assert len(by_kind["root"]) == 2
    assert len(by_kind["socket_dir"]) == 1
    assert len(by_kind["trash"]) == 1
    assert len(by_kind["proc"]) == 3

    rw, ro = by_kind["root"]
    assert rw.access == frozenset(
        {
            "read_file",
            "read_dir",
            "write_file",
            "remove_dir",
            "remove_file",
            "make_dir",
            "make_reg",
            # make_* node rights: Landlock requires the matching
            # MAKE_* right to rename an existing symlink/fifo/socket
            # inside the grant (move/delete must keep working).
            "make_char",
            "make_sock",
            "make_fifo",
            "make_block",
            "make_sym",
            "refer",
            "truncate",
        }
    )
    assert ro.access == frozenset({"read_file", "read_dir"})
    assert by_kind["trash"][0].path == registry.home / ".local" / "share" / "Trash"
    proc_names = {grant.path.name for grant in by_kind["proc"]}
    assert proc_names == {"mountinfo", "meminfo", "uptime"}
    for grant in by_kind["proc"]:
        assert grant.access == frozenset({"read_file"})

    # Nothing beyond §5.1 anywhere in the matrix: no exec, no
    # session-socket or cgroup surface, no config/home. (make_*
    # node rights on rw grants are rename-of-existing rights, see
    # _READ_WRITE; ro/proc grants must not carry them.)
    forbidden = {"execute", "ioctl_dev", "resolve_unix"}
    node_rights = {"make_char", "make_sock", "make_fifo", "make_block", "make_sym"}
    for grant in grants:
        assert not (grant.access & forbidden), grant
        if grant.kind == "proc" or grant.access == frozenset({"read_file", "read_dir"}):
            assert not (grant.access & node_rights), grant
        assert grant.path != registry.home
        assert grant.path != registry.config_path
        assert ".ssh" not in grant.path.parts
        assert "cgroup" not in grant.path.parts


def test_grant_matrix_write_excluded_is_programmatic_layer(tmp_path: Path) -> None:
    # Landlock unions only: a write-excluded prefix inside a granted
    # root is NOT carved out of the matrix. fs.py enforces it above
    # the matrix; the residual is documented, not hidden.
    registry = _registry(tmp_path)
    grants = build_grant_matrix(registry)
    root_grant = next(g for g in grants if g.kind == "root" and g.path.name == "ws")
    assert "write_file" in root_grant.access
    assert all("secret" not in grant.path.parts for grant in grants)


def test_grant_matrix_requires_socket_dir(tmp_path: Path) -> None:
    registry = _registry(tmp_path, socket_dir=None)
    with pytest.raises(ConfinementError, match="socket directory"):
        build_grant_matrix(registry)


# --- default-on / opt-out parsing ---------------------------------------


def test_parse_confinement_env() -> None:
    # Default-on (§9.3 proven 2026-12-19/20): unset means enforced.
    assert parse_confinement_env({}) is True
    assert parse_confinement_env({CONFINEMENT_ENV_VAR: "disabled"}) is False
    assert parse_confinement_env({CONFINEMENT_ENV_VAR: "enforced"}) is True
    for bad in ("1", "true", "yes", "", "ENFORCED", "on"):
        with pytest.raises(BridgeConfigError, match=CONFINEMENT_ENV_VAR):
            parse_confinement_env({CONFINEMENT_ENV_VAR: bad})


# --- fail-closed discipline --------------------------------------------


def test_thread_audit_refuses_neighbour_threads() -> None:
    release = threading.Event()
    neighbour = threading.Thread(target=release.wait, daemon=True)
    neighbour.start()
    try:
        with pytest.raises(ConfinementError, match="exactly one live thread"):
            audit_single_thread()
    finally:
        release.set()
        neighbour.join(timeout=2.0)


def test_unavailable_landlock_is_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import host_bridge.confinement as confinement

    monkeypatch.setattr(confinement, "audit_single_thread", lambda: None)
    monkeypatch.setattr(confinement, "landlock_abi", lambda: None)
    with pytest.raises(ConfinementError, match="Landlock is unavailable"):
        apply_worker_confinement(_registry(tmp_path))


def test_unavailable_seccomp_is_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import host_bridge.confinement as confinement

    monkeypatch.setattr(confinement, "audit_single_thread", lambda: None)
    monkeypatch.setattr(confinement, "landlock_abi", lambda: 8)
    monkeypatch.setattr(confinement, "_load_worker_seccomp", lambda: False)
    with pytest.raises(ConfinementError, match="seccomp ban"):
        apply_worker_confinement(_registry(tmp_path))


def test_every_denied_syscall_resolves_or_has_fallback_number() -> None:
    """No denied name may be silently skipped (Codex P1, PR #413).

    Names an older libseccomp cannot resolve (setxattrat and friends)
    must carry a raw-number fallback, in both the worker and the
    spawn-helper filters; anything else would leave the syscall
    allowed under the default-ALLOW filter on a newer kernel.
    """
    import ctypes

    import host_bridge.confinement as confinement
    import host_bridge.spawn_helper as spawn_helper

    lib = confinement._load_libseccomp()
    if lib is None:
        pytest.skip("libseccomp unavailable on this host")
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    for denied, fallback in (
        (confinement._DENIED_SYSCALLS, confinement._FALLBACK_SYSCALL_NUMBERS),
        (spawn_helper._DENIED_SYSCALLS, spawn_helper._FALLBACK_SYSCALL_NUMBERS),
    ):
        for name in denied:
            number = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            assert number >= 0 or name in fallback, name


# --- registry / main wiring --------------------------------------------


def test_load_registry_reports_process_profiles_presence(tmp_path: Path) -> None:
    home = tmp_path / "home"
    root = home / "Project" / "ws"
    root.mkdir(parents=True)
    config = tmp_path / "host-bridge.json"
    config.write_text(
        json.dumps(
            {
                "roots": [{"id": "ws", "path": str(root), "mode": "rw"}],
                "process_profiles": [{"id": "p"}],
            }
        ),
        encoding="utf-8",
    )
    registry = load_registry(env={"SLAVIK_HOST_BRIDGE_CONFIG": str(config)}, home=home)
    assert registry.has_process_profiles is True

    config.write_text(
        json.dumps({"roots": [{"id": "ws", "path": str(root), "mode": "rw"}]}),
        encoding="utf-8",
    )
    registry = load_registry(env={"SLAVIK_HOST_BRIDGE_CONFIG": str(config)}, home=home)
    assert registry.has_process_profiles is False


def _main_with_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: RootsRegistry,
    env_value: str,
) -> int:
    import host_bridge.__main__ as entry

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir(exist_ok=True)
    monkeypatch.setenv(CONFINEMENT_ENV_VAR, env_value)
    # Broker is default-on too; these refusal tests exercise the
    # explicit broker opt-out path, so disable it explicitly.
    monkeypatch.setenv("SLAVIK_HOST_BRIDGE_BROKER", "disabled")
    monkeypatch.setattr(entry, "load_registry", lambda **kwargs: registry)
    return main()


def test_main_refuses_confinement_with_process_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _registry(tmp_path, has_process_profiles=True)
    assert _main_with_registry(tmp_path, monkeypatch, registry, "enforced") == 2


def test_main_refuses_confinement_with_desktop_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _registry(tmp_path, desktop_raw={"binary": "/bin/true"})
    assert _main_with_registry(tmp_path, monkeypatch, registry, "enforced") == 2


def test_main_refuses_invalid_confinement_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _registry(tmp_path)
    assert _main_with_registry(tmp_path, monkeypatch, registry, "yes") == 2


def test_main_default_on_refuses_when_broker_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Both flags unset = confinement+broker default-on. No broker
    # socket exists in the isolated runtime dir, so startup refuses
    # typed (fail-closed) instead of serving unconfined.
    import host_bridge.__main__ as entry

    registry = _registry(tmp_path, has_process_profiles=True)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir(exist_ok=True)
    monkeypatch.delenv(CONFINEMENT_ENV_VAR, raising=False)
    monkeypatch.delenv("SLAVIK_HOST_BRIDGE_BROKER", raising=False)
    monkeypatch.setattr(entry, "load_registry", lambda **kwargs: registry)
    assert main() == 2
    assert "broker" in capsys.readouterr().err


def test_main_explicit_opt_out_reaches_daemon_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both flags explicitly disabled: main() must get past the
    # confinement/broker gates (daemon construction is stubbed to a
    # typed refusal so the test never serves).
    import host_bridge.__main__ as entry

    registry = _registry(tmp_path, has_process_profiles=True)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir(exist_ok=True)
    monkeypatch.setenv(CONFINEMENT_ENV_VAR, "disabled")
    monkeypatch.setenv("SLAVIK_HOST_BRIDGE_BROKER", "disabled")
    monkeypatch.setattr(entry, "load_registry", lambda **kwargs: registry)
    seen: dict[str, object] = {}

    class _StubDaemon:
        def __init__(self, *args: object, **kwargs: object) -> None:
            seen.update(kwargs)
            raise BridgeConfigError("stub: construction reached")

    monkeypatch.setattr(entry, "HostBridgeDaemon", _StubDaemon)
    assert main() == 2
    assert seen["worker_confinement"] is False
    assert seen["broker_client"] is None


def test_daemon_refuses_confinement_with_desktop_service(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    fs_service = HostFsService(registry)
    process_service = HostProcessService(
        fs_service,
        registry,
        runtime_dir=tmp_path / "run" / "slavikai",
        autostart_reaper=False,
    )

    class _FakeDesktop:
        def bind_effect_emitter(self, emitter: object) -> None:
            pass

    try:
        with pytest.raises(BridgeConfigError, match="broker not enabled"):
            HostBridgeDaemon(
                tmp_path / "run" / "slavikai" / "host-bridge.sock",
                fs_service=fs_service,
                process_service=process_service,
                desktop_service=_FakeDesktop(),  # type: ignore[arg-type]
                worker_confinement=True,
            )
    finally:
        process_service.shutdown()


# --- capabilities honesty ----------------------------------------------


def _capabilities(tmp_path: Path, *, confinement: bool) -> dict[str, object]:
    registry = _registry(tmp_path)
    fs_service = HostFsService(registry)
    process_service = HostProcessService(
        fs_service,
        registry,
        runtime_dir=tmp_path / "run" / "slavikai",
        autostart_reaper=not confinement,
    )
    socket_path = tmp_path / "run" / "slavikai" / "host-bridge.sock"
    daemon = HostBridgeDaemon(
        socket_path,
        fs_service=fs_service,
        process_service=process_service,
        worker_confinement=confinement,
        confinement_apply_fn=lambda registry, socket_dir: ConfinementState(abi=8, grants=()),
    )
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        return client.call(socket_path, "bridge.capabilities")
    finally:
        daemon.shutdown()
        thread.join(timeout=2.0)


def test_capabilities_report_confinement_disabled_when_opted_out(tmp_path: Path) -> None:
    result = _capabilities(tmp_path, confinement=False)
    assert result["confinement"] == "disabled"


def test_capabilities_report_confinement_enforced_after_restrict(
    tmp_path: Path,
) -> None:
    result = _capabilities(tmp_path, confinement=True)
    assert result["confinement"] == "enforced"


def test_reaper_autostart_default_and_deferred(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    fs_service = HostFsService(registry)
    deferred = HostProcessService(
        fs_service,
        registry,
        runtime_dir=tmp_path / "run" / "slavikai",
        autostart_reaper=False,
    )
    try:
        assert deferred._reaper_started is False
        deferred.start_reaper()
        deferred.start_reaper()  # idempotent
        assert deferred._reaper_started is True
    finally:
        deferred.shutdown()


# --- broker protocol contract ------------------------------------------


def _request(capability: str, params: dict[str, object]) -> dict[str, object]:
    return {
        "version": 1,
        "request_id": "req-1",
        "capability": capability,
        "params": params,
    }


def _validate(payload: object, **kwargs: object):  # type: ignore[no-untyped-def]
    kwargs.setdefault("unit_namespace", _NAMESPACE)
    return validate_broker_request(payload, **kwargs)  # type: ignore[arg-type]


def test_broker_accepts_closed_capabilities() -> None:
    pinned = "a" * 64
    req = _validate(
        _request("broker.cul_spawn", {"expected_sha256": pinned, "run_id": "r"}),
        pinned_cul_sha256=pinned,
    )
    assert req.capability == "broker.cul_spawn"
    _validate(_request("broker.cul_stdio", {"handle_id": "h", "generation": 1, "payload": {}}))
    _validate(_request("broker.gdbus", {"command": "indicator_state"}))
    _validate(
        _request(
            "broker.gdbus",
            {"command": "atspi_role", "object_ref": ":1.42/org/a11y/atspi/accessible/1"},
        )
    )
    _validate(
        _request(
            "broker.process_spawn",
            {
                "profile_id": "p",
                "slot_values": ["x"],
                "process_id": "a" * 32,
                "timeout_s": 5,
            },
        ),
        known_profile_ids={"p"},
    )
    _validate(_request("broker.systemctl", {"operation": "list_bridge_scopes"}))
    _validate(
        _request(
            "broker.systemctl",
            {"operation": "kill_scope", "unit_name": _UNIT, "signal": "SIGKILL"},
        )
    )
    _validate(_request("broker.cgroup_kill", {"unit_name": _UNIT}))
    _validate(_request("broker.handle_stop", {"handle_id": "h", "generation": 2}))
    _validate(_request("broker.live_handles", {}))
    _validate(_request("broker.hello", {}))
    _validate(_request("broker.process_probe", {}))


@pytest.mark.parametrize(
    "payload",
    [
        # argv/env/path are inexpressible: unknown fields anywhere.
        _request("broker.cul_spawn", {"expected_sha256": "a" * 64, "argv": ["/bin/sh"]}),
        _request("broker.cul_spawn", {"expected_sha256": "a" * 64, "path": "/bin/true"}),
        _request("broker.process_spawn", {"profile_id": "p", "env": {"X": "y"}}),
        {**_request("broker.live_handles", {}), "argv": []},
        # Free-form gdbus/systemctl destinations are not expressible.
        _request("broker.gdbus", {"command": "org.freedesktop.DBus.ListNames"}),
        _request("broker.gdbus", {"command": "atspi_role", "object_ref": "/etc/passwd"}),
        _request("broker.gdbus", {"command": "indicator_state", "object_ref": ":1.2/a"}),
        _request("broker.systemctl", {"operation": "poweroff"}),
        _request(
            "broker.systemctl",
            {"operation": "kill_scope", "unit_name": _UNIT, "signal": "SIGUSR1"},
        ),
        # Units outside this daemon's namespace.
        _request("broker.cgroup_kill", {"unit_name": "slavikai-bridge-other-x.scope"}),
        _request("broker.cgroup_kill", {"unit_name": "user@1000.service"}),
        _request(
            "broker.systemctl",
            {"operation": "show_control_group", "unit_name": "../" + _UNIT},
        ),
        # Hash/profile must be pinned/known, generations positive.
        _request("broker.cul_spawn", {"expected_sha256": "not-a-hash"}),
        _request("broker.process_spawn", {"profile_id": "unknown"}),
        _request("broker.handle_stop", {"handle_id": "h", "generation": 0}),
        _request("broker.handle_stop", {"handle_id": "h", "generation": True}),
        _request("broker.unknown", {}),
        {"version": 2, "request_id": "r", "capability": "broker.live_handles", "params": {}},
        {"version": 1, "capability": "broker.live_handles", "params": {}},
        "not-an-object",
    ],
)
def test_broker_rejects_outside_the_closed_contract(payload: object) -> None:
    with pytest.raises(BrokerError):
        _validate(payload, pinned_cul_sha256="a" * 64, known_profile_ids={"p"})


def test_broker_cul_spawn_pinned_hash_mismatch() -> None:
    with pytest.raises(BrokerError) as excinfo:
        _validate(
            _request("broker.cul_spawn", {"expected_sha256": "b" * 64}),
            pinned_cul_sha256="a" * 64,
        )
    assert excinfo.value.code == "pinned_hash_mismatch"


def test_broker_handle_generation_binding_and_idempotent_stop() -> None:
    registry = BrokerHandleRegistry()
    first = registry.register(HandleKind.CUL, principal_id="owner", run_id="run-1")
    assert first.generation == 1
    # A second live backend for the same binding is refused.
    with pytest.raises(BrokerError) as excinfo:
        registry.register(HandleKind.CUL, principal_id="owner", run_id="run-1")
    assert excinfo.value.code == "handle_conflict"

    outcome = registry.stop(first.handle_id, first.generation)
    assert outcome.already_stopped is False
    again = registry.stop(first.handle_id, first.generation)
    assert again.already_stopped is True
    # STOP requested is not settlement confirmed (§5.2): the handle
    # stays live for reconciliation until confirm_stopped.
    assert len(registry.live_handles()) == 1
    registry.confirm_stopped(first.handle_id)
    assert registry.live_handles() == ()

    second = registry.register(HandleKind.CUL, principal_id="owner", run_id="run-1")
    assert second.generation == 2
    # A stale STOP from the first incarnation must not kill the second.
    with pytest.raises(BrokerError) as excinfo:
        registry.stop(second.handle_id, first.generation)
    assert excinfo.value.code == "stale_generation"
    assert len(registry.live_handles()) == 1
    with pytest.raises(BrokerError) as excinfo:
        registry.stop("nope", 1)
    assert excinfo.value.code == "unknown_handle"


def test_broker_registry_concurrent_register_conflict_is_atomic() -> None:
    # Parallel register for one binding: exactly one wins, the rest
    # get the typed conflict (check-then-act under the registry lock).
    import threading

    registry = BrokerHandleRegistry()
    outcomes: list[str] = []
    barrier = threading.Barrier(8)

    def _register() -> None:
        barrier.wait(timeout=5.0)
        try:
            registry.register(HandleKind.CUL, principal_id="owner", run_id="run-1")
            outcomes.append("ok")
        except BrokerError as exc:
            outcomes.append(exc.code)

    threads = [threading.Thread(target=_register) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
    assert outcomes.count("ok") == 1
    assert outcomes.count("handle_conflict") == 7
    assert len(registry.live_handles()) == 1


def test_broker_validation_typed_rejections_for_hostile_shapes() -> None:
    # Deeply nested payload: RecursionError must surface as a typed
    # rejection, not crash validation.
    deep: dict[str, object] = {}
    cursor = deep
    for _ in range(50000):
        nxt: dict[str, object] = {}
        cursor["x"] = nxt
        cursor = nxt
    with pytest.raises(BrokerError):
        validate_broker_request(
            {
                "version": 1,
                "request_id": "r-deep",
                "capability": "broker.cul_stdio",
                "params": {"handle_id": "h1", "generation": 1, "payload": deep},
            },
            unit_namespace="test",
        )
    # Non-mapping live entries are typed malformed_handle.
    with pytest.raises(BrokerError) as excinfo:
        reconcile_live_handles(["nope"], known_bindings=set())  # type: ignore[list-item]
    assert excinfo.value.code == "malformed_handle"
    # A plain-string kind coerces to the enum and still conflicts;
    # an unknown kind is a typed refusal.
    registry = BrokerHandleRegistry()
    registry.register(HandleKind.CUL, principal_id="owner", run_id="run-1")
    with pytest.raises(BrokerError) as excinfo:
        registry.register("cul", principal_id="owner", run_id="run-1")  # type: ignore[arg-type]
    assert excinfo.value.code == "handle_conflict"
    with pytest.raises(BrokerError) as excinfo:
        registry.register("nope")  # type: ignore[arg-type]
    assert excinfo.value.code == "invalid_handle_kind"


def test_broker_live_handles_reconciliation_plan() -> None:
    registry = BrokerHandleRegistry()
    known = registry.register(HandleKind.CUL, principal_id="owner", run_id="run-1")
    unknown = registry.register(HandleKind.PROCESS, principal_id="owner", run_id="run-9")
    unbound = registry.register(HandleKind.PROCESS)
    actions = reconcile_live_handles(registry.live_handles(), known_bindings={("owner", "run-1")})
    by_id = {action.handle_id: action for action in actions}
    assert by_id[known.handle_id].action == "restore"
    assert by_id[unknown.handle_id].action == "terminate"
    assert by_id[unbound.handle_id].action == "terminate"
    with pytest.raises(BrokerError, match="handle_id"):
        reconcile_live_handles([{"generation": 1}], known_bindings=set())


# --- real Landlock integration (subprocess, isolated) -------------------

_CHILD_SCRIPT = r"""
import json, os, socket, sys, threading
from pathlib import Path

tmp = Path(sys.argv[1])
home = tmp / "home"
root = home / "Project" / "ws"
ro_root = home / "Documents" / "docs"
config = home / ".config" / "slavikai" / "host-bridge.json"
sock_dir = tmp / "run" / "slavikai"

# Session-like unix socket outside the matrix, listening pre-restrict.
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(str(tmp / "session.sock"))
srv.listen(1)
dgram = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
dgram.bind(str(tmp / "session-dgram.sock"))
# Existing node types inside the rw root: rename must keep working.
os.symlink("hello.txt", root / "link.txt")
os.mkfifo(root / "pipe")

from host_bridge.confinement import apply_worker_confinement
from host_bridge.fs import CancelToken, HostFsService, Root, RootsRegistry
from host_bridge.protocol import BridgeRequest

registry = RootsRegistry(
    roots=(Root(id="ws", path=root, mode="rw"), Root(id="docs", path=ro_root, mode="ro")),
    write_excluded=(),
    home=home,
    config_path=config,
    socket_dir=sock_dir,
)
state = apply_worker_confinement(registry, socket_dir=sock_dir)
results = {"abi": state.abi}

def attempt(name, fn):
    try:
        results[name] = fn()
    except PermissionError:
        results[name] = "denied"
    except OSError as exc:
        results[name] = f"oserror:{exc.errno}"

attempt("root_read", lambda: (root / "hello.txt").read_text(encoding="utf-8"))
attempt("root_write", lambda: (root / "new.txt").write_text("new", encoding="utf-8") and "ok")
attempt("ro_write", lambda: (ro_root / "x.txt").write_text("x", encoding="utf-8") and "ok")
attempt("config_read", lambda: config.read_text(encoding="utf-8"))
attempt("ssh_read", lambda: (home / ".ssh" / "id").read_text(encoding="utf-8"))
attempt("home_list", lambda: sorted(os.listdir(home)))
attempt("mountinfo", lambda: len(Path("/proc/self/mountinfo").read_text().splitlines()) > 0)
attempt("socket_dir_write", lambda: (sock_dir / "probe").write_text("p") and "ok")

def _connect():
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        conn.connect(str(tmp / "session.sock"))
        return "connected"
    finally:
        conn.close()

attempt("connect", _connect)

def _sendto():
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        conn.sendto(b"hi", str(tmp / "session-dgram.sock"))
        return "sent"
    finally:
        conn.close()

attempt("sendto", _sendto)

def _stream_exchange():
    # Accepted-connection traffic: glibc send()/sendall() is the
    # sendto syscall with a NULL address and must stay allowed.
    left, right = socket.socketpair()
    try:
        left.sendall(b"ping")
        data = right.recv(4)
        right.sendall(b"pong")
        return data + b"/" + left.recv(4)
    finally:
        left.close(); right.close()

attempt("stream_exchange", lambda: _stream_exchange().decode())
# The whole metadata family is seccomp-denied, including fd-based
# fchmod on a granted file (a read-only grant would otherwise
# still yield a mutable-metadata fd).
attempt("chmod_config", lambda: os.chmod(config, 0) or "ok")
attempt("setxattr_config", lambda: os.setxattr(config, "user.x", b"1") or "ok")

def _fchmod_root():
    fd = os.open(root / "hello.txt", os.O_RDONLY)
    try:
        os.fchmod(fd, 0o640)
        return "ok"
    finally:
        os.close(fd)

attempt("fchmod_root", _fchmod_root)
attempt("symlink_rename", lambda: os.rename(root / "link.txt", root / "link2.txt") or "ok")
attempt("fifo_rename", lambda: os.rename(root / "pipe", root / "pipe2") or "ok")
attempt("exec", lambda: os.execv("/bin/true", ["/bin/true"]))

# A thread created after restrict inherits the domain.
thread_results = []
def _thread_probe():
    try:
        config.read_text(encoding="utf-8")
        thread_results.append("allowed")
    except PermissionError:
        thread_results.append("denied")

thread = threading.Thread(target=_thread_probe)
thread.start(); thread.join(timeout=5.0)
results["thread_config"] = thread_results[0] if thread_results else "timeout"

# Real fs requests through _open_root (O_PATH ancestors) after restrict.
service = HostFsService(registry)
read = service.handle(
    BridgeRequest(version=1, request_id="r1", capability="host.fs.read",
                  params={"root_id": "ws", "path": "hello.txt"}),
    CancelToken(),
)
results["fs_read"] = read["content"]
delete = service.handle(
    BridgeRequest(version=1, request_id="r2", capability="host.fs.delete",
                  params={"root_id": "ws", "path": "new.txt"}),
    CancelToken(),
)
patch = service.handle(
    BridgeRequest(version=1, request_id="r3", capability="host.fs.patch",
                  params={"root_id": "ws", "path": "hello.txt",
                          "patch": "@@ -1 +1 @@\n-hello\n+hello2\n"}),
    CancelToken(),
)
results["fs_patch_applied"] = patch["applied"]
results["fs_patch_mode"] = oct((root / "hello.txt").stat().st_mode & 0o777)
results["fs_delete_trash"] = delete["trash_name"]
results["trash_has_file"] = (home / ".local/share/Trash/files/new.txt").is_file()
print(json.dumps(results))
"""


@pytest.mark.skipif(landlock_abi() is None, reason="Landlock unavailable on this host")
def test_real_landlock_worker_confinement_subprocess(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    home = registry.home
    hello = home / "Project" / "ws" / "hello.txt"
    hello.write_text("hello\n", encoding="utf-8")
    hello.chmod(0o755)
    (home / ".ssh" / "id").write_text("secret", encoding="utf-8")
    config = home / ".config" / "slavikai" / "host-bridge.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("{}", encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT)
    completed = subprocess.run(
        [sys.executable, "-c", _CHILD_SCRIPT, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=_REPO_ROOT,
    )
    assert completed.returncode == 0, completed.stderr
    results = json.loads(completed.stdout.strip().splitlines()[-1])
    assert results["abi"] >= 3
    assert results["root_read"] == "hello\n"
    assert results["root_write"] == "ok"
    assert results["ro_write"] == "denied"
    assert results["config_read"] == "denied"
    assert results["ssh_read"] == "denied"
    assert results["home_list"] == "denied"
    assert results["mountinfo"] is True
    assert results["socket_dir_write"] == "ok"
    assert results["connect"] == "denied"
    assert results["sendto"] == "denied"
    assert results["stream_exchange"] == "ping/pong"
    assert results["chmod_config"] == "denied"
    assert results["setxattr_config"] == "denied"
    assert results["fchmod_root"] == "denied"
    assert results["symlink_rename"] == "ok"
    assert results["fifo_rename"] == "ok"
    assert results["exec"] == "denied"
    assert results["thread_config"] == "denied"
    assert results["fs_read"] == "hello\n"
    assert results["fs_patch_applied"] is True
    assert results["fs_patch_mode"] == "0o755"
    assert results["fs_delete_trash"] == "new.txt"
    assert results["trash_has_file"] is True


# --- end-to-end: real daemon process under confinement ------------------
#
# DOT obligation (2026-12-16): the unit tests above substitute
# ConfinementState for the kernel restrict and the subprocess script
# restricts without the daemon. These tests close the gap through the
# stock entry point (``python -m host_bridge``) on isolated
# HOME/XDG_RUNTIME_DIR/config/roots: the serving process itself is
# Landlock/seccomp confined, allowed fs operations work through the
# socket, and a confined start with spawn surfaces configured refuses
# before serving. Offline only; never the owner's live session.


def _daemon_e2e_env(
    tmp_path: Path, config_extra: dict[str, object] | None = None
) -> tuple[dict[str, str], Path, Path, Path]:
    home = tmp_path / "home"
    rw_root = home / "Project" / "ws"
    ro_root = home / "Documents" / "docs"
    for path in (rw_root, ro_root):
        path.mkdir(parents=True, exist_ok=True)
    (rw_root / "hello.txt").write_text("hello\n", encoding="utf-8")
    (ro_root / "note.txt").write_text("note\n", encoding="utf-8")
    config = home / ".config" / "slavikai" / "host-bridge.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "roots": [
            {"id": "ws", "path": str(rw_root), "mode": "rw"},
            {"id": "docs", "path": str(ro_root), "mode": "ro"},
        ]
    }
    if config_extra:
        payload.update(config_extra)
    config.write_text(json.dumps(payload), encoding="utf-8")
    runtime_dir = tmp_path / "run"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    # The startup orphan sweep shells out to ``systemctl --user``,
    # which derives the user bus from XDG_RUNTIME_DIR. Mirror the
    # established test isolation: link the real bus/systemd entries
    # into the isolated runtime dir when they exist (the sweep only
    # ever touches scopes of this daemon's own socket-dir namespace).
    real_runtime = os.environ.get("XDG_RUNTIME_DIR", "")
    if real_runtime:
        for name in ("bus", "systemd"):
            source = Path(real_runtime) / name
            if source.exists() or source.is_symlink():
                (runtime_dir / name).symlink_to(source)
    socket_path = runtime_dir / "slavikai" / "host-bridge.sock"
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("SLAVIK_HOST_BRIDGE_")
    }
    env.update(
        {
            "HOME": str(home),
            "XDG_RUNTIME_DIR": str(runtime_dir),
            "PYTHONPATH": str(_REPO_ROOT),
            CONFIG_ENV_VAR: str(config),
            CONFINEMENT_ENV_VAR: "enforced",
            # Broker is default-on; this e2e is the confined fs-only
            # worker, so opt the broker out explicitly.
            "SLAVIK_HOST_BRIDGE_BROKER": "disabled",
        }
    )
    return env, socket_path, home, rw_root


@pytest.mark.skipif(landlock_abi() is None, reason="Landlock unavailable on this host")
def test_daemon_e2e_confined_stock_start_serves_fs(tmp_path: Path) -> None:
    env, socket_path, home, rw_root = _daemon_e2e_env(tmp_path)
    proc = subprocess.Popen(
        [sys.executable, "-m", "host_bridge"],
        env=env,
        cwd=_REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30.0
        capabilities: dict[str, object] | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            if socket_path.exists():
                try:
                    capabilities = client.call(socket_path, "bridge.capabilities", timeout=2.0)
                    break
                except client.BridgeClientError:
                    pass
            time.sleep(0.1)
        assert capabilities is not None, (
            f"daemon did not serve; exit={proc.poll()} "
            f"stderr={proc.stderr.read() if proc.poll() is not None else ''}"
        )
        # The stock process restricted itself before serving.
        assert capabilities["confinement"] == "enforced"

        read = client.call(
            socket_path,
            "host.fs.read",
            params={"root_id": "ws", "path": "hello.txt"},
        )
        assert read["content"] == "hello\n"

        written = client.call(
            socket_path,
            "host.fs.write",
            params={
                "root_id": "ws",
                "path": "created.txt",
                "content": "created under confinement",
                "commit": True,
            },
        )
        assert written["committed"] is True
        assert (rw_root / "created.txt").read_text(encoding="utf-8") == (
            "created under confinement"
        )

        # Read-only root stays read-only through the confined daemon.
        with pytest.raises(client.BridgeClientError) as ro_error:
            client.call(
                socket_path,
                "host.fs.write",
                params={
                    "root_id": "docs",
                    "path": "nope.txt",
                    "content": "x",
                    "commit": True,
                },
            )
        assert ro_error.value.code == "root_read_only"

        deleted = client.call(
            socket_path,
            "host.fs.delete",
            params={"root_id": "ws", "path": "created.txt"},
        )
        assert deleted["trash_name"] == "created.txt"
        assert not (rw_root / "created.txt").exists()
        assert (home / ".local/share/Trash/files/created.txt").is_file()
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10.0)
    assert proc.returncode == 0


@pytest.mark.parametrize(
    "config_extra",
    [
        {"process_profiles": [{"id": "p"}]},
        {"desktop": {"binary": "/bin/true"}},
    ],
    ids=["process_profiles", "desktop"],
)
def test_daemon_e2e_confined_start_refuses_spawn_surfaces(
    tmp_path: Path, config_extra: dict[str, object]
) -> None:
    env, socket_path, _home, _rw_root = _daemon_e2e_env(tmp_path, config_extra)
    completed = subprocess.run(
        [sys.executable, "-m", "host_bridge"],
        env=env,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    # Refusal happens before serving: typed exit, no socket listener.
    assert completed.returncode == 2
    assert "worker confinement" in completed.stderr
    assert not socket_path.exists()
