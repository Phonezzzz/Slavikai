"""Broker spawn whose cleanup kill is unconfirmed (DOT P2 on #507).

Class: a broker spawn fails AFTER the target may exist, the broker
kills it, but the kill is not confirmed dead. Reporting that as an
ordinary refusal (``desktop_unavailable`` / ``spawn_failed``) makes
the worker treat the spawn as definitively refused: it never runs
the live_handles reconciliation, never learns the handle, and its
later stop() reports confirmed over a possibly-live target while a
retry with the same binding collides with the retained handle.

Every instance is pinned here: broker CUL relay-thread failure and
STOP-in-flight, broker process STOP-in-flight, worker CUL malformed
handle and outcome-unknown with a failed reconciliation, worker
process malformed handle. The unconfirmed outcome must cross the
seam typed (``*_stop_unconfirmed``), the worker must reconcile
through live_handles/handle_stop, and STOP must stay addressable
until death is confirmed.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import pytest

from host_bridge.broker import BrokerCapability, BrokerError, BrokerHandleRegistry
from host_bridge.broker_client import BrokerOutcomeUnknown, BrokerRemoteError
from host_bridge.broker_server import BrokerServer
from host_bridge.cul_mcp import CulMcpBackend
from host_bridge.desktop import DesktopConfig, DesktopError
from host_bridge.process import HostProcessService, ProcessError, _Record

_RealThread = threading.Thread


class _FailingThread:
    fail_names: set[str] = set()

    def __init__(
        self,
        target: Any = None,
        args: tuple[Any, ...] = (),
        name: str | None = None,
        daemon: bool | None = None,
    ) -> None:
        self._target = target
        self._args = args
        self.name = name or "thread"

    def start(self) -> None:
        if self.name in type(self).fail_names:
            raise RuntimeError("can't start new thread")

    def join(self, timeout: float | None = None) -> None:
        return None

    def is_alive(self) -> bool:
        return False


@pytest.fixture()
def failing_thread(monkeypatch: pytest.MonkeyPatch) -> type[_FailingThread]:
    _FailingThread.fail_names = set()
    monkeypatch.setattr(threading, "Thread", _FailingThread)
    return _FailingThread


# -- broker side ------------------------------------------------------


def _bare_cul_broker(tmp_path: Path, *, kill_confirmed: bool) -> BrokerServer:
    server = object.__new__(BrokerServer)
    server._children_lock = threading.Lock()
    server._cul_children = {}
    server._spawning = set()
    server._handles = BrokerHandleRegistry()
    binary = tmp_path / "fake-cul"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    server._desktop_config = DesktopConfig(
        backend="cul",
        binary=binary,
        sha256="0" * 64,
        allowlist=(),
        screenshots_dir=tmp_path,
        screenshots_root_id="ws",
    )
    server._reap_cul_children = lambda: None  # type: ignore[method-assign]
    server._open_verified_binary = lambda config: os.open(binary, os.O_RDONLY)  # type: ignore[method-assign]

    class _Proc:
        pid = 424242
        stdout = None
        stderr = None

    server._popen_on_spawn_thread = lambda factory: _Proc()  # type: ignore[method-assign,assignment,return-value]
    server._kill_cul_child = lambda child: kill_confirmed  # type: ignore[method-assign]
    return server


def test_broker_cul_relay_failure_unconfirmed_kill_is_typed(
    failing_thread: type[_FailingThread], tmp_path: Path
) -> None:
    server = _bare_cul_broker(tmp_path, kill_confirmed=False)
    failing_thread.fail_names = {"broker-cul-reader"}
    with pytest.raises(BrokerError) as excinfo:
        server._cul_spawn({"principal_id": "p1", "run_id": "r1", "for_read": True})
    # Not an ordinary refusal: the child may still be alive, and the
    # worker must reconcile instead of assuming nothing started.
    assert excinfo.value.code == "desktop_stop_unconfirmed"
    assert len(server._cul_children) == 1


def test_broker_cul_stop_in_flight_unconfirmed_kill_is_typed(tmp_path: Path) -> None:
    server = _bare_cul_broker(tmp_path, kill_confirmed=False)
    real_popen = server._popen_on_spawn_thread

    def popen_then_stop(factory: Any) -> Any:
        proc = real_popen(factory)
        # STOP lands while the spawn is in flight: the handle is the
        # only live one, stop it generation-bound before publish.
        (entry,) = server._handles.live_handles()
        server._handles.stop(str(entry["handle_id"]), int(entry["generation"]))  # type: ignore[arg-type]
        return proc

    server._popen_on_spawn_thread = popen_then_stop  # type: ignore[method-assign]
    with pytest.raises(BrokerError) as excinfo:
        server._cul_spawn({"principal_id": "p1", "run_id": "r1", "for_read": True})
    assert excinfo.value.code == "desktop_stop_unconfirmed"
    assert len(server._cul_children) == 1


def test_broker_cul_stop_in_flight_confirmed_kill_stays_ordinary_refusal(
    tmp_path: Path,
) -> None:
    server = _bare_cul_broker(tmp_path, kill_confirmed=True)
    real_popen = server._popen_on_spawn_thread

    def popen_then_stop(factory: Any) -> Any:
        proc = real_popen(factory)
        (entry,) = server._handles.live_handles()
        server._handles.stop(str(entry["handle_id"]), int(entry["generation"]))  # type: ignore[arg-type]
        return proc

    server._popen_on_spawn_thread = popen_then_stop  # type: ignore[method-assign]
    with pytest.raises(BrokerError) as excinfo:
        server._cul_spawn({"principal_id": "p1", "run_id": "r1", "for_read": True})
    assert excinfo.value.code == "desktop_unavailable"
    assert server._cul_children == {}


def test_broker_process_stop_in_flight_unconfirmed_destroy_is_typed(
    tmp_path: Path,
) -> None:
    from host_bridge.process import SpawnHandle

    server = object.__new__(BrokerServer)
    server._children_lock = threading.Lock()
    server._process_handles = {}
    server._spawning = set()
    server._handles = BrokerHandleRegistry()
    server._namespace = "testns"
    server._socket_dir = tmp_path
    profile = _process_profile()
    server._profiles = {"echo": profile}
    server._reap_process_leaders = lambda: None  # type: ignore[method-assign]
    server._broker_private_dir = lambda: tmp_path  # type: ignore[method-assign]

    class _ProcessService:
        fs_service = object()

        def _validate_args(self, profile: Any, slot_values: Any, token: Any) -> list[str]:
            return []

    server._process_service = _ProcessService()  # type: ignore[assignment]
    server._registry = object()  # type: ignore[assignment]

    import host_bridge.broker_server as broker_server_module

    original_prepare = broker_server_module.prepare_process_spawn
    broker_server_module.prepare_process_spawn = lambda *a, **kw: tmp_path / "spec.json"  # type: ignore[assignment]

    class _Spawner:
        def spawn(self, spec_path: Path, *, unit_name: str, run_dir: Path) -> SpawnHandle:
            (entry,) = server._handles.live_handles()
            server._handles.stop(str(entry["handle_id"]), int(entry["generation"]))  # type: ignore[arg-type]
            return SpawnHandle(popen=None, unit_name=unit_name, cgroup_path=None, run_dir=run_dir)

        def destroy_scope_checked(self, unit_name: str) -> bool:
            return False

    server._spawner = _Spawner()  # type: ignore[assignment]
    try:
        with pytest.raises(BrokerError) as excinfo:
            server._process_spawn(
                {
                    "profile_id": "echo",
                    "slot_values": [],
                    "process_id": "proc-1",
                    "timeout_s": 10,
                    "principal_id": "p1",
                    "run_id": "r1",
                }
            )
    finally:
        broker_server_module.prepare_process_spawn = original_prepare
    assert excinfo.value.code == "process_stop_unconfirmed"
    assert len(server._process_handles) == 1


# -- worker CUL side ---------------------------------------------------


class _FakeBrokerClient:
    """Scripted broker answers keyed by capability, in call order."""

    def __init__(self, script: dict[BrokerCapability, list[Any]]) -> None:
        self.script = {cap: list(answers) for cap, answers in script.items()}
        self.calls: list[tuple[BrokerCapability, dict[str, Any]]] = []

    def request(
        self, capability: BrokerCapability, params: dict[str, Any], *, timeout_s: float
    ) -> dict[str, Any]:
        self.calls.append((capability, dict(params)))
        answers = self.script.get(capability) or []
        if not answers:
            raise AssertionError(f"unscripted broker call {capability}")
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def _cul_backend(tmp_path: Path, client: _FakeBrokerClient) -> CulMcpBackend:
    config = DesktopConfig(
        backend="cul",
        binary=tmp_path / "fake-cul",
        sha256="a" * 64,
        allowlist=(),
        screenshots_dir=tmp_path,
        screenshots_root_id="ws",
    )
    backend = CulMcpBackend(config, broker_client=client)  # type: ignore[arg-type]
    backend.bind_run("p1", "r1")
    return backend


_LIVE_CUL = {
    "handles": [
        {
            "handle_id": "h1",
            "generation": 3,
            "kind": "cul",
            "principal_id": "p1",
            "run_id": "r1",
        }
    ]
}


def test_worker_cul_unconfirmed_spawn_reconciles_and_stop_stays_addressable(
    tmp_path: Path,
) -> None:
    client = _FakeBrokerClient(
        {
            BrokerCapability.CUL_SPAWN: [
                BrokerRemoteError("desktop_stop_unconfirmed", "kill unconfirmed")
            ],
            BrokerCapability.LIVE_HANDLES: [_LIVE_CUL],
            BrokerCapability.HANDLE_STOP: [{"confirmed": False}, {"confirmed": True}],
        }
    )
    backend = _cul_backend(tmp_path, client)
    with pytest.raises(DesktopError) as excinfo:
        backend._spawn_via_broker(for_read=True, token=None)
    assert excinfo.value.code == "desktop_stop_unconfirmed"
    # The reconciliation ran and the handle was retained: a repeat
    # STOP re-probes the same generation-bound handle.
    assert [cap for cap, _ in client.calls] == [
        BrokerCapability.CUL_SPAWN,
        BrokerCapability.LIVE_HANDLES,
        BrokerCapability.HANDLE_STOP,
    ]
    assert backend.stop() is True
    assert client.calls[-1] == (
        BrokerCapability.HANDLE_STOP,
        {"handle_id": "h1", "generation": 3},
    )


def test_worker_cul_unconfirmed_spawn_reconciled_dead_is_ordinary_refusal(
    tmp_path: Path,
) -> None:
    client = _FakeBrokerClient(
        {
            BrokerCapability.CUL_SPAWN: [
                BrokerRemoteError("desktop_stop_unconfirmed", "kill unconfirmed")
            ],
            BrokerCapability.LIVE_HANDLES: [_LIVE_CUL],
            BrokerCapability.HANDLE_STOP: [{"confirmed": True}],
        }
    )
    backend = _cul_backend(tmp_path, client)
    with pytest.raises(DesktopError) as excinfo:
        backend._spawn_via_broker(for_read=True, token=None)
    # Death confirmed by reconciliation: the spawn simply failed.
    assert excinfo.value.code == "desktop_unavailable"
    assert backend.stop() is True


def test_worker_cul_ordinary_refusal_does_not_reconcile(tmp_path: Path) -> None:
    client = _FakeBrokerClient(
        {
            BrokerCapability.CUL_SPAWN: [
                BrokerRemoteError("desktop_unavailable", "binary mismatch")
            ],
        }
    )
    backend = _cul_backend(tmp_path, client)
    with pytest.raises(DesktopError) as excinfo:
        backend._spawn_via_broker(for_read=True, token=None)
    assert excinfo.value.code == "desktop_unavailable"
    assert [cap for cap, _ in client.calls] == [BrokerCapability.CUL_SPAWN]
    assert backend.stop() is True


def test_worker_cul_malformed_handle_reconciles_by_binding(tmp_path: Path) -> None:
    client = _FakeBrokerClient(
        {
            BrokerCapability.CUL_SPAWN: [{"handle_id": 42, "generation": "x"}],
            BrokerCapability.LIVE_HANDLES: [_LIVE_CUL],
            BrokerCapability.HANDLE_STOP: [{"confirmed": False}, {"confirmed": True}],
        }
    )
    backend = _cul_backend(tmp_path, client)
    with pytest.raises(DesktopError) as excinfo:
        backend._spawn_via_broker(for_read=True, token=None)
    assert excinfo.value.code == "desktop_stop_unconfirmed"
    assert backend.stop() is True
    assert client.calls[-1][1] == {"handle_id": "h1", "generation": 3}


def test_worker_cul_outcome_unknown_failed_reconcile_stop_not_confirmed(
    tmp_path: Path,
) -> None:
    client = _FakeBrokerClient(
        {
            BrokerCapability.CUL_SPAWN: [BrokerOutcomeUnknown("connection lost")],
            BrokerCapability.LIVE_HANDLES: [
                BrokerRemoteError("live_handles_busy", "busy"),
                _LIVE_CUL,
            ],
            BrokerCapability.HANDLE_STOP: [{"confirmed": True}],
        }
    )
    backend = _cul_backend(tmp_path, client)
    with pytest.raises(DesktopError):
        backend._spawn_via_broker(for_read=True, token=None)
    # The reconciliation could not snapshot: stop() must not claim
    # confirmed; it re-runs the reconciliation and only then settles.
    assert backend.stop() is True
    assert [cap for cap, _ in client.calls] == [
        BrokerCapability.CUL_SPAWN,
        BrokerCapability.LIVE_HANDLES,
        BrokerCapability.LIVE_HANDLES,
        BrokerCapability.HANDLE_STOP,
    ]


def test_worker_cul_outcome_unknown_reconcile_still_failing_stop_unconfirmed(
    tmp_path: Path,
) -> None:
    client = _FakeBrokerClient(
        {
            BrokerCapability.CUL_SPAWN: [BrokerOutcomeUnknown("connection lost")],
            BrokerCapability.LIVE_HANDLES: [
                BrokerRemoteError("live_handles_busy", "busy"),
                BrokerRemoteError("live_handles_busy", "busy"),
            ],
        }
    )
    backend = _cul_backend(tmp_path, client)
    with pytest.raises(DesktopError):
        backend._spawn_via_broker(for_read=True, token=None)
    assert backend.stop() is False


# -- worker process side ------------------------------------------------


def _process_service(client: _FakeBrokerClient) -> HostProcessService:
    service = object.__new__(HostProcessService)
    service._broker_client = client  # type: ignore[assignment]
    service._scope_namespace = "testns"
    service._run_base = Path("/tmp/run-base")
    killed: list[Any] = []

    class _Spawner:
        def kill_all(self, handle: Any, *, timeout_s: float = 5.0) -> None:
            killed.append(handle)

        def signal_tree(self, handle: Any, sig: int, *, timeout_s: float = 5.0) -> None:
            return None

    service._spawner = _Spawner()  # type: ignore[assignment]
    service._killed = killed  # type: ignore[attr-defined]
    return service


def _process_record() -> _Record:
    return _Record(
        process_id="proc-1",
        profile_id="echo",
        state="launching",
        principal_id="p1",
        run_id="r1",
        timeout_s=10,
    )


def _process_profile() -> Any:
    from host_bridge.process import ProcessProfile

    return ProcessProfile(
        id="echo",
        binary=Path("/bin/echo"),
        binary_dev=0,
        binary_ino=0,
        binary_size=0,
        binary_mtime_ns=0,
        argv_prefix=(),
        args=(),
        cwd_root_id="ws",
        cwd_parts=(),
        env={},
        timeout_s=30,
    )


def test_worker_process_unconfirmed_spawn_retains_addressable_record() -> None:
    from host_bridge.fs import CancelToken
    from host_bridge.process import scope_unit_name

    client = _FakeBrokerClient(
        {
            BrokerCapability.PROCESS_SPAWN: [
                BrokerRemoteError("process_stop_unconfirmed", "destroy unconfirmed")
            ],
            BrokerCapability.LIVE_HANDLES: [
                {
                    "handles": [
                        {
                            "handle_id": "h7",
                            "generation": 5,
                            "kind": "process",
                            "principal_id": "p1",
                            "run_id": "r1",
                            "unit_name": scope_unit_name("testns", "proc-1"),
                        }
                    ],
                    "inflight": 0,
                }
            ],
        }
    )
    service = _process_service(client)
    record = _process_record()
    with pytest.raises(ProcessError) as excinfo:
        service._spawn_via_broker(record, _process_profile(), [], CancelToken())
    assert excinfo.value.code == "process_stop_unconfirmed"
    # Not finalized as spawn_failed over a possibly-live scope: the
    # record keeps the deterministic unit and the killing state so
    # the reaper/STOP can still address it.
    assert record.spawn_started is True
    assert record.state == "killing"
    assert record.handle is not None
    assert record.handle.unit_name.endswith("proc-1.scope")
    # The generation binding is adopted from live_handles, so the
    # retained record's kill is generation-bound, not name-only.
    assert record.handle.broker_handle_id == "h7"
    assert record.handle.broker_generation == 5
    assert service._killed == [record.handle]  # type: ignore[attr-defined]


def test_worker_process_malformed_handle_unconfirmed_stop_retains_record() -> None:
    from host_bridge.fs import CancelToken
    from host_bridge.process import scope_unit_name

    client = _FakeBrokerClient(
        {
            BrokerCapability.PROCESS_SPAWN: [
                {
                    "handle_id": "h9",
                    "generation": 2,
                    "unit_name": scope_unit_name("testns", "other"),
                }
            ],
            BrokerCapability.HANDLE_STOP: [{"confirmed": False}],
        }
    )
    service = _process_service(client)
    record = _process_record()
    with pytest.raises(ProcessError) as excinfo:
        service._spawn_via_broker(record, _process_profile(), [], CancelToken())
    assert excinfo.value.code == "process_stop_unconfirmed"
    assert record.spawn_started is True
    assert record.state == "killing"
    assert record.handle is not None
    assert record.handle.broker_handle_id == "h9"
    assert record.handle.broker_generation == 2


def test_worker_cul_outcome_unknown_no_match_while_inflight_stays_unknown(
    tmp_path: Path,
) -> None:
    client = _FakeBrokerClient(
        {
            BrokerCapability.CUL_SPAWN: [BrokerOutcomeUnknown("connection lost")],
            BrokerCapability.LIVE_HANDLES: [
                {"handles": [], "inflight": 1},
                {"handles": [], "inflight": 0},
            ],
        }
    )
    backend = _cul_backend(tmp_path, client)
    with pytest.raises(DesktopError):
        backend._spawn_via_broker(for_read=True, token=None)
    # No matching handle, but a broker request was still in flight at
    # snapshot time: the spawn may register a moment later, so the
    # empty snapshot is not proof of absence. The stop re-probe sees
    # a settled broker and only then confirms.
    assert backend.stop() is True
    assert [cap for cap, _ in client.calls] == [
        BrokerCapability.CUL_SPAWN,
        BrokerCapability.LIVE_HANDLES,
        BrokerCapability.LIVE_HANDLES,
    ]


def test_worker_cul_outcome_unknown_unproven_surfaces_stop_unconfirmed(
    tmp_path: Path,
) -> None:
    client = _FakeBrokerClient(
        {
            BrokerCapability.CUL_SPAWN: [BrokerOutcomeUnknown("connection lost")],
            BrokerCapability.LIVE_HANDLES: [{"handles": [], "inflight": 1}],
        }
    )
    backend = _cul_backend(tmp_path, client)
    with pytest.raises(DesktopError) as excinfo:
        backend._spawn_via_broker(for_read=True, token=None)
    # Symmetric with the typed-unconfirmed and malformed branches:
    # death not proven, so the outer code says so.
    assert excinfo.value.code == "desktop_stop_unconfirmed"


def test_worker_cul_stop_reconcile_unexpected_error_does_not_wedge(
    tmp_path: Path,
) -> None:
    client = _FakeBrokerClient(
        {
            BrokerCapability.CUL_SPAWN: [BrokerOutcomeUnknown("connection lost")],
            BrokerCapability.LIVE_HANDLES: [BrokerRemoteError("live_handles_busy", "busy")],
        }
    )
    backend = _cul_backend(tmp_path, client)
    with pytest.raises(DesktopError):
        backend._spawn_via_broker(for_read=True, token=None)

    def boom() -> str:
        raise ValueError("unexpected reconcile failure")

    backend._reconcile_unknown_cul_spawn = boom  # type: ignore[method-assign]
    # _kill_tree never raises and never leaves _kill_done cleared:
    # an unexpected reconcile error is unconfirmed, not a wedge for
    # concurrent stop() waiters.
    assert backend.stop() is False
    assert backend._kill_done.is_set()


def _retained_process_record() -> _Record:
    from host_bridge.process import SpawnHandle, scope_unit_name

    record = _process_record()
    record.handle = SpawnHandle(
        popen=None,
        unit_name=scope_unit_name("testns", "proc-1"),
        cgroup_path=None,
        run_dir=Path("/tmp/run-base/proc-1"),
    )
    record.spawn_started = True
    record.kill_requested = True
    record.kill_reason = "cancelled"
    record.state = "killing"
    record.kill_deadline = 0.0
    return record


def _live_process_entry(**overrides: Any) -> dict[str, Any]:
    from host_bridge.process import scope_unit_name

    entry: dict[str, Any] = {
        "handle_id": "h7",
        "generation": 5,
        "kind": "process",
        "principal_id": "p1",
        "run_id": "r1",
        "unit_name": scope_unit_name("testns", "proc-1"),
    }
    entry.update(overrides)
    return {"handles": [entry], "inflight": 0}


def test_reaper_readopts_binding_before_kill_all() -> None:
    # DOT P2 on #509: the first live_handles adoption failed, the
    # record stayed killing without a generation binding, and
    # kill_all without one is a no-op. The reaper must re-adopt
    # handle+generation before destroying, never kill by unit name.
    client = _FakeBrokerClient({BrokerCapability.LIVE_HANDLES: [_live_process_entry()]})
    service = _process_service(client)
    record = _retained_process_record()
    service._records = {"proc-1": record}  # type: ignore[attr-defined]
    service._lock = threading.Lock()  # type: ignore[attr-defined]
    service._refresh = lambda rec: None  # type: ignore[method-assign]
    service._try_finalize = lambda rec, **kw: False  # type: ignore[method-assign]
    service._sweep_finished = lambda: None  # type: ignore[method-assign]
    service._reap_once()
    assert record.handle is not None
    assert record.handle.broker_handle_id == "h7"
    assert record.handle.broker_generation == 5
    assert service._killed == [record.handle]  # type: ignore[attr-defined]


def test_binding_adoption_rejects_foreign_binding() -> None:
    client = _FakeBrokerClient(
        {BrokerCapability.LIVE_HANDLES: [_live_process_entry(principal_id="other")]}
    )
    service = _process_service(client)
    record = _retained_process_record()
    assert service._ensure_broker_binding(record) is False
    assert record.handle is not None
    assert record.handle.broker_handle_id is None


def test_repeat_stop_run_readopts_binding_within_budget() -> None:
    import time

    from host_bridge.fs import CancelToken

    client = _FakeBrokerClient({BrokerCapability.LIVE_HANDLES: [_live_process_entry()]})
    service = _process_service(client)
    record = _retained_process_record()
    service._records = {"proc-1": record}  # type: ignore[attr-defined]
    service._lock = threading.Lock()  # type: ignore[attr-defined]
    service._stopped_runs = {}  # type: ignore[attr-defined]
    service._try_finalize = lambda rec, **kw: False  # type: ignore[method-assign]

    class _Emitter:
        def build_projection(self, **kw: Any) -> dict[str, Any]:
            return {}

        def frame_fits(self, result: Any, request_id: Any) -> bool:
            return True

        def finalize(self, projection: Any, *, fields: Any) -> dict[str, Any]:
            return {}

    service._effect_emitter = _Emitter()  # type: ignore[assignment]
    result = service._stop_run(
        {"run_id": "r1"}, "req-1", CancelToken(deadline=time.monotonic() + 0.5), principal_id="p1"
    )
    # Adoption happens inside the STOP budget, before the wait
    # loop's kill_all, so the destroy is generation-bound.
    assert result["all_final"] is False
    assert record.handle is not None
    assert record.handle.broker_handle_id == "h7"
    assert record.handle.broker_generation == 5
