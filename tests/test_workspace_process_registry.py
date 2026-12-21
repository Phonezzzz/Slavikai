from __future__ import annotations

import os
import sqlite3
import stat
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from core.workspace_process_registry import (
    ProcessBackendUnavailable,
    ProcessCaller,
    ProcessInvalidRequest,
    ProcessKillResult,
    ProcessKillUnconfirmed,
    ProcessLogInvalid,
    ProcessLogTail,
    ProcessNotFound,
    ProcessOffsetOutOfRange,
    ProcessProbe,
    ProcessQuotaExceeded,
    ProcessRegistryCorrupt,
    ProcessRegistryError,
    ProcessRegistryFull,
    ProcessRegistryLimits,
    ProcessSpawned,
    ProcessSpawnRejected,
    ProcessSpawnRequest,
    ProcessSpawnUnconfirmed,
    WorkspaceProcessRegistry,
)
from shared.workspace_binding import WorkspaceBinding


def _binding(
    principal: str = "alice",
    *,
    session: str = "session-1",
    workspace: str = "workspace-1",
    revision: str = "rev-1",
) -> WorkspaceBinding:
    return WorkspaceBinding(workspace, principal, session, revision, "env-1")


ALICE = ProcessCaller("alice", "run-1")


@dataclass
class _FakeProcess:
    identity: Any
    state: str = "running"
    exit_code: int | None = None
    signal: int | None = None
    stdout: bytes = b""
    stderr: bytes = b""
    stdout_retained: int = 0
    stderr_retained: int = 0
    final: bool = False


class FakeProcessBackend:
    def __init__(self, name: str = "fake-workspace") -> None:
        self.name = name
        self.available = True
        self.processes: dict[str, _FakeProcess] = {}
        self.spawn_error: BaseException | None = None
        self.spawn_calls: list[ProcessSpawnRequest] = []
        self.spawn_started: threading.Event | None = None
        self.spawn_release: threading.Event | None = None
        self.after_spawn: object | None = None
        self.probe_started: threading.Event | None = None
        self.probe_release: threading.Event | None = None
        self.log_calls: list[tuple[str, str]] = []
        self.kill_calls: list[str] = []
        self.kill_error: Exception | None = None
        self.kill_result: ProcessKillResult | None = None
        self.probe_error: Exception | None = None
        self.log_error: Exception | None = None
        self.log_tail_override: ProcessLogTail | None = None
        self._next_pid = 100

    def is_available(self) -> bool:
        return self.available

    def spawn(self, request: ProcessSpawnRequest) -> ProcessSpawned:
        self.spawn_calls.append(request)
        if self.spawn_error is not None:
            raise self.spawn_error
        if self.spawn_started is not None:
            self.spawn_started.set()
        if self.spawn_release is not None:
            if not self.spawn_release.wait(timeout=5):
                raise RuntimeError("spawn delay timed out in test")
        self._next_pid += 1
        from core.workspace_process_registry import ProcessIdentity

        identity = ProcessIdentity(
            pid=self._next_pid,
            start_ticks=1000 + self._next_pid,
            cgroup=f"/user.slice/workspaces/{request.process_id}",
            cgroup_inode=self._next_pid * 10,
            container_id=f"container-{self._next_pid}",
        )
        self.processes[request.process_id] = _FakeProcess(identity)
        if self.after_spawn is not None:
            self.after_spawn(request)  # type: ignore[operator]
        return ProcessSpawned(identity=identity)

    def probe(self, record: Any) -> ProcessProbe:
        if self.probe_error is not None:
            raise self.probe_error
        if self.probe_started is not None:
            self.probe_started.set()
        if self.probe_release is not None:
            if not self.probe_release.wait(timeout=5):
                raise RuntimeError("probe delay timed out in test")
        process = self.processes.get(record.process_id)
        if process is None:
            return ProcessProbe(state="lost", reason_code="process_missing")
        return ProcessProbe(
            state=process.state,  # type: ignore[arg-type]
            identity=process.identity if process.state == "running" else None,
            exit_code=process.exit_code,
            signal=process.signal,
        )

    def kill(self, record: Any) -> ProcessKillResult:
        self.kill_calls.append(record.process_id)
        if self.kill_error is not None:
            raise self.kill_error
        if self.kill_result is not None:
            process = self.processes.get(record.process_id)
            if process is not None and self.kill_result.state == "killed":
                process.state = "killed"
                process.signal = self.kill_result.signal
                process.final = True
            return self.kill_result
        process = self.processes.get(record.process_id)
        if process is None:
            return ProcessKillResult(state="lost", reason_code="process_missing")
        if process.identity != record.identity:
            return ProcessKillResult(state="lost", reason_code="process_identity_mismatch")
        process.state = "killed"
        process.signal = 15
        process.final = True
        return ProcessKillResult(state="killed", signal=15)

    def log_tail(self, record: Any, stream: str) -> ProcessLogTail:
        self.log_calls.append((record.process_id, stream))
        if self.log_error is not None:
            raise self.log_error
        if self.log_tail_override is not None:
            return self.log_tail_override
        process = self.processes.get(record.process_id)
        if process is None:
            return ProcessLogTail(0, 0, b"", True)
        raw = process.stdout if stream == "stdout" else process.stderr
        retained = process.stdout_retained if stream == "stdout" else process.stderr_retained
        tail = raw[retained:]
        return ProcessLogTail(
            retained_from=retained,
            total_bytes=len(raw),
            tail=tail,
            final=process.final or process.state != "running",
        )


def _registry(
    path: Path,
    backend: FakeProcessBackend | None = None,
    *,
    limits: ProcessRegistryLimits | None = None,
) -> tuple[WorkspaceProcessRegistry, FakeProcessBackend]:
    actual = backend or FakeProcessBackend()
    return (
        WorkspaceProcessRegistry(path / "processes.sqlite3", backend=actual, limits=limits),
        actual,
    )


def _launch(
    registry: WorkspaceProcessRegistry,
    *,
    principal: str = "alice",
    run_id: str = "run-1",
    argv: tuple[str, ...] = ("python", "-u", "-c", "print('ok')"),
):
    return registry.launch(
        binding=_binding(principal),
        run_id=run_id,
        argv=argv,
        caller=ProcessCaller(principal, run_id),
    )


def test_process_survives_answer_end_restart_and_kill_is_idempotent(
    tmp_path: Path,
) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(
        registry,
        argv=("python", "-c", "print('secret-argv-token')"),
    )
    assert record.state == "running"
    assert record.live
    assert record.identity is not None
    assert record.started_at is not None
    assert record.owner == "workspace_process_registry"
    assert len(record.process_id) == 32
    assert record.principal_id == "alice"
    assert record.workspace_id == "workspace-1"
    assert record.workspace_revision == "rev-1"
    assert record.environment_revision == "env-1"
    assert record.argv_sha256 not in {"", "0" * 64}
    assert backend.spawn_calls[0].argv == ("python", "-c", "print('secret-argv-token')")
    # The raw argv is not durable metadata.
    assert b"secret-argv-token" not in (tmp_path / "processes.sqlite3").read_bytes()

    backend.processes[record.process_id].stdout = b"hello"
    del registry
    restarted, _ = _registry(tmp_path, backend)
    poll = restarted.poll(ALICE, record.process_id, max_bytes=1024)
    assert poll.record.state == "running"
    assert poll.record.live
    assert poll.record.process_id == record.process_id
    assert poll.record.created_at == record.created_at
    assert poll.stdout.data == b"hello"
    assert poll.stdout.eof is False

    killed = restarted.kill(ALICE, record.process_id)
    assert killed.state == "killed"
    assert killed.signal == 15
    assert killed.kill_requested is True
    assert killed.kill_reason == "stop"
    assert killed.ended_at is not None
    assert killed.live is False

    again = restarted.kill(ALICE, record.process_id, reason="retry")
    assert again == killed
    assert len(backend.kill_calls) == 1

    del restarted
    final, _ = _registry(tmp_path, backend)
    terminal = final.poll(ALICE, record.process_id)
    assert terminal.record == killed
    assert terminal.record.live is False


def test_caller_scope_isolates_principals_and_runs(tmp_path: Path) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(registry)
    other_principal = ProcessCaller("bob", "run-1")
    other_run = ProcessCaller("alice", "run-2")

    for caller in (other_principal, other_run):
        assert registry.list_for_run(caller) == ()
        with pytest.raises(ProcessNotFound) as poll_error:
            registry.poll(caller, record.process_id)
        assert poll_error.value.code == "process_not_found"
        with pytest.raises(ProcessNotFound):
            registry.log(caller, record.process_id, stream="stdout")
        with pytest.raises(ProcessNotFound):
            registry.kill(caller, record.process_id)
    assert record.process_id not in backend.kill_calls
    assert registry.poll(ALICE, record.process_id).record.state == "running"

    with pytest.raises(ProcessInvalidRequest):
        registry.launch(
            binding=_binding("alice"),
            run_id="run-1",
            argv=["echo"],
            caller=ProcessCaller("bob", "run-1"),
        )


def test_reconcile_is_caller_scoped_and_rejects_non_caller(tmp_path: Path) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(registry)
    backend.probe_error = RuntimeError("probe transport failed")
    assert registry.poll(ALICE, record.process_id).record.state == "unknown"
    backend.probe_error = None
    other_principal = ProcessCaller("bob", "run-1")
    other_run = ProcessCaller("alice", "run-2")
    assert registry.reconcile(other_principal) == ()
    assert registry.reconcile(other_run) == ()
    assert registry.poll(ALICE, record.process_id).record.state == "unknown"
    resolved = registry.reconcile(ALICE)
    assert len(resolved) == 1
    assert resolved[0].state == "killed"
    with pytest.raises(ProcessInvalidRequest):
        registry.reconcile("alice")  # type: ignore[arg-type]


def test_restart_missing_pid_is_lost_never_running(tmp_path: Path) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(registry)
    backend.processes.pop(record.process_id)

    restarted, _ = _registry(tmp_path, backend)
    poll = restarted.poll(ALICE, record.process_id)
    assert poll.record.state == "lost"
    assert poll.record.live is False
    assert poll.record.reason_code == "process_missing"
    assert poll.record.ended_at is not None

    del restarted
    again, _ = _registry(tmp_path, backend)
    assert again.poll(ALICE, record.process_id).record.state == "lost"
    not_killed = again.kill(ALICE, record.process_id)
    assert not_killed.state == "lost"
    assert len(backend.kill_calls) == 0


def test_restart_identity_mismatch_is_lost_never_running(tmp_path: Path) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(registry)
    process = backend.processes[record.process_id]
    process.identity = replace(process.identity, start_ticks=process.identity.start_ticks + 1)

    restarted, _ = _registry(tmp_path, backend)
    poll = restarted.poll(ALICE, record.process_id)
    assert poll.record.state == "lost"
    assert poll.record.live is False
    assert poll.record.reason_code == "process_identity_mismatch"
    assert restarted.poll(ALICE, record.process_id).record.state == "lost"


@pytest.mark.parametrize("spawn_error", [KeyboardInterrupt(), SystemExit(2)])
def test_interrupted_spawn_is_unknown_with_slot_and_marker_never_running(
    tmp_path: Path, spawn_error: BaseException
) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    backend.spawn_error = spawn_error
    with pytest.raises(type(spawn_error)):
        _launch(registry)
    rows = registry.list_for_run(ALICE)
    assert len(rows) == 1
    process_id = rows[0].process_id
    assert rows[0].state == "unknown"
    assert rows[0].live is False
    assert rows[0].reason_code == "process_spawn_interrupted"
    assert rows[0].ended_at is not None

    db_path = tmp_path / "processes.sqlite3"
    with sqlite3.connect(db_path) as conn:
        attempts = conn.execute(
            "SELECT owner_token FROM process_spawn_attempts WHERE process_id = ?",
            (process_id,),
        ).fetchall()
    assert len(attempts) == 1
    assert attempts[0][0]

    restarted, _ = _registry(tmp_path, backend, limits=limits)
    backend.spawn_error = None
    poll = restarted.poll(ALICE, process_id)
    assert poll.record.state == "unknown"
    assert poll.record.live is False
    assert poll.record.reason_code == "process_spawn_interrupted"
    with pytest.raises(ProcessQuotaExceeded) as quota:
        _launch(restarted)
    assert quota.value.code == "too_many_processes"
    with pytest.raises(ProcessKillUnconfirmed):
        restarted.kill(ALICE, process_id)
    resolved = restarted.reconcile(ALICE)
    assert len(resolved) == 1
    assert resolved[0].state == "unknown"
    assert resolved[0].reason_code == "process_spawn_interrupted"
    with sqlite3.connect(db_path) as conn:
        attempts_after = conn.execute(
            "SELECT COUNT(*) FROM process_spawn_attempts WHERE process_id = ?",
            (process_id,),
        ).fetchone()[0]
    assert attempts_after == 1
    with pytest.raises(ProcessQuotaExceeded):
        _launch(restarted)


def test_exception_after_spawn_identity_is_unknown_with_marker_and_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    db_path = tmp_path / "processes.sqlite3"

    def fail_confirm(*args: object, **kwargs: object) -> object:
        raise ProcessRegistryCorrupt("database locked after spawn")

    with monkeypatch.context() as patch:
        patch.setattr(WorkspaceProcessRegistry, "_confirm_spawn_running", fail_confirm)
        with pytest.raises(ProcessRegistryCorrupt, match="database locked"):
            _launch(registry)
    rows = registry.list_for_run(ALICE)
    assert len(rows) == 1
    record = rows[0]
    process_id = record.process_id
    assert record.state == "unknown"
    assert record.live is False
    assert record.reason_code == "process_spawn_unconfirmed"
    assert record.identity == backend.processes[process_id].identity
    assert record.ended_at is not None
    with sqlite3.connect(db_path) as conn:
        attempts = conn.execute(
            "SELECT COUNT(*) FROM process_spawn_attempts WHERE process_id = ?",
            (process_id,),
        ).fetchone()[0]
    assert attempts == 1
    with pytest.raises(ProcessQuotaExceeded):
        _launch(registry)
    restarted, _ = _registry(tmp_path, backend, limits=limits)
    resolved = restarted.reconcile(ALICE)
    assert len(resolved) == 1
    assert resolved[0].process_id == process_id
    assert resolved[0].state == "killed"
    assert resolved[0].live is False
    assert backend.kill_calls == [process_id]
    assert _launch(restarted).state == "running"


def test_failed_spawn_settlement_keeps_marker_until_lease_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    db_path = tmp_path / "processes.sqlite3"

    def fail_confirm(*args: object, **kwargs: object) -> object:
        raise ProcessRegistryCorrupt("database locked after spawn")

    def fail_settle(*args: object, **kwargs: object) -> None:
        raise ProcessRegistryCorrupt("settlement write failed")

    with monkeypatch.context() as patch:
        patch.setattr(WorkspaceProcessRegistry, "_confirm_spawn_running", fail_confirm)
        patch.setattr(WorkspaceProcessRegistry, "_settle_spawn_failure", fail_settle)
        with pytest.raises(ProcessRegistryCorrupt, match="database locked"):
            _launch(registry)
    rows = registry.list_for_run(ALICE)
    assert len(rows) == 1
    process_id = rows[0].process_id
    assert rows[0].state == "starting"
    assert rows[0].identity is None
    with sqlite3.connect(db_path) as conn:
        attempts = conn.execute(
            "SELECT COUNT(*) FROM process_spawn_attempts WHERE process_id = ?",
            (process_id,),
        ).fetchone()[0]
    assert attempts == 1
    with pytest.raises(ProcessQuotaExceeded):
        _launch(registry)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE process_spawn_attempts SET lease_expires_at = 0 WHERE process_id = ?",
            (process_id,),
        )
    restarted, _ = _registry(tmp_path, backend, limits=limits)
    reconciled = restarted.reconcile(ALICE)
    assert len(reconciled) == 1
    assert reconciled[0].process_id == process_id
    assert reconciled[0].state == "unknown"
    assert reconciled[0].reason_code == "process_spawn_attempt_expired"
    assert reconciled[0].live is False
    with pytest.raises(ProcessQuotaExceeded):
        _launch(restarted)


@pytest.mark.parametrize("spawn_error", [KeyboardInterrupt(), SystemExit(2)])
def test_interrupted_confirm_after_spawn_identity_is_unknown_with_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spawn_error: BaseException,
) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    db_path = tmp_path / "processes.sqlite3"

    def interrupt_confirm(*args: object, **kwargs: object) -> object:
        raise spawn_error

    with monkeypatch.context() as patch:
        patch.setattr(WorkspaceProcessRegistry, "_confirm_spawn_running", interrupt_confirm)
        with pytest.raises(type(spawn_error)):
            _launch(registry)
    rows = registry.list_for_run(ALICE)
    assert len(rows) == 1
    record = rows[0]
    process_id = record.process_id
    assert record.state == "unknown"
    assert record.live is False
    assert record.reason_code == "process_spawn_interrupted"
    assert record.identity == backend.processes[process_id].identity
    assert record.ended_at is not None
    with sqlite3.connect(db_path) as conn:
        attempts = conn.execute(
            "SELECT COUNT(*) FROM process_spawn_attempts WHERE process_id = ?",
            (process_id,),
        ).fetchone()[0]
    assert attempts == 1
    with pytest.raises(ProcessQuotaExceeded):
        _launch(registry)
    killed = registry.kill(ALICE, process_id)
    assert killed.state == "killed"
    assert killed.live is False
    assert killed.identity == record.identity
    assert backend.kill_calls == [process_id]
    assert _launch(registry).state == "running"


def test_unconfirmed_spawn_exception_is_unknown_and_reconciles_lost(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    backend.spawn_error = RuntimeError("connection lost")
    with pytest.raises(ProcessSpawnUnconfirmed) as launch_error:
        _launch(registry)
    process_id = launch_error.value.process_id
    assert process_id is not None
    restarted, _ = _registry(tmp_path, backend, limits=limits)
    poll = restarted.poll(ALICE, process_id)
    assert poll.record.state == "unknown"
    assert poll.record.live is False
    assert poll.record.reason_code == "process_spawn_unconfirmed"
    backend.spawn_error = None
    with pytest.raises(ProcessQuotaExceeded):
        _launch(restarted)
    with pytest.raises(ProcessKillUnconfirmed):
        restarted.kill(ALICE, process_id)
    resolved = restarted.reconcile(ALICE)
    assert len(resolved) == 1
    assert resolved[0].state == "lost"
    with sqlite3.connect(tmp_path / "processes.sqlite3") as conn:
        attempts = conn.execute("SELECT COUNT(*) FROM process_spawn_attempts").fetchone()[0]
    assert attempts == 0
    assert _launch(restarted).state == "running"


def test_spawn_rejected_is_lost_and_does_not_hold_quota(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    backend.spawn_error = ProcessSpawnRejected("denied by backend")
    with pytest.raises(ProcessSpawnRejected) as launch_error:
        _launch(registry)
    process_id = launch_error.value.process_id
    assert process_id is not None
    assert registry.poll(ALICE, process_id).record.state == "lost"
    backend.spawn_error = None
    assert _launch(registry).state == "running"


def test_quota_and_record_eviction(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=1)
    registry, backend = _registry(tmp_path, limits=limits)
    first = _launch(registry)
    with pytest.raises(ProcessQuotaExceeded) as quota:
        _launch(registry)
    assert quota.value.code == "too_many_processes"

    registry.kill(ALICE, first.process_id)
    second = _launch(registry)
    # The old terminal record was evicted to stay within max_records.
    with pytest.raises(ProcessNotFound):
        registry.poll(ALICE, first.process_id)
    assert registry.poll(ALICE, second.process_id).record.state == "running"

    registry.kill(ALICE, second.process_id)
    third = _launch(registry)
    with pytest.raises(ProcessNotFound):
        registry.log(ALICE, second.process_id, stream="stdout")
    assert third.process_id not in {first.process_id, second.process_id}


def test_registry_full_when_no_terminal_record_can_be_evicted(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=2, max_records=1)
    registry, _ = _registry(tmp_path, limits=limits)
    _launch(registry)
    with pytest.raises(ProcessRegistryFull) as full:
        _launch(registry)
    assert full.value.code == "process_registry_full"


def test_log_offsets_retention_bounded_and_eof(tmp_path: Path) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(registry)
    process = backend.processes[record.process_id]
    process.stdout = b"abcdefghij"
    process.stderr = b"ERR"

    first = registry.poll(ALICE, record.process_id, max_bytes=4)
    assert first.stdout.offset == 0
    assert first.stdout.next_offset == 4
    assert first.stdout.retained_from == 0
    assert first.stdout.total_bytes == 10
    assert first.stdout.data == b"abcd"
    assert first.stdout.truncated is False
    assert first.stdout.eof is False
    assert first.stderr.data == b"ERR"
    assert first.stderr.next_offset == 3

    tail = registry.log(ALICE, record.process_id, stream="stdout", offset=8, max_bytes=4)
    assert tail.data == b"ij"
    assert tail.next_offset == 10
    assert tail.eof is False
    assert tail.truncated is False

    process.state = "exited"
    process.exit_code = 0
    process.final = True
    done = registry.poll(ALICE, record.process_id, stdout_offset=10, max_bytes=4)
    assert done.record.state == "exited"
    assert done.record.exit_code == 0
    assert done.stdout.data == b""
    assert done.stdout.next_offset == 10
    assert done.stdout.eof is True
    assert done.stderr.eof is True

    # Rotation: retained_from moves forward; the old offset is clamped and
    # marked truncated instead of returning bytes at wrong absolute offsets.
    process.stdout = b"abcdefghij"
    process.stdout_retained = 5
    rotated = registry.log(ALICE, record.process_id, stream="stdout", offset=1, max_bytes=3)
    assert rotated.offset == 5
    assert rotated.retained_from == 5
    assert rotated.data == b"fgh"
    assert rotated.next_offset == 8
    assert rotated.truncated is True
    assert rotated.eof is False
    final = registry.log(ALICE, record.process_id, stream="stdout", offset=8, max_bytes=10)
    assert final.data == b"ij"
    assert final.eof is True

    with pytest.raises(ProcessOffsetOutOfRange) as out_of_range:
        registry.log(ALICE, record.process_id, stream="stdout", offset=11)
    assert out_of_range.value.code == "offset_out_of_range"
    with pytest.raises(ProcessInvalidRequest):
        registry.poll(ALICE, record.process_id, max_bytes=65537)
    with pytest.raises(ProcessInvalidRequest):
        registry.log(ALICE, record.process_id, stream="stdin")  # type: ignore[arg-type]


def test_log_backend_failure_is_typed_not_invented(tmp_path: Path) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(registry)
    backend.log_error = RuntimeError("tail unavailable")
    with pytest.raises(ProcessLogInvalid) as error:
        registry.log(ALICE, record.process_id, stream="stdout")
    assert error.value.code == "process_log_invalid"

    backend.log_error = None
    backend.log_tail_override = object()  # type: ignore[assignment]
    with pytest.raises(ProcessLogInvalid) as invalid:
        registry.poll(ALICE, record.process_id)
    assert invalid.value.code == "process_log_invalid"


def test_kill_without_confirmation_is_not_success_and_keeps_slot(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    record = _launch(registry)
    backend.kill_result = ProcessKillResult(state="unknown", reason_code="signal_unconfirmed")

    with pytest.raises(ProcessKillUnconfirmed) as error:
        registry.kill(ALICE, record.process_id)
    assert error.value.code == "process_kill_unconfirmed"
    poll = registry.poll(ALICE, record.process_id)
    assert poll.record.state == "unknown"
    assert poll.record.live is False
    assert poll.record.kill_requested is True
    assert poll.record.reason_code == "signal_unconfirmed"

    with pytest.raises(ProcessQuotaExceeded):
        _launch(registry)
    with pytest.raises(ProcessKillUnconfirmed):
        registry.kill(ALICE, record.process_id)
    backend.kill_result = None
    confirmed = registry.kill(ALICE, record.process_id)
    assert confirmed.state == "killed"
    assert confirmed.live is False
    assert _launch(registry).state == "running"


def test_backend_unavailable_is_typed_refusal_and_restart_mismatch_is_lost(
    tmp_path: Path,
) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(registry)
    backend.available = False
    for call in (
        lambda: registry.poll(ALICE, record.process_id),
        lambda: registry.log(ALICE, record.process_id, stream="stdout"),
        lambda: registry.kill(ALICE, record.process_id),
        lambda: registry.list_for_run(ALICE),
        lambda: registry.reconcile(ALICE),
    ):
        with pytest.raises(ProcessBackendUnavailable) as unavailable:
            call()
        assert unavailable.value.code == "process_unavailable"
    # Unavailable backend did not mark the process running or killed.
    backend.available = True
    assert registry.poll(ALICE, record.process_id).record.state == "running"
    assert len(backend.kill_calls) == 0

    other = FakeProcessBackend("different-backend")
    mismatched = WorkspaceProcessRegistry(tmp_path / "processes.sqlite3", backend=other)
    poll = mismatched.poll(ALICE, record.process_id)
    assert poll.record.state == "lost"
    assert poll.record.live is False
    assert poll.record.reason_code == "process_backend_mismatch"
    assert poll.stdout.eof is True
    assert mismatched.log(ALICE, record.process_id, stream="stdout").data == b""
    assert other.log_calls == []


def test_backend_mismatch_unknown_is_lost_with_slot_released(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    first = _launch(registry)
    backend.probe_error = RuntimeError("probe transport failed")
    assert registry.poll(ALICE, first.process_id).record.state == "unknown"

    other = FakeProcessBackend("different-backend")
    mismatched = WorkspaceProcessRegistry(
        tmp_path / "processes.sqlite3", backend=other, limits=limits
    )
    reconciled = mismatched.reconcile(ALICE)
    assert len(reconciled) == 1
    assert reconciled[0].process_id == first.process_id
    assert reconciled[0].state == "lost"
    assert reconciled[0].live is False
    assert reconciled[0].reason_code == "process_backend_mismatch"
    assert other.kill_calls == []
    assert other.probe_error is None

    backend.probe_error = None
    second = _launch(registry)
    assert second.state == "running"
    backend.probe_error = RuntimeError("probe transport failed")
    assert registry.poll(ALICE, second.process_id).record.state == "unknown"
    with pytest.raises(ProcessKillUnconfirmed):
        mismatched.kill(ALICE, second.process_id)
    assert other.kill_calls == []
    lost = mismatched.poll(ALICE, second.process_id).record
    assert lost.state == "lost"
    assert lost.live is False
    assert lost.reason_code == "process_backend_mismatch"
    backend.probe_error = None
    assert _launch(registry).state == "running"


@pytest.mark.parametrize("initial_state", ["running", "unknown"])
def test_reconcile_resolves_backend_mismatch_when_new_backend_unavailable(
    tmp_path: Path, initial_state: str
) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    record = _launch(registry)
    if initial_state == "unknown":
        backend.probe_error = RuntimeError("probe transport failed")
        assert registry.poll(ALICE, record.process_id).record.state == "unknown"
    other = FakeProcessBackend("different-backend")
    other.available = False
    mismatched = WorkspaceProcessRegistry(
        tmp_path / "processes.sqlite3", backend=other, limits=limits
    )
    reconciled = mismatched.reconcile(ALICE)
    assert len(reconciled) == 1
    assert reconciled[0].process_id == record.process_id
    assert reconciled[0].state == "lost"
    assert reconciled[0].live is False
    assert reconciled[0].reason_code == "process_backend_mismatch"
    assert other.kill_calls == []
    assert other.available is False
    backend.probe_error = None
    assert _launch(registry).state == "running"


@pytest.mark.parametrize("initial_state", ["running", "unknown"])
def test_list_for_run_resolves_backend_mismatch_when_new_backend_unavailable(
    tmp_path: Path, initial_state: str
) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    record = _launch(registry)
    if initial_state == "unknown":
        backend.probe_error = RuntimeError("probe transport failed")
        assert registry.poll(ALICE, record.process_id).record.state == "unknown"
    other = FakeProcessBackend("different-backend")
    other.available = False
    mismatched = WorkspaceProcessRegistry(
        tmp_path / "processes.sqlite3", backend=other, limits=limits
    )
    rows = mismatched.list_for_run(ALICE)
    assert len(rows) == 1
    assert rows[0].process_id == record.process_id
    assert rows[0].state == "lost"
    assert rows[0].live is False
    assert rows[0].reason_code == "process_backend_mismatch"
    assert other.kill_calls == []
    assert other.available is False
    backend.probe_error = None
    assert _launch(registry).state == "running"


def test_corrupt_running_row_fails_typed_never_live(tmp_path: Path) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(registry)
    db_path = tmp_path / "processes.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE processes
            SET state = 'running', pid = NULL, start_ticks = NULL, cgroup = NULL,
                cgroup_inode = NULL, container_id = NULL
            WHERE process_id = ?
            """,
            (record.process_id,),
        )
    reopened, _ = _registry(tmp_path, backend)
    with pytest.raises(ProcessRegistryCorrupt) as corrupt:
        reopened.poll(ALICE, record.process_id)
    assert corrupt.value.code == "process_registry_corrupt"
    with pytest.raises(ProcessRegistryCorrupt):
        reopened.list_for_run(ALICE)


def test_invalid_launch_input_creates_no_record(tmp_path: Path) -> None:
    registry, backend = _registry(tmp_path)
    with pytest.raises(ProcessInvalidRequest):
        registry.launch(binding=_binding("alice"), run_id="run-1", argv=[])
    with pytest.raises(ProcessInvalidRequest):
        registry.launch(binding=_binding("alice"), run_id="run-1", argv=("bad\x00arg",))
    with pytest.raises(ProcessInvalidRequest):
        registry.launch(
            binding=WorkspaceBinding("ws", "alice", "", "rev"),
            run_id="run-1",
            argv=("echo",),
        )
    assert registry.list_for_run(ALICE) == ()
    assert backend.spawn_calls == []


def test_process_control_errors_inherit_registry_error() -> None:
    assert issubclass(ProcessNotFound, ProcessRegistryError)
    assert issubclass(ProcessBackendUnavailable, ProcessRegistryError)
    assert issubclass(ProcessQuotaExceeded, ProcessRegistryError)


def test_probe_error_marks_unknown_not_running_and_holds_slot(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    record = _launch(registry)
    backend.probe_error = RuntimeError("probe transport failed")
    poll = registry.poll(ALICE, record.process_id)
    assert poll.record.state == "unknown"
    assert poll.record.live is False
    assert poll.record.reason_code == "process_probe_unconfirmed"
    with pytest.raises(ProcessQuotaExceeded):
        _launch(registry)
    backend.probe_error = None
    assert registry.poll(ALICE, record.process_id).record.state == "unknown"
    resolved = registry.reconcile(ALICE)
    assert len(resolved) == 1
    assert resolved[0].state == "killed"
    assert resolved[0].live is False
    assert len(backend.kill_calls) == 1
    assert _launch(registry).state == "running"


def test_kill_backend_unavailable_marks_unknown_and_keeps_slot(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    record = _launch(registry)
    backend.kill_error = ProcessBackendUnavailable("kill backend gone")
    with pytest.raises(ProcessBackendUnavailable) as error:
        registry.kill(ALICE, record.process_id)
    assert error.value.code == "process_unavailable"
    poll = registry.poll(ALICE, record.process_id)
    assert poll.record.state == "unknown"
    assert poll.record.live is False
    assert poll.record.kill_requested is True
    assert poll.record.kill_reason == "stop"
    assert poll.record.reason_code == "process_kill_backend_unavailable"
    assert poll.record.ended_at is not None
    with pytest.raises(ProcessQuotaExceeded):
        _launch(registry)
    backend.kill_error = None
    confirmed = registry.kill(ALICE, record.process_id)
    assert confirmed.state == "killed"
    assert confirmed.live is False
    assert _launch(registry).state == "running"


def test_kill_exception_is_unconfirmed_and_not_success(tmp_path: Path) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(registry)
    backend.kill_error = RuntimeError("kill transport lost")
    with pytest.raises(ProcessKillUnconfirmed) as error:
        registry.kill(ALICE, record.process_id)
    assert error.value.code == "process_kill_unconfirmed"
    poll = registry.poll(ALICE, record.process_id)
    assert poll.record.state == "unknown"
    assert poll.record.live is False
    assert poll.record.reason_code == "process_kill_unconfirmed"


def test_registry_rejects_symlink_and_dangling_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.sqlite3"
    target.write_bytes(b"sentinel")
    os.chmod(target, 0o644)
    link = tmp_path / "processes.sqlite3"
    link.symlink_to(target)
    with pytest.raises(ProcessRegistryError):
        WorkspaceProcessRegistry(link, backend=FakeProcessBackend())
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o644
    assert target.read_bytes() == b"sentinel"

    link.unlink()
    missing = tmp_path / "missing.sqlite3"
    dangling = tmp_path / "dangling-link.sqlite3"
    dangling.symlink_to(missing)
    with pytest.raises(ProcessRegistryError):
        WorkspaceProcessRegistry(dangling, backend=FakeProcessBackend())
    assert not missing.exists()


def test_reopen_existing_registry_rejects_replaced_symlink(tmp_path: Path) -> None:
    registry, backend = _registry(tmp_path)
    record = _launch(registry)
    db_path = tmp_path / "processes.sqlite3"
    moved = tmp_path / "moved.sqlite3"
    os.replace(db_path, moved)
    db_path.symlink_to(moved)
    with pytest.raises(ProcessRegistryError):
        registry.list_for_run(ALICE)
    with pytest.raises(ProcessRegistryError):
        registry.poll(ALICE, record.process_id)
    with pytest.raises(ProcessRegistryError):
        WorkspaceProcessRegistry(db_path, backend=backend)
    assert db_path.is_symlink()
    assert moved.is_file()


def test_registry_file_is_0600_and_existing_wide_mode_is_rejected(tmp_path: Path) -> None:
    registry, _ = _registry(tmp_path)
    db_path = tmp_path / "processes.sqlite3"
    assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o600
    assert registry is not None

    wide_dir = tmp_path / "wide"
    wide_dir.mkdir(mode=0o700)
    wide_path = wide_dir / "processes.sqlite3"
    wide_path.write_bytes(b"")
    os.chmod(wide_path, 0o644)
    with pytest.raises(ProcessRegistryError):
        WorkspaceProcessRegistry(wide_path, backend=FakeProcessBackend())
    assert stat.S_IMODE(os.stat(wide_path).st_mode) == 0o644


def test_reconcile_during_inflight_spawn_keeps_starting_record_and_slot(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    started = threading.Event()
    release = threading.Event()
    backend.spawn_started = started
    backend.spawn_release = release
    outcome: dict[str, Any] = {}

    def do_launch() -> None:
        try:
            outcome["record"] = _launch(registry)
        except BaseException as exc:  # noqa: BLE001 - test captures thread failure
            outcome["error"] = exc

    thread = threading.Thread(target=do_launch)
    thread.start()
    try:
        assert started.wait(timeout=5)
        rows = registry.list_for_run(ALICE)
        assert len(rows) == 1
        process_id = rows[0].process_id
        assert rows[0].state == "starting"
        reconciled = registry.reconcile(ALICE)
        assert len(reconciled) == 1
        assert reconciled[0].state == "starting"
        assert reconciled[0].live is False
        assert registry.poll(ALICE, process_id).record.state == "starting"
        assert registry.poll(ALICE, process_id).stdout.data == b""
        with pytest.raises(ProcessQuotaExceeded):
            _launch(registry)
        with pytest.raises(ProcessKillUnconfirmed):
            registry.kill(ALICE, process_id)
        assert registry.poll(ALICE, process_id).record.state == "starting"
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert "error" not in outcome
    record = outcome["record"]
    assert record.state == "running"
    assert registry.poll(ALICE, record.process_id).record.state == "running"


def test_spawn_identity_preserved_in_unknown_on_state_conflict(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    db_path = tmp_path / "processes.sqlite3"

    def conflict_hook(request: ProcessSpawnRequest) -> None:
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                UPDATE processes
                SET state = 'lost', ended_at = ?, reason_code = 'simulated_conflict'
                WHERE process_id = ?
                """,
                ("2026-12-19T00:00:00+00:00", request.process_id),
            )

    backend.after_spawn = conflict_hook
    with pytest.raises(ProcessSpawnUnconfirmed) as launch_error:
        _launch(registry)
    process_id = launch_error.value.process_id
    assert process_id is not None
    poll = registry.poll(ALICE, process_id)
    assert poll.record.state == "unknown"
    assert poll.record.live is False
    assert poll.record.identity == backend.processes[process_id].identity
    with pytest.raises(ProcessQuotaExceeded):
        _launch(registry)

    backend.after_spawn = None
    reconciled = registry.reconcile(ALICE)
    assert len(reconciled) == 1
    assert reconciled[0].state == "killed"
    assert reconciled[0].live is False
    assert len(backend.kill_calls) == 1
    assert _launch(registry).state == "running"


def test_second_registry_instance_sees_inflight_spawn_marker(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    db_path = tmp_path / "processes.sqlite3"
    second_registry = WorkspaceProcessRegistry(db_path, backend=backend, limits=limits)
    started = threading.Event()
    release = threading.Event()
    backend.spawn_started = started
    backend.spawn_release = release
    outcome: dict[str, Any] = {}

    def do_launch() -> None:
        try:
            outcome["record"] = _launch(registry)
        except BaseException as exc:  # noqa: BLE001 - test captures thread failure
            outcome["error"] = exc

    thread = threading.Thread(target=do_launch)
    thread.start()
    try:
        assert started.wait(timeout=5)
        rows = second_registry.list_for_run(ALICE)
        assert len(rows) == 1
        process_id = rows[0].process_id
        assert rows[0].state == "starting"

        reconciled = second_registry.reconcile(ALICE)
        assert len(reconciled) == 1
        assert reconciled[0].process_id == process_id
        assert reconciled[0].state == "starting"
        assert reconciled[0].live is False

        poll = second_registry.poll(ALICE, process_id)
        assert poll.record.state == "starting"
        assert poll.stdout.data == b""
        with pytest.raises(ProcessQuotaExceeded):
            _launch(second_registry)
        with pytest.raises(ProcessKillUnconfirmed):
            second_registry.kill(ALICE, process_id)
        assert second_registry.poll(ALICE, process_id).record.state == "starting"
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert "error" not in outcome
    record = outcome["record"]
    assert record.state == "running"
    assert second_registry.poll(ALICE, record.process_id).record.state == "running"
    assert second_registry.reconcile(ALICE)[0].state == "running"
    with sqlite3.connect(db_path) as conn:
        attempts = conn.execute("SELECT COUNT(*) FROM process_spawn_attempts").fetchone()[0]
    assert attempts == 0


def test_confirm_spawn_restores_evicted_record_as_unknown(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    db_path = tmp_path / "processes.sqlite3"

    def evict_hook(request: ProcessSpawnRequest) -> None:
        with sqlite3.connect(db_path) as conn:
            conn.execute("DELETE FROM processes WHERE process_id = ?", (request.process_id,))

    backend.after_spawn = evict_hook
    with pytest.raises(ProcessSpawnUnconfirmed) as launch_error:
        _launch(registry)
    process_id = launch_error.value.process_id
    assert process_id is not None
    poll = registry.poll(ALICE, process_id)
    assert poll.record.state == "unknown"
    assert poll.record.live is False
    assert poll.record.identity == backend.processes[process_id].identity
    assert poll.record.reason_code == "process_spawn_record_evicted"
    with pytest.raises(ProcessQuotaExceeded):
        _launch(registry)

    backend.after_spawn = None
    reconciled = registry.reconcile(ALICE)
    assert len(reconciled) == 1
    assert reconciled[0].process_id == process_id
    assert reconciled[0].state == "killed"
    assert reconciled[0].live is False
    assert backend.kill_calls == [process_id]
    assert _launch(registry).state == "running"


def test_expired_attempt_lease_fails_closed_and_preserves_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("core.workspace_process_registry.SPAWN_ATTEMPT_HEARTBEAT_S", 60.0)
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    db_path = tmp_path / "processes.sqlite3"
    second_registry = WorkspaceProcessRegistry(db_path, backend=backend, limits=limits)
    started = threading.Event()
    release = threading.Event()
    backend.spawn_started = started
    backend.spawn_release = release
    outcome: dict[str, Any] = {}

    def do_launch() -> None:
        try:
            outcome["record"] = _launch(registry)
        except BaseException as exc:  # noqa: BLE001 - test captures thread failure
            outcome["error"] = exc

    thread = threading.Thread(target=do_launch)
    thread.start()
    process_id: str | None = None
    try:
        assert started.wait(timeout=5)
        rows = second_registry.list_for_run(ALICE)
        assert len(rows) == 1
        process_id = rows[0].process_id
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE process_spawn_attempts SET lease_expires_at = 0 WHERE process_id = ?",
                (process_id,),
            )
        reconciled = second_registry.reconcile(ALICE)
        assert len(reconciled) == 1
        assert reconciled[0].state == "unknown"
        assert reconciled[0].reason_code == "process_spawn_attempt_expired"
        assert reconciled[0].live is False
        assert reconciled[0].identity is None
        # Lease expiry is not backend proof of stop: repeated reconcile must
        # keep unknown and the quota slot while identity is unavailable.
        again = second_registry.reconcile(ALICE)
        assert len(again) == 1
        assert again[0].state == "unknown"
        assert again[0].live is False
        with pytest.raises(ProcessQuotaExceeded):
            _launch(second_registry)
        with pytest.raises(ProcessKillUnconfirmed):
            second_registry.kill(ALICE, process_id)
        assert second_registry.poll(ALICE, process_id).record.state == "unknown"
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert isinstance(outcome.get("error"), ProcessSpawnUnconfirmed)
    assert process_id is not None
    poll = registry.poll(ALICE, process_id)
    assert poll.record.state == "unknown"
    assert poll.record.live is False
    assert poll.record.identity == backend.processes[process_id].identity
    assert poll.record.reason_code == "process_spawn_state_conflict"
    with pytest.raises(ProcessQuotaExceeded):
        _launch(registry)
    reconciled = registry.reconcile(ALICE)
    assert len(reconciled) == 1
    assert reconciled[0].state == "killed"
    assert reconciled[0].live is False


def test_kill_expired_spawn_attempt_keeps_unknown_and_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("core.workspace_process_registry.SPAWN_ATTEMPT_HEARTBEAT_S", 60.0)
    limits = ProcessRegistryLimits(max_active_processes=1, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    db_path = tmp_path / "processes.sqlite3"
    started = threading.Event()
    release = threading.Event()
    backend.spawn_started = started
    backend.spawn_release = release
    outcome: dict[str, Any] = {}

    def do_launch() -> None:
        try:
            outcome["record"] = _launch(registry)
        except BaseException as exc:  # noqa: BLE001 - test captures thread failure
            outcome["error"] = exc

    thread = threading.Thread(target=do_launch)
    thread.start()
    process_id: str | None = None
    try:
        assert started.wait(timeout=5)
        rows = registry.list_for_run(ALICE)
        assert len(rows) == 1
        process_id = rows[0].process_id
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE process_spawn_attempts SET lease_expires_at = 0 WHERE process_id = ?",
                (process_id,),
            )
        with pytest.raises(ProcessKillUnconfirmed):
            registry.kill(ALICE, process_id)
        poll = registry.poll(ALICE, process_id)
        assert poll.record.state == "unknown"
        assert poll.record.reason_code == "process_spawn_attempt_expired"
        assert poll.record.live is False
        assert poll.record.identity is None
        with pytest.raises(ProcessQuotaExceeded):
            _launch(registry)
        assert registry.reconcile(ALICE)[0].state == "unknown"
    finally:
        release.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert isinstance(outcome.get("error"), ProcessSpawnUnconfirmed)
    assert process_id is not None
    poll = registry.poll(ALICE, process_id)
    assert poll.record.state == "unknown"
    assert poll.record.identity == backend.processes[process_id].identity
    assert poll.record.reason_code == "process_spawn_state_conflict"
    with pytest.raises(ProcessQuotaExceeded):
        _launch(registry)
    reconciled = registry.reconcile(ALICE)
    assert len(reconciled) == 1
    assert reconciled[0].state == "killed"
    assert reconciled[0].live is False


def test_probe_does_not_hold_sqlite_write_lock(tmp_path: Path) -> None:
    limits = ProcessRegistryLimits(max_active_processes=2, max_records=10)
    registry, backend = _registry(tmp_path, limits=limits)
    first = _launch(registry)
    probe_started = threading.Event()
    probe_release = threading.Event()
    backend.probe_started = probe_started
    backend.probe_release = probe_release
    poll_outcome: dict[str, Any] = {}
    launch_outcome: dict[str, Any] = {}

    def do_poll() -> None:
        try:
            poll_outcome["poll"] = registry.poll(ALICE, first.process_id)
        except BaseException as exc:  # noqa: BLE001 - test captures thread failure
            poll_outcome["error"] = exc

    def do_launch() -> None:
        try:
            launch_outcome["record"] = _launch(registry)
        except BaseException as exc:  # noqa: BLE001 - test captures thread failure
            launch_outcome["error"] = exc

    poller = threading.Thread(target=do_poll)
    poller.start()
    launcher: threading.Thread | None = None
    try:
        assert probe_started.wait(timeout=5)
        launcher = threading.Thread(target=do_launch)
        launcher.start()
        launcher.join(timeout=2.0)
        launch_finished_while_probe_blocked = not launcher.is_alive()
    finally:
        probe_release.set()
        poller.join(timeout=5)
        if launcher is not None:
            launcher.join(timeout=5)
    assert launch_finished_while_probe_blocked
    assert "error" not in poll_outcome
    assert poll_outcome["poll"].record.state == "running"
    assert "error" not in launch_outcome
    assert launch_outcome["record"].state == "running"
