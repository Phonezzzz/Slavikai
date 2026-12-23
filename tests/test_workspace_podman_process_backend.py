"""E04-T05 slice 5: rootless Podman backend, durable staging slots and reaper.

Unit tests use a fake ``podman`` CLI executable (real ``RootlessPodmanProfile``
argument/control path, real managed workspace/stage state machine, real
registry) and never contact a live engine. The opt-in live E2E at the bottom
needs a real rootless Podman engine (``SLAVIK_RUN_WORKSPACE_PROCESS_E2E=1``)
and skips with an explicit reason otherwise.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from core import rootless_podman
from core.managed_workspace import ManagedWorkspace, WorkspaceLimits
from core.rootless_podman import (
    QUALIFIED_CAP_DROP,
    QUALIFIED_PYTHON_IMAGE,
    RootlessPodmanProfile,
)
from core.rootless_staging import BoundedStage
from core.run_state_stop import UnifiedStop
from core.task_run_storage import TaskRunStore
from core.workspace_podman_process_backend import (
    RootlessPodmanWorkspaceProcessBackend,
    parse_engine_log,
)
from core.workspace_process_registry import (
    ProcessBackendUnavailable,
    ProcessCaller,
    ProcessKillUnconfirmed,
    ProcessRegistryError,
    ProcessSpawnRejected,
    ProcessSpawnRequest,
    ProcessSpawnUnconfirmed,
    WorkspaceProcessRegistry,
)
from core.workspace_process_service import (
    UnavailableWorkspaceProcessBackend,
    stop_workspace_processes,
)
from shared.task_run import RunScope, RunState, TransitionAuthority
from shared.workspace_binding import WorkspaceBinding, WorkspaceUnavailable
from tests import qualified_e2e_state

LIVE_FLAG = "SLAVIK_RUN_WORKSPACE_PROCESS_E2E"
FAKE_PID = 424242
PROCESS_ID = "a" * 32

_FAKE_PODMAN = r"""#!/usr/bin/env python3
from __future__ import annotations
import hashlib, json, os, shutil, sys, time
from pathlib import Path

STATE = Path(__STATE__)
LOGS = STATE / "logs"
IMAGE = __IMAGE__
CAP_DROP = __CAP_DROP__
RECORD_FILE = STATE / "containers.json"
CALLS = STATE / "calls.jsonl"


def load():
    if not RECORD_FILE.exists():
        return {}
    return json.loads(RECORD_FILE.read_text())


def save(data):
    tmp = RECORD_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(RECORD_FILE)


def log_call(args):
    with CALLS.open("a") as fh:
        fh.write(json.dumps(args) + "\n")


def arg_value(args, flag):
    if flag in args:
        return args[args.index(flag) + 1]
    return None


def build_record(args):
    name = arg_value(args, "--name")
    labels = {}
    for i, item in enumerate(args):
        if item == "--label" and i + 1 < len(args) and "=" in args[i + 1]:
            key, value = args[i + 1].split("=", 1)
            labels[key] = value
        if item.startswith("--label=") and "=" in item[len("--label="):]:
            key, value = item[len("--label="):].split("=", 1)
            labels[key] = value
    image_index = args.index(IMAGE)
    command = args[image_index + 1:]
    workdir = "/workspace"
    for item in args:
        if item.startswith("--workdir="):
            workdir = item.split("=", 1)[1]
    mount = arg_value(args, "--mount") or ""
    source = mount.split("src=", 1)[1].split(",dst=", 1)[0]
    log_driver = arg_value(args, "--log-driver") or "k8s-file"
    log_opt = arg_value(args, "--log-opt") or "max-size=1048576b"
    size = log_opt.split("=", 1)[1] if "=" in log_opt else log_opt
    cid = hashlib.sha256((name + "|" + str(time.time_ns())).encode()).hexdigest()
    logpath = LOGS / cid / "ctr.log"
    logpath.parent.mkdir(parents=True, exist_ok=True)
    logpath.write_bytes(b"")
    env = [
        "PATH=/usr/local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "container=podman",
        "GPG_KEY=7169605F62C751356D054A26A821E680E5FA6305",
        "PYTHON_VERSION=3.12.16",
        "PYTHON_SHA256=b5796915dc45ff745cfb4e990a7e7c93d6f546328a102ce31448d69ebc37575c",
        "LANG=C.UTF-8",
        "HOME=/tmp/home",
    ]
    return cid, {
        "Id": cid,
        "Name": name,
        "Image": IMAGE,
        "OCIRuntime": "runc",
        "State": {
            "Status": "created",
            "Running": False,
            "Pid": 0,
            "ExitCode": 0,
            "Error": "",
        },
        "Config": {
            "WorkingDir": workdir,
            "User": f"{os.geteuid()}:{os.getegid()}",
            "Cmd": command,
            "Tty": False,
            "OpenStdin": False,
            "AttachStdin": False,
            "Entrypoint": None,
            "Volumes": None,
            "Labels": labels,
            "Env": env,
        },
        "HostConfig": {
            "NetworkMode": "none",
            "PortBindings": {},
            "PublishAllPorts": False,
            "Privileged": False,
            "ReadonlyRootfs": True,
            "PidMode": "private",
            "IpcMode": "private",
            "UTSMode": "private",
            "CgroupMode": "private",
            "UsernsMode": "private",
            "Devices": [],
            "CapAdd": [],
            "CapDrop": CAP_DROP,
            "GroupAdd": [],
            "VolumesFrom": None,
            "Links": None,
            "Memory": 268435456,
            "PidsLimit": 64,
            "SecurityOpt": ["no-new-privileges"],
            "RestartPolicy": {"Name": "no", "MaximumRetryCount": 0},
            "AutoRemove": False,
            "LogConfig": {
                "Type": log_driver,
                "Config": None,
                "Path": str(logpath),
                "Tag": "",
                "Size": size,
            },
            "Tmpfs": {"/tmp": "rw,nosuid,nodev,noexec,size=32m,rprivate,tmpcopyup"},
        },
        "EffectiveCaps": None,
        "BoundingCaps": None,
        "Mounts": [
            {
                "Type": "bind",
                "Source": source,
                "Destination": "/workspace",
                "RW": True,
                "Propagation": "rprivate",
                "Options": ["nosuid", "nodev", "rbind"],
            }
        ],
    }


def main():
    args = sys.argv[1:]
    STATE.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    log_call(args)
    if not args:
        return 1
    cmd = args[0]
    data = load()
    if cmd == "create":
        if (STATE / "fail_create").exists():
            sys.stderr.write("create refused\n")
            return 1
        cid, record = build_record(args[1:])
        data[cid] = record
        save(data)
        sys.stdout.write(cid + "\n")
        return 0
    if cmd == "start":
        cid = args[-1]
        if (STATE / "fail_start").exists() or cid not in data:
            return 1
        state = data[cid]["State"]
        if (STATE / "exit_on_start").exists():
            state.update(Status="exited", Running=False, Pid=0, ExitCode=0)
        else:
            state.update(Status="running", Running=True, Pid=__FAKE_PID__, ExitCode=0)
        save(data)
        sys.stdout.write(cid + "\n")
        return 0
    if cmd == "stop":
        cid = args[-1]
        if (STATE / "fail_stop").exists() or cid not in data:
            return 1
        data[cid]["State"].update(Status="exited", Running=False, Pid=0, ExitCode=143)
        save(data)
        sys.stdout.write(cid + "\n")
        return 0
    if cmd == "rm":
        cid = args[-1]
        if (STATE / "fail_rm").exists():
            sys.stderr.write("rm refused\n")
            return 1
        if (STATE / "rm_keeps_container").exists():
            sys.stdout.write(cid + "\n")
            return 0
        if cid in data:
            del data[cid]
            save(data)
            shutil.rmtree(LOGS / cid, ignore_errors=True)
            sys.stdout.write(cid + "\n")
            return 0
        if "--ignore" in args:
            return 0
        sys.stderr.write("no such container\n")
        return 1
    if cmd == "inspect":
        cid = args[-1]
        if (STATE / "fail_inspect").exists() or cid not in data:
            sys.stderr.write("Error: inspect unavailable\n")
            return 125
        sys.stdout.write(json.dumps([data[cid]]))
        return 0
    if cmd == "container" and len(args) >= 3 and args[1] == "exists":
        if (STATE / "fail_exists").exists():
            sys.stderr.write("Error: engine unavailable\n")
            return 125
        return 0 if args[2] in data else 1
    if cmd == "ps":
        names = [record["Name"] for record in data.values()]
        if "--format" in args and args[args.index("--format") + 1] == "json":
            items = [
                {"Id": cid, "Names": [record["Name"]]}
                for cid, record in data.items()
                if "slavikai.process.id" in record["Config"]["Labels"]
            ]
            sys.stdout.write(json.dumps(items))
            return 0
        sys.stdout.write("\n".join(names))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
"""


class _RecordingPool:
    def __init__(self, profile: RootlessPodmanProfile, root: Path) -> None:
        self.profile = profile
        self.root = root
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for index in range(2):
            (root / f"slot-{index}").mkdir(mode=0o700, exist_ok=True)
        self.execution_revision = "env-rev"
        self.available = True
        self.prepared = 0
        self.released_unstarted: list[BoundedStage] = []
        self.released_unpublished: list[BoundedStage] = []
        self.released_reconciled: list[BoundedStage] = []
        self.allocations: dict[Path, BoundedStage] = {}
        self.refuse_reconcile = False

    def check_current(self) -> None:
        if not self.available:
            raise WorkspaceUnavailable("staging pool unavailable")

    def check_stage(self, bounded: BoundedStage) -> None:
        return None

    def prepare(
        self,
        workspace: ManagedWorkspace,
        snapshot: Any,
        *,
        excluded_slots: Any = (),
    ) -> BoundedStage:
        self.prepared += 1
        excluded = frozenset(excluded_slots)
        for slot in sorted(self.root.iterdir()):
            if slot.name in excluded or not slot.is_dir():
                continue
            if any(slot.iterdir()):
                continue
            operation = slot / ("operation-" + uuid.uuid4().hex)
            operation.mkdir(mode=0o700)
            stage = workspace.stage(snapshot, storage=operation)
            info = stage.root.stat()
            bounded = BoundedStage(stage, self, stage.root, operation, (info.st_dev, info.st_ino))
            self.allocations[operation] = bounded
            return bounded
        raise WorkspaceUnavailable("bounded staging slots exhausted")

    @staticmethod
    def _discard(bounded: BoundedStage) -> None:
        shutil.rmtree(bounded.operation_root, ignore_errors=True)

    def release_unstarted(self, bounded: BoundedStage) -> None:
        self.released_unstarted.append(bounded)
        self.allocations.pop(bounded.operation_root, None)
        self._discard(bounded)

    def release_unpublished(self, bounded: BoundedStage) -> None:
        self.released_unpublished.append(bounded)
        self.allocations.pop(bounded.operation_root, None)
        self._discard(bounded)

    def has_allocation(self, operation_root: Path) -> bool:
        # A refused release means the pool still holds the allocation.
        return self.refuse_reconcile or operation_root in self.allocations

    def release_reconciled(self, operation_root: Path) -> bool:
        if self.refuse_reconcile:
            return False
        bounded = self.allocations.pop(operation_root, None)
        if bounded is None:
            return False
        self.released_reconciled.append(bounded)
        self._discard(bounded)
        return True


class _Harness:
    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, max_log_bytes: int = 4096
    ):
        self.tmp_path = tmp_path
        self.max_log_bytes = max_log_bytes
        self.profile_root = tmp_path / "root"
        self.profile_root.mkdir(mode=0o700)
        self.state_dir = self.profile_root / "engine"
        self.state_dir.mkdir(mode=0o700)
        self.engine = self.state_dir
        self.calls_path = self.engine / "calls.jsonl"
        self.containers_path = self.engine / "containers.json"
        script = tmp_path / "fake_podman.py"
        script.write_text(
            _FAKE_PODMAN.replace("__STATE__", repr(str(self.engine)))
            .replace("__IMAGE__", repr(QUALIFIED_PYTHON_IMAGE))
            .replace("__CAP_DROP__", repr(list(QUALIFIED_CAP_DROP)))
            .replace("__FAKE_PID__", str(FAKE_PID))
        )
        self.profile = RootlessPodmanProfile(
            self.profile_root, os.geteuid(), os.getegid(), "test-rev", (), ()
        )
        monkeypatch.setattr(RootlessPodmanProfile, "check_current", lambda _self: None)
        monkeypatch.setattr(
            RootlessPodmanProfile, "argv", lambda _self: [sys.executable, str(script)]
        )
        monkeypatch.setattr(
            RootlessPodmanProfile,
            "environment",
            lambda _self: {"LANG": "C.UTF-8", "PATH": "/usr/bin:/bin"},
        )
        self.proc = {"start_ticks": 777, "cgroup": None}

        def fake_proc_identity(uid: int, pid: int, current_container_id: str) -> tuple[int, str]:
            assert pid == FAKE_PID
            cgroup = self.proc["cgroup"]
            if cgroup is None:
                cgroup = (
                    f"/user.slice/user-{uid}.slice/user@1000.service/app.slice/"
                    f"libpod-{current_container_id}.scope"
                )
            return int(self.proc["start_ticks"]), cgroup

        monkeypatch.setattr(rootless_podman, "_proc_process_identity", fake_proc_identity)
        self.pool = _RecordingPool(self.profile, self.profile_root / "staging")
        parent = tmp_path / "managed"
        parent.mkdir(mode=0o700)
        self.workspace = ManagedWorkspace.create(parent, principal_id="alice")
        scripts = self.workspace.root / "scripts"
        scripts.mkdir()
        (scripts / "run.py").write_text("print('ok')\n", encoding="utf-8")
        self.binding = replace(
            self.workspace.bind(principal_id="alice", session_id="s1"),
            environment_revision="env-rev",
        )
        self.backend = RootlessPodmanWorkspaceProcessBackend(
            self.profile,
            limits=WorkspaceLimits(1024, 65536, 50, 8),
            staging_pool=self.pool,  # type: ignore[arg-type]
            workspace=self.workspace,
            max_log_bytes=max_log_bytes,
            log_state_root=tmp_path / "logs",
            stage_state_root=self.profile_root / "workspace-process-stages",
            identity_timeout_s=0.2,
            poll_interval_s=0.01,
        )
        self.registry = WorkspaceProcessRegistry(
            tmp_path / "processes.sqlite3", backend=self.backend
        )
        self.caller = ProcessCaller("alice", "run-1")
        self._last_pid = PROCESS_ID

    def restart(self) -> _Harness:
        """Simulate a server restart: ephemeral slot dirs vanish, durable state stays."""
        for slot in (self.profile_root / "staging").glob("slot-*"):
            for child in slot.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
        self.pool = _RecordingPool(self.profile, self.profile_root / "staging")
        self.backend = RootlessPodmanWorkspaceProcessBackend(
            self.profile,
            limits=WorkspaceLimits(1024, 65536, 50, 8),
            staging_pool=self.pool,  # type: ignore[arg-type]
            workspace=self.workspace,
            max_log_bytes=self.max_log_bytes,
            log_state_root=self.tmp_path / "logs",
            stage_state_root=self.profile_root / "workspace-process-stages",
            identity_timeout_s=0.2,
            poll_interval_s=0.01,
        )
        self.registry = WorkspaceProcessRegistry(
            self.tmp_path / "processes.sqlite3", backend=self.backend
        )
        return self

    def mark_record(self, process_id: str, state: str) -> None:
        conn = sqlite3.connect(self.tmp_path / "processes.sqlite3")
        try:
            conn.execute(
                "UPDATE processes SET state = ?, ended_at = ? WHERE process_id = ?",
                (state, "2026-12-22T00:00:00+00:00", process_id),
            )
            conn.commit()
        finally:
            conn.close()

    def calls(self) -> list[list[str]]:
        if not self.calls_path.exists():
            return []
        return [json.loads(line) for line in self.calls_path.read_text().splitlines() if line]

    def commands(self, name: str) -> list[list[str]]:
        return [call for call in self.calls() if call and call[0] == name]

    def containers(self) -> dict[str, Any]:
        if not self.containers_path.exists():
            return {}
        return json.loads(self.containers_path.read_text())

    def launch(self, process_id: str = PROCESS_ID) -> Any:
        record = self.registry.launch(
            binding=self.binding,
            run_id=self.caller.run_id,
            argv=("python3", "scripts/run.py"),
            caller=self.caller,
        )
        self._last_pid = record.process_id
        return record

    def container(self, process_id: str | None = None) -> tuple[str, dict[str, Any]]:
        wanted = process_id or self._last_pid
        for cid, record in self.containers().items():
            if record["Name"] == f"slavikai-workspace-{wanted}":
                return cid, record
        raise AssertionError("container not found")


def _engine_log_line(stream: str, payload: str) -> bytes:
    return f"2026-12-22T00:00:00.000000000+00:00 {stream} F {payload}\n".encode()


def _engine_log_partial(stream: str, payload: str) -> bytes:
    """conmon writes a P record with its own trailing newline added."""
    return f"2026-12-22T00:00:00.000000000+00:00 {stream} P {payload}\n".encode()


def test_spawn_returns_container_identity_and_uses_engine_log_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    assert record.state == "running"
    assert record.live is True
    assert record.identity is not None
    assert len(record.identity.container_id or "") == 64
    assert record.identity.pid == FAKE_PID
    assert record.identity.start_ticks == 777
    assert f"libpod-{record.identity.container_id}.scope" in record.identity.cgroup
    create = h.commands("create")[0]
    assert "--log-driver=k8s-file" in create
    assert "--log-opt" in create and "max-size=4096b" in create
    assert "--label" in create and f"slavikai.process.id={record.process_id}" in create
    assert "--cap-drop=ALL" in create and "--read-only" in create
    assert "--network=none" in create
    assert record.process_id in h.backend._stages
    assert h.pool.released_unpublished == []


def test_spawn_refuses_bad_argv_missing_script_and_stale_binding_before_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    for argv in (
        ("sh", "-c", "id"),
        ("python3", "../escape.py"),
        ("python3", "scripts/missing.py"),
        ("python3", "scripts/run.py", "extra"),
    ):
        with pytest.raises(ProcessSpawnRejected):
            h.backend.spawn(ProcessSpawnRequest(PROCESS_ID, h.binding, "run-1", argv))
    stale = replace(h.binding, revision="old-revision")
    with pytest.raises(ProcessSpawnRejected):
        h.backend.spawn(
            ProcessSpawnRequest(PROCESS_ID, stale, "run-1", ("python3", "scripts/run.py"))
        )
    other = WorkspaceBinding(h.binding.workspace_id, "bob", "s2", h.binding.revision, "env-rev")
    with pytest.raises(ProcessSpawnRejected):
        h.backend.spawn(
            ProcessSpawnRequest(PROCESS_ID, other, "run-1", ("python3", "scripts/run.py"))
        )
    assert h.commands("create") == []
    assert h.commands("start") == []
    assert h.pool.prepared == 0


def test_probe_reports_running_and_fails_closed_on_pid_reuse_and_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    observed = h.backend.probe(record)
    assert observed.state == "running"
    assert observed.identity == record.identity

    h.proc["start_ticks"] = 778
    mismatch = h.backend.probe(record)
    assert mismatch.state == "lost"
    assert mismatch.reason_code == "process_identity_mismatch"
    assert h.commands("stop") == []
    assert h.backend.probe(record).state == "lost"

    h.proc["start_ticks"] = 777
    cid, container = h.container(record.process_id)
    containers = h.containers()
    containers[cid]["Config"]["Labels"]["slavikai.process.id"] = "b" * 32
    h.containers_path.write_text(json.dumps(containers))
    ownership = h.backend.probe(record)
    assert ownership.state == "unknown"
    assert ownership.reason_code == "process_inspect_unavailable"
    assert container["State"]["Running"] is True


def test_probe_exited_settles_container_releases_stage_and_keeps_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    cid, container = h.container(process_id)
    logpath = Path(container["HostConfig"]["LogConfig"]["Path"])
    logpath.write_bytes(_engine_log_line("stdout", "done") + _engine_log_line("stderr", "warn"))
    containers = h.containers()
    containers[cid]["State"].update(Status="exited", Running=False, Pid=0, ExitCode=7)
    h.containers_path.write_text(json.dumps(containers))
    polled = h.registry.poll(h.caller, process_id)
    assert polled.record.state == "exited"
    assert polled.record.exit_code == 7
    assert polled.record.live is False
    assert cid not in h.containers()
    assert len(h.pool.released_unpublished) == 1
    assert process_id not in h.backend._stages
    fragment = h.registry.log(h.caller, process_id, stream="stdout")
    assert fragment.data == b"done\n"
    assert fragment.eof is True
    stderr = h.registry.log(h.caller, process_id, stream="stderr")
    assert stderr.data == b"warn\n"


def test_kill_is_confirmed_idempotent_and_releases_container_and_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    cid, container = h.container(process_id)
    Path(container["HostConfig"]["LogConfig"]["Path"]).write_bytes(
        _engine_log_line("stdout", "before-kill")
    )
    killed = h.registry.kill(h.caller, process_id, reason="test_stop")
    assert killed.state == "killed"
    assert killed.exit_code == 143
    assert killed.signal == 15
    assert killed.live is False
    assert cid not in h.containers()
    assert len(h.commands("stop")) == 1
    assert len(h.pool.released_unpublished) == 1
    repeat = h.registry.kill(h.caller, process_id, reason="test_stop")
    assert repeat.state == "killed"
    assert len(h.commands("stop")) == 1
    logged = h.registry.log(h.caller, process_id, stream="stdout")
    assert logged.data == b"before-kill\n"
    assert logged.eof is True


def test_unconfirmed_kill_stays_unknown_and_repeat_kill_confirms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    (h.engine / "fail_stop").write_text("1")
    with pytest.raises(ProcessKillUnconfirmed):
        h.registry.kill(h.caller, process_id, reason="test_stop")
    pending = h.registry.list_for_run(h.caller, refresh=False)[0]
    assert pending.state == "unknown"
    assert pending.kill_requested is True
    assert pending.live is False
    assert record.process_id == pending.process_id
    assert h.container()[1]["State"]["Running"] is True
    (h.engine / "fail_stop").unlink()
    confirmed = h.registry.kill(h.caller, process_id, reason="test_stop")
    assert confirmed.state == "killed"
    assert h.containers() == {}
    assert len(h.pool.released_unpublished) == 1


def test_logs_parse_rotation_offsets_and_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch, max_log_bytes=64)
    record = h.launch()
    process_id = record.process_id
    cid, container = h.container(process_id)
    logpath = Path(container["HostConfig"]["LogConfig"]["Path"])
    logpath.write_bytes(
        _engine_log_line("stdout", "first")
        + _engine_log_line("stderr", "err")
        + _engine_log_line("stdout", "second")
    )
    first = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    assert first.data == b"first\nsecond\n"
    assert first.retained_from == 0
    assert first.total_bytes == len(b"first\nsecond\n")
    assert first.truncated is False
    assert first.eof is False
    err = h.registry.log(h.caller, process_id, stream="stderr")
    assert err.data == b"err\n"

    # Engine-side rotation drops the first line and appends a new one. The
    # logical total grows honestly and old offsets become truncated.
    logpath.write_bytes(_engine_log_line("stdout", "second") + _engine_log_line("stdout", "third"))
    rotated = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    assert rotated.data == b"second\nthird\n"
    assert rotated.retained_from == len(b"first\n")
    assert rotated.truncated is True
    assert rotated.total_bytes == len(b"first\nsecond\nthird\n")

    # Bounded cut keeps only the newest max_log_bytes bytes of the stream.
    logpath.write_bytes(_engine_log_line("stdout", "x" * 80) + _engine_log_line("stdout", "tail"))
    bounded = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    assert len(bounded.data) == 64
    assert bounded.retained_from == rotated.total_bytes + len(b"x" * 80 + b"\ntail\n") - 64
    assert bounded.total_bytes == bounded.retained_from + 64
    assert bounded.truncated is True
    assert parse_engine_log(b"bad line\n") == {"stdout": b"", "stderr": b""}


def test_repeated_log_tail_after_bounded_cut_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch, max_log_bytes=64)
    record = h.launch()
    process_id = record.process_id
    _, container = h.container(process_id)
    logpath = Path(container["HostConfig"]["LogConfig"]["Path"])
    lines = [f"line-{index}-" + "x" * 20 + "\n" for index in range(4)]
    expected_full = "".join(lines).encode()
    assert len(expected_full) > 64
    logpath.write_bytes(b"".join(_engine_log_line("stdout", line.rstrip("\n")) for line in lines))

    first = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    second = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    third = h.backend.log_tail(record, "stdout")
    assert first.data == second.data == third.tail == expected_full[-64:]
    assert first.total_bytes == len(expected_full)
    assert second.total_bytes == len(expected_full)
    assert third.total_bytes == len(expected_full)
    expected_retained = len(expected_full) - 64
    assert first.retained_from == second.retained_from == third.retained_from == expected_retained
    assert first.truncated is True and second.truncated is True

    # New output beyond the retained tail grows the total only by the new line.
    new_line = "line-4-" + "y" * 20
    logpath.write_bytes(
        b"".join(_engine_log_line("stdout", line.rstrip("\n")) for line in lines)
        + _engine_log_line("stdout", new_line)
    )
    appended = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    expected_total = len(expected_full) + len(new_line.encode()) + 1
    assert appended.total_bytes == expected_total
    assert appended.retained_from == expected_total - 64
    assert appended.data == (expected_full + (new_line + "\n").encode())[-64:]


def test_unavailable_log_snapshot_preserves_offsets_and_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch, max_log_bytes=64)
    record = h.launch()
    process_id = record.process_id
    _, container = h.container(process_id)
    logpath = Path(container["HostConfig"]["LogConfig"]["Path"])
    original_log = (
        _engine_log_line("stdout", "first")
        + _engine_log_line("stderr", "err")
        + _engine_log_line("stdout", "second")
    )
    logpath.write_bytes(original_log)

    first = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    state_path = h.backend._log_state_path(process_id)
    seen_path = h.backend._seen_path(process_id, "stdout")
    state_before = state_path.read_bytes()
    seen_before = seen_path.read_bytes()
    assert first.data == b"first\nsecond\n"
    assert first.total_bytes == len(b"first\nsecond\n")

    # The engine log source disappears temporarily: this is "no snapshot",
    # not a confirmed empty window.
    logpath.unlink()
    try:
        outage = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
        backend_outage = h.backend.log_tail(record, "stdout")
    finally:
        logpath.write_bytes(original_log)
    assert outage.data == first.data
    assert outage.next_offset == first.next_offset
    assert outage.retained_from == first.retained_from
    assert outage.total_bytes == first.total_bytes
    assert backend_outage.tail == b"first\nsecond\n"
    assert backend_outage.total_bytes == first.total_bytes
    assert backend_outage.retained_from == first.retained_from
    assert state_path.read_bytes() == state_before
    assert seen_path.read_bytes() == seen_before

    # After recovery only the genuinely new line is counted, exactly once.
    logpath.write_bytes(original_log + _engine_log_line("stdout", "third"))
    recovered = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    assert recovered.total_bytes == first.total_bytes + len(b"third\n")
    assert recovered.data == b"first\nsecond\nthird\n"
    repeat = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    assert repeat.total_bytes == recovered.total_bytes
    assert repeat.retained_from == recovered.retained_from
    assert repeat.data == recovered.data


def test_concurrent_poll_and_log_preserve_state_and_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch, max_log_bytes=64)
    record = h.launch()
    process_id = record.process_id
    _, container = h.container(process_id)
    logpath = Path(container["HostConfig"]["LogConfig"]["Path"])
    initial_log = _engine_log_line("stdout", "out-1") + _engine_log_line("stderr", "err-1")
    logpath.write_bytes(initial_log)

    entered = threading.Event()
    release = threading.Event()
    first_save_lock = threading.Lock()
    first_save = [True]
    original_save = h.backend._save_log_state

    def gated_save(saved_process_id: str, state: dict[str, dict[str, object]]) -> None:
        block = False
        with first_save_lock:
            if first_save[0]:
                first_save[0] = False
                block = True
        if block:
            entered.set()
            assert release.wait(5.0)
        original_save(saved_process_id, state)

    monkeypatch.setattr(h.backend, "_save_log_state", gated_save)
    results: dict[str, Any] = {}
    errors: list[BaseException] = []

    def run_log() -> None:
        try:
            results["log"] = h.registry.log(
                h.caller, process_id, stream="stdout", offset=0, max_bytes=4096
            )
        except BaseException as exc:  # noqa: BLE001 - captured for assertion
            errors.append(exc)

    def run_poll() -> None:
        try:
            results["poll"] = h.registry.poll(h.caller, process_id)
        except BaseException as exc:  # noqa: BLE001 - captured for assertion
            errors.append(exc)

    log_thread = threading.Thread(target=run_log)
    log_thread.start()
    assert entered.wait(5.0)
    poll_thread = threading.Thread(target=run_poll)
    poll_thread.start()
    time.sleep(0.1)
    release.set()
    log_thread.join(5.0)
    poll_thread.join(5.0)
    assert not log_thread.is_alive() and not poll_thread.is_alive()
    assert errors == []
    assert results["log"].data == b"out-1\n"
    assert results["poll"].stdout.data == b"out-1\n"
    assert results["poll"].stderr.data == b"err-1\n"

    state_path = h.backend._log_state_path(process_id)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["stdout"]["total"] == len(b"out-1\n")
    assert state["stderr"]["total"] == len(b"err-1\n")

    # The next output grows both streams exactly once and never rolls back.
    logpath.write_bytes(
        initial_log + _engine_log_line("stdout", "out-2") + _engine_log_line("stderr", "err-2")
    )
    next_poll = h.registry.poll(
        h.caller, process_id, stdout_offset=0, stderr_offset=0, max_bytes=4096
    )
    assert next_poll.stdout.total_bytes == len(b"out-1\nout-2\n")
    assert next_poll.stderr.total_bytes == len(b"err-1\nerr-2\n")
    assert next_poll.stdout.total_bytes >= results["log"].total_bytes
    assert next_poll.stderr.total_bytes >= results["poll"].stderr.total_bytes
    repeat = h.registry.poll(h.caller, process_id, stdout_offset=0, stderr_offset=0, max_bytes=4096)
    assert repeat.stdout.total_bytes == next_poll.stdout.total_bytes
    assert repeat.stderr.total_bytes == next_poll.stderr.total_bytes
    final_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert final_state["stdout"]["total"] == len(b"out-1\nout-2\n")
    assert final_state["stderr"]["total"] == len(b"err-1\nerr-2\n")


def test_log_state_lock_blocks_another_consumer_until_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch, max_log_bytes=64)
    record = h.launch()
    process_id = record.process_id
    _, container = h.container(process_id)
    Path(container["HostConfig"]["LogConfig"]["Path"]).write_bytes(
        _engine_log_line("stdout", "one")
    )
    lock_path = h.backend._private_log_root() / f"{process_id}.lock"
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    done = threading.Event()
    errors: list[BaseException] = []

    def read_tail() -> None:
        try:
            h.backend.log_tail(record, "stdout")
        except BaseException as exc:  # noqa: BLE001 - captured for assertion
            errors.append(exc)
        finally:
            done.set()

    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        thread = threading.Thread(target=read_tail)
        thread.start()
        assert done.wait(0.2) is False
        fcntl.flock(fd, fcntl.LOCK_UN)
        thread.join(5.0)
        assert not thread.is_alive()
        assert done.is_set()
        assert errors == []
    finally:
        os.close(fd)


def test_engine_log_partial_records_join_without_inserted_newlines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch, max_log_bytes=4096)
    record = h.launch()
    process_id = record.process_id
    _, container = h.container(process_id)
    logpath = Path(container["HostConfig"]["LogConfig"]["Path"])
    long_line = "L" * 20000 + "\n"
    raw = (
        _engine_log_partial("stdout", long_line[:8192])
        + _engine_log_partial("stdout", long_line[8192:16384])
        + f"2026-12-22T00:00:00.000000000+00:00 stdout F {long_line[16384:]}".encode()
    )
    assert parse_engine_log(raw)["stdout"] == long_line.encode()
    assert b"\n" not in parse_engine_log(raw)["stdout"][:-1]
    logpath.write_bytes(raw)
    log = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    # Only the real final newline is present; no conmon newlines were inserted.
    assert log.data == long_line.encode()[-4096:]
    assert log.data.count(b"\n") == 1
    assert log.total_bytes == len(long_line)
    assert log.retained_from == len(long_line) - 4096

    # Output without a final newline arrives as trailing P records only.
    no_newline = "no-newline-part1-no-newline-part2"
    stderr_raw = _engine_log_partial("stderr", no_newline[:10]) + _engine_log_partial(
        "stderr", no_newline[10:]
    )
    assert parse_engine_log(stderr_raw)["stderr"] == no_newline.encode()
    logpath.write_bytes(stderr_raw)
    err = h.registry.log(h.caller, process_id, stream="stderr", offset=0, max_bytes=4096)
    assert err.data == no_newline.encode()
    assert err.total_bytes == len(no_newline)
    assert err.retained_from == 0


def test_engine_log_carriage_return_stays_inside_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch, max_log_bytes=4096)
    record = h.launch()
    process_id = record.process_id
    _, container = h.container(process_id)
    logpath = Path(container["HostConfig"]["LogConfig"]["Path"])
    full_line = "prog 10%\rprog 20%\n"
    full_raw = f"2026-12-22T00:00:00.000000000+00:00 stdout F {full_line}".encode()
    assert parse_engine_log(full_raw)["stdout"] == full_line.encode()
    assert parse_engine_log(full_raw)["stderr"] == b""
    logpath.write_bytes(full_raw)
    log = h.registry.log(h.caller, process_id, stream="stdout", offset=0, max_bytes=4096)
    assert log.data == full_line.encode()
    assert log.total_bytes == len(full_line)
    assert log.retained_from == 0

    # A partial P record keeps its \r and joins with the following F record.
    partial_raw = (
        _engine_log_partial("stderr", "progress 10%\rprogress 20%")
        + b"2026-12-22T00:00:00.000000000+00:00 stderr F done\n"
    )
    assert parse_engine_log(partial_raw)["stderr"] == b"progress 10%\rprogress 20%done\n"
    logpath.write_bytes(partial_raw)
    err = h.registry.log(h.caller, process_id, stream="stderr", offset=0, max_bytes=4096)
    expected = b"progress 10%\rprogress 20%done\n"
    assert err.data == expected
    assert err.total_bytes == len(expected)
    assert err.retained_from == 0


def test_unavailable_podman_is_typed_and_does_not_claim_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    h.pool.available = False
    assert h.backend.is_available() is False
    assert h.registry.is_available() is False
    with pytest.raises(ProcessBackendUnavailable):
        h.backend.probe(record)
    with pytest.raises(ProcessBackendUnavailable):
        h.backend.kill(record)
    with pytest.raises(ProcessBackendUnavailable):
        h.backend.log_tail(record, "stdout")
    with pytest.raises(ProcessBackendUnavailable):
        h.backend.spawn(
            ProcessSpawnRequest("c" * 32, h.binding, "run-1", ("python3", "scripts/run.py"))
        )
    with pytest.raises(ProcessBackendUnavailable):
        h.registry.poll(h.caller, record.process_id)
    assert h.container()[1]["State"]["Running"] is True


def test_spawn_fast_exit_is_unconfirmed_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    (h.engine / "exit_on_start").write_text("1")
    with pytest.raises(ProcessSpawnUnconfirmed):
        h.launch()
    assert h.containers() == {}
    assert len(h.pool.released_unpublished) == 1
    records = h.registry.list_for_run(h.caller, refresh=False)
    assert len(records) == 1 and records[0].state == "unknown"
    reconciled = h.registry.reconcile(h.caller)
    assert reconciled[0].state == "lost"


def test_census_empty_is_complete_and_unreadable_is_not_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("alice", "s1")
    admitted = store.admit(
        scope,
        request_key="req-1",
        goal="process",
        mode="auto",
        request_fingerprint="a" * 64,
    )
    run = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    stop = UnifiedStop(store)
    empty = stop_workspace_processes(stop, h.registry, scope.principal_id, run.task_run_id)
    assert empty.census_complete is True
    assert empty.expected_targets == ()
    assert empty.stopped is False
    assert empty.reason_code == "no_targets"

    h.launch()
    ran = stop_workspace_processes(stop, h.registry, scope.principal_id, "run-1")
    assert ran.census_complete is True
    assert ran.stopped is True
    assert h.containers() == {}

    def broken_list(caller: Any, *, refresh: bool = True):
        del caller, refresh
        raise ProcessRegistryError("registry unreadable")

    monkeypatch.setattr(h.registry, "list_for_run", broken_list)
    unreadable = stop_workspace_processes(stop, h.registry, scope.principal_id, run.task_run_id)
    assert unreadable.census_complete is False
    assert unreadable.unconfirmed is True


def test_backend_constructs_directly_over_qualified_primitives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    limits = WorkspaceLimits(1024, 65536, 50, 8)
    built = RootlessPodmanWorkspaceProcessBackend(
        h.profile,
        limits=limits,
        staging_pool=h.pool,  # type: ignore[arg-type]
        workspace_pool=object(),  # type: ignore[arg-type]
    )
    assert built.name == "podman-rootless"
    assert built.profile is h.profile
    default = UnavailableWorkspaceProcessBackend()
    assert default.name == "unavailable"
    assert default.is_available() is False


def test_restart_live_container_adopts_slot_without_release_or_recapture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    binding = h.backend._stage_ledger.get(process_id)
    assert binding is not None
    assert binding.slot == "slot-0"
    assert binding.container_id == record.identity.container_id

    h.restart()
    report = h.backend.reconcile_staging(h.registry)
    assert report.degraded is False
    entry = report.for_process(process_id)
    assert entry is not None and entry.outcome == "adopted"
    # The slot stays held and the container is untouched.
    assert h.backend._stage_ledger.get(process_id) == binding
    assert h.backend._stage_ledger.held_slots() == frozenset({"slot-0"})
    assert h.pool.released_unpublished == []
    assert h.commands("stop") == [] and h.commands("rm") == []
    assert h.container(process_id)[0] == binding.container_id

    # Registry reconciliation finds the process by identity, still running.
    reconciled = h.registry.reconcile(h.caller)
    assert len(reconciled) == 1
    assert reconciled[0].process_id == process_id
    assert reconciled[0].state == "running"
    assert reconciled[0].identity == record.identity
    assert reconciled[0].live is True

    # The held slot is not captured again: the next spawn uses the free slot.
    second = h.launch()
    second_binding = h.backend._stage_ledger.get(second.process_id)
    assert second_binding is not None
    assert second_binding.slot == "slot-1"
    assert h.backend._stage_ledger.get(process_id) == binding


def test_orphan_container_reaped_releases_slot_only_after_confirmed_rm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    h.mark_record(process_id, "lost")
    (h.engine / "fail_rm").write_text("1")

    failed = h.backend.reap_orphans(h.registry)
    failed_entry = failed.for_process(process_id)
    assert failed_entry is not None and failed_entry.outcome == "unconfirmed"
    assert failed_entry.reason_code == "container_remove_unconfirmed"
    assert h.backend._stage_ledger.get(process_id) is not None
    assert h.pool.released_unpublished == []
    assert f"slavikai-workspace-{process_id}" in {rec["Name"] for rec in h.containers().values()}

    (h.engine / "rm_keeps_container").write_text("1")
    (h.engine / "fail_rm").unlink()
    kept = h.backend.reap_orphans(h.registry)
    kept_entry = kept.for_process(process_id)
    assert kept_entry is not None and kept_entry.outcome == "unconfirmed"
    assert h.backend._stage_ledger.get(process_id) is not None
    assert h.pool.released_unpublished == []
    (h.engine / "rm_keeps_container").unlink()

    reaped = h.backend.reap_orphans(h.registry)
    reaped_entry = reaped.for_process(process_id)
    assert reaped_entry is not None and reaped_entry.outcome == "released"
    assert h.backend._stage_ledger.get(process_id) is None
    assert len(h.pool.released_unpublished) == 1
    assert all(rec["Name"] != f"slavikai-workspace-{process_id}" for rec in h.containers().values())
    repeat = h.backend.reap_orphans(h.registry)
    assert repeat.entries == ()
    assert len(h.pool.released_unpublished) == 1

    # A labelled container without any ledger entry is discovered by listing
    # and removed after a confirmed rm; no slot remains held.
    second = h.launch()
    second_id = second.process_id
    assert h.backend._stage_ledger.remove(second_id) is True
    h.mark_record(second_id, "lost")
    orphan = h.backend.reap_orphans(h.registry)
    orphan_entry = orphan.for_process(second_id)
    assert orphan_entry is not None and orphan_entry.outcome == "released"
    assert all(rec["Name"] != f"slavikai-workspace-{second_id}" for rec in h.containers().values())
    assert len(h.pool.released_unpublished) == 2
    assert h.pool.allocations == {}


def test_container_missing_probe_and_kill_release_stage_and_record_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    binding = h.backend._stage_ledger.get(process_id)
    assert binding is not None
    containers = h.containers()
    containers.pop(record.identity.container_id)
    h.containers_path.write_text(json.dumps(containers))

    probed = h.backend.probe(record)
    assert probed.state == "lost"
    assert probed.reason_code == "container_missing"
    assert h.backend._stage_ledger.get(process_id) is None
    assert len(h.pool.released_unpublished) == 1
    assert h.pool.allocations == {}
    assert h.commands("stop") == []
    polled = h.registry.poll(h.caller, process_id)
    assert polled.record.state == "lost"
    assert polled.record.live is False

    # The kill path confirms the same missing container and releases the slot.
    other_root = tmp_path / "kill-missing"
    other_root.mkdir(mode=0o700)
    h2 = _Harness(other_root, monkeypatch)
    record2 = h2.launch()
    process_id2 = record2.process_id
    containers2 = h2.containers()
    containers2.pop(record2.identity.container_id)
    h2.containers_path.write_text(json.dumps(containers2))
    killed = h2.backend.kill(record2)
    assert killed.state == "lost"
    assert killed.reason_code == "container_missing"
    assert h2.backend._stage_ledger.get(process_id2) is None
    assert len(h2.pool.released_unpublished) == 1
    assert h2.commands("stop") == []


def test_container_exists_engine_error_keeps_stage_held_on_probe_and_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    (h.engine / "fail_inspect").write_text("1")
    (h.engine / "fail_exists").write_text("1")

    probed = h.backend.probe(record)
    assert probed.state == "unknown"
    assert probed.reason_code == "process_inspect_unavailable"
    assert h.backend._stage_ledger.get(process_id) is not None
    assert h.backend._stage_ledger.held_slots() == frozenset({"slot-0"})
    assert h.pool.released_unpublished == []
    assert h.pool.allocations

    killed = h.backend.kill(record)
    assert killed.state == "unknown"
    assert killed.reason_code == "process_inspect_unavailable"
    assert h.backend._stage_ledger.get(process_id) is not None
    assert h.pool.released_unpublished == []
    assert h.commands("stop") == [] and h.commands("rm") == []
    assert h.container(process_id)[0] == record.identity.container_id


def test_stale_ledger_cleared_after_confirmed_absence_and_slot_is_reusable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    containers = h.containers()
    containers.pop(record.identity.container_id)
    h.containers_path.write_text(json.dumps(containers))

    # The stage is released, but the ledger unlink fails (crash window).
    original_remove = h.backend._stage_ledger.remove

    def failing_remove(_process_id: str) -> bool:
        raise WorkspaceUnavailable("ledger unlink failed")

    monkeypatch.setattr(h.backend._stage_ledger, "remove", failing_remove)
    probed = h.backend.probe(record)
    assert probed.state == "lost"
    assert h.backend._stage_ledger.get(process_id) is not None
    assert h.backend._stage_ledger.held_slots() == frozenset({"slot-0"})
    assert h.pool.allocations == {}

    # The next reconcile clears the stale entry because the container is
    # proven absent and the pool holds no allocation for it.
    monkeypatch.setattr(h.backend._stage_ledger, "remove", original_remove)
    h.mark_record(process_id, "lost")
    report = h.backend.reap_orphans(h.registry)
    entry = report.for_process(process_id)
    assert entry is not None and entry.outcome == "released"
    assert h.backend._stage_ledger.get(process_id) is None
    assert h.backend._stage_ledger.held_slots() == frozenset()
    assert h.pool.allocations == {}

    # The slot is no longer excluded from prepare.
    second = h.launch()
    second_binding = h.backend._stage_ledger.get(second.process_id)
    assert second_binding is not None and second_binding.slot == "slot-0"


def test_release_stage_does_not_raise_when_final_ledger_get_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    h.mark_record(process_id, "lost")
    containers = h.containers()
    containers.pop(record.identity.container_id)
    h.containers_path.write_text(json.dumps(containers))

    def broken_get(_process_id: str) -> object:
        raise WorkspaceUnavailable("ledger unreadable")

    monkeypatch.setattr(h.backend._stage_ledger, "get", broken_get)
    assert h.backend._release_stage(process_id, container_absent=True) is False
    assert h.pool.released_unpublished != []


def test_real_rootless_stage_pool_excluded_slots_and_host_view_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.rootless_staging import RootlessStagePool, StagingLimits

    state = tmp_path / "engine"
    state.mkdir(mode=0o700)
    profile = RootlessPodmanProfile(state, os.geteuid(), os.getegid(), "synthetic", (), ())
    pool = RootlessStagePool(profile, StagingLimits(4096 * 16, 64, 2))
    pool.root.mkdir(mode=0o700)
    view = tmp_path / "view" / "bounded-staging"
    view.mkdir(parents=True, mode=0o700)
    monkeypatch.setattr(RootlessStagePool, "check_current", lambda _self: None)
    pool._view = view
    pool._revision = "env-rev"
    slots = []
    for index in range(2):
        slot = view / f"slot-{index}"
        slot.mkdir(mode=0o700)
        slots.append((slot, (slot.stat().st_dev, slot.stat().st_ino)))
    pool._slots = tuple(slots)

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace = ManagedWorkspace.create(parent, principal_id="alice")
    (workspace.root / "run.py").write_text("print('ok')\n", encoding="utf-8")
    binding = replace(
        workspace.bind(principal_id="alice", session_id="s1"), environment_revision="env-rev"
    )
    snapshot = workspace.capture(binding, limits=WorkspaceLimits(1024, 65536, 50, 8))

    bounded = pool.prepare(workspace, snapshot, excluded_slots={"slot-0"})
    relative = bounded.operation_root.relative_to(view)
    assert relative.parts[0] == "slot-1"
    assert list((view / "slot-0").iterdir()) == []
    host_operation = pool.root / relative
    assert pool.has_allocation(host_operation) is True
    assert pool.has_allocation(bounded.operation_root) is True

    backend = RootlessPodmanWorkspaceProcessBackend(
        profile,
        limits=WorkspaceLimits(1024, 65536, 50, 8),
        staging_pool=pool,
        workspace=workspace,
    )
    assert backend._slot_name_for(bounded) == "slot-1"

    bounded.stage.begin_process()
    assert pool.release_reconciled(host_operation) is True
    assert pool.has_allocation(host_operation) is False
    assert not bounded.operation_root.exists()
    assert pool.release_reconciled(host_operation) is False

    # After the release the previously excluded slot is usable again.
    again = pool.prepare(workspace, snapshot)
    assert again.operation_root.relative_to(view).parts[0] == "slot-0"


def test_identity_mismatch_keeps_slot_held_and_outcome_unconfirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    h.restart()
    h.proc["start_ticks"] = 778

    report = h.backend.reconcile_staging(h.registry)
    entry = report.for_process(process_id)
    assert entry is not None and entry.outcome == "unconfirmed"
    assert entry.reason_code == "stage_identity_mismatch"
    assert h.backend._stage_ledger.get(process_id) is not None
    assert h.backend._stage_ledger.held_slots() == frozenset({"slot-0"})
    assert h.commands("stop") == [] and h.commands("rm") == []
    assert f"slavikai-workspace-{process_id}" in {rec["Name"] for rec in h.containers().values()}

    reconciled = h.registry.reconcile(h.caller)
    assert reconciled[0].state == "lost"
    assert reconciled[0].reason_code == "process_identity_mismatch"
    assert reconciled[0].live is False
    poll = h.registry.poll(h.caller, process_id)
    assert poll.record.state == "lost"
    assert poll.record.live is False


def test_unavailable_podman_reconcile_degrades_without_releasing_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    h.restart()
    h.pool.available = False
    calls_before = len(h.calls())

    report = h.backend.reconcile_staging(h.registry)
    assert report.degraded is True
    assert report.reason_code == "process_backend_unavailable"
    entry = report.for_process(process_id)
    assert entry is not None and entry.outcome == "held"
    assert h.backend._stage_ledger.get(process_id) is not None
    assert h.pool.released_unpublished == []
    assert all(call[0] not in ("stop", "rm") for call in h.calls()[calls_before:])
    with pytest.raises(ProcessBackendUnavailable):
        h.registry.reconcile(h.caller)
    with pytest.raises(ProcessBackendUnavailable):
        h.registry.poll(h.caller, process_id)
    assert f"slavikai-workspace-{process_id}" in {rec["Name"] for rec in h.containers().values()}


def test_lost_ledger_entry_never_kills_live_owner_or_releases_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    original_binding = h.backend._stage_ledger.get(process_id)
    assert original_binding is not None
    assert h.backend._stage_ledger.remove(process_id) is True

    # The process is still live: listing finds it, identity is proven from the
    # registry record and the mount derives the operation directory (not the
    # stage directory); the container is adopted and its slot stays held.
    report = h.backend.reconcile_staging(h.registry)
    entry = report.for_process(process_id)
    assert entry is not None and entry.outcome == "adopted"
    adopted_binding = h.backend._stage_ledger.get(process_id)
    assert adopted_binding is not None
    assert adopted_binding.operation_root == original_binding.operation_root
    assert adopted_binding.container_id == original_binding.container_id
    assert h.commands("stop") == [] and h.commands("rm") == []
    assert h.container(process_id)[0] == original_binding.container_id

    # Without an authoritative registry record nothing proves orphanhood.
    no_registry = tmp_path / "no-registry"
    no_registry.mkdir(mode=0o700)
    h2 = _Harness(no_registry, monkeypatch)
    record2 = h2.launch()
    pid2 = record2.process_id
    report2 = h2.backend.reap_orphans(None)
    entry2 = report2.for_process(pid2)
    assert entry2 is not None and entry2.outcome == "unconfirmed"
    assert entry2.reason_code == "process_record_unconfirmed"
    assert h2.commands("stop") == [] and h2.commands("rm") == []
    assert h2.backend._stage_ledger.get(pid2) is not None
    assert h2.container(pid2)[0] == record2.identity.container_id

    # Missing ledger entry plus missing registry record is also fail-closed.
    both_missing = tmp_path / "both-missing"
    both_missing.mkdir(mode=0o700)
    h3 = _Harness(both_missing, monkeypatch)
    record3 = h3.launch()
    assert h3.backend._stage_ledger.remove(record3.process_id) is True
    report3 = h3.backend.reap_orphans(None)
    entry3 = report3.for_process(record3.process_id)
    assert entry3 is not None and entry3.outcome == "unconfirmed"
    assert entry3.reason_code == "process_record_unconfirmed"
    assert h3.commands("stop") == [] and h3.commands("rm") == []
    assert h3.container(record3.process_id)[0] == record3.identity.container_id


def test_other_backend_instance_releases_stage_through_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    binding = h.backend._stage_ledger.get(process_id)
    assert binding is not None
    other = RootlessPodmanWorkspaceProcessBackend(
        h.profile,
        limits=WorkspaceLimits(1024, 65536, 50, 8),
        staging_pool=h.pool,  # type: ignore[arg-type]
        workspace=h.workspace,
        max_log_bytes=h.max_log_bytes,
        log_state_root=h.tmp_path / "logs",
        stage_state_root=h.profile_root / "workspace-process-stages",
        identity_timeout_s=0.2,
        poll_interval_s=0.01,
    )
    other_registry = WorkspaceProcessRegistry(h.tmp_path / "processes.sqlite3", backend=other)
    h.mark_record(process_id, "lost")

    report = other.reap_orphans(other_registry)
    entry = report.for_process(process_id)
    assert entry is not None and entry.outcome == "released"
    assert other._stage_ledger.get(process_id) is None
    assert [b.operation_root for b in h.pool.released_reconciled] == [Path(binding.operation_root)]
    assert h.pool.allocations == {}


def test_release_reconciled_false_is_not_reported_as_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    h.restart()
    h.pool.refuse_reconcile = True
    assert h.backend._release_stage(process_id) is False
    assert h.backend._stage_ledger.get(process_id) is not None

    h.mark_record(process_id, "lost")
    report = h.backend.reap_orphans(h.registry)
    entry = report.for_process(process_id)
    assert entry is not None and entry.outcome == "unconfirmed"
    assert entry.reason_code == "stage_release_failed"
    assert h.backend._stage_ledger.get(process_id) is not None
    assert all(rec["Name"] != f"slavikai-workspace-{process_id}" for rec in h.containers().values())


def test_container_exists_engine_error_keeps_slot_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    container_id = record.identity.container_id
    assert container_id is not None
    h.mark_record(process_id, "lost")
    data = h.containers()
    data.pop(container_id)
    h.containers_path.write_text(json.dumps(data))
    (h.engine / "fail_exists").write_text("1")

    with pytest.raises(WorkspaceUnavailable):
        h.profile.process_container_exists(container_id)

    report = h.backend.reap_orphans(h.registry)
    entry = report.for_process(process_id)
    assert entry is not None and entry.outcome == "unconfirmed"
    assert entry.reason_code == "stage_container_unconfirmed"
    assert h.backend._stage_ledger.get(process_id) is not None
    assert h.pool.released_unpublished == []


def test_orphan_without_ledger_requires_actual_stage_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    assert h.backend._stage_ledger.remove(process_id) is True
    h.restart()
    h.mark_record(process_id, "lost")

    report = h.backend.reap_orphans(h.registry)
    entry = report.for_process(process_id)
    assert entry is not None and entry.outcome == "unconfirmed"
    assert entry.reason_code == "stage_release_failed"
    assert h.pool.released_reconciled == []
    assert all(rec["Name"] != f"slavikai-workspace-{process_id}" for rec in h.containers().values())


def test_active_inspect_failure_reports_one_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    (h.engine / "fail_inspect").write_text("1")

    report = h.backend.reconcile_staging(h.registry)
    entries = [entry for entry in report.entries if entry.process_id == process_id]
    assert len(entries) == 1
    assert entries[0].outcome == "unconfirmed"
    assert entries[0].reason_code == "stage_container_unconfirmed"
    assert h.backend._stage_ledger.get(process_id) is not None
    assert h.commands("stop") == [] and h.commands("rm") == []


def test_binding_backend_mismatch_is_not_reconciled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _Harness(tmp_path, monkeypatch)
    record = h.launch()
    process_id = record.process_id
    binding = h.backend._stage_ledger.get(process_id)
    assert binding is not None
    h.backend._stage_ledger.bind(replace(binding, backend="other-backend"))

    report = h.backend.reconcile_staging(h.registry)
    entry = report.for_process(process_id)
    assert entry is not None and entry.outcome == "unconfirmed"
    assert entry.reason_code == "stage_backend_mismatch"
    assert h.commands("stop") == [] and h.commands("rm") == []
    assert h.container(process_id)[0] == record.identity.container_id
    assert h.backend._stage_ledger.get(process_id).backend == "other-backend"  # type: ignore[union-attr]

    # A record owned by another backend is also left untouched.
    h.backend._stage_ledger.bind(binding)
    conn = sqlite3.connect(h.tmp_path / "processes.sqlite3")
    try:
        conn.execute(
            "UPDATE processes SET backend = 'other-backend' WHERE process_id = ?",
            (process_id,),
        )
        conn.commit()
    finally:
        conn.close()
    report2 = h.backend.reconcile_staging(h.registry)
    entry2 = report2.for_process(process_id)
    assert entry2 is not None and entry2.outcome == "unconfirmed"
    assert entry2.reason_code == "process_backend_mismatch"
    assert h.commands("stop") == [] and h.commands("rm") == []


# --- opt-in real rootless Podman E2E ----------------------------------------


def _live_skip_reason(environ: dict[str, str] | None = None) -> str | None:
    env = os.environ if environ is None else environ
    if env.get(LIVE_FLAG) != "1":
        return (
            "workspace process live E2E is opt-in: set "
            f"{LIVE_FLAG}=1 and provide real rootless Podman"
        )
    if sys.platform != "linux":
        return "rootless Podman is unavailable: Linux is required"
    if os.geteuid() == 0:
        return "rootless Podman is unavailable: a non-root user is required"
    for binary in ("/usr/bin/podman", "/usr/bin/runc", "/usr/bin/conmon"):
        if not os.access(binary, os.X_OK):
            return f"rootless Podman is unavailable: {binary} is missing or not executable"
    return None


_LIVE_SKIP = _live_skip_reason()


def test_live_e2e_skip_reason_is_explicit_without_flag_or_podman(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reason = _live_skip_reason({})
    assert reason is not None and LIVE_FLAG in reason
    env = {LIVE_FLAG: "1"}
    if sys.platform == "linux" and os.geteuid() != 0:
        monkeypatch.setattr("os.access", lambda path, mode: False)
        missing = _live_skip_reason(env)
        assert missing is not None and "rootless Podman is unavailable" in missing


@pytest.mark.e2e
@pytest.mark.skipif(_LIVE_SKIP is not None, reason=_LIVE_SKIP or "")
def test_live_rootless_podman_staging_reconcile_and_orphan_reap(
    tmp_path: Path,
) -> None:
    try:
        profile, pool = qualified_e2e_state.qualify_run_with_pool()
    except (WorkspaceUnavailable, OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"rootless Podman qualification unavailable: {exc}")
    try:
        parent = tmp_path / "managed"
        parent.mkdir(mode=0o700)
        workspace = ManagedWorkspace.create(parent, principal_id="e2e")
        scripts = workspace.root / "scripts"
        scripts.mkdir()
        (scripts / "long.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
        binding = replace(
            workspace.bind(principal_id="e2e", session_id="chat-e2e"),
            environment_revision=pool.execution_revision,  # type: ignore[attr-defined]
        )
        limits = WorkspaceLimits(1024, 65536, 50, 8)
        backend = RootlessPodmanWorkspaceProcessBackend(
            profile,
            limits=limits,
            staging_pool=pool,  # type: ignore[arg-type]
            workspace=workspace,
            max_log_bytes=65536,
            identity_timeout_s=15.0,
        )
        registry = WorkspaceProcessRegistry(tmp_path / "processes.sqlite3", backend=backend)
        caller = ProcessCaller("e2e", "run-live")
        record = registry.launch(
            binding=binding,
            run_id=caller.run_id,
            argv=("python3", "scripts/long.py"),
            caller=caller,
        )
        process_id = record.process_id
        assert record.state == "running" and record.live is True
        assert record.identity is not None
        first_binding = backend._stage_ledger.get(process_id)
        assert first_binding is not None and first_binding.slot == "slot-0"
        container_id = record.identity.container_id
        assert container_id is not None

        # New backend/registry instances over the same durable registry and
        # ledger: reconciliation adopts the live container by identity.
        backend2 = RootlessPodmanWorkspaceProcessBackend(
            profile,
            limits=limits,
            staging_pool=pool,  # type: ignore[arg-type]
            workspace=workspace,
            max_log_bytes=65536,
            identity_timeout_s=15.0,
        )
        registry2 = WorkspaceProcessRegistry(tmp_path / "processes.sqlite3", backend=backend2)
        report = backend2.reconcile_staging(registry2)
        assert report.degraded is False
        entry = report.for_process(process_id)
        assert entry is not None and entry.outcome == "adopted"
        assert backend2._stage_ledger.get(process_id) == first_binding
        reconciled = registry2.reconcile(caller)
        assert reconciled[0].process_id == process_id
        assert reconciled[0].state == "running"
        assert reconciled[0].identity == record.identity

        # The held slot is not captured again: another principal's process
        # uses slot-1 on the same pool (one active stage per principal).
        bob_parent = tmp_path / "managed-bob"
        bob_parent.mkdir(mode=0o700)
        bob_workspace = ManagedWorkspace.create(bob_parent, principal_id="bob")
        bob_scripts = bob_workspace.root / "scripts"
        bob_scripts.mkdir()
        (bob_scripts / "long.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
        bob_binding = replace(
            bob_workspace.bind(principal_id="bob", session_id="chat-bob"),
            environment_revision=pool.execution_revision,  # type: ignore[attr-defined]
        )
        bob_backend = RootlessPodmanWorkspaceProcessBackend(
            profile,
            limits=limits,
            staging_pool=pool,  # type: ignore[arg-type]
            workspace=bob_workspace,
            max_log_bytes=65536,
            identity_timeout_s=15.0,
        )
        bob_registry = WorkspaceProcessRegistry(tmp_path / "bob.sqlite3", backend=bob_backend)
        bob_caller = ProcessCaller("bob", "run-bob")
        second = bob_registry.launch(
            binding=bob_binding,
            run_id=bob_caller.run_id,
            argv=("python3", "scripts/long.py"),
            caller=bob_caller,
        )
        second_binding = bob_backend._stage_ledger.get(second.process_id)
        assert second_binding is not None and second_binding.slot == "slot-1"
        assert backend2._stage_ledger.get(process_id) == first_binding
        assert bob_registry.kill(bob_caller, second.process_id, reason="live_e2e").state == "killed"

        killed = registry2.kill(caller, process_id, reason="live_e2e")
        assert killed.state == "killed"
        assert backend2._stage_ledger.get(process_id) is None
        assert backend2._stage_ledger.entries() == ()
        gone = profile.control(["container", "exists", container_id])
        assert gone.returncode != 0

        # Orphan cleanup: the process record is terminal but its container lives.
        third = registry2.launch(
            binding=binding,
            run_id=caller.run_id,
            argv=("python3", "scripts/long.py"),
            caller=caller,
        )
        assert third.identity is not None and third.identity.container_id is not None
        third_container = third.identity.container_id
        conn = sqlite3.connect(tmp_path / "processes.sqlite3")
        try:
            conn.execute(
                "UPDATE processes SET state = 'lost', ended_at = ? WHERE process_id = ?",
                ("2026-12-22T00:00:00+00:00", third.process_id),
            )
            conn.commit()
        finally:
            conn.close()
        orphan = backend2.reap_orphans(registry2)
        orphan_entry = orphan.for_process(third.process_id)
        assert orphan_entry is not None and orphan_entry.outcome == "released"
        assert backend2._stage_ledger.get(third.process_id) is None
        assert profile.control(["container", "exists", third_container]).returncode != 0
        listing = profile.control(["ps", "--all", "--format", "{{.Names}}"])
        assert listing.returncode == 0
        assert "slavikai-workspace-" not in listing.stdout.decode("utf-8", errors="replace")
    finally:
        try:
            pool.close()  # type: ignore[attr-defined]
        except (WorkspaceUnavailable, OSError, subprocess.SubprocessError):
            pass
        qualified_e2e_state.release_run(profile.state_root)


@pytest.mark.e2e
@pytest.mark.skipif(_LIVE_SKIP is not None, reason=_LIVE_SKIP or "")
def test_live_rootless_podman_workspace_process_spawn_poll_log_kill_census(
    tmp_path: Path,
) -> None:
    try:
        profile, pool = qualified_e2e_state.qualify_run_with_pool()
    except (WorkspaceUnavailable, OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"rootless Podman qualification unavailable: {exc}")
    try:
        parent = tmp_path / "managed"
        parent.mkdir(mode=0o700)
        workspace = ManagedWorkspace.create(parent, principal_id="e2e")
        scripts = workspace.root / "scripts"
        scripts.mkdir()
        (scripts / "long.py").write_text(
            "import sys, time\n"
            "print('out-line', flush=True)\n"
            "print('err-line', file=sys.stderr, flush=True)\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        binding = replace(
            workspace.bind(principal_id="e2e", session_id="chat-e2e"),
            environment_revision=pool.execution_revision,  # type: ignore[attr-defined]
        )
        limits = WorkspaceLimits(1024, 65536, 50, 8)
        backend = RootlessPodmanWorkspaceProcessBackend(
            profile,
            limits=limits,
            staging_pool=pool,  # type: ignore[arg-type]
            workspace=workspace,
            max_log_bytes=65536,
            identity_timeout_s=15.0,
        )
        registry = WorkspaceProcessRegistry(tmp_path / "processes.sqlite3", backend=backend)
        caller = ProcessCaller("e2e", "run-live")
        record = registry.launch(
            binding=binding,
            run_id=caller.run_id,
            argv=("python3", "scripts/long.py"),
            caller=caller,
        )
        assert record.state == "running", record
        assert record.live is True
        assert record.identity is not None
        container_id = record.identity.container_id
        assert isinstance(container_id, str) and len(container_id) == 64
        assert record.identity.pid > 0
        assert record.identity.start_ticks > 0
        assert f"libpod-{container_id}.scope" in record.identity.cgroup
        assert pool.principal_blocked("e2e") is True  # type: ignore[attr-defined]

        stdout_data = b""
        stderr_data = b""
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            polled = registry.poll(caller, record.process_id, max_bytes=4096)
            stdout_data = polled.stdout.data
            stderr_data = polled.stderr.data
            if b"out-line\n" in stdout_data and b"err-line\n" in stderr_data:
                break
            time.sleep(0.1)
        assert b"out-line\n" in stdout_data
        assert b"err-line\n" in stderr_data

        killed = registry.kill(caller, record.process_id, reason="live_e2e")
        assert killed.state == "killed", killed
        assert killed.live is False
        assert pool.principal_blocked("e2e") is False  # type: ignore[attr-defined]
        exists = profile.control(["container", "exists", container_id])
        assert exists.returncode != 0
        after = registry.log(caller, record.process_id, stream="stdout", offset=0, max_bytes=4096)
        assert b"out-line\n" in after.data
        assert after.eof is True
        repeated = registry.kill(caller, record.process_id, reason="live_e2e")
        assert repeated.state == "killed"

        listing = profile.control(["ps", "--all", "--format", "{{.Names}}"])
        assert listing.returncode == 0
        assert "slavikai-workspace-" not in listing.stdout.decode("utf-8", errors="replace")

        # Fresh run census is complete and empty.
        store = TaskRunStore(tmp_path / "runs.db")
        scope = RunScope("e2e", "chat-e2e")
        admitted = store.admit(
            scope,
            request_key="live-empty",
            goal="empty census",
            mode="auto",
            request_fingerprint="b" * 64,
        )
        run = store.transition(
            scope,
            admitted.task_run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="started",
        )
        empty = stop_workspace_processes(
            UnifiedStop(store), registry, scope.principal_id, run.task_run_id
        )
        assert empty.census_complete is True
        assert empty.expected_targets == ()
    finally:
        try:
            pool.close()  # type: ignore[attr-defined]
        finally:
            qualified_e2e_state.release_run(profile.state_root)
