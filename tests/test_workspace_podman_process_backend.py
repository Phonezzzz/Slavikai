"""E04-T05 slice 4: rootless Podman backend over the workspace process seam.

Unit tests use a fake ``podman`` CLI executable (real ``RootlessPodmanProfile``
argument/control path, real managed workspace/stage state machine, real
registry) and never contact a live engine. The opt-in live E2E at the bottom
needs a real rootless Podman engine (``SLAVIK_RUN_WORKSPACE_PROCESS_E2E=1``)
and skips with an explicit reason otherwise.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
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
        if cid not in data:
            sys.stderr.write("Error: no such container\n")
            return 125
        sys.stdout.write(json.dumps([data[cid]]))
        return 0
    if cmd == "container" and len(args) >= 3 and args[1] == "exists":
        return 0 if args[2] in data else 1
    if cmd == "ps":
        names = [record["Name"] for record in data.values()]
        if "--format" in args:
            sys.stdout.write("\n".join(names))
        else:
            sys.stdout.write("\n".join(names))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
"""


class _RecordingPool:
    def __init__(self, profile: RootlessPodmanProfile) -> None:
        self.profile = profile
        self.execution_revision = "env-rev"
        self.available = True
        self.prepared = 0
        self.released_unstarted: list[BoundedStage] = []
        self.released_unpublished: list[BoundedStage] = []

    def check_current(self) -> None:
        if not self.available:
            raise WorkspaceUnavailable("staging pool unavailable")

    def check_stage(self, bounded: BoundedStage) -> None:
        return None

    def prepare(self, workspace: ManagedWorkspace, snapshot: Any) -> BoundedStage:
        self.prepared += 1
        stage = workspace.stage(snapshot)
        info = stage.root.stat()
        return BoundedStage(stage, self, stage.root, stage.root, (info.st_dev, info.st_ino))

    def release_unstarted(self, bounded: BoundedStage) -> None:
        self.released_unstarted.append(bounded)

    def release_unpublished(self, bounded: BoundedStage) -> None:
        self.released_unpublished.append(bounded)


class _Harness:
    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, max_log_bytes: int = 4096
    ):
        self.tmp_path = tmp_path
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
        self.pool = _RecordingPool(self.profile)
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
            identity_timeout_s=0.2,
            poll_interval_s=0.01,
        )
        self.registry = WorkspaceProcessRegistry(
            tmp_path / "processes.sqlite3", backend=self.backend
        )
        self.caller = ProcessCaller("alice", "run-1")
        self._last_pid = PROCESS_ID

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
