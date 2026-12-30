"""Operator-only provisioning and background device entry point, never a tool."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import logging
import os
import signal
import stat
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

from core.managed_workspace import WorkspaceLimits
from core.rootless_staging import StagingLimits
from executor.artifact import ArtifactScriptProfile
from executor.device import DeviceExecutor
from executor.files import root_identity
from executor.processes import QualifiedRunner
from shared.executor_protocol import ExecutorBinding


@dataclass(frozen=True)
class ProcessConfig:
    state: Path
    limits: WorkspaceLimits
    staging: StagingLimits
    max_output_bytes: int
    artifact: ArtifactScriptProfile | None = None


@dataclass(frozen=True)
class DeviceConfig:
    state: Path
    binding: ExecutorBinding
    root: Path
    url: str
    writable: bool
    max_changed_paths: int
    process: ProcessConfig | None


def _read_private(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
            or info.st_size > limit
        ):
            raise ValueError("unsafe executor private file")
        data = bytearray()
        while len(data) <= limit:
            part = os.read(fd, min(65536, limit + 1 - len(data)))
            if not part:
                break
            data.extend(part)
        if len(data) > limit or len(data) != info.st_size:
            raise ValueError("executor configuration changed or exceeds limit")
        after = os.fstat(fd)
        if (info.st_mtime_ns, info.st_ctime_ns) != (after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("executor configuration changed")
        return bytes(data)
    finally:
        os.close(fd)


def _create_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        remaining = memoryview(data)
        while remaining:
            written = os.write(fd, remaining)
            if written <= 0:
                raise OSError("private file write stalled")
            remaining = remaining[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)


def load_config(path: Path) -> DeviceConfig:
    if os.geteuid() == 0:
        raise ValueError("executor must run as unprivileged user")
    path = path.absolute()
    root_identity(path.parent)
    raw = json.loads(_read_private(path, 16384))
    if (
        not isinstance(raw, dict)
        or set(raw) - {"binding", "root", "server_url", "writable", "max_changed_paths", "process"}
        or not {"binding", "root", "server_url", "writable", "max_changed_paths"} <= set(raw)
    ):
        raise ValueError("invalid executor configuration")
    root = Path(raw["root"])
    root_identity(root)
    if root.is_relative_to(path.parent) or path.parent.is_relative_to(root):
        raise ValueError("project and private executor state must be disjoint")
    parsed = urlsplit(raw["server_url"])
    if (
        parsed.scheme not in {"wss", "https"}
        or not parsed.hostname
        or parsed.path != "/executor/v1/connect"
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise ValueError("executor requires exact TLS device endpoint")
    if (
        type(raw["writable"]) is not bool
        or type(raw["max_changed_paths"]) is not int
        or not 1 <= raw["max_changed_paths"] <= 10000
    ):
        raise ValueError("invalid executor local policy")
    process = None
    if "process" in raw:
        p = raw["process"]
        if not isinstance(p, dict) or set(p) - {"artifact"} != {
            "state_root",
            "capture_limits",
            "staging_limits",
            "max_output_bytes",
        }:
            raise ValueError("invalid process configuration")
        artifact = None
        if "artifact" in p:
            a = p["artifact"]
            if (
                not isinstance(a, dict)
                or set(a)
                != {
                    "script",
                    "script_sha256",
                    "argv",
                    "input_path",
                    "output_path",
                    "timeout_seconds",
                }
                or not isinstance(a["argv"], list)
            ):
                raise ValueError("invalid artifact profile")
            artifact = ArtifactScriptProfile(**{**a, "argv": tuple(a["argv"])})
        process = ProcessConfig(
            Path(p["state_root"]),
            WorkspaceLimits(**p["capture_limits"]),
            StagingLimits(**p["staging_limits"]),
            p["max_output_bytes"],
            artifact,
        )
        root_identity(process.state)
        if process.state.is_relative_to(root) or root.is_relative_to(process.state):
            raise ValueError("process state overlaps project root")
    return DeviceConfig(
        path.parent,
        ExecutorBinding(**raw["binding"]),
        root,
        raw["server_url"],
        raw["writable"],
        raw["max_changed_paths"],
        process,
    )


def provision(config: DeviceConfig) -> dict[str, str]:
    """One explicit local enrollment; re-running cannot reset execution history."""
    key_path = config.state / "device.key"
    database = config.state / "device.db"
    registration_path = config.state / "registration.json"
    for path in (key_path, database, registration_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(
                "executor is already provisioned or incomplete; no implicit reset"
            )
    key = Ed25519PrivateKey.generate()
    _create_private(key_path, key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()))
    device = DeviceExecutor.create(
        database,
        key,
        config.binding,
        config.root,
        writable=config.writable,
        max_changed_paths=config.max_changed_paths,
    )
    registration = {
        "machine_id": config.binding.machine_id,
        "generation": config.binding.generation,
        "ledger_id": device.ledger_id,
        "public_key_hex": key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
    }
    _create_private(registration_path, json.dumps(registration, sort_keys=True).encode() + b"\n")
    return registration


async def _serve(device: DeviceExecutor, url: str) -> None:
    task = asyncio.create_task(device.run(url))
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, task.cancel)
    try:
        await task
    except asyncio.CancelledError:
        pass
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(signum)


def run(config: DeviceConfig) -> None:
    key = Ed25519PrivateKey.from_private_bytes(_read_private(config.state / "device.key", 32))
    reg = json.loads(_read_private(config.state / "registration.json", 4096))
    if (
        not isinstance(reg, dict)
        or set(reg) != {"machine_id", "generation", "ledger_id", "public_key_hex"}
        or reg["machine_id"] != config.binding.machine_id
        or reg["generation"] != config.binding.generation
        or reg["public_key_hex"]
        != key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    ):
        raise ValueError("executor registration identity mismatch")
    lock_fd = os.open(
        config.state / "service.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600
    )
    runner = None
    try:
        info = os.fstat(lock_fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
        ):
            raise ValueError("unsafe executor service lock")
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config.process is not None:
            try:
                p = config.process
                runner = QualifiedRunner.open(
                    config.root,
                    config.binding.principal_id,
                    p.state,
                    limits=p.limits,
                    staging_limits=p.staging,
                    max_output_bytes=p.max_output_bytes,
                    artifact=p.artifact,
                )
            except (OSError, ValueError) as exc:
                logging.warning("Qualified process lane unavailable: %s", type(exc).__name__)
        device = DeviceExecutor(
            config.state / "device.db",
            key,
            config.binding,
            config.root,
            reg["ledger_id"],
            create=False,
            writable=config.writable,
            max_changed_paths=config.max_changed_paths,
            processes=runner,
        )
        logging.info(
            "Connected executor starting; local qualified operations: %s",
            sorted(device.capabilities()),
        )
        asyncio.run(_serve(device, config.url))
    finally:
        if runner is not None:
            runner.close()
        os.close(lock_fd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("action", choices=("provision", "run"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = load_config(args.config)
    if args.action == "provision":
        print(json.dumps(provision(config), sort_keys=True))
    else:
        run(config)


if __name__ == "__main__":
    main()
