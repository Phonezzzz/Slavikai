"""Durable staging-slot ledger and reconciliation for workspace processes (E04-T05 slice 5).

The staging pool itself is bounded and ephemeral: a process's bounded stage
lives inside the pool helper's mount namespace. To keep the slot bound to the
process for its whole lifetime, including across a server restart, the backend
writes a small private durable ledger entry for each ``process_id``. The entry
names the pool slot, the operation root and the exact container id.

Reconciliation uses only authoritative sources: the durable process registry
(process state and container id), the container id and the
``slavikai.process.id`` label verified by inspect. It never releases a slot of
a live or unprovable container, never captures a held slot again, and never
turns an unconfirmed outcome into ``running``. An orphan cleanup removes a
``slavikai-workspace-*`` container only after a confirmed ``rm`` and only then
releases its slot.
"""

from __future__ import annotations

import json
import os
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from shared.workspace_binding import WorkspaceUnavailable

StageOutcome = Literal["held", "adopted", "released", "unconfirmed"]
WORKSPACE_PROCESS_STAGE_LEDGER_VERSION = 1
_SLOT_ALLOWED = frozenset("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_.-")


def _valid_hex(value: object, length: int, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} is invalid")
    return value


@dataclass(frozen=True)
class StageBinding:
    """Durable binding of one ``process_id`` to one staging slot and container."""

    process_id: str
    slot: str
    operation_root: str
    container_id: str
    container_name: str
    backend: str

    def __post_init__(self) -> None:
        _valid_hex(self.process_id, 32, "stage process_id")
        if (
            not isinstance(self.slot, str)
            or not self.slot
            or len(self.slot) > 128
            or any(character not in _SLOT_ALLOWED for character in self.slot)
        ):
            raise ValueError("stage slot is invalid")
        if (
            not isinstance(self.operation_root, str)
            or not self.operation_root
            or len(self.operation_root) > 4096
            or "\x00" in self.operation_root
        ):
            raise ValueError("stage operation_root is invalid")
        _valid_hex(self.container_id, 64, "stage container_id")
        if self.container_name != f"slavikai-workspace-{self.process_id}":
            raise ValueError("stage container_name is invalid")
        if not isinstance(self.backend, str) or not self.backend or len(self.backend) > 128:
            raise ValueError("stage backend is invalid")

    def to_json(self) -> bytes:
        return json.dumps(
            {
                "version": WORKSPACE_PROCESS_STAGE_LEDGER_VERSION,
                "process_id": self.process_id,
                "slot": self.slot,
                "operation_root": self.operation_root,
                "container_id": self.container_id,
                "container_name": self.container_name,
                "backend": self.backend,
            },
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")

    @classmethod
    def from_json(cls, raw: bytes) -> StageBinding:
        value = json.loads(raw.decode("ascii"))
        if not isinstance(value, dict):
            raise ValueError("stage ledger entry is not an object")
        if value.get("version") != WORKSPACE_PROCESS_STAGE_LEDGER_VERSION:
            raise ValueError("stage ledger entry version is unsupported")

        def text(key: str) -> str:
            item = value.get(key)
            if not isinstance(item, str):
                raise ValueError(f"stage ledger {key} is invalid")
            return item

        return cls(
            process_id=text("process_id"),
            slot=text("slot"),
            operation_root=text("operation_root"),
            container_id=text("container_id"),
            container_name=text("container_name"),
            backend=text("backend"),
        )


class WorkspaceProcessStageLedger:
    """Private per-process durable slot leases under one owned directory."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._ensure_root()

    def _check_directory(self) -> None:
        try:
            info = self.root.lstat()
        except OSError as exc:
            raise WorkspaceUnavailable("workspace process stage ledger is unavailable") from exc
        if (
            not stat.S_ISDIR(info.st_mode)
            or stat.S_ISLNK(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise WorkspaceUnavailable("workspace process stage ledger directory is unqualified")

    def _ensure_root(self) -> None:
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as exc:
            raise WorkspaceUnavailable("workspace process stage ledger is unavailable") from exc
        self._check_directory()

    def _entry_path(self, process_id: str) -> Path:
        _valid_hex(process_id, 32, "stage process_id")
        return self.root / f"{process_id}.json"

    def _fsync_root(self) -> None:
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def bind(self, binding: StageBinding) -> None:
        self._check_directory()
        path = self._entry_path(binding.process_id)
        temp = self.root / f".{binding.process_id}.{uuid.uuid4().hex}.tmp"
        payload = binding.to_json()
        try:
            fd = os.open(
                temp,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
            )
            try:
                os.fchmod(fd, 0o600)
                os.write(fd, payload)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(temp, path)
            self._fsync_root()
        except OSError as exc:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            raise WorkspaceUnavailable("workspace process stage ledger write failed") from exc

    def get(self, process_id: str) -> StageBinding | None:
        self._check_directory()
        path = self._entry_path(process_id)
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise WorkspaceUnavailable("workspace process stage ledger is unreadable") from exc
        if (
            not stat.S_ISREG(info.st_mode)
            or stat.S_ISLNK(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_nlink != 1
            or info.st_mode & 0o077
        ):
            raise WorkspaceUnavailable("workspace process stage ledger entry is unqualified")
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                raw = os.read(fd, 8193)
            finally:
                os.close(fd)
        except OSError as exc:
            raise WorkspaceUnavailable("workspace process stage ledger is unreadable") from exc
        if len(raw) > 8192:
            raise WorkspaceUnavailable("workspace process stage ledger entry is too large")
        try:
            return StageBinding.from_json(raw)
        except (UnicodeError, ValueError) as exc:
            raise WorkspaceUnavailable("workspace process stage ledger entry is invalid") from exc

    def entries(self) -> tuple[StageBinding, ...]:
        self._check_directory()
        try:
            names = sorted(self.root.iterdir())
        except OSError as exc:
            raise WorkspaceUnavailable("workspace process stage ledger is unreadable") from exc
        entries: list[StageBinding] = []
        for path in names:
            if path.name.startswith("."):
                continue
            if not path.name.endswith(".json"):
                raise WorkspaceUnavailable("workspace process stage ledger entry is unexpected")
            binding = self.get(path.name[: -len(".json")])
            if binding is not None:
                entries.append(binding)
        return tuple(entries)

    def remove(self, process_id: str) -> bool:
        self._check_directory()
        path = self._entry_path(process_id)
        try:
            info = path.lstat()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise WorkspaceUnavailable("workspace process stage ledger is unreadable") from exc
        if (
            not stat.S_ISREG(info.st_mode)
            or stat.S_ISLNK(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_nlink != 1
        ):
            raise WorkspaceUnavailable("workspace process stage ledger entry is unqualified")
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise WorkspaceUnavailable("workspace process stage ledger removal failed") from exc
        try:
            self._fsync_root()
        except OSError as exc:
            raise WorkspaceUnavailable("workspace process stage ledger sync failed") from exc
        return True

    def held_slots(self) -> frozenset[str]:
        return frozenset(binding.slot for binding in self.entries())

    def holds_operation(self, operation_root: Path) -> StageBinding | None:
        target = str(operation_root)
        for binding in self.entries():
            if binding.operation_root == target:
                return binding
        return None


@dataclass(frozen=True)
class StageReconcileEntry:
    process_id: str
    outcome: StageOutcome
    reason_code: str | None = None
    container_id: str | None = None

    def __post_init__(self) -> None:
        if self.outcome not in ("held", "adopted", "released", "unconfirmed"):
            raise ValueError("stage reconcile outcome is invalid")


@dataclass(frozen=True)
class StageReconcileReport:
    degraded: bool
    entries: tuple[StageReconcileEntry, ...]
    reason_code: str | None = None

    def for_process(self, process_id: str) -> StageReconcileEntry | None:
        for entry in self.entries:
            if entry.process_id == process_id:
                return entry
        return None

    def with_outcome(self, outcome: StageOutcome) -> tuple[StageReconcileEntry, ...]:
        return tuple(entry for entry in self.entries if entry.outcome == outcome)

    @property
    def released(self) -> tuple[StageReconcileEntry, ...]:
        return self.with_outcome("released")

    @property
    def unconfirmed(self) -> tuple[StageReconcileEntry, ...]:
        return self.with_outcome("unconfirmed")

    @property
    def held(self) -> tuple[StageReconcileEntry, ...]:
        return self.with_outcome("held")

    @property
    def adopted(self) -> tuple[StageReconcileEntry, ...]:
        return self.with_outcome("adopted")
