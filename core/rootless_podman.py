from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import tomllib
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from core.git_observation_command import GIT_OBSERVATION_COMMAND, is_git_mutation_command
from core.managed_workspace import WorkspaceStage
from core.rootless_staging import BoundedStage
from shared.workspace_binding import (
    ProcessCommandNotAllowlisted,
    ProcessCwdInvalid,
    ProcessProfileNotAllowlisted,
    WorkspaceAdmissionUnconfirmed,
    WorkspaceUnavailable,
)

QUALIFIED_PYTHON_IMAGE = "37ccb536022bb36c4570856b55ebfa85bf07827e3c2fa3eba37f0dac62eebc05"
QUALIFIED_PYTHON_DIGEST = "sha256:623674a14ef93d052bb9b0de4dbf5f28eb578a35263838941cc8aa43213c1487"
QUALIFIED_AMD64_DIGEST = "sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337"
QUALIFIED_PROFILE_VERSION = "i1-ubuntu-podman-5.7-python-bounded-v3"

# Штатный process verifier: отдельный pinned образ с make. Python profile
# не трогается; command revision квалифицируется независимо (см. qualify).
QUALIFIED_COMMAND_IMAGE = "28d30c15b9e9c3b1d557441aad9592226e852f7716451d6c8df5b4f0c3ce3d1b"
QUALIFIED_COMMAND_DIGEST = "sha256:3c3ba8ad4c85eb63b7568f806434f14e33370056985da7fdf2673621cb1d7e93"
QUALIFIED_COMMAND_AMD64_DIGEST = (
    "sha256:4209fae09a3e20afd863e528bfddc235da5fd5977983e1996cd54cc9a72e6267"
)
QUALIFIED_COMMAND_PROFILE_VERSION = "i1-ubuntu-podman-5.7-command-bounded-v1"
CANONICAL_CHECK_COMMAND: tuple[str, ...] = ("make", "-B", "-r", "-f", "Makefile", "check")
QUALIFIED_PROCESS_PROFILE_VERSION = "i1-ubuntu-podman-5.7-generic-process-bounded-v1"
# Фактический inspect rootless Podman 5.7.0 для `--cap-drop=ALL` в userns keep-id:
# Podman нормализует ALL в список capability, доступных в rootless userns.
QUALIFIED_CAP_DROP: tuple[str, ...] = (
    "CAP_CHOWN",
    "CAP_DAC_OVERRIDE",
    "CAP_FOWNER",
    "CAP_FSETID",
    "CAP_KILL",
    "CAP_NET_BIND_SERVICE",
    "CAP_SETFCAP",
    "CAP_SETGID",
    "CAP_SETPCAP",
    "CAP_SETUID",
    "CAP_SYS_CHROOT",
)
_PROC_ROOT = Path("/proc")
_PROCESS_SHELL_EXECUTABLES = frozenset(
    {
        "sh",
        "bash",
        "dash",
        "zsh",
        "ksh",
        "fish",
        "csh",
        "tcsh",
        "ash",
        "busybox",
    }
)
_MAX_PROCESS_ARGV_ENTRIES = 64
_MAX_PROCESS_ARG_BYTES = 4096
_MAX_PROCESS_ARGV_BYTES = 16384


def _field(value: object, *path: str) -> object:
    for name in path:
        if not isinstance(value, dict):
            raise WorkspaceUnavailable("invalid rootless engine metadata")
        value = value.get(name)
    return value


def _signature(path: Path, *, directory: bool = False) -> tuple[int, ...]:
    info = path.lstat()
    if directory:
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise WorkspaceUnavailable("rootless state directory must be private and owned")
        return info.st_dev, info.st_ino, info.st_mode, info.st_uid
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mode & 0o022:
        raise WorkspaceUnavailable("rootless profile file must be regular and protected")
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_uid,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _proc_process_identity(uid: int, pid: int, container_id: str) -> tuple[int, str]:
    """Прочитать PID/start ticks/cgroup и проверить cgroup-scope контейнера."""
    try:
        proc = _PROC_ROOT / str(pid)
        info = proc.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid:
            raise WorkspaceUnavailable("container process identity mismatch")
        stat_fd = os.open(proc / "stat", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            raw_stat = os.read(stat_fd, 4096)
        finally:
            os.close(stat_fd)
        if len(raw_stat) >= 4096 or b")" not in raw_stat:
            raise WorkspaceUnavailable("container process identity unavailable")
        fields = raw_stat.rpartition(b")")[2].split()
        if len(fields) <= 19:
            raise WorkspaceUnavailable("container process identity unavailable")
        start_ticks = int(fields[19])
        if start_ticks <= 0:
            raise WorkspaceUnavailable("container process identity unavailable")
        cgroup_fd = os.open(proc / "cgroup", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            raw_cgroup = os.read(cgroup_fd, 4096)
        finally:
            os.close(cgroup_fd)
        if len(raw_cgroup) >= 4096:
            raise WorkspaceUnavailable("container process cgroup unavailable")
        cgroup_path: str | None = None
        for line in raw_cgroup.decode("utf-8").splitlines():
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == "0" and parts[1] == "" and parts[2].startswith("/"):
                cgroup_path = parts[2]
                break
        if cgroup_path is None:
            raise WorkspaceUnavailable("container process cgroup unavailable")
        expected_scope = f"libpod-{container_id}.scope"
        if expected_scope not in cgroup_path.split("/"):
            raise WorkspaceUnavailable("container process cgroup mismatch")
    except (OSError, ValueError, UnicodeError) as exc:
        if isinstance(exc, WorkspaceUnavailable):
            raise
        raise WorkspaceUnavailable("container process identity unavailable") from exc
    return start_ticks, cgroup_path


def _required_field(value: object, *path: str) -> object:
    for name in path:
        if not isinstance(value, dict) or name not in value:
            raise WorkspaceUnavailable("incomplete effective container profile")
        value = value[name]
    return value


def _process_arg_ok(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and "\x00" not in value
        and "\n" not in value
        and "\r" not in value
        and len(value.encode("utf-8")) <= _MAX_PROCESS_ARG_BYTES
    )


def normalize_process_cwd(cwd: object) -> str:
    """Относительный cwd внутри /workspace; выход за корень — отказ."""
    if not isinstance(cwd, str) or not cwd or any(ord(character) < 32 for character in cwd):
        raise ProcessCwdInvalid("workspace process cwd is invalid")
    if cwd.startswith("/") or "\\" in cwd:
        raise ProcessCwdInvalid("workspace process cwd must be relative")
    parts: list[str] = []
    for part in cwd.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ProcessCwdInvalid("workspace process cwd must stay inside the workspace")
        parts.append(part)
    return "/".join(parts) if parts else "."


@dataclass(frozen=True)
class EngineProcessIdentity:
    """Engine identity of one qualified process run (container + host evidence)."""

    container_id: str
    container_name: str
    engine_revision: str
    host_pid: int | None = None
    start_ticks: int | None = None
    cgroup_path: str | None = None


@dataclass(frozen=True)
class QualifiedProcessProfile:
    """Доверенный профиль generic process: закрытый точный argv allowlist.

    Не model input: экземпляр создаёт доверенный код, executor принимает только
    профили из своего зарегистрированного набора. Оболочки не допускаются;
    shell=True не используется. Verifier-профиль #164 не расширяется: образ
    остаётся отдельным квалифицированным Python image.
    """

    profile_id: str
    allowlist: tuple[tuple[str, ...], ...]
    image: str = QUALIFIED_PYTHON_IMAGE

    def __post_init__(self) -> None:
        if (
            not isinstance(self.profile_id, str)
            or not self.profile_id
            or len(self.profile_id) > 64
            or any(
                character not in "abcdefghijklmnopqrstuvwxyz0123456789._-"
                for character in self.profile_id
            )
        ):
            raise ValueError("invalid process profile id")
        if self.image != QUALIFIED_PYTHON_IMAGE:
            raise ValueError("unqualified process image")
        if not isinstance(self.allowlist, tuple) or not self.allowlist:
            raise ValueError("process profile requires a closed allowlist")
        if len(set(self.allowlist)) != len(self.allowlist):
            raise ValueError("duplicate process allowlist entry")
        for entry in self.allowlist:
            if (
                not isinstance(entry, tuple)
                or not entry
                or len(entry) > _MAX_PROCESS_ARGV_ENTRIES
                or not all(_process_arg_ok(arg) for arg in entry)
                or sum(len(arg.encode("utf-8")) for arg in entry) > _MAX_PROCESS_ARGV_BYTES
            ):
                raise ValueError("invalid process allowlist entry")
            executable = entry[0].rsplit("/", 1)[-1].lower()
            if executable in _PROCESS_SHELL_EXECUTABLES:
                raise ValueError("shell executables are not allowlisted")

    @property
    def revision(self) -> str:
        return hashlib.sha256(
            repr(
                (
                    QUALIFIED_PROCESS_PROFILE_VERSION,
                    self.profile_id,
                    self.image,
                    self.allowlist,
                )
            ).encode()
        ).hexdigest()

    def permits(self, argv: tuple[str, ...]) -> bool:
        return isinstance(argv, tuple) and argv in self.allowlist


@dataclass(frozen=True)
class PreparedPythonContainer:
    container_id: str
    name: str
    bounded: BoundedStage
    script: str
    profile_revision: str

    @property
    def stage(self) -> WorkspaceStage:
        return self.bounded.stage


@dataclass(frozen=True)
class PreparedCommandContainer:
    """Container for a fixed qualified verifier or Git observation command."""

    container_id: str
    name: str
    bounded: BoundedStage
    command: tuple[str, ...]
    profile_revision: str

    @property
    def stage(self) -> WorkspaceStage:
        return self.bounded.stage


@dataclass(frozen=True)
class PreparedProcessContainer:
    """Контейнер generic process: одна команда, один process_id на запуск."""

    container_id: str
    name: str
    bounded: BoundedStage
    process_id: str
    argv: tuple[str, ...]
    cwd: str
    working_dir: str
    process_profile_id: str
    process_profile_revision: str
    profile_revision: str

    @property
    def stage(self) -> WorkspaceStage:
        return self.bounded.stage


@dataclass(frozen=True)
class PreparedWorkspaceProcessContainer:
    """Долгоживущий workspace-процесс: один контейнер, один process_id, bounded log."""

    container_id: str
    name: str
    bounded: BoundedStage
    process_id: str
    argv: tuple[str, ...]
    cwd: str
    working_dir: str
    profile_revision: str
    log_max_bytes: int

    @property
    def stage(self) -> WorkspaceStage:
        return self.bounded.stage


PreparedContainer = (
    PreparedPythonContainer
    | PreparedCommandContainer
    | PreparedProcessContainer
    | PreparedWorkspaceProcessContainer
)


def _engine_timeout_args(seconds: int | None) -> list[str]:
    """Trusted opt-in connected runtime fence (Podman/conmon, not controller)."""
    if seconds is None:
        return []
    if type(seconds) is not int or not 1 <= seconds <= 45:
        raise WorkspaceUnavailable("invalid connected engine timeout")
    return [f"--timeout={seconds}"]


@dataclass(frozen=True)
class RootlessPodmanProfile:
    """Конкретный проверенный local profile; ни socket, ни generic allow flag.

    Qualify читает фактические engine/image metadata. Перед каждым control call
    проверяются исходные UID, configuration и executable bindings. Никакой
    download/daemon start/config repair внутри runtime не выполняется.
    """

    state_root: Path
    uid: int
    gid: int
    revision: str
    _directories: tuple[tuple[Path, tuple[int, ...]], ...]
    _files: tuple[tuple[Path, tuple[int, ...]], ...]
    # Ревизия command-профиля; None — образ verifier не квалифицирован,
    # Python-путь при этом остаётся квалифицированным.
    command_revision: str | None = None

    @classmethod
    def qualify(cls, state_root: Path) -> RootlessPodmanProfile:
        if sys.platform != "linux":
            raise WorkspaceUnavailable("rootless execution requires a qualified Linux host")
        if os.geteuid() == 0:
            raise WorkspaceUnavailable("rootless execution requires non-root identity")
        state_root = state_root.absolute()
        canonical = state_root.resolve()
        for sandbox in (
            Path(__file__).resolve().parents[1] / "sandbox",
            Path.cwd() / "sandbox",
        ):
            sandbox = sandbox.resolve()
            if canonical.is_relative_to(sandbox) or sandbox.is_relative_to(canonical):
                raise WorkspaceUnavailable("rootless state overlaps ordinary sandbox resources")
        if any(character in str(state_root) for character in (",", ":", "\n", "\r", "\x00")):
            raise WorkspaceUnavailable("unsupported rootless state path")
        try:
            directories = tuple(
                (path, _signature(path, directory=True))
                for path in (
                    state_root,
                    *(
                        state_root / name
                        for name in ("home", "config", "data", "storage", "runroot", "tmp", "hooks")
                    ),
                    Path(f"/run/user/{os.geteuid()}"),
                )
            )
            config = state_root / "containers.conf"
            config_signature = _signature(config)
            if config_signature[3] != os.geteuid() or config_signature[4] > 4096:
                raise WorkspaceUnavailable("unexpected rootless engine configuration")
            fd = os.open(config, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
            try:
                pinned = os.fstat(fd)
                if (pinned.st_dev, pinned.st_ino) != config_signature[:2]:
                    raise WorkspaceUnavailable("rootless configuration inode changed")
                content = os.read(fd, 4097)
                if _signature(config) != config_signature:
                    raise WorkspaceUnavailable("rootless configuration changed")
            finally:
                os.close(fd)
            if len(content) > 4096 or tomllib.loads(content.decode()) != {
                "engine": {"runtime": "runc"}
            }:
                raise WorkspaceUnavailable("unexpected rootless engine configuration")
            files = tuple(
                (path, _signature(path))
                for path in (
                    config,
                    Path("/usr/bin/podman"),
                    Path("/usr/bin/runc"),
                    Path("/usr/bin/conmon"),
                    Path("/usr/share/containers/seccomp.json"),
                )
            )
            if files[0][1][3] != os.geteuid() or any(
                signature[3] != 0 for _, signature in files[1:]
            ):
                raise WorkspaceUnavailable("rootless profile file owner mismatch")
            revision = hashlib.sha256(
                repr(
                    (QUALIFIED_PROFILE_VERSION, QUALIFIED_PYTHON_IMAGE, directories, files)
                ).encode()
            ).hexdigest()
            profile = cls(state_root, os.geteuid(), os.getegid(), revision, directories, files)
            profile.check_current()
            info = profile.json_control(["info", "--format=json"])
            expected = {
                ("host", "security", "rootless"): True,
                ("host", "security", "seccompEnabled"): True,
                ("host", "security", "seccompProfilePath"): "/usr/share/containers/seccomp.json",
                ("host", "ociRuntime", "name"): "runc",
                ("host", "ociRuntime", "path"): "/usr/bin/runc",
                ("host", "ociRuntime", "package"): "runc_1.4.0-0ubuntu1_amd64",
                ("host", "conmon", "path"): "/usr/bin/conmon",
                ("host", "conmon", "package"): "conmon_2.1.13+ds1-2_amd64",
                ("version", "Version"): "5.7.0",
                ("version", "BuildOrigin"): "Ubuntu",
                ("version", "OsArch"): "linux/amd64",
                ("store", "graphDriverName"): "vfs",
                ("store", "graphRoot"): str(state_root / "storage"),
                ("store", "runRoot"): str(state_root / "runroot"),
            }
            for path, value in expected.items():
                actual = _field(info, *path)
                if type(actual) is not type(value) or actual != value:
                    raise WorkspaceUnavailable("rootless engine differs from qualified profile")
            images = profile.json_control(["image", "inspect", QUALIFIED_PYTHON_IMAGE])
            if not isinstance(images, list) or len(images) != 1:
                raise WorkspaceUnavailable("qualified image unavailable")
            image = images[0]
            for key, value in {
                "Id": QUALIFIED_PYTHON_IMAGE,
                "Os": "linux",
                "Architecture": "amd64",
            }.items():
                if _field(image, key) != value:
                    raise WorkspaceUnavailable("image differs from qualified profile")
            # Podman может выбрать index либо platform manifest в поле Digest.
            # Оба уже проверены I1; immutable image ID и official repository binding обязательны.
            if _field(image, "Digest") not in (QUALIFIED_PYTHON_DIGEST, QUALIFIED_AMD64_DIGEST):
                raise WorkspaceUnavailable("image manifest differs from qualified profile")
            digests = _field(image, "RepoDigests")
            if not isinstance(digests, list) or not all(
                f"docker.io/library/python@{digest}" in digests
                for digest in (QUALIFIED_PYTHON_DIGEST, QUALIFIED_AMD64_DIGEST)
            ):
                raise WorkspaceUnavailable("qualified image repository binding unavailable")
            if _field(image, "Config", "Entrypoint") not in (None, []):
                raise WorkspaceUnavailable("unexpected image entrypoint")
            if _field(image, "Config", "Volumes") not in (None, {}):
                raise WorkspaceUnavailable("unexpected image volumes")
            # Command-образ квалифицируется независимо: его отсутствие или
            # несоответствие не ломает Python-профиль, только verifier-путь.
            command_revision: str | None = None
            try:
                command_images = profile.json_control(["image", "inspect", QUALIFIED_COMMAND_IMAGE])
                if isinstance(command_images, list) and len(command_images) == 1:
                    command_image = command_images[0]
                    for key, value in {
                        "Id": QUALIFIED_COMMAND_IMAGE,
                        "Os": "linux",
                        "Architecture": "amd64",
                    }.items():
                        if _field(command_image, key) != value:
                            raise WorkspaceUnavailable(
                                "command image differs from qualified profile"
                            )
                    if _field(command_image, "Digest") not in (
                        QUALIFIED_COMMAND_DIGEST,
                        QUALIFIED_COMMAND_AMD64_DIGEST,
                    ):
                        raise WorkspaceUnavailable(
                            "command image manifest differs from qualified profile"
                        )
                    command_digests = _field(command_image, "RepoDigests")
                    if not isinstance(command_digests, list) or not all(
                        f"docker.io/library/python@{digest}" in command_digests
                        for digest in (
                            QUALIFIED_COMMAND_DIGEST,
                            QUALIFIED_COMMAND_AMD64_DIGEST,
                        )
                    ):
                        raise WorkspaceUnavailable("command image repository binding unavailable")
                    if _field(command_image, "Config", "Entrypoint") not in (None, []):
                        raise WorkspaceUnavailable("unexpected command image entrypoint")
                    if _field(command_image, "Config", "Volumes") not in (None, {}):
                        raise WorkspaceUnavailable("unexpected command image volumes")
                    command_revision = hashlib.sha256(
                        repr(
                            (
                                QUALIFIED_COMMAND_PROFILE_VERSION,
                                QUALIFIED_COMMAND_IMAGE,
                                directories,
                                files,
                            )
                        ).encode()
                    ).hexdigest()
            except WorkspaceUnavailable:
                command_revision = None
            profile = replace(profile, command_revision=command_revision)
            profile.check_current()
            return profile
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if isinstance(exc, WorkspaceUnavailable):
                raise
            raise WorkspaceUnavailable("rootless profile qualification unavailable") from exc

    def check_current(self) -> None:
        if os.geteuid() != self.uid or os.getegid() != self.gid or self.uid == 0:
            raise WorkspaceUnavailable("rootless identity changed")
        try:
            for path, expected in self._directories:
                if _signature(path, directory=True) != expected:
                    raise WorkspaceUnavailable("rootless state directory binding changed")
            for path, expected in self._files:
                if _signature(path) != expected:
                    raise WorkspaceUnavailable("rootless profile file binding changed")
            if next((self.state_root / "hooks").iterdir(), None) is not None:
                raise WorkspaceUnavailable("rootless hooks are not empty")
            # mounts.conf может добавлять secrets при start, не только caller bind mounts.
            for path in (
                Path("/usr/share/containers/mounts.conf"),
                Path("/etc/containers/mounts.conf"),
                self.state_root / "config/containers/mounts.conf",
                self.state_root / "home/.config/containers/mounts.conf",
            ):
                if os.path.lexists(path):
                    raise WorkspaceUnavailable("automatic container mounts are unqualified")
        except OSError as exc:
            raise WorkspaceUnavailable("rootless profile binding unavailable") from exc

    def environment(self) -> dict[str, str]:
        root = self.state_root
        return {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(root / "home"),
            "XDG_RUNTIME_DIR": f"/run/user/{self.uid}",
            "XDG_CONFIG_HOME": str(root / "config"),
            "XDG_DATA_HOME": str(root / "data"),
            "CONTAINERS_CONF": str(root / "containers.conf"),
            "TMPDIR": str(root / "tmp"),
            "LANG": "C.UTF-8",
        }

    def argv(self) -> list[str]:
        root = self.state_root
        return [
            "/usr/bin/podman",
            "--remote=false",
            "--root",
            str(root / "storage"),
            "--runroot",
            str(root / "runroot"),
            "--storage-driver=vfs",
            "--tmpdir",
            str(root / "tmp"),
            "--events-backend=file",
            "--hooks-dir",
            str(root / "hooks"),
        ]

    def control(
        self, args: list[str], *, timeout: float = 15
    ) -> subprocess.CompletedProcess[bytes]:
        self.check_current()
        return subprocess.run(
            self.argv() + args,
            env=self.environment(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            close_fds=True,
            timeout=timeout,
            check=False,
        )

    def _admit(self, args: list[str], *, operation: str) -> subprocess.CompletedProcess[bytes]:
        """Выполнить engine create собственного контейнера.

        Engine может создать контейнер и затем не ответить (timeout или сбой
        транспорта): такой исход не подтверждает отсутствие контейнера, поэтому
        вызывающая сторона обязана узнать об этом отдельным типом. Имя операции
        известно ещё до вызова engine и передаётся вместе с отказом: без него
        удержанный stage нельзя связать с возможным контейнером.
        """
        try:
            return self.control(args)
        except (OSError, ValueError, subprocess.SubprocessError):
            raise WorkspaceAdmissionUnconfirmed(
                "isolated container creation outcome unknown", operation=operation
            ) from None

    def _discard_admitted(self, reference: str) -> bool:
        """Удалить контейнер, созданный этим же admission.

        ``reference`` — только имя или идентификатор, выданные собственным
        ``create``; ``--ignore`` терпит уже отсутствующий контейнер. True —
        removal подтверждён (engine вернул 0 без диагностики), False — нет.
        """
        try:
            result = self.control(["rm", "--force", "--time=1", "--ignore", reference])
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        return result.returncode == 0 and not result.stderr

    def json_control(self, args: list[str]) -> object:
        result = self.control(args)
        if result.returncode != 0:
            raise WorkspaceUnavailable("rootless engine metadata unavailable")
        try:
            value: object = json.loads(result.stdout)
            return value
        except (ValueError, UnicodeError) as exc:
            raise WorkspaceUnavailable("invalid rootless engine metadata") from exc

    def create_python_container(
        self, bounded: BoundedStage, script: str
    ) -> PreparedPythonContainer:
        if not isinstance(bounded, BoundedStage) or bounded.pool.profile is not self:
            raise WorkspaceUnavailable("bounded workspace environment required")
        bounded.pool.check_stage(bounded)
        stage = bounded.stage
        if stage.binding.environment_revision != bounded.pool.execution_revision:
            raise WorkspaceUnavailable("workspace environment binding changed")
        relative = Path(script)
        if (
            not script
            or relative.is_absolute()
            or ".." in relative.parts
            or relative.suffix != ".py"
            or any(character in str(stage.root) for character in (",", ":", "\n", "\r", "\x00"))
        ):
            raise WorkspaceUnavailable("invalid isolated Python script path")
        stage_signature = _signature(stage.root, directory=True)
        if stage_signature[:2] != stage.identity:
            raise WorkspaceUnavailable("workspace stage identity changed")
        name = f"slavikai-workspace-{uuid.uuid4().hex}"
        command = ["python", "--", f"/workspace/{relative.as_posix()}"]
        result = self._admit(
            [
                "create",
                "--name",
                name,
                "--label",
                f"slavikai.workspace.operation={name}",
                "--pull=never",
                "--log-driver=none",
                "--network=none",
                "--pid=private",
                "--ipc=private",
                "--uts=private",
                "--userns=keep-id",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev,noexec,size=32m",
                "--pids-limit=64",
                "--memory=256m",
                "--workdir=/workspace",
                "--env=HOME=/tmp/home",
                "--http-proxy=false",
                "--image-volume=ignore",
                "--mount",
                f"type=bind,src={bounded.engine_root},dst=/workspace,rw,nosuid,nodev",
                QUALIFIED_PYTHON_IMAGE,
                *command,
            ],
            operation=name,
        )
        if result.returncode != 0:
            raise WorkspaceUnavailable("isolated container creation failed; execution not started")
        try:
            container_id = result.stdout.strip().decode("ascii")
        except UnicodeError:
            container_id = ""
        if len(container_id) != 64 or any(
            character not in "0123456789abcdef" for character in container_id
        ):
            # Create вернул успех: контейнер существует, но его идентичность
            # непригодна. Удаление — по собственному уникальному имени этого
            # вызова; чужие jobs не затрагиваются.
            if not self._discard_admitted(name):
                raise WorkspaceAdmissionUnconfirmed(
                    "isolated container removal after admission is unconfirmed",
                    operation=name,
                ) from None
            raise WorkspaceUnavailable("container identity unavailable; execution not started")
        prepared = PreparedPythonContainer(container_id, name, bounded, command[-1], self.revision)
        try:
            self.verify_created(prepared)
            if result.stderr:
                raise WorkspaceUnavailable("unexpected isolated container creation diagnostic")
            return prepared
        except (OSError, ValueError, subprocess.SubprocessError):
            # Только ID, полученный от собственного успешного create; чужие jobs не затрагиваются.
            if not self._discard_admitted(container_id):
                raise WorkspaceAdmissionUnconfirmed(
                    "isolated container removal after admission is unconfirmed",
                    operation=name,
                    container_id=container_id,
                ) from None
            raise

    def create_process_container(
        self,
        bounded: BoundedStage,
        argv: list[str] | tuple[str, ...],
        *,
        cwd: str,
        process_profile: QualifiedProcessProfile,
        process_id: str,
        engine_timeout_seconds: int | None = None,
    ) -> PreparedProcessContainer:
        """Generic process container: точный allowlisted argv, один контейнер.

        Доверенный профиль обязан входить в набор executor'а и использовать
        квалифицированный Python image; verifier-профиль не расширяется.
        Закрытый allowlist — точные argv, без оболочки и shell=True. cwd
        относительный внутри /workspace. Один уникальный process_id на запуск;
        имя контейнера и label связывают контейнер с этой операцией.
        Confinement — тот же, что у Python/command-путей (read-only rootfs).
        """
        if (
            not isinstance(process_profile, QualifiedProcessProfile)
            or process_profile.image != QUALIFIED_PYTHON_IMAGE
        ):
            raise ProcessProfileNotAllowlisted("isolated process profile is not allowlisted")
        if len(process_id) != 32 or any(
            character not in "0123456789abcdef" for character in process_id
        ):
            raise WorkspaceUnavailable("invalid process identity")
        if (
            not isinstance(argv, (list, tuple))
            or not argv
            or not all(isinstance(arg, str) for arg in argv)
            or not process_profile.permits(tuple(argv))
        ):
            raise ProcessCommandNotAllowlisted("isolated process command is not allowlisted")
        normalized_cwd = normalize_process_cwd(cwd)
        if not isinstance(bounded, BoundedStage) or bounded.pool.profile is not self:
            raise WorkspaceUnavailable("bounded workspace environment required")
        bounded.pool.check_stage(bounded)
        stage = bounded.stage
        if stage.binding.environment_revision != bounded.pool.execution_revision:
            raise WorkspaceUnavailable("workspace environment binding changed")
        if any(character in str(stage.root) for character in (",", ":", "\n", "\r", "\x00")):
            raise WorkspaceUnavailable("invalid isolated workspace path")
        stage_signature = _signature(stage.root, directory=True)
        if stage_signature[:2] != stage.identity:
            raise WorkspaceUnavailable("workspace stage identity changed")
        command = list(argv)
        working_dir = "/workspace" if normalized_cwd == "." else f"/workspace/{normalized_cwd}"
        name = f"slavikai-workspace-{process_id}"
        result = self._admit(
            [
                "create",
                "--name",
                name,
                "--label",
                f"slavikai.workspace.operation={name}",
                "--label",
                f"slavikai.process.id={process_id}",
                "--pull=never",
                *_engine_timeout_args(engine_timeout_seconds),
                "--log-driver=none",
                "--network=none",
                "--pid=private",
                "--ipc=private",
                "--uts=private",
                "--userns=keep-id",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev,noexec,size=32m",
                "--pids-limit=64",
                "--memory=256m",
                f"--workdir={working_dir}",
                "--env=HOME=/tmp/home",
                "--http-proxy=false",
                "--image-volume=ignore",
                "--mount",
                f"type=bind,src={bounded.engine_root},dst=/workspace,rw,nosuid,nodev",
                QUALIFIED_PYTHON_IMAGE,
                *command,
            ],
            operation=name,
        )
        if result.returncode != 0:
            raise WorkspaceUnavailable("isolated container creation failed; execution not started")
        try:
            container_id = result.stdout.strip().decode("ascii")
        except UnicodeError:
            container_id = ""
        if len(container_id) != 64 or any(
            character not in "0123456789abcdef" for character in container_id
        ):
            if not self._discard_admitted(name):
                raise WorkspaceAdmissionUnconfirmed(
                    "isolated container removal after admission is unconfirmed",
                    operation=name,
                ) from None
            raise WorkspaceUnavailable("container identity unavailable; execution not started")
        prepared = PreparedProcessContainer(
            container_id,
            name,
            bounded,
            process_id,
            tuple(command),
            normalized_cwd,
            working_dir,
            process_profile.profile_id,
            process_profile.revision,
            self.revision,
        )
        try:
            self.verify_created_process(prepared)
            if result.stderr:
                raise WorkspaceUnavailable("unexpected isolated container creation diagnostic")
            return prepared
        except (OSError, ValueError, subprocess.SubprocessError):
            if not self._discard_admitted(container_id):
                raise WorkspaceAdmissionUnconfirmed(
                    "isolated container removal after admission is unconfirmed",
                    operation=name,
                    container_id=container_id,
                ) from None
            raise

    def create_workspace_process_container(
        self,
        bounded: BoundedStage,
        argv: list[str] | tuple[str, ...],
        *,
        cwd: str,
        process_id: str,
        log_max_bytes: int,
    ) -> PreparedWorkspaceProcessContainer:
        """Долгоживущий workspace-процесс: тот же confinement, engine log rotation.

        Один контейнер на ``process_id`` с label ``slavikai.process.id``; образ
        и confinement flags те же, что у qualified generic process (read-only
        rootfs, network/pid/ipc/uts none/private, CapDrop, no-new-privileges,
        memory/pids limits, rw bind только bounded stage). Логи пишет engine в
        ``k8s-file`` с ``max-size``: размер файла ограничен движком, старые
        строки вытесняются без неограниченного роста. Shell не используется.
        """
        if type(log_max_bytes) is not int or log_max_bytes <= 0:
            raise WorkspaceUnavailable("workspace process log limit is invalid")
        if len(process_id) != 32 or any(
            character not in "0123456789abcdef" for character in process_id
        ):
            raise WorkspaceUnavailable("invalid workspace process identity")
        if (
            not isinstance(argv, (list, tuple))
            or not argv
            or len(argv) > _MAX_PROCESS_ARGV_ENTRIES
            or not all(_process_arg_ok(arg) for arg in argv)
            or sum(len(arg.encode("utf-8")) for arg in argv) > _MAX_PROCESS_ARGV_BYTES
        ):
            raise WorkspaceUnavailable("workspace process command is invalid")
        executable = argv[0].rsplit("/", 1)[-1].lower()
        if executable in _PROCESS_SHELL_EXECUTABLES:
            raise WorkspaceUnavailable("shell executables are not allowed")
        normalized_cwd = normalize_process_cwd(cwd)
        if not isinstance(bounded, BoundedStage) or bounded.pool.profile is not self:
            raise WorkspaceUnavailable("bounded workspace environment required")
        bounded.pool.check_stage(bounded)
        stage = bounded.stage
        if stage.binding.environment_revision != bounded.pool.execution_revision:
            raise WorkspaceUnavailable("workspace environment binding changed")
        if any(character in str(stage.root) for character in (",", ":", "\n", "\r", "\x00")):
            raise WorkspaceUnavailable("invalid isolated workspace path")
        stage_signature = _signature(stage.root, directory=True)
        if stage_signature[:2] != stage.identity:
            raise WorkspaceUnavailable("workspace stage identity changed")
        command = [str(arg) for arg in argv]
        working_dir = "/workspace" if normalized_cwd == "." else f"/workspace/{normalized_cwd}"
        name = f"slavikai-workspace-{process_id}"
        result = self._admit(
            [
                "create",
                "--name",
                name,
                "--label",
                f"slavikai.workspace.operation={name}",
                "--label",
                f"slavikai.process.id={process_id}",
                "--pull=never",
                "--log-driver=k8s-file",
                "--log-opt",
                f"max-size={log_max_bytes}b",
                "--network=none",
                "--pid=private",
                "--ipc=private",
                "--uts=private",
                "--userns=keep-id",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev,noexec,size=32m",
                "--pids-limit=64",
                "--memory=256m",
                f"--workdir={working_dir}",
                "--env=HOME=/tmp/home",
                "--http-proxy=false",
                "--image-volume=ignore",
                "--mount",
                f"type=bind,src={bounded.engine_root},dst=/workspace,rw,nosuid,nodev",
                QUALIFIED_PYTHON_IMAGE,
                *command,
            ],
            operation=name,
        )
        if result.returncode != 0:
            raise WorkspaceUnavailable("isolated container creation failed; execution not started")
        try:
            container_id = result.stdout.strip().decode("ascii")
        except UnicodeError:
            container_id = ""
        if len(container_id) != 64 or any(
            character not in "0123456789abcdef" for character in container_id
        ):
            if not self._discard_admitted(name):
                raise WorkspaceAdmissionUnconfirmed(
                    "isolated container removal after admission is unconfirmed",
                    operation=name,
                ) from None
            raise WorkspaceUnavailable("container identity unavailable; execution not started")
        prepared = PreparedWorkspaceProcessContainer(
            container_id,
            name,
            bounded,
            process_id,
            tuple(command),
            normalized_cwd,
            working_dir,
            self.revision,
            log_max_bytes,
        )
        try:
            self._verify_created(
                prepared,
                profile_revision=self.revision,
                image=QUALIFIED_PYTHON_IMAGE,
                command=list(command),
                working_dir=working_dir,
                process_id=process_id,
                log_driver="k8s-file",
            )
            if result.stderr:
                raise WorkspaceUnavailable("unexpected isolated container creation diagnostic")
            return prepared
        except (OSError, ValueError, subprocess.SubprocessError):
            if not self._discard_admitted(container_id):
                raise WorkspaceAdmissionUnconfirmed(
                    "isolated container removal after admission is unconfirmed",
                    operation=name,
                    container_id=container_id,
                ) from None
            raise

    def create_command_container(
        self,
        bounded: BoundedStage,
        argv: list[str],
        *,
        engine_timeout_seconds: int | None = None,
    ) -> PreparedCommandContainer:
        """Контейнер штатного process verifier. Allowlist — ровно
        ["make", "-B", "-r", "-f", "Makefile", "check"].

        Явный `-f Makefile` фиксирует проверяемый файл: без него make
        выбрал бы GNUmakefile/makefile вместо доверенного Makefile.
        `-B` заставляет make всегда выполнять recipe цели: файл или
        каталог `check` в workspace больше не даёт `up to date` без проверки.
        `-r` отключает встроенные правила make: `Makefile.sh` и любой
        другой файл больше не могут пересоздать доверенный Makefile
        внутри stage через неявное правило `%: %.sh`.
        Отказ — до любого обращения к engine при любом другом argv и до
        создания контейнера при неквалифицированном command-профиле.
        Confinement — тот же, что у Python-пути.
        """
        if tuple(argv) != CANONICAL_CHECK_COMMAND:
            raise WorkspaceUnavailable("isolated command is not allowlisted")
        return self._create_fixed_command_container(
            bounded, CANONICAL_CHECK_COMMAND, engine_timeout_seconds=engine_timeout_seconds
        )

    def create_git_observation_container(
        self, bounded: BoundedStage, *, engine_timeout_seconds: int | None = None
    ) -> PreparedCommandContainer:
        return self._create_fixed_command_container(
            bounded, GIT_OBSERVATION_COMMAND, engine_timeout_seconds=engine_timeout_seconds
        )

    def create_git_mutation_container(
        self,
        bounded: BoundedStage,
        argv: tuple[str, ...],
        *,
        engine_timeout_seconds: int | None = None,
    ) -> PreparedCommandContainer:
        if not is_git_mutation_command(argv):
            raise WorkspaceUnavailable("isolated Git mutation command is not allowlisted")
        return self._create_fixed_command_container(
            bounded, argv, engine_timeout_seconds=engine_timeout_seconds
        )

    def _create_fixed_command_container(
        self,
        bounded: BoundedStage,
        argv: tuple[str, ...],
        *,
        engine_timeout_seconds: int | None = None,
    ) -> PreparedCommandContainer:
        if argv not in (
            CANONICAL_CHECK_COMMAND,
            GIT_OBSERVATION_COMMAND,
        ) and not is_git_mutation_command(argv):
            raise WorkspaceUnavailable("isolated command is not allowlisted")
        if self.command_revision is None:
            raise WorkspaceUnavailable("command execution profile is not qualified")
        if not isinstance(bounded, BoundedStage) or bounded.pool.profile is not self:
            raise WorkspaceUnavailable("bounded workspace environment required")
        bounded.pool.check_stage(bounded)
        stage = bounded.stage
        if stage.binding.environment_revision != bounded.pool.execution_revision:
            raise WorkspaceUnavailable("workspace environment binding changed")
        if any(character in str(stage.root) for character in (",", ":", "\n", "\r", "\x00")):
            raise WorkspaceUnavailable("invalid isolated workspace path")
        stage_signature = _signature(stage.root, directory=True)
        if stage_signature[:2] != stage.identity:
            raise WorkspaceUnavailable("workspace stage identity changed")
        name = f"slavikai-workspace-{uuid.uuid4().hex}"
        command = list(argv)
        result = self._admit(
            [
                "create",
                "--name",
                name,
                "--label",
                f"slavikai.workspace.operation={name}",
                "--pull=never",
                *_engine_timeout_args(engine_timeout_seconds),
                "--log-driver=none",
                "--network=none",
                "--pid=private",
                "--ipc=private",
                "--uts=private",
                "--userns=keep-id",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev,noexec,size=32m",
                "--pids-limit=64",
                "--memory=256m",
                "--workdir=/workspace",
                "--env=HOME=/tmp/home",
                "--http-proxy=false",
                "--image-volume=ignore",
                "--mount",
                f"type=bind,src={bounded.engine_root},dst=/workspace,rw,nosuid,nodev",
                QUALIFIED_COMMAND_IMAGE,
                *command,
            ],
            operation=name,
        )
        if result.returncode != 0:
            raise WorkspaceUnavailable("isolated container creation failed; execution not started")
        try:
            container_id = result.stdout.strip().decode("ascii")
        except UnicodeError:
            container_id = ""
        if len(container_id) != 64 or any(
            character not in "0123456789abcdef" for character in container_id
        ):
            # Create вернул успех: контейнер существует, но его идентичность
            # непригодна. Удаление — по собственному уникальному имени этого
            # вызова; чужие jobs не затрагиваются.
            if not self._discard_admitted(name):
                raise WorkspaceAdmissionUnconfirmed(
                    "isolated container removal after admission is unconfirmed",
                    operation=name,
                ) from None
            raise WorkspaceUnavailable("container identity unavailable; execution not started")
        prepared = PreparedCommandContainer(
            container_id, name, bounded, tuple(command), self.command_revision
        )
        try:
            self.verify_created_command(prepared)
            if result.stderr:
                raise WorkspaceUnavailable("unexpected isolated container creation diagnostic")
            return prepared
        except (OSError, ValueError, subprocess.SubprocessError):
            # Только ID, полученный от собственного успешного create; чужие jobs не затрагиваются.
            if not self._discard_admitted(container_id):
                raise WorkspaceAdmissionUnconfirmed(
                    "isolated container removal after admission is unconfirmed",
                    operation=name,
                    container_id=container_id,
                ) from None
            raise

    def verify_created(self, prepared: PreparedPythonContainer) -> None:
        self._verify_created(
            prepared,
            profile_revision=self.revision,
            image=QUALIFIED_PYTHON_IMAGE,
            command=["python", "--", prepared.script],
        )

    def verify_created_command(self, prepared: PreparedCommandContainer) -> None:
        if prepared.command not in (
            CANONICAL_CHECK_COMMAND,
            GIT_OBSERVATION_COMMAND,
        ) and not is_git_mutation_command(prepared.command):
            raise WorkspaceUnavailable("isolated command is not allowlisted")
        self._verify_created(
            prepared,
            profile_revision=self.command_revision,
            image=QUALIFIED_COMMAND_IMAGE,
            command=list(prepared.command),
        )

    def verify_created_process(self, prepared: PreparedProcessContainer) -> None:
        self._verify_created(
            prepared,
            profile_revision=self.revision,
            image=QUALIFIED_PYTHON_IMAGE,
            command=list(prepared.argv),
            working_dir=prepared.working_dir,
            process_id=prepared.process_id,
        )

    def _verify_created(
        self,
        prepared: PreparedContainer,
        *,
        profile_revision: str | None,
        image: str,
        command: list[str],
        working_dir: str = "/workspace",
        process_id: str | None = None,
        log_driver: str = "none",
    ) -> None:
        prepared.bounded.pool.check_stage(prepared.bounded)
        if (
            prepared.profile_revision != profile_revision
            or prepared.stage.binding.environment_revision
            != prepared.bounded.pool.execution_revision
        ):
            raise WorkspaceUnavailable("container environment binding changed")
        signature = _signature(prepared.stage.root, directory=True)
        if signature[:2] != prepared.stage.identity:
            raise WorkspaceUnavailable("workspace stage identity changed")
        records = self.json_control(["inspect", prepared.container_id])
        if not isinstance(records, list) or len(records) != 1:
            raise WorkspaceUnavailable("effective container metadata unavailable")
        record = records[0]
        expected: dict[tuple[str, ...], object] = {
            ("Id",): prepared.container_id,
            ("Name",): prepared.name,
            ("Image",): image,
            ("OCIRuntime",): "runc",
            ("State", "Status"): "created",
            ("State", "Running"): False,
            ("State", "Pid"): 0,
            ("Config", "WorkingDir"): working_dir,
            ("Config", "User"): f"{self.uid}:{self.gid}",
            ("Config", "Cmd"): command,
            ("Config", "Tty"): False,
            ("Config", "OpenStdin"): False,
            ("Config", "AttachStdin"): False,
            ("Config", "Entrypoint"): None,
            ("Config", "Volumes"): None,
            ("Config", "Labels", "slavikai.workspace.operation"): prepared.name,
            ("HostConfig", "NetworkMode"): "none",
            ("HostConfig", "PortBindings"): {},
            ("HostConfig", "PublishAllPorts"): False,
            ("HostConfig", "Privileged"): False,
            ("HostConfig", "ReadonlyRootfs"): True,
            ("HostConfig", "PidMode"): "private",
            ("HostConfig", "IpcMode"): "private",
            ("HostConfig", "UTSMode"): "private",
            ("HostConfig", "CgroupMode"): "private",
            ("HostConfig", "UsernsMode"): "private",
            ("HostConfig", "Devices"): [],
            ("HostConfig", "CapAdd"): [],
            ("HostConfig", "CapDrop"): list(QUALIFIED_CAP_DROP),
            ("HostConfig", "GroupAdd"): [],
            ("HostConfig", "VolumesFrom"): None,
            ("HostConfig", "Links"): None,
            ("HostConfig", "Memory"): 268435456,
            ("HostConfig", "PidsLimit"): 64,
            ("HostConfig", "SecurityOpt"): ["no-new-privileges"],
            ("HostConfig", "RestartPolicy"): {"Name": "no", "MaximumRetryCount": 0},
            ("HostConfig", "AutoRemove"): False,
            ("HostConfig", "LogConfig", "Type"): log_driver,
            ("HostConfig", "Tmpfs"): {"/tmp": "rw,nosuid,nodev,noexec,size=32m,rprivate,tmpcopyup"},
            ("EffectiveCaps",): None,
            ("BoundingCaps",): None,
        }
        if process_id is not None:
            expected[("Config", "Labels", "slavikai.process.id")] = process_id
        for path, value in expected.items():
            actual = _required_field(record, *path)
            if type(actual) is not type(value) or actual != value:
                raise WorkspaceUnavailable("effective container differs from qualified profile")
        environment = _required_field(record, "Config", "Env")
        expected_environment = {
            "PATH=/usr/local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "container=podman",
            "GPG_KEY=7169605F62C751356D054A26A821E680E5FA6305",
            "PYTHON_VERSION=3.12.16",
            "PYTHON_SHA256=b5796915dc45ff745cfb4e990a7e7c93d6f546328a102ce31448d69ebc37575c",
            "LANG=C.UTF-8",
            "HOME=/tmp/home",
        }
        if (
            not isinstance(environment, list)
            or len(environment) != len(expected_environment)
            or any(
                not isinstance(value, str) or value not in expected_environment
                for value in environment
            )
            or set(environment) != expected_environment
        ):
            raise WorkspaceUnavailable("effective container environment is unqualified")
        mounts = _required_field(record, "Mounts")
        if not isinstance(mounts, list) or len(mounts) != 1:
            raise WorkspaceUnavailable("effective container mounts are unqualified")
        for key, value in {
            "Type": "bind",
            "Source": str(prepared.bounded.engine_root),
            "Destination": "/workspace",
            "RW": True,
            "Propagation": "rprivate",
            "Options": ["nosuid", "nodev", "rbind"],
        }.items():
            actual = _required_field(mounts[0], key)
            if type(actual) is not type(value) or actual != value:
                raise WorkspaceUnavailable(
                    "effective container mount differs from qualified profile"
                )
        self.check_current()

    def _owned_record(self, prepared: PreparedContainer) -> object:
        if prepared.profile_revision not in (self.revision, self.command_revision):
            raise WorkspaceUnavailable("container environment binding changed")
        records = self.json_control(["inspect", prepared.container_id])
        if not isinstance(records, list) or len(records) != 1:
            raise WorkspaceUnavailable("owned container metadata unavailable")
        record = records[0]
        for path, expected in {
            ("Id",): prepared.container_id,
            ("Name",): prepared.name,
            ("Config", "Labels", "slavikai.workspace.operation"): prepared.name,
        }.items():
            if _required_field(record, *path) != expected:
                raise WorkspaceUnavailable("container ownership mismatch")
        return record

    def finished_exit(self, prepared: PreparedContainer, *, cli_returncode: int) -> int | None:
        if cli_returncode < 0:
            return None
        record = self._owned_record(prepared)
        for path, expected in {
            ("State", "Status"): "exited",
            ("State", "Running"): False,
            ("State", "Pid"): 0,
            ("State", "Error"): "",
        }.items():
            actual = _required_field(record, *path)
            if type(actual) is not type(expected) or actual != expected:
                return None
        code = _required_field(record, "State", "ExitCode")
        if type(code) is not int or not 0 <= code <= 255 or code != cli_returncode:
            return None
        started = _required_field(record, "State", "StartedAt")
        finished = _required_field(record, "State", "FinishedAt")
        if not isinstance(started, str) or not isinstance(finished, str):
            return None
        try:
            start = datetime.fromisoformat(started.replace("Z", "+00:00"))
            end = datetime.fromisoformat(finished.replace("Z", "+00:00"))
            if (
                start.tzinfo is None
                or end.tzinfo is None
                or start <= datetime(1970, 1, 1, tzinfo=UTC)
                or end < start
            ):
                return None
        except ValueError:
            return None
        return code

    def running_identity(self, prepared: PreparedContainer) -> EngineProcessIdentity:
        """Live engine identity: container + owner-bound host PID/start/cgroup."""
        record = self._owned_record(prepared)
        status = _required_field(record, "State", "Status")
        running = _required_field(record, "State", "Running")
        pid = _required_field(record, "State", "Pid")
        if status != "running" or running is not True or type(pid) is not int or pid <= 0:
            raise WorkspaceUnavailable("container process is not running")
        start_ticks, cgroup_path = _proc_process_identity(self.uid, pid, prepared.container_id)
        # Re-inspect after reading /proc: the container must still be
        # running with the same PID, otherwise the PID could have been
        # reused by another same-UID process after container exit.
        try:
            current = self._owned_record(prepared)
            current_status = _required_field(current, "State", "Status")
            current_running = _required_field(current, "State", "Running")
            current_pid = _required_field(current, "State", "Pid")
        except (OSError, ValueError, UnicodeError) as exc:
            if isinstance(exc, WorkspaceUnavailable):
                raise
            raise WorkspaceUnavailable("container process identity unavailable") from exc
        if (
            current_status != "running"
            or current_running is not True
            or type(current_pid) is not int
            or current_pid != pid
        ):
            raise WorkspaceUnavailable("container process identity changed")
        return EngineProcessIdentity(
            prepared.container_id,
            prepared.name,
            prepared.profile_revision,
            host_pid=pid,
            start_ticks=start_ticks,
            cgroup_path=cgroup_path,
        )

    def stop_owned(self, prepared: PreparedContainer) -> bool:
        """STOP своего контейнера через engine и подтверждение stopped/exited."""
        try:
            self._owned_record(prepared)
            result = self.control(["stop", "--time", "1", prepared.container_id])
            if result.returncode != 0:
                return False
            record = self._owned_record(prepared)
            status = _required_field(record, "State", "Status")
            running = _required_field(record, "State", "Running")
            pid = _required_field(record, "State", "Pid")
            if status not in ("exited", "stopped"):
                return False
            if running is not False or type(pid) is not int or pid != 0:
                return False
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        return True

    def remove_owned(self, prepared: PreparedContainer) -> bool:
        self._owned_record(prepared)
        result = self.control(["rm", "--force", "--time=1", "--ignore", prepared.container_id])
        return result.returncode == 0 and not result.stderr

    @staticmethod
    def _valid_workspace_process_ids(container_id: str, process_id: str) -> None:
        if len(container_id) != 64 or any(
            character not in "0123456789abcdef" for character in container_id
        ):
            raise WorkspaceUnavailable("invalid workspace process container id")
        if len(process_id) != 32 or any(
            character not in "0123456789abcdef" for character in process_id
        ):
            raise WorkspaceUnavailable("invalid workspace process identity")

    def inspect_workspace_process_container(
        self, container_id: str, process_id: str
    ) -> dict[str, object]:
        """Inspect и ownership-проверка контейнера по process_id."""
        self._valid_workspace_process_ids(container_id, process_id)
        try:
            records = self.json_control(["inspect", container_id])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if isinstance(exc, WorkspaceUnavailable):
                raise
            raise WorkspaceUnavailable("owned container metadata unavailable") from exc
        if not isinstance(records, list) or len(records) != 1 or not isinstance(records[0], dict):
            raise WorkspaceUnavailable("owned container metadata unavailable")
        record = records[0]
        name = f"slavikai-workspace-{process_id}"
        for path, expected in {
            ("Id",): container_id,
            ("Name",): name,
            ("Config", "Labels", "slavikai.workspace.operation"): name,
            ("Config", "Labels", "slavikai.process.id"): process_id,
        }.items():
            if _required_field(record, *path) != expected:
                raise WorkspaceUnavailable("container ownership mismatch")
        return record

    def process_container_exists(self, container_id: str) -> bool:
        if len(container_id) != 64 or any(
            character not in "0123456789abcdef" for character in container_id
        ):
            raise WorkspaceUnavailable("invalid workspace process container id")
        try:
            result = self.control(["container", "exists", container_id])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise WorkspaceUnavailable("container existence unavailable") from exc
        # Podman documents 0 = exists and 1 = does not exist; any other code
        # (for example 125) is an engine error and proves nothing.
        if result.returncode == 0:
            return True
        if result.returncode == 1:
            return False
        raise WorkspaceUnavailable("container existence unavailable")

    def start_process_container(self, container_id: str, process_id: str) -> None:
        record = self.inspect_workspace_process_container(container_id, process_id)
        for path, expected in {
            ("State", "Status"): "created",
            ("State", "Running"): False,
            ("State", "Pid"): 0,
        }.items():
            actual = _required_field(record, *path)
            if type(actual) is not type(expected) or actual != expected:
                raise WorkspaceUnavailable("workspace process container is not startable")
        try:
            result = self.control(["start", container_id])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise WorkspaceUnavailable("workspace process start unavailable") from exc
        if result.returncode != 0:
            raise WorkspaceUnavailable("workspace process start failed")

    def running_process_identity(self, container_id: str, process_id: str) -> EngineProcessIdentity:
        """Live identity долгоживущего процесса с повторной ownership-проверкой."""
        record = self.inspect_workspace_process_container(container_id, process_id)
        status = _required_field(record, "State", "Status")
        running = _required_field(record, "State", "Running")
        pid = _required_field(record, "State", "Pid")
        if status != "running" or running is not True or type(pid) is not int or pid <= 0:
            raise WorkspaceUnavailable("container process is not running")
        start_ticks, cgroup_path = _proc_process_identity(self.uid, pid, container_id)
        try:
            current = self.inspect_workspace_process_container(container_id, process_id)
            current_status = _required_field(current, "State", "Status")
            current_running = _required_field(current, "State", "Running")
            current_pid = _required_field(current, "State", "Pid")
        except (OSError, ValueError, UnicodeError) as exc:
            if isinstance(exc, WorkspaceUnavailable):
                raise
            raise WorkspaceUnavailable("container process identity unavailable") from exc
        if (
            current_status != "running"
            or current_running is not True
            or type(current_pid) is not int
            or current_pid != pid
        ):
            raise WorkspaceUnavailable("container process identity changed")
        return EngineProcessIdentity(
            container_id,
            f"slavikai-workspace-{process_id}",
            self.revision,
            host_pid=pid,
            start_ticks=start_ticks,
            cgroup_path=cgroup_path,
        )

    def stop_process_container(self, container_id: str, process_id: str) -> bool:
        """STOP своего долгоживущего контейнера с подтверждением stopped/exited."""
        try:
            record = self.inspect_workspace_process_container(container_id, process_id)
            status = _required_field(record, "State", "Status")
            running = _required_field(record, "State", "Running")
            pid = _required_field(record, "State", "Pid")
            if status in ("exited", "stopped"):
                return running is False and type(pid) is int and pid == 0
            if status != "running" or running is not True or type(pid) is not int or pid <= 0:
                return False
            result = self.control(["stop", "--time", "1", container_id])
            if result.returncode != 0:
                return False
            current = self.inspect_workspace_process_container(container_id, process_id)
            current_status = _required_field(current, "State", "Status")
            current_running = _required_field(current, "State", "Running")
            current_pid = _required_field(current, "State", "Pid")
            if current_status not in ("exited", "stopped"):
                return False
            return current_running is False and type(current_pid) is int and current_pid == 0
        except (OSError, ValueError, UnicodeError, subprocess.SubprocessError):
            return False

    def remove_process_container(self, container_id: str, process_id: str) -> bool:
        """Удалить только свой контейнер и подтвердить его отсутствие."""
        try:
            self.inspect_workspace_process_container(container_id, process_id)
            result = self.control(["rm", "--force", "--time=1", "--ignore", container_id])
            if result.returncode != 0 or result.stderr:
                return False
            return not self.process_container_exists(container_id)
        except (
            OSError,
            ValueError,
            UnicodeError,
            subprocess.SubprocessError,
            WorkspaceUnavailable,
        ):
            return False

    def list_workspace_process_containers(self) -> tuple[tuple[str, str | None], ...]:
        """Перечислить контейнеры с label ``slavikai.process.id``.

        Возвращает ``(container_id, process_id)``; ``process_id`` равен
        ``None``, если имя контейнера не соответствует префиксу
        ``slavikai-workspace-<32 hex>``. Ownership всё равно проверяется
        отдельным inspect перед любым действием.
        """
        try:
            result = self.control(
                ["ps", "--all", "--filter", "label=slavikai.process.id", "--format", "json"]
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise WorkspaceUnavailable("workspace process listing unavailable") from exc
        if result.returncode != 0:
            raise WorkspaceUnavailable("workspace process listing unavailable")
        try:
            records = json.loads(result.stdout.decode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            raise WorkspaceUnavailable("workspace process listing invalid") from exc
        if not isinstance(records, list):
            raise WorkspaceUnavailable("workspace process listing invalid")
        found: list[tuple[str, str | None]] = []
        for item in records:
            if not isinstance(item, dict):
                raise WorkspaceUnavailable("workspace process listing invalid")
            container_id = item.get("Id")
            if (
                not isinstance(container_id, str)
                or len(container_id) != 64
                or any(character not in "0123456789abcdef" for character in container_id)
            ):
                raise WorkspaceUnavailable("workspace process listing invalid")
            names = item.get("Names")
            if names is None:
                names = item.get("Name")
            if isinstance(names, str):
                names = [names]
            process_id: str | None = None
            if isinstance(names, list) and names and isinstance(names[0], str):
                name = names[0].lstrip("/")
                prefix = "slavikai-workspace-"
                candidate = name[len(prefix) :] if name.startswith(prefix) else ""
                if len(candidate) == 32 and all(
                    character in "0123456789abcdef" for character in candidate
                ):
                    process_id = candidate
            found.append((container_id, process_id))
        return tuple(found)
