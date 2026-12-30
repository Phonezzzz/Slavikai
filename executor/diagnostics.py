"""One exact project-owned Python diagnostic in the disposable no-publish stage."""

from __future__ import annotations

import re
import shlex
import sys
from pathlib import Path, PurePosixPath

from core.managed_workspace import WorkspaceSnapshot
from core.rootless_podman import QualifiedProcessProfile
from executor.files import protected_project_path
from shared.workspace_binding import WorkspaceUnavailable

# Pinned image is Python 3.12; host may be newer and omit removed stdlib names.
_FORBIDDEN_MODULES = sys.stdlib_module_names | frozenset(
    {
        "aifc",
        "audioop",
        "cgi",
        "cgitb",
        "chunk",
        "crypt",
        "imghdr",
        "mailcap",
        "msilib",
        "nis",
        "nntplib",
        "ossaudiodev",
        "pipes",
        "sndhdr",
        "spwd",
        "sunau",
        "telnetlib",
        "uu",
        "xdrlib",
        "pip",
        "setuptools",
        "wheel",
        "sitecustomize",
        "usercustomize",
    }
)
_MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_SCRIPT = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.py")


def _safe_argument(arg: str) -> bool:
    # No shell, no control characters, host-path or response-file escapes.
    if (
        not arg
        or len(arg.encode("utf-8")) > 512
        or any(ord(c) < 32 or ord(c) == 127 or c in ";|&$<>\x60\\:" for c in arg)
    ):
        return False
    value = arg.partition("=")[2] if "=" in arg else arg
    path = PurePosixPath(value.removeprefix("@"))
    return (
        not path.is_absolute()
        and ".." not in path.parts
        and not value.startswith(("~", "@~"))
        and not protected_project_path(Path(value.removeprefix("@")))
    )


def diagnostic_argv(command: str) -> tuple[str, ...] | None:
    if len(command.encode("utf-8")) > 1024 or any(ord(c) < 32 for c in command):
        return None
    try:
        argv = tuple(shlex.split(command))
    except ValueError:
        return None
    if not 2 <= len(argv) <= 32 or argv[0] != "python":
        return None
    if argv[1] == "-m":
        if len(argv) < 3 or not _MODULE.fullmatch(argv[2]):
            return None
        if argv[2].split(".", 1)[0] in _FORBIDDEN_MODULES:
            return None
        args = argv[3:]
    else:
        if not _SCRIPT.fullmatch(argv[1]) or protected_project_path(Path(argv[1])):
            return None
        args = argv[2:]
    if not all(_safe_argument(arg) for arg in args):
        return None
    return argv


def qualify_project_diagnostic(
    snapshot: WorkspaceSnapshot,
    argv: tuple[str, ...],
    *,
    reserved_script: str | None = None,
) -> QualifiedProcessProfile:
    # Revalidate canonical argv independent of any upstream caller. The image
    # supplies Python only; every entrypoint must resolve to the captured
    # project, not to an importable installed package or namespace fallback.
    if diagnostic_argv(shlex.join(argv)) != argv:
        raise WorkspaceUnavailable("unqualified diagnostic argv")
    files = {f.path for f in snapshot.files if not protected_project_path(Path(f.path))}
    if argv[1] == "-m":
        parts = argv[2].split(".")
        for idx in range(1, len(parts)):
            package = "/".join(parts[:idx])
            if package + "/__init__.py" not in files or package + ".py" in files:
                raise WorkspaceUnavailable(
                    "diagnostic parent package is not unambiguous project source"
                )
        base = "/".join(parts)
        module, package_main, package_init = (
            base + ".py",
            base + "/__main__.py",
            base + "/__init__.py",
        )
        if module in files and package_init not in files and package_main not in files:
            entry = module
        elif package_main in files and package_init in files and module not in files:
            entry = package_main
        else:
            raise WorkspaceUnavailable("diagnostic module is not unambiguous project source")
    else:
        entry = argv[1]
    if entry not in files or entry == reserved_script:
        raise WorkspaceUnavailable("diagnostic entrypoint is not qualified project source")
    return QualifiedProcessProfile("connected-project-diagnostic", (argv,))
