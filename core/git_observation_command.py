"""Fixed Git observation program for the qualified, disposable command image.

No user input becomes an executable or argument. All repository-controlled
bytes are in the bounded staged workspace; no results are published to it.
"""

# Python isolated mode prevents a workspace module named subprocess/json/etc.
# from shadowing the standard library. Git receives a new, explicit env.
_GIT_SCRIPT_START = r"""
import base64
import json
import pathlib
import re
import subprocess

root = pathlib.Path("/workspace")
gitdir = root / ".git"
env = {
    "PATH": "/usr/bin:/bin",
    "HOME": "/tmp/home",
    "LANG": "C.UTF-8",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_LITERAL_PATHSPECS": "1",
}

def run(args):
    p = subprocess.run(
        ["/usr/bin/git", "--no-pager", *args],
        cwd=root, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5,
    )
    if p.returncode != 0 or p.stderr:
        raise ValueError("git observation command failed")
    return p.stdout

def encode(raw):
    return base64.b64encode(raw).decode("ascii")

try:
    if not gitdir.is_dir() or any(
        p.exists() for p in (
            gitdir / "commondir", gitdir / "gitdir", gitdir / "config.worktree",
            gitdir / "objects" / "info" / "alternates",
            gitdir / "objects" / "info" / "http-alternates", root / ".gitmodules",
        )
    ):
        raise ValueError("standalone Git repository required")
    # Read config as data with includes disabled, before any worktree
    # command. Reject unfamiliar features rather than execute helpers or
    # silently disable filters and report an incorrect clean worktree.
    cfg = run(["config", "--file", str(gitdir / "config"), "--no-includes", "--null", "--list"])
    for item in cfg.split(b"\0"):
        if not item:
            continue
        key, sep, value = item.partition(b"\n")
        if not sep:
            raise ValueError("unsupported Git repository configuration")
        lower = key.lower()
        allowed = (
            lower in {
                b"core.repositoryformatversion", b"core.filemode", b"core.bare",
                b"core.logallrefupdates", b"core.ignorecase", b"core.autocrlf",
                b"core.eol", b"core.safecrlf", b"core.precomposeunicode",
                b"user.name", b"user.email",
            }
            or re.fullmatch(rb"remote\..+\.(url|fetch|pushurl)", lower)
            or re.fullmatch(rb"branch\..+\.(remote|merge)", lower)
        )
        if not allowed or (
            lower == b"core.repositoryformatversion" and value != b"0"
        ) or (lower == b"core.bare" and value.lower() not in (b"false", b"no", b"0")):
            raise ValueError("unsupported Git repository configuration")
    prefix = [
        "--git-dir=/workspace/.git", "--work-tree=/workspace",
        "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
        "-c", "gc.auto=0", "-c", "maintenance.auto=false",
    ]
"""

GIT_OBSERVATION_SCRIPT = (
    _GIT_SCRIPT_START
    + r"""
    status = run(prefix + [
        "status", "--porcelain=v2", "-z", "--branch", "--no-renames",
        "--untracked-files=all", "--ignore-submodules=none",
    ])
    diffargs = [
        "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames",
        "--ignore-submodules=none",
    ]
    staged = run(prefix + diffargs + ["--cached", "--"])
    unstaged = run(prefix + diffargs + ["--"])
    print(json.dumps({
        "status": encode(status), "staged_diff": encode(staged),
        "unstaged_diff": encode(unstaged),
    }, separators=(",", ":")))
except (OSError, ValueError, subprocess.SubprocessError):
    # Do not expose Git config, raw paths or diagnostics to the client.
    print("Git observation unavailable", file=__import__("sys").stderr)
    raise SystemExit(1)
"""
)

GIT_OBSERVATION_COMMAND: tuple[str, ...] = ("python", "-I", "-B", "-c", GIT_OBSERVATION_SCRIPT)


# Mutation uses the same fixed safety/config checks; argv[1] is canonical
# validated JSON data only, consumed by the fixed program (never shell).
GIT_MUTATION_SCRIPT = (
    _GIT_SCRIPT_START
    + r"""
    import sys
    operation = json.loads(sys.argv[1])
    paths = operation.get("paths") or ["."]
    name = operation["operation"]
    if name == "stage":
        cmd = ["add", "--all", "--", *paths]
    elif name == "unstage":
        cmd = ["restore", "--staged", "--", *paths]
    elif name == "commit":
        cmd = [
            "commit", "--no-gpg-sign", "--no-verify", "--cleanup=verbatim",
            "-m", operation["message"],
        ]
    else:
        raise ValueError("unsupported operation")
    run(prefix + cmd)
    print("ok")
except (OSError, ValueError, subprocess.SubprocessError):
    print("Git mutation unavailable", file=__import__("sys").stderr)
    raise SystemExit(1)
"""
)
GIT_MUTATION_PREFIX = ("python", "-I", "-B", "-c", GIT_MUTATION_SCRIPT)


def git_mutation_command(
    operation: str,
    *,
    paths: list[str] | None = None,
    all_files: bool = False,
    message: str | None = None,
) -> tuple[str, ...]:
    import json
    from pathlib import PurePosixPath

    if operation in ("stage", "unstage"):
        if type(all_files) is not bool or all_files == bool(paths) or message is not None:
            raise ValueError("exact Git paths or all=true required")
        if paths is not None and (
            not isinstance(paths, list)
            or not 1 <= len(paths) <= 128
            or any(
                not isinstance(path, str)
                or not path.strip()
                or len(path) > 1024
                or "\x00" in path
                or chr(92) in path
                or PurePosixPath(path).is_absolute()
                or ".." in PurePosixPath(path).parts
                or ".git" in PurePosixPath(path).parts
                or not PurePosixPath(path).parts
                for path in paths
            )
            or sum(len(path.encode("utf-8")) for path in paths) > 16000
        ):
            raise ValueError("invalid Git path")
    elif operation == "commit":
        if paths is not None or all_files or not isinstance(message, str) or not message.strip():
            raise ValueError("commit message required")
        if "\x00" in message or len(message.encode("utf-8")) > 4096:
            raise ValueError("invalid commit message")
    else:
        raise ValueError("unsupported Git mutation")
    payload = json.dumps(
        {"operation": operation, "paths": paths, "all_files": all_files, "message": message},
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return (*GIT_MUTATION_PREFIX, payload)


def is_git_mutation_command(argv: tuple[str, ...]) -> bool:
    import json

    if argv[:-1] != GIT_MUTATION_PREFIX:
        return False
    try:
        payload = json.loads(argv[-1])
        return argv == git_mutation_command(**payload)
    except (ValueError, TypeError, KeyError):
        return False
