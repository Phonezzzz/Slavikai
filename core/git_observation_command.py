"""Fixed Git observation program for the qualified, disposable command image.

No user input becomes an executable or argument. All repository-controlled
bytes are in the bounded staged workspace; no results are published to it.
"""

# Python isolated mode prevents a workspace module named subprocess/json/etc.
# from shadowing the standard library. Git receives a new, explicit env.
GIT_OBSERVATION_SCRIPT = r"""
import base64
import json
import os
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
    ]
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

GIT_OBSERVATION_COMMAND: tuple[str, ...] = ("python", "-I", "-B", "-c", GIT_OBSERVATION_SCRIPT)
