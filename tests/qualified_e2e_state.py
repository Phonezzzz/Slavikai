"""Per-run runtime state for the opt-in qualified E2E tests.

The qualified profile pins ``graphRoot`` to ``<state>/storage`` and
``runRoot`` to ``<state>/runroot``. One shared directory therefore means one
shared container store: a cleanup sweep of ``slavikai-workspace-*`` names in a
parallel run stops containers that belong to another run (DOT finding on
#329).

Every run therefore gets its own state root and pulls the pinned images into
it. The engine cannot move an image between stores and keep the digest binding
the profile checks, so a per-run store means a per-run pull of the pinned
digests (seconds on a warm registry cache). The base directory only holds the
run roots; nothing inside a run root is shared with another run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path

from core.rootless_podman import (
    QUALIFIED_AMD64_DIGEST,
    QUALIFIED_COMMAND_AMD64_DIGEST,
    QUALIFIED_COMMAND_DIGEST,
    QUALIFIED_COMMAND_IMAGE,
    QUALIFIED_PYTHON_DIGEST,
    QUALIFIED_PYTHON_IMAGE,
    RootlessPodmanProfile,
)

E2E_STATE_ENV = "SLAVIK_VERIFIER_E2E_STATE"
E2E_STATE_DEFAULT = "/home/ki/.cache/slavikai-qualified-verifier-e2e"
CONTAINER_PREFIX = "slavikai-workspace-"

_PINNED_IMAGES = (
    (QUALIFIED_PYTHON_IMAGE, (QUALIFIED_PYTHON_DIGEST, QUALIFIED_AMD64_DIGEST)),
    (QUALIFIED_COMMAND_IMAGE, (QUALIFIED_COMMAND_DIGEST, QUALIFIED_COMMAND_AMD64_DIGEST)),
)


def base_root() -> Path:
    """The directory that holds per-run roots; nothing in it is shared."""
    root = Path(os.environ.get(E2E_STATE_ENV, E2E_STATE_DEFAULT))
    (root / "runs").mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def _run_argv(root: Path) -> list[str]:
    profile = RootlessPodmanProfile(root, os.geteuid(), os.getegid(), "unqualified", (), ())
    return profile.argv()


def _image_exists(root: Path, image_id: str) -> bool:
    result = subprocess.run(
        _run_argv(root) + ["image", "exists", image_id],
        check=False,
        capture_output=True,
        timeout=60,
    )
    return result.returncode == 0


def run_state_root(base: Path, *, run_id: str | None = None) -> Path:
    """A private state root for one run."""
    token = run_id or uuid.uuid4().hex
    root = base / "runs" / token
    if root.exists():
        raise FileExistsError(f"run state root already exists: {root}")
    root.mkdir(mode=0o700, parents=True)
    (root / "storage").mkdir(mode=0o700)
    for name in ("home", "config", "data", "runroot", "tmp", "hooks"):
        (root / name).mkdir(mode=0o700)
    config = root / "containers.conf"
    config.write_text('[engine]\nruntime = "runc"\n')
    # umask 002 даёт 664 — qualify требует не group/world-writable.
    os.chmod(config, 0o600)
    return root


def _pull_pinned_images(root: Path) -> None:
    """Pull the pinned digests into this run's store; no shared layers."""
    argv = _run_argv(root)
    for image_id, digests in _PINNED_IMAGES:
        if _image_exists(root, image_id):
            continue
        # Пулл строго по digest'ам: qualify требует в RepoDigests ОБА digest
        # (index + amd64 manifest), тег двигается и не годится.
        for digest in digests:
            subprocess.run(
                argv + ["pull", "--", f"docker.io/library/python@{digest}"],
                check=True,
                timeout=900,
            )


def qualify_run(base: Path | None = None, *, run_id: str | None = None) -> RootlessPodmanProfile:
    """Create and qualify a fresh per-run state root with the pinned images.

    A failed pull or a refused profile leaves no root behind: the caller only
    gets a profile together with a root it can release (DOT P2 on #330).
    """
    base = base or base_root()
    root = run_state_root(base, run_id=run_id)
    try:
        _pull_pinned_images(root)
        return RootlessPodmanProfile.qualify(root)
    except BaseException:
        release_run(root)
        raise


STAGING_LIMITS = (16 * 1024 * 1024, 1024, 2)


def qualify_run_with_pool(
    base: Path | None = None, *, run_id: str | None = None
) -> tuple[RootlessPodmanProfile, object]:
    """A qualified run root plus its staging pool, or nothing at all.

    A refused pool must not leave the run root on disk (DOT P2 on #330), so
    this owns the root until the caller has both parts.
    """
    from core.rootless_staging import RootlessStagePool, StagingLimits

    profile = qualify_run(base, run_id=run_id)
    try:
        pool = RootlessStagePool.open(profile, StagingLimits(*STAGING_LIMITS))
    except BaseException:
        release_run(profile.state_root)
        raise
    return profile, pool


def cleanup_run_containers(root: Path) -> list[str]:
    """Remove this run's containers only; the root is private to the run."""
    argv = _run_argv(root)
    names = (
        subprocess.run(
            argv + ["ps", "--all", "--format", "{{.Names}}"],
            check=True,
            capture_output=True,
            timeout=60,
        )
        .stdout.decode()
        .split()
    )
    removed = [name for name in names if name.startswith(CONTAINER_PREFIX)]
    for name in removed:
        subprocess.run(
            argv + ["rm", "--force", "--time=1", "--ignore", name],
            check=True,
            timeout=60,
        )
    return removed


def _remove_root(root: Path) -> None:
    """Delete the root, with the user namespace when modes need it."""
    try:
        shutil.rmtree(root)
        return
    except OSError:
        pass
    # Restrictive modes inside image layers need the user namespace. A partly
    # removed store cannot host the call, so try the plain engine first.
    attempts = (
        ["/usr/bin/podman", "unshare", "rm", "-rf", "--", str(root)],
        _run_argv(root) + ["unshare", "rm", "-rf", "--", str(root)],
    )
    for argv in attempts:
        if not root.exists():
            return
        subprocess.run(argv, check=False, timeout=300, capture_output=True)


def release_run(root: Path) -> None:
    """Drop this run's engine state; no other root is touched.

    A root that survives every attempt is an error: a silent success would
    hide a multi-gigabyte leak (DOT P2 on #330).
    """
    try:
        cleanup_run_containers(root)
    finally:
        _remove_root(root)
    if root.exists():
        raise RuntimeError(f"run state root was not removed: {root}")
