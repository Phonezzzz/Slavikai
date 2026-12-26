from __future__ import annotations

import asyncio
import importlib
import importlib.util
import math
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from memory.vector_index import VectorIndex
from shared.models import JSONValue

EmbeddingDownloadState = Literal[
    "missing",
    "package_missing",
    "downloading",
    "ready",
    "error",
]
EmbeddingDownloadPhase = Literal[
    "idle",
    "installing_package",
    "downloading_model",
    "verifying",
    "ready",
    "error",
]

_PACKAGE_ERROR = "Local embeddings dependencies are not installed."
_INSTALL_TIMEOUT_SECONDS = 1800


class EmbeddingSetupError(RuntimeError):
    """Typed setup failure; ``code`` is stable for the UI, message is detail."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class EmbeddingDownloadSnapshot:
    model: str
    state: EmbeddingDownloadState
    error: str | None = None
    phase: EmbeddingDownloadPhase = "idle"
    error_code: str | None = None

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "model": self.model,
            "state": self.state,
            "error": self.error,
            "phase": self.phase,
            "error_code": self.error_code,
        }


def _package_available() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def _repository_id(model: str) -> str:
    normalized = model.strip()
    if "/" in normalized:
        return normalized
    return f"sentence-transformers/{normalized}"


def _model_cached(model: str) -> bool:
    if importlib.util.find_spec("huggingface_hub") is None:
        return False
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    try:
        snapshot_download(repo_id=_repository_id(model), local_files_only=True)
    except Exception:  # noqa: BLE001
        return False
    return True


def _verify_model(model: object) -> None:
    """Encode one probe and require a finite non-empty vector.

    A model directory that merely exists (partial download, corrupt
    weights) must not be reported ready: semantic search would fail on
    first use instead of at setup time.
    """
    encode = getattr(model, "encode", None)
    if not callable(encode):
        raise EmbeddingSetupError(
            "embeddings_model_verify_failed", "Local embeddings model cannot encode."
        )
    try:
        vector = encode(["slavik embedding setup check"])
        values = [float(value) for value in vector[0]]
    except Exception as exc:  # noqa: BLE001
        raise EmbeddingSetupError(
            "embeddings_model_verify_failed",
            "Local embeddings model returned an unreadable vector.",
        ) from exc
    if not values or not all(math.isfinite(value) for value in values):
        raise EmbeddingSetupError(
            "embeddings_model_verify_failed",
            "Local embeddings model returned an empty or non-finite vector.",
        )


def _verified(model: str, loaded: object) -> None:
    try:
        _verify_model(loaded)
    except Exception:
        # A broken model must not stay cached as runtime-ready.
        VectorIndex._model_cache.pop(model, None)
        raise


def _download_model(model: str) -> None:
    _verified(model, VectorIndex.load_local_model(model, allow_download=True))


def _load_cached_model(model: str) -> None:
    _verified(model, VectorIndex.load_local_model(model))


def _package_importable() -> bool:
    """True only if sentence_transformers actually imports.

    find_spec succeeds for a half-installed package whose __init__
    raises; treating that as installed would make the one-click
    repair path unreachable after an interrupted pip run.
    """
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", "import sentence_transformers"],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
            env={key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ},
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def _install_package() -> None:
    """Install the pinned embeddings dependencies into this interpreter.

    Fixed argument vector, no shell, only the lock files shipped with
    this build: the owner pressing Download must not become a way to
    install arbitrary packages. ``sys.executable`` is the running
    server venv, so no restart is needed afterwards.
    """
    root = Path(__file__).resolve().parent.parent
    requirements = root / "requirements-embeddings.txt"
    constraints = root / "constraints.txt"
    for path in (requirements, constraints):
        if path.is_symlink() or not path.is_file():
            raise EmbeddingSetupError(
                "embeddings_package_install_failed",
                f"Pinned embeddings requirements are unavailable: {path.name}",
            )
    # Minimal env: server secrets and PIP_* overrides must not reach
    # pip or any package build backend. --isolated additionally makes
    # pip ignore PIP_* env vars and user config files, so the pinned
    # requirements cannot be redirected to another index.
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "HOME",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "REQUESTS_CA_BUNDLE",
            "http_proxy",
            "https_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "NO_PROXY",
            "no_proxy",
        )
        if key in os.environ
    }
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_INPUT"] = "1"
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "--isolated",
                "install",
                "--no-input",
                "--disable-pip-version-check",
                "--only-binary=:all:",
                "--force-reinstall",
                "--index-url",
                "https://pypi.org/simple",
                "-r",
                str(requirements),
                "-c",
                str(constraints),
            ],
            capture_output=True,
            text=True,
            timeout=_INSTALL_TIMEOUT_SECONDS,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise EmbeddingSetupError(
            "embeddings_package_install_timeout",
            "Installing local embeddings dependencies timed out.",
        ) from exc
    except OSError as exc:
        raise EmbeddingSetupError(
            "embeddings_package_install_failed",
            f"Could not start pip: {exc}",
        ) from exc
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "").strip()[-2000:]
        raise EmbeddingSetupError(
            "embeddings_package_install_failed",
            f"pip install failed ({completed.returncode}): {tail}",
        )
    importlib.invalidate_caches()
    if not _package_available() or not _package_importable():
        raise EmbeddingSetupError(
            "embeddings_package_install_failed",
            "sentence-transformers is still unavailable after install.",
        )


def _error_snapshot(model: str, exc: BaseException) -> EmbeddingDownloadSnapshot:
    code = exc.code if isinstance(exc, EmbeddingSetupError) else "embeddings_setup_failed"
    return EmbeddingDownloadSnapshot(
        model=model, state="error", error=str(exc), phase="error", error_code=code
    )


class EmbeddingDownloadManager:
    def __init__(
        self,
        *,
        package_available: Callable[[], bool] = _package_available,
        model_cached: Callable[[str], bool] = _model_cached,
        download_model: Callable[[str], None] = _download_model,
        load_cached_model: Callable[[str], None] = _load_cached_model,
        install_package: Callable[[], None] = _install_package,
        package_importable: Callable[[], bool] = _package_importable,
    ) -> None:
        self._package_available = package_available
        self._model_cached = model_cached
        self._download_model = download_model
        self._load_cached_model = load_cached_model
        self._install_package = install_package
        self._package_importable = package_importable
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._snapshot: EmbeddingDownloadSnapshot | None = None

    async def status(self, model: str) -> EmbeddingDownloadSnapshot:
        normalized = model.strip()
        if not normalized:
            return EmbeddingDownloadSnapshot(
                model=model,
                state="error",
                error="Model is empty.",
                phase="error",
                error_code="embeddings_model_empty",
            )
        async with self._lock:
            current = self._snapshot
            if current is not None and current.model == normalized:
                if current.state in {"downloading", "error"}:
                    return current
            if not self._package_available():
                snapshot = EmbeddingDownloadSnapshot(
                    model=normalized,
                    state="package_missing",
                    error=_PACKAGE_ERROR,
                    error_code="embeddings_package_missing",
                )
            elif (
                current is not None
                and current.model == normalized
                and current.state in {"ready", "error"}
            ):
                return current
            elif self._model_cached(normalized):
                snapshot = EmbeddingDownloadSnapshot(model=normalized, state="ready", phase="ready")
            else:
                snapshot = EmbeddingDownloadSnapshot(model=normalized, state="missing")
            self._snapshot = snapshot
            return snapshot

    async def start(self, model: str) -> tuple[EmbeddingDownloadSnapshot, bool]:
        normalized = model.strip()
        if not normalized:
            return (
                EmbeddingDownloadSnapshot(
                    model=model,
                    state="error",
                    error="Model is empty.",
                    phase="error",
                    error_code="embeddings_model_empty",
                ),
                False,
            )
        async with self._lock:
            if self._task is not None and not self._task.done():
                current = self._snapshot or EmbeddingDownloadSnapshot(
                    model=normalized,
                    state="downloading",
                    phase="downloading_model",
                )
                return current, False
            needs_package = not self._package_available() or not await asyncio.to_thread(
                self._package_importable
            )
            if not needs_package and self._model_cached(normalized):
                try:
                    await asyncio.to_thread(self._load_cached_model, normalized)
                except Exception as exc:  # noqa: BLE001
                    snapshot = _error_snapshot(normalized, exc)
                else:
                    snapshot = EmbeddingDownloadSnapshot(
                        model=normalized, state="ready", phase="ready"
                    )
                self._snapshot = snapshot
                return snapshot, False
            snapshot = EmbeddingDownloadSnapshot(
                model=normalized,
                state="downloading",
                phase="installing_package" if needs_package else "downloading_model",
            )
            self._snapshot = snapshot
            self._task = asyncio.create_task(
                self._run_setup(normalized, needs_package=needs_package)
            )
            return snapshot, True

    async def _set_phase(self, model: str, phase: EmbeddingDownloadPhase) -> None:
        async with self._lock:
            self._snapshot = EmbeddingDownloadSnapshot(
                model=model, state="downloading", phase=phase
            )

    async def _run_setup(self, model: str, *, needs_package: bool) -> None:
        try:
            if needs_package:
                await asyncio.to_thread(self._install_package)
                await self._set_phase(model, "downloading_model")
            if self._model_cached(model):
                await asyncio.to_thread(self._load_cached_model, model)
            else:
                await asyncio.to_thread(self._download_model, model)
        except Exception as exc:  # noqa: BLE001
            snapshot = _error_snapshot(model, exc)
        else:
            snapshot = EmbeddingDownloadSnapshot(model=model, state="ready", phase="ready")
        async with self._lock:
            self._snapshot = snapshot

    async def shutdown(self) -> None:
        async with self._lock:
            task = self._task
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
