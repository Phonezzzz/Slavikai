from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Final

from config.ui_embeddings_settings import UIEmbeddingsSettings
from memory.vector_index import VectorIndex
from server.http.common.key_delegation import KeyAccessContext
from shared.models import JSONValue
from shared.sandbox import is_private_runtime_path
from shared.sandbox_execution import SANDBOX_EXECUTION_MESSAGE

DEFAULT_IGNORED_DIRS: Final[set[str]] = {
    "venv",
    "__pycache__",
    ".git",
    "node_modules",
    "dist",
    "build",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".cache",
}
DEFAULT_ALLOWED_EXTENSIONS: Final[set[str]] = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".json",
    ".md",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".html",
    ".css",
    ".sql",
    ".sh",
}
DEFAULT_MAX_FILE_BYTES: Final[int] = 1_000_000


def env_flag_enabled(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def is_index_enabled(*, index_enabled_env: str) -> bool:
    return env_flag_enabled(index_enabled_env, default=True)


def index_workspace_root(
    *,
    root: Path,
    vectors_db_path: Path,
    load_embeddings_settings: Callable[[], UIEmbeddingsSettings],
    resolve_provider_api_key: Callable[..., str | None],
    access: KeyAccessContext,
    index_enabled_env: str,
    ignored_dirs: set[str],
    allowed_extensions: set[str],
    max_file_bytes: int,
) -> dict[str, JSONValue]:
    if not is_index_enabled(index_enabled_env=index_enabled_env):
        return {
            "ok": False,
            "message": "INDEX disabled",
            "root_path": str(root),
            "indexed_code": 0,
            "indexed_docs": 0,
            "skipped": 0,
        }

    embeddings = load_embeddings_settings()
    # The owner OpenAI key is resolved only for the openai embeddings
    # route and only under this principal's access (ADR-0007); a local
    # route never materializes it.
    # Gate upfront (explicit 403 before any indexing work), then hand
    # the index a bounded handle so expiry/revocation mid-index stops
    # the next embeddings request instead of spending a captured key.
    if embeddings.provider == "openai":
        resolve_provider_api_key("openai", access=access, purpose="embeddings")
    openai_api_key = (
        (lambda: resolve_provider_api_key("openai", access=access, purpose="embeddings"))
        if embeddings.provider == "openai"
        else None
    )
    vector_index = VectorIndex(
        str(vectors_db_path),
        provider=embeddings.provider,
        local_model=embeddings.local_model,
        openai_model=embeddings.openai_model,
        openai_api_key=openai_api_key,
    )
    try:
        return _index_workspace_root_with_index(
            root=root,
            vector_index=vector_index,
            index_enabled_env=index_enabled_env,
            ignored_dirs=ignored_dirs,
            allowed_extensions=allowed_extensions,
            max_file_bytes=max_file_bytes,
        )
    finally:
        vector_index.close()


def _index_workspace_root_with_index(
    *,
    root: Path,
    vector_index: VectorIndex,
    index_enabled_env: str,
    ignored_dirs: set[str],
    allowed_extensions: set[str],
    max_file_bytes: int,
) -> dict[str, JSONValue]:
    vector_index.ensure_runtime_ready()
    indexed_code = 0
    indexed_docs = 0
    skipped = 0
    root_resolved = Path(os.path.realpath(root))
    for current_root, dirs, files in os.walk(root):
        current = Path(current_root)
        if is_private_runtime_path(current):
            dirs.clear()
            continue
        dirs[:] = [
            name
            for name in dirs
            if name not in ignored_dirs and not is_private_runtime_path(current / name)
        ]
        for filename in files:
            full_path = current / filename
            if filename.endswith(".sqlite"):
                skipped += 1
                continue
            suffix = full_path.suffix.lower()
            if suffix not in allowed_extensions:
                skipped += 1
                continue
            resolved = full_path.resolve()
            if is_private_runtime_path(resolved):
                skipped += 1
                continue
            try:
                resolved.relative_to(root_resolved)
            except ValueError:
                skipped += 1
                continue
            try:
                if full_path.stat().st_size > max_file_bytes:
                    skipped += 1
                    continue
                content = full_path.read_text(encoding="utf-8", errors="ignore")
            except Exception:  # noqa: BLE001
                skipped += 1
                continue
            namespace = "code" if suffix in {".py", ".ts", ".tsx", ".js", ".jsx", ".sh"} else "docs"
            vector_index.upsert_text(str(full_path), content, namespace=namespace)
            if namespace == "code":
                indexed_code += 1
            else:
                indexed_docs += 1
    return {
        "ok": True,
        "message": None,
        "root_path": str(root),
        "indexed_code": indexed_code,
        "indexed_docs": indexed_docs,
        "skipped": skipped,
    }


def workspace_git_diff(root: Path) -> tuple[str, str | None]:
    return "", SANDBOX_EXECUTION_MESSAGE
