from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Final

from config.ui_embeddings_settings import UIEmbeddingsSettings
from memory.vector_index import VectorIndex
from server.http.common.key_delegation import KeyAccessContext
from shared.bounded_scan import ScanLimits, ScanStats, iter_bounded_candidates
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

# Bounded index scan (slice 97). The per-file cap alone left the
# scan itself unbounded: a workspace with 20000 small files was
# indexed and upserted whole (probe on b9a8759f), each upsert an
# embeddings call, and the walk examined however many entries the
# tree held. The caps below bound indexed files, their total
# bytes and examined directory entries; hitting one stops the
# scan and reports ``truncated`` instead of silently presenting
# a partial index as complete. They sit far above a legitimate
# project tree (the ignored dirs already prune venv/node_modules).
MAX_INDEXED_FILES: Final[int] = 10_000
MAX_INDEX_TOTAL_BYTES: Final[int] = 64_000_000
MAX_INDEX_EXAMINED_ENTRIES: Final[int] = 100_000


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
            "truncated": False,
            "cap_reached": False,
            "errors": 0,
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
    root_resolved = Path(os.path.realpath(root))
    result: dict[str, JSONValue] = {
        "ok": True,
        "message": None,
        "root_path": str(root),
        "indexed_code": 0,
        "indexed_docs": 0,
        "skipped": 0,
        "truncated": False,
        "cap_reached": False,
        "errors": 0,
    }
    if is_private_runtime_path(root) or is_private_runtime_path(root_resolved):
        result.update(ok=False, message="Workspace root is a private runtime path", truncated=True)
        return result
    if not root.is_dir():
        result.update(
            ok=False,
            message="Workspace root cannot be opened for indexing",
            truncated=True,
            errors=1,
        )
        return result
    stats = ScanStats()
    limits = ScanLimits(
        max_indexed_files=MAX_INDEXED_FILES,
        max_total_bytes=MAX_INDEX_TOTAL_BYTES,
        max_examined_entries=MAX_INDEX_EXAMINED_ENTRIES,
        max_file_bytes=max_file_bytes,
    )

    def should_descend(parent_parts: tuple[str, ...], name: str) -> bool:
        lexical = root_resolved.joinpath(*parent_parts, name)
        return name not in ignored_dirs and not is_private_runtime_path(lexical)

    def should_index(name: str) -> bool:
        return not name.endswith(".sqlite") and Path(name).suffix.lower() in allowed_extensions

    for candidate in iter_bounded_candidates(
        root=root,
        limits=limits,
        stats=stats,
        should_descend=should_descend,
        should_index=should_index,
        path_allowed=lambda p: not is_private_runtime_path(p),
    ):
        namespace = (
            "code" if candidate.suffix in {".py", ".ts", ".tsx", ".js", ".jsx", ".sh"} else "docs"
        )
        display_path = root.joinpath(*candidate.parts)
        vector_index.upsert_text(
            str(display_path),
            candidate.data.decode("utf-8", errors="ignore"),
            namespace=namespace,
        )
        stats.indexed += 1
        if namespace == "code":
            indexed_code += 1
        else:
            indexed_docs += 1
    if stats.errors and stats.indexed == 0 and stats.examined == 0:
        result.update(
            ok=False,
            message="Workspace root cannot be opened for indexing",
        )
    result.update(
        indexed_code=indexed_code,
        indexed_docs=indexed_docs,
        skipped=stats.skipped,
        truncated=stats.truncated,
        cap_reached=stats.cap_reached,
        errors=stats.errors,
    )
    return result


def workspace_git_diff(root: Path) -> tuple[str, str | None]:
    return "", SANDBOX_EXECUTION_MESSAGE
