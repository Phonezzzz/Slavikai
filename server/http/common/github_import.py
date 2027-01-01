from __future__ import annotations

import logging
import os
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Final
from urllib.parse import urlparse

from core.approval_policy import ApprovalCategory, ApprovalPrompt, ApprovalRequest
from shared.models import ToolRequest
from shared.sandbox_execution import SANDBOX_EXECUTION_MESSAGE
from tools.project_tool import handle_project_request

GITHUB_ROOT: Final[Path] = Path("sandbox/project/github").resolve()
SANDBOX_PROJECT_ROOT: Final[Path] = Path("sandbox/project").resolve()

logger = logging.getLogger("SlavikAI.HttpAPI")


def parse_github_import_args(args_raw: str) -> tuple[str, str | None]:
    try:
        parts = shlex.split(args_raw)
    except ValueError as exc:
        raise ValueError(f"Некорректные аргументы github_import: {exc}") from exc
    if not parts:
        raise ValueError("Укажи ссылку на GitHub репозиторий.")
    repo_url = parts[0].strip()
    if not repo_url:
        raise ValueError("Укажи ссылку на GitHub репозиторий.")
    branch = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
    return repo_url, branch


# GitHub caps repository names at 100 characters and usernames far
# below that; the same cap for both segments keeps every derived
# directory name (including the -N collision suffix) well inside
# filesystem limits, so an over-long segment is a typed refusal
# instead of an unhandled ENAMETOOLONG after directories were made.
_MAX_SEGMENT_CHARS: Final[int] = 100


def _validate_github_segment(value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError("Некорректный сегмент пути GitHub.")
    if len(normalized) > _MAX_SEGMENT_CHARS:
        raise ValueError("Сегмент пути GitHub слишком длинный.")
    # A dot segment is a path operator, not a name: owner ".." used
    # to resolve the clone target into the workspace root itself,
    # outside github/, and repo "..git" reaches the same shape after
    # the .git suffix is stripped.
    if normalized in {".", ".."}:
        raise ValueError("Некорректный сегмент пути GitHub.")
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
    if any(char not in allowed for char in normalized):
        raise ValueError("Допустимы только owner/repo с символами [a-zA-Z0-9-_.].")
    return normalized


def _require_real_directory(path: Path) -> None:
    """Refuse a planted symlink or file where a directory is needed.

    Checked before any mkdir: a symlinked github/ or github/<owner>
    would otherwise let the mkdir below create directories outside
    the principal workspace root, and the containment check after
    the fact could only refuse with the side effect already done.
    """
    if os.path.lexists(path) and (path.is_symlink() or not path.is_dir()):
        raise ValueError("Каталог назначения GitHub import недоступен.")


def resolve_github_target(repo_url: str, *, workspace_root: Path | None = None) -> tuple[Path, str]:
    parsed = urlparse(repo_url)
    if parsed.scheme not in {"https", "http"}:
        raise ValueError("Поддерживаются только http(s) GitHub URL.")
    if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        raise ValueError("Поддерживаются только github.com репозитории.")
    path_parts = [part for part in parsed.path.split("/") if part.strip()]
    if len(path_parts) < 2:
        raise ValueError("URL должен содержать owner/repo.")
    owner = _validate_github_segment(path_parts[0])
    repo_name_raw = path_parts[1].removesuffix(".git")
    repo_name = _validate_github_segment(repo_name_raw)
    # Clone into the caller's own workspace root (owner: legacy
    # sandbox/project; member: its sandbox-principals root), never
    # the shared legacy tree.
    root = (workspace_root or SANDBOX_PROJECT_ROOT).resolve()
    github_root = root / "github"
    target_root = github_root / owner
    # Validation of everything the caller controls finishes before
    # the first mkdir, so a refusal creates nothing inside or
    # outside the principal root.
    _require_real_directory(github_root)
    _require_real_directory(target_root)
    github_root.mkdir(parents=True, exist_ok=True)
    target_root.mkdir(parents=True, exist_ok=True)
    candidate = target_root / repo_name
    suffix = 1
    # lexists, not exists: a dangling symlink at the target is a
    # taken name, never a clone destination to write through.
    while os.path.lexists(candidate):
        candidate = target_root / f"{repo_name}-{suffix}"
        suffix += 1
    relative_target = candidate.resolve().relative_to(root)
    return candidate, str(relative_target)


def build_github_import_approval_request(
    *,
    session_id: str,
    repo_url: str,
    branch: str | None,
    required_categories: list[ApprovalCategory],
) -> ApprovalRequest:
    branch_text = f", branch={branch}" if branch else ""
    return ApprovalRequest(
        category=required_categories[0],
        required_categories=required_categories,
        prompt=ApprovalPrompt(
            what=f"GitHub import: {repo_url}{branch_text}",
            why="Нужно скачать внешний репозиторий и проиндексировать код.",
            risk="Сетевой доступ и выполнение git clone.",
            changes=[
                "Создание каталога в sandbox/project/github/*",
                "Скачивание внешнего репозитория",
                "Индексация файлов в memory/vectors.db",
            ],
        ),
        tool="project",
        details={
            "command": "github_import",
            "repo_url": repo_url,
            "branch": branch,
        },
        session_id=session_id,
    )


async def clone_github_repository(
    *,
    repo_url: str,
    branch: str | None,
    target_path: Path,
) -> tuple[bool, str]:
    return False, SANDBOX_EXECUTION_MESSAGE


def index_imported_project(
    relative_path: str,
    *,
    workspace_root: Path | None = None,
    vectors_db_path: Path | None = None,
    embeddings_api_key_provider: Callable[[], str | None] | None = None,
) -> tuple[bool, str, str | None]:
    """Index an imported project; the third value is the typed error
    code (e.g. ``provider_key_delegation_required``) when indexing
    failed with one, so callers can surface it structurally instead
    of burying a delegation refusal in warning text."""
    try:
        tool_result = handle_project_request(
            ToolRequest(
                name="project",
                args={"cmd": "index", "args": [relative_path]},
            ),
            workspace_root=workspace_root,
            vectors_db_path=vectors_db_path,
            # ADR-0007: indexing spends the embeddings key under the
            # caller's principal, never a tool-local owner resolve.
            embeddings_api_key_provider=embeddings_api_key_provider,
        )
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", None)
        return False, f"project index exception: {exc}", code if isinstance(code, str) else None
    if not tool_result.ok:
        message = tool_result.error or "project index failed"
        meta = tool_result.meta if isinstance(tool_result.meta, dict) else {}
        code = meta.get("code")
        return False, message, code if isinstance(code, str) and code else None
    data = tool_result.data if isinstance(tool_result.data, dict) else {}
    indexed_code = data.get("indexed_code")
    indexed_docs = data.get("indexed_docs")
    if data.get("truncated"):
        # Partial index must not read as a complete import index.
        return (
            False,
            f"index incomplete: Code={indexed_code}, Docs={indexed_docs}, "
            f"errors={data.get('errors')}, skipped={data.get('skipped_total')}",
            None,
        )
    return True, f"Code={indexed_code}, Docs={indexed_docs}", None
