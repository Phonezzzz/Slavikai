from __future__ import annotations

import logging
import os
import shutil
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

from shared.models import JSONValue, ToolRequest, ToolResult
from shared.patch import apply_unified_patch, validate_patch_contract
from shared.sandbox import (
    crosses_nested_mount,
    is_private_runtime_path,
    read_mount_bindings,
    source_mount_root,
)
from shared.sandbox_execution import sandbox_execution_failure
from shared.tool_capture import MAX_CAPTURE_BYTES, MAX_VIEW_BYTES, ToolCaptureFault
from shared.workspace_binding import WorkspaceFileBudgetExceeded, WorkspaceUnavailable
from tools.terminal_tool import TerminalTool

if TYPE_CHECKING:
    from core.computer_backend import ComputerBackend

SANDBOX_ROOT = Path("sandbox").resolve()
WORKSPACE_ROOT = (SANDBOX_ROOT / "project").resolve()
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
_workspace_root_current: ContextVar[Path | None] = ContextVar(
    "workspace_root_current",
    default=None,
)
ALLOWED_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".css",
    ".html",
    ".sql",
    ".sh",
}
IGNORED_DIR_NAMES = {
    ".git",
    "node_modules",
    "dist",
    "build",
    "venv",
    ".venv",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".cache",
}
MAX_FILE_BYTES = 2_000_000  # 2 MB
MAX_TREE_ENTRIES = 2_500
MAX_TREE_DIRS = 800
MAX_TREE_FILES = 1_700
MAX_CHILDREN_PER_DIR = 300


def get_workspace_root() -> Path:
    return _workspace_root_current.get() or WORKSPACE_ROOT


def set_workspace_root(root: str | Path | None) -> Path:
    if root is None:
        _workspace_root_current.set(None)
        return get_workspace_root()
    candidate = _resolve_workspace_root(root)
    _workspace_root_current.set(candidate)
    return candidate


@contextmanager
def workspace_root_context(root: str | Path | None) -> Iterator[Path]:
    candidate: Path | None
    if root is None:
        candidate = None
    else:
        candidate = _resolve_workspace_root(root)
    token = _workspace_root_current.set(candidate)
    try:
        yield get_workspace_root()
    finally:
        _workspace_root_current.reset(token)


def _resolve_workspace_root(root: str | Path) -> Path:
    raw = Path(root).expanduser()
    candidate = raw.resolve()
    if is_private_runtime_path(candidate):
        raise ValueError("Путь относится к закрытому состоянию SlavikAI.")
    if not candidate.exists() or not candidate.is_dir():
        raise ValueError(f"Рабочая директория не найдена: {candidate}")
    return candidate


def _ensure_in_workspace(raw_path: str) -> Path:
    workspace_root = get_workspace_root()
    candidate = (workspace_root / raw_path).resolve()
    if is_private_runtime_path(candidate):
        raise ValueError("Путь относится к закрытому состоянию SlavikAI.")
    try:
        candidate.relative_to(workspace_root)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Путь вне рабочей директории запрещён.") from exc
    return candidate


def _classify_workspace_entry(item: Path, *, base_root: Path) -> str | None:
    """Classify one traversal entry for list/search (S5, DOT P1 GAP-WALK fix).

    The single shared mechanism for ListFilesTool and SearchFilesTool.
    Returns "dir" / "file" when the entry is visible, None when it must be
    skipped. On every step it checks boundary — the entry resolves under
    base_root (escape rejected) — and visibility — hidden name, private
    runtime path, ignored directory name. Symlinks resolve to their target:
    a link staying inside the root is visible as its target kind, a link
    escaping the root (or a loop / unresolvable link) is invisible.
    """
    if item.name.startswith("."):
        return None
    try:
        resolved = item.resolve()
    except (OSError, RuntimeError):
        return None
    try:
        rel = resolved.relative_to(base_root)
    except ValueError:
        return None
    if is_private_runtime_path(resolved):
        return None
    for part in rel.parts:
        if part.startswith("."):
            return None
        if part in IGNORED_DIR_NAMES:
            return None
    if resolved.is_dir():
        return "dir"
    if resolved.is_file() and _is_allowed_workspace_file(resolved):
        return "file"
    return None


def _check_start_path(target: Path, *, base_root: Path) -> None:
    """Reject a list/search starting path whose components break visibility.

    The target is already resolved and contained (via _ensure_in_workspace).
    Every component below the root must be visible: no hidden names, no
    ignored directory names, no private runtime path. Raises ValueError
    otherwise.
    """
    if is_private_runtime_path(target):
        raise ValueError("Путь относится к закрытому состоянию SlavikAI.")
    try:
        rel = target.relative_to(base_root)
    except ValueError as exc:
        raise ValueError("Путь вне рабочей директории запрещён.") from exc
    for part in rel.parts:
        if part.startswith("."):
            raise ValueError("Скрытый путь недоступен для просмотра.")
        if part in IGNORED_DIR_NAMES:
            raise ValueError("Каталог недоступен для просмотра.")


def _read_file(path: Path, *, max_bytes: int | None = None) -> tuple[str, int, bool]:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise ValueError("Файл слишком большой для чтения.")
    if max_bytes is not None and (max_bytes <= 0 or max_bytes > MAX_FILE_BYTES):
        raise ValueError(f"max_bytes должен быть в диапазоне 1..{MAX_FILE_BYTES}.")
    limit = max_bytes or MAX_FILE_BYTES
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    truncated = len(raw) > limit
    prefix = raw[:limit]
    while prefix:
        try:
            content = prefix.decode("utf-8")
            break
        except UnicodeDecodeError as exc:
            if not truncated or exc.reason != "unexpected end of data" or exc.end != len(prefix):
                raise ValueError("Файл не является корректным UTF-8 текстом.") from exc
            prefix = prefix[: exc.start]
    else:
        content = ""
    return content, len(prefix), truncated


def _is_allowed_workspace_file(path: Path) -> bool:
    return path.suffix.lower() in ALLOWED_EXTENSIONS


# Patch application lives in shared.patch (E03-T04 extraction): one
# implementation for the sandbox workspace_patch tool and the Owner
# Host Bridge host.fs.patch capability. Private aliases keep the
# historical import surface of this module.
_validate_patch_contract = validate_patch_contract
_apply_unified_patch = apply_unified_patch


class ListFilesTool:
    class _WalkState:
        def __init__(self, *, max_depth_applied: int) -> None:
            self.returned_entries = 0
            self.returned_dirs = 0
            self.returned_files = 0
            self.max_depth_applied = max_depth_applied
            self.truncated_reasons: set[str] = set()

        def _mark(self, reason: str) -> None:
            self.truncated_reasons.add(reason)

        def can_append_dir(self) -> bool:
            if self.returned_entries >= MAX_TREE_ENTRIES:
                self._mark("max_entries")
                return False
            if self.returned_dirs >= MAX_TREE_DIRS:
                self._mark("max_dirs")
                return False
            return True

        def can_append_file(self) -> bool:
            if self.returned_entries >= MAX_TREE_ENTRIES:
                self._mark("max_entries")
                return False
            if self.returned_files >= MAX_TREE_FILES:
                self._mark("max_files")
                return False
            return True

        def consume_dir(self) -> None:
            self.returned_entries += 1
            self.returned_dirs += 1

        def consume_file(self) -> None:
            self.returned_entries += 1
            self.returned_files += 1

        def global_limit_reached(self) -> bool:
            return (
                self.returned_entries >= MAX_TREE_ENTRIES
                or self.returned_dirs >= MAX_TREE_DIRS
                or self.returned_files >= MAX_TREE_FILES
            )

        def meta(self) -> dict[str, JSONValue]:
            return {
                "returned_entries": self.returned_entries,
                "returned_dirs": self.returned_dirs,
                "returned_files": self.returned_files,
                "truncated": bool(self.truncated_reasons),
                "truncated_reasons": sorted(self.truncated_reasons),
                "max_depth_applied": self.max_depth_applied,
                "max_entries": MAX_TREE_ENTRIES,
                "max_dirs": MAX_TREE_DIRS,
                "max_files": MAX_TREE_FILES,
                "max_children_per_dir": MAX_CHILDREN_PER_DIR,
            }

    def handle(self, request: ToolRequest) -> ToolResult:
        root = get_workspace_root()
        raw_path = str(request.args.get("path") or "").strip()
        recursive = bool(request.args.get("recursive", False))
        max_depth_raw = request.args.get("max_depth")
        max_depth = 12
        if isinstance(max_depth_raw, int) and max_depth_raw >= 0:
            max_depth = max_depth_raw
        max_depth_applied = max_depth if recursive else 0
        state = self._WalkState(max_depth_applied=max_depth_applied)

        try:
            target = root if not raw_path else _ensure_in_workspace(raw_path)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))
        if not target.exists() or not target.is_dir():
            return ToolResult.failure(f"Директория не найдена: {target}")
        try:
            _check_start_path(target, base_root=root)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))

        tree, _ = self._walk(
            target,
            base_root=root,
            recursive=recursive,
            depth=0,
            max_depth=max_depth,
            state=state,
        )
        return ToolResult.success(
            {
                "output": "ok",
                "tree": tree,
                "path": str(target.relative_to(root)) if target != root else "",
                "tree_meta": state.meta(),
            }
        )

    def _dir_has_visible_children(self, path: Path, *, base_root: Path) -> bool:
        try:
            for item in path.iterdir():
                if _classify_workspace_entry(item, base_root=base_root) is not None:
                    return True
        except Exception:  # noqa: BLE001
            return False
        return False

    def _walk(
        self,
        path: Path,
        *,
        base_root: Path,
        recursive: bool,
        depth: int,
        max_depth: int,
        state: _WalkState,
    ) -> tuple[list[dict[str, JSONValue]], bool]:
        entries: list[dict[str, JSONValue]] = []
        children_truncated = False
        try:
            iter_items = sorted(
                path.iterdir(), key=lambda item: (item.is_file(), item.name.lower())
            )
        except Exception:  # noqa: BLE001
            return entries, children_truncated

        visible_children = 0
        for item in iter_items:
            kind = _classify_workspace_entry(item, base_root=base_root)
            if kind is None:
                continue
            is_dir = kind == "dir"
            if visible_children >= MAX_CHILDREN_PER_DIR:
                state._mark("max_children_per_dir")
                children_truncated = True
                break
            visible_children += 1
            if is_dir:
                if not state.can_append_dir():
                    children_truncated = True
                    break
                state.consume_dir()
                rel_path = str(item.relative_to(base_root))
                node: dict[str, JSONValue] = {
                    "name": item.name,
                    "type": "dir",
                    "path": rel_path,
                    "has_children": self._dir_has_visible_children(item, base_root=base_root),
                }
                if recursive and depth < max_depth:
                    children, node_children_truncated = self._walk(
                        item,
                        base_root=base_root,
                        recursive=recursive,
                        depth=depth + 1,
                        max_depth=max_depth,
                        state=state,
                    )
                    node["children"] = children
                    if node_children_truncated:
                        node["children_truncated"] = True
                entries.append(node)
                if state.global_limit_reached() and state.truncated_reasons:
                    children_truncated = True
                    break
                continue

            if not state.can_append_file():
                children_truncated = True
                break
            state.consume_file()
            entries.append(
                {
                    "name": item.name,
                    "type": "file",
                    "path": str(item.relative_to(base_root)),
                }
            )
        return entries, children_truncated


class ReadFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        if not raw_path:
            return ToolResult.failure("Не указан путь файла.")
        max_bytes_raw = request.args.get("max_bytes")
        if max_bytes_raw is not None and type(max_bytes_raw) is not int:
            return ToolResult.failure("max_bytes должен быть целым числом.")
        max_bytes = max_bytes_raw if type(max_bytes_raw) is int else None
        try:
            path = _ensure_in_workspace(raw_path)
            if not _is_allowed_workspace_file(path):
                return ToolResult.failure("Расширение файла запрещено для чтения.")
            content, bytes_read, truncated = _read_file(path, max_bytes=max_bytes)
            return ToolResult.success(
                {
                    "output": content,
                    "path": str(path),
                    "bytes_read": bytes_read,
                    "truncated": truncated,
                }
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


def _workspace_subtree(path: Path) -> Iterator[Path]:
    yield path
    with os.scandir(path) as entries:
        for entry in entries:
            child = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                yield from _workspace_subtree(child)
            else:
                yield child


def _admit_workspace_write(
    request: ToolRequest,
    path: Path,
    *,
    destination: Path | None = None,
    create_parents: bool = False,
    subtree: bool = False,
    writes_bytes: bool = False,
) -> dict[str, JSONValue] | None:
    if subtree:
        mounts = read_mount_bindings()
        if not mounts or crosses_nested_mount(path, mounts):
            raise ValueError("Операция с каталогом требует проверяемых границ монтирования.")
        mount_root = source_mount_root(path, mounts)
        if is_private_runtime_path(path, includes_descendants=True) or (
            mount_root is not None
            and is_private_runtime_path(mount_root, includes_descendants=True)
        ):
            raise ValueError("Каталог содержит закрытое состояние SlavikAI.")
    budget = request.workspace_file_budget
    if budget is None:
        return None

    root = get_workspace_root()
    if writes_bytes:
        try:
            info = path.stat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise WorkspaceUnavailable("Файловые эффекты записи нельзя ограничить одним путём.")

    paths: set[str] = set()
    remaining = budget.limit - len(budget.touched_paths)

    def include(candidate: Path) -> None:
        nonlocal remaining
        relative = candidate.relative_to(root).as_posix()
        if relative == ".":
            raise WorkspaceUnavailable("Изменение корня workspace запрещено.")
        if relative not in paths and relative not in budget.touched_paths:
            if remaining <= 0:
                raise WorkspaceFileBudgetExceeded("Файловый бюджет исчерпан до начала записи.")
            remaining -= 1
        paths.add(relative)

    for source in _workspace_subtree(path) if subtree else (path,):
        include(source)
        if destination is not None:
            include(destination / source.relative_to(path))

    if create_parents:
        parent = (destination or path).parent
        while not parent.exists():
            include(parent)
            parent = parent.parent

    return {"workspace_changed_paths": sorted(paths)}


class WriteFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        content = request.args.get("content", "")
        if not raw_path:
            return ToolResult.failure("Не указан путь файла.")
        if not isinstance(content, str):
            return ToolResult.failure("content должен быть строкой.")
        try:
            path = _ensure_in_workspace(raw_path)
            if not _is_allowed_workspace_file(path):
                return ToolResult.failure("Расширение файла запрещено для записи.")
            # F1 (Codex round 12): the binder must tell a fresh
            # creation from a replacement — this handler always
            # overwrites, so the tool reports the fact itself,
            # fixed at effect time, and the binder consumes it.
            existed = path.exists()
            effects = _admit_workspace_write(request, path, create_parents=True, writes_bytes=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return ToolResult.success(
                {"output": "Файл сохранён.", "path": str(path), "existed": existed}, meta=effects
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class CreateFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        content = request.args.get("content", "")
        overwrite = bool(request.args.get("overwrite", False))
        if not raw_path:
            return ToolResult.failure("Не указан путь файла.")
        if not isinstance(content, str):
            return ToolResult.failure("content должен быть строкой.")
        try:
            path = _ensure_in_workspace(raw_path)
            if not _is_allowed_workspace_file(path):
                return ToolResult.failure("Расширение файла запрещено для создания.")
            # F1 (Codex round 12): the binder must tell a fresh
            # creation from a replacement — the overwrite flag is
            # only a permission (checked only when the path already
            # exists), so the tool reports the fact itself, fixed
            # at effect time, and the binder consumes it.
            existed = path.exists()
            if existed and path.is_dir():
                return ToolResult.failure("По указанному пути уже существует директория.")
            if existed and not overwrite:
                return ToolResult.failure("Файл уже существует. Укажите overwrite=true.")
            effects = _admit_workspace_write(request, path, create_parents=True, writes_bytes=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return ToolResult.success(
                {"output": "Файл создан.", "path": str(path), "existed": existed}, meta=effects
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class RenameFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        old_path_raw = str(request.args.get("old_path") or "").strip()
        new_path_raw = str(request.args.get("new_path") or "").strip()
        if not old_path_raw or not new_path_raw:
            return ToolResult.failure("Нужны old_path и new_path.")
        try:
            old_path = _ensure_in_workspace(old_path_raw)
            new_path = _ensure_in_workspace(new_path_raw)
            if not old_path.exists():
                return ToolResult.failure("Исходный путь не найден.")
            if old_path.is_file() and not _is_allowed_workspace_file(new_path):
                return ToolResult.failure("Расширение файла запрещено для переименования.")
            if new_path.exists():
                return ToolResult.failure("Целевой путь уже существует.")
            effects = _admit_workspace_write(
                request,
                old_path,
                destination=new_path,
                create_parents=True,
                subtree=old_path.is_dir(),
            )
            new_path.parent.mkdir(parents=True, exist_ok=True)
            # F1 (Codex round 12): the binder must know the
            # destination's type from a fact fixed at effect time,
            # not from bind-time state. The destination never
            # pre-existed — the handler fails when it does — and it
            # has the source's type by construction.
            destination_is_dir = old_path.is_dir()
            old_path.rename(new_path)
            return ToolResult.success(
                {
                    "output": "Файл переименован.",
                    "old_path": str(old_path),
                    "new_path": str(new_path),
                    "destination_existed": False,
                    "destination_is_dir": destination_is_dir,
                },
                meta=effects,
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class MoveFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        from_path_raw = str(request.args.get("from_path") or "").strip()
        to_path_raw = str(request.args.get("to_path") or "").strip()
        if not from_path_raw or not to_path_raw:
            return ToolResult.failure("Нужны from_path и to_path.")
        try:
            source = _ensure_in_workspace(from_path_raw)
            target = _ensure_in_workspace(to_path_raw)
            if not source.exists():
                return ToolResult.failure("Исходный путь не найден.")
            if source.is_file() and not _is_allowed_workspace_file(target):
                return ToolResult.failure("Расширение файла запрещено для перемещения.")
            if target.exists():
                return ToolResult.failure("Целевой путь уже существует.")
            effects = _admit_workspace_write(
                request, source, destination=target, create_parents=True, subtree=source.is_dir()
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            # F1 (Codex round 12): see RenameFileTool — the
            # destination never pre-existed and has the source's
            # type by construction.
            destination_is_dir = source.is_dir()
            source.rename(target)
            return ToolResult.success(
                {
                    "output": "Файл перемещён.",
                    "from_path": str(source),
                    "to_path": str(target),
                    "destination_existed": False,
                    "destination_is_dir": destination_is_dir,
                },
                meta=effects,
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class DeleteFileTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        recursive = bool(request.args.get("recursive", False))
        if not raw_path:
            return ToolResult.failure("Не указан путь.")
        try:
            target = _ensure_in_workspace(raw_path)
            if target == get_workspace_root():
                return ToolResult.failure("Удаление корня workspace запрещено.")
            if not target.exists():
                return ToolResult.failure("Путь не найден.")
            if target.is_dir():
                if not recursive:
                    return ToolResult.failure("Удаление директории требует recursive=true.")
            effects = _admit_workspace_write(request, target, subtree=target.is_dir())
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            return ToolResult.success({"output": "Удалено.", "path": str(target)}, meta=effects)
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


class ApplyPatchTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        raw_path = str(request.args.get("path") or "").strip()
        diff_text = str(request.args.get("patch") or "")
        dry_run = bool(request.args.get("dry_run", False))
        if not raw_path or not diff_text.strip():
            return ToolResult.failure("Нужны path и patch.")
        contract_error = _validate_patch_contract(diff_text)
        if contract_error is not None:
            return ToolResult.failure(contract_error)
        try:
            path = _ensure_in_workspace(raw_path)
            if not _is_allowed_workspace_file(path):
                return ToolResult.failure("Расширение файла запрещено для patch.")
            original, _, _ = _read_file(path)
            try:
                patched = _apply_unified_patch(original, diff_text)
            except Exception as exc:  # noqa: BLE001
                return ToolResult.failure(f"Патч не применён: {exc}")
            effects: dict[str, JSONValue] = (
                {"workspace_changed_paths": []} if request.workspace_file_budget else {}
            )
            if not dry_run:
                effects = _admit_workspace_write(request, path, writes_bytes=True) or {}
                path.write_text(patched, encoding="utf-8")
            return ToolResult.success(
                {
                    "output": "Патч применён." if not dry_run else "Патч проверен (dry run).",
                    "path": str(path),
                    "content": patched,
                    "dry_run": dry_run,
                },
                meta={**effects, "bytes": len(patched.encode("utf-8"))},
            )
        except WorkspaceUnavailable:
            raise  # ToolRegistry records the refusal before execution.
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))


MAX_SEARCH_MATCHES = 50
MAX_SEARCH_MATCHES_LIMIT = 200
MAX_SEARCH_LINE_CHARS = 200


class SearchFilesTool:
    """Canonical workspace search (E04-T02): read-only substring search over
    file names and text contents under the managed workspace root.

    Uses the same visibility rules as ListFilesTool (dotfiles, ignored
    directories and private runtime paths are skipped; only allowed text
    extensions are read). Both tools share one path check
    (_classify_workspace_entry): symlinks resolve to their target, a link
    escaping the workspace root is invisible, a link staying inside is
    visible as its target kind. Never writes; the gateway applies the
    inspection guard, and without a binding the call is refused before
    this handler.
    """

    def handle(self, request: ToolRequest) -> ToolResult:
        query = str(request.args.get("query") or "").strip()
        if not query:
            return ToolResult.failure("Не указан поисковый запрос.")
        max_matches_raw = request.args.get("max_matches")
        max_matches = MAX_SEARCH_MATCHES
        if max_matches_raw is not None:
            if type(max_matches_raw) is not int:
                return ToolResult.failure("max_matches должен быть целым числом.")
            max_matches = max(1, min(MAX_SEARCH_MATCHES_LIMIT, max_matches_raw))
        try:
            root = get_workspace_root()
            raw_path = str(request.args.get("path") or "").strip()
            base = root if not raw_path else _ensure_in_workspace(raw_path)
            if not base.exists() or not base.is_dir():
                return ToolResult.failure(f"Директория не найдена: {base}")
            _check_start_path(base, base_root=root)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))
        needle = query.casefold()
        matches: list[dict[str, JSONValue]] = []
        files_searched = 0
        truncated = False
        stack: list[Path] = [base]
        # Each resolved directory is visited once: a link may point at a
        # directory already reached via another path (e.g. two branches
        # both linking back to the root). Without this, directory-only
        # branches loop forever — neither files_searched nor matches ever
        # grows there, and search has no depth cap (unlike list).
        try:
            visited_dirs: set[Path] = {base.resolve()}
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(str(exc))
        while stack and len(matches) < max_matches and files_searched < MAX_TREE_FILES:
            current = stack.pop()
            try:
                entries = sorted(current.iterdir(), key=lambda item: item.name.lower())
            except Exception:  # noqa: BLE001
                continue
            for item in entries:
                if len(matches) >= max_matches or files_searched >= MAX_TREE_FILES:
                    truncated = True
                    break
                kind = _classify_workspace_entry(item, base_root=root)
                if kind is None:
                    continue
                if kind == "dir":
                    try:
                        resolved_dir = item.resolve()
                    except (OSError, RuntimeError):
                        continue
                    if resolved_dir in visited_dirs:
                        continue
                    visited_dirs.add(resolved_dir)
                    stack.append(item)
                    continue
                files_searched += 1
                if needle in item.name.casefold():
                    matches.append(
                        {
                            "path": str(item.relative_to(root)),
                            "line": None,
                            "text": item.name,
                        }
                    )
                    if len(matches) >= max_matches:
                        truncated = True
                        break
                try:
                    content, _, _ = _read_file(item)
                except Exception:  # noqa: BLE001
                    continue
                for lineno, line in enumerate(content.splitlines(), start=1):
                    if len(matches) >= max_matches:
                        truncated = True
                        break
                    if needle in line.casefold():
                        matches.append(
                            {
                                "path": str(item.relative_to(root)),
                                "line": lineno,
                                "text": line.strip()[:MAX_SEARCH_LINE_CHARS],
                            }
                        )
        return ToolResult.success(
            {
                "output": "ok",
                "query": query,
                "path": str(base.relative_to(root)) if base != root else "",
                "matches": matches,
                "files_searched": files_searched,
                "truncated": truncated or len(matches) >= max_matches,
            }
        )


def _captured_process_view(raw: bytes, seen: int) -> tuple[str, bool]:
    encoded = raw[:MAX_VIEW_BYTES].decode("utf-8", errors="replace").encode("utf-8")
    view = encoded[:MAX_VIEW_BYTES].decode("utf-8", errors="ignore")
    return view, seen > len(raw[:MAX_VIEW_BYTES]) or len(encoded) > MAX_VIEW_BYTES


class RunCodeTool:
    def __init__(self, timeout: int = 3, *, backend: ComputerBackend | None = None) -> None:
        self.timeout = timeout
        self.backend = backend

    def handle(self, request: ToolRequest) -> ToolResult:
        not_started: dict[str, JSONValue] = {"execution_started": False}
        raw_path = str(request.args.get("path") or "").strip()
        if not raw_path:
            return ToolResult.failure("Не указан путь скрипта.", meta=not_started)
        try:
            path = _ensure_in_workspace(raw_path)
            if path.suffix != ".py":
                return ToolResult.failure("Можно запускать только .py файлы.", meta=not_started)
            if not path.exists():
                return ToolResult.failure("Файл не найден.", meta=not_started)
            resolved = path.resolve()
            try:
                relative_path = resolved.relative_to(get_workspace_root()).as_posix()
            except ValueError:
                return ToolResult.failure(
                    "Скрипт вне рабочей директории запрещён.", meta=not_started
                )
        except (OSError, RuntimeError, ValueError) as exc:
            return ToolResult.failure(f"Ошибка запуска: {exc}", meta=not_started)
        try:
            if self.backend is None or request.workspace_binding is None:
                return sandbox_execution_failure()
            budget = request.workspace_file_budget
            try:
                outcome = self.backend.execute_python(
                    request.workspace_binding,
                    relative_path,
                    timeout=self.timeout,
                    capture=request.capture,
                    max_files_touched=budget.limit if budget is not None else None,
                    already_touched=budget.touched_paths if budget is not None else frozenset(),
                )
            except ToolCaptureFault:
                raise
            except Exception:  # noqa: BLE001
                logging.getLogger("SlavikAI.Workspace").exception(
                    "isolated Python outcome unavailable"
                )
                return ToolResult.failure(
                    "Результат исполнения неизвестен; "
                    "требуется проверка среды перед новым запуском.",
                    meta={
                        "reason_code": "workspace_transport_unknown",
                        "execution_started": None,
                        "execution_review_required": True,
                    },
                )
            if outcome.reason_code == "sandbox_execution_unavailable":
                return sandbox_execution_failure()
            # Только view; для admitted Auto raw observation уже committed в Store.
            receipt = outcome.capture_receipt
            if request.capture is not None and outcome.execution_started is not False:
                if receipt is None:
                    raise ToolCaptureFault("workspace_capture_receipt_unavailable")
            if receipt is not None:
                stdout, stdout_truncated = _captured_process_view(
                    outcome.stdout, receipt.observation.stdout_seen
                )
                stderr, stderr_truncated = _captured_process_view(
                    outcome.stderr, receipt.observation.stderr_seen
                )
            else:
                stdout = outcome.stdout.decode("utf-8", errors="replace")
                stderr = outcome.stderr.decode("utf-8", errors="replace")
            data: dict[str, JSONValue] = {
                "output": stdout
                if receipt is not None
                else stdout + ("\nSTDERR:\n" + stderr if stderr else ""),
                "stdout": stdout,
                "stderr": stderr,
                "publication": outcome.publication,
            }
            if receipt is not None:
                observation = receipt.observation
                data["capture"] = {
                    "result_id": receipt.result_id,
                    "operation_id": receipt.operation.operation_id,
                    "tool_attempt_id": receipt.operation.tool_attempt_id,
                    "view_encoding": "utf-8-replace",
                    "capture_limit_bytes": MAX_CAPTURE_BYTES,
                    "view_limit_bytes": MAX_VIEW_BYTES,
                    "stdout_seen": observation.stdout_seen,
                    "stderr_seen": observation.stderr_seen,
                    "stdout_complete": observation.stdout_complete,
                    "stderr_complete": observation.stderr_complete,
                    "timed_out": observation.timed_out,
                    "capture_error": observation.capture_error,
                    "stdout_resource_limited": observation.stdout_seen > MAX_CAPTURE_BYTES,
                    "stderr_resource_limited": observation.stderr_seen > MAX_CAPTURE_BYTES,
                    "stdout_view_truncated": stdout_truncated,
                    "stderr_view_truncated": stderr_truncated,
                }
            if outcome.exit_code is not None:
                data["exit_code"] = outcome.exit_code
            if outcome.publication == "published" and outcome.changed_paths is not None:
                # Only backend-verified publication evidence, never model/stdio text.
                data["changed_paths"] = sorted(outcome.changed_paths)
            review_required = (
                outcome.state == "conflict"
                or outcome.cleanup_warning
                or (outcome.execution_started is not False and outcome.publication == "retained")
            )
            meta: dict[str, JSONValue] = {
                "execution_started": outcome.execution_started,
                "execution_review_required": review_required,
                "cleanup_warning": outcome.cleanup_warning,
            }
            if outcome.reason_code is not None:
                meta["reason_code"] = outcome.reason_code
            if (
                outcome.state == "finished"
                and outcome.publication == "published"
                and outcome.exit_code == 0
            ):
                return ToolResult.success(data, meta=meta)
            if outcome.state == "unknown":
                error = (
                    "Результат исполнения неизвестен. "
                    "Изменения среды не опубликованы; требуется проверка."
                )
            elif review_required:
                error = "Изменения среды не опубликованы; сохранённый результат требует проверки."
            elif outcome.exit_code is not None:
                error = f"Скрипт завершился с кодом {outcome.exit_code}."
            else:
                error = "Изолированное исполнение недоступно для текущей привязки workspace."
            return ToolResult.failure(error, meta=meta, data=data)
        except ToolCaptureFault:
            raise
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(f"Ошибка запуска: {exc}")


class WorkspaceTerminalRunTool:
    def __init__(self, terminal_tool: TerminalTool | None = None) -> None:
        self._terminal_tool = terminal_tool or TerminalTool()

    def handle(self, request: ToolRequest) -> ToolResult:
        command = str(request.args.get("command") or "").strip()
        cwd_mode = str(request.args.get("cwd_mode") or "session_root").strip().lower()
        return self._terminal_tool.run_oneshot(
            command=command,
            cwd_mode=cwd_mode,
            workspace_root=get_workspace_root(),
            sandbox_root=SANDBOX_ROOT,
        )
