from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Final

from server.principal_storage import (
    is_foreign_principal_workspace,
    principal_workspace_root,
)
from server.ui_hub import MAX_WORKSPACE_ROOT_CHARS, UIHub
from shared.models import JSONValue
from shared.sandbox import is_private_runtime_path

MAX_BROWSE_ENTRIES: Final[int] = 200

# Bounded browse scan (slice 97). The response was capped at
# MAX_BROWSE_ENTRIES, but reaching it listed and sorted the whole
# directory and resolved every name until enough directories were
# found: probe on b9a8759f, one directory with 30000 files took
# 4.49 s synchronously in the handler. The scan now streams
# scandir, skips non-directories without resolving them, examines
# at most this many entries and reports ``truncated`` when the
# cap (or the entry cap) actually cut the listing.
MAX_BROWSE_EXAMINED_ENTRIES: Final[int] = 10_000


async def workspace_root_for_session(
    *,
    hub: UIHub,
    session_id: str,
    fallback_root: Path,
    principal_id: str | None = None,
    owner_principal_id: str | None = None,
    target_mode: str | None = None,
) -> Path:
    """Effective workspace root for a session.

    ``fallback_root`` is the legacy owner root (``sandbox/project``).
    A non-owner principal without a managed workspace pool falls back
    to its own ``sandbox-principals/<hash>/project`` root, outside the
    owner's ``sandbox/`` tool area, instead of sharing the owner's
    files. A stored root in another principal's sandbox tree (a
    member pointing at the owner tree, or anyone pointing at a
    foreign member tree, e.g. persisted before this separation) is
    likewise replaced by the principal's own root; stored roots
    outside both sandbox trees keep index/yolo semantics.
    """
    resolved_principal = principal_id
    if resolved_principal is None:
        resolved_principal = await hub.get_session_principal_id(session_id)
    resolved_owner = owner_principal_id or hub.legacy_principal_id
    own_root = fallback_root
    if resolved_principal:
        own_root = principal_workspace_root(
            principal_id=resolved_principal,
            owner_principal_id=resolved_owner,
            legacy_workspace_root=fallback_root,
        )
    stored_root = (
        await hub.get_workspace_root(session_id, target_mode=target_mode)
        if target_mode is not None
        else await hub.get_workspace_root(session_id)
    )
    if isinstance(stored_root, str) and stored_root.strip():
        candidate = Path(stored_root).expanduser().resolve()
        if not is_private_runtime_path(candidate) and candidate.is_dir():
            if (
                resolved_principal
                and resolved_principal.strip()
                and is_foreign_principal_workspace(
                    candidate,
                    principal_id=resolved_principal,
                    owner_principal_id=resolved_owner,
                    legacy_workspace_root=fallback_root,
                )
            ):
                pass  # Foreign sandbox root: fall through to own root.
            else:
                return candidate
    if own_root != fallback_root and not hub.read_only:
        try:
            own_root.mkdir(parents=True, exist_ok=True)
        except OSError:
            # Fail closed on the principal's own (missing) root rather
            # than silently sharing the owner's legacy root.
            pass
    return own_root


def resolve_workspace_root_candidate(
    path_raw: str,
    *,
    policy_profile: str,
    workspace_root: Path,
) -> Path:
    if not isinstance(path_raw, str):
        raise ValueError("Путь workspace root должен быть строкой.")
    normalized = path_raw.strip()
    if not normalized:
        # Path("").resolve() is the process CWD: an empty root must
        # refuse typed, never silently select the working directory.
        raise ValueError("Путь workspace root не может быть пустым.")
    if len(normalized) > MAX_WORKSPACE_ROOT_CHARS:
        # Past PATH_MAX the path cannot name a real directory;
        # refuse typed instead of failing resolve with
        # ENAMETOOLONG, and never echo the oversize path.
        raise ValueError("Путь workspace root слишком длинный.")
    candidate = Path(normalized).expanduser().resolve()
    if is_private_runtime_path(candidate):
        raise ValueError("Путь относится к закрытому состоянию SlavikAI.")
    if not candidate.exists() or not candidate.is_dir():
        raise ValueError(f"Директория не найдена: {candidate}")
    if policy_profile == "sandbox":
        try:
            candidate.relative_to(workspace_root)
        except ValueError as exc:
            raise ValueError("Root должен быть внутри sandbox директории.") from exc
        return candidate
    if policy_profile == "index":
        home_dir = Path.home().resolve()
        try:
            candidate.relative_to(home_dir)
        except ValueError:
            return candidate
        raise ValueError("Root не должен быть внутри домашней директории пользователя.")
    if policy_profile == "yolo":
        return candidate
    raise ValueError(f"Неизвестный policy profile: {policy_profile}")


def browse_directories(
    path_raw: str,
    *,
    policy_profile: str,
    workspace_root: Path,
    max_entries: int = MAX_BROWSE_ENTRIES,
    allowed_path: Callable[[Path], bool] | None = None,
) -> dict[str, JSONValue]:
    base: Path
    if policy_profile == "sandbox":
        base = workspace_root
    elif policy_profile == "index":
        base = Path("/").resolve()
    elif policy_profile == "yolo":
        base = Path("/").resolve()
    else:
        raise ValueError(f"Неизвестный policy profile: {policy_profile}")

    if not isinstance(path_raw, str):
        raise ValueError("Путь должен быть строкой.")
    normalized = path_raw.strip()
    if len(normalized) > MAX_WORKSPACE_ROOT_CHARS:
        raise ValueError("Путь слишком длинный.")
    candidate = (base / normalized).resolve() if normalized else base
    if is_private_runtime_path(candidate) or (
        allowed_path is not None and not allowed_path(candidate)
    ):
        raise ValueError("Путь вне разрешённой области просмотра.")

    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError("Путь вне разрешённой области просмотра.") from exc

    if not candidate.exists() or not candidate.is_dir():
        raise ValueError(f"Директория не найдена: {candidate}")

    if policy_profile == "index":
        home_dir = Path.home().resolve()
        is_inside_home = False
        try:
            candidate.relative_to(home_dir)
            is_inside_home = True
        except ValueError:
            pass
        if is_inside_home:
            raise ValueError("Просмотр домашней директории запрещён при index policy.")

    qualifying: list[dict[str, str]] = []
    examined = 0
    scan_truncated = False
    try:
        with os.scandir(candidate) as scan:
            for entry in scan:
                if examined >= MAX_BROWSE_EXAMINED_ENTRIES:
                    scan_truncated = True
                    break
                examined += 1
                name = entry.name
                if name.startswith("."):
                    continue
                try:
                    if not entry.is_dir():
                        continue
                except OSError:
                    continue
                full_path = candidate / name
                try:
                    resolved = full_path.resolve()
                except OSError:
                    continue
                if (
                    is_private_runtime_path(resolved)
                    or not resolved.is_dir()
                    or (allowed_path is not None and not allowed_path(resolved))
                ):
                    continue
                if full_path.is_symlink():
                    try:
                        resolved.relative_to(base)
                    except ValueError:
                        continue
                qualifying.append({"name": name, "path": str(full_path)})
    except OSError as exc:
        raise ValueError(f"Нет доступа к директории: {exc}") from exc

    qualifying.sort(key=lambda item: item["name"].casefold())
    entries = qualifying[:max_entries] if max_entries > 0 else []

    parent_path = str(candidate.parent) if candidate != base else None

    breadcrumbs: list[dict[str, str]] = []
    current = candidate
    while True:
        label = current.name or str(current) if current != Path("/") else "/"
        breadcrumbs.insert(0, {"name": label, "path": str(current)})
        if current == base:
            break
        current = current.parent

    return {
        "path": str(candidate),
        "parent": parent_path,
        "entries": entries,
        "truncated": scan_truncated or len(qualifying) > max_entries,
        "breadcrumbs": breadcrumbs,
    }
