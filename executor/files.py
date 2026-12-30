"""Model workspace adapter over the existing confined HostFsService primitives.

No network exposure of Host Bridge, no arbitrary root selection. The local
root inode is checked at each fd-relative open. This initial profile has
one explicit root, bounded text file effects and no process/shell capability.
"""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import cast

from host_bridge.fs import (
    MAX_FS_CHUNK_BYTES,
    CancelToken,
    FsError,
    HostFsService,
    Root,
    RootsRegistry,
)
from host_bridge.protocol import PROTOCOL_VERSION, BridgeRequest
from shared.executor_protocol import Operation, canonical, refused, unknown
from shared.models import JSONValue, ToolResult

MAX_READ = 2_000_000
MAX_LIST_PAGE = 20
MAX_LIST_ENTRIES = 40
MAX_LIST_DEPTH = 12
MAX_LIST_BYTES = 16_384
ALLOWED_SUFFIXES = frozenset(
    {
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
)


SAFE_HIDDEN_BUILD_FILES = frozenset(
    {".gitignore", ".gitattributes", ".editorconfig", ".nvmrc", ".dockerignore", ".python-version"}
)


def protected_project_path(path: Path) -> bool:
    return (
        any(
            (part.startswith(".") and part not in SAFE_HIDDEN_BUILD_FILES)
            or part in {"node_modules", "venv", "__pycache__"}
            for part in path.parts
        )
        or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}
        or path.name.casefold()
        in {"credentials.json", "secrets.json", "secret.txt", "id_rsa", "id_ed25519"}
    )


def root_identity(path: Path) -> tuple[int, int]:
    if (
        not path.is_absolute()
        or path.resolve(strict=True) != path
        or path == Path.home()
        or path == Path("/")
    ):
        raise ValueError("executor root must be a dedicated canonical directory")
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
        raise ValueError("executor root must be private and owned")
    return st.st_dev, st.st_ino


class PinnedFiles(HostFsService):
    def __init__(self, path: Path, identity: tuple[int, int], *, writable: bool) -> None:
        self.path = path
        self.identity = identity
        super().__init__(
            RootsRegistry((Root("project", path, "rw" if writable else "ro"),), (), Path.home())
        )

    def _open_root(self, root: Root) -> int:
        fd = super()._open_root(root)
        st = os.fstat(fd)
        if (
            (st.st_dev, st.st_ino) != self.identity
            or st.st_uid != os.geteuid()
            or st.st_mode & 0o077
        ):
            os.close(fd)
            raise FsError("workspace_conflict", "executor root identity changed")
        return fd

    def _classify(
        self, lexical: Path, *, mutation: bool, includes_descendants: bool = False
    ) -> str:
        rel = lexical.relative_to(self.path)
        if protected_project_path(rel):
            return "deny"
        return super()._classify(
            lexical, mutation=mutation, includes_descendants=includes_descendants
        )

    def _read_version(self, path: str, *, max_bytes: int = MAX_READ) -> bytes:
        target = self._resolve("project", path, mutation=False, allow_root=False)
        if (
            target.lexical.suffix.lower() not in ALLOWED_SUFFIXES
            and target.lexical.name != "Makefile"
        ):
            raise FsError("protected_path", "unsupported file extension")
        if target.lexical in self._mount_points():
            raise FsError("path_outside_root", "nested mount")
        pfd, name = self._open_parent(target)
        try:
            fd = os.open(
                name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=pfd
            )
        finally:
            os.close(pfd)
        try:
            before = os.fstat(fd)
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_nlink != 1
                or before.st_uid != os.geteuid()
                or before.st_dev != self.identity[0]
                or before.st_size > min(MAX_READ, max_bytes)
            ):
                raise FsError("file_unavailable", "file is not a bounded, single-link regular file")
            data = bytearray()
            while len(data) < before.st_size:
                chunk = os.read(fd, min(65536, before.st_size - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
            after = os.fstat(fd)
            if len(data) != before.st_size or (
                before.st_mtime_ns,
                before.st_ctime_ns,
                before.st_size,
            ) != (after.st_mtime_ns, after.st_ctime_ns, after.st_size):
                raise FsError("workspace_conflict", "file changed during read")
            if b"\x00" in data:
                raise FsError("binary_file", "binary file")
            return bytes(data)
        finally:
            os.close(fd)

    def _range(self, args: dict[str, JSONValue], path: str) -> ToolResult:
        if set(args) - {
            "path",
            "max_bytes",
            "offset",
            "start_line",
            "max_lines",
            "expected_version",
        }:
            return refused("invalid_executor_arguments")
        data = self._read_version(path)
        version = hashlib.sha256(data).hexdigest()
        if "expected_version" in args and args["expected_version"] != version:
            return refused("workspace_conflict")
        maximum = args.get("max_bytes", 4096)
        offset = args.get("offset", 0)
        start_line = args.get("start_line")
        max_lines = args.get("max_lines")
        if (
            type(maximum) is not int
            or maximum <= 0
            or type(offset) is not int
            or not 0 <= offset <= len(data)
            or (
                start_line is not None
                and (type(start_line) is not int or start_line < 1 or "offset" in args)
            )
            or (max_lines is not None and (type(max_lines) is not int or max_lines < 1))
        ):
            return refused("invalid_executor_arguments")
        if start_line is not None:
            offset = 0
            for _ in range(start_line - 1):
                pos = data.find(b"\n", offset)
                if pos < 0:
                    return refused("offset_out_of_range")
                offset = pos + 1
        end = min(len(data), offset + min(maximum, 4096))
        if max_lines is not None:
            position = offset
            for _ in range(min(max_lines, 4096)):
                pos = data.find(b"\n", position, end)
                if pos < 0:
                    break
                position = pos + 1
            else:
                end = position
        text, consumed = self._decode_chunk(data[offset:end], at_eof=end == len(data))
        if end > offset and consumed == 0:
            return refused("invalid_executor_offset")
        next_offset = offset + consumed
        return ToolResult.success(
            {
                "output": text,
                "path": path,
                "bytes_read": consumed,
                "offset": offset,
                "next_offset": next_offset if next_offset < len(data) else None,
                "start_line": data.count(b"\n", 0, offset) + 1,
                "file_size_bytes": len(data),
                "version": version,
                "truncated": next_offset < len(data),
            }
        )

    def _invoke(
        self, op: Operation, capability: str, params: dict[str, object], token: CancelToken
    ) -> dict[str, object]:
        return self.handle(
            BridgeRequest(
                PROTOCOL_VERSION,
                op.operation_id,
                capability,
                op.binding.principal_id,
                op.run_id,
                {"root_id": "project", **params},
            ),
            token,
        )

    def execute(self, op: Operation, token: CancelToken) -> ToolResult:
        args = op.args
        path = args.get("path", ".")
        if path == "" and op.name in {"workspace_list", "workspace_search"}:
            path = "."
        if not isinstance(path, str) or not path or len(path) > 1024:
            return refused("invalid_executor_path")
        if (
            op.name in {"workspace_write", "workspace_patch", "workspace_read"}
            and Path(path).suffix.lower() not in ALLOWED_SUFFIXES
            and not (op.name == "workspace_read" and Path(path).name == "Makefile")
        ):
            return refused("invalid_executor_path")
        # Validate root, permitted relative path and parent before admitting any
        # publish-side operation. These refusals are definitely effect-free.
        if op.name in {"workspace_write", "workspace_patch"}:
            try:
                token.check()
                target = self._resolve("project", path, mutation=True, allow_root=False)
                parent, name = self._open_parent(target)
                try:
                    try:
                        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
                    except FileNotFoundError:
                        if op.name == "workspace_patch":
                            return refused("executor_file_not_found")
                    else:
                        if (
                            not stat.S_ISREG(info.st_mode)
                            or info.st_nlink != 1
                            or info.st_uid != os.geteuid()
                        ):
                            return refused("executor_file_unavailable")
                finally:
                    os.close(parent)
                if op.name == "workspace_patch":
                    self._read_version(path)
            except (FsError, OSError, ValueError):
                return refused("executor_file_unavailable")
        try:
            token.check()
            if op.name == "workspace_read":
                return self._range(args, path)
            if op.name == "workspace_list":
                return self._list_tree(op, path, token)
            if op.name == "workspace_write":
                if set(args) != {"path", "content"} or not isinstance(args["content"], str):
                    return refused("invalid_executor_arguments")
                if len(args["content"].encode("utf-8")) > MAX_FS_CHUNK_BYTES:
                    return refused("executor_write_too_large")
                result = self._invoke(
                    op,
                    "host.fs.write",
                    {
                        "path": path,
                        "content": args["content"],
                        "mode": "overwrite",
                        "commit": True,
                        "create_parents": False,
                    },
                    token,
                )
            elif op.name == "workspace_patch":
                dry_run = args.get("dry_run", False)
                if (
                    set(args) - {"path", "patch", "dry_run"}
                    or not isinstance(args.get("patch"), str)
                    or type(dry_run) is not bool
                ):
                    return refused("invalid_executor_arguments")
                result = self._invoke(
                    op,
                    "host.fs.patch",
                    {"path": path, "patch": args["patch"], "dry_run": dry_run},
                    token,
                )
                if dry_run:
                    # Keep the existing write approval/ledger path budget.
                    # The confined HostFs dry-run never publishes a file.
                    return ToolResult.success(
                        cast(dict[str, JSONValue], {**result, "output": "Patch validated"}),
                        meta={"workspace_changed_paths": []},
                    )
            elif op.name == "workspace_search":
                return self._search_content(op, path, token)
            else:
                return refused("executor_operation_unqualified")
            return ToolResult.success(
                cast(dict[str, JSONValue], {**result, "output": "ok"}),
                meta={"workspace_changed_paths": [path]},
            )
        except FsError as exc:
            if exc.code in {"invalid_patch", "patch_mismatch", "effect_build_failed"}:
                return refused(exc.code)
            return (
                unknown()
                if op.name in {"workspace_write", "workspace_patch"}
                and not (op.name == "workspace_patch" and args.get("dry_run") is True)
                else refused("executor_file_unavailable")
            )
        except (OSError, ValueError):
            # After a mutator was invoked even error may represent a partial effect.
            return (
                unknown()
                if op.name in {"workspace_write", "workspace_patch"}
                and not (op.name == "workspace_patch" and args.get("dry_run") is True)
                else refused("executor_file_unavailable")
            )

    def _list_tree(self, op: Operation, path: str, token: CancelToken) -> ToolResult:
        args = op.args
        recursive = args.get("recursive", False)
        depth = args.get("max_depth", MAX_LIST_DEPTH)
        cursor = args.get("cursor")
        limit = args.get("limit", MAX_LIST_PAGE)
        if (
            set(args) - {"path", "recursive", "max_depth", "cursor", "limit"}
            or type(limit) is not int
            or not 1 <= limit <= MAX_LIST_PAGE
            or type(recursive) is not bool
            or type(depth) is not int
            or depth < 0
            or (
                cursor is not None
                and (
                    not isinstance(cursor, str)
                    or not cursor
                    or len(cursor) > 255
                    or "/" in cursor
                    or "\x00" in cursor
                )
            )
        ):
            return refused("invalid_executor_arguments")
        applied_depth = min(depth, MAX_LIST_DEPTH) if recursive else 0
        reasons: set[str] = set()
        if recursive and depth > applied_depth:
            reasons.add("max_depth")
        remaining = MAX_LIST_ENTRIES
        remaining_bytes = MAX_LIST_BYTES
        files = dirs = 0

        def walk(
            directory: str, level: int, after: str | None
        ) -> tuple[list[dict[str, JSONValue]], str | None, bool]:
            nonlocal remaining, remaining_bytes, files, dirs
            if remaining <= 0 or remaining_bytes < 512:
                reasons.add("max_entries" if remaining <= 0 else "max_bytes")
                return [], after, True
            token.check()
            params: dict[str, object] = {
                "path": directory,
                "limit": min(limit, remaining),
            }
            if after is not None:
                params["cursor"] = after
            page = self._invoke(op, "host.fs.list", params, token)
            nodes: list[dict[str, JSONValue]] = []
            progressed = after
            for entry in cast(list[dict[str, object]], page["entries"]):
                token.check()
                if remaining <= 0 or remaining_bytes < 512:
                    reasons.add("max_entries" if remaining <= 0 else "max_bytes")
                    return nodes, progressed, True
                name = cast(str, entry["name"])
                relative = str(Path(directory) / name)
                kind = entry["type"]
                if len(relative) > 1024:
                    # Do not traverse or advertise an unaddressable path.
                    reasons.add("path_limit")
                    remaining -= 1
                    progressed = name
                    continue
                if kind not in {"file", "directory"} or protected_project_path(Path(relative)):
                    # Do not advertise symlinks or protected entries as traversable.
                    remaining -= 1
                    progressed = name
                    continue
                node: dict[str, JSONValue] = {
                    "name": name,
                    "path": relative,
                    "type": "dir" if kind == "directory" else "file",
                }
                # Reserve enough for per-node continuation metadata. The
                # shared frame budget counts escaped names and paths.
                cost = len(canonical(node)) + (2048 if kind == "directory" else 32)
                if cost > remaining_bytes:
                    reasons.add("max_bytes")
                    return nodes, progressed, True
                remaining -= 1
                remaining_bytes -= cost
                progressed = name
                if kind == "directory":
                    dirs += 1
                    if level < applied_depth:
                        try:
                            children, child_cursor, child_truncated = walk(
                                relative, level + 1, None
                            )
                        except FsError:
                            # A folder may disappear/become unsafe after listing.
                            reasons.add("child_unavailable")
                            children, child_cursor, child_truncated = [], None, True
                        node["children"] = children
                        node["has_children"] = bool(children) or child_truncated
                        if child_truncated:
                            node["children_truncated"] = True
                            node["next_cursor"] = child_cursor
                else:
                    files += 1
                nodes.append(node)
            if page["truncated"]:
                reasons.add("page_limit")
                next_cursor = page["next_cursor"]
                return nodes, next_cursor if isinstance(next_cursor, str) else progressed, True
            return nodes, None, False

        tree, next_cursor, truncated = walk(path, 0, cursor)
        if truncated and next_cursor == cursor:
            return refused("executor_list_no_progress")
        return ToolResult.success(
            {
                "output": "ok",
                "path": "" if path == "." else path,
                "tree": cast(list[JSONValue], tree),
                "next_cursor": next_cursor,
                "truncated": truncated or bool(reasons),
                "tree_meta": {
                    "returned_entries": files + dirs,
                    "returned_dirs": dirs,
                    "returned_files": files,
                    "truncated": truncated or bool(reasons),
                    "truncated_reasons": sorted(reasons),
                    "max_depth_applied": applied_depth,
                    "max_entries": MAX_LIST_ENTRIES,
                    "max_dirs": MAX_LIST_ENTRIES,
                    "max_files": MAX_LIST_ENTRIES,
                    "max_children_per_dir": limit,
                },
            }
        )

    def _search_content(self, op: Operation, path: str, token: CancelToken) -> ToolResult:
        query = op.args.get("query")
        limit = op.args.get("max_matches", 20)
        if (
            set(op.args) - {"path", "query", "max_matches"}
            or not isinstance(query, str)
            or not query
            or len(query) > 256
            or type(limit) is not int
            or limit < 1
        ):
            return refused("invalid_executor_arguments")
        needle = query.casefold()
        stack = [path]
        visited = 0
        bytes_read = 0
        matches: list[JSONValue] = []
        truncated = False
        while stack and len(matches) < min(limit, 20) and visited < 300 and bytes_read < 4_000_000:
            directory = stack.pop()
            cursor: object = None
            while True:
                token.check()
                params: dict[str, object] = {"path": directory, "limit": 100}
                if cursor is not None:
                    params["cursor"] = cursor
                page = self._invoke(op, "host.fs.list", params, token)
                for entry in cast(list[dict[str, object]], page["entries"]):
                    if visited >= 300 or bytes_read >= 4_000_000 or len(matches) >= min(limit, 20):
                        truncated = True
                        break
                    visited += 1
                    name = cast(str, entry["name"])
                    relative = str(Path(directory) / name)
                    if entry["type"] == "directory":
                        stack.append(relative)
                        continue
                    if entry["type"] != "file" or (
                        Path(relative).suffix.lower() not in ALLOWED_SUFFIXES
                        and Path(relative).name != "Makefile"
                    ):
                        continue
                    if visited >= 300 or bytes_read >= 4_000_000 or len(matches) >= min(limit, 20):
                        truncated = True
                        break
                    try:
                        raw = self._read_version(relative, max_bytes=4_000_000 - bytes_read)
                        bytes_read += len(raw)
                        text = raw.decode("utf-8")
                    except (FsError, OSError, ValueError):
                        truncated = True
                        continue
                    if needle in name.casefold():
                        matches.append(
                            {
                                "path": relative,
                                "line": None,
                                "text": name[:200],
                                "snippet": name[:200],
                            }
                        )
                    for number, line in enumerate(text.split("\n"), 1):
                        if len(matches) >= min(limit, 20):
                            truncated = True
                            break
                        if needle in line.casefold():
                            matches.append(
                                {
                                    "path": relative,
                                    "line": number,
                                    "text": line[:200],
                                    "snippet": line[:200],
                                }
                            )
                cursor = page["next_cursor"]
                if (
                    cursor is None
                    or visited >= 300
                    or len(matches) >= min(limit, 20)
                    or bytes_read >= 4_000_000
                ):
                    truncated |= cursor is not None
                    break
        truncated |= bool(stack)
        return ToolResult.success(
            {"output": "ok", "matches": matches, "truncated": truncated, "bytes_read": bytes_read}
        )
