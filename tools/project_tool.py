from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Final

from config.ui_embeddings_settings import load_ui_embeddings_settings, resolve_openai_api_key
from memory.vector_index import VectorIndex
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.sandbox import SandboxViolationError, normalize_sandbox_path
from tools.provider_key import delegation_refusal, resolve_tool_api_key

ALLOWED_EXTENSIONS: Final[tuple[str, ...]] = (".py", ".md", ".txt")
IGNORED_DIRS: Final[set[str]] = {".git", "__pycache__", "venv", ".venv"}
MAX_FILE_BYTES: Final[int] = 1_000_000  # 1 MB
MAX_DEPTH: Final[int] = 5
# Same bounded-scan contract as workspace index (#672): caps stop
# the scan and report truncated instead of partial-as-complete.
MAX_INDEXED_FILES: Final[int] = 10_000
MAX_INDEX_TOTAL_BYTES: Final[int] = 64_000_000
MAX_EXAMINED_ENTRIES: Final[int] = 100_000
MAX_SKIPPED_REPORTED: Final[int] = 100
SANDBOX_ROOT: Final[Path] = Path("sandbox/project").resolve()

SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)


def _normalize_path(raw: str, root: Path) -> Path:
    try:
        return normalize_sandbox_path(raw or ".", root)
    except SandboxViolationError as exc:
        raise ValueError("Путь вне sandbox/project запрещён") from exc


def _resolve_in_sandbox(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("Путь вне sandbox/project запрещён") from exc
    return resolved


def handle_project_request(
    request: ToolRequest,
    *,
    workspace_root: Path | None = None,
    vectors_db_path: Path | str | None = None,
    embeddings_api_key_provider: Callable[[], str | None] | None = None,
) -> ToolResult:
    # The caller binds its own workspace root and vectors DB (owner:
    # legacy sandbox/project + memory/vectors.db; member: its
    # sandbox-principals root + principals vectors DB). Defaults keep
    # the legacy owner paths for direct/local callers only.
    root = (workspace_root or SANDBOX_ROOT).resolve()
    # A new principal's workspace/vectors dirs may not exist yet;
    # create them here instead of failing sqlite open / index walk.
    if not root.exists():
        root.mkdir(parents=True, exist_ok=True)
    db_path = Path(vectors_db_path) if vectors_db_path is not None else Path("memory/vectors.db")
    if not db_path.parent.exists():
        db_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings = load_ui_embeddings_settings()
    # ADR-0007: the OpenAI embeddings key is an owner credential. With
    # a bounded handle (scoped Agent / HTTP caller) it is gated before
    # any indexing work and re-gated by VectorIndex on every provider
    # request; without one (direct/local owner use) the legacy resolve
    # applies. A local embeddings route never materializes the key.
    openai_api_key: str | Callable[[], str | None] | None = None
    if embeddings.provider == "openai":
        if embeddings_api_key_provider is not None:
            _key, refusal = resolve_tool_api_key(embeddings_api_key_provider, lambda: None)
            if refusal is not None:
                return refusal
            openai_api_key = embeddings_api_key_provider
        else:
            openai_api_key = resolve_openai_api_key()
    index = VectorIndex(
        str(db_path),
        provider=embeddings.provider,
        local_model=embeddings.local_model,
        openai_model=embeddings.openai_model,
        openai_api_key=openai_api_key,
    )
    try:
        return _dispatch_project_command(request, index, root)
    finally:
        index.close()


def _dispatch_project_command(request: ToolRequest, index: VectorIndex, root: Path) -> ToolResult:
    cmd = str(request.args.get("cmd") or "").strip()
    args_raw = request.args.get("args") or []
    args = [str(a) for a in args_raw] if isinstance(args_raw, list) else [str(args_raw)]
    if cmd == "index":
        try:
            index.ensure_runtime_ready()
        except Exception as exc:  # noqa: BLE001
            refusal = delegation_refusal(exc)
            if refusal is not None:
                return refusal
            if isinstance(exc, RuntimeError):
                return ToolResult.failure(str(exc))
            raise
        path_str = args[0] if args else "."
        try:
            base = _normalize_path(path_str, root)
        except ValueError as exc:
            return ToolResult.failure(str(exc))
        if not base.exists() or not base.is_dir():
            return ToolResult.failure(f"Каталог не найден в sandbox/project: {path_str}")

        indexed_code = 0
        indexed_docs = 0
        skipped: list[str] = []
        errors = 0
        examined = 0
        total_bytes = 0
        truncated = False

        def note_skip(message: str) -> None:
            if len(skipped) < MAX_SKIPPED_REPORTED:
                skipped.append(message)

        def on_walk_error(exc: OSError) -> None:
            nonlocal errors, truncated
            errors += 1
            truncated = True
            note_skip(f"{exc.filename}: {exc.strerror or exc}")

        for walk_root, dirs, files in os.walk(base, onerror=on_walk_error):
            if truncated and examined >= MAX_EXAMINED_ENTRIES:
                break
            try:
                current_root = _resolve_in_sandbox(Path(walk_root), root)
                rel_depth = len(current_root.relative_to(base).parts)
            except Exception:
                errors += 1
                truncated = True
                note_skip(f"{walk_root}: путь вне sandbox/project")
                dirs[:] = []
                continue
            if rel_depth > MAX_DEPTH:
                truncated = True
                note_skip(f"{walk_root}: превышена глубина {MAX_DEPTH}")
                dirs[:] = []
                continue
            dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
            for filename in files:
                examined += 1
                if examined > MAX_EXAMINED_ENTRIES:
                    truncated = True
                    break
                if indexed_code + indexed_docs >= MAX_INDEXED_FILES:
                    truncated = True
                    break
                if not filename.endswith(ALLOWED_EXTENSIONS):
                    continue
                full_path = Path(walk_root, filename)
                try:
                    full_path = _resolve_in_sandbox(full_path, root)
                    size = full_path.stat().st_size
                    if size > MAX_FILE_BYTES:
                        note_skip(f"{full_path}: файл больше {MAX_FILE_BYTES} байт")
                        continue
                    if total_bytes + size > MAX_INDEX_TOTAL_BYTES:
                        truncated = True
                        break
                    content = full_path.read_text(encoding="utf-8", errors="ignore")
                    total_bytes += size
                    namespace = "code" if full_path.suffix == ".py" else "docs"
                    index.index_text(str(full_path), content, namespace=namespace)
                    if namespace == "code":
                        indexed_code += 1
                    else:
                        indexed_docs += 1
                except Exception as exc:  # noqa: BLE001
                    refusal = delegation_refusal(exc)
                    if refusal is not None:
                        return refusal
                    errors += 1
                    truncated = True
                    note_skip(f"{full_path}: {exc}")
            if truncated and (
                examined > MAX_EXAMINED_ENTRIES
                or indexed_code + indexed_docs >= MAX_INDEXED_FILES
                or total_bytes >= MAX_INDEX_TOTAL_BYTES
            ):
                break

        return ToolResult.success(
            {
                "output": f"📁 Code: {indexed_code}, Docs: {indexed_docs}",
                "indexed_code": indexed_code,
                "indexed_docs": indexed_docs,
                "skipped": skipped,
                "truncated": truncated,
                "errors": errors,
                "examined": examined,
            },
            meta={
                "indexed_code": indexed_code,
                "indexed_docs": indexed_docs,
                "skipped": len(skipped),
                "truncated": truncated,
                "errors": errors,
                "examined": examined,
                "base": str(base),
            },
        )

    if cmd == "find":
        query = " ".join(args).strip()
        if not query:
            return ToolResult.failure("Пустой поисковый запрос.")
        try:
            index.ensure_runtime_ready()
        except Exception as exc:  # noqa: BLE001
            refusal = delegation_refusal(exc)
            if refusal is not None:
                return refusal
            if isinstance(exc, RuntimeError):
                return ToolResult.failure(str(exc))
            raise
        try:
            results_code = index.search(query, namespace="code")
            results_docs = index.search(query, namespace="docs")
        except Exception as exc:  # noqa: BLE001
            refusal = delegation_refusal(exc)
            if refusal is not None:
                return refusal
            raise
        results = results_code + results_docs
        matches: list[dict[str, JSONValue]] = [
            {"path": item.path, "snippet": item.snippet, "score": round(item.score, 3)}
            for item in results
        ]

        def _safe_str(value: JSONValue) -> str:
            if isinstance(value, (bytes, bytearray)):
                return value.decode("utf-8", errors="replace")
            return str(value)

        output = "\n".join(
            [
                f"🔍 {_safe_str(m['path'])} [{_safe_str(m['score'])}]\n→ {_safe_str(m['snippet'])}"
                for m in matches
            ]
        )
        return ToolResult.success(
            {"output": output, "matches": matches},
            meta={
                "matches": len(matches),
                "code_hits": len(results_code),
                "doc_hits": len(results_docs),
            },
        )

    return ToolResult.failure("Неизвестная команда проекта")


class ProjectTool:
    """Класс-обёртка для проектного инструмента (Tool.handle совместимый).

    Root/vectors getters bind the tool to the owning Agent's
    principal at call time; without them the legacy owner paths
    apply (direct/local use only).
    """

    def __init__(
        self,
        *,
        workspace_root_getter: Callable[[], Path | None] | None = None,
        vectors_db_path_getter: Callable[[], Path | str | None] | None = None,
        embeddings_api_key_provider: Callable[[], str | None] | None = None,
    ) -> None:
        self._workspace_root_getter = workspace_root_getter
        self._vectors_db_path_getter = vectors_db_path_getter
        self._embeddings_api_key_provider = embeddings_api_key_provider

    def handle(self, request: ToolRequest) -> ToolResult:  # noqa: D401 - очевидно
        return handle_project_request(
            request,
            workspace_root=(self._workspace_root_getter() if self._workspace_root_getter else None),
            vectors_db_path=(
                self._vectors_db_path_getter() if self._vectors_db_path_getter else None
            ),
            embeddings_api_key_provider=self._embeddings_api_key_provider,
        )
