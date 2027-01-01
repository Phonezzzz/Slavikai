from __future__ import annotations

import pytest

from shared.models import ToolRequest
from tools.project_tool import handle_project_request


class DummyVectorIndex:
    def __init__(self, db_path: str = "memory/vectors.db", **_: object):  # noqa: ARG002
        self.indexed = []

    def ensure_runtime_ready(self) -> None:
        return

    def index_text(self, path: str, content: str, namespace: str = "default", meta=None) -> None:
        self.indexed.append((path, namespace, content[:10]))

    def search(self, query: str, namespace: str = "default", top_k: int = 5):  # noqa: ARG002
        return []

    def close(self) -> None:
        return


def test_project_index_uses_vector_index(tmp_path, monkeypatch) -> None:
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    base = sandbox_root / "proj"
    base.mkdir(parents=True)
    (base / "a.py").write_text("print('hi')", encoding="utf-8")
    (base / "readme.md").write_text("# doc", encoding="utf-8")

    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)

    req = ToolRequest(name="project", args={"cmd": "index", "args": ["proj"]})
    result = handle_project_request(req)
    assert result.ok
    assert result.data.get("indexed_code") == 1
    assert result.data.get("indexed_docs") == 1


def test_project_index_rejects_absolute_path(tmp_path, monkeypatch) -> None:
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    sandbox_root.mkdir(parents=True)
    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)

    req = ToolRequest(name="project", args={"cmd": "index", "args": [str(tmp_path.resolve())]})
    result = handle_project_request(req)
    assert not result.ok
    assert "sandbox/project" in (result.error or "")


def test_project_index_rejects_parent_reference(tmp_path, monkeypatch) -> None:
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    sandbox_root.mkdir(parents=True)
    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)

    req = ToolRequest(name="project", args={"cmd": "index", "args": ["../outside"]})
    result = handle_project_request(req)
    assert not result.ok
    assert "sandbox/project" in (result.error or "")


def test_project_index_allows_nested_workspace_relative_path(tmp_path, monkeypatch) -> None:
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    base = sandbox_root / "proj" / "nested"
    base.mkdir(parents=True)
    (base / "a.py").write_text("print('hi')", encoding="utf-8")

    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)

    req = ToolRequest(name="project", args={"cmd": "index", "args": ["proj/nested"]})
    result = handle_project_request(req)
    assert result.ok
    assert result.data.get("indexed_code") == 1
    assert result.data.get("indexed_docs") == 0


def test_project_index_rejects_symlink_escape(tmp_path, monkeypatch) -> None:
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    sandbox_root.mkdir(parents=True)
    outside = (tmp_path / "outside").resolve()
    outside.mkdir()
    (outside / "leak.py").write_text("print('leak')", encoding="utf-8")
    escape_link = sandbox_root / "escape"
    try:
        escape_link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink недоступен в этом окружении.")

    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)

    req = ToolRequest(name="project", args={"cmd": "index", "args": ["escape"]})
    result = handle_project_request(req)
    assert not result.ok
    assert "sandbox/project" in (result.error or "")


def test_project_index_caps_examined_and_reports_truncated(tmp_path, monkeypatch) -> None:
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    base = sandbox_root / "proj"
    base.mkdir(parents=True)
    for i in range(10):
        (base / f"f{i}.py").write_text("x=1", encoding="utf-8")
    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)
    monkeypatch.setattr("tools.project_tool.MAX_EXAMINED_ENTRIES", 3)
    req = ToolRequest(name="project", args={"cmd": "index", "args": ["proj"]})
    result = handle_project_request(req)
    assert result.ok
    assert result.data.get("truncated") is True
    assert result.data.get("indexed_code") <= 3


def test_project_index_caps_total_bytes(tmp_path, monkeypatch) -> None:
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    base = sandbox_root / "proj"
    base.mkdir(parents=True)
    for i in range(5):
        (base / f"f{i}.md").write_text("x" * 100, encoding="utf-8")
    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)
    monkeypatch.setattr("tools.project_tool.MAX_INDEX_TOTAL_BYTES", 150)
    req = ToolRequest(name="project", args={"cmd": "index", "args": ["proj"]})
    result = handle_project_request(req)
    assert result.ok
    assert result.data.get("truncated") is True
    assert result.data.get("indexed_docs") == 1


def test_project_index_complete_not_truncated(tmp_path, monkeypatch) -> None:
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    base = sandbox_root / "proj"
    base.mkdir(parents=True)
    (base / "a.py").write_text("print(1)", encoding="utf-8")
    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)
    req = ToolRequest(name="project", args={"cmd": "index", "args": ["proj"]})
    result = handle_project_request(req)
    assert result.ok
    assert result.data.get("truncated") is False
    assert result.data.get("errors") == 0


def test_project_index_examined_counts_dirs_and_skipped_total(tmp_path, monkeypatch) -> None:
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    base = sandbox_root / "proj"
    (base / "sub").mkdir(parents=True)
    (base / "a.py").write_text("x=1", encoding="utf-8")
    (base / "b.bin").write_bytes(b"\x00")
    (base / "sub" / "c.md").write_text("doc", encoding="utf-8")
    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)
    req = ToolRequest(name="project", args={"cmd": "index", "args": ["proj"]})
    result = handle_project_request(req)
    assert result.ok
    assert result.data.get("examined") == 4  # sub dir + 3 files
    assert result.data.get("skipped_total") == 1
    assert result.data.get("truncated") is False


def test_project_index_fifo_skipped_without_blocking(tmp_path, monkeypatch) -> None:
    import os

    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    base = sandbox_root / "proj"
    base.mkdir(parents=True)
    (base / "a.py").write_text("x=1", encoding="utf-8")
    os.mkfifo(base / "pipe.py")
    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)
    req = ToolRequest(name="project", args={"cmd": "index", "args": ["proj"]})
    result = handle_project_request(req)
    assert result.ok
    assert result.data.get("indexed_code") == 1
    assert result.data.get("skipped_total") == 1


def test_github_import_partial_index_not_complete(tmp_path, monkeypatch) -> None:
    from server.http.common.github_import import index_imported_project
    from shared.models import ToolResult

    def fake_handle(request, **_kwargs):
        return ToolResult.success(
            {
                "indexed_code": 1,
                "indexed_docs": 0,
                "truncated": True,
                "errors": 2,
                "skipped_total": 3,
            }
        )

    monkeypatch.setattr("server.http.common.github_import.handle_project_request", fake_handle)
    ok, message, _code = index_imported_project("proj")
    assert ok is False
    assert "incomplete" in message


def test_project_index_unreadable_file_is_error_not_skip(tmp_path, monkeypatch) -> None:
    import os

    if os.geteuid() == 0:
        pytest.skip("root читает файл независимо от прав.")
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    base = sandbox_root / "proj"
    base.mkdir(parents=True)
    (base / "ok.py").write_text("x=1", encoding="utf-8")
    secret = base / "secret.py"
    secret.write_text("x=2", encoding="utf-8")
    secret.chmod(0)
    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)
    try:
        result = handle_project_request(
            ToolRequest(name="project", args={"cmd": "index", "args": ["proj"]})
        )
    finally:
        secret.chmod(0o644)
    assert result.ok
    assert result.data.get("indexed_code") == 1
    assert result.data.get("errors") == 1
    assert result.data.get("truncated") is True
    assert result.data.get("skipped_total") == 0
    assert all("secret" not in reason for reason in result.data.get("skipped", []))


def test_github_import_unreadable_file_incomplete(tmp_path, monkeypatch) -> None:
    import os

    from server.http.common.github_import import index_imported_project

    if os.geteuid() == 0:
        pytest.skip("root читает файл независимо от прав.")
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    base = sandbox_root / "proj"
    base.mkdir(parents=True)
    (base / "ok.py").write_text("x=1", encoding="utf-8")
    secret = base / "secret.py"
    secret.write_text("x=2", encoding="utf-8")
    secret.chmod(0)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)
    try:
        ok, message, _code = index_imported_project(
            "proj",
            workspace_root=sandbox_root,
            vectors_db_path=tmp_path / "vectors.db",
        )
    finally:
        secret.chmod(0o644)
    assert ok is False
    assert "incomplete" in message
    assert "errors=1" in message


def test_project_index_depth_reason_and_ignored_dir(tmp_path, monkeypatch) -> None:
    sandbox_root = (tmp_path / "sandbox" / "project").resolve()
    deep = sandbox_root / "proj" / "a" / "b" / "c" / "d" / "e" / "f"
    deep.mkdir(parents=True)
    (deep / "g.py").write_text("x=1", encoding="utf-8")
    ignored = sandbox_root / "proj" / "a" / "b" / "c" / "d" / "e" / ".git"
    ignored.mkdir()
    (ignored / "h.py").write_text("x=1", encoding="utf-8")
    monkeypatch.setattr("tools.project_tool.SANDBOX_ROOT", sandbox_root)
    monkeypatch.setattr("tools.project_tool.VectorIndex", DummyVectorIndex)
    result = handle_project_request(
        ToolRequest(name="project", args={"cmd": "index", "args": ["proj"]})
    )
    assert result.ok
    assert result.data.get("truncated") is True
    reasons = result.data.get("skipped", [])
    assert sum("глубина" in reason for reason in reasons) == 1
    assert all(".git" not in reason and "/f" not in reason for reason in reasons)
