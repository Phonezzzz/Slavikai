"""Bounded workspace directory scans (slice 97).

Probe on main b9a8759f: a FIFO with an allowed extension blocked
``index_workspace_root`` forever (stat size 0, then ``read_text``),
20000 small files were all indexed/upserted, a file that grew
after the stat was read whole past ``max_file_bytes`` (5_000_000
chars upserted under a 1_000_000 cap), and ``browse_directories``
took 4.49 s over one directory with 30000 files because it listed,
sorted and resolved every name. These tests pin the bounded
class: fd-qualified bounded reads, caps on indexed files, total
bytes and examined entries with an honest ``truncated`` flag, and
a streaming browse scan. Regular files and in-root symlinks keep
indexing (negative control), so the bound is not a blanket refusal.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from server.http.common import workspace_index, workspace_paths
from server.http.common.key_delegation import KeyAccessContext
from server.http.common.workspace_index import index_workspace_root
from server.http.common.workspace_paths import browse_directories


class DummyVectorIndex:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.upserted: list[tuple[str, str, str]] = []
        self.closed = False

    def ensure_runtime_ready(self) -> None:
        return

    def upsert_text(self, path: str, content: str, namespace: str = "default", meta=None) -> None:
        self.upserted.append((path, content, namespace))

    def close(self) -> None:
        self.closed = True


def _load_settings() -> object:
    class _Settings:
        provider = "local"
        local_model = "all-MiniLM-L6-v2"
        openai_model = "text-embedding-3-small"

    return _Settings()


def _index(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_file_bytes: int = 1_000_000,
) -> tuple[dict, DummyVectorIndex]:
    dummy = DummyVectorIndex()
    monkeypatch.setattr(workspace_index, "VectorIndex", lambda *a, **k: dummy)
    result = index_workspace_root(
        root=root,
        vectors_db_path=root / "vectors.db",
        load_embeddings_settings=_load_settings,
        resolve_provider_api_key=lambda *a, **k: None,
        access=KeyAccessContext(principal_id="owner", owner_principal_id="owner"),
        index_enabled_env="INDEX_ENABLED_SLICE97",
        ignored_dirs={"venv", "__pycache__", ".git", "node_modules"},
        allowed_extensions={".py", ".md", ".txt"},
        max_file_bytes=max_file_bytes,
    )
    return result, dummy


def test_index_skips_fifo_without_blocking(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "ok.py").write_text("print('ok')", encoding="utf-8")
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFO недоступен в этом окружении.")
    os.mkfifo(root / "hang.py")
    (root / "link.py").symlink_to(root / "hang.py")

    result, dummy = _index(root, monkeypatch)

    paths = [path for path, _content, _ns in dummy.upserted]
    assert any(path.endswith("ok.py") for path in paths)
    assert not any(path.endswith("hang.py") for path in paths)
    assert not any(path.endswith("link.py") for path in paths)
    assert result["truncated"] is False


def test_index_keeps_in_root_symlink_and_skips_escape(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "real.py").write_text("print('real')", encoding="utf-8")
    (root / "alias.py").symlink_to(root / "real.py")
    outside = tmp_path / "outside.py"
    outside.write_text("print('leak')", encoding="utf-8")
    (root / "escape.py").symlink_to(outside)

    _result, dummy = _index(root, monkeypatch)

    paths = [path for path, _content, _ns in dummy.upserted]
    assert any(path.endswith("alias.py") for path in paths)
    assert not any(path.endswith("escape.py") for path in paths)


def test_index_refuses_oversize_and_growth_past_cap(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "exact.py").write_bytes(b"x" * 100)
    (root / "big.py").write_bytes(b"x" * 5000)

    result, dummy = _index(root, monkeypatch, max_file_bytes=100)

    paths = [path for path, _content, _ns in dummy.upserted]
    assert any(path.endswith("exact.py") for path in paths)
    assert not any(path.endswith("big.py") for path in paths)
    assert result["skipped"] >= 1

    # Growth after fstat: the size check passes, the bounded read
    # must still refuse bytes past the cap instead of upserting them.
    grown = root / "grown.py"
    grown.write_bytes(b"y" * 5000)
    real_fstat = os.fstat

    def lying_fstat(fd: int) -> os.stat_result:
        info = real_fstat(fd)
        return os.stat_result(
            (
                info.st_mode,
                info.st_ino,
                info.st_dev,
                info.st_nlink,
                info.st_uid,
                info.st_gid,
                10,
                info.st_atime,
                info.st_mtime,
                info.st_ctime,
            )
        )

    monkeypatch.setattr(os, "fstat", lying_fstat)
    fd = os.open(grown, os.O_RDONLY | os.O_NONBLOCK)
    try:
        data, _size = workspace_index._read_open_index_fd(fd, max_bytes=100)
    finally:
        os.close(fd)
    assert data is None


def test_index_file_count_cap_reports_truncated(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    for idx in range(7):
        (root / f"f{idx}.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(workspace_index, "MAX_INDEXED_FILES", 3)

    result, dummy = _index(root, monkeypatch)

    assert len(dummy.upserted) == 3
    assert result["indexed_code"] == 3
    assert result["truncated"] is True


def test_index_total_bytes_cap_reports_truncated(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    for idx in range(5):
        (root / f"f{idx}.py").write_bytes(b"x" * 40)
    monkeypatch.setattr(workspace_index, "MAX_INDEX_TOTAL_BYTES", 100)

    result, dummy = _index(root, monkeypatch)

    assert sum(len(content) for _p, content, _n in dummy.upserted) <= 100
    assert result["truncated"] is True


def test_index_examined_cap_stops_scan(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    for idx in range(20):
        (root / f"f{idx:02d}.bin").write_bytes(b"x")
    (root / "late.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(workspace_index, "MAX_INDEX_EXAMINED_ENTRIES", 5)

    result, dummy = _index(root, monkeypatch)

    assert result["truncated"] is True
    assert len(dummy.upserted) <= 5


def test_index_under_caps_not_truncated(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text("print('a')", encoding="utf-8")
    sub = root / "sub"
    sub.mkdir()
    (sub / "b.md").write_text("# b", encoding="utf-8")
    ignored = root / "node_modules"
    ignored.mkdir()
    (ignored / "c.py").write_text("print('c')", encoding="utf-8")

    result, dummy = _index(root, monkeypatch)

    assert result["indexed_code"] == 1
    assert result["indexed_docs"] == 1
    assert result["truncated"] is False
    assert not any("node_modules" in path for path, _c, _n in dummy.upserted)


def test_index_leaf_swap_to_escape_symlink_not_indexed(tmp_path: Path, monkeypatch) -> None:
    # DOT P2 on #672: containment resolved the inside leaf, then
    # stat+open on the pathname consistently saw a leaf swapped for
    # a symlink out of the workspace and indexed outside content.
    # Swap at the last moment before the candidate read: the
    # descriptor open must refuse the escape.
    root = tmp_path / "proj"
    root.mkdir()
    leaf = root / "a.py"
    leaf.write_text("print('inside')", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("print('leak')", encoding="utf-8")
    real_read = workspace_index._read_index_candidate
    swapped = False

    def swapping_read(**kwargs):
        nonlocal swapped
        if kwargs["name"] == "a.py" and not swapped:
            swapped = True
            leaf.unlink()
            leaf.symlink_to(outside)
        return real_read(**kwargs)

    monkeypatch.setattr(workspace_index, "_read_index_candidate", swapping_read)
    _result, dummy = _index(root, monkeypatch)

    assert swapped
    assert not any("leak" in content for _p, content, _n in dummy.upserted)
    assert not any(path.endswith("a.py") for path, _c, _n in dummy.upserted)


def test_index_parent_swap_does_not_escape(tmp_path: Path, monkeypatch) -> None:
    # The parent directory fd is pinned before listing, so swapping
    # the parent pathname for a symlink outside after the walk
    # reached it cannot redirect the candidate open.
    root = tmp_path / "proj"
    sub = root / "sub"
    sub.mkdir(parents=True)
    (sub / "b.py").write_text("print('inside-b')", encoding="utf-8")
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    (outside_dir / "b.py").write_text("print('leak-b')", encoding="utf-8")
    real_read = workspace_index._read_index_candidate
    swapped = False

    def swapping_read(**kwargs):
        nonlocal swapped
        if kwargs["name"] == "b.py" and not swapped:
            swapped = True
            (sub / "b.py").unlink()
            sub.rmdir()
            sub.symlink_to(outside_dir, target_is_directory=True)
        return real_read(**kwargs)

    monkeypatch.setattr(workspace_index, "_read_index_candidate", swapping_read)
    _result, dummy = _index(root, monkeypatch)

    assert swapped
    assert not any("leak-b" in content for _p, content, _n in dummy.upserted)


def test_index_relative_symlink_inside_kept_escape_skipped(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "proj"
    sub = root / "sub"
    sub.mkdir(parents=True)
    (root / "real.py").write_text("print('real')", encoding="utf-8")
    (sub / "alias.py").symlink_to(Path("..") / "real.py")
    outside = tmp_path / "outside.py"
    outside.write_text("print('leak')", encoding="utf-8")
    (sub / "escape.py").symlink_to(Path("..") / ".." / "outside.py")
    (sub / "chain.py").symlink_to(Path("..") / "real.py")
    (root / "chain2.py").symlink_to(sub / "chain.py")

    _result, dummy = _index(root, monkeypatch)

    paths = [path for path, _content, _ns in dummy.upserted]
    assert any(path.endswith("alias.py") for path in paths)
    assert not any(path.endswith("escape.py") for path in paths)
    assert not any("leak" in content for _p, content, _n in dummy.upserted)


def test_browse_many_files_few_dirs_not_truncated(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    for idx in range(300):
        (root / f"f{idx:03d}.txt").write_text("x", encoding="utf-8")
    (root / "bdir").mkdir()
    (root / "adir").mkdir()
    (root / ".hidden").mkdir()

    result = browse_directories("", policy_profile="sandbox", workspace_root=root)

    names = [entry["name"] for entry in result["entries"]]
    assert names == ["adir", "bdir"]
    assert result["truncated"] is False


def test_browse_exact_cap_not_truncated_and_over_cap_truncated(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    for idx in range(3):
        (root / f"dir-{idx}").mkdir()

    exact = browse_directories("", policy_profile="sandbox", workspace_root=root, max_entries=3)
    assert len(exact["entries"]) == 3
    assert exact["truncated"] is False

    over = browse_directories("", policy_profile="sandbox", workspace_root=root, max_entries=2)
    assert [entry["name"] for entry in over["entries"]] == ["dir-0", "dir-1"]
    assert over["truncated"] is True


def test_browse_examined_cap_reports_truncated(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    for idx in range(20):
        (root / f"f{idx:02d}.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr(workspace_paths, "MAX_BROWSE_EXAMINED_ENTRIES", 5)

    result = browse_directories("", policy_profile="sandbox", workspace_root=root)

    assert result["truncated"] is True


def test_browse_symlink_escape_still_excluded(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    (root / "inside").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "escape-link").symlink_to(outside, target_is_directory=True)
    (root / "alias-link").symlink_to(root / "inside", target_is_directory=True)

    result = browse_directories("", policy_profile="sandbox", workspace_root=root)

    names = [entry["name"] for entry in result["entries"]]
    assert "inside" in names
    assert "alias-link" in names
    assert "escape-link" not in names


def test_restore_refusal_message_bounded_but_detection_whole(tmp_path: Path, monkeypatch) -> None:
    from server.http import app as http_app

    monkeypatch.setattr(http_app.api, "PROJECT_ROOT", tmp_path)
    for idx in range(50):
        (tmp_path / f".restore-staging-{idx:02d}").mkdir()

    with pytest.raises(RuntimeError, match="incomplete state restore") as caught:
        http_app._refuse_incomplete_restore()

    message = str(caught.value)
    assert "(+30 more)" in message
    assert len(message) < 2000


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def test_index_wide_tree_bounded_open_fds(tmp_path: Path, monkeypatch) -> None:
    # Review NO-GO on #672: the walk queue held one open fd per
    # pending directory and the scandir dup was never closed, so a
    # wide tree leaked/queued descriptors until EMFILE. Peak open
    # fds during indexing must stay near baseline however wide.
    if not Path("/proc/self/fd").exists():
        pytest.skip("/proc/self/fd недоступен.")
    root = tmp_path / "proj"
    root.mkdir()
    for idx in range(200):
        sub = root / f"d{idx:03d}"
        sub.mkdir()
        (sub / "a.py").write_text("x = 1\n", encoding="utf-8")
    baseline = _open_fd_count()
    peak = baseline
    dummy = DummyVectorIndex()
    real_upsert = dummy.upsert_text

    def tracking_upsert(*args, **kwargs):
        nonlocal peak
        peak = max(peak, _open_fd_count())
        return real_upsert(*args, **kwargs)

    dummy.upsert_text = tracking_upsert  # type: ignore[method-assign]
    monkeypatch.setattr(workspace_index, "VectorIndex", lambda *a, **k: dummy)
    result = index_workspace_root(
        root=root,
        vectors_db_path=root / "vectors.db",
        load_embeddings_settings=_load_settings,
        resolve_provider_api_key=lambda *a, **k: None,
        access=KeyAccessContext(principal_id="owner", owner_principal_id="owner"),
        index_enabled_env="INDEX_ENABLED_SLICE97",
        ignored_dirs={"venv", "__pycache__", ".git", "node_modules"},
        allowed_extensions={".py", ".md", ".txt"},
        max_file_bytes=1_000_000,
    )
    assert result["indexed_code"] == 200
    assert result["truncated"] is False
    assert result["errors"] == 0
    assert peak <= baseline + 8, f"peak fds {peak} vs baseline {baseline}"
    assert _open_fd_count() <= baseline + 2


def test_index_unreadable_dir_reports_partial(tmp_path: Path, monkeypatch) -> None:
    if os.geteuid() == 0:
        pytest.skip("root читает каталог без прав.")
    root = tmp_path / "proj"
    root.mkdir()
    (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
    locked = root / "locked"
    locked.mkdir()
    (locked / "hidden.py").write_text("x = 2\n", encoding="utf-8")
    locked.chmod(0)
    try:
        result, dummy = _index(root, monkeypatch)
    finally:
        locked.chmod(0o755)
    assert result["indexed_code"] == 1
    assert result["truncated"] is True
    assert result["errors"] >= 1
    assert not any("hidden.py" in path for path, _c, _n in dummy.upserted)


def test_index_missing_root_not_full_success(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "missing"
    result, dummy = _index(root, monkeypatch)
    assert result["ok"] is False
    assert result["truncated"] is True
    assert result["errors"] >= 1
    assert dummy.upserted == []


def test_index_errors_without_cap_not_cap_reached(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "missing"
    result, _dummy = _index(root, monkeypatch)
    assert result["ok"] is False
    assert result["truncated"] is True
    assert result["cap_reached"] is False
    assert result["errors"] >= 1


def test_index_cap_reached_flag_only_on_cap(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    for i in range(5):
        (root / f"f{i}.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(workspace_index, "MAX_INDEXED_FILES", 2)
    result, _dummy = _index(root, monkeypatch)
    assert result["ok"] is True
    assert result["truncated"] is True
    assert result["cap_reached"] is True
    assert result["errors"] == 0
