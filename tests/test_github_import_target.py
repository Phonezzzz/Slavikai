"""Containment contract for the github_import clone target.

The target must stay under ``<principal workspace>/github/<owner>/``
and a refusal must be side-effect free: no directory may be created
inside or outside the principal root before validation passes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from server.http.common.github_import import resolve_github_target


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/../evil",
        "https://github.com/./evil",
        "https://github.com/owner/.",
        "https://github.com/owner/..",
        # Stripping the .git suffix leaves a dot segment.
        "https://github.com/owner/..git",
        "https://github.com/owner/.git",
    ],
)
def test_dot_segments_refused_without_side_effects(tmp_path: Path, url: str) -> None:
    root = _root(tmp_path)
    with pytest.raises(ValueError):
        resolve_github_target(url, workspace_root=root)
    assert list(root.iterdir()) == []


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/" + "a" * 101 + "/repo",
        "https://github.com/owner/" + "b" * 101,
        "https://github.com/" + "a" * 300 + "/repo",
    ],
)
def test_overlong_segment_refused_without_side_effects(tmp_path: Path, url: str) -> None:
    root = _root(tmp_path)
    with pytest.raises(ValueError):
        resolve_github_target(url, workspace_root=root)
    assert list(root.iterdir()) == []


def test_segment_at_cap_accepted(tmp_path: Path) -> None:
    root = _root(tmp_path)
    owner = "a" * 100
    target, relative = resolve_github_target(
        f"https://github.com/{owner}/repo", workspace_root=root
    )
    assert relative == f"github/{owner}/repo"
    assert target == root / "github" / owner / "repo"


def test_symlinked_github_root_refused_without_outside_creation(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "github").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        resolve_github_target("https://github.com/owner/repo", workspace_root=root)
    assert list(outside.iterdir()) == []


def test_symlinked_owner_dir_refused_without_outside_creation(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    (root / "github").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "github" / "owner").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        resolve_github_target("https://github.com/owner/repo", workspace_root=root)
    assert list(outside.iterdir()) == []


def test_file_in_place_of_github_root_refused(tmp_path: Path) -> None:
    root = _root(tmp_path)
    (root / "github").write_text("not a dir", encoding="utf-8")
    with pytest.raises(ValueError):
        resolve_github_target("https://github.com/owner/repo", workspace_root=root)


def test_file_in_place_of_owner_dir_refused(tmp_path: Path) -> None:
    root = _root(tmp_path)
    (root / "github").mkdir()
    (root / "github" / "owner").write_text("not a dir", encoding="utf-8")
    with pytest.raises(ValueError):
        resolve_github_target("https://github.com/owner/repo", workspace_root=root)


def test_dangling_symlink_target_counts_as_taken(tmp_path: Path) -> None:
    root = _root(tmp_path)
    owner_dir = root / "github" / "owner"
    owner_dir.mkdir(parents=True)
    (owner_dir / "repo").symlink_to(tmp_path / "missing-target")
    target, relative = resolve_github_target("https://github.com/owner/repo", workspace_root=root)
    assert relative == "github/owner/repo-1"
    assert target == owner_dir / "repo-1"
    assert not target.is_symlink()


def test_existing_target_gets_suffix(tmp_path: Path) -> None:
    root = _root(tmp_path)
    (root / "github" / "owner" / "repo").mkdir(parents=True)
    _target, relative = resolve_github_target("https://github.com/owner/repo", workspace_root=root)
    assert relative == "github/owner/repo-1"


def test_legitimate_forms_still_resolve(tmp_path: Path) -> None:
    root = _root(tmp_path)
    for url, expected in [
        ("https://github.com/example/repo", "github/example/repo"),
        ("https://github.com/example/repo.git", "github/example/repo"),
        ("https://www.github.com/example/.github", "github/example/.github"),
        ("https://github.com/example/repo/tree/main", "github/example/repo"),
    ]:
        _target, relative = resolve_github_target(url, workspace_root=root)
        assert relative == expected
