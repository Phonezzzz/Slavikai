"""Тесты единой очереди: схема, ограничения и детерминированная проекция."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import yaml

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "team" / "queue.py"


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("team_queue", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


queue = _load_module()


def _data(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "version": 1,
        "mode": "active",
        "updated_at": "2026-12-05",
        "updated_by": "buffy",
        "policy": {"stall_after_hours": {"ready": 24}},
        "worktrees": {
            "Slavikai-rebuild": {
                "path": "/home/ki/Project/Slavikai-rebuild",
                "stream": "A",
                "approved": True,
            }
        },
        "tickets": [
            {
                "id": "E03-T10",
                "title": "ticket",
                "status": "in_review",
                "priority": 10,
                "depends_on": [],
                "worktree": "Slavikai-rebuild",
                "branch": "pr-e03-t10",
                "pr": 213,
                "blocker": None,
                "note": None,
            }
        ],
    }
    base.update(overrides)
    return base


def test_valid_queue_has_no_errors() -> None:
    assert queue.validate(_data()) == []


def test_duplicate_id_is_rejected() -> None:
    ticket = _data()["tickets"]
    assert isinstance(ticket, list)
    data = _data(tickets=[ticket[0], dict(ticket[0])])
    assert any("повторяющийся id" in error for error in queue.validate(data))


def test_dependency_cycle_is_rejected() -> None:
    first = {
        "id": "A",
        "title": "a",
        "status": "needs_refinement",
        "depends_on": ["B"],
    }
    second = {
        "id": "B",
        "title": "b",
        "status": "needs_refinement",
        "depends_on": ["A"],
    }
    errors = queue.validate(_data(tickets=[first, second]))
    assert any("цикл" in error for error in errors)


def test_two_active_tickets_on_one_worktree_are_rejected() -> None:
    tickets = [
        {
            "id": "A",
            "title": "a",
            "status": "in_progress",
            "worktree": "Slavikai-rebuild",
            "branch": "pr-a",
            "pr": 1,
            "note": None,
        },
        {
            "id": "B",
            "title": "b",
            "status": "in_review",
            "worktree": "Slavikai-rebuild",
            "branch": "pr-b",
            "pr": 2,
            "note": None,
        },
    ]
    errors = queue.validate(_data(tickets=tickets))
    assert any("уже занят" in error for error in errors)


def test_blocked_requires_reason_and_unblock() -> None:
    ticket = {
        "id": "A",
        "title": "a",
        "status": "blocked",
        "blocker": {"reason": "gate"},
    }
    errors = queue.validate(_data(tickets=[ticket]))
    assert any("reason и unblock" in error for error in errors)


def test_ready_requires_existing_package(tmp_path: Path) -> None:
    ticket = {
        "id": "A",
        "title": "a",
        "status": "ready",
        "priority": 1,
        "refinement": "docs/refinement/A.md",
    }
    errors = queue.validate(_data(tickets=[ticket]), root=tmp_path)
    assert any("нет файла пакета" in error for error in errors)


def test_paused_mode_requires_reason_and_resume(tmp_path: Path) -> None:
    errors = queue.validate(_data(mode="paused"), root=tmp_path)
    assert any("mode_reason" in error for error in errors)
    assert any("resume_requires" in error for error in errors)


def test_projection_is_deterministic_and_reports_warnings() -> None:
    data = _data(
        worktrees={
            "Slavikai-extra": {
                "path": "/tmp/extra",
                "stream": "X",
                "approved": False,
            }
        },
        tickets=[
            {
                "id": "E03-T10",
                "title": "ticket",
                "status": "in_review",
                "priority": 10,
                "worktree": "Slavikai-extra",
                "branch": "pr-e03-t10",
                "pr": 213,
            }
        ],
    )
    first = queue.render(data)
    assert first == queue.render(data)
    assert "отсутствует в закрытом списке" in first
    assert "#213" in first


def test_replace_block_keeps_surrounding_text() -> None:
    text = f"head\n{queue.BEGIN}\nold\n{queue.END}\ntail\n"
    replaced = queue.replace_block(text, "new")
    assert replaced == f"head\n{queue.BEGIN}\nnew\n{queue.END}\ntail\n"


def test_repository_queue_matches_state() -> None:
    repo_root = MODULE_PATH.parents[2]
    data = queue.load_queue(repo_root / "docs" / "team" / "queue.yaml")
    assert queue.validate(data, root=repo_root) == []
    state_text = (repo_root / "STATE.md").read_text(encoding="utf-8")
    expected = queue.replace_block(state_text, queue.render(data, root=repo_root))
    assert expected == state_text
    parsed = yaml.safe_load((repo_root / "docs" / "team" / "queue.yaml").read_text())
    assert parsed["version"] == 1


def test_unknown_status_is_rejected() -> None:
    ticket = {"id": "A", "title": "a", "status": "merged"}
    errors = queue.validate(_data(tickets=[ticket]))
    assert any("неизвестный status" in error for error in errors)
