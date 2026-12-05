"""Тесты единой очереди: схема, claim, ревизии, переходы и проекция."""

from __future__ import annotations

import copy
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "team" / "queue.py"
BASE_MAIN = "a" * 40
MERGE_SHA = "b" * 40


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("team_queue", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


queue = _load_module()


def _ticket(**overrides: object) -> dict[str, object]:
    ticket: dict[str, object] = {
        "id": "E03-T10",
        "title": "ticket",
        "status": "in_review",
        "priority": 10,
        "depends_on": [],
        "worktree": "Slavikai-rebuild",
        "branch": "pr-e03-t10",
        "pr": 213,
        "merged_sha": None,
        "refinement": None,
        "evidence": None,
        "claim": {
            "ref": "refs/heads/claims/E03-T10",
            "base_main": BASE_MAIN,
            "queue_revision": 1,
            "worktree": "Slavikai-rebuild",
            "branch": "pr-e03-t10",
            "by": "muse",
            "at": "2026-12-05T10:00:00+00:00",
        },
        "blocker": None,
        "note": None,
        "updated_by": "muse",
        "updated_at": "2026-12-05",
    }
    ticket.update(overrides)
    return ticket


def _data(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "version": 2,
        "revision": 2,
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
        "tickets": [_ticket()],
    }
    base.update(overrides)
    return base


def _ready(**overrides: object) -> dict[str, object]:
    return _ticket(
        id="E04-T02",
        status="ready",
        worktree=None,
        branch=None,
        pr=None,
        claim=None,
        refinement="docs/refinement/E04-T02.md",
        updated_by="buffy",
        **overrides,
    )


def test_valid_queue_has_no_errors() -> None:
    assert queue.validate(_data()) == []


def test_duplicate_id_is_rejected() -> None:
    tickets = _data()["tickets"]
    assert isinstance(tickets, list)
    data = _data(tickets=[tickets[0], dict(tickets[0])])
    assert any("повторяющийся id" in error for error in queue.validate(data))


def test_dependency_cycle_is_rejected() -> None:
    first = {
        "id": "A",
        "title": "a",
        "status": "needs_refinement",
        "depends_on": ["B"],
        "note": "x",
    }
    second = {
        "id": "B",
        "title": "b",
        "status": "needs_refinement",
        "depends_on": ["A"],
        "note": "x",
    }
    errors = queue.validate(_data(tickets=[first, second]))
    assert any("цикл" in error for error in errors)


def test_two_active_tickets_on_one_worktree_are_rejected() -> None:
    tickets = [
        _ticket(),
        _ticket(
            id="E05-T03",
            pr=217,
            branch="pr-e05-t03",
            claim={
                "ref": "refs/heads/claims/E05-T03",
                "base_main": BASE_MAIN,
                "queue_revision": 1,
                "worktree": "Slavikai-rebuild",
                "branch": "pr-e05-t03",
                "by": "muse",
                "at": "2026-12-05T10:00:00+00:00",
            },
        ),
    ]
    errors = queue.validate(_data(tickets=tickets))
    assert any("уже занят" in error for error in errors)


def test_blocked_requires_reason_and_unblock() -> None:
    ticket = _ticket(status="blocked", claim=None, blocker={"reason": "gate"})
    errors = queue.validate(_data(tickets=[ticket]))
    assert any("reason и unblock" in error for error in errors)


def test_ready_requires_existing_package(tmp_path: Path) -> None:
    errors = queue.validate(_data(tickets=[_ready()]), root=tmp_path)
    assert any("нет файла пакета" in error for error in errors)


def test_ready_with_open_dependency_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "docs" / "refinement").mkdir(parents=True)
    (tmp_path / "docs" / "refinement" / "E04-T02.md").write_text("pack")
    tickets = [_ready(depends_on=["E03-T10"]), _ticket(status="in_review")]
    errors = queue.validate(_data(tickets=tickets), root=tmp_path)
    assert any("незакрытых зависимостях" in error for error in errors)


def test_ready_with_blocker_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "docs" / "refinement").mkdir(parents=True)
    (tmp_path / "docs" / "refinement" / "E04-T02.md").write_text("pack")
    ticket = _ready(blocker={"reason": "r", "unblock": "u"})
    errors = queue.validate(_data(tickets=[ticket]), root=tmp_path)
    assert any("ready не может иметь blocker" in error for error in errors)


def test_done_requires_merge_sha() -> None:
    ticket = _ticket(status="done", claim=None, merged_sha=None, evidence="PR #213")
    errors = queue.validate(_data(tickets=[ticket]))
    assert any("merged_sha" in error for error in errors)


def test_done_rejects_placeholder_merge_sha() -> None:
    ticket = _ticket(status="done", claim=None, merged_sha="HEAD", evidence="PR #213")
    errors = queue.validate(_data(tickets=[ticket]))
    assert any("40 hex" in error for error in errors)


def test_done_evidence_must_name_pr_or_sha() -> None:
    ticket = _ticket(status="done", claim=None, merged_sha=MERGE_SHA, evidence="review clean")
    errors = queue.validate(_data(tickets=[ticket]))
    assert any("evidence должно ссылаться" in error for error in errors)


def test_in_review_requires_claim() -> None:
    ticket = _ticket(claim=None)
    errors = queue.validate(_data(tickets=[ticket]))
    assert any("требует claim" in error for error in errors)


def test_claim_must_be_based_on_older_revision() -> None:
    ticket = _ticket(
        claim={
            "ref": "refs/heads/claims/E03-T10",
            "base_main": BASE_MAIN,
            "queue_revision": 5,
            "worktree": "Slavikai-rebuild",
            "branch": "pr-e03-t10",
            "by": "muse",
            "at": "2026-12-05T10:00:00+00:00",
        }
    )
    errors = queue.validate(_data(tickets=[ticket]))
    assert any("устаревшей базе" in error for error in errors)


def test_claim_ref_must_match_ticket() -> None:
    ticket = _ticket(
        claim={
            "ref": "refs/heads/claims/OTHER",
            "base_main": BASE_MAIN,
            "queue_revision": 1,
            "worktree": "Slavikai-rebuild",
            "branch": "pr-e03-t10",
            "by": "muse",
            "at": "2026-12-05T10:00:00+00:00",
        }
    )
    errors = queue.validate(_data(tickets=[ticket]))
    assert any("claim.ref" in error for error in errors)


def test_legacy_active_ticket_without_claim_is_accepted() -> None:
    ticket = _ticket(claim=None, claim_legacy=True)
    assert queue.validate(_data(tickets=[ticket])) == []


def test_legacy_flag_cannot_be_set_on_new_start() -> None:
    before = _data(tickets=[_ready()])
    after = copy.deepcopy(before)
    entry = after["tickets"][0]  # type: ignore[index]
    entry.update(
        {
            "status": "in_progress",
            "worktree": "Slavikai-rebuild",
            "branch": "pr-e04-t02",
            "claim": None,
            "claim_legacy": True,
            "updated_by": "muse",
            "updated_at": "2026-12-06",
        }
    )
    after["revision"] = 2
    after["updated_by"] = "muse"
    after["updated_at"] = "2026-12-06"
    errors = queue.validate_transitions(before, after)
    assert any("старт без claim" in error for error in errors)
    assert any("claim_legacy нельзя выставлять" in error for error in errors)


def test_revision_must_increment_by_one() -> None:
    before = _data(revision=4)
    after = copy.deepcopy(before)
    after["revision"] = 7
    after["tickets"][0]["note"] = "changed"  # type: ignore[index]
    after["tickets"][0]["updated_at"] = "2026-12-06"  # type: ignore[index]
    errors = queue.validate_transitions(before, after)
    assert any("ожидалось 5" in error for error in errors)


def test_transition_ready_to_done_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "docs" / "refinement").mkdir(parents=True)
    (tmp_path / "docs" / "refinement" / "E04-T02.md").write_text("pack")
    before = _data(tickets=[_ready()], revision=1)
    after = copy.deepcopy(before)
    after["revision"] = 2
    after["updated_by"] = "muse"
    entry = after["tickets"][0]  # type: ignore[index]
    entry.update(
        {
            "status": "done",
            "pr": 220,
            "merged_sha": MERGE_SHA,
            "evidence": "PR #220",
            "updated_by": "muse",
            "updated_at": "2026-12-06",
        }
    )
    errors = queue.validate_transitions(before, after)
    assert any("недопустим" in error for error in errors)


def test_field_ownership_is_enforced() -> None:
    before = _data()
    after = copy.deepcopy(before)
    after["revision"] = 3
    after["updated_by"] = "buffy"
    entry = after["tickets"][0]  # type: ignore[index]
    entry.update({"merged_sha": MERGE_SHA, "updated_by": "buffy", "updated_at": "2026-12-06"})
    errors = queue.validate_transitions(before, after)
    assert any("не принадлежит роли buffy" in error for error in errors)


def test_unapproved_worktree_is_an_error_not_a_warning() -> None:
    data = _data(
        worktrees={
            "Slavikai-extra": {
                "path": "/tmp/extra",
                "stream": "X",
                "approved": False,
            }
        },
        tickets=[_ticket(worktree="Slavikai-extra")],
    )
    errors = queue.validate(data)
    assert any("не разрешён" in error for error in errors)
    blocked = _ticket(status="blocked", worktree="Slavikai-extra", claim=None)
    blocked["blocker"] = {"reason": "r", "unblock": "u"}
    worktrees = {"Slavikai-extra": {"path": "/tmp/extra", "stream": "X", "approved": False}}
    assert queue.validate(_data(worktrees=worktrees, tickets=[blocked])) == []
    done = _ticket(
        status="done",
        worktree="Slavikai-extra",
        claim=None,
        merged_sha=MERGE_SHA,
        evidence="PR #213",
    )
    assert queue.validate(_data(worktrees=worktrees, tickets=[done])) == []


def test_claim_writes_claim_file_and_bumps_revision(tmp_path: Path) -> None:
    (tmp_path / "docs" / "refinement").mkdir(parents=True)
    (tmp_path / "docs" / "refinement" / "E04-T02.md").write_text("pack")
    data = _data(tickets=[_ready()], revision=1)
    new_data, record = queue.claim_plan(
        data,
        "E04-T02",
        "Slavikai-rebuild",
        "pr-e04-t02",
        BASE_MAIN,
        root=tmp_path,
    )
    assert record["ref"] == "refs/heads/claims/E04-T02"
    assert record["queue_revision"] == 1
    entry = new_data["tickets"][0]
    assert entry["status"] == "in_progress"
    assert entry["claim"]["base_main"] == BASE_MAIN
    assert new_data["revision"] == 2
    assert queue.validate(new_data, root=tmp_path) == []
    assert queue.validate_transitions(data, new_data, root=tmp_path) == []


def test_claim_refuses_busy_worktree(tmp_path: Path) -> None:
    (tmp_path / "docs" / "refinement").mkdir(parents=True)
    (tmp_path / "docs" / "refinement" / "E04-T02.md").write_text("pack")
    data = _data(tickets=[_ready(), _ticket()], revision=3)
    with pytest.raises(queue.QueueError, match="уже занят"):
        queue.claim_plan(
            data, "E04-T02", "Slavikai-rebuild", "pr-e04-t02", BASE_MAIN, root=tmp_path
        )


def test_claim_refuses_while_paused(tmp_path: Path) -> None:
    (tmp_path / "docs" / "refinement").mkdir(parents=True)
    (tmp_path / "docs" / "refinement" / "E04-T02.md").write_text("pack")
    data = _data(
        tickets=[_ready()],
        mode="paused",
        mode_reason="pause",
        resume_requires="owner",
    )
    with pytest.raises(queue.QueueError, match="режим не active"):
        queue.claim_plan(
            data, "E04-T02", "Slavikai-rebuild", "pr-e04-t02", BASE_MAIN, root=tmp_path
        )


def test_close_requires_review_state_and_merge_sha() -> None:
    data = _data(tickets=[_ticket()], revision=4)
    closed = queue.close_plan(data, "E03-T10", 213, MERGE_SHA, f"PR #213 merged, {MERGE_SHA}")
    entry = closed["tickets"][0]
    assert entry["status"] == "done"
    assert entry["claim"] is None
    assert closed["revision"] == 5
    assert queue.validate(closed) == []
    with pytest.raises(queue.QueueError, match="ожидался in_review"):
        queue.close_plan(closed, "E03-T10", 213, MERGE_SHA, "PR #213")
    with pytest.raises(queue.QueueError, match="40-hex"):
        queue.close_plan(data, "E03-T10", 213, "deadbeef", "PR #213")


def test_close_rejects_evidence_without_reference() -> None:
    data = _data(tickets=[_ticket()], revision=4)
    with pytest.raises(queue.QueueError, match="evidence"):
        queue.close_plan(data, "E03-T10", 213, MERGE_SHA, "всё зелёное")


def test_release_clears_claim_and_records_reason() -> None:
    data = _data(tickets=[_ticket()], revision=4)
    released = queue.release_plan(data, "E03-T10", "ready", "пакет устарел")
    entry = released["tickets"][0]
    assert entry["status"] == "ready"
    assert entry["claim"] is None
    assert entry["note"] == "пакет устарел"
    assert entry["refinement"] is None  # ready без пакета не пройдёт проверку


def test_projection_shows_blocker_of_waiting_ticket() -> None:
    data = _data(
        tickets=[
            _ticket(
                status="needs_refinement",
                worktree=None,
                branch=None,
                pr=None,
                claim=None,
                blocker={"reason": "ждём TD", "gate": "Q1", "unblock": "решение TD", "owner": "td"},
                note="открыт вопрос Q1",
            )
        ]
    )
    text = queue.render(data)
    assert "ждём TD" in text
    assert "Q1" in text
    assert "решение TD" in text
    assert text == queue.render(data)
    assert queue.validate(data) == []


def test_replace_block_keeps_surrounding_text() -> None:
    text = f"head\n{queue.BEGIN}\nold\n{queue.END}\ntail\n"
    replaced = queue.replace_block(text, "new")
    assert replaced == f"head\n{queue.BEGIN}\nnew\n{queue.END}\ntail\n"


def test_repository_queue_matches_state() -> None:
    repo_root = MODULE_PATH.parents[2]
    data = queue.load_queue(repo_root / "docs" / "team" / "queue.yaml")
    assert queue.validate(data, root=repo_root) == []
    state_text = (repo_root / "STATE.md").read_text(encoding="utf-8")
    assert queue.projection_errors(data, state_text) == []
    parsed = yaml.safe_load((repo_root / "docs" / "team" / "queue.yaml").read_text())
    assert parsed["version"] == 2


def test_state_names_the_real_check_and_metrics_use_real_sources() -> None:
    repo_root = MODULE_PATH.parents[2]
    state = (repo_root / "STATE.md").read_text(encoding="utf-8")
    assert "queue-check" in state
    assert "check-contracts" not in state
    team = (repo_root / "docs" / "team" / "TEAM.md").read_text(encoding="utf-8")
    assert "ready_at" not in team
    assert "owner_decisions" not in team
    assert "git log" in team


def test_rollout_keeps_pause_and_defines_full_rollback() -> None:
    repo_root = MODULE_PATH.parents[2]
    rollout = (repo_root / "docs" / "team" / "rollout.md").read_text(encoding="utf-8")
    team = (repo_root / "docs" / "team" / "TEAM.md").read_text(encoding="utf-8")
    for text in (rollout, team):
        assert "revert -m 1" in text
        assert "queue-check" in text
    assert "prompts-<date>" in rollout


def test_dot_prompt_has_one_publication_path() -> None:
    repo_root = MODULE_PATH.parents[2]
    dot = (repo_root / "docs" / "team" / "prompts" / "dot.md").read_text(encoding="utf-8")
    assert "docs-only" in dot
    assert "audit/<date>-<slug>" in dot
    assert "Не выполнять merge, rebase, push, не создавать ветки и worktree" not in dot


def test_unknown_status_is_rejected() -> None:
    ticket = _ticket(status="merged")
    errors = queue.validate(_data(tickets=[ticket]))
    assert any("неизвестный status" in error for error in errors)


GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=repo, check=False, capture_output=True, text=True, env=GIT_ENV
    )


def _commit(repo: Path, message: str) -> None:
    result = _git(repo, "commit", "-m", message)
    assert result.returncode == 0, result.stderr


def test_second_claim_ref_push_is_rejected(tmp_path: Path) -> None:
    """Гонка двух claim решается сервером: второй push того же ref не проходит."""
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    assert _git(tmp_path, "init", "--bare", "-b", "main", str(origin)).returncode == 0
    assert _git(tmp_path, "init", "-b", "main", str(work)).returncode == 0
    (work / "f.txt").write_text("base")
    assert _git(work, "add", "f.txt").returncode == 0
    _commit(work, "base")
    assert _git(work, "remote", "add", "origin", str(origin)).returncode == 0
    assert _git(work, "push", "origin", "main").returncode == 0

    (work / "claim.txt").write_text("first")
    assert _git(work, "add", "claim.txt").returncode == 0
    _commit(work, "claim")
    first = _git(work, "push", "origin", "HEAD:refs/heads/claims/E04-T02")
    assert first.returncode == 0, first.stderr

    assert _git(work, "checkout", "-B", "other", "origin/main").returncode == 0
    (work / "claim.txt").write_text("second")
    assert _git(work, "add", "claim.txt").returncode == 0
    _commit(work, "rival")
    second = _git(work, "push", "origin", "HEAD:refs/heads/claims/E04-T02")
    assert second.returncode != 0
    assert "fast-forward" in second.stderr or "rejected" in second.stderr


def test_verify_claims_checks_remote_ref_and_record(tmp_path: Path) -> None:
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    assert _git(tmp_path, "init", "--bare", "-b", "main", str(origin)).returncode == 0
    assert _git(tmp_path, "init", "-b", "main", str(work)).returncode == 0
    claims = work / "docs" / "team" / "claims"
    claims.mkdir(parents=True)
    record = {
        "ticket": "E04-T02",
        "ref": "refs/heads/claims/E04-T02",
        "base_main": BASE_MAIN,
        "queue_revision": 1,
        "worktree": "Slavikai-rebuild",
        "branch": "pr-e04-t02",
        "by": "muse",
        "at": "2026-12-05T10:00:00+00:00",
    }
    (claims / "E04-T02.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
    assert _git(work, "add", ".").returncode == 0
    _commit(work, "claim")
    push = _git(work, "push", str(origin), "HEAD:refs/heads/claims/E04-T02")
    assert push.returncode == 0, push.stderr

    data = _data(
        tickets=[
            _ticket(
                id="E04-T02",
                pr=221,
                branch="pr-e04-t02",
                claim=dict(record) | {"ref": "refs/heads/claims/E04-T02"},
            )
        ]
    )
    assert queue.verify_claims(data, root=work, remote=str(origin)) == []

    stale = copy.deepcopy(data)
    stale["tickets"][0]["claim"]["queue_revision"] = 9  # type: ignore[index]
    errors = queue.verify_claims(stale, root=work, remote=str(origin))
    assert any("queue_revision" in error for error in errors)

    missing = _data()  # тикет с claim на ref, которого нет на remote
    errors = queue.verify_claims(missing, root=work, remote=str(origin))
    assert any("отсутствует" in error for error in errors)
