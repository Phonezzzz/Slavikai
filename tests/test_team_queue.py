"""Тесты единой очереди: CAS на выделенной ветке, claim, закрытие, split проверок."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "team" / "queue.py"
QUEUE_REF = "refs/heads/governance/queue"
OWNER = "Phonezzzz"
SHA_A = "a" * 40
SHA_B = "b" * 40


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("team_queue_under_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


queue = _load_module()


def _git(cwd: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, check=False, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {result.stderr}")
    return result.stdout.strip()


def _ticket(ticket_id: str, **overrides: Any) -> dict[str, Any]:
    ticket: dict[str, Any] = {
        "id": ticket_id,
        "title": f"ticket {ticket_id}",
        "status": "ready",
        "priority": 10,
        "depends_on": [],
        "worktree": None,
        "branch": None,
        "pr": None,
        "merged_sha": None,
        "refinement": "docs/refinement/README.md",
        "evidence": None,
        "claim": None,
        "blocker": None,
        "note": None,
        "updated_by": "buffy",
        "updated_at": "2026-12-05",
    }
    ticket.update(overrides)
    return ticket


def _queue_data(tickets: list[dict[str, Any]], **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "version": 2,
        "revision": 1,
        "mode": "active",
        "updated_at": "2026-12-05",
        "updated_by": "buffy",
        "policy": {"stall_after_hours": {"ready": 24}},
        "worktrees": {
            "W1": {"path": "/tmp/w1", "stream": "A", "approved": True},
            "W2": {"path": "/tmp/w2", "stream": "A", "approved": True},
        },
        "tickets": tickets,
    }
    data.update(overrides)
    return data


def _claim_record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "base_main": SHA_A,
        "queue_revision": 1,
        "worktree": "W1",
        "branch": "pr-t1",
        "by": "muse",
        "at": "2026-12-05T10:00:00+00:00",
    }
    record.update(overrides)
    return record


def _active_ticket(ticket_id: str = "T1", **overrides: Any) -> dict[str, Any]:
    return _ticket(
        ticket_id,
        status="in_review",
        worktree="W1",
        branch="pr-t1",
        pr=101,
        claim=_claim_record(),
        updated_by="muse",
        updated_at="2026-12-05T10:00:00+00:00",
        **overrides,
    )


# ---------------------------------------------------------------- schema unit tests


def test_valid_queue_has_no_errors() -> None:
    assert queue.validate(_queue_data([_ticket("T1")])) == []


def test_duplicate_id_is_rejected() -> None:
    data = _queue_data([_ticket("T1"), _ticket("T1")])
    assert any("повторяющийся id" in error for error in queue.validate(data))


def test_dependency_cycle_is_rejected() -> None:
    first = _ticket("A", status="needs_refinement", depends_on=["B"], note="x")
    second = _ticket("B", status="needs_refinement", depends_on=["A"], note="x")
    errors = queue.validate(_queue_data([first, second]))
    assert any("цикл зависимостей" in error for error in errors)


def test_two_active_tickets_on_one_worktree_are_rejected() -> None:
    errors = queue.validate(_queue_data([_active_ticket("T1"), _active_ticket("T2")]))
    assert any("уже занят" in error for error in errors)


def test_ready_with_open_dependency_is_rejected() -> None:
    data = _queue_data([_ticket("T1", depends_on=["T2"]), _ticket("T2")])
    errors = queue.validate(data)
    assert any("незакрытых зависимостях T2" in error for error in errors)


def test_ready_with_blocker_is_rejected() -> None:
    blocked = _ticket("T1", blocker={"reason": "x", "unblock": "y"})
    errors = queue.validate(_queue_data([blocked]))
    assert any("ready не может иметь blocker" in error for error in errors)


def test_done_requires_real_merge_sha_and_evidence() -> None:
    done = _ticket(
        "T1",
        status="done",
        pr=101,
        merged_sha="not-a-sha",
        evidence="PR #101",
        updated_by="muse",
    )
    errors = queue.validate(_queue_data([done]))
    assert any("точный merged_sha" in error for error in errors)

    bad_evidence = dict(done, merged_sha=SHA_A, evidence="tests passed")
    errors = queue.validate(_queue_data([bad_evidence]))
    assert any("evidence должно ссылаться" in error for error in errors)


def test_claim_must_be_based_on_older_revision() -> None:
    ticket = _active_ticket()
    ticket["claim"]["queue_revision"] = 5
    errors = queue.validate(_queue_data([ticket], revision=5))
    assert any("устаревшей базе" in error for error in errors)


def test_revision_must_increment_by_one_only_for_queue_change() -> None:
    previous = _queue_data([_ticket("T1")], revision=3)
    same = _queue_data([_ticket("T1")], revision=3)
    assert any(
        "revision: ожидалось 4" in error for error in queue.validate_transitions(previous, same)
    )
    bumped = _queue_data([_ticket("T1")], revision=4)
    assert queue.validate_transitions(previous, bumped) == []


def test_mode_change_requires_verified_owner_order() -> None:
    previous = _queue_data([_ticket("T1")], revision=1)
    unverified = _queue_data(
        [_ticket("T1")],
        revision=2,
        mode="paused",
        mode_reason="owner order",
        resume_requires="owner decision",
        updated_by="owner",
    )
    assert any("mode_order" in error for error in queue.validate_transitions(previous, unverified))
    verified = dict(
        unverified,
        mode_order={"url": "https://api.github.com/x", "author": OWNER, "verified_at": "now"},
    )
    assert queue.validate_transitions(previous, verified) == []


def test_updated_by_does_not_grant_field_ownership() -> None:
    previous = _queue_data([_ticket("T1")], revision=1)
    changed = _queue_data(
        [_ticket("T1", priority=99, updated_by="dot", updated_at="2026-12-05T11:00:00+00:00")],
        revision=2,
        updated_by="dot",
    )
    assert queue.validate_transitions(previous, changed) == []


# ---------------------------------------------------------------- real-git stand


@dataclass
class Stand:
    origin: Path
    work: Path
    main_sha: str


def _stand(tmp_path: Path, data: dict[str, Any]) -> Stand:
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "--bare", "-q", str(origin))
    work = tmp_path / "work"
    _git(tmp_path, "init", "-q", "-b", "main", str(work))
    _git(work, "config", "user.email", "stand@example.com")
    _git(work, "config", "user.name", "stand")
    (work / "README.md").write_text("main\n", encoding="utf-8")
    target = work / "docs" / "refinement" / "README.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# refinement packages\n", encoding="utf-8")
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "-m", "base")
    main_sha = _git(work, "rev-parse", "HEAD")
    _git(work, "remote", "add", "origin", str(origin))
    _git(work, "push", "-q", "origin", "main")

    _git(work, "checkout", "-q", "--orphan", "queue")
    _git(work, "rm", "-rf", "-q", ".")
    queue_path = work / "docs" / "team" / "queue.yaml"
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    _git(work, "add", "docs/team/queue.yaml")
    _git(work, "commit", "-q", "-m", "queue init")
    _git(work, "push", "-q", "origin", f"HEAD:{QUEUE_REF}")
    _git(work, "checkout", "-q", "main")
    _git(work, "branch", "-D", "queue")
    return Stand(origin=origin, work=work, main_sha=main_sha)


def _cli(
    stand: Stand, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        str(MODULE_PATH),
        *args,
        "--root",
        str(stand.work),
        "--remote",
        str(stand.origin),
        "--ref",
        QUEUE_REF,
    ]
    return subprocess.run(
        command,
        cwd=stand.work,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **(env or {})},
    )


def _remote_queue(stand: Stand) -> tuple[dict[str, Any], str]:
    _git(stand.work, "fetch", "-q", str(stand.origin), QUEUE_REF)
    commit = _git(stand.work, "rev-parse", "FETCH_HEAD")
    shown = _git(stand.work, "show", f"{commit}:docs/team/queue.yaml")
    return dict(yaml.safe_load(shown)), commit


def _remote_heads(stand: Stand) -> set[str]:
    return {
        line.split()[1]
        for line in _git(stand.work, "ls-remote", "--heads", str(stand.origin)).splitlines()
    }


def _order_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    author: str = OWNER,
    body: str = "[QUEUE-PAUSE] order",
) -> None:
    path = tmp_path / "order.json"
    path.write_text(
        json.dumps({"repo_owner": OWNER, "author": author, "body": body}), encoding="utf-8"
    )
    monkeypatch.setenv("SLAVIK_QUEUE_ORDER_FIXTURE", str(path))


def _pr_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    merged: bool = True,
    head_sha: str = SHA_A,
    body: str = "",
    base_ref: str = "main",
) -> None:
    path = tmp_path / "pr.json"
    path.write_text(
        json.dumps(
            {
                "merged": merged,
                "head_sha": head_sha,
                "merge_commit_sha": None,
                "base": {"ref": base_ref},
                "body": body,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SLAVIK_QUEUE_PR_FIXTURE", str(path))


def test_claim_reserves_ticket_and_worktree_in_one_queue_commit(tmp_path: Path) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1"), _ticket("T2")]))
    before, tip = _remote_queue(stand)
    assert (stand.work / "docs" / "team" / "queue.yaml").exists() is False

    result = _cli(
        stand,
        "claim",
        "T1",
        "--worktree",
        "W1",
        "--branch",
        "pr-t1",
        "--base-main",
        stand.main_sha,
    )
    assert result.returncode == 0, result.stderr
    after, new_tip = _remote_queue(stand)
    assert new_tip != tip
    ticket = next(item for item in after["tickets"] if item["id"] == "T1")
    assert ticket["status"] == "in_progress"
    assert ticket["worktree"] == "W1"
    assert ticket["claim"]["worktree"] == "W1"
    assert ticket["claim"]["queue_revision"] == before["revision"]
    assert after["revision"] == before["revision"] + 1
    assert "состояние перечитано" in result.stdout


def test_second_claim_same_ticket_is_rejected(tmp_path: Path) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1")]))
    first = _cli(
        stand, "claim", "T1", "--worktree", "W1", "--branch", "pr-t1", "--base-main", stand.main_sha
    )
    assert first.returncode == 0, first.stderr
    before, tip = _remote_queue(stand)
    second = _cli(
        stand,
        "claim",
        "T1",
        "--worktree",
        "W1",
        "--branch",
        "pr-t1b",
        "--base-main",
        stand.main_sha,
    )
    assert second.returncode != 0
    after, new_tip = _remote_queue(stand)
    assert new_tip == tip
    assert after == before
    assert "только из ready" in second.stderr


def test_second_claim_same_worktree_is_rejected(tmp_path: Path) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1"), _ticket("T2")]))
    assert (
        _cli(
            stand,
            "claim",
            "T1",
            "--worktree",
            "W1",
            "--branch",
            "pr-t1",
            "--base-main",
            stand.main_sha,
        ).returncode
        == 0
    )
    before, tip = _remote_queue(stand)
    second = _cli(
        stand, "claim", "T2", "--worktree", "W1", "--branch", "pr-t2", "--base-main", stand.main_sha
    )
    assert second.returncode != 0
    after, new_tip = _remote_queue(stand)
    assert new_tip == tip and after == before
    assert "уже занят тикетом T1" in second.stderr


def test_pause_between_read_and_write_rejects_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1")]))
    _, read_tip = _remote_queue(stand)
    _order_fixture(tmp_path, monkeypatch)
    paused = _cli(
        stand, "mode", "--pause", "--order", "https://api.github.com/order", "--reason", "hold"
    )
    assert paused.returncode == 0, paused.stderr
    _, paused_tip = _remote_queue(stand)
    assert paused_tip != read_tip

    stale = _cli(
        stand,
        "claim",
        "T1",
        "--worktree",
        "W1",
        "--branch",
        "pr-t1",
        "--base-main",
        stand.main_sha,
        "--expect-commit",
        read_tip,
    )
    assert stale.returncode == 2
    assert "очередь уже изменена" in stale.stderr
    _, after_stale = _remote_queue(stand)
    assert after_stale == paused_tip

    fresh = _cli(
        stand, "claim", "T1", "--worktree", "W1", "--branch", "pr-t1", "--base-main", stand.main_sha
    )
    assert fresh.returncode == 1
    assert "режим не active" in fresh.stderr


def test_pause_requires_verified_owner_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1")]))
    _order_fixture(tmp_path, monkeypatch, author="muse")
    denied = _cli(
        stand, "mode", "--pause", "--order", "https://api.github.com/order", "--reason", "hold"
    )
    assert denied.returncode == 4
    assert "должен подтвердить Owner" in denied.stderr

    _order_fixture(tmp_path, monkeypatch)
    allowed = _cli(
        stand, "mode", "--pause", "--order", "https://api.github.com/order2", "--reason", "hold"
    )
    assert allowed.returncode == 0, allowed.stderr
    data, _ = _remote_queue(stand)
    assert data["mode"] == "paused"
    assert data["mode_order"]["author"] == OWNER


def test_pause_from_explicit_null_resume_requires_survives_pause_resume_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Регрессия #225: pause из rev 6 (resume_requires: null) не должен падать.

    Старт с явным null, pause -> resume -> pause на изолированной очереди:
    revision +1 на каждом шаге, тикеты/claims не меняются, отказ для
    неавторизованного распоряжения сохраняется.
    """
    stand = _stand(
        tmp_path,
        _queue_data([_ticket("T1"), _ticket("T2", priority=20)], resume_requires=None),
    )
    # Claim T1, чтобы проверить, что claims переживают смену режима.
    assert (
        _cli(
            stand,
            "claim",
            "T1",
            "--worktree",
            "W1",
            "--branch",
            "pr-t1",
            "--base-main",
            stand.main_sha,
        ).returncode
        == 0
    )
    before, tip = _remote_queue(stand)
    snapshot = before["tickets"]

    # Отказ для неавторизованного распоряжения (до первого pause).
    _order_fixture(tmp_path, monkeypatch, author="muse")
    denied = _cli(
        stand, "mode", "--pause", "--order", "https://api.github.com/order", "--reason", "hold"
    )
    assert denied.returncode == 4
    assert "должен подтвердить Owner" in denied.stderr
    data, tip_after_denied = _remote_queue(stand)
    assert tip_after_denied == tip
    assert data == before

    # Pause 1 из явного null.
    _order_fixture(tmp_path, monkeypatch)
    paused = _cli(
        stand, "mode", "--pause", "--order", "https://api.github.com/order", "--reason", "audit"
    )
    assert paused.returncode == 0, paused.stderr
    data, tip = _remote_queue(stand)
    assert data["mode"] == "paused"
    assert data["mode_reason"] == "audit"
    assert data["resume_requires"] == queue.DEFAULT_RESUME_REQUIRES
    assert data["revision"] == before["revision"] + 1
    assert data["tickets"] == snapshot

    # Resume.
    _order_fixture(tmp_path, monkeypatch, body="[QUEUE-RESUME] audit complete")
    resumed = _cli(stand, "mode", "--resume", "--order", "https://api.github.com/order-resume")
    assert resumed.returncode == 0, resumed.stderr
    data, tip = _remote_queue(stand)
    assert data["mode"] == "active"
    assert data["revision"] == before["revision"] + 2
    assert data["tickets"] == snapshot

    # Pause 2: снова из состояния после resume.
    _order_fixture(tmp_path, monkeypatch)
    paused_again = _cli(
        stand,
        "mode",
        "--pause",
        "--order",
        "https://api.github.com/order2",
        "--reason",
        "audit again",
    )
    assert paused_again.returncode == 0, paused_again.stderr
    data, _ = _remote_queue(stand)
    assert data["mode"] == "paused"
    assert data["resume_requires"] == queue.DEFAULT_RESUME_REQUIRES
    assert data["revision"] == before["revision"] + 3
    assert data["tickets"] == snapshot


def test_mode_change_without_order_fails_check(tmp_path: Path) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1")]))
    data, tip = _remote_queue(stand)
    changed = dict(
        data,
        revision=2,
        mode="paused",
        mode_reason="manual",
        resume_requires="owner",
        updated_by="owner",
    )
    queue.cas_write(stand.work, changed, tip, "manual pause", str(stand.origin), QUEUE_REF)
    result = _cli(stand, "check", "--since-previous")
    assert result.returncode == 1
    assert "mode_order" in result.stderr


def test_normal_check_does_not_require_revision_bump(tmp_path: Path) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1")]))
    result = _cli(stand, "check")
    assert result.returncode == 0, result.stderr
    makefile = stand.work / "README.md"  # stand has no Makefile; project Makefile is checked below
    assert makefile.exists()
    project_makefile = (MODULE_PATH.parents[2] / "Makefile").read_text(encoding="utf-8")
    check_line = next(line for line in project_makefile.splitlines() if line.startswith("check:"))
    assert "queue-check" not in check_line
    assert "queue-check:" in project_makefile


def test_queue_commit_requires_revision_bump(tmp_path: Path) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1")]))
    data, tip = _remote_queue(stand)
    queue.cas_write(stand.work, dict(data), tip, "no-op", str(stand.origin), QUEUE_REF)
    result = _cli(stand, "check", "--since-previous")
    assert result.returncode == 1
    assert "revision: ожидалось 2" in result.stderr


def test_close_full_scope_without_close_pr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1"), _ticket("T2", priority=20)]))
    assert (
        _cli(
            stand,
            "claim",
            "T1",
            "--worktree",
            "W1",
            "--branch",
            "pr-t1",
            "--base-main",
            stand.main_sha,
        ).returncode
        == 0
    )
    assert _cli(stand, "review", "T1", "--pr", "101").returncode == 0
    _pr_fixture(tmp_path, monkeypatch, head_sha=SHA_A, body="<!-- queue-scope: slice-a,slice-b -->")

    result = _cli(stand, "close", "T1", "--pr", "101", "--sha", SHA_A)
    assert result.returncode == 0, result.stderr
    data, _ = _remote_queue(stand)
    ticket = next(item for item in data["tickets"] if item["id"] == "T1")
    assert ticket["status"] == "done"
    assert ticket["merged_sha"] == SHA_A
    assert ticket["claim"] is None
    assert "следующие READY: T2" in result.stdout
    assert _remote_heads(stand) == {"refs/heads/main", QUEUE_REF}


def test_close_partial_scope_does_not_close_ticket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1", scope=["slice-a", "slice-b"])]))
    assert (
        _cli(
            stand,
            "claim",
            "T1",
            "--worktree",
            "W1",
            "--branch",
            "pr-t1",
            "--base-main",
            stand.main_sha,
        ).returncode
        == 0
    )
    assert _cli(stand, "review", "T1", "--pr", "101").returncode == 0
    _, tip = _remote_queue(stand)
    _pr_fixture(tmp_path, monkeypatch, head_sha=SHA_A, body="<!-- queue-scope: slice-a -->")

    result = _cli(stand, "close", "T1", "--pr", "101", "--sha", SHA_A)
    assert result.returncode == 3
    assert "нет срезов: slice-b" in result.stderr
    data, new_tip = _remote_queue(stand)
    assert new_tip == tip
    ticket = next(item for item in data["tickets"] if item["id"] == "T1")
    assert ticket["status"] == "in_review"


def test_close_rejects_unmerged_or_wrong_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1")]))
    assert (
        _cli(
            stand,
            "claim",
            "T1",
            "--worktree",
            "W1",
            "--branch",
            "pr-t1",
            "--base-main",
            stand.main_sha,
        ).returncode
        == 0
    )
    assert _cli(stand, "review", "T1", "--pr", "101").returncode == 0

    _pr_fixture(tmp_path, monkeypatch, merged=False, head_sha=SHA_A)
    unmerged = _cli(stand, "close", "T1", "--pr", "101", "--sha", SHA_A)
    assert unmerged.returncode == 1
    assert "не влит" in unmerged.stderr

    _pr_fixture(tmp_path, monkeypatch, merged=True, head_sha=SHA_A)
    wrong_sha = _cli(stand, "close", "T1", "--pr", "101", "--sha", SHA_B)
    assert wrong_sha.returncode == 1
    assert "не совпадает" in wrong_sha.stderr


def test_rollback_restores_pre_220_tree_after_fast_forward(tmp_path: Path) -> None:
    repo = tmp_path / "rollback"
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    _git(repo, "config", "user.email", "stand@example.com")
    _git(repo, "config", "user.name", "stand")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")

    _git(repo, "checkout", "-q", "-b", "pr219")
    (repo / "docs").mkdir()
    (repo / "docs" / "219.txt").write_text("#219\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "#219")
    sha219 = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--ff-only", "pr219")
    _git(repo, "checkout", "-q", "-b", "pr220")
    (repo / "docs" / "team").mkdir(parents=True)
    (repo / "docs" / "team" / "queue.yaml").write_text("version: 2\n", encoding="utf-8")
    (repo / "AGENTS.md").write_text("governance\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "#220 part 1")
    (repo / "docs" / "team" / "rollout.md").write_text("rollout\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "#220 part 2")
    sha220 = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--ff-only", "pr220")
    assert _git(repo, "rev-parse", "HEAD") == sha220

    diff = subprocess.run(
        ["git", "diff", "--binary", sha220, sha219],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    apply = subprocess.run(
        ["git", "apply", "--index", "-"], cwd=repo, input=diff, text=True, capture_output=True
    )
    assert apply.returncode == 0, apply.stderr
    _git(repo, "commit", "-q", "-m", "Revert #220: restore #219 tree")
    assert _git(repo, "rev-parse", "HEAD^{tree}") == _git(repo, "rev-parse", f"{sha219}^{{tree}}")
    assert (repo / "docs" / "219.txt").exists()
    assert not (repo / "docs" / "team").exists()
    assert _git(repo, "rev-list", "--merges", "--count", "HEAD") == "0"


def test_paused_mode_rejects_every_write_and_resume_reopens_cas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stand = _stand(tmp_path, _queue_data([_ticket("T1"), _ticket("T2", priority=20)]))
    assert (
        _cli(
            stand,
            "claim",
            "T1",
            "--worktree",
            "W1",
            "--branch",
            "pr-t1",
            "--base-main",
            stand.main_sha,
        ).returncode
        == 0
    )
    assert _cli(stand, "review", "T1", "--pr", "101").returncode == 0
    _pr_fixture(tmp_path, monkeypatch, head_sha=SHA_A)
    _order_fixture(tmp_path, monkeypatch)
    assert (
        _cli(
            stand,
            "mode",
            "--pause",
            "--order",
            "https://api.github.com/order-pause",
            "--reason",
            "audit prompts, Goals and schedules",
        ).returncode
        == 0
    )
    _, paused_tip = _remote_queue(stand)
    assert _cli(stand, "check").returncode == 0

    writes = {
        "claim": (
            "claim",
            "T2",
            "--worktree",
            "W2",
            "--branch",
            "pr-t2",
            "--base-main",
            stand.main_sha,
        ),
        "review": ("review", "T1", "--pr", "101"),
        "release": ("release", "T1", "--status", "ready", "--note", "hold"),
        "close": ("close", "T1", "--pr", "101", "--sha", SHA_A),
    }
    for name, args in writes.items():
        result = _cli(stand, *args)
        assert result.returncode == 1, (name, result.stderr)
        assert "не active" in result.stderr, (name, result.stderr)
        _, tip = _remote_queue(stand)
        assert tip == paused_tip, f"{name} изменил очередь под паузой"

    _order_fixture(tmp_path, monkeypatch, body="[QUEUE-RESUME] audit complete")
    resumed = _cli(
        stand,
        "mode",
        "--resume",
        "--order",
        "https://api.github.com/order-resume",
    )
    assert resumed.returncode == 0, resumed.stderr
    closed = _cli(stand, "close", "T1", "--pr", "101", "--sha", SHA_A)
    assert closed.returncode == 0, closed.stderr
    data, _ = _remote_queue(stand)
    ticket = next(item for item in data["tickets"] if item["id"] == "T1")
    assert ticket["status"] == "done"
    assert data["mode"] == "active"


# ------------------------------------------------------- integration-only worktrees


def _integration_worktrees() -> dict[str, Any]:
    return {
        "W1": {"path": "/tmp/w1", "stream": "A", "approved": True, "purpose": "integration"},
        "W2": {"path": "/tmp/w2", "stream": "A", "approved": True},
    }


def _refinement_fixture(tmp_path: Path) -> None:
    target = tmp_path / "docs" / "refinement" / "README.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# refinement packages\n", encoding="utf-8")


def test_claim_on_integration_only_worktree_is_rejected(tmp_path: Path) -> None:
    _refinement_fixture(tmp_path)
    data = _queue_data([_ticket("T1")], worktrees=_integration_worktrees())
    with pytest.raises(queue.QueueError, match="integration-only"):
        queue.claim_plan(data, "T1", "W1", "pr-t1", SHA_A, root=tmp_path)


def test_active_record_on_integration_only_worktree_is_rejected() -> None:
    data = _queue_data([_active_ticket("T1")], worktrees=_integration_worktrees())
    errors = queue.validate(data)
    assert any("integration-only" in error for error in errors), errors


def test_ready_record_on_integration_only_worktree_is_rejected() -> None:
    data = _queue_data([_ticket("T1", worktree="W1")], worktrees=_integration_worktrees())
    errors = queue.validate(data)
    assert any("integration-only" in error for error in errors), errors


def test_unknown_worktree_purpose_is_rejected() -> None:
    worktrees = {
        "W1": {"path": "/tmp/w1", "stream": "A", "approved": True, "purpose": "staging"},
    }
    errors = queue.validate(_queue_data([_ticket("T1")], worktrees=worktrees))
    assert any("purpose" in error for error in errors), errors


def test_claim_on_implementation_worktree_still_works(tmp_path: Path) -> None:
    _refinement_fixture(tmp_path)
    data = _queue_data([_ticket("T1")], worktrees=_integration_worktrees())
    new_data, record = queue.claim_plan(data, "T1", "W2", "pr-t1", SHA_A, root=tmp_path)
    assert record["worktree"] == "W2"
    assert queue.validate(new_data, root=tmp_path) == []


def test_claim_on_explicit_implementation_purpose_still_works(tmp_path: Path) -> None:
    _refinement_fixture(tmp_path)
    worktrees = {
        "W1": {
            "path": "/tmp/w1",
            "stream": "A",
            "approved": True,
            "purpose": "implementation",
        },
    }
    data = _queue_data([_ticket("T1")], worktrees=worktrees)
    new_data, record = queue.claim_plan(data, "T1", "W1", "pr-t1", SHA_A, root=tmp_path)
    assert record["worktree"] == "W1"
    assert queue.validate(new_data, root=tmp_path) == []


# --------------------------------------------- DEC-GOV-QUEUE-01: edit/add/worktrees


def test_edit_moves_refined_ticket_to_ready() -> None:
    previous = _queue_data([_ticket("T1", status="needs_refinement", note="package ready")])
    new_data = queue.edit_plan(previous, "T1", {"status": "ready", "note": "ready by edit"})
    assert new_data["revision"] == previous["revision"] + 1
    assert queue.validate_transitions(previous, new_data) == []
    assert queue._ticket(new_data, "T1").status == "ready"
    assert new_data["updated_by"] == "buffy"


def test_edit_rejects_non_whitelisted_fields_and_busy_tickets() -> None:
    data = _queue_data([_ticket("T1", status="needs_refinement", note="n")])
    with pytest.raises(queue.QueueError, match="не разрешает поля title"):
        queue.edit_plan(data, "T1", {"title": "renamed"})
    active = _queue_data([_active_ticket("T2")])
    with pytest.raises(queue.QueueError, match="edit запрещён, пока тикет занят"):
        queue.edit_plan(active, "T2", {"note": "x"})
    done = _queue_data(
        [
            _ticket(
                "T3",
                status="done",
                pr=7,
                merged_sha=SHA_A,
                evidence="PR #7 merged at " + SHA_A,
            )
        ]
    )
    with pytest.raises(queue.QueueError, match="edit запрещён для done"):
        queue.edit_plan(done, "T3", {"note": "x"})


def test_edit_cannot_start_or_close_ticket() -> None:
    data = _queue_data([_ticket("T1", status="needs_refinement", note="n")])
    for status in ("in_progress", "in_review", "done"):
        with pytest.raises(queue.QueueError, match="status может стать только"):
            queue.edit_plan(data, "T1", {"status": status})


def test_edit_cli_writes_new_revision_and_state(tmp_path: Path) -> None:
    data = _queue_data([_ticket("T1", status="needs_refinement", note="package done")])
    stand = _stand(tmp_path, data)
    result = _cli(
        stand,
        "edit",
        "T1",
        "--set",
        "status=ready",
        "--set",
        "note=ready by validated edit",
        "--by",
        "buffy",
    )
    assert result.returncode == 0, result.stderr
    fresh, commit = _remote_queue(stand)
    assert fresh["revision"] == data["revision"] + 1
    assert queue._ticket(fresh, "T1").status == "ready"
    state = _git(stand.work, "show", f"{commit}:STATE.md")
    assert "ревизия 2" in state


def test_add_creates_needs_refinement_ticket_without_claim() -> None:
    data = _queue_data([_ticket("T1", epic="E05", stream="D")])
    new_data = queue.add_plan(
        data,
        {
            "id": "T2",
            "title": "narrow governance maintenance",
            "epic": "E05",
            "stream": "D",
            "priority": 5,
            "note": "narrow governance task",
        },
    )
    ticket = queue._ticket(new_data, "T2")
    assert ticket.status == "needs_refinement"
    assert ticket.claim is None and ticket.worktree is None and ticket.pr is None
    assert new_data["revision"] == data["revision"] + 1
    assert queue.validate_transitions(data, new_data) == []


def test_add_rejects_duplicate_unknown_epic_and_empty_note() -> None:
    data = _queue_data([_ticket("T1", epic="E05", stream="D")])
    with pytest.raises(queue.QueueError, match="уже существует"):
        queue.add_plan(
            data,
            {"id": "T1", "title": "t", "epic": "E05", "stream": "D", "priority": 1, "note": "n"},
        )
    with pytest.raises(queue.QueueError, match="не существует в очереди"):
        queue.add_plan(
            data,
            {"id": "T9", "title": "t", "epic": "E99", "stream": "D", "priority": 1, "note": "n"},
        )
    with pytest.raises(queue.QueueError, match="note обязателен"):
        queue.add_plan(
            data,
            {"id": "T8", "title": "t", "epic": "E05", "stream": "D", "priority": 1, "note": ""},
        )


def test_mention_matching_does_not_accept_a_prefix_of_another_tree() -> None:
    body = "integration-only tree /home/ki/Project/Slavikai-integration (purpose integration)"
    assert queue._mentioned(body, "/home/ki/Project/Slavikai-integration")
    # Префикс другого дерева не должен подтверждать это дерево.
    assert not queue._mentioned(body, "/home/ki/Project/Slavikai")
    assert not queue._mentioned(body, "Slavikai")
    assert not queue._mentioned("[QUEUE-WORKTREES] work", "worktrees")
    assert queue._mentioned("tree Slavikai-verification", "Slavikai-verification".lower())


def test_worktrees_registers_existing_integration_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _queue_data([_ticket("T1", epic="E05", stream="D")])
    stand = _stand(tmp_path, data)
    _order_fixture(
        tmp_path,
        monkeypatch,
        body=f"[QUEUE-WORKTREES] W3 tree {stand.work} (purpose integration)",
    )
    result = _cli(
        stand,
        "worktrees",
        "--name",
        "W3",
        "--path",
        str(stand.work),
        "--by",
        "buffy",
        "--order",
        "https://github.com/o/r/issues/1#issuecomment-1",
    )
    assert result.returncode == 0, result.stderr
    fresh, _commit = _remote_queue(stand)
    entry = fresh["worktrees"]["W3"]
    assert entry["path"] == str(stand.work)
    assert entry["purpose"] == "integration"
    assert entry["approved"] is True
    assert fresh["worktrees_order"]["marker"] == "[QUEUE-WORKTREES]"
    assert fresh["worktrees_order"]["source"] == "fixture"
    assert fresh["revision"] == data["revision"] + 1
    with pytest.raises(queue.QueueError, match="integration-only"):
        queue.claim_plan(fresh, "T1", "W3", "pr-x", SHA_A, "muse", stand.work)


def test_worktrees_rejects_unregistered_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _queue_data([_ticket("T1", epic="E05", stream="D")])
    stand = _stand(tmp_path, data)
    _order_fixture(
        tmp_path,
        monkeypatch,
        body="[QUEUE-WORKTREES] W4 integration-only tree /tmp/definitely-not-a-worktree "
        "(purpose integration)",
    )
    result = _cli(
        stand,
        "worktrees",
        "--name",
        "W4",
        "--path",
        "/tmp/definitely-not-a-worktree",
        "--by",
        "buffy",
        "--order",
        "https://github.com/o/r/issues/1#issuecomment-2",
    )
    assert result.returncode != 0
    assert "git worktree list" in result.stderr
    fresh, _commit = _remote_queue(stand)
    assert "W4" not in fresh["worktrees"]
    assert fresh["revision"] == data["revision"]


def test_edit_validates_priority_and_drops_null_blocker_fields() -> None:
    data = _queue_data([_ticket("T1", status="needs_refinement", note="n")])
    with pytest.raises(queue.QueueError, match="priority должно быть >= 1"):
        queue.edit_plan(data, "T1", {"priority": "0"})
    with pytest.raises(queue.QueueError, match="priority ожидался целым"):
        queue.edit_plan(data, "T1", {"priority": "high"})
    new_data = queue.edit_plan(
        data,
        "T1",
        {
            "status": "blocked",
            "blocker": json.dumps(
                {"reason": "waiting", "unblock": "fix", "owner": None, "gate": ""}
            ),
        },
    )
    blocker = queue._ticket(new_data, "T1").blocker
    assert blocker == {"reason": "waiting", "unblock": "fix"}


def test_worktrees_requires_a_new_owner_order_each_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _queue_data([_ticket("T1", epic="E05", stream="D")])
    stand = _stand(tmp_path, data)
    _order_fixture(
        tmp_path,
        monkeypatch,
        body=f"[QUEUE-WORKTREES] W3 tree {stand.work} (purpose integration)",
    )
    order = "https://github.com/o/r/issues/1#issuecomment-7"
    first = _cli(
        stand,
        "worktrees",
        "--name",
        "W3",
        "--path",
        str(stand.work),
        "--by",
        "buffy",
        "--order",
        order,
    )
    assert first.returncode == 0, first.stderr
    second = _cli(
        stand,
        "worktrees",
        "--name",
        "W5",
        "--path",
        str(stand.work),
        "--by",
        "buffy",
        "--order",
        order,
    )
    assert second.returncode != 0
    # Порядок проверок: сначала привязка к имени записи, затем новизна распоряжения.
    assert "не называет" in second.stderr or "должно быть новым" in second.stderr
    fresh, _commit = _remote_queue(stand)
    assert "W5" not in fresh["worktrees"]


def test_edit_cli_strips_whitespace_around_values(tmp_path: Path) -> None:
    data = _queue_data([_ticket("T1", status="needs_refinement", note="n")])
    stand = _stand(tmp_path, data)
    result = _cli(stand, "edit", "T1", "--set", "status = ready", "--by", "buffy")
    assert result.returncode == 0, result.stderr
    fresh, _commit = _remote_queue(stand)
    assert queue._ticket(fresh, "T1").status == "ready"


def test_edit_rejects_roles_that_do_not_own_the_queue() -> None:
    data = _queue_data([_ticket("T1", status="needs_refinement", note="n")])
    for author in ("muse", "dot", "td"):
        with pytest.raises(queue.QueueError, match="очередь ведёт PM/BA"):
            queue.edit_plan(data, "T1", {"note": "x"}, author)
    for author in ("buffy", "owner"):
        assert (
            queue.edit_plan(data, "T1", {"note": "x"}, author)["revision"] == data["revision"] + 1
        )


def test_owner_order_must_name_the_registered_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _queue_data([_ticket("T1", epic="E05", stream="D")])
    stand = _stand(tmp_path, data)
    _order_fixture(
        tmp_path,
        monkeypatch,
        body="[QUEUE-WORKTREES] integration-only tree (purpose integration)",
    )
    result = _cli(
        stand,
        "worktrees",
        "--name",
        "W3",
        "--path",
        str(stand.work),
        "--by",
        "buffy",
        "--order",
        "https://github.com/o/r/issues/1#issuecomment-11",
    )
    assert result.returncode != 0
    assert "не называет" in result.stderr
    fresh, _commit = _remote_queue(stand)
    assert "W3" not in fresh["worktrees"]


def test_owner_order_matching_ignores_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _queue_data([_ticket("T1", epic="E05", stream="D")])
    stand = _stand(tmp_path, data)
    _order_fixture(
        tmp_path,
        monkeypatch,
        body=f"[QUEUE-WORKTREES] W7 Integration-only tree {stand.work} (Purpose Integration)",
    )
    result = _cli(
        stand,
        "worktrees",
        "--name",
        "W7",
        "--path",
        str(stand.work),
        "--by",
        "buffy",
        "--order",
        "https://github.com/o/r/issues/1#issuecomment-13",
    )
    assert result.returncode == 0, result.stderr
    fresh, _commit = _remote_queue(stand)
    assert "W7" in fresh["worktrees"]


def test_owner_order_may_name_a_unique_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _queue_data([_ticket("T1", epic="E05", stream="D")])
    stand = _stand(tmp_path, data)
    tree_name = stand.work.name
    _order_fixture(
        tmp_path,
        monkeypatch,
        body=f"[QUEUE-WORKTREES] W8 tree {tree_name} (purpose integration)",
    )
    result = _cli(
        stand,
        "worktrees",
        "--name",
        "W8",
        "--path",
        str(stand.work),
        "--by",
        "buffy",
        "--order",
        "https://github.com/o/r/issues/1#issuecomment-14",
    )
    assert result.returncode == 0, result.stderr
    fresh, _commit = _remote_queue(stand)
    assert "W8" in fresh["worktrees"]


def test_order_fixture_is_refused_for_a_remote_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _order_fixture(tmp_path, monkeypatch, body="[QUEUE-WORKTREES] integration tree")
    live = "https://github.com/o/r.git"

    def fake_git(root: Path, *args: str, **kwargs: object) -> str:
        if args[:2] == ("remote", "get-url"):
            return live
        return ""

    monkeypatch.setattr(queue, "_git_or_none", fake_git)
    with pytest.raises(queue.OwnerOrderError, match="недопустим для живой очереди"):
        queue.verify_owner_order(
            tmp_path,
            "https://github.com/o/r/issues/1#issuecomment-15",
            "worktrees",
            mentions=(),
            ref=queue.DEFAULT_REF,
            remote="upstream",
        )


def test_order_fixture_is_refused_when_origin_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _order_fixture(tmp_path, monkeypatch, body="[QUEUE-WORKTREES] integration tree")

    def fake_git(root: Path, *args: str, **kwargs: object) -> str:
        if args[:2] == ("remote", "get-url"):
            return "https://github.com/o/r.git" if args[2] == "upstream" else ""
        return ""

    monkeypatch.setattr(queue, "_git_or_none", fake_git)
    with pytest.raises(queue.OwnerOrderError, match="недопустим для живой очереди"):
        queue.verify_owner_order(
            tmp_path,
            "https://github.com/o/r/issues/1#issuecomment-16",
            "worktrees",
            mentions=(),
            ref="refs/heads/tmp-queue",
            remote="upstream",
        )


def test_owner_order_checks_the_repository_being_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def fake_api(root: Path, endpoint: str) -> dict[str, object]:
        calls.append(endpoint)
        if endpoint.startswith("repos/"):
            return {"owner": {"login": "o"}}
        return {
            "user": {"login": "o"},
            "body": "[QUEUE-WORKTREES] W9 tree /tmp/w9 (purpose integration)",
        }

    def fake_git(root: Path, *args: str, **kwargs: object) -> str:
        if args[:2] == ("remote", "get-url"):
            # Последний аргумент — имя remote и в fetch-, и в push-форме.
            return f"https://github.com/{args[-1]}/repo.git"
        return ""

    monkeypatch.setattr(queue, "_gh_api", fake_api)
    monkeypatch.setattr(queue, "_git_or_none", fake_git)
    queue.verify_owner_order(
        tmp_path,
        "https://github.com/upstream/repo/issues/1#issuecomment-17",
        "worktrees",
        mentions=("W9",),
        remote="upstream",
    )
    assert "repos/upstream/repo" in calls
    assert "repos/origin/repo" not in calls


def test_order_fixture_is_refused_for_a_github_push_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Запись идёт по push-URL: локальный fetch-URL не делает очередь тестовой."""
    _order_fixture(tmp_path, monkeypatch, body="[QUEUE-WORKTREES] integration tree")

    def fake_git(root: Path, *args: str, **kwargs: object) -> str:
        if args[:2] == ("remote", "get-url") and "--push" in args:
            return "https://github.com/o/r.git"
        if args[:2] == ("remote", "get-url"):
            return "/tmp/bare/queue.git"
        return ""

    monkeypatch.setattr(queue, "_git_or_none", fake_git)
    with pytest.raises(queue.OwnerOrderError, match="недопустим для живой очереди"):
        queue.verify_owner_order(
            tmp_path,
            "https://api.github.com/repos/o/r/issues/comments/18",
            "worktrees",
            mentions=(),
            ref="refs/heads/tmp-queue",
            remote="upstream",
        )


def test_owner_order_must_come_from_the_repository_being_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Распоряжение из другого репозитория того же Owner не подтверждает запись."""

    def fake_api(root: Path, endpoint: str) -> dict[str, object]:
        return {
            "user": {"login": "o"},
            "body": "[QUEUE-WORKTREES] W9 tree /tmp/w9 (purpose integration)",
        }

    def fake_git(root: Path, *args: str, **kwargs: object) -> str:
        if args[:2] == ("remote", "get-url"):
            return "https://github.com/o/repo.git"
        return ""

    monkeypatch.setattr(queue, "_gh_api", fake_api)
    monkeypatch.setattr(queue, "_git_or_none", fake_git)
    with pytest.raises(queue.OwnerOrderError, match="репозитории записи"):
        queue.verify_owner_order(
            tmp_path,
            "https://api.github.com/repos/o/other/issues/comments/19",
            "worktrees",
            mentions=("W9",),
            remote="upstream",
        )


def test_owner_order_accepts_an_api_comment_from_the_write_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def fake_api(root: Path, endpoint: str) -> dict[str, object]:
        calls.append(endpoint)
        if endpoint.startswith("repos/"):
            return {"owner": {"login": "o"}}
        return {
            "user": {"login": "o"},
            "body": "[QUEUE-WORKTREES] W9 tree /tmp/w9 (purpose integration)",
        }

    def fake_git(root: Path, *args: str, **kwargs: object) -> str:
        if args[:2] == ("remote", "get-url"):
            return "https://github.com/o/repo.git"
        return ""

    monkeypatch.setattr(queue, "_gh_api", fake_api)
    monkeypatch.setattr(queue, "_git_or_none", fake_git)
    order = queue.verify_owner_order(
        tmp_path,
        "https://api.github.com/repos/o/repo/issues/comments/20",
        "worktrees",
        mentions=("W9",),
        remote="upstream",
    )
    assert order["author"] == "o"
    assert "repos/o/repo" in calls
    assert queue._order_slug("https://api.github.com/repos/o/repo/issues/comments/20") == "o/repo"
    assert queue._order_slug("https://github.com/o/repo/issues/1#issuecomment-21") == "o/repo"
    assert queue._order_slug("/tmp/bare/queue.git") is None


def test_owner_order_binding_must_be_on_the_marker_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Упоминание в прозе не связывает запись: предмет называет строка маркера."""

    def fake_api(root: Path, endpoint: str) -> dict[str, object]:
        if endpoint.startswith("repos/"):
            return {"owner": {"login": "o"}}
        return {
            "user": {"login": "o"},
            "body": (
                "[QUEUE-WORKTREES] общее разрешение на интеграцию\n"
                "\n"
                "Не регистрируй W9 (purpose integration) и /tmp/w9\n"
            ),
        }

    def fake_git(root: Path, *args: str, **kwargs: object) -> str:
        if args[:2] == ("remote", "get-url"):
            return "https://github.com/o/repo.git"
        return ""

    monkeypatch.setattr(queue, "_gh_api", fake_api)
    monkeypatch.setattr(queue, "_git_or_none", fake_git)
    with pytest.raises(queue.OwnerOrderError, match="не называет"):
        queue.verify_owner_order(
            tmp_path,
            "https://api.github.com/repos/o/repo/issues/comments/22",
            "worktrees",
            mentions=("W9", "integration"),
            any_mention=("/tmp/w9",),
            remote="upstream",
        )


def test_pr_fixture_is_refused_for_a_live_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Тестовый источник фактов PR не управляет живым close (DOT P1 по #247)."""
    path = tmp_path / "pr.json"
    path.write_text(
        json.dumps({"merged": True, "head_sha": SHA_A, "base": {"ref": "main"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SLAVIK_QUEUE_PR_FIXTURE", str(path))
    with pytest.raises(queue.QueueError, match="недопустим для живой очереди"):
        queue.github_pr(tmp_path, 1)


def test_edit_cannot_erase_an_accepted_scope() -> None:
    """Частичный срез не закрывается сужением scope через edit (Q3)."""
    data = _queue_data([_ticket("T1", status="needs_refinement", note="n", scope=["S1", "S2"])])
    with pytest.raises(queue.QueueError, match="не может стирать"):
        queue.edit_plan(data, "T1", {"scope": "S1"})
    extended = queue.edit_plan(data, "T1", {"scope": "S1,S2,S3"})
    assert queue._ticket(extended, "T1").scope == ("S1", "S2", "S3")


def test_mention_accepts_a_trailing_slash(tmp_path: Path) -> None:
    assert queue._mentioned(f"{tmp_path}/", str(tmp_path))
    assert not queue._mentioned(f"{tmp_path}-other", str(tmp_path))


def test_github_slug_parsing() -> None:
    assert queue._github_slug("https://github.com/o/r.git") == "o/r"
    assert queue._github_slug("git@github.com:o/r.git") == "o/r"
    assert queue._github_slug("ssh://git@github.com:22/o/r.git") == "o/r"
    assert queue._github_slug("/tmp/bare/repo") is None


def test_order_fixture_cannot_write_the_live_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _order_fixture(tmp_path, monkeypatch, body="[QUEUE-WORKTREES] integration tree")
    with pytest.raises(queue.OwnerOrderError, match="недопустим для живой очереди"):
        queue.verify_owner_order(
            tmp_path,
            "https://github.com/o/r/issues/1#issuecomment-12",
            "worktrees",
            mentions=(),
            ref=queue.DEFAULT_REF,
            remote=queue.DEFAULT_REMOTE,
        )
