#!/usr/bin/env python3
"""Стенд очереди: поимённо доказывает сценарии миссии на реальном git.

Запуск::

    python scripts/team/queue_stand.py --base <SHA #219> --head <SHA #220>

Сценарии: два претендента на тикет, два на слот, пауза между чтением и записью,
обычный PR без revision +1, merge → следующий READY без close PR, откат диапазона
#220 без `revert -m 1`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
QUEUE_PY = ROOT / "scripts" / "team" / "queue.py"
QUEUE_REF = "refs/heads/governance/queue"
OWNER = "Phonezzzz"
SHA = "a" * 40


def git(
    cwd: Path,
    *args: str,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **(env or {})},
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {result.stderr}")
    return result.stdout.strip()


def cli(
    work: Path,
    origin: Path,
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        str(QUEUE_PY),
        *args,
        "--root",
        str(work),
        "--remote",
        str(origin),
        "--ref",
        QUEUE_REF,
    ]
    return subprocess.run(
        command,
        cwd=work,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, **(env or {})},
    )


def claim(
    work: Path,
    origin: Path,
    ticket: str,
    branch: str,
    main_sha: str,
    *extra: str,
) -> subprocess.CompletedProcess[str]:
    return cli(
        work,
        origin,
        "claim",
        ticket,
        "--worktree",
        "W1",
        "--branch",
        branch,
        "--base-main",
        main_sha,
        *extra,
    )


def queue_data(main_sha: str) -> dict[str, Any]:
    def ticket(ticket_id: str, priority: int) -> dict[str, Any]:
        return {
            "id": ticket_id,
            "title": f"stand {ticket_id}",
            "status": "ready",
            "priority": priority,
            "depends_on": [],
            "scope": [],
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

    return {
        "version": 2,
        "revision": 1,
        "mode": "active",
        "updated_at": "2026-12-05",
        "updated_by": "buffy",
        "mode_order": None,
        "worktrees_order": None,
        "worktrees": {
            "W1": {"path": "/tmp/w1", "stream": "A", "approved": True},
            "W2": {"path": "/tmp/w2", "stream": "A", "approved": True},
        },
        "tickets": [ticket("T1", 10), ticket("T2", 20)],
    }


def make_stand(base: Path) -> tuple[Path, Path, str]:
    base.mkdir(parents=True, exist_ok=True)
    origin = base / "origin.git"
    git(base, "init", "--bare", "-q", str(origin))
    work = base / "work"
    git(base, "init", "-q", "-b", "main", str(work))
    git(work, "config", "user.email", "stand@example.com")
    git(work, "config", "user.name", "stand")
    (work / "docs" / "refinement").mkdir(parents=True)
    (work / "docs" / "refinement" / "README.md").write_text("# packages\n", encoding="utf-8")
    (work / "README.md").write_text("main\n", encoding="utf-8")
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", "base")
    main_sha = git(work, "rev-parse", "HEAD")
    git(work, "remote", "add", "origin", str(origin))
    git(work, "push", "-q", "origin", "main")

    git(work, "checkout", "-q", "--orphan", "queue")
    git(work, "rm", "-rf", "-q", ".")
    target = work / "docs" / "team" / "queue.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(queue_data(main_sha), sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    git(work, "add", "docs/team/queue.yaml")
    git(work, "commit", "-q", "-m", "queue init")
    git(work, "push", "-q", "origin", f"HEAD:{QUEUE_REF}")
    git(work, "checkout", "-q", "main")
    git(work, "branch", "-D", "queue")
    return origin, work, main_sha


def remote_queue(work: Path, origin: Path) -> tuple[dict[str, Any], str]:
    git(work, "fetch", "-q", str(origin), QUEUE_REF)
    commit = git(work, "rev-parse", "FETCH_HEAD")
    shown = git(work, "show", f"{commit}:docs/team/queue.yaml")
    return dict(yaml.safe_load(shown)), commit


def check(condition: bool, name: str, detail: str) -> None:
    if not condition:
        raise AssertionError(f"FAIL {name}: {detail}")
    print(f"PASS {name}: {detail}")


def scenario_claims(base: Path) -> None:
    origin, work, main_sha = make_stand(base)
    first = claim(work, origin, "T1", "pr-t1", main_sha)
    check(first.returncode == 0, "claim-first", "первый claim принят CAS-записью")
    _, tip = remote_queue(work, origin)

    same_ticket = claim(work, origin, "T1", "pr-t1b", main_sha)
    check(same_ticket.returncode != 0, "claim-same-ticket", same_ticket.stderr.strip())
    _, tip2 = remote_queue(work, origin)
    check(tip2 == tip, "claim-same-ticket-cas", "очередь не изменилась после отказа")

    same_slot = claim(work, origin, "T2", "pr-t2", main_sha)
    check(same_slot.returncode != 0, "claim-same-slot", same_slot.stderr.strip())
    _, tip3 = remote_queue(work, origin)
    check(tip3 == tip, "claim-same-slot-cas", "очередь не изменилась после отказа")


def scenario_pause(base: Path) -> None:
    origin, work, main_sha = make_stand(base)
    _, read_tip = remote_queue(work, origin)
    order = base / "order.json"
    order.write_text(
        json.dumps({"repo_owner": OWNER, "author": OWNER, "body": "[QUEUE-PAUSE] hold"}),
        encoding="utf-8",
    )
    env = {"SLAVIK_QUEUE_ORDER_FIXTURE": str(order)}
    paused = cli(
        work,
        origin,
        "mode",
        "--pause",
        "--order",
        "https://api.github.com/order",
        "--reason",
        "hold",
        env=env,
    )
    check(paused.returncode == 0, "pause-order", "пауза принята по распоряжению Owner")
    _, paused_tip = remote_queue(work, origin)
    check(paused_tip != read_tip, "pause-tip", "ветка ушла вперёд за время чтения")

    stale = claim(work, origin, "T1", "pr-t1", main_sha, "--expect-commit", read_tip)
    check(stale.returncode == 2, "pause-stale-write", stale.stderr.strip())
    _, after = remote_queue(work, origin)
    check(after == paused_tip, "pause-stale-cas", "отказ не изменил очередь")


def scenario_normal_pr(base: Path) -> None:
    origin, work, _main_sha = make_stand(base)
    result = cli(work, origin, "check")
    check(result.returncode == 0, "normal-pr-check", "схема проходит без revision +1")
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    check_line = next(line for line in makefile.splitlines() if line.startswith("check:"))
    check("queue-check" not in check_line, "make-check-split", "make check не трогает очередь")


def _seed_scoped_queue(base: Path, work: Path, origin: Path, main_sha: str) -> None:
    payload = queue_data(main_sha)
    payload["tickets"][0]["scope"] = ["slice-a", "slice-b"]
    git(work, "fetch", "-q", str(origin), QUEUE_REF)
    tip = git(work, "rev-parse", "FETCH_HEAD")
    index = base / "index"
    env = {**os.environ, "GIT_INDEX_FILE": str(index)}
    git(work, "read-tree", tip, env=env)
    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=work,
        input=yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    git(
        work,
        "update-index",
        "--add",
        "--cacheinfo",
        f"100644,{blob},docs/team/queue.yaml",
        env=env,
    )
    tree = subprocess.run(
        ["git", "write-tree"], cwd=work, env=env, capture_output=True, text=True, check=True
    ).stdout.strip()
    commit = git(work, "commit-tree", tree, "-p", tip, "-m", "scope ticket")
    git(work, "push", "-q", str(origin), f"{commit}:{QUEUE_REF}")


def scenario_close(base: Path) -> None:
    origin, work, main_sha = make_stand(base)
    _seed_scoped_queue(base, work, origin, main_sha)

    reserved = claim(work, origin, "T1", "pr-t1", main_sha)
    check(
        reserved.returncode == 0, "close-claim", reserved.stderr.strip() or "тикет зарезервирован"
    )
    reviewed = cli(work, origin, "review", "T1", "--pr", "101")
    check(reviewed.returncode == 0, "close-review", "тикет в in_review")
    pr = base / "pr.json"
    pr.write_text(
        json.dumps(
            {
                "merged": True,
                "head_sha": SHA,
                "merge_commit_sha": None,
                "base": {"ref": "main"},
                "body": "<!-- queue-scope: slice-a,slice-b -->",
            }
        ),
        encoding="utf-8",
    )
    env = {"SLAVIK_QUEUE_PR_FIXTURE": str(pr)}
    closed = cli(work, origin, "close", "T1", "--pr", "101", "--sha", SHA, env=env)
    check(closed.returncode == 0, "close-full", "полный объём закрыт без close PR")
    data, _ = remote_queue(work, origin)
    ticket = next(item for item in data["tickets"] if item["id"] == "T1")
    check(ticket["status"] == "done", "close-status", "тикет done по факту GitHub")
    check("следующие READY: T2" in closed.stdout, "close-next-ready", "следующий READY найден")
    heads = {
        line.split()[1] for line in git(work, "ls-remote", "--heads", str(origin)).splitlines()
    }
    check(heads == {"refs/heads/main", QUEUE_REF}, "close-no-extra-branch", "close PR нет")


def scenario_pause_writes(base: Path) -> None:
    origin, work, main_sha = make_stand(base)
    reserved = claim(work, origin, "T1", "pr-t1", main_sha)
    check(reserved.returncode == 0, "pause-write-setup", "тикет зарезервирован до паузы")
    reviewed = cli(work, origin, "review", "T1", "--pr", "101")
    check(reviewed.returncode == 0, "pause-write-review-before", "тикет в in_review до паузы")
    pr = base / "pr.json"
    pr.write_text(
        json.dumps(
            {
                "merged": True,
                "head_sha": SHA,
                "merge_commit_sha": None,
                "base": {"ref": "main"},
                "body": "",
            }
        ),
        encoding="utf-8",
    )
    order = base / "order.json"
    order.write_text(
        json.dumps({"repo_owner": OWNER, "author": OWNER, "body": "[QUEUE-PAUSE] audit"}),
        encoding="utf-8",
    )
    env = {"SLAVIK_QUEUE_ORDER_FIXTURE": str(order), "SLAVIK_QUEUE_PR_FIXTURE": str(pr)}
    paused = cli(
        work,
        origin,
        "mode",
        "--pause",
        "--order",
        "https://api.github.com/order-pause",
        "--reason",
        "audit prompts, Goals and schedules",
        env=env,
    )
    check(paused.returncode == 0, "pause-write-pause", "пауза объявлена распоряжением Owner")
    _, paused_tip = remote_queue(work, origin)
    check(
        cli(work, origin, "check").returncode == 0, "pause-write-read", "check под паузой работает"
    )

    attempts = {
        "claim": (
            "claim",
            "T2",
            "--worktree",
            "W1",
            "--branch",
            "pr-t2",
            "--base-main",
            main_sha,
        ),
        "review": ("review", "T1", "--pr", "101"),
        "release": ("release", "T1", "--status", "ready", "--note", "hold"),
        "close": ("close", "T1", "--pr", "101", "--sha", SHA),
    }
    for name, args in attempts.items():
        result = cli(work, origin, *args, env=env)
        check(
            result.returncode == 1 and "не active" in result.stderr,
            f"pause-write-{name}",
            result.stderr.strip(),
        )
        _, tip = remote_queue(work, origin)
        check(tip == paused_tip, f"pause-write-{name}-cas", "очередь не изменилась")

    resume_order = base / "resume.json"
    resume_order.write_text(
        json.dumps({"repo_owner": OWNER, "author": OWNER, "body": "[QUEUE-RESUME] done"}),
        encoding="utf-8",
    )
    env["SLAVIK_QUEUE_ORDER_FIXTURE"] = str(resume_order)
    resumed = cli(
        work,
        origin,
        "mode",
        "--resume",
        "--order",
        "https://api.github.com/order-resume",
        env=env,
    )
    check(resumed.returncode == 0, "pause-write-resume", "resume принят распоряжением Owner")
    closed = cli(work, origin, "close", "T1", "--pr", "101", "--sha", SHA, env=env)
    check(
        closed.returncode == 0,
        "pause-write-resume-close",
        closed.stderr.strip() or "CAS-запись прошла",
    )
    data, _ = remote_queue(work, origin)
    ticket = next(item for item in data["tickets"] if item["id"] == "T1")
    check(ticket["status"] == "done", "pause-write-resume-status", "тикет закрыт после resume")


def scenario_rollback(base: Path, base_sha: str, head_sha: str) -> None:
    # Документированный вызов принимает короткие SHA (#219/#220), а git fetch
    # и сравнение rev-parse требуют полные; разрешаем до начала сценария.
    base_sha = git(ROOT, "rev-parse", f"{base_sha}^{{commit}}")
    head_sha = git(ROOT, "rev-parse", f"{head_sha}^{{commit}}")
    base.mkdir(parents=True, exist_ok=True)
    repo = base / "rollback"
    git(base, "init", "-q", "-b", "main", str(repo))
    git(repo, "config", "user.email", "stand@example.com")
    git(repo, "config", "user.name", "stand")
    git(repo, "fetch", "-q", str(ROOT), base_sha, head_sha)
    git(repo, "checkout", "-q", "-B", "main", head_sha)
    sink = base / "sink.git"
    git(base, "init", "--bare", "-q", str(sink))
    git(repo, "push", "-q", str(sink), f"{base_sha}:refs/heads/main")
    git(repo, "push", "-q", str(sink), f"{head_sha}:refs/heads/main")
    git(repo, "fetch", "-q", str(sink), "main")
    git(repo, "checkout", "-q", "-B", "main", "FETCH_HEAD")
    check(git(repo, "rev-parse", "HEAD") == head_sha, "rollback-ff", "main ff на #220 head")

    diff = subprocess.run(
        ["git", "diff", "--binary", head_sha, base_sha],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    apply = subprocess.run(
        ["git", "apply", "--index", "-"], cwd=repo, input=diff, text=True, capture_output=True
    )
    check(apply.returncode == 0, "rollback-apply", "обратный diff без revert -m 1")
    git(repo, "commit", "-q", "-m", "Revert #220: restore #219 tree")
    check(
        git(repo, "rev-parse", "HEAD^{tree}") == git(repo, "rev-parse", f"{base_sha}^{{tree}}"),
        "rollback-tree",
        "дерево восстановлено до #219",
    )
    merges = git(repo, "rev-list", "--merges", "--count", f"{head_sha}..HEAD")
    single_parent = len(git(repo, "rev-list", "--parents", "-n", "1", "HEAD").split()) == 2
    check(
        merges == "0" and single_parent,
        "rollback-linear",
        "revert-коммит линейный, без merge-родителя",
    )
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", base_sha, "HEAD"], cwd=repo, check=False
    )
    check(ancestor.returncode == 0, "rollback-219-kept", "#219 остаётся предком")


def main() -> int:
    parser = argparse.ArgumentParser(description="Queue stand")
    parser.add_argument("--base", required=True, help="SHA состояния до #220 (#219)")
    parser.add_argument("--head", required=True, help="SHA #220 с изменениями")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="slavikai-queue-stand-") as tmp:
        base = Path(tmp)
        scenario_claims(base / "claims")
        scenario_pause(base / "pause")
        scenario_normal_pr(base / "normal")
        scenario_close(base / "close")
        scenario_pause_writes(base / "pause-writes")
        scenario_rollback(base / "rollback", args.base, args.head)
    print("STAND OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
