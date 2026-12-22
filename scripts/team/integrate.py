"""Локальная очередь авторов одного Linux-хоста. Запускать только из своего дерева."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

if __package__:
    from . import orders
else:
    import orders  # type: ignore[import-not-found,no-redef]

REPO = "Phonezzzz/Slavikai"
REPO_ID = 1117228012
TEST_ROOT = Path("/var/tmp")
API = f"repos/{REPO}"
Json = dict[str, Any]


class Blocked(RuntimeError):
    pass


def require(ok: object, reason: str) -> None:
    if not ok:
        raise Blocked(reason)


def run(*args: str, timeout: int = 90) -> str:
    try:
        return subprocess.check_output(args, text=True, timeout=timeout).rstrip("\n")
    except subprocess.SubprocessError as exc:
        raise Blocked(f"Сбой команды {args[0]} {args[1]}") from exc


def git(*args: str) -> str:
    return run("git", *args)


def api(path: str) -> Any:
    return json.loads(run("gh", "api", "--hostname", "github.com", f"{API}/{path}"))


def page(path: str) -> list[Json]:
    # Для сложных историй нужен штатный ручной разбор всех страниц.
    data = api(path + "?per_page=100")
    require(isinstance(data, list) and len(data) < 100, "Нужна полная проверка истории")
    return list(data)


def running(root: Path) -> None:
    require(not (root / "PAUSE").exists(), "PAUSE")


@contextmanager
def slot(root: Path, limit: float, poll: float = 2) -> Iterator[int]:
    """Очередь общая для клонов. Блокировки ядра исчезают и при SIGKILL."""
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    s = root.lstat()
    require(
        stat.S_ISDIR(s.st_mode) and s.st_uid == os.getuid() and not s.st_mode & 0o077,
        "Нужен свой закрытый каталог очереди",
    )
    deadline = time.monotonic() + limit
    with tempfile.NamedTemporaryFile(
        dir=root, prefix=f"q-{time.monotonic_ns():020d}-", delete=False
    ) as ticket:
        mine = Path(ticket.name)
        try:
            fcntl.flock(ticket, fcntl.LOCK_EX)
            ticket.write(str(os.getpid()).encode())
            ticket.flush()
            with (root / "active.lock").open("a") as active:
                while True:
                    running(root)
                    require(time.monotonic() < deadline, "Истекло ожидание очереди")
                    try:
                        fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        for previous in sorted(root.glob("q-*")):
                            if previous >= mine:
                                break
                            try:
                                with previous.open() as old:
                                    fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                    if old.read():
                                        previous.unlink(missing_ok=True)
                            except FileNotFoundError:
                                pass
                    except BlockingIOError:
                        fcntl.flock(active, fcntl.LOCK_UN)
                        time.sleep(poll)
                        continue
                    break
                yield active.fileno()
        finally:
            mine.unlink(missing_ok=True)


def local(branch: str, sha: str) -> None:
    require(
        git("branch", "--show-current") == branch
        and git("rev-parse", "HEAD") == sha
        and not git("status", "--porcelain"),
        "Дерево или HEAD изменились",
    )
    for marker in (
        "rebase-merge",
        "rebase-apply",
        "MERGE_HEAD",
        "CHERRY_PICK_HEAD",
        "REVERT_HEAD",
        "BISECT_START",
        "sequencer",
    ):
        require(
            not Path(git("rev-parse", "--git-path", marker)).exists(),
            "Незавершённая операция Git",
        )


def remote(ref: str) -> str:
    return git("ls-remote", "--refs", "origin", f"refs/heads/{ref}").partition("\t")[0]


def check_pr(number: int, branch: str, sha: str, base: str) -> None:
    p = api(f"pulls/{number}")
    require(
        p["state"] == "open"
        and p["draft"] is False
        and p["base"]["ref"] == "main"
        and p["head"]["repo"]["id"] == REPO_ID == p["base"]["repo"]["id"]
        and p["base"]["sha"] == base
        and p["head"]["ref"] == branch
        and p["head"]["sha"] == sha
        and not p["auto_merge"],
        "PR изменён или не готов",
    )


def fingerprint(base: str, sha: str) -> str:
    return git("diff", "--raw", "--no-abbrev", "--no-renames", "-z", base, sha, "--")


def synchronise(base: str, sha: str) -> str:
    old = git("merge-base", base, sha)
    diff = fingerprint(old, sha)
    require(
        diff and not git("rev-list", "--merges", f"{old}..{sha}"),
        "Пустая или нелинейная ветка",
    )
    if old == base:
        return sha
    paths = git("diff", "--name-only", "--no-renames", "-z", old, sha).split("\0")
    incoming = git("diff", "--name-only", "--no-renames", "-z", old, base).split("\0")
    require((set(paths) - {""}).isdisjoint(incoming), "Затронуты общие файлы, нужен автор")
    git(
        "-c",
        "rebase.updateRefs=false",
        "rebase",
        "--no-autostash",
        "--no-fork-point",
        base,
    )
    updated = git("rev-parse", "HEAD")
    require(
        fingerprint(base, updated) == diff,
        "После rebase изменился патч, проверить вручную",
    )
    print("REBASE", old, sha, "->", base, updated, "same blobs and modes", flush=True)
    return updated


def trusted(comment: Json) -> bool:
    return (
        comment["user"]["id"] == 199175422
        and comment["user"]["type"] == "Bot"
        and (comment.get("performed_via_github_app") or {}).get("id") == 1144995
    )


def verdict(comments: list[Json], sha: str) -> bool:
    """Узкий автоматический путь. Любые обсуждения разбирает автор."""
    seen = False
    summary = False
    receipt = False
    for comment in comments:
        body = comment["body"].strip()
        if body == "@codex review":
            continue
        if (
            body.startswith("<!-- qodo:billing-blocked -->")
            and comment["user"]["id"] == 151058649
            and (comment.get("performed_via_github_app") or {}).get("id") == 484649
        ):
            continue
        require(trusted(comment), "Есть сторонние комментарии, нужна проверка")
        if body.startswith("<!-- codex-review-receipt:v1 -->"):
            require(
                "Codex Review: Didn't find any major issues." in body,
                "Неполная квитанция",
            )
            if f"**Reviewed commit:** `{sha[:10]}`" in body:
                receipt = True
            continue
        marker = re.search(r"^<!-- codex-review-state:v1 (.+) -->$", body, re.M)
        require(marker and not seen, "Незнакомый или неоднозначный отчёт")
        seen = True
        assert marker
        report = json.loads(marker[1])
        review = report["code_review"]
        require(
            report.get("security_review", {}).get("status") is None,
            "Проверить дополнительный аудит",
        )
        for item in report.values():
            if isinstance(item, dict):
                require(
                    not item.get("has_any_findings") and not item.get("has_unresolved_findings"),
                    "Есть замечания reviewer",
                )
        if review["commit_sha"] == sha:
            require(
                review["status"] in ("queued", "in_progress", "running", "completed"),
                "Review прервано",
            )
            summary = (
                review["status"] == "completed"
                and review["has_any_findings"] is False
                and review["has_unresolved_findings"] is False
            )
    return summary and receipt


def ci(branch: str, sha: str) -> bool:
    runs = api(f"actions/workflows/check.yml/runs?event=pull_request&head_sha={sha}&per_page=100")
    require(runs["total_count"] < 100, "Нужна сверка истории CI")
    matches = [
        r
        for r in runs["workflow_runs"]
        if r["head_branch"] == branch
        and r["head_sha"] == sha
        and r["head_repository"]["id"] == REPO_ID
        and r["event"] == "pull_request"
        and r["path"] == ".github/workflows/check.yml"
    ]
    require(len(matches) <= 1, "Неоднозначные запуски на одном HEAD")
    if not matches:
        return False
    current = matches[0]
    if current["status"] != "completed":
        return False
    require(current["conclusion"] == "success", "CI не прошёл")
    jobs = api(f"actions/runs/{current['id']}/attempts/{current['run_attempt']}/jobs")
    require(jobs["total_count"] == 1 and len(jobs["jobs"]) == 1, "Нестандартный workflow")
    job = jobs["jobs"][0]
    require(
        job["head_sha"] == sha
        and job["name"] == "quality"
        and job["conclusion"] == "success"
        and any(
            s["name"] == "Run project checks" and s["conclusion"] == "success" for s in job["steps"]
        ),
        "Нет подтверждения полного CI",
    )
    return True


def review(number: int, sha: str, base: str) -> bool:
    data = json.loads(
        run(
            "gh",
            "api",
            "--hostname",
            "github.com",
            "graphql",
            "-F",
            f"n={number}",
            "-f",
            'query=query($n:Int!){repository(owner:"Phonezzzz",name:"Slavikai"){'
            "pullRequest(number:$n){reviews(first:1){totalCount} "
            "reviewThreads(first:1){totalCount} "
            "reviewDecision mergeStateStatus headRefOid baseRefOid}}}",
        )
    )
    require(not data.get("errors"), "Не удалось сверить обсуждения")
    pr = data["data"]["repository"]["pullRequest"]
    require(
        pr["headRefOid"] == sha
        and pr["baseRefOid"] == base
        and pr["reviews"]["totalCount"] == 0
        and pr["reviewThreads"]["totalCount"] == 0
        and pr["reviewDecision"] is None,
        "Есть история review или обязательные approvals, нужен ручной разбор",
    )
    return verdict(page(f"issues/{number}/comments"), sha) and pr["mergeStateStatus"] == "CLEAN"


def confirm(number: int, sha: str) -> None:
    for _ in range(12):
        pr = api(f"pulls/{number}")
        if pr["merged"] is True:
            require(
                pr["head"]["sha"] == sha and pr["merge_commit_sha"] == sha,
                "Несовпадение интегрированного SHA",
            )
            git("fetch", "origin", "main")
            git("merge-base", "--is-ancestor", sha, "origin/main")
            print("MERGED", number, sha, flush=True)
            return
        time.sleep(5)
    raise Blocked("Проверить итог push вручную. Не повторять push")


def land(number: int, branch: str, base: str, sha: str, root: Path) -> None:
    deadline = time.monotonic() + 1800
    while True:
        running(root)
        check_pr(number, branch, sha, base)
        ci_ok = ci(branch, sha)
        if review(number, sha, base) and ci_ok:
            break
        require(time.monotonic() < deadline, "Не подтверждены review и CI")
        time.sleep(30)
    require(
        not api("branches/main")["protected"] and api("rules/branches/main") == [],
        "Изменилась защита main, нужен ручной разбор",
    )
    git("fetch", "origin", "main", branch)
    require(
        git("rev-parse", "origin/main") == base and remote(branch) == sha,
        "Перед интеграцией изменились удалённые refs",
    )
    git("merge-base", "--is-ancestor", base, sha)
    check_pr(number, branch, sha, base)
    require(ci(branch, sha) and review(number, sha, base), "Изменились результаты проверок")
    validate_origin()
    local(branch, sha)
    running(root)
    # Не использовать force или lease для main. Отправляем проверенный объект.
    require(remote("main") == base and remote(branch) == sha, "Изменились refs")
    running(root)
    git("push", "origin", f"{sha}:refs/heads/main")
    confirm(number, sha)


def validate_origin() -> None:
    urls = {f"https://github.com/{REPO}", f"git@github.com:{REPO}"}
    for options in ([], ["--push"]):
        url = git("remote", "get-url", *options, "--all", "origin")
        require(url.removesuffix(".git") in urls, "Неожиданный origin")
    require(
        git("rev-parse", "--show-toplevel") == str(Path.cwd()),
        "Запускать из корня дерева",
    )


def run_check(target: str, lock_fd: int, env: dict[str, str]) -> None:
    # timeout держит тот же flock до конца make даже при гибели процесса автора.
    limit = "3600s" if target == "git-check" else "900s"
    subprocess.run(
        ["timeout", "--kill-after=30s", limit, "make", target],
        env=env,
        check=True,
        pass_fds=(lock_fd,),
    )


def execute(args: argparse.Namespace, root: Path) -> None:
    require(
        not any(
            os.environ.get(k)
            for k in ("MAKEFLAGS", "MFLAGS", "MAKEFILES", "PYTEST_ARGS", "PYTEST_ADDOPTS")
        ),
        "Уберите внешние параметры make и pytest",
    )
    validate_origin()
    branch = git("branch", "--show-current")
    require(re.fullmatch(r"pr-[A-Za-z0-9._/-]+", branch), "Только собственная pr-ветка")
    sha = git("rev-parse", "HEAD")
    local(branch, sha)
    body = args.body.read_text(encoding="utf-8") if args.body else None
    if body is not None:
        require(body.strip() and args.title, "Укажите заголовок и критерии приёмки")
    require(args.pr is None or args.pr > 0, "Некорректный номер PR")
    print("QUEUED", branch, sha, flush=True)
    with slot(root, 7200) as lock_fd:
        local(branch, sha)
        validate_origin()
        git("fetch", "origin", "main")
        base = git("rev-parse", "origin/main")
        applicable = orders.deliver(root, base, branch, sha)
        actor = orders.engine(branch) or "governance"
        if actor == "governance" and args.land:
            raise Blocked("Для governance нужен ручной FF")
        previous = remote(branch)
        number = args.pr
        if number:
            require(previous == sha, "PR-ветка не соответствует локальному HEAD")
            check_pr(number, branch, sha, base)
        else:
            require(not previous, "Ветка уже опубликована, нужен номер PR")
        # Не исполнять старую версию очереди поверх изменённых правил.
        require(
            not git(
                "diff",
                "--name-only",
                git("merge-base", base, sha),
                base,
                "--",
                "scripts/team/integrate.py",
                "scripts/team/orders.py",
                ".github/workflows",
                "Makefile",
                "AGENTS.md",
                "docs/workflow",
                "docs/team",
            ),
            "За время ожидания изменились правила, синхронизируйте ветку вручную",
        )
        if number and args.request_codex:
            require(not page(f"pulls/{number}/reviews"), "Нужна сверка истории review")
            before = page(f"issues/{number}/comments")
            require(not before or verdict(before, sha), "Не завершено предыдущее review")
        else:
            before = []
        running(root)
        candidate = synchronise(base, sha)
        print("CANDIDATE", branch, base, candidate, flush=True)
        local(branch, candidate)
        if args.land:
            # Инфраструктурные изменения не могут проверять сами себя.
            require(
                not git(
                    "diff",
                    "--name-only",
                    base,
                    candidate,
                    "--",
                    ".github",
                    "Makefile",
                    "scripts",
                    "AGENTS.md",
                    "docs/workflow",
                    "docs/team",
                    "pyproject.toml",
                    "tests/conftest.py",
                ),
                "Изменения правил или самих проверок интегрирует автор вручную",
            )
        run_check("candidate-check", lock_fd, os.environ.copy())
        local(branch, candidate)
        require(
            remote("main") == base and remote(branch) == previous,
            "База или ветка сменилась",
        )
        running(root)
        if not number or candidate != sha:
            ref = f"refs/heads/{branch}"
            git(
                "push",
                "-u",
                f"--force-with-lease={ref}:{previous}",
                "origin",
                f"{candidate}:{ref}",
            )
            git("branch", f"--set-upstream-to=origin/{branch}", branch)
        if not number:
            running(root)
            assert body is not None
            url = run(
                "gh",
                "pr",
                "create",
                "--repo",
                REPO,
                "--base",
                "main",
                "--head",
                branch,
                "--title",
                args.title,
                "--body",
                body,
            )
            print(url, flush=True)
            number = int(url.splitlines()[-1].rsplit("/", 1)[1])
        check_pr(number, branch, candidate, base)
        for order in applicable:
            orders.record(
                root,
                order,
                actor,
                "existing_pr" if args.pr else "applied",
                base,
                branch,
                candidate,
                number,
            )
        if args.request_codex:
            # Только новая публикация. При повторном запуске не дублировать запрос.
            require(
                not args.pr or candidate != sha,
                "Для существующего HEAD проверьте историю review",
            )
            comments = page(f"issues/{number}/comments")
            require(
                (
                    comments == before
                    if number == args.pr
                    else all(
                        c["body"].startswith("<!-- qodo:billing-blocked -->")
                        and c["user"]["id"] == 151058649
                        for c in comments
                    )
                ),
                "Сначала проверьте историю review",
            )
            require(not page(f"pulls/{number}/reviews"), "Уже есть review")
            running(root)
            run(
                "gh",
                "pr",
                "comment",
                str(number),
                "--repo",
                REPO,
                "--body",
                "@codex review",
            )
        running(root)
        # Уникальный каталог на диске для всей группы процессов, в том числе UI.
        with tempfile.TemporaryDirectory(dir=TEST_ROOT, prefix="si") as temp:
            env = dict(
                os.environ, TMPDIR=temp, TEMP=temp, TMP=temp, SLAVIK_VERIFIER_E2E_STATE=temp + "/v"
            )
            # Не добавлять pytest-of-USER/pytest-N к путям AF_UNIX брокера.
            # pytest удаляет basetemp, поэтому только новый закрытый подкаталог.
            env["PYTEST_ADDOPTS"] = "--basetemp=" + temp + "/p"
            runtime = Path(temp) / "x"
            runtime.mkdir(mode=0o700)
            for name in ("bus", "systemd/private"):
                source = Path("/run/user") / str(os.getuid()) / name
                if source.is_socket():
                    dest = runtime / name
                    dest.parent.mkdir(exist_ok=True, mode=0o700)
                    dest.symlink_to(source)
            env["XDG_RUNTIME_DIR"] = str(runtime)
            # timeout процесса make не должен выпускать работающий pytest из слота.
            run_check("git-check", lock_fd, env)
        local(branch, candidate)
        check_pr(number, branch, candidate, base)
        for order in applicable:
            orders.record(
                root,
                order,
                actor,
                "existing_local_pass" if args.pr else "local_pass",
                base,
                branch,
                candidate,
                number,
            )
        if args.land:
            land(number, branch, base, candidate, root)
        else:
            print(
                "LOCAL_PASS",
                number,
                candidate,
                "Проверьте CI и review перед ручным FF",
                flush=True,
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--body", type=Path, help="Файл описания нового PR")
    source.add_argument("--pr", type=int, help="Номер своего существующего PR")
    parser.add_argument("--title")
    parser.add_argument(
        "--request-codex",
        action="store_true",
        help="Явно запросить Codex на новом HEAD",
    )
    parser.add_argument(
        "--land",
        action="store_true",
        help="Автор подтверждает приёмку и поручает FF после всех проверок",
    )
    args = parser.parse_args()
    try:
        execute(args, Path.home() / ".local/state/slavikai/integration")
    except (
        Blocked,
        subprocess.SubprocessError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        print("BLOCKED", error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
