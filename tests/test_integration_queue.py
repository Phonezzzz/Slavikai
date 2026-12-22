from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pytest

from scripts.team import integrate as q
from scripts.team import orders


def evidence(sha):
    bot = {
        "user": {"id": 199175422, "type": "Bot"},
        "performed_via_github_app": {"id": 1144995},
    }
    state = {
        "code_review": {
            "commit_sha": sha,
            "has_any_findings": False,
            "has_unresolved_findings": False,
            "status": "completed",
        }
    }
    return [
        dict(bot, body=f"<!-- codex-review-state:v1 {json.dumps(state)} -->"),
        dict(
            bot,
            body="<!-- codex-review-receipt:v1 -->\n"
            "Codex Review: Didn't find any major issues.\n**Reviewed commit:** `" + sha[:10] + "`",
        ),
    ]


def test_receipt_requires_complete_exact_independent_summary():
    sha = "a" * 40
    comments = evidence(sha)
    assert q.verdict(comments, sha)
    pending = evidence(sha)
    pending[0]["body"] = pending[0]["body"].replace("completed", "running")
    assert not q.verdict(pending, sha)
    assert not q.verdict(comments, sha[:39] + "b")
    assert not q.verdict(comments[:1], sha)
    assert not q.verdict(comments[1:], sha)
    with pytest.raises(q.Blocked):
        q.verdict(comments + [dict(comments[0], body="CHANGES_REQUESTED")], sha)
    comments[0]["body"] = comments[0]["body"].replace("false", "true")
    with pytest.raises(q.Blocked):
        q.verdict(comments, sha)
    comments = evidence(sha)
    comments[0]["user"] = {"id": 123, "type": "Bot"}
    with pytest.raises(q.Blocked):
        q.verdict(comments, sha)


def test_ticket_releases_on_error_and_respects_pause(tmp_path):
    with pytest.raises(ValueError), q.slot(tmp_path, 1):
        with pytest.raises(q.Blocked, match="Истекло"), q.slot(tmp_path, 0.02, 0.001):
            pytest.fail()
        raise ValueError
    with q.slot(tmp_path, 1):
        assert len(list(tmp_path.glob("q-*"))) == 1
    (tmp_path / "PAUSE").touch()
    with pytest.raises(q.Blocked, match="PAUSE"), q.slot(tmp_path, 1):
        pytest.fail()
    assert not list(tmp_path.glob("q-*"))


def test_stale_ticket_is_not_a_lock(tmp_path):
    old = tmp_path / "q-00000000000000000000-old"
    old.write_text("1")
    with q.slot(tmp_path, 1):
        assert not old.exists()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    # Изолированные настоящие refs и push, ни одного сетевого обращения.
    for key in ("MAKEFLAGS", "MFLAGS", "MAKEFILES", "PYTEST_ARGS", "PYTEST_ADDOPTS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("GIT_DIR", raising=False)
    monkeypatch.delenv("GIT_WORK_TREE", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    origin = tmp_path / "origin.git"
    q.git("init", "--bare", "-b", "main", str(origin))
    wd = tmp_path / "client"
    wd.mkdir()
    monkeypatch.chdir(wd)
    q.git("init", "-b", "main")
    q.git("config", "user.name", "Test")
    q.git("config", "user.email", "test@example.invalid")
    q.git("remote", "add", "origin", str(origin))
    Path("Makefile").write_text(
        "candidate-check:\n\t@true\ngit-check:\n"
        '\t@test "$$PYTEST_ADDOPTS" = "--basetemp=$$TMPDIR/p"\n\t@test ! -e ../fail\n'
    )
    monkeypatch.setenv("SLAVIKAI_ENGINE", "interaction")
    registry = Path(orders.REGISTER)
    registry.parent.mkdir(parents=True)
    registry.write_bytes(
        (Path(q.__file__).resolve().parents[2] / registry).read_bytes().splitlines(keepends=True)[0]
    )
    q.git("add", "Makefile", orders.REGISTER)
    q.git("commit", "-m", "base")
    q.git("push", "origin", "main")
    q.git("switch", "-c", "pr-test")
    Path("feature").write_text("ready")
    q.git("add", "feature")
    q.git("commit", "-m", "feature")
    return tmp_path


@pytest.mark.parametrize("overlap", [True, False])
def test_rebase_preserves_diff_or_stops(repo, overlap):
    tip = q.git("rev-parse", "HEAD")
    q.git("switch", "main")
    name = "feature" if overlap else "parallel"
    Path(name).write_text("other")
    q.git("add", name)
    q.git("commit", "-m", "other")
    base = q.git("rev-parse", "HEAD")
    q.git("switch", "pr-test")
    if overlap:
        with pytest.raises(q.Blocked, match="общие файлы"):
            q.synchronise(base, tip)
        assert q.git("rev-parse", "HEAD") == tip
    else:
        new = q.synchronise(base, tip)
        assert q.git("rev-parse", new + "^") == base
        assert Path("parallel").read_text() == "other"
    assert Path("feature").read_text() == "ready"


@pytest.mark.parametrize(
    "mode",
    [
        "ok",
        "bad_ci",
        "moved",
        "review",
        "pause",
        "local",
        "draft",
        "protected",
        "no_land",
    ],
)
def test_author_queue_with_real_git(repo, monkeypatch, mode):
    sha = q.git("rev-parse", "HEAD")
    base = q.remote("main")
    original = q.run
    events = []

    def command(*args, **kw):
        if args[0] == "git":
            return original(*args, **kw)
        assert args[0] == "gh"
        if args[1:3] == ("pr", "create"):
            return "https://github.com/Phonezzzz/Slavikai/pull/42"
        assert "graphql" in args
        count = int(mode == "review")
        return json.dumps(
            {
                "data": {
                    "repository": {
                        "pullRequest": {
                            "headRefOid": sha,
                            "baseRefOid": base,
                            "reviewDecision": None,
                            "mergeStateStatus": "CLEAN",
                            "reviewThreads": {"totalCount": count},
                            "reviews": {"totalCount": 0},
                        }
                    }
                }
            }
        )

    def api(path):
        events.append(path)
        if path == "pulls/42":
            merged = q.remote("main") == sha
            return {
                "head": {"ref": "pr-test", "repo": {"id": q.REPO_ID}, "sha": sha},
                "base": {
                    "ref": "main",
                    "repo": {"id": q.REPO_ID},
                    "sha": "other" if mode == "moved" and events.count(path) > 1 else base,
                },
                "state": "closed" if merged else "open",
                "draft": mode == "draft",
                "auto_merge": None,
                "merged": merged,
                "merge_commit_sha": sha if merged else None,
            }
        if path.startswith("actions/workflows/"):
            return {
                "total_count": 1,
                "workflow_runs": [
                    {
                        "event": "pull_request",
                        "path": ".github/workflows/check.yml",
                        "head_repository": {"id": q.REPO_ID},
                        "head_sha": sha,
                        "head_branch": "pr-test",
                        "run_number": 42,
                        "id": 2,
                        "run_attempt": 1,
                        "status": "completed",
                        "conclusion": "success",
                    }
                ],
            }
        if path == "actions/runs/2/attempts/1/jobs":
            return {
                "total_count": 1,
                "jobs": [
                    {
                        "head_sha": sha,
                        "name": "quality",
                        "conclusion": "success",
                        "steps": [
                            {
                                "name": "Run project checks",
                                "conclusion": "skipped" if mode == "bad_ci" else "success",
                            }
                        ],
                    }
                ],
            }
        if path.startswith("issues/42/comments"):
            if mode == "pause":
                (repo / "queue" / "PAUSE").touch()
            return evidence(sha)
        if path == "branches/main":
            return {"protected": mode == "protected"}
        assert path == "rules/branches/main"
        return []

    monkeypatch.setattr(q, "run", command)
    monkeypatch.setattr(q, "api", api)
    monkeypatch.setattr(q, "validate_origin", lambda: None)
    monkeypatch.setattr(q, "TEST_ROOT", repo)
    body = repo / "description"
    body.write_text("acceptance")
    args = argparse.Namespace(
        body=body, pr=None, title="feature", land=mode != "no_land", request_codex=False
    )
    if mode == "local":
        (repo / "fail").touch()
    if mode in ("ok", "no_land"):
        q.execute(args, repo / "queue")
    else:
        with pytest.raises(subprocess.CalledProcessError if mode == "local" else q.Blocked):
            q.execute(args, repo / "queue")
    assert q.remote("main") == (sha if mode == "ok" else base)
    phases = [e["phase"] for e in orders.history(repo / "queue")]
    assert "delivered" in phases
    if mode == "ok" or mode == "no_land":
        assert phases == ["delivered", "applied", "local_pass"]
    if mode == "local":
        assert phases == ["delivered", "applied"]
    assert not list((repo / "queue").glob("q-*"))


def test_three_authors_and_killed_leader(tmp_path):
    import sys
    import time
    from contextlib import ExitStack

    command = """
import sys
import time
from pathlib import Path
from scripts.team.integrate import slot
with slot(Path(sys.argv[1]), 15,0.01):
    with (Path(sys.argv[1]) / "order").open("a") as out:
        print(sys.argv[2],file=out)
    print(sys.argv[2],flush=True)
    time.sleep(20 if sys.argv[2]=='first' else 0.1)
"""
    with ExitStack() as stack:

        def spawn(name):
            process = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, "-c", command, str(tmp_path), name],
                    text=True,
                    stdout=subprocess.PIPE,
                    cwd=Path(q.__file__).resolve().parents[2],
                )
            )
            stack.callback(process.kill)
            return process

        def wait_for(count):
            deadline = time.monotonic() + 10
            while len(list(tmp_path.glob("q-*"))) < count:
                assert time.monotonic() < deadline
                time.sleep(0.01)

        first = spawn("first")
        assert first.stdout.readline().strip() == "first"
        second = spawn("second")
        wait_for(2)
        third = spawn("third")
        wait_for(3)
        first.kill()
        first.wait(timeout=5)
        assert second.communicate(timeout=10)[0].strip() == "second"
        assert third.communicate(timeout=10)[0].strip() == "third"
        assert second.returncode == third.returncode == 0
        assert (tmp_path / "order").read_text().split() == ["first", "second", "third"]
        assert not list(tmp_path.glob("q-*"))


def test_refuse_remotes_and_dirty_tree(repo):
    with pytest.raises(q.Blocked, match="origin"):
        q.validate_origin()
    Path("feature").write_text("new")
    with pytest.raises(q.Blocked, match="HEAD"):
        q.local("pr-test", q.git("rev-parse", "HEAD"))


def test_external_make_overrides_denied(monkeypatch, tmp_path):
    monkeypatch.setenv("MAKEFLAGS", "-n")
    with pytest.raises(q.Blocked, match="make"):
        q.execute(argparse.Namespace(), tmp_path)


def test_refuse_missing_pages(monkeypatch):
    monkeypatch.setattr(q, "api", lambda path: [{}] * 100)
    with pytest.raises(q.Blocked, match="истории"):
        q.page("issues/42/comments")


def test_check_holds_lock_after_parent_death(tmp_path):
    import sys
    import time

    root = tmp_path / "queue"
    (tmp_path / "Makefile").write_text(
        "git-check:\n\t@touch started; for n in $$(seq 1 200); do "
        "if test -f release; then touch finished; exit 0; fi; sleep 0.05; done; exit 1\n"
    )
    command = """
import sys, os
from pathlib import Path
from scripts.team.integrate import slot, run_check
os.chdir(sys.argv[1])
with slot(Path("queue"),5) as fd:
    run_check("git-check",fd,os.environ.copy())
"""
    with subprocess.Popen(
        [sys.executable, "-c", command, str(tmp_path)], cwd=Path(q.__file__).resolve().parents[2]
    ) as proc:
        try:
            until = time.monotonic() + 8
            while not (tmp_path / "started").exists():
                assert proc.poll() is None and time.monotonic() < until
                time.sleep(0.01)
            proc.kill()
            proc.wait(timeout=5)
            with pytest.raises(q.Blocked, match="Истекло"), q.slot(root, 0.12, 0.01):
                pytest.fail("Живая проверка потеряла блокировку")
        finally:
            (tmp_path / "release").touch()
        with q.slot(root, 5, 0.02):
            assert (tmp_path / "finished").exists()
