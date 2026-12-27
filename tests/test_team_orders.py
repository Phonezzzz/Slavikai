import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.team import integrate as q
from scripts.team import orders as o


def line(**changes):
    return (
        json.dumps(
            dict(
                dict(
                    id="ORD-001",
                    version=1,
                    state="active",
                    targets=["execution", "interaction", "intelligence"],
                    issuer="Owner",
                    date="2026-12-22",
                    proof="queue",
                    text="Use queue",
                    source="Owner",
                ),
                **changes,
            )
        )
        + "\n"
    ).encode()


def test_append_retire_and_scope():
    old = line()
    new = old + line(version=2, targets=["interaction"], text="updated")
    assert o.active(new, old)[0]["version"] == 2
    assert not o.show(o.active(new), "execution")
    assert not o.active(new + line(version=3, state="retired"), new)
    with pytest.raises(ValueError):
        o.active(line(text="mutated"), old)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        line()[:-1],
        line() + line(),
        line(version=2),
        line(version=True),
        line(targets=["unknown"]),
        line(state="retired"),
        line(proof="shell"),
        line(text="bad\nline"),
        line().replace(b"{", b'{"id":"ORD-123",'),
    ],
)
def test_bad_registry(data):
    with pytest.raises(ValueError):
        o.active(data)


def test_ci_enforces_base(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path(o.REGISTER)
    path.parent.mkdir(parents=True)
    path.write_bytes(line(text="edited"))
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"base": {"sha": "a" * 40}}}))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setattr(o, "at", lambda ref: line())
    monkeypatch.setattr("sys.argv", ["orders", "validate"])
    with pytest.raises(ValueError, match="append"):
        o.main()
    path.write_bytes(line() + line(version=2))
    o.main()


def test_manual_and_stale_receipt(tmp_path, monkeypatch):
    root = tmp_path / "private"
    monkeypatch.delenv("SLAVIKAI_ENGINE", raising=False)
    monkeypatch.delenv("ORDER_MANUAL_REASON", raising=False)
    monkeypatch.setattr(o, "at", lambda base: line())
    args = (root, "base", "pr-intelligence-demo", "sha")
    o.acknowledge(*args, "ORD-001@1")
    with pytest.raises(ValueError):
        o.acknowledge(*args, "ORD-001@2")
    with pytest.raises(ValueError, match="No matching"):
        o.gate(*args)
    order = o.active(line())[0]
    o.record(root, order, "intelligence", "applied", "base", "pr-intelligence-demo", "sha", 33)
    o.gate(*args)
    for stale in [
        ("other", "pr-intelligence-demo", "sha"),
        ("base", "pr-intelligence-alt", "sha"),
        ("base", "pr-intelligence-demo", "new"),
    ]:
        with pytest.raises(ValueError):
            o.gate(root, *stale)
    monkeypatch.setattr(o, "at", lambda base: line() + line(version=2))
    with pytest.raises(ValueError):
        o.gate(*args)
    monkeypatch.setenv("ORDER_MANUAL_REASON", "existing PR")
    o.gate(*args)
    assert o.history(root)[-1]["phase"] == "manual"
    assert o.history(root)[-1]["reason"] == "existing PR"
    monkeypatch.setenv("SLAVIKAI_ENGINE", "interaction")
    with pytest.raises(ValueError):
        o.gate(*args)


@pytest.mark.parametrize(
    "mode",
    [
        "ok",
        "delivery",
        "ack",
        "manual",
        "existing",
        "local_only",
        "wrong_sha",
        "wrong_repo",
        "no_ci",
        "not_merged",
        "no_ancestry",
        "old_version",
        "offline",
    ],
)
def test_verify_requires_evidence(tmp_path, mode, monkeypatch, capsys):
    root = tmp_path / "private"
    row = o.active(line())[0]
    branch = "pr-execution-example"
    phases = {
        "delivery": ["delivered"],
        "ack": ["acknowledged"],
        "manual": ["manual"],
        "existing": ["existing_pr", "existing_local_pass"],
        "local_only": ["local_pass"],
    }.get(mode, ["applied", "local_pass"])
    for phase in phases:
        o.record(root, row, "execution", phase, "base", branch, "sha", 42)

    def api(path):
        assert path == "pulls/42"
        if mode == "offline":
            raise q.Blocked("offline")
        return {
            "merged": mode != "not_merged",
            "head": {"repo": {"id": q.REPO_ID}, "ref": branch, "sha": "sha"},
            "merge_commit_sha": "bad" if mode == "wrong_sha" else "sha",
            "base": {"ref": "main", "repo": {"id": 0 if mode == "wrong_repo" else q.REPO_ID}},
        }

    def git(*args):
        if mode == "no_ancestry":
            raise subprocess.CalledProcessError(1, args)
        return ""

    monkeypatch.setattr(q, "api", api)
    monkeypatch.setattr(q, "ci", lambda b, s: mode != "no_ci")
    monkeypatch.setattr(o, "git", git)
    o.status(root, [dict(row, version=2) if mode == "old_version" else row], "main")
    out = capsys.readouterr().out
    assert (" verified " in out) == (mode == "ok")
    assert "interaction no evidence" in out


def test_governance_name_does_not_skip_gate(tmp_path, monkeypatch):
    monkeypatch.delenv("SLAVIKAI_ENGINE", raising=False)
    monkeypatch.delenv("ORDER_MANUAL_REASON", raising=False)
    monkeypatch.setattr(o, "at", lambda base: line())
    root = tmp_path / "queue"
    with pytest.raises(ValueError, match="No matching"):
        o.gate(root, "base", "pr-governance-demo", "sha")
    monkeypatch.setenv("ORDER_MANUAL_REASON", "governance")
    o.gate(root, "base", "pr-governance-demo", "sha")
    assert o.history(root)[0]["engine"] == "governance"


def test_notice_is_not_queue(tmp_path, monkeypatch):
    monkeypatch.delenv("SLAVIKAI_ENGINE", raising=False)
    monkeypatch.setattr(o, "at", lambda base: line(proof="notice"))
    root = tmp_path / "queue"
    o.gate(root, "base", "pr-e04-t05-demo", "sha")
    assert [(e["phase"], e["engine"]) for e in o.history(root)] == [("delivered", "execution")]


def test_fresh_main_after_restart(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("SLAVIKAI_ENGINE", raising=False)
    monkeypatch.setattr(o, "ROOT", tmp_path / "queue")
    monkeypatch.setattr("sys.argv", ["orders", "preflight"])
    calls = []

    def run(*args):
        calls.append(args)
        if args[0] == "branch":
            return "pr-interaction-demo"
        if args[0] == "rev-parse":
            return "fresh" if args[-1] != "HEAD" else "old"
        if args[0] == "merge-base":
            raise subprocess.CalledProcessError(1, args)
        return ""

    monkeypatch.setattr(o, "git", run)
    monkeypatch.setattr(o, "at", lambda ref: line(text=ref))
    with pytest.raises(subprocess.CalledProcessError):
        o.main()
    assert calls[0] == ("fetch", "origin", "main")
    assert "fresh" in capsys.readouterr().out
    assert o.history(o.ROOT)[0]["base"] == "fresh"


def test_cross_engine_scope_shows_all_notices_without_impersonation(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("SLAVIKAI_ENGINE", raising=False)
    monkeypatch.setenv("SLAVIKAI_ORDER_SCOPE", "cross-engine")
    data = (
        line()
        + line(version=2, state="retired", proof="notice")
        + line(id="ORD-002", proof="notice", targets=["execution"], text="execution notice")
        + line(id="ORD-003", proof="notice", targets=["interaction"], text="interaction notice")
        + line(id="ORD-004", proof="notice", targets=["intelligence"], text="intelligence notice")
    )
    monkeypatch.setattr(o, "at", lambda base: data)
    args = (tmp_path / "private", "base", "dot/owner-batch", "sha")
    o.gate(*args)
    out = capsys.readouterr().out
    assert all(f"{engine} notice" in out for engine in o.ENGINES)
    assert "ORD-001" not in out
    assert o.history(args[0]) == []
    with pytest.raises(ValueError, match="cross-engine.*ack"):
        o.acknowledge(*args, "ORD-002@1")
    assert o.history(args[0]) == []


def test_cross_engine_scope_cannot_skip_queue_proof(tmp_path, monkeypatch):
    monkeypatch.delenv("SLAVIKAI_ENGINE", raising=False)
    monkeypatch.setenv("SLAVIKAI_ORDER_SCOPE", "cross-engine")
    monkeypatch.setenv("ORDER_MANUAL_REASON", "must not bypass queue by changing scope")
    monkeypatch.setattr(o, "at", lambda base: line(targets=["execution"]))
    args = (tmp_path / "private", "base", "dot/owner-batch", "sha")
    with pytest.raises(ValueError, match="cross-engine.*queue"):
        o.gate(*args)
    assert o.history(args[0]) == []


@pytest.mark.parametrize(
    "branch, explicit_engine, scope",
    [
        ("pr-execution-demo", "", "cross-engine"),
        ("pr-governance-demo", "", "cross-engine"),
        ("dot/owner-batch", "intelligence", "cross-engine"),
        ("dot/owner-batch", "", "unknown"),
    ],
)
def test_cross_engine_scope_is_explicit_and_unambiguous(
    tmp_path, monkeypatch, branch, explicit_engine, scope
):
    monkeypatch.setenv("SLAVIKAI_ENGINE", explicit_engine)
    monkeypatch.setenv("SLAVIKAI_ORDER_SCOPE", scope)
    monkeypatch.setattr(o, "at", lambda base: line(proof="notice"))
    with pytest.raises(ValueError, match="SLAVIKAI_ORDER_SCOPE"):
        o.gate(tmp_path / "private", "base", branch, "sha")


@pytest.mark.parametrize("command_variable", [False, True])
@pytest.mark.parametrize("proof", ["notice", "queue"])
def test_git_check_scope_is_confined_to_order_gate(tmp_path, command_variable, proof):
    project = Path(__file__).resolve().parents[1]
    source = tmp_path / "source"
    source.mkdir()
    makefile = (project / "Makefile").read_text()
    # Exercise the actual git-check recipe and the actual orders module with
    # a real local upstream. Replace only the expensive check target with
    # an environment observation; all preceding admission checks still run.
    check_target = "check: candidate-check ui-test test\n"
    assert makefile.count(check_target) == 1
    (source / "Makefile").write_text(
        makefile.replace(
            check_target,
            'check:\n\t@test -z "$${SLAVIKAI_ORDER_SCOPE-}"\n'
            '\t@test "$$SCOPE_TEST_SENTINEL" = retained\n'
            "\t@echo recursive-check-ran\n",
        )
    )
    script = source / "scripts" / "team" / "orders.py"
    script.parent.mkdir(parents=True)
    script.write_bytes((project / "scripts" / "team" / "orders.py").read_bytes())
    register = source / o.REGISTER
    register.parent.mkdir(parents=True)
    register.write_bytes(line(proof=proof, text="gate-notice"))
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "MAKEFLAGS",
            "MFLAGS",
            "MAKEOVERRIDES",
            "MAKELEVEL",
            "SLAVIKAI_ENGINE",
            "SLAVIKAI_ORDER_SCOPE",
        }
    }
    env.update(
        PYTHON=sys.executable,
        SCOPE_TEST_SENTINEL="retained",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL="/dev/null",
    )

    def git(cwd, *args):
        subprocess.run(
            ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", *args],
            cwd=cwd,
            env=env,
            check=True,
            capture_output=True,
        )

    git(source, "init", "--initial-branch=main")
    git(source, "config", "user.name", "Fixture")
    git(source, "config", "user.email", "fixture@example.test")
    git(source, "add", ".")
    git(source, "commit", "-m", "local fixture")
    branch = "dot/owner-batch"
    git(source, "branch", branch)
    bare = tmp_path / "origin.git"
    git(tmp_path, "clone", "--bare", str(source), str(bare))
    worktree = tmp_path / "worktree"
    git(tmp_path, "clone", "--branch", branch, str(bare), str(worktree))
    command = ["make", "git-check"]
    if command_variable:
        command.append("SLAVIKAI_ORDER_SCOPE=cross-engine")
    else:
        env["SLAVIKAI_ORDER_SCOPE"] = "cross-engine"
    outcome = subprocess.run(command, cwd=worktree, env=env, text=True, capture_output=True)
    assert "gate-notice" in outcome.stdout
    if proof == "queue":
        assert outcome.returncode != 0
        assert "cross-engine scope cannot satisfy active queue proof" in outcome.stderr
        assert "recursive-check-ran" not in outcome.stdout
        assert "OK: PR branch is ready to merge." not in outcome.stdout
    else:
        assert outcome.returncode == 0, outcome.stdout + outcome.stderr
        assert "recursive-check-ran" in outcome.stdout
        assert "OK: PR branch is ready to merge." in outcome.stdout
