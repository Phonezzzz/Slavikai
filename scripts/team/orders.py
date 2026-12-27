"""Versioned team orders. Only data from main, never commands from the register."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import time
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

REGISTER = "docs/team/orders.jsonl"
ENGINES = ("execution", "interaction", "intelligence")
ROOT = Path.home() / ".local/state/slavikai/integration"
Order = dict[str, Any]


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, timeout=90).rstrip("\n")


def fields(pairs: list[tuple[str, Any]]) -> Order:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate key")
    return row


def active(data: bytes, previous: bytes = b"") -> list[Order]:
    if not data.endswith(b"\n") or not data.startswith(previous):
        raise ValueError("orders.jsonl: append complete lines only")
    latest: dict[str, Order] = {}
    for line in data.decode().splitlines():
        row = json.loads(line, object_pairs_hook=fields)
        if not isinstance(row, dict) or set(row) != {
            "id",
            "version",
            "state",
            "issuer",
            "date",
            "targets",
            "proof",
            "text",
            "source",
        }:
            raise ValueError("invalid order fields")
        if not all(
            isinstance(v, str) and v.strip() and v.isprintable()
            for k, v in row.items()
            if k not in ("targets", "version")
        ):
            raise ValueError("invalid order text")
        date.fromisoformat(row["date"])
        key, targets = row["id"], row["targets"]
        if (
            not re.fullmatch(r"ORD-[0-9]{3,}", key)
            or type(row["version"]) is not int
            or row["version"] != latest.get(key, {}).get("version", 0) + 1
            or row["state"] not in ("active", "retired")
            or (key not in latest and row["state"] == "retired")
            or row["issuer"] != "Owner"
            or row["proof"] not in ("queue", "notice")
            or not isinstance(targets, list)
            or not targets
            or not all(t in ENGINES for t in targets)
            or len(set(targets)) != len(targets)
        ):
            raise ValueError(f"invalid order or version: {key}")
        latest[key] = row
    return [v for v in latest.values() if v["state"] == "active"]


def at(ref: str) -> bytes:
    if not git("ls-tree", ref, "--", REGISTER):
        return b""
    return subprocess.check_output(["git", "show", f"{ref}:{REGISTER}"], timeout=30)


def engine(branch: str) -> str:
    explicit = os.getenv("SLAVIKAI_ENGINE", "")
    found = re.match(r"pr-(execution|interaction|intelligence|e04)(?:-|/|$)", branch)
    inferred = found[1] if found else ""
    if inferred == "e04":
        inferred = "execution"
    if explicit and (explicit not in ENGINES or (inferred and inferred != explicit)):
        raise ValueError("SLAVIKAI_ENGINE conflicts with branch or is invalid")
    return inferred or explicit


def cross_engine_scope(branch: str, who: str) -> bool:
    scope = os.getenv("SLAVIKAI_ORDER_SCOPE", "")
    if not scope:
        return False
    if scope != "cross-engine" or who or branch.startswith("pr-governance-"):
        raise ValueError("SLAVIKAI_ORDER_SCOPE conflicts with engine or governance classification")
    return True


def record(
    root: Path,
    order: Order,
    who: str,
    phase: str,
    base: str,
    branch: str,
    sha: str,
    pr: int = 0,
    reason: str = "",
) -> None:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    s = root.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError("orders require private queue directory")
    with closing(sqlite3.connect(root / "orders.db", timeout=10)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS events (
            ts INTEGER, name TEXT, version INTEGER, engine TEXT, phase TEXT,
            base TEXT, branch TEXT, sha TEXT, pr INTEGER, reason TEXT)""")
        db.execute(
            "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                time.time_ns(),
                order["id"],
                order["version"],
                who,
                phase,
                base,
                branch,
                sha,
                pr,
                reason,
            ),
        )


def show(rows: list[Order], who: str) -> list[Order]:
    applicable = []
    for row in rows:
        if who and who not in row["targets"]:
            continue
        print(
            f"{row['id']} v{row['version']} [{', '.join(row['targets'])}] {row['text']}", flush=True
        )
        if who:
            applicable.append(row)
    return applicable


def deliver(root: Path, base: str, branch: str, sha: str) -> list[Order]:
    who = engine(branch)
    cross_engine = cross_engine_scope(branch, who)
    data = at(base)
    if not data and not git("ls-tree", base, "--", REGISTER):
        print("No orders register on this base yet.")
        return []
    orders = active(data)
    rows = show(orders, who)
    if cross_engine:
        # Aggregate display is not attribution to another engine. Queue-proof
        # orders cannot be satisfied by this notice-only classification.
        if any(row["proof"] == "queue" for row in orders):
            raise ValueError("cross-engine scope cannot satisfy active queue proof")
        return []
    if not who:
        if branch.startswith("pr-governance-"):
            return [r for r in orders if r["proof"] == "queue"]
        raise ValueError("Set SLAVIKAI_ENGINE=execution, interaction or intelligence")
    for row in rows:
        record(root, row, who, "delivered", base, branch, sha)
    return [r for r in rows if r["proof"] == "queue"]


def history(root: Path) -> list[sqlite3.Row]:
    path = root / "orders.db"
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return db.execute("SELECT * FROM events ORDER BY rowid").fetchall()


def acknowledge(root: Path, base: str, branch: str, sha: str, key: str) -> None:
    who = engine(branch)
    if cross_engine_scope(branch, who):
        raise ValueError("cross-engine scope cannot acknowledge on behalf of an engine")
    for row in show(active(at(base)), who):
        if key == f"{row['id']}@{row['version']}":
            record(root, row, who, "acknowledged", base, branch, sha)
            return
    raise ValueError("ACK must name a current order for your engine, e.g. ORD-001@1")


def gate(root: Path, base: str, branch: str, sha: str) -> None:
    rows = deliver(root, base, branch, sha)
    reason = os.getenv("ORDER_MANUAL_REASON", "").strip()
    for row in rows:
        who = engine(branch) or "governance"
        if any(
            (e["name"], e["version"], e["engine"], e["base"], e["branch"], e["sha"])
            == (row["id"], row["version"], who, base, branch, sha)
            and e["phase"] in ("applied", "existing_pr")
            for e in history(root)
        ):
            continue
        if not reason or not reason.isprintable() or len(reason) > 300:
            raise ValueError(
                "No matching queue event. Use scripts/team/integrate.py or explain "
                "the manual exception in ORDER_MANUAL_REASON (1–300 characters)."
            )
        record(root, row, who, "manual", base, branch, sha, reason=reason)
        print("Manual exception recorded; not evidence of queue use.")


def status(root: Path, rows: list[Order], main: str) -> None:
    from . import integrate as q

    events = history(root)
    for row in rows:
        targets = list(row["targets"])
        if any(
            e["engine"] == "governance"
            and e["name"] == row["id"]
            and e["version"] == row["version"]
            for e in events
        ):
            targets.append("governance")
        for who in targets:
            label = f"{row['id']} v{row['version']} {who}"
            relevant = [
                e
                for e in events
                if (e["name"], e["version"], e["engine"]) == (row["id"], row["version"], who)
            ]
            if not relevant:
                print(label, "no evidence")
            applied = set()
            for e in relevant:
                phase = e["phase"]
                key = (e["base"], e["branch"], e["sha"], e["pr"])
                if phase == "applied":
                    applied.add(key)
                if phase == "local_pass" and key in applied and row["proof"] == "queue":
                    try:
                        pr = q.api(f"pulls/{e['pr']}")
                        if (
                            pr["merged"] is True
                            and pr["base"]["ref"] == "main"
                            and pr["head"]["repo"]["id"] == pr["base"]["repo"]["id"] == q.REPO_ID
                            and pr["head"]["ref"] == e["branch"]
                            and pr["head"]["sha"] == pr["merge_commit_sha"] == e["sha"]
                            and q.ci(e["branch"], e["sha"])
                        ):
                            git("merge-base", "--is-ancestor", e["base"], e["sha"])
                            git("merge-base", "--is-ancestor", e["sha"], main)
                            phase = "verified"
                    except (q.Blocked, KeyError, ValueError, TypeError, subprocess.SubprocessError):
                        phase = "local_pass (verification unavailable)"
                print(
                    label,
                    datetime.fromtimestamp(e["ts"] / 1e9, UTC).isoformat(timespec="seconds"),
                    phase,
                    e["branch"],
                    e["sha"],
                    f"https://github.com/{q.REPO}/pull/{e['pr']}" if e["pr"] else "-",
                    e["reason"],
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("validate", "show", "preflight", "gate", "status", "ack")
    )
    args = parser.parse_args()
    if args.action == "validate":
        previous = b""
        if os.getenv("GITHUB_EVENT_NAME") == "pull_request":
            base = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"][
                "base"
            ]["sha"]
            if not re.fullmatch("[0-9a-f]{40}", base):
                raise ValueError("invalid CI base")
            previous = at(base)
        active(Path(REGISTER).read_bytes(), previous)
        return
    if args.action != "gate":
        git("fetch", "origin", "main")
    base = git("rev-parse", "refs/remotes/origin/main")
    branch = git("branch", "--show-current")
    sha = git("rev-parse", "HEAD")
    if args.action == "ack":
        acknowledge(ROOT, base, branch, sha, os.getenv("ACK", ""))
    elif args.action == "gate":
        gate(ROOT, base, branch, sha)
    elif args.action == "preflight":
        deliver(ROOT, base, branch, sha)
        git("merge-base", "--is-ancestor", base, sha)
    elif args.action == "status":
        status(ROOT, active(at(base)), base)
    else:
        show(active(at(base)), "")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as error:
        sys.exit(f"Orders: {error}")
