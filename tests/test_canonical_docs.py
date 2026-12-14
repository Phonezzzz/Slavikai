from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from core.task_run_storage import TaskRunStore
from scripts import check_source_of_truth as checker


def test_documented_schema_matches_fresh_store(tmp_path: Path) -> None:
    db = tmp_path / "runs.sqlite"
    TaskRunStore(db)
    with closing(sqlite3.connect(db)) as conn:
        actual = conn.execute("PRAGMA user_version").fetchone()[0]
    doc = checker.ROOT / "docs/architecture/TASK_RUN_STORAGE_CONTRACT.md"
    assert re.findall(r"Schema version — (\d+)\b", doc.read_text(encoding="utf-8")) == [str(actual)]


@pytest.mark.parametrize("filename", ["TEAM.md", "ENGINES.md", "TRANSITION.md"])
def test_rules_require_team_document(filename: str) -> None:
    agents = (checker.ROOT / "AGENTS.md").read_text(encoding="utf-8")
    path = f"docs/team/{filename}"
    with pytest.raises(ValueError, match="does not require " + re.escape(path)):
        checker._check_canonical_docs(agents.replace(f"`{path}`", "") + f"\n## Other\n`{path}`")


@pytest.fixture
def canonical_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(checker, "ROOT", tmp_path)
    for path in checker.REQUIRED_CANONICAL_DOCS:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    (tmp_path / "docs/architecture/Architecture.md").touch()
    schema = tmp_path / "docs/architecture/TASK_RUN_STORAGE_CONTRACT.md"
    schema.write_text("Schema version — 7", encoding="utf-8")
    store = tmp_path / "core/task_run_storage.py"
    store.parent.mkdir()
    store.write_text(
        "conn.execute('PRAGMA   user_version=7')\n# conn.execute(\"PRAGMA user_version = 99\")\n",
        encoding="utf-8",
    )
    required = "\n".join(f"`{path}`" for path in checker.REQUIRED_CANONICAL_DOCS)
    agents = "## Canonical rules\n" + required
    checker._check_canonical_docs(agents)
    return agents


def test_schema_drift_rejected(tmp_path: Path, canonical_tree: str) -> None:
    schema = tmp_path / "docs/architecture/TASK_RUN_STORAGE_CONTRACT.md"
    schema.write_text("Schema version — 6", encoding="utf-8")
    with pytest.raises(ValueError, match="task run schema documentation drift"):
        checker._check_canonical_docs(canonical_tree)


def test_missing_component_rejected(tmp_path: Path, canonical_tree: str) -> None:
    (tmp_path / "docs/team/ENGINES.md").write_text("`core/removed.py`", encoding="utf-8")
    with pytest.raises(ValueError, match="missing docs/team/ENGINES.md: core/removed.py"):
        checker._check_canonical_docs(canonical_tree)
