"""Synthetic migration-fixture helper only; never a product downgrade."""

import sqlite3

from core.task_run_storage import (
    _ORDINARY_ASK_V17_NAMES,
    _PROVIDER_BUDGET_SCHEMA,
    _UI_REFERENCE_DORMANT_GUARDS,
    _UI_REFERENCE_ORIGIN_SCHEMA,
)


def empty_v16_to_v15_fixture(conn: sqlite3.Connection) -> None:
    # Old tests construct historical schema fixtures by removing only newer
    # artifacts from a new empty-version store. Never discard qualified rows.
    for table in _ORDINARY_ASK_V17_NAMES:
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    assert (
        conn.execute("SELECT 1 FROM run_ui_goal_origins WHERE kind!='ui_reference'").fetchone()
        is None
    )
    for table in reversed(_ORDINARY_ASK_V17_NAMES):
        conn.execute(f"DROP TABLE {table}")
    guards = _UI_REFERENCE_DORMANT_GUARDS + _PROVIDER_BUDGET_SCHEMA[-2:]
    for sql in _UI_REFERENCE_ORIGIN_SCHEMA[1:] + guards:
        conn.execute(f"DROP TRIGGER {sql.split()[2]}")
    conn.execute("ALTER TABLE run_ui_goal_origins RENAME TO run_ui_goal_origins_v16_fixture")
    conn.execute(_UI_REFERENCE_ORIGIN_SCHEMA[0])
    conn.execute("INSERT INTO run_ui_goal_origins SELECT * FROM run_ui_goal_origins_v16_fixture")
    conn.execute("DROP TABLE run_ui_goal_origins_v16_fixture")
    for sql in _UI_REFERENCE_ORIGIN_SCHEMA[1:] + guards:
        conn.execute(sql)
    conn.execute("PRAGMA user_version=15")
