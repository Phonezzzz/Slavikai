"""Durable operation-ID reservation and STOP fences; no automatic replay."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from shared.executor_protocol import (
    ExecutorBinding,
    Operation,
    ReceiptQuery,
    canonical,
    parse_result,
    refused,
    result_wire,
    unknown,
)
from shared.models import ToolResult


class OperationLedger:
    def __init__(self, path: Path, *, identity: str, create: bool) -> None:
        self.path = path.absolute()
        if self.path.parent.resolve() != self.path.parent:
            raise ValueError("ledger parent must be canonical")
        info = self.path.parent.stat()
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("ledger parent must be private and owned")
        if create:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            os.close(fd)
        else:
            info = self.path.lstat()
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or info.st_nlink != 1
            ):
                raise ValueError("unsafe executor ledger")
        info = self.path.lstat()
        self._file_identity = (info.st_dev, info.st_ino)
        with self.transaction() as con:
            if create:
                con.execute("CREATE TABLE identity(value TEXT NOT NULL)")
                con.execute("INSERT INTO identity VALUES(?)", (identity,))
                con.execute(
                    "CREATE TABLE operations(id TEXT PRIMARY KEY, digest TEXT NOT NULL, "
                    "binding TEXT NOT NULL, run TEXT NOT NULL, result TEXT)"
                )
                con.execute(
                    "CREATE TABLE fences(binding TEXT NOT NULL, run TEXT NOT NULL, "
                    "PRIMARY KEY(binding,run))"
                )
                con.execute(
                    "CREATE TABLE file_paths(binding TEXT NOT NULL, run TEXT NOT NULL, "
                    "path TEXT NOT NULL, PRIMARY KEY(binding,run,path))"
                )
                con.execute(
                    "CREATE TABLE run_limits(binding TEXT NOT NULL, run TEXT NOT NULL, "
                    "max_paths INTEGER NOT NULL, PRIMARY KEY(binding,run))"
                )
            elif con.execute("SELECT value FROM identity").fetchall() != [(identity,)]:
                raise ValueError("executor ledger identity mismatch")
        if create:
            parent = os.open(
                self.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
            )
            try:
                os.fsync(parent)
            finally:
                os.close(parent)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        info = self.path.lstat()
        if (
            (info.st_dev, info.st_ino) != self._file_identity
            or not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
        ):
            raise ValueError("executor ledger identity changed")
        con = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=5)
        try:
            con.execute("PRAGMA synchronous=FULL")
            con.execute("BEGIN IMMEDIATE")
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()

    @staticmethod
    def _record_refusal(
        con: sqlite3.Connection, operation: Operation, code: str
    ) -> tuple[str, ToolResult]:
        result = refused(code)
        con.execute(
            "INSERT INTO operations VALUES(?,?,?,?,?)",
            (
                operation.operation_id,
                operation.digest,
                operation.binding.digest,
                operation.run_id,
                canonical(result_wire(result)).decode(),
            ),
        )
        return "refused", result

    def reject(self, operation: Operation, code: str) -> ToolResult:
        """Record pre-admission refusal only if the operation has never been reserved."""
        with self.transaction() as con:
            found = con.execute(
                "SELECT digest,result FROM operations WHERE id=?", (operation.operation_id,)
            ).fetchone()
            if found is not None:
                if found[0] != operation.digest:
                    return refused("executor_operation_mismatch")
                return unknown() if found[1] is None else parse_result(json.loads(found[1]))
            return self._record_refusal(con, operation, code)[1]

    def reserve(
        self, operation: Operation, *, max_changed_paths: int | None = None
    ) -> tuple[str, ToolResult | None]:
        with self.transaction() as con:
            found = con.execute(
                "SELECT digest,result FROM operations WHERE id=?", (operation.operation_id,)
            ).fetchone()
            if found is not None:
                if found[0] != operation.digest:
                    return "refused", refused("executor_operation_mismatch")
                if found[1] is None:
                    return "pending", unknown()
                return "settled", parse_result(json.loads(found[1]))
            if con.execute(
                "SELECT 1 FROM fences WHERE binding=? AND run=?",
                (operation.binding.digest, operation.run_id),
            ).fetchone():
                return self._record_refusal(con, operation, "executor_run_stopped")
            if con.execute(
                "SELECT 1 FROM operations WHERE binding=? AND result IS NULL",
                (operation.binding.digest,),
            ).fetchone():
                return self._record_refusal(con, operation, "executor_unresolved_operation")
            if max_changed_paths is not None and operation.name in {
                "workspace_write",
                "workspace_patch",
                "executor_artifact_run",
            }:
                path = operation.args.get(
                    "output_path" if operation.name == "executor_artifact_run" else "path"
                )
                if not isinstance(path, str) or not path or len(path) > 1024:
                    return self._record_refusal(con, operation, "invalid_executor_path")
                pair = (operation.binding.digest, operation.run_id)
                limit = min(max_changed_paths, operation.file_limit or max_changed_paths)
                con.execute(
                    "INSERT INTO run_limits VALUES(?,?,?) ON CONFLICT(binding,run) "
                    "DO UPDATE SET max_paths=min(max_paths,excluded.max_paths)",
                    (*pair, limit),
                )
                limit = con.execute(
                    "SELECT max_paths FROM run_limits WHERE binding=? AND run=?", pair
                ).fetchone()[0]
                count = con.execute(
                    "SELECT count(*) FROM file_paths WHERE binding=? AND run=?", pair
                ).fetchone()[0]
                found_path = con.execute(
                    "SELECT 1 FROM file_paths WHERE binding=? AND run=? AND path=?", (*pair, path)
                ).fetchone()
                if found_path is None and count >= limit:
                    return self._record_refusal(con, operation, "executor_file_budget_exhausted")
                con.execute("INSERT OR IGNORE INTO file_paths VALUES(?,?,?)", (*pair, path))
            con.execute(
                "INSERT INTO operations VALUES(?,?,?,?,NULL)",
                (
                    operation.operation_id,
                    operation.digest,
                    operation.binding.digest,
                    operation.run_id,
                ),
            )
            return "new", None

    def receipt_key(
        self, binding: ExecutorBinding, run_id: str, operation_id: str
    ) -> ReceiptQuery | None:
        with self.transaction() as con:
            row = con.execute(
                "SELECT digest FROM operations WHERE id=? AND binding=? AND run=?",
                (operation_id, binding.digest, run_id),
            ).fetchone()
            return None if row is None else ReceiptQuery(binding, run_id, operation_id, row[0])

    def finish(self, operation: Operation, result: ToolResult) -> None:
        self.finish_receipt(ReceiptQuery.from_operation(operation), result)

    def finish_receipt(self, query: ReceiptQuery, result: ToolResult) -> None:
        encoded = canonical(result_wire(result)).decode()
        with self.transaction() as con:
            changed = con.execute(
                "UPDATE operations SET result=? WHERE id=? AND digest=? "
                "AND binding=? AND run=? AND result IS NULL",
                (
                    encoded,
                    query.operation_id,
                    query.operation_digest,
                    query.binding.digest,
                    query.run_id,
                ),
            ).rowcount
            if changed != 1:
                row = con.execute(
                    "SELECT digest,result,binding,run FROM operations WHERE id=?",
                    (query.operation_id,),
                ).fetchone()
                if row != (query.operation_digest, encoded, query.binding.digest, query.run_id):
                    raise ValueError("executor settlement mismatch")

    def lookup(self, operation: Operation) -> ToolResult:
        return self.lookup_receipt(ReceiptQuery.from_operation(operation))

    def lookup_receipt(self, query: ReceiptQuery) -> ToolResult:
        with self.transaction() as con:
            row = con.execute(
                "SELECT digest,result,binding,run FROM operations WHERE id=?", (query.operation_id,)
            ).fetchone()
            if row is None:
                return refused("executor_receipt_missing")
            if (row[0], row[2], row[3]) != (
                query.operation_digest,
                query.binding.digest,
                query.run_id,
            ):
                return refused("executor_operation_mismatch")
            return unknown() if row[1] is None else parse_result(json.loads(row[1]))

    def stop(self, binding: ExecutorBinding, run_id: str) -> bool:
        with self.transaction() as con:
            con.execute("INSERT OR IGNORE INTO fences VALUES(?,?)", (binding.digest, run_id))
            return not bool(
                con.execute(
                    "SELECT 1 FROM operations WHERE binding=? AND run=? AND result IS NULL",
                    (binding.digest, run_id),
                ).fetchone()
            )
