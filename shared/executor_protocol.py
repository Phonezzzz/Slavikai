"""Versioned connected-executor messages. All routing fields are server-owned."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import cast

from shared.models import JSONValue, ToolResult

VERSION = 1
MAX_FRAME = 256 * 1024
MAX_REQUEST = 128 * 1024
IDENTIFIER = re.compile(r"[A-Za-z0-9._:@-]{1,128}\Z")
OPERATIONS = frozenset(
    {
        "workspace_read",
        "workspace_list",
        "workspace_write",
        "workspace_patch",
        "workspace_search",
        "workspace_terminal_run",
        "workspace_git_stage",
        "workspace_git_commit",
        "executor_verify",
        "executor_artifact_observe",
        "executor_artifact_run",
    }
)


def canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def identifier(value: object) -> str:
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError("invalid executor identifier")
    return value


@dataclass(frozen=True)
class ExecutorBinding:
    principal_id: str
    project_id: str
    machine_id: str
    generation: str
    epoch: int
    root_handle: str

    def __post_init__(self) -> None:
        for value in (
            self.principal_id,
            self.project_id,
            self.machine_id,
            self.generation,
            self.root_handle,
        ):
            identifier(value)
        if type(self.epoch) is not int or not 1 <= self.epoch <= 2**63 - 1:
            raise ValueError("invalid executor binding epoch")

    def wire(self) -> dict[str, JSONValue]:
        return cast(dict[str, JSONValue], asdict(self))

    @property
    def digest(self) -> str:
        return hashlib.sha256(canonical(self.wire())).hexdigest()


@dataclass(frozen=True)
class Operation:
    binding: ExecutorBinding
    run_id: str
    operation_id: str
    name: str
    args: dict[str, JSONValue]
    file_limit: int | None = None

    def __post_init__(self) -> None:
        identifier(self.run_id)
        identifier(self.operation_id)
        if self.name not in OPERATIONS or type(self.args) is not dict:
            raise ValueError("unqualified executor operation")
        if self.file_limit is not None and (
            type(self.file_limit) is not int or not 1 <= self.file_limit <= 10000
        ):
            raise ValueError("invalid executor file limit")
        if len(canonical(self.wire())) > MAX_REQUEST:
            raise ValueError("executor request exceeds frame budget")

    def wire(self) -> dict[str, JSONValue]:
        return {
            "binding": self.binding.wire(),
            "run_id": self.run_id,
            "operation_id": self.operation_id,
            "name": self.name,
            "args": self.args,
            "file_limit": self.file_limit,
        }

    @classmethod
    def parse(cls, raw: object) -> Operation:
        if not isinstance(raw, dict) or set(raw) != {
            "binding",
            "run_id",
            "operation_id",
            "name",
            "args",
            "file_limit",
        }:
            raise ValueError("malformed executor operation")
        if not isinstance(raw["binding"], dict):
            raise ValueError("malformed executor binding")
        return cls(
            ExecutorBinding(**raw["binding"]),
            raw["run_id"],
            raw["operation_id"],
            raw["name"],
            raw["args"],
            raw["file_limit"],
        )

    @property
    def digest(self) -> str:
        return hashlib.sha256(canonical(self.wire())).hexdigest()


@dataclass(frozen=True)
class ReceiptQuery:
    """Query-only identity: safe to reconstruct from persisted intent, never executes."""

    binding: ExecutorBinding
    run_id: str
    operation_id: str
    operation_digest: str

    def __post_init__(self) -> None:
        identifier(self.run_id)
        identifier(self.operation_id)
        if not isinstance(self.operation_digest, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.operation_digest
        ):
            raise ValueError("invalid receipt digest")

    @classmethod
    def from_operation(cls, operation: Operation) -> ReceiptQuery:
        return cls(operation.binding, operation.run_id, operation.operation_id, operation.digest)

    def wire(self) -> dict[str, JSONValue]:
        return {
            "binding": self.binding.wire(),
            "run_id": self.run_id,
            "operation_id": self.operation_id,
            "operation_digest": self.operation_digest,
        }

    @classmethod
    def parse(cls, raw: object) -> ReceiptQuery:
        if (
            not isinstance(raw, dict)
            or set(raw) != {"binding", "run_id", "operation_id", "operation_digest"}
            or not isinstance(raw["binding"], dict)
        ):
            raise ValueError("invalid receipt query")
        return cls(
            ExecutorBinding(**raw["binding"]),
            raw["run_id"],
            raw["operation_id"],
            raw["operation_digest"],
        )


def proof_bytes(
    nonce: str,
    machine: str,
    generation: str,
    ledger: str,
    binding_digest: str,
    capabilities: tuple[str, ...],
) -> bytes:
    return canonical(
        {
            "protocol": "slavik-executor",
            "version": VERSION,
            "nonce": nonce,
            "machine_id": machine,
            "generation": generation,
            "ledger_id": ledger,
            "binding_digest": binding_digest,
            "capabilities": list(capabilities),
        }
    )


def result_wire(result: ToolResult) -> dict[str, JSONValue]:
    return {"ok": result.ok, "data": result.data, "error": result.error, "meta": result.meta}


def parse_result(value: object) -> ToolResult:
    if (
        not isinstance(value, dict)
        or set(value) != {"ok", "data", "error", "meta"}
        or type(value["ok"]) is not bool
        or not isinstance(value["data"], dict)
        or (value["error"] is not None and not isinstance(value["error"], str))
        or (value["meta"] is not None and not isinstance(value["meta"], dict))
    ):
        raise ValueError("malformed executor receipt")
    return ToolResult(**value)


def refused(code: str) -> ToolResult:
    return ToolResult.failure(code, meta={"reason_code": code, "execution_started": False})


def unknown() -> ToolResult:
    return ToolResult.failure(
        "Executor operation outcome is unconfirmed; inspect its receipt.",
        meta={
            "reason_code": "executor_result_unknown",
            "execution_started": None,
            "execution_review_required": True,
        },
    )
