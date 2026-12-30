"""Control-plane dispatcher for pre-enrolled Linux executors.

The device authenticates on a dedicated outbound WSS lane; no Host Bridge
socket or browser credential is exposed. Server and device both persist
intent before effect admission. Unknown results are queried, never replayed.
"""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from aiohttp import WSMsgType, web
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from executor.ledger import OperationLedger
from shared.executor_protocol import (
    MAX_FRAME,
    OPERATIONS,
    VERSION,
    ExecutorBinding,
    Operation,
    canonical,
    identifier,
    parse_result,
    proof_bytes,
    refused,
    unknown,
)
from shared.models import JSONValue, ToolResult


@dataclass(frozen=True)
class DeviceRegistration:
    machine_id: str
    generation: str
    ledger_id: str
    public_key_hex: str

    def __post_init__(self) -> None:
        for value in (self.machine_id, self.generation, self.ledger_id):
            identifier(value)
        if len(bytes.fromhex(self.public_key_hex)) != 32:
            raise ValueError("invalid executor public key")


class _Link:
    def __init__(
        self, ws: web.WebSocketResponse, binding_digest: str, capabilities: frozenset[str]
    ) -> None:
        self.ws = ws
        self.binding_digest = binding_digest
        self.capabilities = capabilities
        self.pending: dict[str, asyncio.Future[ToolResult]] = {}

    async def request(self, wire: dict[str, object], *, timeout: float = 30) -> ToolResult:
        if self.ws.closed or len(self.pending) >= 4:
            return unknown()
        tx = secrets.token_hex(16)
        future: asyncio.Future[ToolResult] = asyncio.get_running_loop().create_future()
        self.pending[tx] = future
        try:
            await self.ws.send_json({**wire, "tx": tx})
            return await asyncio.wait_for(future, timeout=timeout)
        except (OSError, TimeoutError, ConnectionError, RuntimeError):
            return unknown()
        finally:
            self.pending.pop(tx, None)

    def close_pending(self) -> None:
        for future in self.pending.values():
            if not future.done():
                future.set_result(unknown())


class ConnectedExecutorRouter:
    def __init__(
        self,
        bindings: tuple[ExecutorBinding, ...],
        devices: tuple[DeviceRegistration, ...],
        ledger_path: Path,
        *,
        initialize: bool = False,
        verifier_criteria: dict[str, str] | None = None,
    ) -> None:
        self._bindings = {(b.principal_id, b.project_id): b for b in bindings}
        # A physical machine may host multiple dedicated, independently
        # provisioned project workers. A credential pair owns exactly one
        # immutable project binding, never another root on that machine.
        self._devices = {(d.machine_id, d.generation): d for d in devices}
        self._device_bindings = {(b.machine_id, b.generation): b for b in bindings}
        if (
            len(self._bindings) != len(bindings)
            or len(self._devices) != len(devices)
            or len(self._device_bindings) != len(bindings)
            or self._devices.keys() != self._device_bindings.keys()
        ):
            raise ValueError("each executor credential pair requires exactly one binding")
        if len({bytes.fromhex(d.public_key_hex) for d in devices}) != len(devices) or len(
            {d.ledger_id for d in devices}
        ) != len(devices):
            raise ValueError("executor credential or ledger reused across registrations")
        if len({(b.machine_id, b.root_handle) for b in bindings}) != len(bindings):
            raise ValueError("executor root assigned more than once")
        self._verifier_criteria = dict(verifier_criteria or {})
        allowed_digests = {b.digest for b in bindings}
        if any(
            digest not in allowed_digests
            or not isinstance(criterion, str)
            or len(criterion) != 64
            or any(c not in "0123456789abcdef" for c in criterion)
            for digest, criterion in self._verifier_criteria.items()
        ):
            raise ValueError("Invalid trusted verifier criterion")
        identity = hashlib.sha256(
            canonical(
                {
                    "protocol": VERSION,
                    "bindings": sorted(b.digest for b in bindings),
                    **(
                        {"verifier_criteria": self._verifier_criteria}
                        if self._verifier_criteria
                        else {}
                    ),
                    "devices": sorted(
                        (d.machine_id, d.generation, d.ledger_id, d.public_key_hex) for d in devices
                    ),
                }
            )
        ).hexdigest()
        self.ledger = OperationLedger(ledger_path, identity=identity, create=initialize)
        self._links: dict[str, _Link] = {}
        self._unauthenticated = 0
        self._receipt_waiters: dict[tuple[str, str, str, str], asyncio.Future[ToolResult]] = {}

    def binding(self, principal_id: str, project_id: str) -> ExecutorBinding | None:
        return self._bindings.get((principal_id, project_id))

    def _qualified(self, b: ExecutorBinding) -> bool:
        return self.binding(b.principal_id, b.project_id) == b

    def available(self, binding: ExecutorBinding) -> bool:
        link = self._links.get(binding.digest)
        return (
            self._qualified(binding)
            and link is not None
            and not link.ws.closed
            and link.binding_digest == binding.digest
        )

    def criterion_sha256(self, binding: ExecutorBinding) -> str | None:
        return self._verifier_criteria.get(binding.digest) if self._qualified(binding) else None

    def supports(self, binding: ExecutorBinding, name: str) -> bool:
        if name == "executor_verify" and self.criterion_sha256(binding) is None:
            return False
        link = self._links.get(binding.digest)
        return self.available(binding) and link is not None and name in link.capabilities

    def projects(self, principal_id: str) -> tuple[ExecutorBinding, ...]:
        return tuple(b for b in self._bindings.values() if b.principal_id == principal_id)

    def capabilities(self, binding: ExecutorBinding) -> frozenset[str]:
        link = self._links.get(binding.digest)
        return (
            frozenset(name for name in link.capabilities if self.supports(binding, name))
            if self.available(binding) and link is not None
            else frozenset()
        )

    def register_routes(self, app: web.Application) -> None:
        app.router.add_get("/executor/v1/connect", self.connect)

    async def connect(self, request: web.Request) -> web.WebSocketResponse:
        # Authentication is independent of browser session headers or ambient JWT.
        if self._unauthenticated >= 16:
            raise web.HTTPServiceUnavailable()
        self._unauthenticated += 1
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=MAX_FRAME)
        link: _Link | None = None
        auth_slot = True
        try:
            await ws.prepare(request)
            nonce = secrets.token_hex(32)
            await ws.send_json({"type": "challenge", "version": VERSION, "nonce": nonce})
            proof = await ws.receive_json(timeout=5)
            if (
                not isinstance(proof, dict)
                or set(proof)
                != {
                    "type",
                    "version",
                    "machine_id",
                    "generation",
                    "ledger_id",
                    "signature",
                    "binding_digest",
                    "capabilities",
                }
                or proof["type"] != "authenticate"
                or proof["version"] != VERSION
            ):
                raise ValueError("invalid proof")
            machine = identifier(proof["machine_id"])
            generation = identifier(proof["generation"])
            pair = (machine, generation)
            device = self._devices.get(pair)
            assigned = self._device_bindings.get(pair)
            if (
                device is None
                or assigned is None
                or device.ledger_id != identifier(proof["ledger_id"])
            ):
                raise ValueError("unknown device")
            binding_digest = proof["binding_digest"]
            caps = proof["capabilities"]
            if not isinstance(binding_digest, str) or binding_digest != assigned.digest:
                raise ValueError("unknown device project binding")
            if (
                not isinstance(caps, list)
                or not all(isinstance(cap, str) and cap in OPERATIONS for cap in caps)
                or caps != sorted(set(caps))
            ):
                raise ValueError("invalid device capabilities")
            signature = bytes.fromhex(proof["signature"])
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(device.public_key_hex)).verify(
                signature,
                proof_bytes(
                    nonce, machine, device.generation, device.ledger_id, binding_digest, tuple(caps)
                ),
            )
            if binding_digest in self._links:
                raise ValueError("device binding is already connected")
            link = _Link(ws, binding_digest, frozenset(caps))
            self._links[binding_digest] = link
            self._unauthenticated -= 1
            auth_slot = False
            await ws.send_json({"type": "ready", "version": VERSION})
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    break
                wire = msg.json()
                if (
                    not isinstance(wire, dict)
                    or set(wire) != {"type", "tx", "result"}
                    or wire["type"] != "receipt"
                ):
                    break
                tx = identifier(wire["tx"])
                future = link.pending.get(tx)
                if future is None or future.done():
                    # A receipt after local timeout cannot mutate state; explicitly queried later.
                    continue
                future.set_result(parse_result(wire["result"]))
        except (ValueError, TypeError, InvalidSignature, TimeoutError, ConnectionError):
            pass
        finally:
            if auth_slot:
                self._unauthenticated -= 1
            if link is not None:
                link.close_pending()
                if self._links.get(link.binding_digest) is link:
                    del self._links[link.binding_digest]
            await ws.close()
        return ws

    def begin_receipt_wait(
        self,
        binding: ExecutorBinding,
        session_id: str,
        run_id: str,
        operation_id: str,
    ) -> asyncio.Future[ToolResult] | None:
        """App-loop only: ephemeral bridge to the already active worker."""
        key = (binding.digest, session_id, run_id, operation_id)
        if (
            not self._qualified(binding)
            or key in self._receipt_waiters
            or len(self._receipt_waiters) >= 128
        ):
            return None
        future: asyncio.Future[ToolResult] = asyncio.get_running_loop().create_future()
        self._receipt_waiters[key] = future
        return future

    def end_receipt_wait(
        self,
        binding: ExecutorBinding,
        session_id: str,
        run_id: str,
        operation_id: str,
        future: asyncio.Future[ToolResult],
    ) -> None:
        key = (binding.digest, session_id, run_id, operation_id)
        if self._receipt_waiters.get(key) is future:
            del self._receipt_waiters[key]
        if not future.done():
            future.cancel()

    def signal_reconciled_receipt(
        self,
        binding: ExecutorBinding,
        session_id: str,
        run_id: str,
        operation_id: str,
        result: ToolResult,
    ) -> bool:
        """Called only after explicit scoped reconciliation persisted exact digest."""
        future = self._receipt_waiters.get((binding.digest, session_id, run_id, operation_id))
        if future is None or future.done():
            return False
        future.set_result(result)
        return True

    async def dispatch(
        self,
        binding: ExecutorBinding,
        run_id: str,
        operation_id: str,
        name: str,
        args: dict[str, JSONValue],
        *,
        file_limit: int | None = None,
    ) -> ToolResult:
        if not self._qualified(binding):
            return refused("executor_binding_mismatch")
        if name == "executor_verify" and (
            self.criterion_sha256(binding) is None
            or args != {"criterion_sha256": self.criterion_sha256(binding)}
        ):
            return refused("executor_verifier_criterion_mismatch")
        try:
            operation = Operation(binding, run_id, operation_id, name, args, file_limit)
        except (TypeError, ValueError):
            return refused("executor_operation_unqualified")
        link = self._links.get(binding.digest)
        if link is None or link.ws.closed or link.binding_digest != binding.digest:
            try:
                past = self.ledger.lookup(operation)
            except (ValueError, OSError, sqlite3.Error):
                return unknown()
            if past.meta and past.meta.get("reason_code") == "executor_receipt_missing":
                return refused("executor_offline")
            return past
        try:
            if name not in link.capabilities:
                past = self.ledger.lookup(operation)
                if past.meta and past.meta.get("reason_code") == "executor_receipt_missing":
                    return refused("executor_capability_unavailable")
            state, old = self.ledger.reserve(operation)
        except (ValueError, OSError, sqlite3.Error):
            return unknown()
        if state in {"settled", "refused"}:
            assert old is not None
            return old
        # Any outstanding reservation is queried solely by its persisted receipt identity.
        if state == "pending":
            return await self.lookup_receipt(binding, run_id, operation_id)
        result = await link.request(
            {"type": "execute", "operation": operation.wire()},
            timeout=65 if name == "executor_artifact_run" else 30,
        )
        reason = (result.meta or {}).get("reason_code")
        if (result.meta or {}).get("execution_started", True) is None or reason in {
            "executor_receipt_missing",
            "executor_operation_mismatch",
            "executor_binding_mismatch",
        }:
            return unknown()
        try:
            self.ledger.finish(operation, result)
        except (ValueError, OSError, sqlite3.Error):
            return unknown()
        return result

    async def lookup_receipt(
        self, binding: ExecutorBinding, run_id: str, operation_id: str
    ) -> ToolResult:
        """Recover a known durable operation without rehydrating model arguments.

        Only an exact server intent and authenticated same binding may settle.
        A missing receipt is not evidence that dispatch failed to execute.
        """
        if not self._qualified(binding):
            return refused("executor_binding_mismatch")
        try:
            identifier(run_id)
            identifier(operation_id)
            query = self.ledger.receipt_key(binding, run_id, operation_id)
            if query is None:
                return unknown()
            past = self.ledger.lookup_receipt(query)
            if (past.meta or {}).get("reason_code") in {
                "executor_receipt_missing",
                "executor_operation_mismatch",
                "executor_binding_mismatch",
            }:
                return unknown()
            if (past.meta or {}).get("execution_started", True) is not None:
                return past
        except (ValueError, OSError, sqlite3.Error):
            return unknown()
        link = self._links.get(binding.digest)
        if link is None or link.ws.closed or link.binding_digest != binding.digest:
            return unknown()
        result = await link.request({"type": "lookup_receipt", "query": query.wire()})
        reason = (result.meta or {}).get("reason_code")
        if (result.meta or {}).get("execution_started", True) is None or reason in {
            "executor_receipt_missing",
            "executor_operation_mismatch",
            "executor_binding_mismatch",
        }:
            return unknown()
        try:
            self.ledger.finish_receipt(query, result)
        except (ValueError, OSError, sqlite3.Error):
            return unknown()
        return result

    async def stop(self, binding: ExecutorBinding, run_id: str) -> ToolResult:
        if not self._qualified(binding):
            return refused("executor_binding_mismatch")
        identifier(run_id)
        try:
            self.ledger.stop(binding, run_id)
        except (ValueError, OSError, sqlite3.Error):
            return unknown()
        link = self._links.get(binding.digest)
        if link is None or link.ws.closed or link.binding_digest != binding.digest:
            return unknown()
        result = await link.request({"type": "stop", "binding": binding.wire(), "run_id": run_id})
        try:
            if not result.ok or not self.ledger.stop(binding, run_id):
                return unknown()
        except (ValueError, OSError, sqlite3.Error):
            return unknown()
        return result
