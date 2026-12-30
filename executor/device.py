"""Outbound-only authenticated device worker for a locally provisioned project."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from executor.files import PinnedFiles, root_identity
from executor.ledger import OperationLedger
from executor.processes import QualifiedRunner
from host_bridge.fs import CancelToken
from shared.executor_protocol import (
    MAX_FRAME,
    VERSION,
    ExecutorBinding,
    Operation,
    ReceiptQuery,
    canonical,
    identifier,
    proof_bytes,
    refused,
    result_wire,
    unknown,
)
from shared.models import ToolResult


class DeviceExecutor:
    def __init__(
        self,
        path: Path,
        key: Ed25519PrivateKey,
        binding: ExecutorBinding,
        root: Path,
        ledger_id: str,
        *,
        create: bool,
        writable: bool = True,
        max_changed_paths: int = 64,
        processes: QualifiedRunner | None = None,
    ) -> None:
        if type(max_changed_paths) is not int or not 1 <= max_changed_paths <= 10000:
            raise ValueError("invalid local file limit")
        self.max_changed_paths = max_changed_paths
        self.key = key
        self.binding = binding
        self.ledger_id = identifier(ledger_id)
        public_key = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
        inode = root_identity(root)
        if path.absolute().is_relative_to(root):
            raise ValueError("executor ledger must not be in the model workspace")
        identity = hashlib.sha256(
            canonical(
                {
                    "binding": binding.wire(),
                    "ledger_id": ledger_id,
                    "public_key": public_key,
                    "root_inode": inode,
                    "writable": writable,
                    "max_changed_paths": max_changed_paths,
                }
            )
        ).hexdigest()
        self.ledger = OperationLedger(path, identity=identity, create=create)
        self.files = PinnedFiles(root, inode, writable=writable)
        self.writable = writable
        self.processes = processes
        if processes is not None and (
            processes.root != root
            or processes.principal_id != binding.principal_id
            or processes.root_inode != inode
        ):
            raise ValueError("executor process binding mismatch")
        self._active: dict[str, CancelToken] = {}
        self._lock = threading.Lock()
        self._connection: str | None = None

    @classmethod
    def create(
        cls,
        path: Path,
        key: Ed25519PrivateKey,
        binding: ExecutorBinding,
        root: Path,
        *,
        writable: bool = True,
        max_changed_paths: int = 64,
        processes: QualifiedRunner | None = None,
    ) -> DeviceExecutor:
        return cls(
            path,
            key,
            binding,
            root,
            secrets.token_hex(16),
            create=True,
            writable=writable,
            max_changed_paths=max_changed_paths,
            processes=processes,
        )

    def capabilities(self) -> frozenset[str]:
        names = {"workspace_list", "workspace_read", "workspace_search"}
        if self.writable:
            names.update({"workspace_write", "workspace_patch"})
        if self.processes is not None:
            names.update(self.processes.capabilities())
        if not self.writable:
            names.difference_update(
                {"workspace_git_stage", "workspace_git_commit", "executor_artifact_run"}
            )
        return frozenset(names)

    def execute(self, operation: Operation, connection: str | None = None) -> ToolResult:
        if operation.binding != self.binding:
            return refused("executor_binding_mismatch")
        if (
            operation.name
            in {
                "workspace_write",
                "workspace_patch",
                "workspace_git_stage",
                "workspace_git_commit",
                "executor_artifact_run",
            }
            and not self.writable
        ):
            return self.ledger.reject(operation, "executor_root_read_only")
        with self._lock:
            if connection is not None and self._connection != connection:
                return self.ledger.reject(operation, "executor_connection_lost")
            state, existing = self.ledger.reserve(
                operation, max_changed_paths=self.max_changed_paths
            )
            if state != "new":
                assert existing is not None
                return existing
            duration = 25
            if (
                operation.name == "executor_artifact_run"
                and self.processes is not None
                and self.processes.artifact is not None
            ):
                duration = self.processes.artifact.timeout_seconds + 10
            token = CancelToken(
                deadline=time.monotonic() + duration, request_id=operation.operation_id
            )
            self._active[operation.run_id] = token
        try:
            if operation.name in {"workspace_git_stage", "workspace_git_commit"}:
                paths = operation.args.get("paths")
                limit = min(self.max_changed_paths, operation.file_limit or self.max_changed_paths)
                if isinstance(paths, list) and len(paths) > limit:
                    result = refused("executor_git_path_budget_exhausted")
                elif self.processes is None:
                    result = refused("executor_process_unavailable")
                else:
                    result = self.processes.execute(operation, token)
            elif operation.name in {
                "workspace_terminal_run",
                "executor_verify",
                "executor_artifact_observe",
                "executor_artifact_run",
            }:
                result = (
                    self.processes.execute(operation, token)
                    if self.processes is not None
                    else refused("executor_process_unavailable")
                )
            else:
                result = self.files.execute(operation, token)
            # A partial/unknown outcome stays an unresolved durable reservation.
            if result.meta is None or result.meta.get("execution_started", True) is not None:
                self.ledger.finish(operation, result)
            return result
        except Exception:
            return unknown()
        finally:
            with self._lock:
                self._active.pop(operation.run_id, None)

    def lookup(self, operation: Operation) -> ToolResult:
        if operation.binding != self.binding:
            return refused("executor_binding_mismatch")
        return self.ledger.lookup(operation)

    def lookup_receipt(self, query: ReceiptQuery) -> ToolResult:
        if query.binding != self.binding:
            return refused("executor_binding_mismatch")
        return self.ledger.lookup_receipt(query)

    def stop(self, binding: ExecutorBinding, run_id: str) -> ToolResult:
        if binding != self.binding:
            return refused("executor_binding_mismatch")
        with self._lock:
            settled = self.ledger.stop(binding, run_id)
            token = self._active.get(run_id)
            if token is not None:
                token.cancel()
            if token is not None or not settled:
                return unknown()
            return ToolResult.success({"state": "stopped", "fence": True})

    async def connect_once(self, url: str, *, allow_insecure_loopback: bool = False) -> None:
        parsed = urlsplit(url)
        if parsed.scheme not in {"https", "wss"} and not (
            allow_insecure_loopback
            and parsed.scheme in {"http", "ws"}
            and parsed.hostname in {"127.0.0.1", "::1"}
        ):
            raise ValueError("executor transport requires server-authenticated TLS")
        if parsed.username or parsed.password or parsed.fragment or parsed.query:
            raise ValueError("invalid executor endpoint")
        tasks: set[asyncio.Task[None]] = set()
        send_lock = asyncio.Lock()
        trace = aiohttp.TraceConfig()

        async def reject_redirect(
            session: aiohttp.ClientSession, context: object, params: object
        ) -> None:
            raise ValueError("executor endpoint redirects are forbidden")

        trace.on_request_redirect.append(reject_redirect)
        async with aiohttp.ClientSession(trust_env=False, trace_configs=[trace]) as session:
            async with session.ws_connect(url, heartbeat=10, max_msg_size=MAX_FRAME) as ws:
                challenge = await ws.receive_json(timeout=5)
                if (
                    not isinstance(challenge, dict)
                    or set(challenge) != {"type", "version", "nonce"}
                    or challenge["type"] != "challenge"
                    or challenge["version"] != VERSION
                    or not isinstance(challenge["nonce"], str)
                    or len(challenge["nonce"]) != 64
                ):
                    raise ValueError("invalid executor challenge")
                capabilities = tuple(sorted(self.capabilities()))
                signature = self.key.sign(
                    proof_bytes(
                        challenge["nonce"],
                        self.binding.machine_id,
                        self.binding.generation,
                        self.ledger_id,
                        self.binding.digest,
                        capabilities,
                    )
                ).hex()
                await ws.send_json(
                    {
                        "type": "authenticate",
                        "version": VERSION,
                        "machine_id": self.binding.machine_id,
                        "generation": self.binding.generation,
                        "ledger_id": self.ledger_id,
                        "signature": signature,
                        "binding_digest": self.binding.digest,
                        "capabilities": list(capabilities),
                    }
                )
                ready = await ws.receive_json(timeout=5)
                if ready != {"type": "ready", "version": VERSION}:
                    raise ValueError("executor authentication rejected")

                connection = secrets.token_hex(16)
                with self._lock:
                    if self._connection is not None:
                        raise ValueError("executor already has a connection")
                    self._connection = connection

                async def respond(message: dict[str, object]) -> None:
                    tx = identifier(message["tx"])
                    kind = message["type"]
                    try:
                        if kind in {"execute", "lookup"}:
                            operation = Operation.parse(message["operation"])
                            if kind == "execute":
                                result = await asyncio.to_thread(
                                    self.execute, operation, connection
                                )
                            else:
                                result = await asyncio.to_thread(self.lookup, operation)
                        elif kind == "lookup_receipt":
                            query = ReceiptQuery.parse(message["query"])
                            result = await asyncio.to_thread(self.lookup_receipt, query)
                        elif kind == "stop":
                            raw = message["binding"]
                            if not isinstance(raw, dict):
                                raise ValueError("invalid binding")
                            result = await asyncio.to_thread(
                                self.stop, ExecutorBinding(**raw), identifier(message["run_id"])
                            )
                        else:
                            raise ValueError("unknown message")
                    except Exception:
                        result = unknown()
                    answer = {"type": "receipt", "tx": tx, "result": result_wire(result)}
                    if len(canonical(answer)) > MAX_FRAME:
                        answer["result"] = result_wire(unknown())
                    async with send_lock:
                        if not ws.closed:
                            await ws.send_json(answer)

                try:
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            break
                        wire = msg.json()
                        if not isinstance(wire, dict) or wire.get("type") not in {
                            "execute",
                            "lookup",
                            "lookup_receipt",
                            "stop",
                        }:
                            break
                        # Reserve a separate slot for STOP during file execution.
                        if len(tasks) >= (4 if wire["type"] == "stop" else 2):
                            break
                        if set(wire) != (
                            {"type", "tx", "binding", "run_id"}
                            if wire["type"] == "stop"
                            else {"type", "tx", "query"}
                            if wire["type"] == "lookup_receipt"
                            else {"type", "tx", "operation"}
                        ):
                            break
                        identifier(wire.get("tx"))
                        task = asyncio.create_task(respond(wire))
                        tasks.add(task)

                        def finished(done: asyncio.Task[None]) -> None:
                            tasks.discard(done)
                            if not done.cancelled():
                                done.exception()

                        task.add_done_callback(finished)
                finally:
                    # No late mutation after a lost connection is claimed safe.
                    # Abort work in progress, then await all bounded local tasks.
                    with self._lock:
                        self._connection = None
                        for token in self._active.values():
                            token.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)

    async def run(self, url: str) -> None:
        while True:
            try:
                await self.connect_once(url)
            except (aiohttp.ClientError, OSError, ValueError, TimeoutError):
                pass
            await asyncio.sleep(2)
