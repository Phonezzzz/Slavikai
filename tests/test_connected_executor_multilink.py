"""One physical machine, separately enrolled immutable project workers."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from executor.device import DeviceExecutor
from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
from shared.executor_protocol import VERSION, ExecutorBinding, proof_bytes


def _worker(tmp: Path, label: str):
    binding = ExecutorBinding(
        "owner",
        f"project-{label}",
        "physical-home",
        f"generation-{label}",
        1,
        f"root-handle-{label}",
    )
    root = tmp / f"project-{label}"
    root.mkdir(mode=0o700)
    key = Ed25519PrivateKey.generate()
    device = DeviceExecutor.create(tmp / f"device-{label}.db", key, binding, root)
    registration = DeviceRegistration(
        binding.machine_id,
        binding.generation,
        device.ledger_id,
        key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
    )
    return binding, root, key, device, registration


@pytest.mark.parametrize(
    "bad",
    [
        "reused_pair",
        "reused_key",
        "reused_ledger",
        "duplicate_handle",
        "orphan_device",
        "unknown_pair",
    ],
)
def test_worker_registration_is_one_to_one(tmp_path: Path, bad: str) -> None:
    a, _, _, _, ra = _worker(tmp_path, "a")
    b, _, _, _, rb = _worker(tmp_path, "b")
    if bad == "reused_pair":
        b = replace(b, generation=a.generation)
        devices = (ra,)
        bindings = (a, b)
    elif bad == "reused_key":
        # Hex case cannot disguise the same decoded key on another machine.
        devices = (ra, replace(rb, machine_id="other", public_key_hex=ra.public_key_hex.upper()))
        bindings = (a, replace(b, machine_id="other"))
    elif bad == "reused_ledger":
        devices = (ra, replace(rb, machine_id="other", ledger_id=ra.ledger_id))
        bindings = (a, replace(b, machine_id="other"))
    elif bad == "duplicate_handle":
        devices = (ra, rb)
        bindings = (a, replace(b, root_handle=a.root_handle))
    elif bad == "orphan_device":
        devices = (ra, replace(rb, machine_id="other"))
        bindings = (a,)
    else:
        devices = (ra, rb)
        bindings = (a, replace(b, generation="unknown"))
    with pytest.raises(ValueError):
        ConnectedExecutorRouter(bindings, devices, tmp_path / "server.db", initialize=True)


def test_same_machine_workers_are_independently_authenticated_and_fenced(tmp_path: Path) -> None:
    a, root_a, key_a, dev_a, ra = _worker(tmp_path, "a")
    b, root_b, _, dev_b, rb = _worker(tmp_path, "b")
    router = ConnectedExecutorRouter((a, b), (ra, rb), tmp_path / "server.db", initialize=True)
    (root_a / "only-a.txt").write_text("a-only")
    (root_b / "only-b.txt").write_text("b-only")
    app = web.Application()
    router.register_routes(app)

    async def connected(url, device, binding):
        task = asyncio.create_task(device.connect_once(url, allow_insecure_loopback=True))
        for _ in range(200):
            if router.available(binding):
                return task
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise AssertionError("binding not authenticated")

    async def reject_proof(url, registration, digest, signing_key):
        async with aiohttp.ClientSession() as session, session.ws_connect(url) as ws:
            challenge = await ws.receive_json()
            caps = ["workspace_read"]
            signature = signing_key.sign(
                proof_bytes(
                    challenge["nonce"],
                    registration.machine_id,
                    registration.generation,
                    registration.ledger_id,
                    digest,
                    tuple(caps),
                )
            ).hex()
            await ws.send_json(
                {
                    "type": "authenticate",
                    "version": VERSION,
                    "machine_id": registration.machine_id,
                    "generation": registration.generation,
                    "ledger_id": registration.ledger_id,
                    "binding_digest": digest,
                    "capabilities": caps,
                    "signature": signature,
                }
            )
            assert (await ws.receive()).type in {aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED}

    async def run():
        async with TestServer(app) as server:
            url = str(server.make_url("/executor/v1/connect"))
            # Correct signature for the enrolled pair A cannot adopt B.
            await reject_proof(url, ra, b.digest, key_a)
            # Correct binding/pair but foreign key cannot claim it either.
            await reject_proof(url, rb, b.digest, key_a)
            assert not router.available(a) and not router.available(b)
            ta, tb = await asyncio.gather(connected(url, dev_a, a), connected(url, dev_b, b))
            release = threading.Event()
            entered = threading.Event()
            try:
                assert a.machine_id == b.machine_id
                assert router.available(a) and router.available(b)
                # Duplicate authenticated connection cannot evict either link.
                await reject_proof(url, ra, a.digest, key_a)
                assert router.available(a) and router.available(b)
                assert router.projects("owner") == (a, b)
                assert router.projects("foreign") == ()
                read_a, read_b = await asyncio.gather(
                    router.dispatch(a, "run", "a-read", "workspace_read", {"path": "only-a.txt"}),
                    router.dispatch(b, "run", "b-read", "workspace_read", {"path": "only-b.txt"}),
                )
                assert read_a.ok and read_a.data["output"] == "a-only"
                assert read_b.ok and read_b.data["output"] == "b-only"
                parallel_a, parallel_b = await asyncio.gather(
                    router.dispatch(
                        a,
                        "run",
                        "a-parallel",
                        "workspace_write",
                        {"path": "parallel.txt", "content": "parallel-A"},
                    ),
                    router.dispatch(
                        b,
                        "run",
                        "b-parallel",
                        "workspace_write",
                        {"path": "parallel.txt", "content": "parallel-B"},
                    ),
                )
                assert parallel_a.ok and parallel_b.ok
                assert (root_a / "parallel.txt").read_text() == "parallel-A"
                assert (root_b / "parallel.txt").read_text() == "parallel-B"
                assert not (
                    await router.dispatch(
                        a, "run", "a-foreign", "workspace_read", {"path": "only-b.txt"}
                    )
                ).ok
                assert not (
                    await router.dispatch(
                        b, "run", "b-foreign", "workspace_read", {"path": "only-a.txt"}
                    )
                ).ok
                # A physically performs a write, then its socket is lost
                # before its authenticated receipt reaches the server.
                original = dev_a.execute

                def pause_after_write(operation, connection=None):
                    result = original(operation, connection)
                    if operation.operation_id == "a-lost":
                        assert result.ok
                        entered.set()
                        assert release.wait(5)
                    return result

                dev_a.execute = pause_after_write
                lost = asyncio.create_task(
                    router.dispatch(
                        a,
                        "run",
                        "a-lost",
                        "workspace_write",
                        {"path": "same.txt", "content": "first root"},
                    )
                )
                assert await asyncio.to_thread(entered.wait, 5)
                await router._links[a.digest].ws.close()
                assert (await lost).meta["execution_started"] is None
                release.set()
                await asyncio.wait_for(ta, 5)
                assert not router.available(a) and router.available(b)
                assert (root_a / "same.txt").read_text() == "first root"
                # A's unresolved reservation and STOP are scoped to A.
                assert not (await router.stop(a, "run")).ok
                assert (
                    await router.dispatch(
                        b,
                        "run",
                        "b-write",
                        "workspace_write",
                        {"path": "same.txt", "content": "second root"},
                    )
                ).ok
                assert (root_b / "same.txt").read_text() == "second root"
                assert not (await router.lookup_receipt(b, "run", "a-lost")).ok
                assert not (
                    await router.dispatch(
                        b,
                        "run",
                        "a-lost",
                        "workspace_write",
                        {"path": "same.txt", "content": "foreign op collision"},
                    )
                ).ok
                # Reconnect only the original A worker; query durable
                # receipt, no replay even though A is now STOP-fenced.
                dev_a.execute = original
                ta = await connected(url, dev_a, a)
                assert (await router.lookup_receipt(a, "run", "a-lost")).ok
                assert (await router.stop(a, "run")).ok
                assert not (
                    await router.dispatch(
                        a,
                        "run",
                        "a-stopped",
                        "workspace_write",
                        {"path": "same.txt", "content": "must not write"},
                    )
                ).ok
                assert (
                    await router.dispatch(
                        b,
                        "run",
                        "b-after-a-stop",
                        "workspace_write",
                        {"path": "same.txt", "content": "second root still online"},
                    )
                ).ok
                assert (root_a / "same.txt").read_text() == "first root"
                assert (root_b / "same.txt").read_text() == "second root still online"
                assert (await router.stop(b, "run")).ok
                assert (await router.lookup_receipt(b, "run", "b-write")).ok
            finally:
                release.set()
                for task in (ta, tb):
                    task.cancel()
                await asyncio.gather(ta, tb, return_exceptions=True)
        # Exact registered set can be reopened in either config order;
        # receipts stay scoped even when no device is connected.
        reopened = ConnectedExecutorRouter((b, a), (rb, ra), tmp_path / "server.db")
        assert not reopened.available(a) and not reopened.available(b)
        assert (await reopened.lookup_receipt(a, "run", "a-lost")).ok
        assert (await reopened.lookup_receipt(b, "run", "b-write")).ok
        assert not (await reopened.lookup_receipt(b, "run", "a-lost")).ok

    asyncio.run(run())
