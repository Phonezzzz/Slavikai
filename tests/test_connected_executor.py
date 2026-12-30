from __future__ import annotations

import asyncio
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat


def test_authenticated_pinned_device_round_trip(tmp_path: Path) -> None:
    from executor.device import DeviceExecutor
    from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
    from shared.executor_protocol import ExecutorBinding

    async def exercise() -> None:
        private = Ed25519PrivateKey.generate()
        public_hex = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
        binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
        root = tmp_path / "root"
        root.mkdir(mode=0o700)
        state = tmp_path / "device.db"
        device = DeviceExecutor.create(state, private, binding, root)
        registry = DeviceRegistration("home", "generation", device.ledger_id, public_hex)
        router = ConnectedExecutorRouter(
            (binding,), (registry,), tmp_path / "server.db", initialize=True
        )
        app = web.Application()
        router.register_routes(app)
        async with TestServer(app) as server:
            task = asyncio.create_task(
                device.connect_once(
                    str(server.make_url("/executor/v1/connect")), allow_insecure_loopback=True
                )
            )
            try:
                for _ in range(100):
                    if router.available(binding):
                        break
                    await asyncio.sleep(0.01)
                assert router.available(binding)
                assert router.supports(binding, "workspace_read")
                assert not router.supports(binding, "workspace_terminal_run")
                assert router.projects("foreign") == ()
                assert router.projects("owner") == (binding,)
                assert router.binding("foreign", "project") is None
                forged = ExecutorBinding(
                    "owner", "project", "other", "generation", 1, "root-handle"
                )
                assert not router.available(forged)
                result = await router.dispatch(
                    binding,
                    "run",
                    "op-1",
                    "workspace_write",
                    {"path": "test.txt", "content": "original"},
                )
                assert result.ok
                assert (root / "test.txt").read_text() == "original"
                (root / "test.txt").write_text("changed externally")
                duplicate = await router.dispatch(
                    binding,
                    "run",
                    "op-1",
                    "workspace_write",
                    {"path": "test.txt", "content": "original"},
                )
                assert duplicate.ok
                assert (root / "test.txt").read_text() == "changed externally"
                mismatch = await router.dispatch(
                    binding,
                    "run",
                    "op-1",
                    "workspace_write",
                    {"path": "test.txt", "content": "bad"},
                )
                assert not mismatch.ok
                assert (root / "test.txt").read_text() == "changed externally"
                result = await router.dispatch(
                    binding, "run", "op-2", "workspace_read", {"path": "test.txt"}
                )
                assert result.ok and result.data["output"] == "changed externally"
                assert (await router.stop(binding, "run")).ok
                assert not (
                    await router.dispatch(
                        binding,
                        "run",
                        "op-3",
                        "workspace_write",
                        {"path": "test.txt", "content": "bad"},
                    )
                ).ok
                assert (root / "test.txt").read_text() == "changed externally"
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            unavailable = await router.dispatch(
                binding, "new-run", "op-4", "workspace_read", {"path": "test.txt"}
            )
            assert not unavailable.ok
            assert unavailable.meta["execution_started"] is False

    asyncio.run(exercise())


def test_reserved_effect_is_unknown_after_restart_and_other_run_is_blocked(tmp_path: Path) -> None:
    from executor.device import DeviceExecutor
    from shared.executor_protocol import ExecutorBinding, Operation

    key = Ed25519PrivateKey.generate()
    binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    state = tmp_path / "device.db"
    device = DeviceExecutor.create(state, key, binding, root)
    operation = Operation(
        binding, "run", "op-1", "workspace_write", {"path": "test.txt", "content": "do not repeat"}
    )
    assert device.ledger.reserve(operation)[0] == "new"
    restarted = DeviceExecutor(state, key, binding, root, device.ledger_id, create=False)
    assert restarted.execute(operation).meta["execution_started"] is None
    assert not (root / "test.txt").exists()
    other = Operation(
        binding,
        "other-run",
        "another",
        "workspace_write",
        {"path": "test.txt", "content": "different"},
    )
    assert restarted.execute(other).meta["reason_code"] == "executor_unresolved_operation"
    assert restarted.stop(binding, "run").meta["execution_started"] is None


def test_root_replacement_symlink_and_hardlink_cannot_escape(tmp_path: Path) -> None:
    import os

    from executor.device import DeviceExecutor
    from shared.executor_protocol import ExecutorBinding, Operation

    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    foreign = tmp_path / "foreign.txt"
    foreign.write_text("private canary")
    (root / "symlink.txt").symlink_to(foreign)
    os.link(foreign, root / "hardlink.txt")
    binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
    device = DeviceExecutor.create(
        tmp_path / "device.db", Ed25519PrivateKey.generate(), binding, root
    )
    for i, path in enumerate(("../foreign.txt", "symlink.txt", "hardlink.txt")):
        read = Operation(binding, "run", str(i), "workspace_read", {"path": path})
        answer = device.execute(read)
        assert not answer.ok and "private canary" not in str(answer)
    root.rename(tmp_path / "old-root")
    root.mkdir(mode=0o700)
    (root / "test.txt").write_text("replacement canary")
    result = device.execute(
        Operation(binding, "run", "replacement", "workspace_read", {"path": "test.txt"})
    )
    assert not result.ok and "replacement canary" not in str(result)


def test_wrong_key_and_replayed_proof_rejected(tmp_path: Path) -> None:
    import aiohttp

    from executor.device import DeviceExecutor
    from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
    from shared.executor_protocol import ExecutorBinding, proof_bytes

    async def exercise() -> None:
        legitimate = Ed25519PrivateKey.generate()
        binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
        root = tmp_path / "root"
        root.mkdir(mode=0o700)
        device = DeviceExecutor.create(tmp_path / "device.db", legitimate, binding, root)
        registration = DeviceRegistration(
            "home",
            "generation",
            device.ledger_id,
            legitimate.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
        )
        router = ConnectedExecutorRouter(
            (binding,), (registration,), tmp_path / "server.db", initialize=True
        )
        app = web.Application()
        router.register_routes(app)
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            async with session.ws_connect(server.make_url("/executor/v1/connect")) as ws:
                challenge = await ws.receive_json()
                first_nonce = challenge["nonce"]
                counterfeit = (
                    Ed25519PrivateKey.generate()
                    .sign(
                        proof_bytes(
                            first_nonce,
                            "home",
                            "generation",
                            device.ledger_id,
                            binding.digest,
                            tuple(sorted(device.capabilities())),
                        )
                    )
                    .hex()
                )
                proof = {
                    "type": "authenticate",
                    "version": 1,
                    "machine_id": "home",
                    "generation": "generation",
                    "ledger_id": device.ledger_id,
                    "signature": counterfeit,
                    "binding_digest": binding.digest,
                    "capabilities": sorted(device.capabilities()),
                }
                await ws.send_json(proof)
                assert (await ws.receive()).type in {
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSED,
                }
                assert not router.available(binding)
            async with session.ws_connect(server.make_url("/executor/v1/connect")) as ws:
                challenge = await ws.receive_json()
                assert challenge["nonce"] != first_nonce
                proof["signature"] = legitimate.sign(
                    proof_bytes(
                        first_nonce,
                        "home",
                        "generation",
                        device.ledger_id,
                        binding.digest,
                        tuple(sorted(device.capabilities())),
                    )
                ).hex()
                await ws.send_json(proof)
                assert (await ws.receive()).type in {
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSED,
                }
                assert not router.available(binding)

    asyncio.run(exercise())


def test_versioned_bounded_context_and_content_search(tmp_path: Path) -> None:
    from executor.device import DeviceExecutor
    from shared.executor_protocol import ExecutorBinding, Operation

    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    data = "начало\n" + "символы\n" * 4000 + "конец\n"
    (root / "test.txt").write_text(data)
    binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
    device = DeviceExecutor.create(
        tmp_path / "device.db", Ed25519PrivateKey.generate(), binding, root
    )
    first = device.execute(
        Operation(
            binding, "run", "read", "workspace_read", {"path": "test.txt", "max_bytes": 100000}
        )
    )
    assert first.ok and first.data["bytes_read"] <= 4096 and first.data["truncated"] is True
    second = device.execute(
        Operation(
            binding,
            "run",
            "read2",
            "workspace_read",
            {
                "path": "test.txt",
                "offset": first.data["next_offset"],
                "expected_version": first.data["version"],
            },
        )
    )
    assert second.ok and second.data["offset"] == first.data["next_offset"]
    found = device.execute(
        Operation(binding, "run", "search", "workspace_search", {"query": "конец"})
    )
    assert found.ok and any(match["line"] == 4002 for match in found.data["matches"])
    (root / "test.txt").write_text("new content")
    stale = device.execute(
        Operation(
            binding,
            "run",
            "stale",
            "workspace_read",
            {"path": "test.txt", "expected_version": first.data["version"]},
        )
    )
    assert stale.meta["reason_code"] == "workspace_conflict"


def test_run_path_budget_is_locally_enforced(tmp_path: Path) -> None:
    from executor.device import DeviceExecutor
    from shared.executor_protocol import ExecutorBinding, Operation

    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
    device = DeviceExecutor.create(
        tmp_path / "device.db", Ed25519PrivateKey.generate(), binding, root, max_changed_paths=1
    )
    first = device.execute(
        Operation(
            binding, "run", "op-1", "workspace_write", {"path": "first.txt", "content": "one"}
        )
    )
    assert first.ok
    second = device.execute(
        Operation(
            binding, "run", "op-2", "workspace_write", {"path": "second.txt", "content": "two"}
        )
    )
    assert not second.ok and second.meta["reason_code"] == "executor_file_budget_exhausted"
    assert not (root / "second.txt").exists()


def test_lost_ack_reconnect_queries_existing_receipt_without_repeat(tmp_path: Path) -> None:
    import threading

    from executor.device import DeviceExecutor
    from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
    from shared.executor_protocol import ExecutorBinding

    async def exercise() -> None:
        private = Ed25519PrivateKey.generate()
        binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
        root = tmp_path / "root"
        root.mkdir(mode=0o700)
        state = tmp_path / "device.db"
        device = DeviceExecutor.create(state, private, binding, root)
        registration = DeviceRegistration(
            "home",
            "generation",
            device.ledger_id,
            private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
        )
        router = ConnectedExecutorRouter(
            (binding,), (registration,), tmp_path / "server.db", initialize=True
        )
        app = web.Application()
        router.register_routes(app)
        entered = threading.Event()
        released = threading.Event()
        original = device.files.execute

        def pause_after_write(operation, token):
            result = original(operation, token)
            if operation.operation_id == "lost":
                entered.set()
                assert released.wait(5)
            return result

        device.files.execute = pause_after_write
        async with TestServer(app) as server:
            url = str(server.make_url("/executor/v1/connect"))
            first = asyncio.create_task(device.connect_once(url, allow_insecure_loopback=True))
            try:
                for _ in range(100):
                    if router.available(binding):
                        break
                    await asyncio.sleep(0.01)
                args = {"path": "test.txt", "content": "committed"}
                call = asyncio.create_task(
                    router.dispatch(binding, "run", "lost", "workspace_write", args)
                )
                assert await asyncio.to_thread(entered.wait, 5)
                assert (root / "test.txt").read_text() == "committed"
                # Drop the real WebSocket after actual file publication, before receipt.
                await router._links[binding.digest].ws.close()
                result = await call
                assert not result.ok and result.meta["execution_started"] is None
                released.set()
                await asyncio.wait_for(first, 5)
            finally:
                released.set()
                first.cancel()
                await asyncio.gather(first, return_exceptions=True)
            (root / "test.txt").write_text("new content must survive")
            resumed = DeviceExecutor(state, private, binding, root, device.ledger_id, create=False)
            second = asyncio.create_task(resumed.connect_once(url, allow_insecure_loopback=True))
            try:
                for _ in range(100):
                    if router.available(binding):
                        break
                    await asyncio.sleep(0.01)
                result = await router.dispatch(binding, "run", "lost", "workspace_write", args)
                assert result.ok
                assert (root / "test.txt").read_text() == "new content must survive"
            finally:
                second.cancel()
                await asyncio.gather(second, return_exceptions=True)

    asyncio.run(exercise())


def test_invalid_mutation_does_not_quarantine_project(tmp_path: Path) -> None:
    from executor.device import DeviceExecutor
    from shared.executor_protocol import ExecutorBinding, Operation

    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
    device = DeviceExecutor.create(
        tmp_path / "device.db", Ed25519PrivateKey.generate(), binding, root
    )
    result = device.execute(
        Operation(
            binding, "run", "bad", "workspace_write", {"path": "../other.txt", "content": "wrong"}
        )
    )
    assert result.meta["execution_started"] is False
    assert not (tmp_path / "other.txt").exists()
    valid = device.execute(
        Operation(binding, "run", "good", "workspace_write", {"path": "ok.txt", "content": "good"})
    )
    assert valid.ok and (root / "ok.txt").read_text() == "good"


def test_known_pre_effect_refusals_are_durable_exact_receipts(tmp_path: Path) -> None:
    from executor.device import DeviceExecutor
    from shared.executor_protocol import ExecutorBinding, Operation

    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
    key = Ed25519PrivateKey.generate()
    ledger_path = tmp_path / "device.db"
    device = DeviceExecutor.create(ledger_path, key, binding, root, max_changed_paths=1)
    missing = Operation(
        binding, "missing", "missing", "workspace_patch", {"path": "missing.txt", "patch": "bad"}
    )
    assert device.execute(missing).meta["execution_started"] is False
    assert device.lookup(missing).meta["reason_code"] == "executor_file_not_found"
    assert device.execute(
        Operation(binding, "run", "first", "workspace_write", {"path": "one.txt", "content": "1"})
    ).ok
    denied = Operation(
        binding, "run", "denied", "workspace_write", {"path": "two.txt", "content": "2"}
    )
    assert device.execute(denied).meta["reason_code"] == "executor_file_budget_exhausted"
    assert device.stop(binding, "run").ok
    stopped = Operation(
        binding, "run", "stopped", "workspace_write", {"path": "one.txt", "content": "3"}
    )
    assert device.execute(stopped).meta["reason_code"] == "executor_run_stopped"
    restarted = DeviceExecutor(
        ledger_path, key, binding, root, device.ledger_id, create=False, max_changed_paths=1
    )
    assert restarted.lookup(denied).meta["reason_code"] == "executor_file_budget_exhausted"
    assert restarted.lookup(stopped).meta["reason_code"] == "executor_run_stopped"
    mismatch = Operation(
        binding, "run", "denied", "workspace_write", {"path": "one.txt", "content": "4"}
    )
    assert restarted.lookup(mismatch).meta["reason_code"] == "executor_operation_mismatch"
    assert (root / "one.txt").read_text() == "1" and not (root / "two.txt").exists()


def test_lost_budget_denial_ack_is_reconciled_without_unresolved_project(tmp_path: Path) -> None:
    import threading

    from executor.device import DeviceExecutor
    from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
    from shared.executor_protocol import ExecutorBinding

    async def exercise() -> None:
        private = Ed25519PrivateKey.generate()
        binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
        root = tmp_path / "root"
        root.mkdir(mode=0o700)
        state = tmp_path / "device.db"
        device = DeviceExecutor.create(state, private, binding, root, max_changed_paths=1)
        registration = DeviceRegistration(
            "home",
            "generation",
            device.ledger_id,
            private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
        )
        router = ConnectedExecutorRouter(
            (binding,), (registration,), tmp_path / "server.db", initialize=True
        )
        app = web.Application()
        router.register_routes(app)
        entered = threading.Event()
        released = threading.Event()
        original = device.execute

        def pause_after_denial(operation, connection=None):
            answer = original(operation, connection)
            if operation.operation_id == "denied":
                assert answer.meta["reason_code"] == "executor_file_budget_exhausted"
                entered.set()
                assert released.wait(5)
            return answer

        device.execute = pause_after_denial
        async with TestServer(app) as server:
            url = str(server.make_url("/executor/v1/connect"))
            first = asyncio.create_task(device.connect_once(url, allow_insecure_loopback=True))
            args = {"path": "two.txt", "content": "denied"}
            try:
                for _ in range(100):
                    if router.available(binding):
                        break
                    await asyncio.sleep(0.01)
                assert (
                    await router.dispatch(
                        binding,
                        "run",
                        "first",
                        "workspace_write",
                        {"path": "one.txt", "content": "first"},
                    )
                ).ok
                task = asyncio.create_task(
                    router.dispatch(binding, "run", "denied", "workspace_write", args)
                )
                assert await asyncio.to_thread(entered.wait, 5)
                await router._links[binding.digest].ws.close()
                assert (await task).meta["execution_started"] is None
                released.set()
                await asyncio.wait_for(first, 5)
            finally:
                released.set()
                first.cancel()
                await asyncio.gather(first, return_exceptions=True)
            reopened = DeviceExecutor(
                state, private, binding, root, device.ledger_id, create=False, max_changed_paths=1
            )
            second = asyncio.create_task(reopened.connect_once(url, allow_insecure_loopback=True))
            try:
                for _ in range(100):
                    if router.available(binding):
                        break
                    await asyncio.sleep(0.01)
                recovered = await router.dispatch(binding, "run", "denied", "workspace_write", args)
                assert recovered.meta["reason_code"] == "executor_file_budget_exhausted"
                assert recovered.meta["execution_started"] is False
                assert not (root / "two.txt").exists()
                assert (
                    await router.dispatch(
                        binding,
                        "run",
                        "settled",
                        "workspace_write",
                        {"path": "one.txt", "content": "after"},
                    )
                ).ok
                assert (root / "one.txt").read_text() == "after"
            finally:
                second.cancel()
                await asyncio.gather(second, return_exceptions=True)

    asyncio.run(exercise())


def test_fresh_router_recovers_exact_receipt_without_original_arguments(tmp_path: Path) -> None:
    import threading

    from executor.device import DeviceExecutor
    from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
    from shared.executor_protocol import ExecutorBinding

    async def exercise() -> None:
        private = Ed25519PrivateKey.generate()
        binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
        root = tmp_path / "root"
        root.mkdir(mode=0o700)
        state = tmp_path / "device.db"
        device = DeviceExecutor.create(state, private, binding, root)
        registration = DeviceRegistration(
            "home",
            "generation",
            device.ledger_id,
            private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
        )
        server_state = tmp_path / "server.db"
        router = ConnectedExecutorRouter((binding,), (registration,), server_state, initialize=True)
        app = web.Application()
        router.register_routes(app)
        entered = threading.Event()
        released = threading.Event()
        original = device.files.execute

        def pause(operation, token):
            answer = original(operation, token)
            if operation.operation_id == "lost":
                entered.set()
                assert released.wait(5)
            return answer

        device.files.execute = pause
        async with TestServer(app) as server:
            first = asyncio.create_task(
                device.connect_once(
                    str(server.make_url("/executor/v1/connect")), allow_insecure_loopback=True
                )
            )
            try:
                for _ in range(100):
                    if router.available(binding):
                        break
                    await asyncio.sleep(0.01)
                call = asyncio.create_task(
                    router.dispatch(
                        binding,
                        "run",
                        "lost",
                        "workspace_write",
                        {"path": "one.txt", "content": "original"},
                    )
                )
                assert await asyncio.to_thread(entered.wait, 5)
                assert (root / "one.txt").read_text() == "original"
                await router._links[binding.digest].ws.close()
                assert (await call).meta["execution_started"] is None
                released.set()
                await asyncio.wait_for(first, 5)
            finally:
                released.set()
                first.cancel()
                await asyncio.gather(first, return_exceptions=True)
        # Both endpoints reopened. The recovery caller retains only IDs, never tool args.
        (root / "one.txt").write_text("replacement")
        reopened = DeviceExecutor(state, private, binding, root, device.ledger_id, create=False)
        recovered_router = ConnectedExecutorRouter((binding,), (registration,), server_state)
        second_app = web.Application()
        recovered_router.register_routes(second_app)
        async with TestServer(second_app) as second_server:
            second = asyncio.create_task(
                reopened.connect_once(
                    str(second_server.make_url("/executor/v1/connect")),
                    allow_insecure_loopback=True,
                )
            )
            try:
                for _ in range(100):
                    if recovered_router.available(binding):
                        break
                    await asyncio.sleep(0.01)
                unrelated = await recovered_router.lookup_receipt(binding, "different-run", "lost")
                assert not unrelated.ok and unrelated.meta["execution_started"] is None
                result = await recovered_router.lookup_receipt(binding, "run", "lost")
                assert result.ok and (root / "one.txt").read_text() == "replacement"
                settled = await recovered_router.dispatch(
                    binding, "run", "next", "workspace_write", {"path": "one.txt", "content": "new"}
                )
                assert settled.ok and (root / "one.txt").read_text() == "new"
            finally:
                second.cancel()
                await asyncio.gather(second, return_exceptions=True)

    asyncio.run(exercise())
