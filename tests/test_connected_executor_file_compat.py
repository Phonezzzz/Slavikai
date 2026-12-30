from __future__ import annotations

import asyncio
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from executor.device import DeviceExecutor
from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
from shared.executor_protocol import ExecutorBinding


def test_remote_file_surface_matches_model_contract(tmp_path: Path) -> None:
    async def exercise() -> None:
        root = tmp_path / "project"
        root.mkdir(mode=0o700)
        (root / "folder").mkdir()
        (root / "folder" / "nested").mkdir()
        (root / "folder" / "nested" / "inner.py").write_text("inner")
        (root / "source.py").write_text("before\n")
        (root / "target.txt").write_bytes(b"first\rcontinued\nneedle\n")
        (root / ".hidden").mkdir()
        (root / ".hidden" / "secret.txt").write_text("PRIVATE_CANARY")
        (root / "credentials.json").write_text("PRIVATE_CANARY")
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "escape.txt").write_text("PRIVATE_CANARY")
        (root / "escape").symlink_to(outside, target_is_directory=True)
        for i in range(50):
            (root / f"z{i:02}.txt").write_text("nothing")
        key = Ed25519PrivateKey.generate()
        binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root")
        device = DeviceExecutor.create(tmp_path / "device.db", key, binding, root)
        registration = DeviceRegistration(
            "home",
            "generation",
            device.ledger_id,
            key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
        )
        router = ConnectedExecutorRouter(
            (binding,),
            (registration,),
            tmp_path / "server.db",
            initialize=True,
        )
        app = web.Application()
        router.register_routes(app)
        async with TestServer(app) as server:
            task = asyncio.create_task(
                device.connect_once(
                    str(server.make_url("/executor/v1/connect")),
                    allow_insecure_loopback=True,
                )
            )
            try:
                for _ in range(100):
                    if router.available(binding):
                        break
                    await asyncio.sleep(0.01)
                assert router.available(binding)
                patch = "@@ -1 +1 @@\n-before\n+after\n"
                dry = await router.dispatch(
                    binding,
                    "run",
                    "dry",
                    "workspace_patch",
                    {"path": "source.py", "patch": patch, "dry_run": True},
                )
                assert dry.ok and dry.data["dry_run"] is True and dry.data["applied"] is False
                assert dry.meta["workspace_changed_paths"] == []
                assert (root / "source.py").read_text() == "before\n"
                bad = await router.dispatch(
                    binding,
                    "run",
                    "bad",
                    "workspace_patch",
                    {"path": "source.py", "patch": patch, "dry_run": "false"},
                )
                assert not bad.ok and (root / "source.py").read_text() == "before\n"
                applied = await router.dispatch(
                    binding,
                    "run",
                    "apply",
                    "workspace_patch",
                    {"path": "source.py", "patch": patch, "dry_run": False},
                )
                assert applied.ok and applied.meta["workspace_changed_paths"] == ["source.py"]
                assert (root / "source.py").read_text() == "after\n"
                result = await router.dispatch(
                    binding,
                    "run",
                    "recursive",
                    "workspace_list",
                    {"path": ".", "recursive": True, "max_depth": 2},
                )
                assert result.ok
                folder = next(n for n in result.data["tree"] if n["name"] == "folder")
                assert folder["type"] == "dir"
                assert folder["path"] == "folder"
                nested = next(n for n in folder["children"] if n["name"] == "nested")
                assert nested["children"][0]["path"] == "folder/nested/inner.py"
                assert result.data["tree_meta"]["max_depth_applied"] == 2
                assert result.data["tree_meta"]["truncated"]
                assert "credentials.json" not in repr(result.data)
                assert ".hidden" not in repr(result.data)
                assert "PRIVATE_CANARY" not in repr(result.data)
                seen = []
                cursor = None
                for i in range(10):
                    args = {"path": ".", "recursive": False}
                    if cursor is not None:
                        args["cursor"] = cursor
                    page = await router.dispatch(
                        binding, "run", f"list-{i}", "workspace_list", args
                    )
                    assert page.ok
                    names = [entry["name"] for entry in page.data["tree"]]
                    assert not set(names) & set(seen)
                    seen.extend(names)
                    cursor = page.data["next_cursor"]
                    if cursor is None:
                        break
                assert len([n for n in seen if n.startswith("z")]) == 50
                assert cursor is None
                search = await router.dispatch(
                    binding, "run", "search", "workspace_search", {"query": "needle"}
                )
                assert search.ok
                match = next(m for m in search.data["matches"] if m["path"] == "target.txt")
                assert match["line"] == 2 and match["text"] == "needle"
                read = await router.dispatch(
                    binding,
                    "run",
                    "read",
                    "workspace_read",
                    {"path": "target.txt", "start_line": match["line"], "max_lines": 1},
                )
                assert read.ok and read.data["output"] == "needle\n"
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


def test_nested_cursor_and_dry_run_keep_existing_file_budget(tmp_path: Path) -> None:
    from shared.executor_protocol import Operation

    root = tmp_path / "project"
    root.mkdir(mode=0o700)
    folder = root / "folder"
    folder.mkdir()
    for i in range(35):
        (folder / f"part{i:02}.txt").write_text("before\n")
    key = Ed25519PrivateKey.generate()
    binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root")
    device = DeviceExecutor.create(tmp_path / "device.db", key, binding, root, max_changed_paths=1)

    def invoke(ident, name, args):
        return device.execute(Operation(binding, "run", ident, name, args))

    result = invoke("tree", "workspace_list", {"recursive": True})
    assert result.ok
    node = result.data["tree"][0]
    assert node["path"] == "folder"
    assert node["children_truncated"] is True
    assert len(node["children"]) == 20
    first = {child["name"] for child in node["children"]}
    next_page = invoke(
        "next",
        "workspace_list",
        {
            "path": "folder",
            "cursor": node["next_cursor"],
            "limit": 5,
        },
    )
    assert next_page.ok
    second = {child["name"] for child in next_page.data["tree"]}
    assert len(second) == 5 and not first & second
    last = invoke(
        "last",
        "workspace_list",
        {
            "path": "folder",
            "cursor": next_page.data["next_cursor"],
        },
    )
    assert last.ok and last.data["next_cursor"] is None
    third = {child["name"] for child in last.data["tree"]}
    assert len(first | second | third) == 35
    for i, args in enumerate(
        (
            {"cursor": True},
            {"recursive": 1},
            {"max_depth": -1},
            {"limit": 0},
            {"cursor": "folder/x"},
        )
    ):
        assert not invoke(f"invalid-{i}", "workspace_list", args).ok

    dry = invoke(
        "dry",
        "workspace_patch",
        {
            "path": "folder/part00.txt",
            "patch": "@@ -1 +1 @@\n-before\n+after\n",
            "dry_run": True,
        },
    )
    assert dry.ok and dry.meta["workspace_changed_paths"] == []
    assert (folder / "part00.txt").read_text() == "before\n"
    refused = invoke(
        "other",
        "workspace_write",
        {
            "path": "folder/part01.txt",
            "content": "not permitted",
        },
    )
    assert not refused.ok and refused.meta["reason_code"] == "executor_file_budget_exhausted"
    assert (folder / "part01.txt").read_text() == "before\n"
