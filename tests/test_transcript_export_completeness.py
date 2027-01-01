"""Existing transfer must never label a hot-only snapshot as a full export."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from server.http.common.auth import _principal_id_from_token
from server.ui_hub import UIHub
from server.ui_session_storage import SQLiteUISessionStorage
from tests.ui_api.fakes import (
    TEST_API_TOKEN,
    TEST_AUTH_HEADERS,
    DummyAgent,
    HttpAuthConfig,
    create_app,
)


def test_export_refuses_cold_and_stale_without_mutation(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "source.db")
        hub = UIHub(storage=store, max_messages_per_session=2)
        sid = await hub.create_session("owner")
        await hub.create_session("owner")
        other = await hub.create_session("foreign")
        for i in range(3):
            await hub.append_message(
                other, hub.create_message(role="user", content=str(i), message_id=f"f{i}")
            )
        await hub.append_message(sid, hub.create_message(role="user", content="one"))
        full = await hub.export_sessions("owner")
        assert len(full) == 2
        old = UIHub(storage=store, max_messages_per_session=2)
        for i in range(2):
            await hub.append_message(
                sid, hub.create_message(role="user", content=str(i), message_id=f"m{i}")
            )
        before = store.load_sessions()
        with pytest.raises(RuntimeError, match="incomplete"):
            await hub.export_sessions("owner")
        with pytest.raises(RuntimeError, match="changed"):
            await old.export_sessions("owner")
        assert store.load_sessions() == before

    asyncio.run(run())


def test_http_full_roundtrip_and_cold_refusal(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "http.db")
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=store,
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
            ),
        )
        hub = app["ui_hub"]
        hub._max_messages_per_session = 2
        owner = _principal_id_from_token(TEST_API_TOKEN)
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            sid = await hub.create_session(owner)
            for i in range(2):
                await hub.append_message(
                    sid, hub.create_message(role="user", content=str(i), message_id=f"m{i}")
                )
            exported = await client.get("/ui/api/settings/chats/export")
            assert exported.status == 200
            payload = await exported.json()
            assert [m["message_id"] for m in payload["sessions"][0]["messages"]] == ["m0", "m1"]
            imported = await client.post(
                "/ui/api/settings/chats/import",
                json={"mode": "merge", "sessions": payload["sessions"]},
            )
            assert imported.status == 200
            await hub.append_message(
                sid, hub.create_message(role="user", content="two", message_id="m2")
            )
            before = store.load_sessions()
            refused = await client.get("/ui/api/settings/chats/export")
            assert refused.status == 409
            body = await refused.json()
            assert body["error"]["code"] == "transcript_export_incomplete"
            assert "sessions" not in body
            assert store.load_sessions() == before
            assert len(before[0].messages) == 3
        finally:
            await client.close()

    asyncio.run(run())


def test_filtered_oversize_original_refused_without_decoding_for_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "large.db")
        hub = UIHub(storage=store, max_messages_per_session=2)
        sid = await hub.create_session("owner")
        message = hub.create_message(role="user", content="valid", message_id="large")
        message["content"] = "x" * 1_000_001
        persisted = store.load_sessions()[0]
        store.save_session(replace(persisted, messages=[message]))
        restored = UIHub(storage=store, max_messages_per_session=2)
        assert not await restored.get_messages(sid)
        with monkeypatch.context() as patch:

            def unexpected_decode(*args: object) -> None:
                raise AssertionError("export must not decode excluded content")

            patch.setattr(store, "_decode_message_row", unexpected_decode)
            with pytest.raises(RuntimeError, match="incomplete"):
                await restored.export_sessions("owner")
        assert store.load_sessions()[0].messages[0]["message_id"] == "large"

    asyncio.run(run())


def test_new_owned_session_invalidates_stale_archive_snapshot(tmp_path: Path) -> None:
    async def run() -> None:
        store = SQLiteUISessionStorage(tmp_path / "new.db")
        current = UIHub(storage=store)
        stale = UIHub(storage=store)
        await current.create_session("foreign")
        assert await stale.export_sessions("owner") == []
        await current.create_session("owner")
        with pytest.raises(RuntimeError, match="changed"):
            await stale.export_sessions("owner")

    asyncio.run(run())
