"""Principal attribution for the shared trace/tool-call logs.

Two browser principals (owner/member via stubbed Cloudflare Access)
plus the automation and admin Bearer lanes. A principal reads its
own automation trace by stamp attribution, foreign/legacy traces
are indistinguishable from missing ones, intermixed content never
leaks, and the stamp itself is never returned.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.tracer import Tracer
from llm.types import ModelConfig
from server.http.app import create_app
from server.http.common.auth import _principal_id_from_token
from server.http.common.request_identity import VerifiedAccessClaims
from server.ui_session_storage import InMemoryUISessionStorage
from shared.identity import principal_id_for_email
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import DummyAgent
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry

OWNER = {"Cf-Access-Jwt-Assertion": "owner"}
MEMBER = {"Cf-Access-Jwt-Assertion": "member"}
API_BEARER = {"Authorization": "Bearer api-test-token"}
ADMIN_BEARER = {"Authorization": "Bearer admin-test-token"}

OWNER_PID = principal_id_for_email("owner@example.com")
MEMBER_PID = principal_id_for_email("member@example.com")
AUTO_PID = _principal_id_from_token("api-test-token")


class _FeedbackAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.feedback_events: list[dict[str, object]] = []

    def record_feedback_event(self, *, interaction_id, rating, labels=None, free_text=None):
        self.feedback_events.append({"interaction_id": interaction_id, "rating": rating})


def test_tracer_stamp_overwrites_caller_meta(tmp_path) -> None:
    trace_log = tmp_path / "trace.log"
    Tracer(path=trace_log, principal_id="alice").log("user_input", "hi", {"principal_id": "bob"})
    Tracer(path=trace_log).log("user_input", "legacy")
    records = [json.loads(line) for line in trace_log.read_text().splitlines()]
    assert records[0]["meta"]["principal_id"] == "alice"
    assert "principal_id" not in records[1]["meta"]


def test_tool_call_stamp_overwrites_caller_meta(tmp_path) -> None:
    tool_log = tmp_path / "tool_calls.log"
    ToolCallLogger(path=tool_log, principal_id="alice").log(
        "fs", ok=True, meta={"principal_id": "bob"}
    )
    ToolCallLogger(path=tool_log).log("fs", ok=True)
    records = [json.loads(line) for line in tool_log.read_text().splitlines()]
    assert records[0]["meta"]["principal_id"] == "alice"
    assert records[1]["meta"] is None


def test_bound_read_recent_hides_foreign_and_legacy(tmp_path) -> None:
    trace_log = tmp_path / "trace.log"
    Tracer(path=trace_log, principal_id="alice").log("user_input", "alice input")
    Tracer(path=trace_log, principal_id="bob").log("user_input", "bob input")
    Tracer(path=trace_log).log("user_input", "legacy input")
    recent = Tracer(path=trace_log, principal_id="alice").read_recent()
    assert [r["message"] for r in recent] == ["alice input"]

    tool_log = tmp_path / "tool_calls.log"
    ToolCallLogger(path=tool_log, principal_id="alice").log("fs", ok=True)
    ToolCallLogger(path=tool_log, principal_id="bob").log("shell", ok=True)
    ToolCallLogger(path=tool_log).log("legacy", ok=True)
    calls = ToolCallLogger(path=tool_log, principal_id="alice").read_recent()
    assert [c.tool for c in calls] == ["fs"]


def test_tool_registry_binds_principal_and_refuses_mismatch(tmp_path) -> None:
    registry = ToolRegistry(principal_id="alice")
    assert registry.principal_id == "alice"
    assert registry._call_logger.principal_id == "alice"

    unbound = ToolCallLogger(path=tmp_path / "a.log")
    ToolRegistry(call_logger=unbound, principal_id="alice")
    assert unbound.principal_id == "alice"

    foreign = ToolCallLogger(path=tmp_path / "b.log", principal_id="bob")
    with pytest.raises(ValueError, match="principal mismatch"):
        ToolRegistry(call_logger=foreign, principal_id="alice")


def test_memory_management_registry_is_principal_bound(tmp_path) -> None:
    from memory.management import MemoryManagement

    management = MemoryManagement(
        canonical_path=tmp_path / "canonical.db",
        vectors_path=tmp_path / "vectors.db",
        principal_id="alice",
    )
    try:
        assert management.registry.principal_id == "alice"
        assert management.registry._call_logger.principal_id == "alice"
    finally:
        management.close()


def test_agent_binds_tracer_and_registry_to_user_id() -> None:
    from core.agent import Agent
    from llm.brain_base import Brain
    from llm.types import LLMResult
    from shared.models import LLMMessage

    class _Brain(Brain):
        def generate(self, messages: list[LLMMessage], config=None) -> LLMResult:
            del messages, config
            return LLMResult(text="ok")

    agent = Agent(brain=_Brain(), user_id="principal-alice")
    assert agent.tracer.principal_id == "principal-alice"
    assert agent.tool_registry.principal_id == "principal-alice"
    assert agent.tool_registry._call_logger.principal_id == "principal-alice"
    assert agent.tracer.instance_id == agent.trace_instance_id
    assert agent.tool_registry.instance_id == agent.trace_instance_id
    assert agent.tool_registry._call_logger.instance_id == agent.trace_instance_id


def _event(ts: str, event: str, message: str, principal_id: str | None, **meta):
    full_meta = dict(meta)
    if principal_id is not None:
        full_meta["principal_id"] = principal_id
    return {"timestamp": ts, "event": event, "message": message, "meta": full_meta}


def _seed_logs(trace_log: Path, tool_log: Path) -> None:
    groups = [
        # (minute, trace_id, owner stamp, extra intermixed events)
        (0, "automation-trace", AUTO_PID, [("member secret", MEMBER_PID), ("legacy note", None)]),
        (1, "member-trace", MEMBER_PID, []),
        (2, "legacy-trace", None, []),
        (3, "owner-ui-trace", OWNER_PID, [("member secret", MEMBER_PID)]),
        (4, "local-trace", "local", [("member secret", MEMBER_PID)]),
        (5, "member-ui-trace", MEMBER_PID, [("owner secret", OWNER_PID), ("legacy note", None)]),
    ]
    trace_records = []
    tool_records = []
    for minute, trace_id, stamp, extras in groups:
        base = f"2026-01-01 00:{minute:02d}"
        trace_records.append(_event(f"{base}:00", "user_input", f"{trace_id} input", stamp))
        for index, (message, extra_stamp) in enumerate(extras):
            trace_records.append(_event(f"{base}:0{index + 1}", "note", message, extra_stamp))
        trace_records.append(
            _event(
                f"{base}:10",
                "interaction_logged",
                f"{trace_id} done",
                stamp,
                interaction_id=trace_id,
            )
        )
        for tool, tool_stamp in (
            (f"{trace_id}-own-tool", stamp),
            (f"{trace_id}-foreign-tool", OWNER_PID if stamp != OWNER_PID else MEMBER_PID),
            (f"{trace_id}-legacy-tool", None),
        ):
            meta = {"principal_id": tool_stamp} if tool_stamp else None
            tool_records.append(
                {
                    "timestamp": f"{base}:05",
                    "tool": tool,
                    "ok": True,
                    "error": None,
                    "meta": meta,
                    "args": {},
                }
            )
    # Conflicting attribution: two interaction_logged stamps disagree.
    trace_records.append(_event("2026-01-01 00:06:00", "user_input", "conflict input", AUTO_PID))
    trace_records.append(
        _event(
            "2026-01-01 00:06:05",
            "interaction_logged",
            "conflict done",
            AUTO_PID,
            interaction_id="conflict-trace",
        )
    )
    trace_records.append(
        _event(
            "2026-01-01 00:06:06",
            "interaction_logged",
            "conflict other",
            MEMBER_PID,
            interaction_id="conflict-trace",
        )
    )
    trace_log.write_text("\n".join(json.dumps(r) for r in trace_records) + "\n")
    tool_log.write_text("\n".join(json.dumps(r) for r in tool_records) + "\n")


async def _start(monkeypatch, tmp_path: Path, agent) -> TestClient:
    from server.agent_provider import ScopedAgentProvider

    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-test-token")
    app = create_app(
        agent=agent,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token="api-test-token",
            browser_auth_mode="cloudflare",
            cloudflare_access_issuer="https://example.cloudflareaccess.com",
            cloudflare_access_aud="test",
            owner_email="owner@example.com",
        ),
        cloudflare_access_verifier=StubAccessVerifier(
            {who: VerifiedAccessClaims(email=who + "@example.com") for who in ["owner", "member"]}
        ),
    )
    app["agent_provider"] = ScopedAgentProvider(factory=lambda _scope, _config: agent)
    await app["runtime_model_state"].set_global_main(ModelConfig(provider="ollama", model="test"))
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


def test_trace_attribution_two_principals(monkeypatch, tmp_path) -> None:
    trace_log = tmp_path / "trace.log"
    tool_log = tmp_path / "tool_calls.log"
    _seed_logs(trace_log, tool_log)
    monkeypatch.setattr("server.http_api.TRACE_LOG", trace_log)
    monkeypatch.setattr("server.http_api.TOOL_CALLS_LOG", tool_log)
    agent = _FeedbackAgent()

    async def run() -> None:
        client = await _start(monkeypatch, tmp_path, agent)
        try:
            hub = client.app["ui_hub"]
            for principal_id, trace_id in (
                (OWNER_PID, "owner-ui-trace"),
                (OWNER_PID, "local-trace"),
                (MEMBER_PID, "member-ui-trace"),
                (MEMBER_PID, "legacy-trace"),
            ):
                session_id = await hub.create_session(principal_id)
                await hub.append_message(
                    session_id,
                    hub.create_message(role="assistant", content="hi", trace_id=trace_id),
                )

            # Automation reads its own trace by attribution, content
            # filtered to its stamp, stamp never exposed.
            own = await client.get("/slavik/trace/automation-trace", headers=API_BEARER)
            assert own.status == 200
            payload = await own.json()
            assert [e["message"] for e in payload["events"]] == [
                "automation-trace input",
                "automation-trace done",
            ]
            assert "principal_id" not in json.dumps(payload)

            own_tools = await client.get("/slavik/tool-calls/automation-trace", headers=API_BEARER)
            assert own_tools.status == 200
            tools_payload = await own_tools.json()
            assert [c["tool"] for c in tools_payload["tool_calls"]] == ["automation-trace-own-tool"]
            assert "principal_id" not in json.dumps(tools_payload)

            # Foreign, legacy and conflicting traces: 404, no oracle.
            for trace_id in ("member-trace", "legacy-trace", "conflict-trace", "missing"):
                for path in (f"/slavik/trace/{trace_id}", f"/slavik/tool-calls/{trace_id}"):
                    response = await client.get(path, headers=API_BEARER)
                    assert response.status == 404, path
                    assert (await response.json())["error"]["code"] == "trace_not_found"

            # Feedback follows the same access.
            for trace_id in ("member-trace", "legacy-trace"):
                response = await client.post(
                    "/slavik/feedback",
                    headers=API_BEARER,
                    json={"interaction_id": trace_id, "rating": "good"},
                )
                assert response.status == 404
            assert agent.feedback_events == []
            response = await client.post(
                "/slavik/feedback",
                headers=API_BEARER,
                json={"interaction_id": "automation-trace", "rating": "good"},
            )
            assert response.status == 200
            assert [e["interaction_id"] for e in agent.feedback_events] == ["automation-trace"]

            # Admin reads legacy/conflicting traces in full, stamp stripped.
            admin = await client.get("/slavik/trace/legacy-trace", headers=ADMIN_BEARER)
            assert admin.status == 200
            admin_payload = await admin.json()
            assert [e["message"] for e in admin_payload["events"]] == [
                "legacy-trace input",
                "legacy-trace done",
            ]
            admin_tools = await client.get("/slavik/tool-calls/legacy-trace", headers=ADMIN_BEARER)
            assert [c["tool"] for c in (await admin_tools.json())["tool_calls"]] == [
                "legacy-trace-own-tool",
                "legacy-trace-foreign-tool",
                "legacy-trace-legacy-tool",
            ]
            assert "principal_id" not in json.dumps(admin_payload)
            conflict = await client.get("/slavik/trace/conflict-trace", headers=ADMIN_BEARER)
            assert conflict.status == 200

            # UI lane: session ownership unchanged, content filtered.
            member_ui = await client.get("/ui/api/trace/member-ui-trace", headers=MEMBER)
            assert member_ui.status == 200
            assert [e["message"] for e in (await member_ui.json())["events"]] == [
                "member-ui-trace input",
                "member-ui-trace done",
            ]
            member_tools = await client.get("/ui/api/tool-calls/member-ui-trace", headers=MEMBER)
            assert [c["tool"] for c in (await member_tools.json())["tool_calls"]] == [
                "member-ui-trace-own-tool"
            ]
            # Session-owned legacy trace: access, but unstamped
            # content is not shown to a non-admin reader.
            member_legacy = await client.get("/ui/api/trace/legacy-trace", headers=MEMBER)
            assert member_legacy.status == 200
            assert (await member_legacy.json())["events"] == []
            member_legacy_tools = await client.get(
                "/ui/api/tool-calls/legacy-trace", headers=MEMBER
            )
            assert (await member_legacy_tools.json())["tool_calls"] == []

            owner_ui = await client.get("/ui/api/trace/owner-ui-trace", headers=OWNER)
            assert owner_ui.status == 200
            assert [e["message"] for e in (await owner_ui.json())["events"]] == [
                "owner-ui-trace input",
                "owner-ui-trace done",
            ]
            # Static/direct owner Agent stamps "local"; the owner UI
            # principal differs, yet the owner still sees exactly the
            # local-stamped content (member content stays hidden).
            local_ui = await client.get("/ui/api/trace/local-trace", headers=OWNER)
            assert local_ui.status == 200
            assert [e["message"] for e in (await local_ui.json())["events"]] == [
                "local-trace input",
                "local-trace done",
            ]
            local_tools = await client.get("/ui/api/tool-calls/local-trace", headers=OWNER)
            assert [c["tool"] for c in (await local_tools.json())["tool_calls"]] == [
                "local-trace-own-tool"
            ]

            # UI lane does not widen: foreign session traces stay 404,
            # including the local-stamped one for a member.
            for headers, trace_id in (
                (OWNER, "member-ui-trace"),
                (MEMBER, "owner-ui-trace"),
                (MEMBER, "local-trace"),
                (MEMBER, "automation-trace"),
            ):
                response = await client.get(f"/ui/api/trace/{trace_id}", headers=headers)
                assert response.status == 404, trace_id

            # UI feedback: own session trace only.
            response = await client.post(
                "/ui/api/feedback",
                headers=MEMBER,
                json={"interaction_id": "member-ui-trace", "rating": "good"},
            )
            assert response.status == 200
            response = await client.post(
                "/ui/api/feedback",
                headers=MEMBER,
                json={"interaction_id": "owner-ui-trace", "rating": "good"},
            )
            assert response.status == 404
        finally:
            await client.close()

    asyncio.run(run())


def test_instance_stamp_separates_parallel_same_principal_chats(tmp_path) -> None:
    # DOT P2 on #408: principal + time window cannot tell parallel
    # chats of one principal apart; the producing Agent instance
    # stamp is the exact binding for tool-call/file attribution.
    from server.http.common.trace_views import _tool_calls_for_trace_id

    trace_log = tmp_path / "trace.log"
    tool_log = tmp_path / "tool_calls.log"
    trace_records = [
        _event("2026-01-01 00:00:00", "user_input", "chat a", AUTO_PID),
        _event(
            "2026-01-01 00:00:10",
            "interaction_logged",
            "done",
            AUTO_PID,
            interaction_id="chat-a",
        ),
    ]
    trace_log.write_text("\n".join(json.dumps(r) for r in trace_records) + "\n")
    tool_records = [
        {
            "timestamp": "2026-01-01 00:00:05",
            "tool": tool,
            "ok": True,
            "error": None,
            "meta": {"principal_id": AUTO_PID, "agent_instance_id": instance},
            "args": {"path": path},
        }
        for tool, instance, path in (
            ("workspace_write", "instance-a", "a.py"),
            ("workspace_write", "instance-b", "b.py"),
        )
    ]
    tool_log.write_text("\n".join(json.dumps(r) for r in tool_records) + "\n")

    own = _tool_calls_for_trace_id(
        "chat-a",
        trace_log=trace_log,
        tool_calls_log=tool_log,
        principal_id=AUTO_PID,
        instance_id="instance-a",
    )
    assert own is not None
    assert [c["args"] for c in own] == [{"path": "a.py"}]
    assert "agent_instance_id" not in json.dumps(own)
    # Without an instance stamp nothing matches: no window-only merge.
    unbound = _tool_calls_for_trace_id(
        "chat-a",
        trace_log=trace_log,
        tool_calls_log=tool_log,
        principal_id=AUTO_PID,
        instance_id="",
    )
    assert unbound == []

    # Instance stamp also overwrites caller meta at write time.
    forged_log = tmp_path / "forged.log"
    ToolCallLogger(path=forged_log, principal_id="alice", instance_id="inst-a").log(
        "fs", ok=True, meta={"agent_instance_id": "inst-b"}
    )
    record = json.loads(forged_log.read_text().splitlines()[0])
    assert record["meta"]["agent_instance_id"] == "inst-a"


def _heavy_meta() -> dict[str, str]:
    # Caller stamp keys first: with the stamp present at sanitize
    # time, truncation preview would start with the stamp pair.
    # Each field stays under the per-field preview limit, so the
    # record only exceeds the 4096-byte record limit as a whole and
    # meta/args collapse into a preview summary.
    heavy = {"principal_id": "bob", "agent_instance_id": "inst-b"}
    heavy.update({f"field_{index}": "x" * 200 for index in range(30)})
    return heavy


def test_heavy_tracer_record_stamp_not_in_preview(tmp_path) -> None:
    trace_log = tmp_path / "trace.log"
    Tracer(path=trace_log, principal_id="alice", instance_id="inst-a").log(
        "user_input", "hi", _heavy_meta()
    )
    record = json.loads(trace_log.read_text().splitlines()[0])
    # Stamp survives as top-level meta attribution...
    assert record["meta"]["principal_id"] == "alice"
    assert record["meta"]["agent_instance_id"] == "inst-a"
    # ...but the truncation preview was built from stamp-free meta.
    preview = record["meta"]["preview"]
    assert "principal_id" not in preview
    assert "agent_instance_id" not in preview
    assert "alice" not in preview
    assert "inst-a" not in preview
    assert "bob" not in preview
    # And read_recent returns no stamp anywhere.
    recent = Tracer(path=trace_log, principal_id="alice", instance_id="inst-a").read_recent()
    assert len(recent) == 1
    serialized = json.dumps(recent)
    assert "principal_id" not in serialized
    assert "agent_instance_id" not in serialized
    assert "alice" not in serialized
    assert "inst-a" not in serialized


def test_heavy_tool_call_record_stamp_not_in_preview(tmp_path) -> None:
    tool_log = tmp_path / "tool_calls.log"
    ToolCallLogger(path=tool_log, principal_id="alice", instance_id="inst-a").log(
        "fs", ok=True, meta=_heavy_meta(), args=_heavy_meta()
    )
    record = json.loads(tool_log.read_text().splitlines()[0])
    assert record["meta"]["principal_id"] == "alice"
    assert record["meta"]["agent_instance_id"] == "inst-a"
    for preview in (record["meta"]["preview"], record["args"]["preview"]):
        assert "principal_id" not in preview
        assert "agent_instance_id" not in preview
        assert "alice" not in preview
        assert "inst-a" not in preview
        assert "bob" not in preview
    calls = ToolCallLogger(path=tool_log, principal_id="alice", instance_id="inst-a").read_recent()
    assert len(calls) == 1
    serialized = json.dumps({"meta": calls[0].meta, "args": calls[0].args})
    assert "principal_id" not in serialized
    assert "agent_instance_id" not in serialized
    assert "alice" not in serialized
    assert "inst-a" not in serialized


def test_unbound_caller_stamp_keys_are_not_recorded(tmp_path) -> None:
    # Stamp keys are reserved: an unbound writer must not record a
    # caller-supplied attribution that readers would trust.
    trace_log = tmp_path / "trace.log"
    Tracer(path=trace_log).log("user_input", "hi", {"principal_id": "bob"})
    record = json.loads(trace_log.read_text().splitlines()[0])
    assert "principal_id" not in record["meta"]

    tool_log = tmp_path / "tool_calls.log"
    ToolCallLogger(path=tool_log).log("fs", ok=True, meta={"principal_id": "bob"})
    tool_record = json.loads(tool_log.read_text().splitlines()[0])
    assert "principal_id" not in (tool_record["meta"] or {})


def test_legacy_preview_with_stamp_is_never_returned(tmp_path) -> None:
    # Records written before the stamp moved after sanitization:
    # meta.preview embeds the stamp pair as text (complete pair and
    # a pair cut mid-value at the preview boundary), args.preview
    # likewise. No issuance path may return it: trace serialization,
    # tool-calls (also the ui_chat file-merge path), read_recent.
    from server.http.common.session_transfer import _serialize_trace_events
    from server.http.common.trace_views import _tool_calls_for_trace_id

    legacy_meta = {
        "preview": (
            '{"principal_id": "alice", "agent_instance_id": "inst-a", "blob": "xxxx…[truncated]'
        ),
        "bytes_count": 5000,
        "sha256": "0" * 64,
        "principal_id": "alice",
        "agent_instance_id": "inst-a",
    }
    cut_meta = {
        "preview": '{"blob": "xxxx", "principal_id": "alice…[truncated]',
        "bytes_count": 5000,
        "sha256": "0" * 64,
        "principal_id": "alice",
        "agent_instance_id": "inst-a",
    }
    trace_log = tmp_path / "trace.log"
    trace_records = [
        {
            "timestamp": "2026-01-01 00:00:00",
            "event": "user_input",
            "message": "legacy input",
            "meta": legacy_meta,
        },
        {
            "timestamp": "2026-01-01 00:00:05",
            "event": "note",
            "message": "legacy note",
            "meta": cut_meta,
        },
        {
            "timestamp": "2026-01-01 00:00:10",
            "event": "interaction_logged",
            "message": "legacy done",
            "meta": {**legacy_meta, "interaction_id": "legacy-heavy"},
        },
    ]
    trace_log.write_text("\n".join(json.dumps(r) for r in trace_records) + "\n")
    tool_log = tmp_path / "tool_calls.log"
    tool_records = [
        {
            "timestamp": "2026-01-01 00:00:05",
            "tool": "workspace_write",
            "ok": True,
            "error": None,
            "meta": legacy_meta,
            "args": {
                "preview": '{"principal_id": "alice", "path": "a.py"…[truncated]',
                "bytes_count": 5000,
                "sha256": "0" * 64,
            },
        }
    ]
    tool_log.write_text("\n".join(json.dumps(r) for r in tool_records) + "\n")

    def assert_stamp_free(payload: object) -> None:
        serialized = json.dumps(payload)
        assert "principal_id" not in serialized
        assert "agent_instance_id" not in serialized
        assert "alice" not in serialized
        assert "inst-a" not in serialized

    assert_stamp_free(_serialize_trace_events(trace_records))  # type: ignore[arg-type]
    tool_calls = _tool_calls_for_trace_id(
        "legacy-heavy",
        trace_log=trace_log,
        tool_calls_log=tool_log,
        principal_id="alice",
        instance_id="inst-a",
    )
    assert tool_calls is not None and len(tool_calls) == 1
    assert_stamp_free(tool_calls)
    # Admin lane (no principal filter) strips the stamp too.
    admin_calls = _tool_calls_for_trace_id(
        "legacy-heavy", trace_log=trace_log, tool_calls_log=tool_log
    )
    assert admin_calls is not None and len(admin_calls) == 1
    assert_stamp_free(admin_calls)

    recent = Tracer(path=trace_log, principal_id="alice").read_recent()
    assert len(recent) == 3
    assert_stamp_free(recent)
    calls = ToolCallLogger(path=tool_log, principal_id="alice").read_recent()
    assert len(calls) == 1
    assert_stamp_free({"meta": calls[0].meta, "args": calls[0].args})
