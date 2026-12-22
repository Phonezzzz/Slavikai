"""Bounded approval stores (E08 slice 72).

Probe on the pre-slice main: 5000 approve-session scopes were all
retained, 2000 identical session desktop rules accumulated on one
scope, empty approve/revoke left entries behind, 600 identical
persistent rules wrote a 3.28 MB file, and a planted 20 MB store
file loaded whole. Approval grants are security state: capacity
refusal must be explicit and must never evict a live grant.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.desktop_policy import (
    MAX_DESKTOP_RULE_DESCRIPTION_CHARS,
    MAX_PERSISTENT_DESKTOP_RULES,
    DesktopApprovalCapacityError,
    DesktopApprovalRule,
    DesktopApprovalScope,
    DesktopPolicyStore,
)
from server.agent_provider import AgentScope
from server.http.app import create_app
from server.http.common.request_identity import VerifiedAccessClaims
from server.http.common.runtime_contract import (
    MAX_APPROVAL_SCOPES,
    ApprovalStoreCapacityError,
    SessionApprovalStore,
)
from server.ui_session_storage import InMemoryUISessionStorage
from shared.identity import principal_id_for_email
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.test_memory_management import _isolate


def _rule(
    *,
    effect: str = "deny",
    source: str = "persistent",
    target: str = "btn",
    description: str = "",
    subject: str = "owner",
) -> DesktopApprovalRule:
    return DesktopApprovalRule.create(
        effect=effect,  # type: ignore[arg-type]
        scope=DesktopApprovalScope(tool="desktop_gui", action="click", target_pattern=target),
        source=source,  # type: ignore[arg-type]
        description=description,
        subject_principal_id=subject,
    )


def test_session_approval_store_bounds_scopes_without_evicting() -> None:
    async def run() -> None:
        store = SessionApprovalStore(max_scopes=3)
        for index in range(3):
            await store.approve(AgentScope("automation", f"s-{index}"), {"SUDO"})
        with pytest.raises(ApprovalStoreCapacityError):
            await store.approve(AgentScope("automation", "s-new"), {"SUDO"})
        # Existing scope still updates; live grants are not evicted.
        updated = await store.approve(AgentScope("automation", "s-0"), {"NETWORK_RISK"})
        assert updated == {"SUDO", "NETWORK_RISK"}
        assert await store.get_categories(AgentScope("automation", "s-1")) == {"SUDO"}
        # Clearing a scope frees its slot.
        await store.clear_session(AgentScope("automation", "s-1"))
        await store.approve(AgentScope("automation", "s-new"), {"SUDO"})
        assert await store.get_categories(AgentScope("automation", "s-new")) == {"SUDO"}

    asyncio.run(run())


def test_session_approval_store_empty_entries_not_retained() -> None:
    async def run() -> None:
        store = SessionApprovalStore(max_scopes=1)
        assert await store.approve(AgentScope("o", "empty"), set()) == set()
        assert await store.revoke(AgentScope("o", "absent"), {"SUDO"}) == set()
        # Neither empty operation consumed the single slot.
        await store.approve(AgentScope("o", "real"), {"SUDO"})
        # Revoking the last category frees the slot again.
        assert await store.revoke(AgentScope("o", "real"), {"SUDO"}) == set()
        await store.approve(AgentScope("o", "next"), {"SUDO"})

    asyncio.run(run())


def test_session_desktop_rules_dedup_and_bounds() -> None:
    async def run() -> None:
        store = SessionApprovalStore(
            max_scopes=2, max_desktop_rules_per_scope=2, max_total_desktop_rules=3
        )
        scope = AgentScope("owner", "s1")
        first = await store.add_desktop_rule(scope, _rule(source="session"))
        again = await store.add_desktop_rule(scope, _rule(source="session"))
        assert len(first) == len(again) == 1
        # Once rules are single-use grants: duplicates stay distinct.
        await store.add_desktop_rule(scope, _rule(source="once"))
        with pytest.raises(ApprovalStoreCapacityError):
            await store.add_desktop_rule(scope, _rule(source="session", target="other"))
        other = AgentScope("owner", "s2")
        await store.add_desktop_rule(other, _rule(source="session", target="x"))
        with pytest.raises(ApprovalStoreCapacityError):
            await store.add_desktop_rule(other, _rule(source="session", target="y"))
        # A third scope is refused by the scope budget, existing kept.
        with pytest.raises(ApprovalStoreCapacityError):
            await store.approve(AgentScope("owner", "s3"), {"SUDO"})
        assert len(await store.get_desktop_rules(scope)) == 2

    asyncio.run(run())


def test_persistent_store_dedup_caps_and_legacy_over_cap(tmp_path) -> None:
    path = tmp_path / "rules.json"
    store = DesktopPolicyStore(path, max_rules=3, max_rules_per_subject=2)
    created = store.add_rule(_rule(description="same"))
    duplicate = store.add_rule(_rule(description="same"))
    assert duplicate.rule_id == created.rule_id
    assert len(store.list_rules()) == 1
    store.add_rule(_rule(target="b"))
    with pytest.raises(DesktopApprovalCapacityError):
        store.add_rule(_rule(target="c"))
    store.add_rule(_rule(target="c", subject="member"))
    with pytest.raises(DesktopApprovalCapacityError):
        store.add_rule(_rule(target="d", subject="member2"))
    # Legacy over-cap store still lists and deletes; adds refuse
    # until deletions bring it back under the cap.
    legacy = [_rule(target=f"t-{index}").to_dict() for index in range(5)]
    path.write_text(json.dumps(legacy))
    assert len(store.list_rules()) == 5
    with pytest.raises(DesktopApprovalCapacityError):
        store.add_rule(_rule(target="new", subject="member2"))
    for item in legacy[:3]:
        assert store.remove_rule(item["rule_id"])
    store.add_rule(_rule(target="new", subject="member2"))
    assert len(store.list_rules()) == 3


def test_persistent_store_load_bounds_fail_closed(tmp_path) -> None:
    path = tmp_path / "rules.json"
    store = DesktopPolicyStore(path, max_load_bytes=1024, max_load_rules=2)
    planted = _rule().to_dict()
    planted["description"] = "x" * 2000
    path.write_text(json.dumps([planted]))
    with pytest.raises(ValueError, match="too large|exceeds"):
        store.list_rules()
    path.write_text(json.dumps([_rule(target=f"t-{i}").to_dict() for i in range(3)]))
    count_store = DesktopPolicyStore(path, max_load_rules=2)
    with pytest.raises(ValueError, match="too many|exceeds"):
        count_store.list_rules()


def test_rule_text_lengths_bounded_on_create_and_update(tmp_path) -> None:
    with pytest.raises(ValueError):
        _rule(description="x" * (MAX_DESKTOP_RULE_DESCRIPTION_CHARS + 1))
    with pytest.raises(ValueError):
        DesktopApprovalRule.create(
            effect="deny",
            scope=DesktopApprovalScope(tool="t" * 5000, action="click"),
            source="persistent",
        )
    with pytest.raises(ValueError):
        DesktopApprovalRule.create(
            effect="deny",
            scope=DesktopApprovalScope(
                tool="desktop_gui", action="click", actions=tuple(f"a{i}" for i in range(200))
            ),
            source="persistent",
        )
    store = DesktopPolicyStore(tmp_path / "rules.json")
    created = store.add_rule(_rule())
    with pytest.raises(ValueError):
        store.update_rule(
            created.rule_id, description="x" * (MAX_DESKTOP_RULE_DESCRIPTION_CHARS + 1)
        )
    assert store.list_rules()[0].description == ""


def test_capacity_constants_are_generous_but_finite() -> None:
    assert 1000 <= MAX_APPROVAL_SCOPES <= 16384
    assert 128 <= MAX_PERSISTENT_DESKTOP_RULES <= 4096


def test_approve_session_capacity_refusal_is_typed(monkeypatch, tmp_path) -> None:
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-secret")

    async def run() -> None:
        app = create_app(
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="api-secret", browser_auth_mode="token"),
        )
        store = app["session_store"]
        for index in range(MAX_APPROVAL_SCOPES):
            await store.approve(AgentScope("automation", f"fill-{index}"), {"SUDO"})
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            headers = {"Authorization": "Bearer admin-secret"}
            refused = await client.post(
                "/slavik/approve-session",
                headers=headers,
                json={"session_id": "brand-new", "categories": ["SUDO"]},
            )
            assert refused.status == 503
            payload = await refused.json()
            assert payload["error"]["code"] == "approval_capacity_exceeded"
            # The automation principal scope of an existing grant
            # still updates: fill scopes belong to that principal
            # only if it matches, so use a direct store check for
            # the no-eviction half instead of a second HTTP grant.
            assert await store.get_categories(AgentScope("automation", "fill-0")) == {"SUDO"}
        finally:
            await client.close()

    asyncio.run(run())


def test_desktop_rule_create_capacity_refusal_is_typed(monkeypatch, tmp_path) -> None:
    _isolate(monkeypatch, tmp_path)
    owner = principal_id_for_email("owner@example.com")
    path = tmp_path / "rules.json"
    seeded = [
        _rule(target=f"t-{index}", subject=owner).to_dict()
        for index in range(MAX_PERSISTENT_DESKTOP_RULES)
    ]
    path.write_text(json.dumps(seeded))
    store = DesktopPolicyStore(path, legacy_subject_principal_id=owner)

    async def run() -> None:
        client = TestClient(
            TestServer(
                create_app(
                    ui_storage=InMemoryUISessionStorage(),
                    desktop_policy_store=store,
                    auth_config=HttpAuthConfig(
                        api_token="api-secret",
                        browser_auth_mode="cloudflare",
                        cloudflare_access_issuer="https://fixture.cloudflareaccess.com",
                        cloudflare_access_aud="fixture",
                        owner_email="owner@example.com",
                    ),
                    cloudflare_access_verifier=StubAccessVerifier(
                        {"owner": VerifiedAccessClaims(email="owner@example.com")}
                    ),
                )
            )
        )
        await client.start_server()
        try:
            headers = {"Cf-Access-Jwt-Assertion": "owner"}
            refused = await client.post(
                "/ui/api/desktop/approvals",
                headers=headers,
                json={
                    "effect": "deny",
                    "scope": {"tool": "desktop_gui", "action": "click", "target_pattern": "new"},
                },
            )
            assert refused.status == 503
            payload = await refused.json()
            assert payload["error"]["code"] == "desktop_approval_capacity_exceeded"
            listed = await client.get("/ui/api/desktop/approvals", headers=headers)
            assert listed.status == 200
            assert len((await listed.json())["rules"]) == MAX_PERSISTENT_DESKTOP_RULES
        finally:
            await client.close()

    asyncio.run(run())


def test_persistent_write_never_bricks_store_past_load_bound(tmp_path) -> None:
    path = tmp_path / "rules.json"
    store = DesktopPolicyStore(path, max_load_bytes=20_000)
    big_actions = tuple(f"action-{index}-" + "x" * 100 for index in range(64))
    added = 0
    with pytest.raises(DesktopApprovalCapacityError):
        for index in range(10):
            store.add_rule(
                DesktopApprovalRule.create(
                    effect="deny",
                    scope=DesktopApprovalScope(
                        tool="desktop_gui",
                        action="click",
                        target_pattern=f"t-{index}",
                        actions=big_actions,
                    ),
                    source="persistent",
                    subject_principal_id="owner",
                )
            )
            added += 1
    assert 0 < added < 10
    # The previous readable version survived the refused write.
    assert len(store.list_rules()) == added
    assert path.stat().st_size <= 20_000
    # Update into an oversized shape refuses the same way.
    with pytest.raises(DesktopApprovalCapacityError):
        store.update_rule(
            store.list_rules()[0].rule_id,
            scope=DesktopApprovalScope(
                tool="desktop_gui",
                action="click",
                target_pattern="z" * 4000,
                actions=big_actions,
            ),
        )
    assert len(store.list_rules()) == added


def test_capacity_refusal_restores_pending_decision() -> None:
    # The grant refusal happens before any effect, so the
    # answered pause must return to pending (retryable), not
    # resolve. Guard the validation-code set that drives the
    # restore in _complete_ui_decision.
    import ast
    from pathlib import Path

    tree = ast.parse(Path("server/http/handlers/decision.py").read_text())
    code_sets = [
        {elt.value for elt in node.elts if isinstance(elt, ast.Constant)}
        for node in ast.walk(tree)
        if isinstance(node, ast.Set)
    ]
    assert any(
        "approval_continuation_unavailable" in codes
        and "approval_capacity_exceeded" in codes
        and "invalid_desktop_approval_scope" in codes
        for codes in code_sets
    )


def test_legacy_migration_write_never_bricks_store(tmp_path) -> None:
    path = tmp_path / "rules.json"
    legacy = _rule(subject="legacy").to_dict()
    legacy["description"] = "x" * 400
    path.write_text(json.dumps([legacy]))
    # The migrated subject is longer than "legacy": persisting
    # the migration would cross this load ceiling, so the read
    # must serve the migration in memory and keep the readable
    # file instead of bricking the store by reading it.
    store = DesktopPolicyStore(
        path,
        legacy_subject_principal_id="owner-with-a-much-longer-principal-id",
        max_load_bytes=path.stat().st_size + 10,
    )
    rules = store.list_rules()
    assert rules[0].subject_principal_id == "owner-with-a-much-longer-principal-id"
    assert store.list_rules()[0].rule_id == rules[0].rule_id
    assert store.remove_rule(rules[0].rule_id)
    assert store.list_rules() == []
