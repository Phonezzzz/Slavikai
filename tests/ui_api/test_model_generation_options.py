"""Owner can edit only ordinary generation options of the exact saved default."""

import asyncio
import json
from dataclasses import replace

import pytest

from config.model_store import load_model_configs, save_model_configs
from llm.types import ModelConfig
from tests.ui_api.test_memory_management import _isolate, _start

OWNER = {"Cf-Access-Jwt-Assertion": "owner"}
MEMBER = {"Cf-Access-Jwt-Assertion": "member"}


def _configure(monkeypatch, root, config):
    _isolate(monkeypatch, root)
    path = root / "models.json"
    for name, file in (
        ("MODEL_CONFIG_PATH", path),
        ("UI_SETTINGS_PATH", root / "ui.json"),
        ("API_KEYS_PATH", root / "keys.json"),
    ):
        monkeypatch.setattr("server.http_api." + name, file)
    save_model_configs(config, path)
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: load_model_configs(path))
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda *args, **kwargs: ([config.model], None),
    )
    return path


def _body(config, options):
    return {
        "model": {"provider": config.provider, "model": config.model, "generation_options": options}
    }


def test_exact_default_sampling_persists_without_reconfiguring_explicit_session(
    monkeypatch,
    tmp_path,
):
    initial = ModelConfig(
        provider="local",
        model="opaque-model",
        temperature=0.23,
        top_p=0.61,
        max_tokens=2345,
        context_limit_tokens=8192,
        input_budget_chars=16000,
        context_limit_source="route_configuration",
        api_key="PRIVATE_FIXTURE",
        base_url="https://fixture.invalid/v1/chat/completions",
        system_prompt="fixture prompt",
        extra_headers={"X-Test": "fixture"},
    )
    path = _configure(monkeypatch, tmp_path, initial)
    updated = replace(initial, temperature=0.4, top_p=None)

    async def run():
        client = await _start()
        try:
            h = OWNER
            read = await client.get("/ui/api/settings", headers=h)
            view = (await read.json())["settings"]["model_config_snapshot"]
            assert set(view["editable_generation_options"]["fields"]) == {"temperature", "top_p"}
            assert view["editable_generation_options"]["basis"] == "adapter_serialization"
            first = await client.post("/ui/api/sessions", headers=h)
            inherited = (await first.json())["session"]["session_id"]
            other = await client.post("/ui/api/sessions", headers=h)
            explicit = (await other.json())["session"]["session_id"]
            selected = await client.post(
                "/ui/api/session-model",
                headers={**h, "X-Slavik-Session": explicit},
                json={"provider": initial.provider, "model": initial.model},
            )
            assert selected.status == 200
            resolver = client.app["runtime_model_resolver"]
            old_request = await resolver.resolve_main(inherited)
            assert old_request == initial
            assert await resolver.resolve_main(explicit) == initial

            def fail_catalog(*args, **kwargs):
                pytest.fail("Exact identity option edit must not probe provider")

            monkeypatch.setattr("server.http_api._fetch_provider_models", fail_catalog)
            response = await client.post(
                "/ui/api/settings",
                headers=h,
                json=_body(initial, {"temperature": 0.4, "top_p": None}),
            )
            assert response.status == 200, await response.text()
            raw = await response.text()
            assert "PRIVATE_FIXTURE" not in raw
            view = json.loads(raw)["settings"]["model_config_snapshot"]
            assert view["values"]["temperature"] == 0.4
            assert view["values"]["top_p"] is None
            assert load_model_configs(path) == updated
            assert await resolver.resolve_main(explicit) == initial
            # A request already holding this immutable config keeps it; an inherited
            # same-identity session can see the new default on its NEXT resolution.
            assert old_request == initial
            assert await resolver.resolve_main(inherited) == updated
            new = await client.post("/ui/api/sessions", headers=h)
            newest = (await new.json())["session"]["session_id"]
            assert await resolver.resolve_main(newest) == updated
        finally:
            await client.close()
        reloaded = await _start()
        try:
            response = await reloaded.get("/ui/api/settings", headers=OWNER)
            assert (await response.json())["settings"]["model_config_snapshot"]["values"][
                "temperature"
            ] == 0.4
            assert await reloaded.app["runtime_model_state"].get_global_main() == updated
        finally:
            await reloaded.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": True},
        {"temperature": "0.2"},
        {"temperature": -1},
        {"temperature": 3},
        {"temperature": None},
        {"top_p": 1.1},
        {"top_p": False},
        {"max_tokens": 1},
        {"context_limit_tokens": 1},
        {"api_key": "value"},
        {"base_url": "https://example.invalid"},
        {},
        [],
    ],
)
def test_invalid_or_noneditable_generation_options_leave_config_unchanged(
    monkeypatch,
    tmp_path,
    options,
):
    initial = ModelConfig(provider="local", model="fixture")
    path = _configure(monkeypatch, tmp_path, initial)
    before = path.read_bytes()

    async def run():
        client = await _start()
        try:
            response = await client.post(
                "/ui/api/settings", headers=OWNER, json=_body(initial, options)
            )
            assert response.status == 400
            assert path.read_bytes() == before
            assert await client.app["runtime_model_state"].get_global_main() == initial
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "config",
    [
        ModelConfig(provider="unknown", model="fixture"),
        ModelConfig(provider="deepseek", model="fixture", thinking_enabled=True),
        ModelConfig(provider="xai", model="fixture", web_search_enabled=True),
        ModelConfig(provider="custom-" + "a" * 32, model="fixture"),
    ],
)
def test_unsupported_default_route_has_no_editable_sampling(monkeypatch, tmp_path, config):
    path = _configure(monkeypatch, tmp_path, config)
    before = path.read_bytes()

    async def run():
        client = await _start()
        try:
            read = await client.get("/ui/api/settings", headers=OWNER)
            view = (await read.json())["settings"]["model_config_snapshot"]
            assert view["editable_generation_options"]["fields"] == {}
            response = await client.post(
                "/ui/api/settings", headers=OWNER, json=_body(config, {"temperature": 0.1})
            )
            assert response.status == 400
            assert path.read_bytes() == before
        finally:
            await client.close()

    asyncio.run(run())


def test_owner_only_and_exact_saved_identity(monkeypatch, tmp_path):
    initial = ModelConfig(provider="local", model="fixture")
    path = _configure(monkeypatch, tmp_path, initial)
    before = path.read_bytes()

    async def run():
        client = await _start()
        try:
            denied = await client.post(
                "/ui/api/settings", headers=MEMBER, json=_body(initial, {"temperature": 0.1})
            )
            assert denied.status == 403
            stale = await client.post(
                "/ui/api/settings",
                headers=OWNER,
                json=_body(replace(initial, model="other"), {"temperature": 0.1}),
            )
            assert stale.status == 409
            mixed = await client.post(
                "/ui/api/settings",
                headers=OWNER,
                json={**_body(initial, {"temperature": 0.1}), "memory": {"inbox_max_items": 1}},
            )
            assert mixed.status == 400
            assert path.read_bytes() == before
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("provider", ["local", "openrouter", "xai", "inception", "deepseek"])
def test_advertised_sampling_controls_match_actual_adapter_serialization(provider):
    from llm.brain_factory import create_brain
    from llm.types import LLMMessage
    from server.http.common.model_config_snapshot import (
        apply_generation_options,
        build_model_config_snapshot,
    )

    saved = ModelConfig(provider=provider, model="fixture", max_tokens=123)
    view = build_model_config_snapshot(saved, include_generation_editability=True)
    assert set(view["editable_generation_options"]["fields"]) == {"temperature", "top_p"}
    updated = apply_generation_options(saved, {"temperature": 0.21, "top_p": 0.7})
    brain = create_brain(updated, api_key="fixture-unused")
    payload = brain.prepare_provider_payload([LLMMessage(role="user", content="fixture")])
    assert payload is not None
    assert payload["temperature"] == 0.21
    assert payload["top_p"] == 0.7
    assert payload["max_tokens"] == 123


def test_paused_snapshots_and_plan_subscription_are_not_editable():
    from server.http.common.model_config_snapshot import build_model_config_snapshot

    local = ModelConfig(provider="local", model="fixture")
    assert "editable_generation_options" not in build_model_config_snapshot(local)
    plan = ModelConfig(provider="chatgpt-plan-" + "a" * 32, model="fixture")
    snapshot = build_model_config_snapshot(plan, include_generation_editability=True)
    assert snapshot["editable_generation_options"]["fields"] == {}


def test_partial_edit_preserves_fallbacks_and_refuses_file_runtime_disagreement(
    monkeypatch,
    tmp_path,
):
    from config.model_store import load_fallback_route_configs, model_config_to_dict

    initial = ModelConfig(provider="local", model="fixture", temperature=0.25, top_p=0.6)
    fallback = ModelConfig(provider="openrouter", model="fallback-fixture", max_tokens=123)
    path = _configure(monkeypatch, tmp_path, initial)
    path.write_text(
        json.dumps(
            {
                "main": model_config_to_dict(initial),
                "fallback_routes": [model_config_to_dict(fallback)],
            }
        )
    )
    expected = replace(initial, temperature=0.1)

    async def run():
        client = await _start()
        try:
            response = await client.post(
                "/ui/api/settings",
                headers=OWNER,
                json=_body(initial, {"temperature": 0.1}),
            )
            assert response.status == 200
            assert load_model_configs(path) == expected
            assert load_fallback_route_configs(path) == (fallback,)
            # External config file edits do not implicitly reconfigure runtime.
            # A stale Settings edit must not activate those differences either.
            save_model_configs(replace(expected, temperature=0.5), path)
            before = path.read_bytes()
            stale = await client.post(
                "/ui/api/settings",
                headers=OWNER,
                json=_body(initial, {"top_p": 0.2}),
            )
            assert stale.status == 409
            assert path.read_bytes() == before
            assert await client.app["runtime_model_state"].get_global_main() == expected
        finally:
            await client.close()

    asyncio.run(run())


def test_xai_search_route_omits_sampling_on_wire_and_in_editable_fields():
    from llm.brain_factory import create_brain
    from llm.types import LLMMessage
    from server.http.common.model_config_snapshot import build_model_config_snapshot

    saved = ModelConfig(
        provider="xai",
        model="fixture",
        temperature=0.21,
        top_p=0.7,
        web_search_enabled=True,
    )
    brain = create_brain(saved, api_key="fixture-unused")
    payload = brain.prepare_provider_payload([LLMMessage(role="user", content="fixture")])
    assert payload is not None
    assert payload["tools"] == [{"type": "web_search"}]
    assert "temperature" not in payload
    assert "top_p" not in payload
    view = build_model_config_snapshot(saved, include_generation_editability=True)
    assert view["editable_generation_options"]["fields"] == {}


@pytest.mark.parametrize("temperature, status", [(-1, 400), (0.4, 200)])
def test_sampling_only_requests_do_not_cleanup_unrelated_legacy_settings(
    monkeypatch, tmp_path, temperature, status
):
    initial = ModelConfig(provider="local", model="fixture")
    path = _configure(monkeypatch, tmp_path, initial)
    ui_path = tmp_path / "ui.json"
    # Synthetic historical key entry: the ordinary installation Settings
    # handler removes it, but a separate sampling-only transaction must not.
    ui_path.write_text(json.dumps({"providers": {"xai": {"api_key": "fixture-unused"}}}))

    async def run():
        client = await _start()
        try:
            ui_before = ui_path.read_bytes()
            response = await client.post(
                "/ui/api/settings",
                headers=OWNER,
                json=_body(initial, {"temperature": temperature}),
            )
            assert response.status == status
            assert ui_path.read_bytes() == ui_before
            expected = initial if status == 400 else replace(initial, temperature=temperature)
            assert load_model_configs(path) == expected
        finally:
            await client.close()

    asyncio.run(run())


def test_direct_flash_nonthinking_top_p_is_saved_read_only_and_edit_refused(monkeypatch, tmp_path):
    initial = ModelConfig(provider="deepseek", model="deepseek-flash", temperature=0.3, top_p=0.6)
    path = _configure(monkeypatch, tmp_path, initial)
    before = path.read_bytes()

    async def run():
        client = await _start()
        try:
            view = (await (await client.get("/ui/api/settings", headers=OWNER)).json())["settings"][
                "model_config_snapshot"
            ]
            assert set(view["editable_generation_options"]["fields"]) == {"temperature"}
            assert view["values"]["top_p"] == 0.6
            assert view["documented_sampling_effects"] == {
                "basis": "provider_documentation",
                "profile": "deepseek_flash",
                "thinking": False,
                "top_p": {"kind": "fixed", "value": 1.0},
            }
            response = await client.post(
                "/ui/api/settings", headers=OWNER, json=_body(initial, {"top_p": 1.0})
            )
            assert response.status == 400
            assert path.read_bytes() == before
            accepted = await client.post(
                "/ui/api/settings", headers=OWNER, json=_body(initial, {"temperature": 0.4})
            )
            assert accepted.status == 200
            persisted = load_model_configs(path)
            assert persisted == replace(initial, temperature=0.4)
            from llm.brain_factory import create_brain
            from llm.types import LLMMessage

            payload = create_brain(persisted, api_key="fixture-unused").prepare_provider_payload(
                [LLMMessage(role="user", content="fixture")]
            )
            assert payload["temperature"] == 0.4 and payload["top_p"] == 0.6
            assert payload["thinking"] == {"type": "disabled"}
        finally:
            await client.close()

    asyncio.run(run())


def test_documented_flash_thinking_top_p_editability_and_wire():
    from llm.brain_factory import create_brain
    from llm.types import LLMMessage
    from server.http.common.model_config_snapshot import (
        apply_generation_options,
        build_model_config_snapshot,
    )

    saved = ModelConfig(
        provider="deepseek",
        model="deepseek-flash",
        thinking_enabled=True,
        temperature=0.21,
        top_p=0.6,
    )
    view = build_model_config_snapshot(saved, include_generation_editability=True)
    assert view["editable_generation_options"]["fields"] == {
        "top_p": {"min": 0.95, "max": 1, "nullable": True}
    }
    assert view["documented_sampling_effects"] == {
        "basis": "provider_documentation",
        "profile": "deepseek_flash",
        "thinking": True,
        "temperature": {"kind": "ignored"},
        "top_p": {"kind": "range", "min": 0.95, "max": 1.0},
    }
    payload = create_brain(saved, api_key="fixture-unused").prepare_provider_payload(
        [LLMMessage(role="user", content="fixture")]
    )
    assert payload["temperature"] == 0.21 and payload["top_p"] == 0.6
    updated = apply_generation_options(saved, {"top_p": 0.97})
    assert updated == replace(saved, top_p=0.97)
    for boundary in (0.95, 1, 1.0):
        assert apply_generation_options(saved, {"top_p": boundary}).top_p == boundary
    assert apply_generation_options(saved, {"top_p": None}).top_p is None
    for invalid in ({"top_p": 0.6}, {"top_p": 1.01}, {"temperature": 0.4}):
        with pytest.raises(ValueError):
            apply_generation_options(saved, invalid)
    for other, expected_fields in (
        (replace(saved, model="unknown-future-model"), set()),
        # OpenRouter thinking is prompt-injected; its ordinary sampling
        # controls remain the pre-existing adapter-serialization surface.
        (replace(saved, provider="openrouter"), {"temperature", "top_p"}),
        (replace(saved, base_url="https://fixture.invalid"), set()),
    ):
        unknown = build_model_config_snapshot(other, include_generation_editability=True)
        assert "documented_sampling_effects" not in unknown
        assert set(unknown["editable_generation_options"]["fields"]) == expected_fields
    assert "documented_sampling_effects" not in build_model_config_snapshot(saved)
    unknown = replace(saved, model="unknown-future-model", thinking_enabled=False)
    view = build_model_config_snapshot(unknown, include_generation_editability=True)
    assert set(view["editable_generation_options"]["fields"]) == {"temperature", "top_p"}
    assert "documented_sampling_effects" not in view


@pytest.mark.parametrize("minimum, maximum", [(False, 1), (0.95, True)])
def test_sampling_bounds_reject_boolean_metadata(monkeypatch, minimum, maximum):
    from server.http.common import model_config_snapshot

    config = ModelConfig(provider="deepseek", model="deepseek-flash", thinking_enabled=True)
    monkeypatch.setattr(
        model_config_snapshot,
        "editable_generation_option_fields",
        lambda _config: {"top_p": {"min": minimum, "max": maximum, "nullable": True}},
    )
    with pytest.raises(ValueError):
        model_config_snapshot.apply_generation_options(config, {"top_p": 0.97})


def test_flash_thinking_top_p_persists_through_settings_api(monkeypatch, tmp_path):
    initial = ModelConfig(
        provider="deepseek",
        model="deepseek-flash",
        thinking_enabled=True,
        temperature=0.21,
        top_p=0.6,
    )
    path = _configure(monkeypatch, tmp_path, initial)

    async def run():
        client = await _start()
        try:
            view = (await (await client.get("/ui/api/settings", headers=OWNER)).json())["settings"][
                "model_config_snapshot"
            ]
            assert view["editable_generation_options"]["fields"] == {
                "top_p": {"min": 0.95, "max": 1, "nullable": True}
            }

            def fail_catalog(*args, **kwargs):
                pytest.fail("Generation option edit must not probe provider")

            monkeypatch.setattr("server.http_api._fetch_provider_models", fail_catalog)
            for invalid in ({"top_p": 0.6}, {"temperature": 0.4}):
                refused = await client.post(
                    "/ui/api/settings", headers=OWNER, json=_body(initial, invalid)
                )
                assert refused.status == 400
                assert load_model_configs(path) == initial
            accepted = await client.post(
                "/ui/api/settings", headers=OWNER, json=_body(initial, {"top_p": 0.97})
            )
            assert accepted.status == 200, await accepted.text()
            view = (await accepted.json())["settings"]["model_config_snapshot"]
            assert view["values"]["top_p"] == 0.97
            assert load_model_configs(path) == replace(initial, top_p=0.97)
        finally:
            await client.close()

    asyncio.run(run())
