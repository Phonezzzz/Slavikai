from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from config.model_store import (
    load_model_configs,
    model_config_from_dict,
    model_config_to_dict,
    save_model_configs,
)
from llm.types import ModelConfig


def test_model_config_roundtrip(tmp_path: Path) -> None:
    cfg = ModelConfig(
        provider="openrouter",
        model="gpt-test",
        temperature=0.5,
        max_tokens=128,
        system_prompt="hi",
    )
    path = tmp_path / "model.json"
    save_model_configs(cfg, path)
    loaded_main = load_model_configs(path)
    assert loaded_main and loaded_main.model == "gpt-test"

    data = model_config_to_dict(cfg)
    roundtrip = model_config_from_dict(data)
    assert roundtrip.model == cfg.model
    assert json.loads(path.read_text())["main"]["model"] == "gpt-test"


def test_load_model_configs_returns_none_for_missing_path(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing-model.json"
    assert load_model_configs(missing_path) is None


def test_load_model_configs_returns_none_when_main_missing(tmp_path: Path) -> None:
    path = tmp_path / "model-without-main.json"
    path.write_text(json.dumps({}), encoding="utf-8")
    assert load_model_configs(path) is None


@pytest.mark.parametrize("enabled", [True, False])
def test_saved_web_search_bool_survives_file_reload(tmp_path: Path, enabled: bool) -> None:
    path = tmp_path / "model.json"
    save_model_configs(
        ModelConfig(provider="xai", model="fixture", web_search_enabled=enabled), path
    )
    before = path.read_bytes()
    for _ in range(2):
        loaded = load_model_configs(path)
        assert loaded is not None and loaded.web_search_enabled is enabled
    assert path.read_bytes() == before


def test_missing_web_search_flag_remains_disabled() -> None:
    loaded = model_config_from_dict({"provider": "xai", "model": "fixture"})
    assert loaded.web_search_enabled is False


@pytest.mark.parametrize("invalid", [None, "false", "true", 0, 1, [], {}])
def test_non_bool_saved_web_search_flag_is_rejected_without_value_echo(invalid) -> None:
    with pytest.raises(ValueError, match="^web_search_enabled must be a boolean$"):
        model_config_from_dict(
            {"provider": "xai", "model": "fixture", "web_search_enabled": invalid}
        )


@pytest.mark.parametrize("enabled", [True, False])
def test_loaded_web_flag_reaches_existing_adapter_without_changing_override_precedence(
    monkeypatch, tmp_path: Path, enabled: bool
) -> None:
    import asyncio

    from llm.brain_factory import create_brain
    from server.http.common.runtime_model_state import (
        RuntimeModelResolver,
        build_runtime_model_state_from_persisted,
    )
    from shared.models import LLMMessage
    from tests.test_llm_clients import _mock_response

    path = tmp_path / "models.json"
    save_model_configs(
        ModelConfig(provider="xai", model="fixture", web_search_enabled=enabled), path
    )
    store = build_runtime_model_state_from_persisted(
        load_model_configs_fn=lambda: load_model_configs(path)
    )
    # Changing the saved file does not mutate the already hydrated runtime config.
    save_model_configs(
        ModelConfig(provider="xai", model="fixture", web_search_enabled=not enabled), path
    )
    calls = []

    def transport(url, json, headers, timeout, stream, allow_redirects):  # noqa: ANN001, ARG001
        calls.append((url, json))
        return _mock_response(
            {
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "fixture"}]}
                ],
                "choices": [{"message": {"content": "fixture"}}],
            }
        )

    monkeypatch.setattr("llm.xai_brain.requests.post", transport)

    async def run():
        resolver = RuntimeModelResolver(store)
        config = await resolver.resolve_main("no-model-selection")
        assert config is not None and config.web_search_enabled is enabled
        brain = create_brain(config, api_key="inert-fixture-key")
        assert (
            brain.generate([LLMMessage(role="user", content="fixture request")]).text == "fixture"
        )
        await store.set_session_override("overridden", ModelConfig(provider="xai", model="fixture"))
        override = await resolver.resolve_main("overridden")
        assert override is not None and override.web_search_enabled is False
        assert (
            create_brain(override, api_key="inert-fixture-key")
            .generate([LLMMessage(role="user", content="fixture override")])
            .text
            == "fixture"
        )

    asyncio.run(run())
    assert len(calls) == 2
    if enabled:
        assert calls[0][0] == "https://api.x.ai/v1/responses"
        assert calls[0][1]["tools"] == [{"type": "web_search"}]
    else:
        assert calls[0][0] == "https://api.x.ai/v1/chat/completions"
        assert "tools" not in calls[0][1]
    assert calls[1][0] == "https://api.x.ai/v1/chat/completions" and "tools" not in calls[1][1]


def test_model_config_from_dict_rejects_coercion_and_unknown_keys() -> None:
    import math

    import pytest

    base = {"provider": "deepseek", "model": "m"}
    for bad in (
        {**base, "thinking_enabled": "false"},
        {**base, "temperature": True},
        {**base, "temperature": math.nan},
        {**base, "top_p": math.inf},
        {**base, "context_limit_token": 100},
        {**base, "temperature": 10**400},
        {**base, "extra_headers": {"X": 1}},
        {**base, "base_url": 123},
        {**base, "mode": "bogus"},
        {**base, "max_tokens": 10**400},
        {**base, "extra_headers": {"Authorization": "Bearer x"}},
        {**base, "extra_headers": {"content-type": "text/plain"}},
    ):
        with pytest.raises(ValueError):
            model_config_from_dict(bad)


def test_model_config_from_dict_rejects_non_object() -> None:
    with pytest.raises(ValueError):
        model_config_from_dict(["provider", "model"])  # type: ignore[arg-type]


def test_extra_headers_immutable_and_no_crlf() -> None:
    import pytest

    from llm.types import ModelConfig

    cfg = ModelConfig(provider="deepseek", model="m", extra_headers={"X-A": "1"})
    with pytest.raises(TypeError):
        cfg.extra_headers["Authorization"] = "evil"  # type: ignore[index]
    with pytest.raises(ValueError):
        ModelConfig(provider="deepseek", model="m", extra_headers={"X-A": "v\r\nInjected: x"})


def test_save_model_configs_mode_0600(tmp_path) -> None:
    import stat

    from config.model_store import save_model_configs
    from llm.types import ModelConfig

    path = tmp_path / "model_config.json"
    save_model_configs(ModelConfig(provider="deepseek", model="m", api_key="SECRET"), path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_model_config_padded_identity_and_sampling_range() -> None:
    import pytest

    from llm.types import ModelConfig

    with pytest.raises(ValueError):
        ModelConfig(provider=" deepseek ", model="m")
    with pytest.raises(ValueError):
        ModelConfig(provider="deepseek", model="m", top_p=5)


@pytest.mark.parametrize(
    "text",
    [
        # Duplicate budget: last-wins would silently widen the K-13 budget.
        '{"main": {"provider": "deepseek", "model": "m",'
        ' "input_budget_chars": 1000, "input_budget_chars": 999999,'
        ' "context_limit_source": "route_configuration"}}',
        # Duplicate route: last-wins would silently replace the whole route.
        '{"main": {"provider": "a", "model": "m1"}, "main": {"provider": "b", "model": "m2"}}',
        # Duplicate nested header.
        '{"main": {"provider": "a", "model": "m",'
        ' "extra_headers": {"X-Test": "1", "X-Test": "2"}}}',
    ],
)
def test_load_model_configs_rejects_duplicate_keys(tmp_path: Path, text: str) -> None:
    path = tmp_path / "model.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate model config key"):
        load_model_configs(path)


@pytest.mark.parametrize(
    "text",
    ["[]", '["main"]', '"main"', "123", "null", "true"],
)
def test_load_model_configs_rejects_non_object_top_level(tmp_path: Path, text: str) -> None:
    path = tmp_path / "model.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="must contain an object"):
        load_model_configs(path)


@pytest.mark.parametrize(
    "text",
    [
        # Typo route key: silently None would drop the configured route
        # to observe-only with no signal.
        '{"mian": {"provider": "a", "model": "m"}}',
        '{"main": {"provider": "a", "model": "m"}, "extra": {}}',
        '{"legacy": {"provider": "local", "model": "x"}}',
    ],
)
def test_load_model_configs_rejects_unknown_top_level_keys(tmp_path: Path, text: str) -> None:
    path = tmp_path / "model.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="unknown model config file keys"):
        load_model_configs(path)


def test_load_model_configs_tolerates_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_bytes(
        b"\xef\xbb\xbf" + json.dumps({"main": {"provider": "a", "model": "m"}}).encode()
    )
    loaded = load_model_configs(path)
    assert loaded is not None
    assert (loaded.provider, loaded.model) == ("a", "m")


def test_load_model_configs_rejects_double_bom(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_bytes(
        b"\xef\xbb\xbf\xef\xbb\xbf" + json.dumps({"main": {"provider": "a", "model": "m"}}).encode()
    )
    with pytest.raises(ValueError):
        load_model_configs(path)


def test_load_model_configs_logs_present_but_corrupt_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "model.json"
    path.write_text('{"main": {"provider": "a", "api_key": "s3cr3t-value",}', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="SlavikAI.ModelConfig"):
        with pytest.raises(ValueError):
            load_model_configs(path)
    assert "present but unusable" in caplog.text
    assert "JSONDecodeError" in caplog.text
    assert "s3cr3t-value" not in caplog.text


def test_load_model_configs_log_does_not_name_unknown_keys(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps({"s3cr3t-key-name": {"provider": "a", "model": "m"}}), encoding="utf-8"
    )
    with caplog.at_level(logging.WARNING, logger="SlavikAI.ModelConfig"):
        with pytest.raises(ValueError, match="unknown model config file keys"):
            load_model_configs(path)
    assert "present but unusable" in caplog.text
    assert "s3cr3t-key-name" not in caplog.text


def test_load_model_configs_missing_and_empty_stay_silent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    empty = tmp_path / "model.json"
    empty.write_text("{}", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="SlavikAI.ModelConfig"):
        assert load_model_configs(tmp_path / "missing.json") is None
        assert load_model_configs(empty) is None
    assert caplog.records == []
