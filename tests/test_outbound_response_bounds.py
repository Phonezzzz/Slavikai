"""Bounded outbound response bodies (slice 76).

Provider catalog / validate / STT / JWKS answers are remote input:
an unbounded body must be refused under an explicit ceiling instead
of being buffered and parsed whole.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import pytest

from server.http.common import ui_settings
from server.http.common.outbound_response import (
    OutboundResponseTooLarge,
    read_bounded_json,
)
from server.http.common.request_identity import (
    CloudflareAccessJWTVerifier,
    CloudflareAccessTokenError,
)
from server.http.handlers.settings import _openai_error_message


class StreamingResponse:
    def __init__(self, body: bytes, status_code: int = 200) -> None:
        self._body = body
        self.status_code = status_code
        self.closed = False
        self.chunks_yielded = 0

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import requests

            response = requests.Response()
            response.status_code = self.status_code
            raise requests.HTTPError(response=response)

    def iter_content(self, chunk_size: int = 65536):
        for start in range(0, len(self._body), chunk_size):
            self.chunks_yielded += 1
            yield self._body[start : start + chunk_size]

    def close(self) -> None:
        self.closed = True


def test_read_bounded_json_parses_and_closes() -> None:
    response = StreamingResponse(b'{"ok": true}')
    assert read_bounded_json(response, max_bytes=1024) == {"ok": True}
    assert response.closed


def test_read_bounded_json_refuses_oversize_without_reading_all() -> None:
    body = b"x" * (1024 * 1024)
    response = StreamingResponse(body)
    with pytest.raises(OutboundResponseTooLarge):
        read_bounded_json(response, max_bytes=4096)
    assert response.closed
    # Stopped at the ceiling, not after buffering the whole body.
    assert response.chunks_yielded * 65536 < len(body)


def test_read_bounded_json_malformed_is_value_error() -> None:
    with pytest.raises(ValueError):
        read_bounded_json(StreamingResponse(b"not-json"), max_bytes=1024)


def test_catalog_over_model_cap_refused_in_both_modes() -> None:
    payload = {
        "data": [{"id": f"model-{i}"} for i in range(ui_settings.MODELS_CATALOG_MAX_MODELS + 1)]
    }
    with pytest.raises(ValueError):
        ui_settings._parse_models_payload(payload)
    with pytest.raises(ValueError):
        ui_settings._parse_models_payload(payload, discovery_only=True)


def test_catalog_at_cap_and_dedup_order_preserved() -> None:
    payload = {"data": [{"id": "b"}, {"id": "a"}, {"id": "b"}, {"id": " a "}]}
    assert ui_settings._parse_models_payload(payload) == ["b", "a"]


def test_catalog_huge_model_id_skipped_legacy_refused_discovery() -> None:
    huge = "x" * (ui_settings.MODEL_ID_MAX_CHARS + 1)
    payload = {"data": [{"id": huge}, {"id": "valid"}]}
    assert ui_settings._parse_models_payload(payload) == ["valid"]
    with pytest.raises(ValueError):
        ui_settings._parse_models_payload(payload, discovery_only=True)


def test_probe_oversize_catalog_is_models_unavailable(monkeypatch) -> None:
    body = json.dumps(
        {"data": [{"id": "m", "pad": "x" * (ui_settings.MODELS_CATALOG_MAX_BYTES + 1)}]}
    ).encode()
    response = StreamingResponse(body)
    seen: dict[str, object] = {}

    def fake_get(url, **kwargs):
        seen.update(kwargs)
        return response

    monkeypatch.setattr(ui_settings.requests, "get", fake_get)
    models, status, _ = ui_settings._probe_openai_models("https://example.test/v1", "k")
    assert models == []
    assert status == "models_unavailable"
    assert seen["stream"] is True
    assert response.closed


def test_probe_auth_refusal_closes_response(monkeypatch) -> None:
    response = StreamingResponse(b"{}", status_code=401)
    monkeypatch.setattr(ui_settings.requests, "get", lambda url, **kw: response)
    models, status, _ = ui_settings._probe_openai_models("https://example.test/v1", "k")
    assert (models, status) == ([], "invalid_api_key")
    assert response.closed


def test_validate_streams_and_never_reads_body(monkeypatch) -> None:
    response = StreamingResponse(b"x" * (10 * 1024 * 1024))
    seen: dict[str, object] = {}

    def fake_get(url, **kwargs):
        seen.update(kwargs)
        return response

    monkeypatch.setattr(ui_settings.requests, "get", fake_get)
    assert ui_settings._validate_provider_api_key("openai", "valid-key") is None
    assert seen["stream"] is True
    assert response.chunks_yielded == 0
    assert response.closed


def _verifier(keys: list[dict[str, object]]) -> CloudflareAccessJWTVerifier:
    async def fetch() -> object:
        return {"keys": keys}

    return CloudflareAccessJWTVerifier(
        issuer="https://example.cloudflareaccess.com",
        audience="aud",
        jwks_fetcher=fetch,
    )


def test_jwks_legitimate_key_is_cached() -> None:
    verifier = _verifier([{"kid": "k1", "kty": "RSA", "n": "AQAB", "e": "AQAB"}])
    key = asyncio.run(verifier._key_for_kid("k1"))
    assert key["kid"] == "k1"


def test_jwks_too_many_keys_refused_not_cached() -> None:
    verifier = _verifier(
        [{"kid": f"k{i}", "kty": "RSA", "n": "AQAB", "e": "AQAB"} for i in range(5000)]
    )
    with pytest.raises(CloudflareAccessTokenError):
        asyncio.run(verifier._key_for_kid("k0"))
    assert verifier._cached_keys == {}


def test_jwks_duplicate_kid_refused() -> None:
    verifier = _verifier(
        [
            {"kid": "k1", "kty": "RSA", "n": "AQAB", "e": "AQAB"},
            {"kid": "k1", "kty": "RSA", "n": "AQAC", "e": "AQAB"},
        ]
    )
    with pytest.raises(CloudflareAccessTokenError):
        asyncio.run(verifier._key_for_kid("k1"))


def test_jwks_huge_kid_and_modulus_refused() -> None:
    verifier = _verifier([{"kid": "k" * 1000, "kty": "RSA", "n": "AQAB", "e": "AQAB"}])
    with pytest.raises(CloudflareAccessTokenError):
        asyncio.run(verifier._key_for_kid("k" * 1000))

    from server.http.common.request_identity import _rsa_public_key

    with pytest.raises(CloudflareAccessTokenError):
        _rsa_public_key({"kty": "RSA", "n": "A" * 100000, "e": "AQAB"})
    with pytest.raises(CloudflareAccessTokenError):
        _rsa_public_key({"kty": "RSA", "n": "AQAB", "e": "A" * 10000})


def test_stt_error_message_bounded_and_truncated() -> None:
    oversize = StreamingResponse(json.dumps({"error": {"message": "x" * 200000}}).encode())
    assert _openai_error_message(oversize) is None
    assert oversize.closed

    long_message = StreamingResponse(json.dumps({"error": {"message": "y" * 5000}}).encode())
    message = _openai_error_message(long_message)
    assert message is not None
    assert len(message) == 500


def test_no_unbounded_outbound_json_reads_remain() -> None:
    """Guard: outbound sites must not go back to ``response.json()``."""
    root = Path(__file__).resolve().parents[1]
    checked = [
        root / "server/http/common/ui_settings.py",
        root / "server/http/handlers/settings.py",
        root / "server/http/common/request_identity.py",
    ]
    for path in checked:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        offenders = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "json"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "response"
        ]
        assert offenders == [], f"{path}: unbounded response.json() at {offenders}"


class DroppingResponse(StreamingResponse):
    """Headers arrived, connection drops mid-body."""

    def iter_content(self, chunk_size: int = 65536):
        import requests

        yield b'{"data": ['
        raise requests.ConnectionError("connection dropped mid-body")


def test_probe_mid_body_drop_is_provider_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(ui_settings.requests, "get", lambda url, **kw: DroppingResponse(b""))
    models, status, _ = ui_settings._probe_openai_models("https://example.test/v1", "k")
    assert models == []
    assert status == "provider_unavailable"


def test_fetch_mid_body_drop_is_catalog_error_not_exception(monkeypatch) -> None:
    from server.http.common.key_delegation import KeyAccessContext

    monkeypatch.setattr(
        ui_settings,
        "_provider_auth_headers",
        lambda provider, *, access, api_keys_path: ({"Authorization": "Bearer x"}, None),
    )
    monkeypatch.setattr(ui_settings.requests, "get", lambda url, **kw: DroppingResponse(b""))
    access = KeyAccessContext(principal_id="owner", owner_principal_id="owner")
    models, error = ui_settings._fetch_provider_models("openrouter", access=access)
    assert models == []
    assert error is not None and "openrouter" in error


def test_fetch_mid_body_drop_keeps_local_fallback(monkeypatch) -> None:
    from server.http.common.key_delegation import KeyAccessContext

    monkeypatch.setenv("LOCAL_LLM_DEFAULT_MODEL", "local-fallback-model")
    monkeypatch.setattr(
        ui_settings,
        "_provider_auth_headers",
        lambda provider, *, access, api_keys_path: ({}, None),
    )
    monkeypatch.setattr(ui_settings.requests, "get", lambda url, **kw: DroppingResponse(b""))
    access = KeyAccessContext(principal_id="owner", owner_principal_id="owner")
    models, error = ui_settings._fetch_provider_models("local", access=access)
    assert models == ["local-fallback-model"]
    assert error is None


def test_jwks_fetcher_transport_error_is_typed_auth_failure() -> None:
    async def fetch() -> object:
        raise ConnectionError("connection dropped mid-body")

    verifier = CloudflareAccessJWTVerifier(
        issuer="https://example.cloudflareaccess.com",
        audience="aud",
        jwks_fetcher=fetch,
    )
    with pytest.raises(CloudflareAccessTokenError):
        asyncio.run(verifier._key_for_kid("k1"))
