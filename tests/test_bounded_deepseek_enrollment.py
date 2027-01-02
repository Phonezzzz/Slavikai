"""Synthetic verification only, never a real credential or provider."""

import asyncio
import json
from pathlib import Path

import pytest

from config.api_keys import capture_saved_deepseek_key, save_api_keys
from llm.bounded_deepseek_enrollment import (
    CatalogProof,
    MetadataReply,
    verify_bounded_metadata,
)
from llm.diagnostic_deepseek_auto import DiagnosticRefused


def test_fresh_metadata_requires_same_saved_revision_and_exact_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path, legacy = tmp_path / "keys.json", tmp_path / "legacy.json"
    save_api_keys({"deepseek": "fixture-bearer"}, path=path)
    binding = capture_saved_deepseek_key(path=path, legacy_path=legacy)
    calls = []

    async def transport(endpoint, *, api_key, current):
        assert api_key == "fixture-bearer" and await current()
        calls.append(endpoint)
        if endpoint == "models":
            return MetadataReply(200, b'{"data":[{"id":"deepseek-flash"}]}')
        return MetadataReply(
            200,
            json.dumps(
                {
                    "is_available": True,
                    "balance_infos": [
                        {
                            "currency": "USD",
                            "total_balance": "2.48",
                            "granted_balance": "0.00",
                            "topped_up_balance": "2.48",
                        }
                    ],
                }
            ).encode(),
        )

    proof = asyncio.run(
        verify_bounded_metadata(
            binding,
            catalog_parser=lambda _: CatalogProof("deepseek-flash", 1048576, 393216, "unknown"),
            current=lambda: True,
            transport=transport,
        )
    )
    assert calls == ["models", "balance"]
    assert proof.credential_revision == binding.revision and proof.current()
    save_api_keys({"deepseek": "fixture-other"}, path=path)
    assert not proof.current()
    assert "fixture-bearer" not in repr(proof)


@pytest.mark.parametrize(
    "bad",
    [
        "context",
        "catalog_status",
        "balance_status",
        "insufficient",
        "changed",
        "unknown",
        "unsupported",
    ],
)
def test_metadata_refuses_without_retry_or_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path, legacy = tmp_path / "keys.json", tmp_path / "legacy.json"
    save_api_keys({"deepseek": "fixture-bearer"}, path=path)
    binding = capture_saved_deepseek_key(path=path, legacy_path=legacy)
    calls = []

    async def transport(endpoint, *, api_key, current):
        calls.append(endpoint)
        if bad == "changed":
            save_api_keys({"deepseek": "fixture-other"}, path=path)
        if bad == "unknown":
            raise TimeoutError("synthetic unavailable")
        if endpoint == "models":
            return MetadataReply(503 if bad == "catalog_status" else 200, b"{}")
        return MetadataReply(
            503 if bad == "balance_status" else 200,
            json.dumps(
                {
                    "is_available": True,
                    "balance_infos": [
                        {
                            "currency": "USD",
                            "total_balance": "0.01" if bad == "insufficient" else "2.48",
                            "granted_balance": "0.00",
                            "topped_up_balance": "0.01" if bad == "insufficient" else "2.48",
                        }
                    ],
                }
            ).encode(),
        )

    def parser(_):
        return CatalogProof(
            "deepseek-flash",
            1048576 if bad != "context" else 65536,
            393216,
            "unsupported" if bad == "unsupported" else "unknown",
        )

    with pytest.raises(DiagnosticRefused):
        asyncio.run(
            verify_bounded_metadata(
                binding, catalog_parser=parser, current=lambda: True, transport=transport
            )
        )
    assert calls in (["models"], ["models", "balance"])
