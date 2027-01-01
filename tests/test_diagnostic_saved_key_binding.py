"""Synthetic saved-credential identity; no real keys or transport."""

import os
from pathlib import Path

import pytest

from config.api_keys import ApiKeyStoreError, capture_saved_deepseek_key, save_api_keys


def test_bound_saved_key_rotation_and_aba_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "keys.json"
    legacy = tmp_path / "legacy.json"
    save_api_keys({"deepseek": "fixture-bearer"}, path=path)
    proof = capture_saved_deepseek_key(path=path, legacy_path=legacy)
    assert proof.current()
    assert proof.bearer() == "fixture-bearer"
    assert "fixture-bearer" not in repr(proof)
    save_api_keys({"deepseek": "other-fixture"}, path=path)
    assert not proof.current()
    assert proof.bearer() is None
    save_api_keys({"deepseek": "fixture-bearer"}, path=path)
    assert not proof.current()
    next_proof = capture_saved_deepseek_key(path=path, legacy_path=legacy)
    assert next_proof.current() and next_proof.revision != proof.revision


def test_saved_key_refuses_ambiguous_environment_legacy_or_permission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "keys.json"
    legacy = tmp_path / "legacy.json"
    save_api_keys({"deepseek": "fixture-bearer"}, path=path)
    proof = capture_saved_deepseek_key(path=path, legacy_path=legacy)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-ambient")
    with pytest.raises(ApiKeyStoreError):
        capture_saved_deepseek_key(path=path, legacy_path=legacy)
    assert not proof.current()
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    legacy.write_text("{}")
    with pytest.raises(ApiKeyStoreError):
        capture_saved_deepseek_key(path=path, legacy_path=legacy)
    legacy.unlink()
    os.chmod(path, 0o644)
    with pytest.raises(ApiKeyStoreError):
        capture_saved_deepseek_key(path=path, legacy_path=legacy)
    assert not proof.current()
    os.chmod(path, 0o600)
    link = tmp_path / "linked.json"
    link.symlink_to(path)
    with pytest.raises(ApiKeyStoreError):
        capture_saved_deepseek_key(path=link, legacy_path=legacy)
