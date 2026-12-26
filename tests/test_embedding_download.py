from __future__ import annotations

import asyncio

from server.embedding_download import (
    EmbeddingDownloadManager,
    EmbeddingSetupError,
    _install_package,
    _verify_model,
)


def test_embedding_status_reports_missing_package() -> None:
    async def run() -> None:
        manager = EmbeddingDownloadManager(package_available=lambda: False)
        snapshot = await manager.status("all-MiniLM-L6-v2")
        assert snapshot.state == "package_missing"
        assert snapshot.error is not None

    asyncio.run(run())


def test_embedding_download_reaches_ready_state() -> None:
    downloaded: list[str] = []

    async def run() -> None:
        manager = EmbeddingDownloadManager(
            package_available=lambda: True,
            package_importable=lambda: True,
            model_cached=lambda model: False,
            download_model=downloaded.append,
        )
        snapshot, started = await manager.start("all-MiniLM-L6-v2")
        assert started is True
        assert snapshot.state == "downloading"
        for _ in range(100):
            snapshot = await manager.status("all-MiniLM-L6-v2")
            if snapshot.state == "ready":
                break
            await asyncio.sleep(0.01)
        assert snapshot.state == "ready"
        assert downloaded == ["all-MiniLM-L6-v2"]

    asyncio.run(run())


def test_cached_embedding_model_is_ready_without_download() -> None:
    async def run() -> None:
        manager = EmbeddingDownloadManager(
            package_available=lambda: True,
            package_importable=lambda: True,
            model_cached=lambda model: model == "cached-model",
            load_cached_model=lambda model: None,
            download_model=lambda model: (_ for _ in ()).throw(AssertionError(model)),
        )
        snapshot, started = await manager.start("cached-model")
        assert started is False
        assert snapshot.state == "ready"

    asyncio.run(run())


def test_cached_model_activation_failure_does_not_report_ready() -> None:
    async def run() -> None:
        def fail(_model):
            raise RuntimeError("cached model cannot load")

        manager = EmbeddingDownloadManager(
            package_available=lambda: True,
            package_importable=lambda: True,
            model_cached=lambda _: True,
            load_cached_model=fail,
        )
        snapshot, started = await manager.start("cached-model")
        assert not started
        assert snapshot.state == "error"
        assert (await manager.status("cached-model")).state == "error"

    asyncio.run(run())


def test_missing_package_installs_then_downloads_and_reaches_ready() -> None:
    events: list[str] = []
    available = {"value": False}

    def install() -> None:
        events.append("install")
        available["value"] = True

    async def run() -> None:
        manager = EmbeddingDownloadManager(
            package_available=lambda: available["value"],
            model_cached=lambda model: False,
            install_package=install,
            download_model=lambda model: events.append(f"download:{model}"),
        )
        snapshot, started = await manager.start("all-MiniLM-L6-v2")
        assert started is True
        assert snapshot.state == "downloading"
        assert snapshot.phase == "installing_package"
        for _ in range(100):
            snapshot = await manager.status("all-MiniLM-L6-v2")
            if snapshot.state == "ready":
                break
            await asyncio.sleep(0.01)
        assert snapshot.state == "ready"
        assert snapshot.phase == "ready"
        assert events == ["install", "download:all-MiniLM-L6-v2"]

    asyncio.run(run())


def test_package_install_failure_is_typed_error_not_ready() -> None:
    def install() -> None:
        raise EmbeddingSetupError(
            "embeddings_package_install_failed", "pip install failed (1): boom"
        )

    async def run() -> None:
        manager = EmbeddingDownloadManager(
            package_available=lambda: False,
            model_cached=lambda model: False,
            install_package=install,
            download_model=lambda model: (_ for _ in ()).throw(AssertionError(model)),
        )
        snapshot, started = await manager.start("all-MiniLM-L6-v2")
        assert started is True
        for _ in range(100):
            snapshot = await manager.status("all-MiniLM-L6-v2")
            if snapshot.state == "error":
                break
            await asyncio.sleep(0.01)
        assert snapshot.state == "error"
        assert snapshot.error_code == "embeddings_package_install_failed"

    asyncio.run(run())


def test_broken_package_reinstalls_instead_of_download_only() -> None:
    events: list[str] = []

    async def run() -> None:
        manager = EmbeddingDownloadManager(
            package_available=lambda: True,
            package_importable=lambda: False,
            model_cached=lambda model: True,
            install_package=lambda: events.append("install"),
            load_cached_model=lambda model: events.append(f"load:{model}"),
        )
        snapshot, started = await manager.start("all-MiniLM-L6-v2")
        assert started is True
        assert snapshot.phase == "installing_package"
        for _ in range(100):
            snapshot = await manager.status("all-MiniLM-L6-v2")
            if snapshot.state == "ready":
                break
            await asyncio.sleep(0.01)
        assert snapshot.state == "ready"
        assert events == ["install", "load:all-MiniLM-L6-v2"]

    asyncio.run(run())


def test_install_package_uses_isolated_pinned_argv_and_minimal_env(monkeypatch) -> None:
    import server.embedding_download as module

    captured: dict[str, object] = {}

    class Completed:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured["env"] = kwargs["env"]
        return Completed()

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "_package_available", lambda: True)
    monkeypatch.setattr(module, "_package_importable", lambda: True)
    monkeypatch.setenv("PIP_INDEX_URL", "https://evil.example/simple")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    _install_package()
    argv = captured["argv"]
    assert "--isolated" in argv
    assert "--only-binary=:all:" in argv
    assert "--force-reinstall" in argv
    assert "https://pypi.org/simple" in argv
    assert any(str(part).endswith("requirements-embeddings.txt") for part in argv)
    env = captured["env"]
    assert "PIP_INDEX_URL" not in env
    assert "OPENAI_API_KEY" not in env


def test_verify_model_rejects_encode_failure_and_non_finite() -> None:
    import pytest

    class Broken:
        def encode(self, texts):
            raise RuntimeError("boom")

    class NonFinite:
        def encode(self, texts):
            return [[float("nan")]]

    for model in (Broken(), NonFinite()):
        with pytest.raises(EmbeddingSetupError) as caught:
            _verify_model(model)
        assert caught.value.code == "embeddings_model_verify_failed"
