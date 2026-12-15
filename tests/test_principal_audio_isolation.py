"""TTS/STT audio storage is per-principal, not a shared sandbox/audio.

The scoped Agent binds its audio tools to
``<fallback_sandbox_root>/audio``: the owner keeps ``sandbox/audio``,
a member gets ``sandbox-principals/<hash>/audio`` outside the owner's
``sandbox/`` tool area. A basename therefore only ever resolves in
the caller's own root; a file that exists only in another
principal's root is indistinguishable from a missing file, and a
planted symlink (root or file) fails closed instead of redirecting
the read/write across principals.
"""

from __future__ import annotations

from pathlib import Path

from config.stt_config import SttConfig
from config.tts_config import TtsConfig
from server.principal_storage import principal_workspace_root
from shared.models import ToolRequest
from tools.audio_storage import (
    AudioNotFoundError,
    AudioStorageError,
    open_audio_for_read,
    read_audio_bytes,
    write_audio,
)
from tools.filesystem_tool import FilesystemTool
from tools.http_client import HttpResult
from tools.stt_tool import SttTool
from tools.tts_tool import TtsTool

OWNER = "email:owner@example.com"
MEMBER = "email:member@example.com"
OTHER = "email:other@example.com"


class _Http:
    """Provider stub: TTS returns fixed bytes, STT echoes upload size."""

    def __init__(self, payload: bytes = b"audio") -> None:
        self.payload = payload
        self.calls: list[str] = []
        self.uploads: list[tuple[str, bytes]] = []

    def post_bytes(self, url, **kwargs):  # noqa: ANN001, ANN202
        del url, kwargs
        self.calls.append("tts")
        return HttpResult(
            ok=True, data=self.payload, status_code=200, error=None, headers={}, meta={}
        )

    def _request(self, method, url, expect_json, as_bytes, **kwargs):  # noqa: ANN001, ANN202
        del method, url, expect_json, as_bytes
        self.calls.append("stt")
        name, handle = kwargs["files"]["file"]
        self.uploads.append((name, handle.read()))
        return HttpResult(
            ok=True,
            data={"text": "ok", "confidence": 0.9},
            status_code=200,
            error=None,
            headers={},
            meta={},
        )


def _roots(tmp_path: Path) -> dict[str, Path]:
    """Audio roots exactly as the scoped factory + Agent derive them."""
    legacy = tmp_path / "sandbox" / "project"
    roots = {}
    for principal in (OWNER, MEMBER, OTHER):
        workspace = principal_workspace_root(
            principal_id=principal,
            owner_principal_id=OWNER,
            legacy_workspace_root=legacy,
        )
        roots[principal] = workspace.parent / "audio"
    return roots


def _tts(root: Path, payload: bytes) -> TtsTool:
    return TtsTool(
        _Http(payload),  # type: ignore[arg-type]
        TtsConfig(format="mp3", api_key="key"),
        audio_root_getter=lambda: root,
    )


def _stt(root: Path, http: _Http | None = None) -> SttTool:
    return SttTool(
        http or _Http(),  # type: ignore[arg-type]
        SttConfig(api_key="key"),
        audio_root_getter=lambda: root,
    )


def test_member_audio_root_outside_owner_tool_area(tmp_path) -> None:
    roots = _roots(tmp_path)
    assert roots[OWNER] == tmp_path / "sandbox" / "audio"
    assert roots[MEMBER].parent.parent == tmp_path / "sandbox-principals"
    assert not roots[MEMBER].is_relative_to(tmp_path / "sandbox")
    assert not roots[OTHER].is_relative_to(roots[MEMBER].parent)
    assert not roots[MEMBER].is_relative_to(roots[OTHER].parent)


def test_tts_writes_only_into_callers_audio_root(tmp_path) -> None:
    roots = _roots(tmp_path)
    owner_result = _tts(roots[OWNER], b"owner-audio").handle(
        ToolRequest(name="tts", args={"text": "hello"})
    )
    member_result = _tts(roots[MEMBER], b"member-audio").handle(
        ToolRequest(name="tts", args={"text": "hello"})
    )

    assert owner_result.ok, owner_result.error
    assert member_result.ok, member_result.error
    owner_path = Path(owner_result.data["file_path"])
    member_path = Path(member_result.data["file_path"])
    assert owner_path.parent == roots[OWNER]
    assert member_path.parent == roots[MEMBER]
    assert owner_path.read_bytes() == b"owner-audio"
    assert member_path.read_bytes() == b"member-audio"
    # Same text, same second: neither synthesis overwrote the other,
    # and nothing landed in a shared area.
    assert [p.name for p in roots[OWNER].iterdir()] == [owner_path.name]
    assert [p.name for p in roots[MEMBER].iterdir()] == [member_path.name]


def test_stt_same_basename_reads_own_content(tmp_path) -> None:
    roots = _roots(tmp_path)
    for principal, content in ((OWNER, b"owner-wav"), (MEMBER, b"member-wav")):
        roots[principal].mkdir(parents=True)
        (roots[principal] / "note.wav").write_bytes(content)

    for principal, content in ((OWNER, b"owner-wav"), (MEMBER, b"member-wav")):
        http = _Http()
        result = _stt(roots[principal], http).handle(
            ToolRequest(name="stt", args={"file_path": "note.wav"})
        )
        assert result.ok, result.error
        assert http.uploads == [("note.wav", content)]


def test_stt_foreign_file_indistinguishable_from_missing(tmp_path) -> None:
    roots = _roots(tmp_path)
    roots[OWNER].mkdir(parents=True)
    (roots[OWNER] / "owner-secret.wav").write_bytes(b"owner secret")
    roots[OTHER].mkdir(parents=True)
    (roots[OTHER] / "other-secret.wav").write_bytes(b"other secret")

    http = _Http()
    member_stt = _stt(roots[MEMBER], http)
    missing = member_stt.handle(ToolRequest(name="stt", args={"file_path": "nope.wav"}))
    assert not missing.ok

    for probe in (
        "owner-secret.wav",
        "other-secret.wav",
        str(roots[OWNER] / "owner-secret.wav"),
        "../../../sandbox/audio/owner-secret.wav",
        f"../../{roots[OTHER].parent.name}/audio/other-secret.wav",
    ):
        result = member_stt.handle(ToolRequest(name="stt", args={"file_path": probe}))
        assert not result.ok
        assert result.error == missing.error == "Файл не найден."
    assert http.calls == []

    # The owner probing a member-only basename gets the same answer.
    roots[MEMBER].mkdir(parents=True, exist_ok=True)
    (roots[MEMBER] / "member-secret.wav").write_bytes(b"member secret")
    owner_http = _Http()
    result = _stt(roots[OWNER], owner_http).handle(
        ToolRequest(name="stt", args={"file_path": "member-secret.wav"})
    )
    assert not result.ok
    assert result.error == missing.error
    assert owner_http.calls == []


def test_stt_symlink_file_and_root_fail_closed(tmp_path) -> None:
    roots = _roots(tmp_path)
    roots[OWNER].mkdir(parents=True)
    (roots[OWNER] / "owner-secret.wav").write_bytes(b"owner secret")
    roots[MEMBER].mkdir(parents=True)
    (roots[MEMBER] / "link.wav").symlink_to(roots[OWNER] / "owner-secret.wav")

    http = _Http()
    result = _stt(roots[MEMBER], http).handle(
        ToolRequest(name="stt", args={"file_path": "link.wav"})
    )
    assert not result.ok
    assert result.error == "Файл не найден."
    assert http.calls == []

    # A symlinked audio root must not redirect into the owner's tree.
    linked_root = tmp_path / "linked-audio"
    linked_root.symlink_to(roots[OWNER], target_is_directory=True)
    result = _stt(linked_root, http).handle(
        ToolRequest(name="stt", args={"file_path": "owner-secret.wav"})
    )
    assert not result.ok
    assert result.error == "Файл не найден."
    assert http.calls == []


def test_tts_symlinked_root_and_planted_name_fail_closed(tmp_path) -> None:
    roots = _roots(tmp_path)
    roots[OWNER].mkdir(parents=True)
    linked_root = tmp_path / "linked-audio"
    linked_root.symlink_to(roots[OWNER], target_is_directory=True)

    result = _tts(linked_root, b"member-audio").handle(
        ToolRequest(name="tts", args={"text": "hello"})
    )
    assert not result.ok
    assert list(roots[OWNER].iterdir()) == []

    # A pre-planted symlink at the target name is not followed and
    # its target is not overwritten; the write lands in a fresh file.
    roots[MEMBER].mkdir(parents=True)
    foreign = roots[OWNER] / "foreign.mp3"
    foreign.write_bytes(b"foreign")
    (roots[MEMBER] / "tts_planted.mp3").symlink_to(foreign)
    written = write_audio(roots[MEMBER], "tts_planted.mp3", b"member-audio")
    assert written.parent == roots[MEMBER]
    assert written.name != "tts_planted.mp3"
    assert not written.is_symlink()
    assert written.read_bytes() == b"member-audio"
    assert foreign.read_bytes() == b"foreign"


def test_fs_tool_cannot_list_read_or_write_foreign_audio(tmp_path) -> None:
    roots = _roots(tmp_path)
    for principal in (OWNER, MEMBER):
        roots[principal].mkdir(parents=True)
        (roots[principal] / "note.wav").write_bytes(f"{principal} wav".encode())

    # Same binding as the app factory: fs root is the sandbox area
    # (owner sandbox/, member sandbox-principals/<hash>/).
    owner_fs = FilesystemTool(sandbox_root_getter=lambda: roots[OWNER].parent)
    member_fs = FilesystemTool(sandbox_root_getter=lambda: roots[MEMBER].parent)

    def call(tool: FilesystemTool, op: str, path: str, content: str = ""):
        return tool.handle(
            ToolRequest(name="fs", args={"op": op, "path": path, "content": content})
        )

    assert call(member_fs, "list", "audio").data["entries"] == ["note.wav"]
    assert call(owner_fs, "list", "audio").data["entries"] == ["note.wav"]

    member_rel = f"../sandbox-principals/{roots[MEMBER].parent.name}/audio/note.wav"
    assert not call(owner_fs, "read", member_rel).ok
    assert not call(owner_fs, "write", member_rel, "overwrite").ok
    assert not call(owner_fs, "list", f"../sandbox-principals/{roots[MEMBER].parent.name}/audio").ok
    assert not call(member_fs, "read", "../../../sandbox/audio/note.wav").ok
    assert not call(member_fs, "write", "../../../sandbox/audio/note.wav", "overwrite").ok
    assert (roots[OWNER] / "note.wav").read_bytes() == f"{OWNER} wav".encode()
    assert (roots[MEMBER] / "note.wav").read_bytes() == f"{MEMBER} wav".encode()


def test_agent_binds_audio_tools_to_its_principal_root(tmp_path) -> None:
    """The Agent wiring itself: each scoped Agent's tts/stt handlers
    carry that Agent's fallback sandbox area, not the shared root."""
    from core.agent import Agent
    from llm.brain_base import Brain
    from llm.types import LLMResult, ModelConfig
    from shared.models import LLMMessage

    class _Brain(Brain):
        def generate(
            self, messages: list[LLMMessage], config: ModelConfig | None = None
        ) -> LLMResult:
            del messages, config
            return LLMResult(text="ok")

    roots = _roots(tmp_path)
    agents = {}
    for principal in (OWNER, MEMBER):
        store = tmp_path / principal.split("@")[0].replace(":", "-")
        store.mkdir()
        agents[principal] = Agent(
            brain=_Brain(),
            user_id=principal,
            fallback_workspace_root=roots[principal].parent / "project",
            fallback_sandbox_root=roots[principal].parent,
            memory_companion_db_path=str(store / "mc.db"),
            memory_inbox_db_path=str(store / "inbox.db"),
            memory_db_path=str(store / "memory.db"),
            vectors_db_path=str(store / "vectors.db"),
            canonical_atoms_db_path=str(store / "atoms.db"),
        )

    for principal in (OWNER, MEMBER):
        agent = agents[principal]
        for tool_name in ("tts", "stt"):
            descriptor = agent.tool_registry.get_descriptor(tool_name)
            assert descriptor is not None
            tool = descriptor.handler.__self__  # type: ignore[attr-defined]
            assert tool._audio_root_getter() == roots[principal]


def test_tts_readback_root_follows_agent_principal(tmp_path) -> None:
    from server.http.handlers.settings import _agent_audio_root

    roots = _roots(tmp_path)

    class _Scoped:
        fallback_sandbox_root = roots[MEMBER].parent

    class _Static:
        fallback_sandbox_root = None

    assert _agent_audio_root(_Scoped()) == roots[MEMBER]
    # Static/direct owner construction keeps the legacy owner root.
    assert _agent_audio_root(_Static()).name == "audio"
    assert _agent_audio_root(object()).name == "audio"


def test_read_audio_bytes_fd_opener_refuses_symlinks_and_caps_bytes(tmp_path) -> None:
    """The shared readback opener: symlinked root/file are missing,
    and the cap is enforced on bytes actually read (ValueError)."""
    import pytest

    roots = _roots(tmp_path)
    roots[OWNER].mkdir(parents=True)
    (roots[OWNER] / "note.mp3").write_bytes(b"owner-audio")
    linked_root = tmp_path / "linked-audio"
    linked_root.symlink_to(roots[OWNER], target_is_directory=True)

    assert read_audio_bytes(roots[OWNER], "note.mp3", max_bytes=64) == b"owner-audio"
    with pytest.raises(AudioNotFoundError):
        read_audio_bytes(linked_root, "note.mp3", max_bytes=64)
    (roots[OWNER] / "link.mp3").symlink_to(roots[OWNER] / "note.mp3")
    with pytest.raises(AudioNotFoundError):
        read_audio_bytes(roots[OWNER], "link.mp3", max_bytes=64)
    with pytest.raises(ValueError, match="file too large"):
        read_audio_bytes(roots[OWNER], "note.mp3", max_bytes=4)


def test_audio_fd_ownership_no_leak_on_fstat_or_fdopen_failure(tmp_path, monkeypatch) -> None:
    """Gemini finding (#390): an fstat/fdopen failure after os.open
    must close the raw fd exactly once and leave no partial file."""
    import os
    import stat as stat_module
    from types import SimpleNamespace

    import pytest

    roots = _roots(tmp_path)
    roots[OWNER].mkdir(parents=True)
    (roots[OWNER] / "note.mp3").write_bytes(b"owner-audio")

    def fd_count() -> int:
        return len(os.listdir("/proc/self/fd"))

    # write_audio: fstat reports a non-regular file.
    real_fstat = os.fstat
    monkeypatch.setattr(os, "fstat", lambda fd: SimpleNamespace(st_mode=stat_module.S_IFIFO))
    before = fd_count()
    with pytest.raises(AudioStorageError):
        write_audio(roots[OWNER], "tts_new.mp3", b"data")
    assert fd_count() == before
    assert not (roots[OWNER] / "tts_new.mp3").exists()
    monkeypatch.setattr(os, "fstat", real_fstat)

    # open_audio_for_read: fdopen fails after the regular-file check.
    def failing_fdopen(fd, mode):  # noqa: ANN001, ANN202
        del fd, mode
        raise OSError("fdopen failed")

    monkeypatch.setattr(os, "fdopen", failing_fdopen)
    before = fd_count()
    with pytest.raises(OSError, match="fdopen failed"):
        open_audio_for_read(roots[OWNER], "note.mp3")
    assert fd_count() == before

    # write_audio: fdopen fails; fd closed, partial file removed.
    before = fd_count()
    with pytest.raises(OSError, match="fdopen failed"):
        write_audio(roots[OWNER], "tts_new2.mp3", b"data")
    assert fd_count() == before
    assert not (roots[OWNER] / "tts_new2.mp3").exists()


def test_audio_system_errors_propagate_not_masked_as_not_found(tmp_path, monkeypatch) -> None:
    """Gemini finding (#390): EMFILE/EIO from os.open must propagate
    as OSError (dir and file opens), and callers turn it into a
    typed failure instead of "not found" or a crash."""
    import errno
    import os

    import pytest

    roots = _roots(tmp_path)
    roots[OWNER].mkdir(parents=True)
    (roots[OWNER] / "note.wav").write_bytes(b"owner-wav")
    real_open = os.open

    def emfile_open(path, flags, mode=0o777, *, dir_fd=None):  # noqa: ANN001, ANN202
        del path, flags, mode, dir_fd
        raise OSError(errno.EMFILE, "too many open files")

    monkeypatch.setattr(os, "open", emfile_open)
    with pytest.raises(OSError) as excinfo:
        open_audio_for_read(roots[OWNER], "note.wav")
    assert excinfo.value.errno == errno.EMFILE
    assert not isinstance(excinfo.value, AudioNotFoundError)
    monkeypatch.setattr(os, "open", real_open)

    # File-component open failing with EIO (dir open succeeds).
    def eio_file_open(path, flags, mode=0o777, *, dir_fd=None):  # noqa: ANN001, ANN202
        if dir_fd is not None:
            raise OSError(errno.EIO, "input/output error")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", eio_file_open)
    with pytest.raises(OSError) as excinfo:
        open_audio_for_read(roots[OWNER], "note.wav")
    assert excinfo.value.errno == errno.EIO
    monkeypatch.setattr(os, "open", real_open)

    # STT caller: typed failure, distinct from missing, no egress.
    monkeypatch.setattr(os, "open", emfile_open)
    http = _Http()
    result = _stt(roots[OWNER], http).handle(
        ToolRequest(name="stt", args={"file_path": "note.wav"})
    )
    assert not result.ok
    assert result.error == "Не удалось прочитать аудиофайл."
    assert http.calls == []
