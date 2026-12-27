"""Typed postconditions (E05-T01): model, checkers, readers, combine, gate.

Groups (proposal §3):
1  model (frozen, JSON round-trip, revision, STALE)
2  file_exists (real desktop reader)
3  file_content_matches (real desktop reader)
4  process_running (fake + real reader)
5  process_exit (fake bridge records)
6  service_state (fake systemd runner)
7  browser_state (model-level; the E02-T10 regression suite stays in
   test_browser_postconditions.py and must pass unmodified)
8  custom_command (fake canonical executor)
9  combination (typed + canonical + browser channels)
10 gate (DONE only on a confirmed postcondition)
12 anti-fake (verified=True proves nothing; forged before fails)

Group 11 (plan path) lives in test_plan_execute.py next to the
negative test it complements.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from pathlib import Path

import psutil
import pytest

from core.desktop_security import DesktopPathSecurity
from core.mwv.models import VerificationResult, VerificationStatus
from core.mwv.verifier_runtime import CANONICAL_CHECK_COMMAND, VerifierRuntime
from core.postconditions import (
    BrowserStateParams,
    CheckOutcome,
    CustomCommandParams,
    DirExistsParams,
    FileAbsentParams,
    FileContentMatchesParams,
    FileExistsParams,
    FileInfo,
    PathDeniedError,
    Postcondition,
    PostconditionKind,
    ProcessExitParams,
    ProcessRunningParams,
    ServiceStateParams,
    browser_expectation_digest,
    check_name,
    evaluate_postcondition,
    find_contradictory_file_state,
)
from core.run_outcome import (
    VerificationOutcome,
    combine_verification_results,
    map_evaluation_outcome,
    outcome_from_loop_result,
    verification_from_evaluations,
)
from core.tool_loop import AgentToolLoopResult
from shared.models import JSONValue, ToolResult
from tools.postcondition_readers import (
    BridgePostconditionReader,
    DesktopPostconditionReader,
    WorkspaceScopedPostconditionReader,
    make_user_postcondition_reader,
)


def _security(tmp_path: Path) -> DesktopPathSecurity:
    return DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
    )


def _bound(kind: PostconditionKind, params: object) -> Postcondition:
    return Postcondition(kind=kind, params=params, source="test").with_revision()  # type: ignore[arg-type]


def _result(status: VerificationStatus) -> VerificationResult:
    return VerificationResult(
        status=status,
        command=["make", "check"],
        exit_code=0 if status is VerificationStatus.PASSED else 1,
        stdout="",
        stderr="",
        duration_seconds=0.0,
    )


class FakeReader:
    """Recording reader with canned answers (never touches the host)."""

    def __init__(
        self,
        *,
        files: dict[str, FileInfo] | None = None,
        contents: dict[str, bytes | None] | None = None,
        processes: dict[str, dict[str, JSONValue] | None] | None = None,
        os_processes: dict[int, tuple[bool, float | None]] | None = None,
        services: dict[tuple[str, str], dict[str, JSONValue] | None] | None = None,
        canonical: VerificationResult | None = None,
        read_errors: dict[str, Exception] | None = None,
    ) -> None:
        self.calls: list[tuple[str, object]] = []
        self.files = files or {}
        self.contents = contents or {}
        self.processes = processes or {}
        self.os_processes = os_processes or {}
        self.services = services or {}
        self._canonical = canonical
        self.read_errors = read_errors or {}

    def describe_file(self, path: str) -> FileInfo:
        self.calls.append(("describe_file", path))
        return self.files.get(path, FileInfo(exists=False, is_regular_file=False))

    def read_file(self, path: str) -> bytes | None:
        self.calls.append(("read_file", path))
        error = self.read_errors.get(path)
        if error is not None:
            raise error
        return self.contents.get(path)

    def process_status(self, process_id: str) -> dict[str, JSONValue] | None:
        self.calls.append(("process_status", process_id))
        return self.processes.get(process_id)

    def os_process_running(self, pid: int) -> tuple[bool, float | None]:
        self.calls.append(("os_process_running", pid))
        return self.os_processes.get(pid, (False, None))

    def service_status(self, unit: str, scope: str) -> dict[str, JSONValue] | None:
        self.calls.append(("service_status", (unit, scope)))
        return self.services.get((unit, scope))

    def canonical_check(self, criterion_sha256: str | None = None) -> VerificationResult:
        self.calls.append(("canonical_check", criterion_sha256))
        if self._canonical is None:
            return _result(VerificationStatus.ERROR)
        return self._canonical


# ---------------------------------------------------------------------------
# 1. Model.
# ---------------------------------------------------------------------------


def test_postcondition_is_frozen() -> None:
    pc = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/x.txt"))
    with pytest.raises(FrozenInstanceError):
        pc.kind = PostconditionKind.PROCESS_EXIT  # type: ignore[misc]


def test_postcondition_json_round_trip_all_kinds() -> None:
    cases = [
        PostconditionKind.FILE_EXISTS,
        PostconditionKind.FILE_CONTENT_MATCHES,
        PostconditionKind.FILE_ABSENT,
        PostconditionKind.DIR_EXISTS,
        PostconditionKind.PROCESS_RUNNING,
        PostconditionKind.PROCESS_EXIT,
        PostconditionKind.SERVICE_STATE,
        PostconditionKind.BROWSER_STATE,
        PostconditionKind.CUSTOM_COMMAND,
    ]
    params: dict[PostconditionKind, object] = {
        PostconditionKind.FILE_EXISTS: FileExistsParams(path="/tmp/x.txt"),
        PostconditionKind.FILE_CONTENT_MATCHES: FileContentMatchesParams(
            path="/tmp/x.txt", expected="hi"
        ),
        PostconditionKind.FILE_ABSENT: FileAbsentParams(path="/tmp/gone.txt"),
        PostconditionKind.DIR_EXISTS: DirExistsParams(path="/tmp/dir"),
        PostconditionKind.PROCESS_RUNNING: ProcessRunningParams(pid=123, create_time=1000.0),
        PostconditionKind.PROCESS_EXIT: ProcessExitParams(
            process_id="proc-1", expected_exit_code=0
        ),
        PostconditionKind.SERVICE_STATE: ServiceStateParams(
            unit="foo.service", scope="user", expected_active_state="active"
        ),
        PostconditionKind.BROWSER_STATE: BrowserStateParams(
            entity_id="e1", kind="text", after="Done"
        ),
        PostconditionKind.CUSTOM_COMMAND: CustomCommandParams(argv=tuple(CANONICAL_CHECK_COMMAND)),
    }
    for kind in cases:
        pc = Postcondition(
            kind=kind,
            params=params[kind],
            source="test",
            task_id="t1",
            step_id="s1",  # type: ignore[arg-type]
        ).with_revision()
        assert Postcondition.from_json(pc.to_json()) == pc
        # A second, registry-form process_running check round-trips too.
    registry = Postcondition(
        kind=PostconditionKind.PROCESS_RUNNING,
        params=ProcessRunningParams(process_id="proc-9"),
        source="test",
    ).with_revision()
    assert Postcondition.from_json(registry.to_json()) == registry


def test_browser_state_empty_text_round_trips() -> None:
    # Round-1 finding: an empty text is a valid expectation
    # (appearance of text from nothing, or clearing to ""); from_json
    # must not reject it.
    for params in (
        BrowserStateParams(
            entity_id="label", kind="text", after="Saved", before="", has_before=True
        ),
        BrowserStateParams(entity_id="label", kind="text", after=""),
    ):
        pc = Postcondition(
            kind=PostconditionKind.BROWSER_STATE, params=params, source="test"
        ).with_revision()
        assert Postcondition.from_json(pc.to_json()) == pc


def test_process_running_int_create_time_round_trips_without_stale() -> None:
    # Round-2 finding: an int create_time (10) and the float from_json
    # produces (10.0) hash different revisions, so a bound criterion
    # goes STALE right after its own JSON round-trip. Construction
    # normalizes to float, so the revision is stable.
    params = ProcessRunningParams(pid=1234, create_time=10)
    assert isinstance(params.create_time, float)
    assert params.create_time == 10.0
    pc = _bound(PostconditionKind.PROCESS_RUNNING, params)
    restored = Postcondition.from_json(pc.to_json())
    assert restored.revision() == pc.revision()
    reader = FakeReader(os_processes={1234: (True, 10.0)})
    assert evaluate_postcondition(restored, reader, now=1.0).outcome is CheckOutcome.PASSED


def test_revision_is_stable_across_key_order() -> None:
    first = Postcondition.from_json(
        {
            "kind": "file_exists",
            "params": {"path": "/tmp/x.txt"},
            "source": "test",
            "criterion_revision": "ignored-by-revision",
        }
    )
    second = Postcondition.from_json(
        {
            "criterion_revision": "ignored-by-revision",
            "source": "test",
            "params": {"path": "/tmp/x.txt"},
            "kind": "file_exists",
        }
    )
    assert first.revision() == second.revision()
    assert first.revision() != "ignored-by-revision"


def test_postcondition_from_json_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        Postcondition.from_json({"kind": "nope", "params": {}})
    with pytest.raises(ValueError):
        Postcondition.from_json({"kind": "file_exists", "params": {"path": "/x", "extra": 1}})
    with pytest.raises(ValueError):
        Postcondition.from_json({"kind": "file_exists", "params": {}})
    with pytest.raises(ValueError):
        # kind/params mismatch: file_exists with process_exit params.
        Postcondition.from_json(
            {
                "kind": "file_exists",
                "params": {"process_id": "p", "expected_exit_code": 0},
            }
        )
    with pytest.raises(ValueError):
        Postcondition.from_json({"kind": "file_exists"})
    with pytest.raises(ValueError):
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS,
            params=ProcessExitParams(process_id="p", expected_exit_code=0),  # type: ignore[arg-type]
        )


def test_stale_revision_never_reads() -> None:
    reader = FakeReader(files={"/tmp/x.txt": FileInfo(exists=True, is_regular_file=True)})
    pc = Postcondition(
        kind=PostconditionKind.FILE_EXISTS,
        params=FileExistsParams(path="/tmp/x.txt"),
        source="test",
        criterion_revision="forged",
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.STALE
    assert reader.calls == []
    unbound = Postcondition(
        kind=PostconditionKind.FILE_EXISTS,
        params=FileExistsParams(path="/tmp/x.txt"),
        source="test",
    )
    assert evaluate_postcondition(unbound, reader, now=1.0).outcome is CheckOutcome.STALE
    assert reader.calls == []


def test_process_running_bare_pid_is_construction_error() -> None:
    with pytest.raises(ValueError):
        ProcessRunningParams(pid=123)
    with pytest.raises(ValueError):
        ProcessRunningParams(pid=123, process_id="proc-1")
    with pytest.raises(ValueError):
        ProcessRunningParams(pid=123, create_time=1.0, process_id="proc-1")


# ---------------------------------------------------------------------------
# 2. file_exists (real desktop reader).
# ---------------------------------------------------------------------------


def test_file_exists_regular_file_passes(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_text("done", encoding="utf-8")
    reader = DesktopPostconditionReader(_security(tmp_path))
    pc = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(target)))
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.PASSED
    assert evaluation.evidence["reason"] == "ok"


def test_file_exists_directory_and_missing_fail(tmp_path: Path) -> None:
    reader = DesktopPostconditionReader(_security(tmp_path))
    directory = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(tmp_path)))
    assert evaluate_postcondition(directory, reader, now=1.0).outcome is CheckOutcome.FAILED
    missing = _bound(
        PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(tmp_path / "nope.txt"))
    )
    assert evaluate_postcondition(missing, reader, now=1.0).outcome is CheckOutcome.FAILED


def test_file_exists_symlink_inside_root_passes(tmp_path: Path) -> None:
    real = tmp_path / "real.txt"
    real.write_text("x", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    reader = DesktopPostconditionReader(_security(tmp_path))
    pc = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(link)))
    assert evaluate_postcondition(pc, reader, now=1.0).outcome is CheckOutcome.PASSED


def test_file_exists_symlink_escaping_root_is_unknown(tmp_path: Path) -> None:
    escape = tmp_path / "escape"
    escape.symlink_to(Path("/proc/version"))
    reader = DesktopPostconditionReader(_security(tmp_path))
    pc = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(escape)))
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "path_denied"


def test_file_absent_missing_passes(tmp_path: Path) -> None:
    # E05-T02: the new kind — absence is the bar (rename/move source).
    reader = DesktopPostconditionReader(_security(tmp_path))
    pc = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path=str(tmp_path / "gone.txt")))
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.PASSED
    assert evaluation.evidence["reason"] == "ok"


def test_file_absent_present_file_and_directory_fail(tmp_path: Path) -> None:
    # Any present path fails — a directory left behind is as much a
    # failed move as a file.
    target = tmp_path / "still.txt"
    target.write_text("x", encoding="utf-8")
    reader = DesktopPostconditionReader(_security(tmp_path))
    file_pc = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path=str(target)))
    evaluation = evaluate_postcondition(file_pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "present"
    dir_pc = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path=str(tmp_path)))
    assert evaluate_postcondition(dir_pc, reader, now=1.0).outcome is CheckOutcome.FAILED


def test_file_absent_dangling_symlink_fails(tmp_path: Path) -> None:
    # F5 (Codex): describe_file resolved the symlink to its missing
    # target and reported exists=False, so file_absent PASSED for a
    # path whose directory entry still exists — a delete/move could
    # be accepted while the leftover entry blocks a later create
    # without overwrite. Existence now comes from lstat of the entry
    # itself; only the target's containment is resolved (so an
    # escaping symlink stays INCONCLUSIVE, see the test below).
    link = tmp_path / "dangling.txt"
    link.symlink_to(tmp_path / "gone.txt")
    reader = DesktopPostconditionReader(_security(tmp_path))
    absent = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path=str(link)))
    evaluation = evaluate_postcondition(absent, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "present"
    exists = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(link)))
    assert evaluate_postcondition(exists, reader, now=1.0).outcome is CheckOutcome.FAILED
    content = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(link), expected="x"),
    )
    content_evaluation = evaluate_postcondition(content, reader, now=1.0)
    assert content_evaluation.outcome is CheckOutcome.FAILED
    assert content_evaluation.evidence["reason"] == "not_regular_file"


def test_file_absent_dangling_symlink_to_outside_target_fails(tmp_path: Path) -> None:
    # The entry exists even when its target is outside the root and
    # missing: absence is about the entry, not the target.
    link = tmp_path / "outside.txt"
    link.symlink_to(Path("/definitely/not/here.txt"))
    reader = DesktopPostconditionReader(_security(tmp_path))
    pc = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path=str(link)))
    assert evaluate_postcondition(pc, reader, now=1.0).outcome is CheckOutcome.FAILED


def test_file_absent_denied_is_unknown(tmp_path: Path) -> None:
    # A path the reader cannot describe is INCONCLUSIVE, never a
    # pass: "cannot tell" must not look like "absent".
    escape = tmp_path / "escape"
    escape.symlink_to(Path("/proc/version"))
    reader = DesktopPostconditionReader(_security(tmp_path))
    pc = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path=str(escape)))
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "path_denied"


# ---------------------------------------------------------------------------
# F2 (Codex round 2) — dir_exists: a directory destination needs its own
# evaluable check; file_exists is regular-file-only and file_absent
# alone proves nothing about the destination.
# ---------------------------------------------------------------------------


def test_dir_exists_directory_passes(tmp_path: Path) -> None:
    target = tmp_path / "moved"
    target.mkdir()
    reader = DesktopPostconditionReader(_security(tmp_path))
    pc = _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path=str(target)))
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.PASSED
    assert evaluation.evidence["reason"] == "ok"


def test_dir_exists_missing_and_regular_file_fail(tmp_path: Path) -> None:
    reader = DesktopPostconditionReader(_security(tmp_path))
    missing = _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path=str(tmp_path / "gone")))
    evaluation = evaluate_postcondition(missing, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "missing"
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")
    file_pc = _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path=str(target)))
    evaluation = evaluate_postcondition(file_pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "not_a_directory"


def test_dir_exists_denied_is_unknown(tmp_path: Path) -> None:
    escape = tmp_path / "escape"
    escape.symlink_to(Path("/proc/version"))
    reader = DesktopPostconditionReader(_security(tmp_path))
    pc = _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path=str(escape)))
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "path_denied"


def test_dir_exists_dangling_symlink_fails(tmp_path: Path) -> None:
    # A dangling symlink is a leftover entry, not a directory: the
    # check fails instead of passing on a path that cannot hold the
    # moved directory's contents.
    link = tmp_path / "dangling"
    link.symlink_to(tmp_path / "gone")
    reader = DesktopPostconditionReader(_security(tmp_path))
    pc = _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path=str(link)))
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "not_a_directory"


# ---------------------------------------------------------------------------
# F2 (Codex) — workspace-scoped reader for plan execution.
# ---------------------------------------------------------------------------


def _scoped_setup(tmp_path: Path) -> tuple[DesktopPathSecurity, Path, Path, Path]:
    """(security, protected state root, own workspace, sibling workspace)."""
    state_root = tmp_path / "state"
    own = state_root / "workspaces" / "ws-own"
    sibling = state_root / "workspaces" / "ws-other"
    own.mkdir(parents=True)
    sibling.mkdir(parents=True)
    security = DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
        protected_paths=(state_root,),
    )
    return security, state_root, own, sibling


def _scoped_reader(
    security: DesktopPathSecurity,
    state_root: Path,
    workspace_root: Path,
    *,
    workspace_only: bool = False,
    systemd_runner: Callable | None = None,
) -> WorkspaceScopedPostconditionReader:
    return WorkspaceScopedPostconditionReader(
        desktop=DesktopPostconditionReader(security, systemd_runner=systemd_runner),
        workspace_security=security.without_protected_prefix(state_root),
        workspace_root=workspace_root,
        workspace_only=workspace_only,
    )


def test_workspace_scoped_reader_reads_own_workspace(tmp_path: Path) -> None:
    # The desktop reader denies the managed workspace root
    # (protected_root); the scoped reader reads the agent's own
    # workspace through the same deny rules minus that prefix.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    target = own / "result.txt"
    target.write_text("done", encoding="utf-8")
    reader = _scoped_reader(security, state_root, own)
    exists = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(target)))
    assert evaluate_postcondition(exists, reader, now=1.0).outcome is CheckOutcome.PASSED
    content = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(target), expected="done", match="exact"),
    )
    assert evaluate_postcondition(content, reader, now=1.0).outcome is CheckOutcome.PASSED


def test_workspace_scoped_reader_denies_sibling_workspace(tmp_path: Path) -> None:
    # Principal containment: another principal's workspace under the
    # same protected root stays denied — the scoped reader confines
    # its fallback to the agent's own workspace root.
    security, state_root, own, sibling = _scoped_setup(tmp_path)
    target = sibling / "secret.txt"
    target.write_text("x", encoding="utf-8")
    reader = _scoped_reader(security, state_root, own)
    pc = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(target)))
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "path_denied"


def test_workspace_scoped_reader_keeps_desktop_rules(tmp_path: Path) -> None:
    # A normal desktop path still reads through the desktop reader,
    # and a symlink escaping the workspace stays denied (the target's
    # containment is checked before the fallback reads anything).
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    note = tmp_path / "note.txt"
    note.write_text("hi", encoding="utf-8")
    escape = own / "escape"
    escape.symlink_to(Path("/proc/version"))
    reader = _scoped_reader(security, state_root, own)
    desktop_pc = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(note)))
    assert evaluate_postcondition(desktop_pc, reader, now=1.0).outcome is CheckOutcome.PASSED
    escape_pc = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(escape)))
    evaluation = evaluate_postcondition(escape_pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "path_denied"


def test_make_user_postcondition_reader(tmp_path: Path) -> None:
    # No security (test fakes, legacy paths) -> None, the caller's
    # no-reader behaviour is kept. Security only -> the plain desktop
    # reader. Security + a managed workspace binding -> the scoped
    # reader.
    from types import SimpleNamespace

    assert make_user_postcondition_reader(SimpleNamespace()) is None
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    plain = make_user_postcondition_reader(SimpleNamespace(desktop_security=security))
    assert isinstance(plain, DesktopPostconditionReader)
    assert not isinstance(plain, WorkspaceScopedPostconditionReader)
    scoped = make_user_postcondition_reader(
        SimpleNamespace(
            desktop_security=security,
            _workspace_access=SimpleNamespace(workspace=SimpleNamespace(root=own)),
            _workspace_pool=SimpleNamespace(protected_root=state_root),
        )
    )
    assert isinstance(scoped, WorkspaceScopedPostconditionReader)


# ---------------------------------------------------------------------------
# F3 (Codex round 2) — canonical executor wired into the plan reader.
# ---------------------------------------------------------------------------


class _FakeCommandExecutor:
    """Stand-in for RootlessCommandExecutor: records calls, always succeeds."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], str | None]] = []
        self.bindings: list[object] = []
        self.environment_revision = "env-1"

    def is_available(self) -> bool:
        return True

    def execute_command(
        self,
        binding: object,
        command: tuple[str, ...] | list[str],
        timeout: float,
        criterion_sha256: str | None = None,
    ) -> object:
        from core.workspace_python_execution import WorkspacePythonOutcome

        self.calls.append((tuple(command), criterion_sha256))
        self.bindings.append(binding)
        return WorkspacePythonOutcome(
            state="finished",
            stdout=b"",
            stderr=b"",
            exit_code=0,
            execution_started=True,
            reason_code=None,
            publication="none",
        )


def _qualified_executor_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    principal_id: str = "owner",
    session_id: str = "s-1",
) -> tuple[object, _FakeCommandExecutor]:
    """Fake agent carrying a qualified workspace executor.

    The executor/access are spec-mocks of the real classes (the
    factory only wires a callback when the agent holds the real
    types); RootlessCommandExecutor.from_python_executor is patched
    to hand back the fake command executor.
    """
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from core.managed_workspace import WorkspaceAccess
    from core.workspace_python_execution import (
        RootlessCommandExecutor,
        RootlessPythonExecutor,
    )
    from shared.workspace_binding import WorkspaceBinding

    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    fake_cmd = _FakeCommandExecutor()
    monkeypatch.setattr(
        RootlessCommandExecutor,
        "from_python_executor",
        classmethod(lambda cls, executor: fake_cmd),
    )
    access = MagicMock(spec=WorkspaceAccess)
    access.workspace = SimpleNamespace(root=own)
    access.bind.return_value = WorkspaceBinding(
        workspace_id="ws-1",
        principal_id=principal_id,
        session_id=session_id,
        revision="r1",
        environment_revision="env-1",
    )
    agent = SimpleNamespace(
        desktop_security=security,
        _workspace_access=access,
        _workspace_pool=SimpleNamespace(protected_root=state_root),
        _workspace_executor=MagicMock(spec=RootlessPythonExecutor),
    )
    return agent, fake_cmd


def test_make_user_postcondition_reader_wires_canonical_executor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F3 (Codex round 2): with a qualified workspace executor on the
    # agent, the reader's canonical_check runs the real canonical
    # command instead of the sandbox_verification_unavailable
    # fallback — an expected custom_command can now evaluate.
    # F2 (Codex round 3): the executor receives the trusted criterion
    # hash captured from the workspace Makefile at reader creation —
    # never None when a Makefile is present at run start.
    agent, fake_cmd = _qualified_executor_agent(monkeypatch, tmp_path)
    root = Path(agent._workspace_access.workspace.root)  # type: ignore[union-attr]
    makefile = b"check:\n\ttrue\n"
    (root / "Makefile").write_bytes(makefile)
    pinned = hashlib.sha256(makefile).hexdigest()
    reader = make_user_postcondition_reader(agent, principal_id="owner", session_id="s-1")
    assert reader is not None
    result = reader.canonical_check(None)
    assert result.status is VerificationStatus.PASSED
    assert fake_cmd.calls == [(tuple(CANONICAL_CHECK_COMMAND), pinned)]


def test_make_user_postcondition_reader_without_criterion_stays_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F2 (Codex round 3): an approved custom_command without a
    # trusted criterion hash must not execute-and-PASS a replaced
    # Makefile. With no Makefile at run start there is no trusted
    # hash to pin — the check stays UNKNOWN and the executor is
    # never called (the hash is captured before the loop, never from
    # a file that appears mid-run).
    agent, fake_cmd = _qualified_executor_agent(monkeypatch, tmp_path)
    reader = make_user_postcondition_reader(agent, principal_id="owner", session_id="s-1")
    assert reader is not None
    result = reader.canonical_check(None)
    assert result.status is VerificationStatus.ERROR
    assert result.error == "sandbox_execution_unavailable"
    assert result.fail_type == "execution_unavailable"
    assert fake_cmd.calls == []


def test_make_user_postcondition_reader_rejected_criterion_is_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F2 (Codex round 3): a Makefile that exists but cannot be read
    # as a criterion (here: a symlink) is an explicit ERROR, not a
    # silent None — the same rule as Auto's _verify_after_loop. The
    # executor is never called.
    agent, fake_cmd = _qualified_executor_agent(monkeypatch, tmp_path)
    root = Path(agent._workspace_access.workspace.root)  # type: ignore[union-attr]
    target = root / "real.mk"
    target.write_text("check:\n\ttrue\n", encoding="utf-8")
    os.symlink(target, root / "Makefile")
    reader = make_user_postcondition_reader(agent, principal_id="owner", session_id="s-1")
    assert reader is not None
    result = reader.canonical_check(None)
    assert result.status is VerificationStatus.ERROR
    assert result.error == "verifier_criterion_rejected"
    assert result.fail_type == "criterion_rejected"
    assert fake_cmd.calls == []


def test_make_user_postcondition_reader_resume_uses_stored_criterion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F2 (Codex round 3): on resume the stored hash wins — the
    # factory must NOT re-capture from the (possibly replaced)
    # Makefile. The run-start hash is passed explicitly with
    # capture_criterion=False; the executor receives the pinned
    # hash, never the tampered file's.
    agent, fake_cmd = _qualified_executor_agent(monkeypatch, tmp_path)
    root = Path(agent._workspace_access.workspace.root)  # type: ignore[union-attr]
    original = b"check:\n\ttrue\n"
    (root / "Makefile").write_bytes(original)
    pinned = hashlib.sha256(original).hexdigest()
    # The Makefile is replaced before the resume.
    (root / "Makefile").write_bytes(b"check:\n\tfalse\n")
    reader = make_user_postcondition_reader(
        agent,
        principal_id="owner",
        session_id="s-1",
        criterion_sha256=pinned,
        capture_criterion=False,
    )
    assert reader is not None
    result = reader.canonical_check(None)
    assert result.status is VerificationStatus.PASSED
    assert fake_cmd.calls == [(tuple(CANONICAL_CHECK_COMMAND), pinned)]


def test_make_user_postcondition_reader_workspace_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F1 (Codex round 3): the workspace-only reader confines file
    # reads to the agent's own managed workspace — a host path is
    # denied, never read, even though the plain desktop reader would
    # allow it (home is not a deny root).
    agent, _fake_cmd = _qualified_executor_agent(monkeypatch, tmp_path)
    reader = make_user_postcondition_reader(agent, workspace_only=True)
    assert reader is not None
    root = Path(agent._workspace_access.workspace.root)  # type: ignore[union-attr]
    target = root / "result.txt"
    target.write_text("done", encoding="utf-8")
    exists = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(target)))
    assert evaluate_postcondition(exists, reader, now=1.0).outcome is CheckOutcome.PASSED
    host_target = tmp_path / "host.txt"
    host_target.write_text("secret", encoding="utf-8")
    host_exists = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(host_target)))
    assert evaluate_postcondition(host_exists, reader, now=1.0).outcome is CheckOutcome.INCONCLUSIVE
    # Workspace-only with no workspace to confine to: no reader at
    # all (fail closed), not the plain desktop reader.
    security = DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
    )
    from types import SimpleNamespace

    assert (
        make_user_postcondition_reader(
            SimpleNamespace(desktop_security=security), workspace_only=True
        )
        is None
    )


def test_workspace_only_reader_blocks_service_status(tmp_path: Path) -> None:
    # F1 (Codex round 4): workspace_only used to gate only the file
    # methods — service_status still delegated to the plain desktop
    # reader, so an expected service_state in an approved plan ran
    # `systemctl show` on the host without Desktop approval or
    # ToolGateway. The runner fails the test outright if invoked.
    def _boom(argv, *, timeout, env=None, input_text=None):  # noqa: ANN001, ANN202
        del timeout, env, input_text
        raise AssertionError(f"systemctl must not run: {argv}")

    reader = _scoped_reader(
        _security(tmp_path),
        tmp_path,
        tmp_path,
        workspace_only=True,
        systemd_runner=_boom,
    )
    with pytest.raises(PathDeniedError):
        reader.service_status("foo.service", scope="user")


def test_workspace_only_reader_service_state_is_unknown(tmp_path: Path) -> None:
    # Same hole at the evaluation level: the check must stay
    # INCONCLUSIVE (never PASSED/FAILED from host state), and the
    # runner must not be called.
    def _boom(argv, *, timeout, env=None, input_text=None):  # noqa: ANN001, ANN202
        del timeout, env, input_text
        raise AssertionError(f"systemctl must not run: {argv}")

    reader = _scoped_reader(
        _security(tmp_path),
        tmp_path,
        tmp_path,
        workspace_only=True,
        systemd_runner=_boom,
    )
    pc = _bound(
        PostconditionKind.SERVICE_STATE,
        ServiceStateParams(unit="foo.service", scope="user", expected_active_state="active"),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "reader_error"


def test_workspace_only_reader_blocks_os_process_running(tmp_path: Path) -> None:
    # F1 (Codex round 4): the same delegation hole for processes —
    # os_process_running went straight to psutil on the host. In
    # workspace-only mode it must raise PermissionError: the pid
    # branch of evaluate_process_running maps that to INCONCLUSIVE
    # ("access_denied"), while a ValueError would escape the
    # evaluator (no top-level catch) and crash the loop.
    reader = _scoped_reader(_security(tmp_path), tmp_path, tmp_path, workspace_only=True)
    with pytest.raises(PermissionError):
        reader.os_process_running(os.getpid())


def test_workspace_only_reader_process_running_is_unknown(tmp_path: Path) -> None:
    reader = _scoped_reader(_security(tmp_path), tmp_path, tmp_path, workspace_only=True)
    pc = _bound(
        PostconditionKind.PROCESS_RUNNING,
        ProcessRunningParams(pid=os.getpid(), create_time=1.0),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "access_denied"


def test_workspace_only_reader_process_status_is_none(tmp_path: Path) -> None:
    # Pin: process_status on the desktop reader returns None (no host
    # process info is exposed); the scoped reader must not delegate
    # even that call in workspace-only mode.
    reader = _scoped_reader(_security(tmp_path), tmp_path, tmp_path, workspace_only=True)
    assert reader.process_status("rec-1") is None


def test_scoped_reader_service_status_still_delegates(tmp_path: Path) -> None:
    # Control for the F1 block above: without workspace_only the
    # scoped reader keeps the desktop delegation — Desktop/Auto runs
    # legitimately verify systemd units.
    runner = _systemd_runner({"foo.service": _systemd_output(active_state="active")})
    reader = _scoped_reader(_security(tmp_path), tmp_path, tmp_path, systemd_runner=runner)
    pc = _bound(
        PostconditionKind.SERVICE_STATE,
        ServiceStateParams(unit="foo.service", scope="user", expected_active_state="active"),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.PASSED


def test_canonical_check_rebinds_after_workspace_mutation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F5 (Codex round 3): the callback used to capture access.bind()
    # at reader creation — before the plan ran. Every successful
    # managed-workspace mutation rotates the revision, so the
    # canonical check after a mutating step got a stale binding and
    # workspace.capture answered "workspace revision changed": a
    # correct step stayed UNKNOWN. The binding is now obtained inside
    # the callback, after the effect — the fake executor receives a
    # binding whose revision is the current one, not the stale one
    # from reader creation. (The real executor would fail the stale
    # binding in capture; the fake records the binding so the test
    # can assert freshness directly.)
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from core.managed_workspace import ManagedWorkspace, WorkspaceAccess
    from core.workspace_python_execution import (
        RootlessCommandExecutor,
        RootlessPythonExecutor,
    )

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace = ManagedWorkspace.create(parent, principal_id="owner")
    makefile = b"check:\n\ttrue\n"
    (workspace.root / "Makefile").write_bytes(makefile)
    security, state_root, _own, _sibling = _scoped_setup(tmp_path)
    fake_cmd = _FakeCommandExecutor()
    monkeypatch.setattr(
        RootlessCommandExecutor,
        "from_python_executor",
        classmethod(lambda cls, executor: fake_cmd),
    )
    access = WorkspaceAccess(workspace, "owner", "s-1", "env-1")
    agent = SimpleNamespace(
        desktop_security=security,
        _workspace_access=access,
        _workspace_pool=SimpleNamespace(protected_root=state_root),
        _workspace_executor=MagicMock(spec=RootlessPythonExecutor),
    )
    reader = make_user_postcondition_reader(agent, principal_id="owner", session_id="s-1")
    assert reader is not None
    stale_revision = access.bind().revision
    # A mutating step: the revision rotates on every mutation.
    with workspace.mutation(access.bind()):
        pass
    current_revision = access.bind().revision
    assert current_revision != stale_revision
    result = reader.canonical_check(None)
    assert result.status is VerificationStatus.PASSED
    assert len(fake_cmd.bindings) == 1
    from shared.workspace_binding import WorkspaceBinding

    binding = fake_cmd.bindings[0]
    assert isinstance(binding, WorkspaceBinding)
    assert binding.revision == current_revision
    assert binding.revision != stale_revision
    pinned = hashlib.sha256(makefile).hexdigest()
    assert fake_cmd.calls == [(tuple(CANONICAL_CHECK_COMMAND), pinned)]


def test_make_user_postcondition_reader_without_executor_has_no_canonical(
    tmp_path: Path,
) -> None:
    # No executor on the agent: the fallback stays — canonical
    # checks are UNKNOWN, never silently passed.
    from types import SimpleNamespace

    security, _state_root, _own, _sibling = _scoped_setup(tmp_path)
    reader = make_user_postcondition_reader(SimpleNamespace(desktop_security=security))
    assert reader is not None
    result = reader.canonical_check(None)
    assert result.status is VerificationStatus.ERROR
    assert result.error == "sandbox_execution_unavailable"
    assert result.fail_type == "execution_unavailable"


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses file permissions")
def test_file_content_unreadable_is_unknown(tmp_path: Path) -> None:
    # Existence does not require readability: file_exists passes on a
    # chmod-000 file (stat needs no read permission), but reading its
    # content is INCONCLUSIVE (read_error), not a silent pass/fail.
    target = tmp_path / "secret.txt"
    target.write_text("x", encoding="utf-8")
    target.chmod(0o000)
    try:
        reader = DesktopPostconditionReader(_security(tmp_path))
        exists = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(target)))
        assert evaluate_postcondition(exists, reader, now=1.0).outcome is CheckOutcome.PASSED
        content = _bound(
            PostconditionKind.FILE_CONTENT_MATCHES,
            FileContentMatchesParams(path=str(target), expected="x"),
        )
        evaluation = evaluate_postcondition(content, reader, now=1.0)
        assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
        assert evaluation.evidence["reason"] == "read_error"
    finally:
        target.chmod(0o644)


# ---------------------------------------------------------------------------
# 3. file_content_matches (real desktop reader).
# ---------------------------------------------------------------------------


def test_file_content_substring_pass_and_mismatch_fail(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    target.write_text("hello world\n", encoding="utf-8")
    reader = DesktopPostconditionReader(_security(tmp_path))
    passing = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(target), expected="world"),
    )
    assert evaluate_postcondition(passing, reader, now=1.0).outcome is CheckOutcome.PASSED
    failing = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(target), expected="goodbye"),
    )
    evaluation = evaluate_postcondition(failing, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "content_mismatch"


def test_file_content_exact_match_is_byte_exact(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    target.write_text("exact\n", encoding="utf-8")
    reader = DesktopPostconditionReader(_security(tmp_path))
    exact = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(target), expected="exact\n", match="exact"),
    )
    assert evaluate_postcondition(exact, reader, now=1.0).outcome is CheckOutcome.PASSED
    trailing = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(target), expected="exact", match="exact"),
    )
    assert evaluate_postcondition(trailing, reader, now=1.0).outcome is CheckOutcome.FAILED


def test_file_content_substring_normalizes_crlf(tmp_path: Path) -> None:
    # Round-1 finding: the legacy file_contains read with
    # Path.read_text() (universal newlines), so CRLF text matched an
    # LF expectation. Substring keeps that normalization.
    target = tmp_path / "win.txt"
    target.write_bytes(b"first\r\nsecond\r\n")
    reader = DesktopPostconditionReader(_security(tmp_path))
    passing = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(target), expected="first\nsecond"),
    )
    assert evaluate_postcondition(passing, reader, now=1.0).outcome is CheckOutcome.PASSED


def test_file_content_exact_keeps_crlf(tmp_path: Path) -> None:
    # Exact match keeps byte-exact semantics: no normalization.
    target = tmp_path / "win.txt"
    target.write_bytes(b"first\r\nsecond\r\n")
    reader = DesktopPostconditionReader(_security(tmp_path))
    lf_exact = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(target), expected="first\nsecond", match="exact"),
    )
    assert evaluate_postcondition(lf_exact, reader, now=1.0).outcome is CheckOutcome.FAILED
    crlf_exact = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(target), expected="first\r\nsecond\r\n", match="exact"),
    )
    assert evaluate_postcondition(crlf_exact, reader, now=1.0).outcome is CheckOutcome.PASSED


def test_file_content_missing_is_unknown_not_fail(tmp_path: Path) -> None:
    reader = DesktopPostconditionReader(_security(tmp_path))
    pc = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(tmp_path / "nope.txt"), expected="x"),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "file_missing"


def test_file_content_over_cap_is_unknown(tmp_path: Path) -> None:
    target = tmp_path / "big.txt"
    target.write_bytes(b"x" * 20)
    reader = DesktopPostconditionReader(_security(tmp_path), max_read_bytes=10)
    pc = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(target), expected="x"),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "file_too_large"


def test_file_content_empty_substring_is_construction_error() -> None:
    with pytest.raises(ValueError):
        FileContentMatchesParams(path="/tmp/x.txt", expected="")
    # Exact match with an empty expectation is meaningful (empty file).
    FileContentMatchesParams(path="/tmp/x.txt", expected="", match="exact")


# ---------------------------------------------------------------------------
# 4. process_running (fake + real reader).
# ---------------------------------------------------------------------------


def test_process_running_registry_record_running_passes() -> None:
    reader = FakeReader(processes={"proc-1": {"state": "running", "exit_code": None}})
    pc = _bound(PostconditionKind.PROCESS_RUNNING, ProcessRunningParams(process_id="proc-1"))
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.PASSED
    assert evaluation.checker == "bridge_poll"


def test_process_running_registry_final_fails() -> None:
    for state in ("exited", "killed", "timeout", "spawn_failed"):
        reader = FakeReader(processes={"proc-1": {"state": state, "exit_code": 0}})
        pc = _bound(PostconditionKind.PROCESS_RUNNING, ProcessRunningParams(process_id="proc-1"))
        evaluation = evaluate_postcondition(pc, reader, now=1.0)
        assert evaluation.outcome is CheckOutcome.FAILED
        assert evaluation.evidence["reason"] == "process_final"


def test_process_running_registry_transitional_is_unknown() -> None:
    for state in ("launching", "killing"):
        reader = FakeReader(processes={"proc-1": {"state": state, "exit_code": None}})
        pc = _bound(PostconditionKind.PROCESS_RUNNING, ProcessRunningParams(process_id="proc-1"))
        assert evaluate_postcondition(pc, reader, now=1.0).outcome is CheckOutcome.INCONCLUSIVE


def test_process_running_unknown_process_id_is_unknown() -> None:
    reader = FakeReader(processes={})
    pc = _bound(PostconditionKind.PROCESS_RUNNING, ProcessRunningParams(process_id="proc-missing"))
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "no_record"


def test_process_running_pid_alive_matches_create_time(tmp_path: Path) -> None:
    reader = DesktopPostconditionReader(_security(tmp_path))
    pid = os.getpid()
    create_time = psutil.Process(pid).create_time()
    pc = _bound(
        PostconditionKind.PROCESS_RUNNING,
        ProcessRunningParams(pid=pid, create_time=create_time),
    )
    assert evaluate_postcondition(pc, reader, now=1.0).outcome is CheckOutcome.PASSED
    # Within the 10 ms tolerance a float round-trip still passes.
    close = _bound(
        PostconditionKind.PROCESS_RUNNING,
        ProcessRunningParams(pid=pid, create_time=create_time + 0.005),
    )
    assert evaluate_postcondition(close, reader, now=1.0).outcome is CheckOutcome.PASSED
    stale = _bound(
        PostconditionKind.PROCESS_RUNNING,
        ProcessRunningParams(pid=pid, create_time=create_time + 60.0),
    )
    evaluation = evaluate_postcondition(stale, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "stale_pid"


def test_process_running_pid_dead_fails() -> None:
    reader = FakeReader(os_processes={4242: (False, None)})
    pc = _bound(
        PostconditionKind.PROCESS_RUNNING,
        ProcessRunningParams(pid=4242, create_time=1000.0),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "pid_dead"


@pytest.mark.skipif(os.name != "posix", reason="fork-based zombie test needs POSIX")
def test_process_running_zombie_is_not_running(tmp_path: Path) -> None:
    reader = DesktopPostconditionReader(_security(tmp_path))
    pid = os.fork()
    if pid == 0:  # noqa: PLR2004
        os._exit(0)
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                    break
            except psutil.NoSuchProcess:
                break
            time.sleep(0.01)
        alive, _ = reader.os_process_running(pid)
        assert alive is False
    finally:
        os.waitpid(pid, 0)


# ---------------------------------------------------------------------------
# 5. process_exit (fake bridge records).
# ---------------------------------------------------------------------------


def test_process_exit_final_matching_code_passes() -> None:
    reader = FakeReader(processes={"proc-1": {"state": "exited", "exit_code": 0}})
    pc = _bound(
        PostconditionKind.PROCESS_EXIT,
        ProcessExitParams(process_id="proc-1", expected_exit_code=0),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.PASSED
    assert evaluation.checker == "bridge_poll"


def test_process_exit_wrong_code_fails() -> None:
    reader = FakeReader(processes={"proc-1": {"state": "exited", "exit_code": 3}})
    pc = _bound(
        PostconditionKind.PROCESS_EXIT,
        ProcessExitParams(process_id="proc-1", expected_exit_code=0),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "exit_code_mismatch"


def test_process_exit_running_and_missing_are_unknown() -> None:
    reader = FakeReader(processes={"proc-1": {"state": "running", "exit_code": None}})
    pc = _bound(
        PostconditionKind.PROCESS_EXIT,
        ProcessExitParams(process_id="proc-1", expected_exit_code=0),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "not_final"
    missing = _bound(
        PostconditionKind.PROCESS_EXIT,
        ProcessExitParams(process_id="proc-nope", expected_exit_code=0),
    )
    assert evaluate_postcondition(missing, reader, now=1.0).outcome is CheckOutcome.INCONCLUSIVE


def test_process_exit_missing_expected_code_is_construction_error() -> None:
    with pytest.raises(TypeError):
        ProcessExitParams(process_id="proc-1")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 6. service_state (fake systemd runner).
# ---------------------------------------------------------------------------


def _systemd_output(*, active_state: str, load_state: str = "loaded") -> str:
    return (
        "Id=foo.service\n"
        f"LoadState={load_state}\n"
        f"ActiveState={active_state}\n"
        "SubState=running\n"
        "UnitFileState=enabled\n"
        "MainPID=123\n"
        "Result=success\n"
    )


def _systemd_runner(outputs: dict[str, str], *, failures: set[str] | None = None) -> Callable:
    def run(argv, *, timeout, env=None, input_text=None):
        del env, input_text
        unit = argv[-1]
        if failures and unit in failures:
            return subprocess.CompletedProcess(
                args=list(argv), returncode=1, stdout="", stderr="dbus boom"
            )
        return subprocess.CompletedProcess(
            args=list(argv),
            returncode=0,
            stdout=outputs.get(unit, "LoadState=not-found\n"),
            stderr="",
        )

    return run


def test_service_state_active_passes(tmp_path: Path) -> None:
    runner = _systemd_runner({"foo.service": _systemd_output(active_state="active")})
    reader = DesktopPostconditionReader(_security(tmp_path), systemd_runner=runner)
    pc = _bound(
        PostconditionKind.SERVICE_STATE,
        ServiceStateParams(unit="foo.service", scope="user", expected_active_state="active"),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.PASSED
    assert evaluation.checker == "systemd_status"


def test_service_state_mismatch_fails(tmp_path: Path) -> None:
    runner = _systemd_runner({"foo.service": _systemd_output(active_state="inactive")})
    reader = DesktopPostconditionReader(_security(tmp_path), systemd_runner=runner)
    pc = _bound(
        PostconditionKind.SERVICE_STATE,
        ServiceStateParams(unit="foo.service", scope="user", expected_active_state="active"),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "state_mismatch"


def test_service_state_not_found_fails(tmp_path: Path) -> None:
    runner = _systemd_runner({})
    reader = DesktopPostconditionReader(_security(tmp_path), systemd_runner=runner)
    pc = _bound(
        PostconditionKind.SERVICE_STATE,
        ServiceStateParams(unit="nope.service", scope="system", expected_active_state="active"),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "unit_not_found"


def test_service_state_reader_error_is_unknown(tmp_path: Path) -> None:
    runner = _systemd_runner({}, failures={"foo.service"})
    reader = DesktopPostconditionReader(_security(tmp_path), systemd_runner=runner)
    pc = _bound(
        PostconditionKind.SERVICE_STATE,
        ServiceStateParams(unit="foo.service", scope="user", expected_active_state="active"),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "reader_error"


def test_service_state_systemd_timeout_is_unknown(tmp_path: Path) -> None:
    # Round-1 finding: a hung systemctl raises TimeoutExpired from
    # the runner; the reader converts it to OSError, so the check is
    # INCONCLUSIVE instead of crashing verify_postconditions.
    def runner(argv, *, timeout, env=None, input_text=None):
        del argv, timeout, env, input_text
        raise subprocess.TimeoutExpired(["systemctl", "show"], 20)

    reader = DesktopPostconditionReader(_security(tmp_path), systemd_runner=runner)
    pc = _bound(
        PostconditionKind.SERVICE_STATE,
        ServiceStateParams(unit="foo.service", scope="user", expected_active_state="active"),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "reader_error"


def test_service_state_missing_scope_is_construction_error() -> None:
    with pytest.raises(ValueError):
        ServiceStateParams(unit="foo.service", scope="host", expected_active_state="active")
    with pytest.raises(ValueError):
        ServiceStateParams(unit="foo.service", scope="user", expected_active_state="sleeping")


# ---------------------------------------------------------------------------
# 7. browser_state (model-level; E02-T10 regression suite unchanged).
# ---------------------------------------------------------------------------


def _text_facts(
    *,
    after_ok: bool = True,
    before_changed: bool = True,
    before_ok: bool = True,
    after: str = "Published",
    before: str | None = None,
    has_before: bool = False,
):
    # Facts carry the digest of the expectation they were computed
    # against, exactly as the tool stamps them (see
    # browser_expectation_digest): the checker requires it to equal
    # the postcondition's revision.
    return [
        {
            "entity_id": "publish-btn",
            "kind": "text",
            "after_matches_after": after_ok,
            "before_matches_after": not before_changed,
            "before_matches_expected_before": before_ok,
            "expectation_sha256": browser_expectation_digest(
                BrowserStateParams(
                    entity_id="publish-btn",
                    kind="text",
                    after=after,
                    before=before,
                    has_before=has_before,
                ).to_json()
            ),
        }
    ]


def test_browser_state_text_confirms_proven_change() -> None:
    params = BrowserStateParams(entity_id="publish-btn", kind="text", after="Published")
    evaluation = evaluate_postcondition(
        _bound(PostconditionKind.BROWSER_STATE, params), None, browser_facts=_text_facts(), now=1.0
    )
    assert evaluation.outcome is CheckOutcome.PASSED


def test_browser_state_no_facts_fails() -> None:
    params = BrowserStateParams(entity_id="publish-btn", kind="text", after="Published")
    evaluation = evaluate_postcondition(
        _bound(PostconditionKind.BROWSER_STATE, params), None, browser_facts=[], now=1.0
    )
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "browser_postcondition_unconfirmed"


def test_browser_state_changed_after_capture_is_stale() -> None:
    original = BrowserStateParams(entity_id="publish-btn", kind="text", after="Published")
    bound = Postcondition(
        kind=PostconditionKind.BROWSER_STATE, params=original, source="test"
    ).with_revision()
    tampered = Postcondition(
        kind=PostconditionKind.BROWSER_STATE,
        params=BrowserStateParams(entity_id="publish-btn", kind="text", after="Draft"),
        source="test",
        criterion_revision=bound.criterion_revision,
    )
    evaluation = evaluate_postcondition(tampered, None, browser_facts=_text_facts(), now=1.0)
    assert evaluation.outcome is CheckOutcome.STALE


def test_browser_state_facts_for_other_expectation_do_not_confirm() -> None:
    # Round-1 finding: facts captured for after="Saved" must not
    # confirm a postcondition declaring after="Deleted", even though
    # every comparison boolean is favourable.
    saved = _text_facts(after="Saved")
    params = BrowserStateParams(entity_id="publish-btn", kind="text", after="Deleted")
    evaluation = evaluate_postcondition(
        _bound(PostconditionKind.BROWSER_STATE, params), None, browser_facts=saved, now=1.0
    )
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "browser_postcondition_unconfirmed"


def test_browser_state_facts_without_binding_do_not_confirm() -> None:
    # Facts without the expectation digest fail closed: unbound facts
    # prove nothing.
    facts = _text_facts()
    del facts[0]["expectation_sha256"]
    params = BrowserStateParams(entity_id="publish-btn", kind="text", after="Published")
    evaluation = evaluate_postcondition(
        _bound(PostconditionKind.BROWSER_STATE, params), None, browser_facts=facts, now=1.0
    )
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "browser_postcondition_unconfirmed"


def test_browser_state_facts_for_other_before_do_not_confirm() -> None:
    # The digest covers before too: facts bound to before="Pending"
    # must not confirm a postcondition declaring before="Draft", even
    # when the before boolean claims a match.
    facts = _text_facts(after="Published", before="Pending", has_before=True)
    params = BrowserStateParams(
        entity_id="publish-btn", kind="text", after="Published", before="Draft", has_before=True
    )
    evaluation = evaluate_postcondition(
        _bound(PostconditionKind.BROWSER_STATE, params), None, browser_facts=facts, now=1.0
    )
    assert evaluation.outcome is CheckOutcome.FAILED
    assert evaluation.evidence["reason"] == "browser_postcondition_unconfirmed"


def test_browser_state_selects_fact_bound_to_expectation() -> None:
    # Round-2 finding: one run may change the same entity twice
    # (Pending -> Saved -> Published); the checker must not stop at
    # the first fact when its digest binds another expectation. The
    # Published capture confirms after="Published" even with a valid
    # Saved capture before it.
    facts = _text_facts(after="Saved") + _text_facts(after="Published")
    published = BrowserStateParams(entity_id="publish-btn", kind="text", after="Published")
    assert (
        evaluate_postcondition(
            _bound(PostconditionKind.BROWSER_STATE, published),
            None,
            browser_facts=facts,
            now=1.0,
        ).outcome
        is CheckOutcome.PASSED
    )
    saved = BrowserStateParams(entity_id="publish-btn", kind="text", after="Saved")
    assert (
        evaluate_postcondition(
            _bound(PostconditionKind.BROWSER_STATE, saved), None, browser_facts=facts, now=1.0
        ).outcome
        is CheckOutcome.PASSED
    )
    deleted = BrowserStateParams(entity_id="publish-btn", kind="text", after="Deleted")
    assert (
        evaluate_postcondition(
            _bound(PostconditionKind.BROWSER_STATE, deleted), None, browser_facts=facts, now=1.0
        ).outcome
        is CheckOutcome.FAILED
    )


def test_browser_state_count_requires_exactly_one() -> None:
    params = BrowserStateParams(entity_id="item", kind="count", after=1)
    facts = [{"entity_id": "item", "kind": "count", "before_count": 0, "after_count": 1}]
    evaluation = evaluate_postcondition(
        _bound(PostconditionKind.BROWSER_STATE, params), None, browser_facts=facts, now=1.0
    )
    assert evaluation.outcome is CheckOutcome.PASSED
    two = BrowserStateParams(entity_id="item", kind="count", after=2)
    assert (
        evaluate_postcondition(
            _bound(PostconditionKind.BROWSER_STATE, two), None, browser_facts=facts, now=1.0
        ).outcome
        is CheckOutcome.FAILED
    )


# ---------------------------------------------------------------------------
# 8. custom_command (fake canonical executor).
# ---------------------------------------------------------------------------


def test_custom_command_canonical_delegates_to_executor() -> None:
    for status, expected in (
        (VerificationStatus.PASSED, CheckOutcome.PASSED),
        (VerificationStatus.FAILED, CheckOutcome.FAILED),
        (VerificationStatus.ERROR, CheckOutcome.INCONCLUSIVE),
    ):
        reader = FakeReader(canonical=_result(status))
        pc = _bound(
            PostconditionKind.CUSTOM_COMMAND,
            CustomCommandParams(argv=tuple(CANONICAL_CHECK_COMMAND)),
        )
        evaluation = evaluate_postcondition(pc, reader, now=1.0)
        assert evaluation.outcome is expected
        assert ("canonical_check", None) in reader.calls


def test_custom_command_other_argv_never_spawns() -> None:
    calls: list = []

    def canonical() -> VerificationResult:
        calls.append("spawned")
        return _result(VerificationStatus.PASSED)

    reader = FakeReader(canonical=_result(VerificationStatus.PASSED))
    reader.canonical_check = canonical  # type: ignore[method-assign]
    pc = _bound(
        PostconditionKind.CUSTOM_COMMAND,
        CustomCommandParams(argv=("make", "test")),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "non_canonical_command"
    assert calls == []


def test_custom_command_passes_criterion_hash_to_reader() -> None:
    # Round-2 finding: a declared criterion_sha256 must reach the
    # reader before the check runs, so the executor can enforce it —
    # one PASSED must not confirm two postconditions bound to
    # different Makefile hashes.
    reader = FakeReader(canonical=_result(VerificationStatus.PASSED))
    pc = _bound(
        PostconditionKind.CUSTOM_COMMAND,
        CustomCommandParams(argv=tuple(CANONICAL_CHECK_COMMAND), criterion_sha256="abc"),
    )
    evaluation = evaluate_postcondition(pc, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.PASSED
    assert ("canonical_check", "abc") in reader.calls


def test_custom_command_hash_mismatch_is_not_a_pass() -> None:
    # The reader enforces the hash it receives (as the executor does
    # via execute_command(criterion_sha256=...)): a PASSED for
    # another Makefile must not confirm this postcondition.
    def canonical(criterion_sha256: str | None = None) -> VerificationResult:
        if criterion_sha256 != "abc":
            raise ValueError("criterion mismatch")
        return _result(VerificationStatus.PASSED)

    reader = FakeReader(canonical=_result(VerificationStatus.PASSED))
    reader.canonical_check = canonical  # type: ignore[method-assign]
    bound = _bound(
        PostconditionKind.CUSTOM_COMMAND,
        CustomCommandParams(argv=tuple(CANONICAL_CHECK_COMMAND), criterion_sha256="abc"),
    )
    assert evaluate_postcondition(bound, reader, now=1.0).outcome is CheckOutcome.PASSED
    other = _bound(
        PostconditionKind.CUSTOM_COMMAND,
        CustomCommandParams(argv=tuple(CANONICAL_CHECK_COMMAND), criterion_sha256="zzz"),
    )
    evaluation = evaluate_postcondition(other, reader, now=1.0)
    assert evaluation.outcome is CheckOutcome.INCONCLUSIVE
    assert evaluation.evidence["reason"] == "canonical_check_error"


def test_custom_command_empty_argv_is_construction_error() -> None:
    with pytest.raises(ValueError):
        CustomCommandParams(argv=())


# ---------------------------------------------------------------------------
# 9. Combination.
# ---------------------------------------------------------------------------


def _all_passing_checks(tmp_path: Path) -> list[Postcondition]:
    target = tmp_path / "result.txt"
    target.write_text("hello", encoding="utf-8")
    return [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(target))),
        _bound(
            PostconditionKind.FILE_CONTENT_MATCHES,
            FileContentMatchesParams(path=str(target), expected="hell"),
        ),
        # E05-T02: the new kind — the file must be absent.
        _bound(
            PostconditionKind.FILE_ABSENT,
            FileAbsentParams(path=str(tmp_path / "gone.txt")),
        ),
        # Codex round 2: the directory must exist.
        _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path=str(tmp_path))),
        _bound(PostconditionKind.PROCESS_RUNNING, ProcessRunningParams(process_id="proc-1")),
        _bound(
            PostconditionKind.PROCESS_EXIT,
            ProcessExitParams(process_id="proc-2", expected_exit_code=0),
        ),
        _bound(
            PostconditionKind.SERVICE_STATE,
            ServiceStateParams(unit="foo.service", scope="user", expected_active_state="active"),
        ),
        _bound(
            PostconditionKind.BROWSER_STATE,
            BrowserStateParams(entity_id="publish-btn", kind="text", after="Published"),
        ),
        _bound(
            PostconditionKind.CUSTOM_COMMAND,
            CustomCommandParams(argv=tuple(CANONICAL_CHECK_COMMAND)),
        ),
    ]


def _passing_reader(tmp_path: Path) -> FakeReader:
    return FakeReader(
        processes={
            "proc-1": {"state": "running", "exit_code": None},
            "proc-2": {"state": "exited", "exit_code": 0},
        },
        services={("foo.service", "user"): {"active_state": "active"}},
        canonical=_result(VerificationStatus.PASSED),
        files={
            str(tmp_path / "result.txt"): FileInfo(exists=True, is_regular_file=True),
            str(tmp_path): FileInfo(exists=True, is_regular_file=False, is_directory=True),
        },
        contents={str(tmp_path / "result.txt"): b"hello"},
    )


def test_verify_postconditions_all_passed(tmp_path: Path) -> None:
    checks = _all_passing_checks(tmp_path)
    verification = VerifierRuntime().verify_postconditions(
        checks, _passing_reader(tmp_path), browser_facts=_text_facts()
    )
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED
    assert len(verification.checks) == 9
    assert {check.name.split(":")[0] for check in verification.checks} == {
        kind.value for kind in PostconditionKind
    }
    assert all(check.passed for check in verification.checks)


def test_verify_postconditions_one_failed_is_failed(tmp_path: Path) -> None:
    checks = _all_passing_checks(tmp_path)
    checks[0] = _bound(
        PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(tmp_path / "missing.txt"))
    )
    verification = VerifierRuntime().verify_postconditions(
        checks, _passing_reader(tmp_path), browser_facts=_text_facts()
    )
    assert verification is not None
    assert verification.outcome is VerificationOutcome.FAILED


def test_verify_postconditions_one_unknown_is_unknown(tmp_path: Path) -> None:
    checks = _all_passing_checks(tmp_path)
    checks[1] = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(tmp_path / "missing.txt"), expected="x"),
    )
    verification = VerifierRuntime().verify_postconditions(
        checks, _passing_reader(tmp_path), browser_facts=_text_facts()
    )
    assert verification is not None
    assert verification.outcome is VerificationOutcome.UNKNOWN


def test_verify_postconditions_empty_is_none() -> None:
    assert VerifierRuntime().verify_postconditions([], FakeReader()) is None


def test_combine_typed_failed_with_browser_passed_is_failed() -> None:
    typed = verification_from_evaluations(
        [
            evaluate_postcondition(
                _bound(
                    PostconditionKind.FILE_EXISTS,
                    FileExistsParams(path="/tmp/missing.txt"),
                ),
                FakeReader(),
                now=1.0,
            )
        ]
    )
    combined = combine_verification_results(None, _result(VerificationStatus.PASSED), typed=typed)
    assert combined is not None
    assert combined.outcome is VerificationOutcome.FAILED


def test_combine_typed_passed_with_browser_unconfirmed_is_failed() -> None:
    typed = verification_from_evaluations(
        [
            evaluate_postcondition(
                _bound(
                    PostconditionKind.FILE_EXISTS,
                    FileExistsParams(path="/tmp/x.txt"),
                ),
                FakeReader(files={"/tmp/x.txt": FileInfo(exists=True, is_regular_file=True)}),
                now=1.0,
            )
        ]
    )
    combined = combine_verification_results(None, _result(VerificationStatus.FAILED), typed=typed)
    assert combined is not None
    assert combined.outcome is VerificationOutcome.FAILED


def test_check_name_format() -> None:
    pc = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/workspace/result.txt"))
    assert check_name(pc) == "file_exists:/workspace/result.txt"
    assert map_evaluation_outcome(CheckOutcome.STALE) is VerificationOutcome.UNKNOWN
    assert map_evaluation_outcome(CheckOutcome.BLOCKED) is VerificationOutcome.UNKNOWN


def test_find_contradictory_file_state() -> None:
    # F3 (Codex round 3): different kinds on one normalized path can
    # contradict each other — exists vs absent, file vs directory.
    # Same-kind duplicates are caught by the (kind, identity) check
    # upstream; this helper is about cross-kind contradictions.
    exists = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt"))
    absent = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="x.txt"))
    assert find_contradictory_file_state([exists, absent]) == (exists, absent)
    assert find_contradictory_file_state([absent, exists]) == (absent, exists)
    directory = _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path="x.txt"))
    assert find_contradictory_file_state([directory, exists]) == (directory, exists)
    content = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path="x.txt", expected="X", match="exact"),
    )
    assert find_contradictory_file_state([directory, content]) == (directory, content)
    # "./x.txt" and "x.txt" are one path after normpath.
    dotted_absent = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="./x.txt"))
    assert find_contradictory_file_state([exists, dotted_absent]) is not None
    # Compatible pairs are not contradictions: exists + content are
    # two views of the same state.
    assert find_contradictory_file_state([exists, content]) is None
    # Different paths never contradict, and non-file kinds are ignored.
    other = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="y.txt"))
    assert find_contradictory_file_state([exists, other]) is None
    running = _bound(
        PostconditionKind.PROCESS_RUNNING,
        ProcessRunningParams(pid=123, create_time=1710000000.0),
    )
    assert find_contradictory_file_state([exists, running]) is None
    assert find_contradictory_file_state([]) is None


# ---------------------------------------------------------------------------
# 10. Gate.
# ---------------------------------------------------------------------------


def _clean_loop() -> AgentToolLoopResult:
    return AgentToolLoopResult(text="done", messages=[], tool_calls=[])


def test_gate_state_changing_with_passed_checks_is_full_done(tmp_path: Path) -> None:
    verification = VerifierRuntime().verify_postconditions(
        _all_passing_checks(tmp_path), _passing_reader(tmp_path), browser_facts=_text_facts()
    )
    outcome = outcome_from_loop_result(
        _clean_loop(), state_changing=True, verification=verification
    )
    assert outcome.is_full_done is True


def test_gate_one_unknown_check_is_unverified(tmp_path: Path) -> None:
    checks = _all_passing_checks(tmp_path)
    checks[1] = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path=str(tmp_path / "missing.txt"), expected="x"),
    )
    verification = VerifierRuntime().verify_postconditions(
        checks, _passing_reader(tmp_path), browser_facts=_text_facts()
    )
    outcome = outcome_from_loop_result(
        _clean_loop(), state_changing=True, verification=verification
    )
    assert outcome.is_full_done is False
    assert outcome.verification.outcome is VerificationOutcome.UNKNOWN


def test_gate_tool_ok_alone_is_unverified() -> None:
    outcome = outcome_from_loop_result(_clean_loop(), state_changing=True, verification=None)
    assert outcome.is_full_done is False
    assert outcome.verification.outcome is VerificationOutcome.UNKNOWN


# ---------------------------------------------------------------------------
# 12. Anti-fake.
# ---------------------------------------------------------------------------


def test_verified_true_tool_result_is_ignored_by_typed_channel() -> None:
    # A ToolResult claiming verified=True carries no witness kind: the
    # typed channel never looks at it, and the browser_state check
    # still fails for absence of facts.
    result = ToolResult.success({"verified": True})
    assert result.data.get("verified") is True
    from core.postconditions import collect_browser_state_facts

    assert collect_browser_state_facts([result]) == []
    pc = _bound(
        PostconditionKind.BROWSER_STATE,
        BrowserStateParams(entity_id="publish-btn", kind="text", after="Published"),
    )
    evaluation = evaluate_postcondition(pc, None, browser_facts=[], now=1.0)
    assert evaluation.outcome is CheckOutcome.FAILED


def test_forged_before_fails() -> None:
    params = BrowserStateParams(
        entity_id="publish-btn", kind="text", after="Published", before="Draft", has_before=True
    )
    forged = _text_facts(before_ok=False, before="Draft", has_before=True)
    evaluation = evaluate_postcondition(
        _bound(PostconditionKind.BROWSER_STATE, params), None, browser_facts=forged, now=1.0
    )
    assert evaluation.outcome is CheckOutcome.FAILED


def test_no_proven_change_fails() -> None:
    params = BrowserStateParams(entity_id="publish-btn", kind="text", after="Published")
    no_change = _text_facts(before_changed=False)
    evaluation = evaluate_postcondition(
        _bound(PostconditionKind.BROWSER_STATE, params), None, browser_facts=no_change, now=1.0
    )
    assert evaluation.outcome is CheckOutcome.FAILED


def test_bridge_reader_delegates_files_to_desktop(tmp_path: Path) -> None:
    target = tmp_path / "result.txt"
    target.write_text("hello", encoding="utf-8")
    desktop = DesktopPostconditionReader(_security(tmp_path))
    bridge = BridgePostconditionReader(
        lambda process_id: (
            {"state": "running", "exit_code": None} if process_id == "proc-1" else None
        ),
        desktop,
    )
    pc = _bound(PostconditionKind.PROCESS_RUNNING, ProcessRunningParams(process_id="proc-1"))
    assert evaluate_postcondition(pc, bridge, now=1.0).outcome is CheckOutcome.PASSED
    file_pc = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=str(target)))
    assert evaluate_postcondition(file_pc, bridge, now=1.0).outcome is CheckOutcome.PASSED
    assert bridge.process_status("proc-missing") is None


def test_find_contradictory_file_state_parent_descendant() -> None:
    # F5 (Codex round 7): the validator grouped by exact normpath
    # only, so file_absent:dir + file_exists:dir/a.txt passed every
    # surface although both cannot hold at once. Parent/descendant
    # pairs now contradict with the same separator-aware semantics
    # the binder uses for suggested-check eviction.
    absent_dir = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="dir"))
    exists_child = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="dir/a.txt"))
    assert find_contradictory_file_state([absent_dir, exists_child]) == (
        absent_dir,
        exists_child,
    )
    assert find_contradictory_file_state([exists_child, absent_dir]) == (
        exists_child,
        absent_dir,
    )
    content_child = _bound(
        PostconditionKind.FILE_CONTENT_MATCHES,
        FileContentMatchesParams(path="dir/a.txt", expected="X", match="exact"),
    )
    assert find_contradictory_file_state([absent_dir, content_child]) is not None
    subdir = _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path="dir/subdir"))
    assert find_contradictory_file_state([absent_dir, subdir]) is not None
    deep = _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path="dir/a/b/c"))
    assert find_contradictory_file_state([absent_dir, deep]) is not None
    # Compatible: a directory can exist while a child is absent, and
    # a regular file at the parent path leaves its (impossible)
    # children absent.
    dir_exists = _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path="dir"))
    absent_child = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="dir/a.txt"))
    assert find_contradictory_file_state([dir_exists, absent_child]) is None
    file_exists_dir = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="dir"))
    assert find_contradictory_file_state([file_exists_dir, absent_child]) is None
    # Siblings and unrelated paths never contradict.
    other = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="other.txt"))
    assert find_contradictory_file_state([absent_dir, other]) is None
    sibling_absent = _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="dir/a"))
    sibling_exists = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="dir/b"))
    assert find_contradictory_file_state([sibling_absent, sibling_exists]) is None


def test_verify_postconditions_cancelled_mid_loop_skips_rest() -> None:
    # F3 (Codex round 7): a cancellation that lands DURING typed
    # verification must not let the tail checks run and the run
    # publish PASSED — the checks after the cancellation are skipped
    # as UNKNOWN, and the whole verification is UNKNOWN.
    import threading

    token = threading.Event()

    class _TokenSettingReader(FakeReader):
        def describe_file(self, path: str) -> FileInfo:
            token.set()
            return super().describe_file(path)

    reader = _TokenSettingReader(
        files={"/tmp/x.txt": FileInfo(exists=True, is_regular_file=True)},
        contents={"/tmp/x.txt": b"written"},
    )
    checks = [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/x.txt")),
        _bound(
            PostconditionKind.FILE_CONTENT_MATCHES,
            FileContentMatchesParams(path="/tmp/x.txt", expected="written", match="exact"),
        ),
    ]
    verification = VerifierRuntime().verify_postconditions(checks, reader, cancelled=token.is_set)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.UNKNOWN
    assert verification.checks[0].passed
    assert not verification.checks[1].passed
    assert "cancelled before this check ran" in verification.checks[1].detail
    # Pre-cancelled: nothing runs at all.
    token.set()
    reader2 = FakeReader(
        files={"/tmp/x.txt": FileInfo(exists=True, is_regular_file=True)},
        contents={"/tmp/x.txt": b"written"},
    )
    verification2 = VerifierRuntime().verify_postconditions(checks, reader2, cancelled=token.is_set)
    assert verification2 is not None
    assert verification2.outcome is VerificationOutcome.UNKNOWN
    assert all(not check.passed for check in verification2.checks)


def test_managed_reader_preserves_scope_under_policy_store_root(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from core.managed_workspace import ManagedWorkspacePool, WorkspaceAccess
    from core.postcondition_binding import suggest_postconditions

    state = tmp_path / ".run" / "file-workspace-state"
    state.mkdir(parents=True, mode=0o700)
    pool = ManagedWorkspacePool(state / "workspaces", protected_root=state)
    try:
        own = pool.for_principal("owner")
        sibling = pool.for_principal("other")
        access = WorkspaceAccess(own, "owner", "session")
        policy = state.parent / "desktop_approvals.json"
        policy.write_text("policy-private")
        security = DesktopPathSecurity(
            home=tmp_path, policy_store_path=policy, protected_paths=(state,)
        )
        agent = SimpleNamespace(
            desktop_security=security,
            _workspace_access=access,
            _workspace_pool=pool,
            user_id="owner",
            session_id="session",
        )
        reader = make_user_postcondition_reader(agent)
        assert isinstance(reader, WorkspaceScopedPostconditionReader)
        target = own.root / "note.txt"
        target.write_bytes(b"\xef\xbf\xbd")
        assert reader.read_file(str(target)) == b"\xef\xbf\xbd"
        assert (
            evaluate_postcondition(
                _bound(
                    PostconditionKind.FILE_CONTENT_MATCHES,
                    FileContentMatchesParams(path=str(target), expected="�", match="exact"),
                ),
                reader,
                now=1.0,
            ).outcome
            is CheckOutcome.PASSED
        )
        # A lossy UTF-8 decode used to make this wrong byte sequence pass.
        target.write_bytes(b"\xff")
        assert (
            evaluate_postcondition(
                _bound(
                    PostconditionKind.FILE_CONTENT_MATCHES,
                    FileContentMatchesParams(path=str(target), expected="�", match="exact"),
                ),
                reader,
                now=1.0,
            ).outcome
            is CheckOutcome.FAILED
        )

        other = sibling.root / "note.txt"
        other.write_text("sibling-private")
        escape = own.root / "escape.txt"
        escape.symlink_to(other)
        credential = own.root / "credentials.json"
        credential.write_text("secret")
        for denied in (other, policy, escape, credential):
            with pytest.raises(PathDeniedError):
                reader.read_file(str(denied))
        with pytest.raises(PathDeniedError):
            DesktopPostconditionReader(security).read_file(str(target))
        # A claimed successful workspace write cannot use a desktop
        # path or a relative/missing result path as substitute evidence.
        host = tmp_path / "host.txt"
        host.write_text("proof")
        for destination in (str(host), str(other), str(policy), str(escape), "note.txt", None):
            dropped: list[str] = []
            assert not suggest_postconditions(
                tool_name="workspace_write",
                args={"path": str(target), "content": "proof"},
                result=ToolResult.success({"path": destination, "existed": True}),
                reader=reader,
                dropped=dropped,
            )
            assert dropped
        for principal, session in (("other", "session"), ("owner", "wrong")):
            assert (
                make_user_postcondition_reader(agent, principal_id=principal, session_id=session)
                is None
            )
    finally:
        pool.close()
