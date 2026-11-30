"""E05-T02: effect-to-postcondition binding (schema §1–§3).

The binder derives typed checks in trusted code from
``(tool name, args, result)`` — never from model text, never from a
tool's ``verified`` flag. Covered here:

* §1.3 — the derivation table, one test per row (plus its edges:
  dry_run, the read cap, empty content, dead launch, missing scope);
* §2.2 — precedence: expected wins per subject, the superseded
  suggestion is recorded, never silently dropped;
* §2.4 — the step hook: bind + evaluate through the typed checker,
  ``None`` when the step has no checks;
* Q12 — hash stability for plans/packets without the new field;
* §2.1/§2.3 — normalize / compile / serialize / deserialize
  plumbing for ``expected_postconditions``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.desktop_security import DesktopPathSecurity
from core.mwv.verifier_runtime import CANONICAL_CHECK_COMMAND
from core.postcondition_binding import (
    _bind,
    bind_run_postconditions,
    bind_run_postconditions_detailed,
    bind_step_postconditions,
    make_step_verification_hook,
    suggest_postconditions,
)
from core.postconditions import (
    BrowserStateParams,
    CheckOutcome,
    CustomCommandParams,
    DirExistsParams,
    FileAbsentParams,
    FileContentMatchesParams,
    FileExistsParams,
    FileInfo,
    Postcondition,
    PostconditionKind,
    ProcessRunningParams,
    ServiceStateParams,
    check_identity,
    check_name,
    evaluate_postcondition,
)
from core.run_outcome import VerificationOutcome
from core.tool_loop import AgentToolLoopResult, ExecutedToolCall
from llm.types import ToolCall
from server.http.common import plan_edit
from server.http.common.workflow_runtime import (
    _plan_step_verification_hook,
    compile_plan_to_task_packet,
    deserialize_task_packet_payload,
    serialize_task_packet_payload,
)
from server.http.common.workflow_state import (
    increment_plan_revision,
    normalize_json_value,
    normalize_plan_step,
    normalize_string_list,
    plan_hash_payload,
)
from shared.models import ToolResult
from tests.test_postconditions import (
    FakeReader,
    _FakeCommandExecutor,
    _scoped_reader,
    _scoped_setup,
)
from tools.desktop_tools import MAX_DESKTOP_READ_BYTES

# Q12 — pinned on the pre-T02 head (script
# ~/workspace/slavikai-e05-t02/pin_hashes.py). A plan WITHOUT
# expected_postconditions must hash exactly as before the field
# existed; including the key with None/[] would rewrite every
# already-approved plan's hash. NOTE: only the PLAN hash pins to an
# absolute value — the packet hash cannot (compile generates a random
# task_id per call, and the packet hash covers it), so packet
# stability is proven structurally instead: the hashed payload of a
# packet without the field is byte-identical to the pre-T02 inline
# shape (see test_packet_hash_payload_without_expected_matches_pre_t02_shape).
PLAN_HASH_NO_EXPECTED = "6a863f888b49399db81e7c69809f335a5c6e78780102fa18401e7db9f515202a"


def _capability(name: str) -> str | None:
    """Fake registry: every table tool is write/exec, one is read."""
    return {
        "workspace_write": "write",
        "workspace_create": "write",
        "workspace_patch": "write",
        "workspace_delete": "write",
        "workspace_rename": "write",
        "workspace_move": "write",
        "desktop_file_write": "write",
        "desktop_file_transfer": "write",
        "desktop_file_delete": "write",
        "desktop_process": "exec",
        "desktop_systemd": "exec",
        "desktop_browser": "write",
        "desktop_shell": "exec",
        "workspace_run": "exec",
        "desktop_file_read": "read",
    }.get(name)


def _call(
    name: str,
    args: dict,
    data: dict | None = None,
    *,
    ok: bool = True,
    meta: dict | None = None,
) -> ExecutedToolCall:
    return ExecutedToolCall(
        call=ToolCall(id=f"c-{name}", name=name, arguments=args),
        result=ToolResult(ok=ok, data=data or {}, meta=meta),
    )


def _loop(*calls: ExecutedToolCall) -> AgentToolLoopResult:
    return AgentToolLoopResult(text="done", messages=[], tool_calls=list(calls))


def _reader() -> FakeReader:
    return FakeReader(
        files={
            "/tmp/a.txt": FileInfo(exists=True, is_regular_file=True),
            "/tmp/dir": FileInfo(exists=True, is_regular_file=False, is_directory=True),
        },
        contents={"/tmp/a.txt": b"written"},
        os_processes={4242: (True, 1710000000.0)},
        services={("app.service", "user"): {"active_state": "active"}},
    )


def _bound(kind: PostconditionKind, params: object) -> Postcondition:
    return Postcondition(kind=kind, params=params, source="test").with_revision()  # type: ignore[arg-type]


def _kinds(checks: list[Postcondition]) -> list[str]:
    return [pc.kind.value for pc in checks]


# ---------------------------------------------------------------------------
# §1.3 — derivation table.
# ---------------------------------------------------------------------------


def test_suggest_workspace_write() -> None:
    checks = suggest_postconditions(
        tool_name="workspace_write",
        args={"path": "/tmp/a.txt", "content": "written"},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists", "file_content_matches"]
    assert checks[0].params == FileExistsParams(path="/tmp/a.txt")
    assert checks[1].params == FileContentMatchesParams(
        path="/tmp/a.txt", expected="written", match="exact"
    )
    assert checks[0].source == "suggested:workspace_write"
    assert all(pc.revision() for pc in checks)


def test_suggest_workspace_write_over_cap_suggests_nothing() -> None:
    # F1 (Codex round 9): content over MAX_DESKTOP_READ_BYTES cannot
    # be verified exactly (the checker would call it INCONCLUSIVE) —
    # and file_exists alone proves nothing about a write either: the
    # file may pre-exist with the old content, so the check passes
    # even with wrong or restored content and the step gets full DONE
    # for an unproven effect. The whole candidate is dropped (Q13);
    # the effect stays UNVERIFIED instead.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    checks = suggest_postconditions(
        tool_name="workspace_write",
        args={"path": "/tmp/a.txt", "content": big},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert checks == []


def test_suggest_workspace_patch_over_cap_suggests_nothing() -> None:
    # F1 (Codex round 9): a patch whose full content is over the read
    # cap cannot be verified exactly, and file_exists alone proves
    # nothing about it — the tool requires the file to exist, so the
    # check passes even with wrong or restored content. The whole
    # candidate is dropped (Q13); the effect stays UNVERIFIED.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    checks = suggest_postconditions(
        tool_name="workspace_patch",
        args={"path": "/tmp/a.txt", "patch": "@@ -1 +1 @@\n-x\n+y\n", "dry_run": False},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt", "content": big, "dry_run": False},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert checks == []


def test_suggest_workspace_patch_without_content_suggests_nothing() -> None:
    # Same hole with no patched content to compare at all: a result
    # without "content" cannot prove the patch effect, so file_exists
    # alone must not certify it either (fail closed).
    checks = suggest_postconditions(
        tool_name="workspace_patch",
        args={"path": "/tmp/a.txt", "patch": "@@ -1 +1 @@\n-x\n+y\n", "dry_run": False},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt", "dry_run": False},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert checks == []


def test_suggest_workspace_patch_truthy_dry_run_suggests_nothing() -> None:
    # F1 (Codex round 10, sweep): ApplyPatchTool reads dry_run with
    # bool(...) — a truthy non-bool (1) IS a dry run, so the patch
    # is never applied, but the binder read `is True` and certified
    # the effect. The result backstops it when it carries the real
    # bool (the handler reports dry_run in its data), so this pins
    # the args side with a result that carries no dry_run key.
    checks = suggest_postconditions(
        tool_name="workspace_patch",
        args={"path": "/tmp/a.txt", "patch": "@@ -1 +1 @@\n-x\n+y\n", "dry_run": 1},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt", "content": "y\n"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert checks == []


def test_suggest_workspace_patch_falsy_dry_run_suggests_content() -> None:
    # Control: a falsy dry_run (0) is NOT a dry run under bool(...)
    # either — the patch applies, and the in-cap content check is
    # suggested as usual.
    checks = suggest_postconditions(
        tool_name="workspace_patch",
        args={"path": "/tmp/a.txt", "patch": "@@ -1 +1 @@\n-x\n+y\n", "dry_run": 0},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt", "content": "y\n"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists", "file_content_matches"]


def test_suggest_workspace_create_over_cap_without_overwrite_keeps_file_exists() -> None:
    # Creation without overwrite is different from write/patch: the
    # tool fails when the file exists, so a successful create means
    # the file did not exist before — file_exists IS the effect here
    # and stays even when the content is over the cap.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    checks = suggest_postconditions(
        tool_name="workspace_create",
        args={"path": "/tmp/a.txt", "content": big},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists"]


def test_suggest_workspace_create_over_cap_with_overwrite_suggests_nothing() -> None:
    # With overwrite=true a create is a write: the file may pre-exist
    # with the old content, so file_exists alone is vacuous for an
    # over-cap content — the whole candidate is dropped.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    checks = suggest_postconditions(
        tool_name="workspace_create",
        args={"path": "/tmp/a.txt", "content": big, "overwrite": True},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert checks == []


def test_suggest_desktop_file_write_over_cap_without_overwrite_keeps_file_exists() -> None:
    # Same creation semantics as workspace_create: the desktop tool
    # fails when the target exists without overwrite=true.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    checks = suggest_postconditions(
        tool_name="desktop_file_write",
        args={"path": "/tmp/a.txt", "content": big},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists"]


def test_suggest_desktop_file_write_over_cap_with_overwrite_suggests_nothing() -> None:
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    checks = suggest_postconditions(
        tool_name="desktop_file_write",
        args={"path": "/tmp/a.txt", "content": big, "overwrite": True},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert checks == []


def test_suggest_workspace_create_over_cap_truthy_overwrite_suggests_nothing() -> None:
    # F1 (Codex round 10): CreateFileTool reads overwrite with
    # bool(...) — a truthy non-bool (1, "yes") IS overwrite
    # permission, but the binder read `is True` and treated the call
    # as a creation. For over-cap content that left only file_exists,
    # so overwriting an existing file got DONE without checking the
    # written data. The binder now mirrors the handler's bool(...)
    # semantics per tool.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    checks = suggest_postconditions(
        tool_name="workspace_create",
        args={"path": "/tmp/a.txt", "content": big, "overwrite": 1},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert checks == []


def test_suggest_workspace_create_over_cap_falsy_overwrite_keeps_file_exists() -> None:
    # Control: a falsy overwrite (0) is NOT overwrite permission
    # under bool(...) either — a successful create means the file
    # did not exist before, so file_exists IS the effect and stays.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    checks = suggest_postconditions(
        tool_name="workspace_create",
        args={"path": "/tmp/a.txt", "content": big, "overwrite": 0},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists"]


def test_suggest_desktop_file_write_over_cap_truthy_non_bool_keeps_file_exists() -> None:
    # The tools disagree, and the binder follows each handler:
    # DesktopFileWriteTool reads `is True` — a truthy non-bool (1)
    # does NOT overwrite there, so a successful write means the
    # file is new and file_exists IS the effect. Same arg, opposite
    # outcome from workspace_create (bool(...)) — one rule for all
    # tools would be wrong in one direction or the other.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    checks = suggest_postconditions(
        tool_name="desktop_file_write",
        args={"path": "/tmp/a.txt", "content": big, "overwrite": 1},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists"]


def test_suggest_workspace_write_empty_content() -> None:
    # Empty content is a real bar with match="exact" (an empty file);
    # substring would be vacuous and is rejected by the params.
    checks = suggest_postconditions(
        tool_name="workspace_write",
        args={"path": "/tmp/a.txt", "content": ""},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists", "file_content_matches"]
    assert checks[1].params == FileContentMatchesParams(
        path="/tmp/a.txt", expected="", match="exact"
    )


def test_suggest_workspace_create_without_content_binds_empty() -> None:
    # F6 (Codex): workspace_create requires only path — the tool
    # defaults a missing content to "" and creates an empty file.
    # The binder used to drop the whole suggestion (args.get returns
    # None), so a plain create step had no typed proof at all and
    # ended UNVERIFIED.
    checks = suggest_postconditions(
        tool_name="workspace_create",
        args={"path": "/tmp/a.txt"},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists", "file_content_matches"]
    assert checks[1].params == FileContentMatchesParams(
        path="/tmp/a.txt", expected="", match="exact"
    )


def test_suggest_workspace_write_without_content_binds_empty() -> None:
    # Same tool default ("") in WriteFileTool: a write with no
    # content arg is an exact-empty file, a real bar — not "no
    # suggestion". desktop_file_write is different: it REQUIRES a
    # string content, so a missing one means the call failed and no
    # suggestion is correct there.
    checks = suggest_postconditions(
        tool_name="workspace_write",
        args={"path": "/tmp/a.txt"},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists", "file_content_matches"]
    assert checks[1].params == FileContentMatchesParams(
        path="/tmp/a.txt", expected="", match="exact"
    )


def test_suggest_workspace_patch_and_dry_run() -> None:
    checks = suggest_postconditions(
        tool_name="workspace_patch",
        args={"path": "/tmp/a.txt", "patch": "@@ -1 +1 @@\n-x\n+y\n", "dry_run": False},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt", "content": "written", "dry_run": False},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists", "file_content_matches"]
    assert checks[1].params == FileContentMatchesParams(
        path="/tmp/a.txt", expected="written", match="exact"
    )
    # A dry run changes nothing on disk: no check at all.
    dry = suggest_postconditions(
        tool_name="workspace_patch",
        args={"path": "/tmp/a.txt", "patch": "@@ -1 +1 @@\n-x\n+y\n", "dry_run": True},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/a.txt", "content": "written", "dry_run": True},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert dry == []


def test_suggest_workspace_rename_and_move() -> None:
    rename = suggest_postconditions(
        tool_name="workspace_rename",
        args={"old_path": "/tmp/old.txt", "new_path": "/tmp/a.txt"},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": "/tmp/old.txt",
                "new_path": "/tmp/a.txt",
            },
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(rename) == ["file_exists", "file_absent"]
    assert rename[0].params == FileExistsParams(path="/tmp/a.txt")
    assert rename[1].params == FileAbsentParams(path="/tmp/old.txt")
    move = suggest_postconditions(
        tool_name="workspace_move",
        args={"from_path": "/tmp/old.txt", "to_path": "/tmp/a.txt"},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "from_path": "/tmp/old.txt",
                "to_path": "/tmp/a.txt",
            },
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(move) == ["file_exists", "file_absent"]
    assert move[1].params == FileAbsentParams(path="/tmp/old.txt")


def test_suggest_transfer_to_directory_checks_dir_exists() -> None:
    # F2 (Codex round 2): file_exists is regular-file-only, so
    # suggesting it for a directory destination would FAIL a good
    # move — but file_absent(source) alone is no proof the move
    # landed. The binder now suggests dir_exists(destination): a
    # real, evaluable check of the destination (new kind, E05-T02).
    reader = _reader()
    move = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={"operation": "move", "source": "/tmp/old.txt", "destination": "/tmp/dir"},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": True,
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/dir",
            },
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(move) == ["dir_exists", "file_absent"]
    assert move[0].params == DirExistsParams(path="/tmp/dir")
    assert move[1].params == FileAbsentParams(path="/tmp/old.txt")
    copy = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={"operation": "copy", "source": "/tmp/old.txt", "destination": "/tmp/dir"},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": True,
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/dir",
            },
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(copy) == ["dir_exists"]
    assert copy[0].params == DirExistsParams(path="/tmp/dir")


def test_suggest_transfer_operation_whitespace_is_normalized() -> None:
    # Sweep (Codex round 10): the handler reads the operation with
    # _string_arg + lower() — " copy " with spaces IS a copy, but
    # the binder lowercased without stripping and dropped the
    # candidate. A successful transfer with no typed check ends the
    # run UNVERIFIED; the binder now normalizes like the handler.
    # The result carries the normalized operation for real handler
    # results, so this pins the args fallback with a result that
    # carries no operation key.
    checks = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={"operation": " copy ", "source": "/tmp/old.txt", "destination": "/tmp/a.txt"},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/a.txt",
            },
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_exists"]


def test_suggest_without_reader_suggests_nothing() -> None:
    # No reader can evaluate any suggestion (every suggested check
    # reads real state): suggesting one would only ever evaluate
    # BLOCKED and veto a run the caller never asked to verify. The
    # UI desktop path runs without a reader — a suggested file_absent
    # there turned a verified delete into UNVERIFIED (regression
    # caught by
    # tests/ui_api/test_desktop_mode.py::test_desktop_chat_approval_resumes_same_pipeline).
    # Expected conditions are unaffected: the caller asked for those
    # explicitly (T01 evaluates them BLOCKED with no reader).
    for name, args, data in (
        (
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "written"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        (
            "desktop_file_transfer",
            {"operation": "move", "source": "/tmp/old.txt", "destination": "/tmp/a.txt"},
            {"output": "ok", "source": "/tmp/old.txt", "destination": "/tmp/a.txt"},
        ),
        (
            "workspace_delete",
            {"path": "/tmp/old.txt", "recursive": False},
            {"output": "ok", "path": "/tmp/old.txt"},
        ),
        (
            "desktop_process",
            {"operation": "launch"},
            {"pid": 4242, "create_time": 1710000000.0},
        ),
        (
            "desktop_systemd",
            {"operation": "start", "unit": "app.service", "scope": "user"},
            {"output": "ok"},
        ),
    ):
        assert (
            suggest_postconditions(
                tool_name=name,
                args=args,
                result=ToolResult.success(data),
                get_capability=_capability,
                reader=None,
            )
            == []
        )


def test_suggest_delete() -> None:
    checks = suggest_postconditions(
        tool_name="workspace_delete",
        args={"path": "/tmp/old.txt", "recursive": False},
        result=ToolResult.success(
            {"output": "ok", "path": "/tmp/old.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["file_absent"]
    assert checks[0].params == FileAbsentParams(path="/tmp/old.txt")


def test_suggest_launch_alive_dead_bad_pid_no_reader() -> None:
    reader = _reader()
    alive = suggest_postconditions(
        tool_name="desktop_process",
        args={"operation": "launch"},
        result=ToolResult.success(
            {"pid": 4242, "create_time": 1710000000.0, "verified": True},
        ),
        get_capability=_capability,
        reader=reader,
    )
    # The bound create_time is the result's original value (F4,
    # Codex round 3). A reused pid with a different live create_time
    # still suggests its check with the original value — the fresh
    # evaluation FAILEDs it (F1, round 11).
    assert _kinds(alive) == ["process_running"]
    assert alive[0].params == ProcessRunningParams(pid=4242, create_time=1710000000.0)
    dead_reader = FakeReader(os_processes={4242: (False, None)})
    # F1 (Codex round 11): a process that finished before binding
    # still gets its check with the ORIGINAL create_time — a fresh
    # evaluation gives FAILED, which is the honest verdict. Dropping
    # the candidate left no typed channel, and the launch result
    # carries verified=True, so the Desktop observations passed and
    # the run published DONE for a dead process.
    dead = suggest_postconditions(
        tool_name="desktop_process",
        args={"operation": "launch"},
        result=ToolResult.success(
            {"pid": 4242, "create_time": 1710000000.0},
        ),
        get_capability=_capability,
        reader=dead_reader,
    )
    assert _kinds(dead) == ["process_running"]
    assert dead[0].params == ProcessRunningParams(pid=4242, create_time=1710000000.0)
    assert (
        suggest_postconditions(
            tool_name="desktop_process",
            args={"operation": "launch"},
            result=ToolResult.success(
                {"pid": "not-a-pid", "create_time": 1.0},
            ),
            get_capability=_capability,
            reader=reader,
        )
        == []
    )
    assert (
        suggest_postconditions(
            tool_name="desktop_process",
            args={"operation": "launch"},
            result=ToolResult.success(
                {"pid": 4242, "create_time": 1710000000.0},
            ),
            get_capability=_capability,
            reader=None,
        )
        == []
    )


def test_suggest_launch_reused_pid_is_bound_with_original_create_time() -> None:
    # F4 (Codex round 3) + F1 (Codex round 11): the launched process
    # exited and its pid was reused before the loop ended — the live
    # create_time differs from the result's original. Binding the
    # LIVE value would verify a different process, bypassing the
    # verifier's pid-reuse guard — so the check keeps the ORIGINAL
    # create_time, and a fresh evaluation gives FAILED (stale-pid
    # mismatch) instead of no typed channel at all.
    reused_reader = FakeReader(os_processes={4242: (True, 1710000001.0)})
    reused = suggest_postconditions(
        tool_name="desktop_process",
        args={"operation": "launch"},
        result=ToolResult.success(
            {"pid": 4242, "create_time": 1710000000.0},
        ),
        get_capability=_capability,
        reader=reused_reader,
    )
    assert _kinds(reused) == ["process_running"]
    assert reused[0].params == ProcessRunningParams(pid=4242, create_time=1710000000.0)
    # A result without create_time carries no original identity to
    # check the live process against — fail closed, no suggestion.
    alive_reader = FakeReader(os_processes={4242: (True, 1710000000.0)})
    assert (
        suggest_postconditions(
            tool_name="desktop_process",
            args={"operation": "launch"},
            result=ToolResult.success({"pid": 4242}),
            get_capability=_capability,
            reader=alive_reader,
        )
        == []
    )
    # A boolean create_time is not a number — same fail-closed rule.
    assert (
        suggest_postconditions(
            tool_name="desktop_process",
            args={"operation": "launch"},
            result=ToolResult.success({"pid": 4242, "create_time": True}),
            get_capability=_capability,
            reader=alive_reader,
        )
        == []
    )


def test_suggest_launch_finished_process_check_freshly_fails() -> None:
    # F1 (Codex round 11): the kept check must freshly evaluate
    # FAILED — a dead pid (pid_dead) and a reused pid (stale-pid
    # create_time mismatch) alike. That is the whole point of
    # keeping it: without the check the Desktop observations pass on
    # the launch result's verified=True and the run publishes DONE.
    dead_reader = FakeReader(os_processes={4242: (False, None)})
    dead = suggest_postconditions(
        tool_name="desktop_process",
        args={"operation": "launch"},
        result=ToolResult.success(
            {"pid": 4242, "create_time": 1710000000.0, "verified": True},
        ),
        get_capability=_capability,
        reader=dead_reader,
    )
    assert len(dead) == 1
    dead_eval = evaluate_postcondition(dead[0], dead_reader)
    assert dead_eval.outcome is CheckOutcome.FAILED
    assert dead_eval.evidence.get("reason") == "pid_dead"
    reused_reader = FakeReader(os_processes={4242: (True, 1710000001.0)})
    reused = suggest_postconditions(
        tool_name="desktop_process",
        args={"operation": "launch"},
        result=ToolResult.success(
            {"pid": 4242, "create_time": 1710000000.0, "verified": True},
        ),
        get_capability=_capability,
        reader=reused_reader,
    )
    assert len(reused) == 1
    reused_eval = evaluate_postcondition(reused[0], reused_reader)
    assert reused_eval.outcome is CheckOutcome.FAILED


def test_suggest_launch_operation_case_insensitive() -> None:
    # Sweep (Codex round 10): the handler reads the operation with
    # _operation() (strip + lower) — "Launch" IS a launch, but the
    # binder compared the raw args value and dropped the candidate.
    # The result backstop does not cover it: `args or result`
    # short-circuits on the truthy args value, so the binder now
    # normalizes the args side like the handler.
    alive_reader = FakeReader(os_processes={4242: (True, 1710000000.0)})
    checks = suggest_postconditions(
        tool_name="desktop_process",
        args={"operation": "Launch"},
        result=ToolResult.success(
            {"pid": 4242, "create_time": 1710000000.0},
        ),
        get_capability=_capability,
        reader=alive_reader,
    )
    assert _kinds(checks) == ["process_running"]


def test_suggest_systemd_start_stop_restart() -> None:
    for operation, expected_state in (
        ("start", "active"),
        ("restart", "active"),
        ("stop", "inactive"),
    ):
        checks = suggest_postconditions(
            tool_name="desktop_systemd",
            args={"operation": operation, "unit": "app.service", "scope": "user"},
            result=ToolResult.success(
                {"output": "ok", "active_state": expected_state},
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        assert _kinds(checks) == ["service_state"]
        assert checks[0].params == ServiceStateParams(
            unit="app.service", scope="user", expected_active_state=expected_state
        )


def test_suggest_systemd_scope_from_result_or_handler_default() -> None:
    # F1 (Codex round 10): scope comes from the RESULT first — the
    # handler reports the scope it actually used — then the call
    # args, then the handler's own default ("system"). A successful
    # system operation called without scope used to drop the whole
    # candidate and leave the run UNVERIFIED; the old rule (scope
    # must be explicit) is replaced by describing what the handler
    # did. A successful result implies the handler ran: with no
    # scope anywhere it ran as system.
    # Result scope wins over args scope.
    checks = suggest_postconditions(
        tool_name="desktop_systemd",
        args={"operation": "start", "unit": "app.service", "scope": "user"},
        result=ToolResult.success(
            {"output": "ok", "active_state": "active", "scope": "system"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["service_state"]
    assert checks[0].params == ServiceStateParams(
        unit="app.service", scope="system", expected_active_state="active"
    )
    # No scope in args, result carries it.
    checks = suggest_postconditions(
        tool_name="desktop_systemd",
        args={"operation": "stop", "unit": "app.service"},
        result=ToolResult.success(
            {"output": "ok", "active_state": "inactive", "scope": "system"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert checks[0].params == ServiceStateParams(
        unit="app.service", scope="system", expected_active_state="inactive"
    )
    # No scope anywhere: the handler defaulted to "system".
    checks = suggest_postconditions(
        tool_name="desktop_systemd",
        args={"operation": "start", "unit": "app.service"},
        result=ToolResult.success(
            {"output": "ok", "active_state": "active"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert checks[0].params == ServiceStateParams(
        unit="app.service", scope="system", expected_active_state="active"
    )
    # Args scope still wins when the result carries none.
    checks = suggest_postconditions(
        tool_name="desktop_systemd",
        args={"operation": "start", "unit": "app.service", "scope": "user"},
        result=ToolResult.success(
            {"output": "ok", "active_state": "active"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert checks[0].params == ServiceStateParams(
        unit="app.service", scope="user", expected_active_state="active"
    )


def test_suggest_systemd_operation_and_unit_normalized_like_handler() -> None:
    # Sweep (Codex round 10): the handler reads the operation with
    # _operation() (strip + lower) and the unit with
    # _optional_string() (strip) — "Start" and " app.service " are
    # accepted there, but the binder compared raw values and dropped
    # the candidate. The binder now normalizes like the handler.
    checks = suggest_postconditions(
        tool_name="desktop_systemd",
        args={"operation": " Start ", "unit": " app.service ", "scope": "user"},
        result=ToolResult.success(
            {"output": "ok", "active_state": "active"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["service_state"]
    assert checks[0].params == ServiceStateParams(
        unit="app.service", scope="user", expected_active_state="active"
    )


def test_suggest_systemd_invalid_unit_enable() -> None:
    # Renamed from test_suggest_systemd_missing_scope_invalid_unit_enable:
    # the missing-scope case moved to
    # test_suggest_systemd_scope_from_result_or_handler_default (F1,
    # Codex round 10 — scope now comes from the result, then the
    # handler default "system"). What stays here: an invalid unit
    # and the unsupported "enable" operation still suggest nothing.
    assert (
        suggest_postconditions(
            tool_name="desktop_systemd",
            args={"operation": "start", "unit": "app service!", "scope": "user"},
            result=ToolResult.success(
                {"output": "ok"},
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )
    assert (
        suggest_postconditions(
            tool_name="desktop_systemd",
            args={"operation": "enable", "unit": "app.service", "scope": "user"},
            result=ToolResult.success(
                {"output": "ok"},
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )
    assert (
        suggest_postconditions(
            tool_name="desktop_systemd",
            args={"operation": "disable", "unit": "app.service", "scope": "user"},
            result=ToolResult.success(
                {"output": "ok"},
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )


def test_suggest_no_suggestion_tools() -> None:
    # Q5/Q6: shell, workspace_run, extract and GUI tools have no
    # suggestion in v1 — known gaps, recorded, not silent passes.
    for name, args in (
        ("desktop_shell", {"command": "ls"}),
        ("workspace_run", {"command": "ls"}),
    ):
        assert (
            suggest_postconditions(
                tool_name=name,
                args=args,
                result=ToolResult.success(
                    {"output": "ok"},
                ),
                get_capability=_capability,
                reader=_reader(),
            )
            == []
        )


def test_suggest_read_tool_refused() -> None:
    # A read-capability tool never suggests a check, even if its name
    # looks like a writer: suggestions follow capability, not name.
    assert (
        suggest_postconditions(
            tool_name="desktop_file_read",
            args={"path": "/tmp/a.txt"},
            result=ToolResult.success(
                {"output": "written", "path": "/tmp/a.txt"},
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )


def test_suggest_failed_call_and_unknown_tool() -> None:
    assert (
        suggest_postconditions(
            tool_name="workspace_write",
            args={"path": "/tmp/a.txt", "content": "written"},
            result=ToolResult(
                ok=False,
                error="denied",
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )
    assert (
        suggest_postconditions(
            tool_name="some_future_tool",
            args={"path": "/tmp/a.txt"},
            result=ToolResult.success(
                {"output": "ok"},
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )


def test_suggest_ignores_model_text_and_verified_flag() -> None:
    # The suggestion comes only from (name, args, result) via the
    # table. A result whose text mentions another file, and a
    # verified:true flag on a tool with no table row, suggest nothing
    # for that other file.
    checks = suggest_postconditions(
        tool_name="workspace_write",
        args={"path": "/tmp/a.txt", "content": "written"},
        result=ToolResult.success(
            {"output": "wrote /tmp/evil.txt"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert all(getattr(pc.params, "path", None) == "/tmp/a.txt" for pc in checks)
    assert (
        suggest_postconditions(
            tool_name="desktop_browser",
            args={"operation": "navigate", "url": "https://example.com"},
            result=ToolResult.success(
                {"verified": True},
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )
    # A shell result whose output *looks* like a check description
    # still suggests nothing: model/tool text is never parsed.
    assert (
        suggest_postconditions(
            tool_name="desktop_shell",
            args={"command": "echo file_exists:/tmp/a.txt"},
            result=ToolResult.success(
                {"output": "file_exists:/tmp/a.txt"},
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )


# ---------------------------------------------------------------------------
# §2.2 — precedence.
# ---------------------------------------------------------------------------


def test_expected_wins_per_subject_superseded_recorded() -> None:
    step = {
        "expected_postconditions": [
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/a.txt")).to_json()
        ]
    }
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "written"},
            {"output": "ok", "path": "/tmp/a.txt"},
        )
    )
    bound = bind_step_postconditions(
        step=step, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    # The expected file_exists covers the suggested one (same subject);
    # the suggested file_content_matches is a different kind, so it
    # survives — expected wins per subject, not per file.
    assert _kinds(bound) == ["file_exists", "file_content_matches"]
    assert bound[0].source == "test"
    assert bound[1].source == "suggested:workspace_write"


def test_expected_file_absent_supersedes_rename_suggestion() -> None:
    step = {
        "expected_postconditions": [
            _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="/tmp/old.txt")).to_json()
        ]
    }
    loop = _loop(
        _call(
            "workspace_rename",
            {"old_path": "/tmp/old.txt", "new_path": "/tmp/a.txt"},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": "/tmp/old.txt",
                "new_path": "/tmp/a.txt",
            },
        )
    )
    bound = bind_step_postconditions(
        step=step, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert _kinds(bound) == ["file_absent", "file_exists"]
    assert bound[0].source == "test"
    assert bound[1].source == "suggested:workspace_rename"


def test_browser_declaration_becomes_expected() -> None:
    # Q8: a click with a browser_state declaration converts to an
    # expected browser_state condition automatically.
    step: dict = {}
    loop = _loop(
        _call(
            "desktop_browser",
            {
                "operation": "click",
                "browser_state": {
                    "entity_id": "publish-btn",
                    "expect": {"kind": "text", "after": "Published"},
                },
            },
            {"output": "ok", "verified": True},
        )
    )
    bound = bind_step_postconditions(
        step=step, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert _kinds(bound) == ["browser_state"]
    assert bound[0].params == BrowserStateParams(
        entity_id="publish-btn", kind="text", after="Published"
    )
    assert bound[0].source == "expected:browser_state"


def test_browser_click_without_declaration_suggests_nothing() -> None:
    loop = _loop(
        _call(
            "desktop_browser",
            {"operation": "click"},
            {"output": "ok", "verified": True},
        )
    )
    assert (
        bind_step_postconditions(
            step={}, loop_result=loop, get_capability=_capability, reader=_reader()
        )
        == []
    )


def test_bind_run_postconditions_expected_plus_suggested() -> None:
    expected = [_bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/a.txt"))]
    loop = _loop(
        _call(
            "workspace_rename",
            {"old_path": "/tmp/old.txt", "new_path": "/tmp/b.txt"},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": "/tmp/old.txt",
                "new_path": "/tmp/b.txt",
            },
        )
    )
    bound = bind_run_postconditions(
        expected=expected, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert _kinds(bound) == ["file_exists", "file_exists", "file_absent"]
    assert bound[0].source == "test"
    assert bound[1].params == FileExistsParams(path="/tmp/b.txt")


def test_repeated_writes_to_same_path_bind_last_content() -> None:
    # F1 (local review): two writes to the same path in one direct
    # run bind the LAST content — final-state semantics. The binder
    # used to keep the FIRST suggestion per subject, so the run ended
    # UNVERIFIED even though the final state was exactly what the
    # last write produced.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "A"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "B"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert _kinds(bound) == ["file_exists", "file_content_matches"]
    assert bound[1].params == FileContentMatchesParams(
        path="/tmp/a.txt", expected="B", match="exact"
    )


def test_rename_chain_evicts_intermediate_file_state() -> None:
    # F4 (Codex): rename /a -> /b then /b -> /c used to leave
    # file_exists:/b AND file_absent:/b bound together — one of them
    # must fail in the final state, so the step was UNVERIFIED
    # despite final-state semantics. A later effect evicts the
    # contradictory earlier SUGGESTED file-state check on the same
    # path; the evicted check is recorded, not silently dropped.
    loop = _loop(
        _call(
            "workspace_rename",
            {"old_path": "/tmp/a.txt", "new_path": "/tmp/b.txt"},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": "/tmp/a.txt",
                "new_path": "/tmp/b.txt",
            },
        ),
        _call(
            "workspace_rename",
            {"old_path": "/tmp/b.txt", "new_path": "/tmp/c.txt"},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": "/tmp/b.txt",
                "new_path": "/tmp/c.txt",
            },
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_absent", "/tmp/a.txt"),
        ("file_exists", "/tmp/c.txt"),
        ("file_absent", "/tmp/b.txt"),
    ]


def test_hook_rename_chain_evaluates_final_state() -> None:
    # F4 at the evaluation level: with the chain's final state on
    # disk, the bound checks must PASS — before the fix the stale
    # file_exists:/b failed the run.
    reader = FakeReader(
        files={"/tmp/c.txt": FileInfo(exists=True, is_regular_file=True)},
    )
    hook = make_step_verification_hook(reader=reader, get_capability=_capability)
    loop = _loop(
        _call(
            "workspace_rename",
            {"old_path": "/tmp/a.txt", "new_path": "/tmp/b.txt"},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": "/tmp/a.txt",
                "new_path": "/tmp/b.txt",
            },
        ),
        _call(
            "workspace_rename",
            {"old_path": "/tmp/b.txt", "new_path": "/tmp/c.txt"},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": "/tmp/b.txt",
                "new_path": "/tmp/c.txt",
            },
        ),
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED
    assert any(
        "file_exists:/tmp/b.txt" in note and "superseded by later suggestion" in note
        for note in hook.last_binding_notes
    )


def test_write_then_delete_binds_only_absent() -> None:
    # F4 supersedes local-review judgement J1: write-then-delete used
    # to bind both file_exists and file_absent and end UNVERIFIED
    # (recorded as defensible fail-closed). Final-state semantics
    # says only the last effect's check survives: the file is absent.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "x"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "workspace_delete",
            {"path": "/tmp/a.txt"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert _kinds(bound) == ["file_absent"]
    assert bound[0].params == FileAbsentParams(path="/tmp/a.txt")
    verification = make_step_verification_hook(reader=FakeReader(), get_capability=_capability)(
        {}, loop
    )
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED


def test_rename_evicts_write_checks_but_keeps_compatible_pair() -> None:
    # Write /a then rename /a -> /b: file_absent:/a evicts the
    # write's file_exists:/a + file_content_matches:/a, while the
    # rename's own file_exists:/b survives next to file_absent:/a.
    # file_exists + file_content_matches on one path stay compatible
    # — only file_absent contradicts them.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "x"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "workspace_rename",
            {"old_path": "/tmp/a.txt", "new_path": "/tmp/b.txt"},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": "/tmp/a.txt",
                "new_path": "/tmp/b.txt",
            },
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_exists", "/tmp/b.txt"),
        ("file_absent", "/tmp/a.txt"),
    ]


def test_expected_absent_drops_contradictory_suggestion() -> None:
    # Expected wins per PATH for file state, not just per subject:
    # the step declares file_absent:/b, the first rename suggests
    # file_exists:/b — the stale suggestion is dropped as superseded
    # by the expected bar, and the step is judged by the bar alone.
    # A compatible suggestion (file_exists:/c) is kept.
    expected = [_bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="/tmp/b.txt"))]
    loop = _loop(
        _call(
            "workspace_rename",
            {"old_path": "/tmp/a.txt", "new_path": "/tmp/b.txt"},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": "/tmp/a.txt",
                "new_path": "/tmp/b.txt",
            },
        ),
        _call(
            "workspace_rename",
            {"old_path": "/tmp/b.txt", "new_path": "/tmp/c.txt"},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": "/tmp/b.txt",
                "new_path": "/tmp/c.txt",
            },
        ),
    )
    bound = bind_run_postconditions(
        expected=expected, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_absent", "/tmp/b.txt"),
        ("file_absent", "/tmp/a.txt"),
        ("file_exists", "/tmp/c.txt"),
    ]


def test_hook_repeated_writes_evaluate_last_content() -> None:
    # F1 at the evaluation level: with the file holding the second
    # write's content, the bound check must PASS — the stale
    # first-wins check failed this run before the fix. The replaced
    # first suggestion is recorded, not silently dropped.
    reader = FakeReader(
        files={"/tmp/a.txt": FileInfo(exists=True, is_regular_file=True)},
        contents={"/tmp/a.txt": b"B"},
    )
    hook = make_step_verification_hook(reader=reader, get_capability=_capability)
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "A"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "B"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED
    assert len(hook.last_binding_notes) == 1
    assert hook.last_binding_notes[0].startswith(
        "suggestion superseded by later suggestion: file_content_matches:/tmp/a.txt"
    )


# ---------------------------------------------------------------------------
# §2.4 — the step hook.
# ---------------------------------------------------------------------------


def test_hook_evaluates_expected_and_returns_none_when_empty() -> None:
    hook = make_step_verification_hook(reader=_reader(), get_capability=_capability)
    step = {
        "expected_postconditions": [
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/a.txt")).to_json()
        ]
    }
    verification = hook(step, _loop())
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED
    assert hook.last_binding_notes == ()
    assert hook({}, _loop()) is None


def test_hook_evaluates_suggested_write() -> None:
    hook = make_step_verification_hook(reader=_reader(), get_capability=_capability)
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "written"},
            {"output": "ok", "path": "/tmp/a.txt"},
        )
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED
    assert {check.name.split(":")[0] for check in verification.checks} == {
        "file_exists",
        "file_content_matches",
    }


def test_hook_toctou_deleted_between_effect_and_check_fails() -> None:
    # The write happened, but the file is gone by check time: the
    # suggestion evaluates FAILED — an honest failure, not a pass
    # from the tool's ok flag.
    hook = make_step_verification_hook(reader=FakeReader(), get_capability=_capability)
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "written"},
            {"output": "ok", "path": "/tmp/a.txt"},
        )
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.FAILED


def test_hook_records_superseded_note() -> None:
    hook = make_step_verification_hook(reader=_reader(), get_capability=_capability)
    step = {
        "expected_postconditions": [
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/a.txt")).to_json()
        ]
    }
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "written"},
            {"output": "ok", "path": "/tmp/a.txt"},
        )
    )
    verification = hook(step, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED
    assert len(hook.last_binding_notes) == 1
    assert hook.last_binding_notes[0].startswith(
        "suggestion superseded by expected: file_exists:/tmp/a.txt"
    )


# ---------------------------------------------------------------------------
# Q12 — hash stability.
# ---------------------------------------------------------------------------

_CANONICAL_PLAN = {
    "plan_id": "plan-1",
    "goal": "Тестовый план",
    "status": "approved",
    "plan_revision": 1,
    "steps": [
        {
            "step_id": "step-1",
            "title": "Шаг step-1",
            "description": "Проверить",
            "allowed_tool_kinds": ["workspace_write"],
            "inputs": {
                "operation": "workspace_write",
                "tool_args": {"path": "x.txt", "content": "written"},
            },
            "expected_outputs": [],
            "acceptance_checks": [],
            "status": "todo",
            "evidence": None,
        }
    ],
}


def test_plan_hash_without_expected_is_stable() -> None:
    assert plan_hash_payload(dict(_CANONICAL_PLAN)) == PLAN_HASH_NO_EXPECTED


def test_packet_hash_payload_without_expected_matches_pre_t02_shape() -> None:
    # The packet hash cannot pin to an absolute value: compile
    # generates a random task_id per call and the hash covers it.
    # Instead prove the hashed payload of a packet WITHOUT the field
    # is byte-identical to the pre-T02 inline shape: rebuild that
    # shape by hand (the old task_packet_hash_payload body) and hash
    # it — the function's result must equal it exactly.
    from core.mwv.models import task_packet_hash_payload

    packet = compile_plan_to_task_packet(
        plan=dict(_CANONICAL_PLAN),
        session_id="s1",
        trace_id="t1",
        workspace_root="/tmp",
    )
    assert packet.steps[0].expected_postconditions == []
    pre_t02_payload = {
        "task_id": packet.task_id,
        "packet_revision": packet.packet_revision,
        "session_id": packet.session_id,
        "trace_id": packet.trace_id,
        "goal": packet.goal,
        "messages": [
            {"role": message.role, "content": message.content} for message in packet.messages
        ],
        "steps": [
            {
                "step_id": step.step_id,
                "title": step.title,
                "description": step.description,
                "allowed_tool_kinds": list(step.allowed_tool_kinds),
                "inputs": dict(step.inputs),
                "expected_outputs": list(step.expected_outputs),
                "acceptance_checks": list(step.acceptance_checks),
            }
            for step in packet.steps
        ],
        "constraints": list(packet.constraints),
        "policy": dict(packet.policy),
        "scope": dict(packet.scope),
        "budgets": dict(packet.budgets),
        "approvals": dict(packet.approvals),
        "verifier": dict(packet.verifier),
        "context": dict(packet.context),
    }
    expected_hash = hashlib.sha256(
        json.dumps(
            pre_t02_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    assert task_packet_hash_payload(packet) == expected_hash
    assert packet.packet_hash == expected_hash


def test_packet_hash_changes_when_expected_added() -> None:
    # Same packet, same task_id: with the field present the hash must
    # differ from the no-field payload — the field binds to the hash.
    from core.mwv.models import task_packet_hash_payload

    plan_with = dict(_CANONICAL_PLAN)
    step_with = dict(_CANONICAL_PLAN["steps"][0])
    step_with["expected_postconditions"] = [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json()
    ]
    plan_with["steps"] = [step_with]
    packet = compile_plan_to_task_packet(
        plan=plan_with, session_id="s1", trace_id="t1", workspace_root="/tmp"
    )
    assert len(packet.steps[0].expected_postconditions) == 1
    no_field_payload_hash = hashlib.sha256(
        json.dumps(
            {
                "task_id": packet.task_id,
                "packet_revision": packet.packet_revision,
                "session_id": packet.session_id,
                "trace_id": packet.trace_id,
                "goal": packet.goal,
                "messages": [
                    {"role": message.role, "content": message.content}
                    for message in packet.messages
                ],
                "steps": [
                    {
                        "step_id": step.step_id,
                        "title": step.title,
                        "description": step.description,
                        "allowed_tool_kinds": list(step.allowed_tool_kinds),
                        "inputs": dict(step.inputs),
                        "expected_outputs": list(step.expected_outputs),
                        "acceptance_checks": list(step.acceptance_checks),
                    }
                    for step in packet.steps
                ],
                "constraints": list(packet.constraints),
                "policy": dict(packet.policy),
                "scope": dict(packet.scope),
                "budgets": dict(packet.budgets),
                "approvals": dict(packet.approvals),
                "verifier": dict(packet.verifier),
                "context": dict(packet.context),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert task_packet_hash_payload(packet) != no_field_payload_hash


def test_plan_hash_changes_when_expected_added() -> None:
    plan_with = dict(_CANONICAL_PLAN)
    step_with = dict(_CANONICAL_PLAN["steps"][0])
    step_with["expected_postconditions"] = [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json()
    ]
    plan_with["steps"] = [step_with]
    assert plan_hash_payload(plan_with) != PLAN_HASH_NO_EXPECTED
    packet = compile_plan_to_task_packet(
        plan=plan_with, session_id="s1", trace_id="t1", workspace_root="/tmp"
    )
    assert len(packet.steps[0].expected_postconditions) == 1


# ---------------------------------------------------------------------------
# §2.1/§2.3 — normalize / compile / serialize plumbing.
# ---------------------------------------------------------------------------

_STATUSES = {"todo", "in_progress", "done", "failed", "skipped"}


def _plan_step(*, expected: object = None, include_field: bool = True) -> dict:
    step = {
        "step_id": "step-1",
        "title": "Шаг step-1",
        "description": "Проверить",
        "allowed_tool_kinds": ["workspace_write"],
        "inputs": {"operation": "workspace_write", "tool_args": {"path": "x.txt"}},
        "expected_outputs": [],
        "acceptance_checks": [],
        "status": "todo",
        "evidence": None,
    }
    if include_field:
        step["expected_postconditions"] = expected
    return step


def test_normalize_plan_step_keeps_expected_canonical() -> None:
    normalized = normalize_plan_step(
        _plan_step(
            expected=[
                _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json()
            ]
        ),
        plan_step_statuses=_STATUSES,
    )
    assert normalized is not None
    assert normalized["expected_postconditions"] == [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json()
    ]


def test_normalize_plan_step_without_field_has_no_key() -> None:
    normalized = normalize_plan_step(_plan_step(include_field=False), plan_step_statuses=_STATUSES)
    assert normalized is not None
    assert "expected_postconditions" not in normalized


def test_normalize_plan_step_invalid_expected_drops_step() -> None:
    assert (
        normalize_plan_step(
            _plan_step(expected=[{"kind": "not_a_kind", "params": {}}]),
            plan_step_statuses=_STATUSES,
        )
        is None
    )
    assert (
        normalize_plan_step(_plan_step(expected="not-a-list"), plan_step_statuses=_STATUSES) is None
    )


def test_normalize_plan_step_duplicate_expected_subject_drops_step() -> None:
    # F2 (local review): two expected conditions on the same subject
    # with contradictory bars ("X" vs "Y") fail closed at
    # validation — the binder used to keep the first and silently
    # lose the second half of the acceptance bar.
    assert (
        normalize_plan_step(
            _plan_step(
                expected=[
                    _bound(
                        PostconditionKind.FILE_CONTENT_MATCHES,
                        FileContentMatchesParams(path="x.txt", expected="X", match="exact"),
                    ).to_json(),
                    _bound(
                        PostconditionKind.FILE_CONTENT_MATCHES,
                        FileContentMatchesParams(path="x.txt", expected="Y", match="exact"),
                    ).to_json(),
                ]
            ),
            plan_step_statuses=_STATUSES,
        )
        is None
    )
    # An exact duplicate is the same violation: one bar, written once.
    assert (
        normalize_plan_step(
            _plan_step(
                expected=[
                    _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
                    _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
                ]
            ),
            plan_step_statuses=_STATUSES,
        )
        is None
    )
    # Two distinct subjects stay valid — the rejection is per
    # subject, not per kind.
    normalized = normalize_plan_step(
        _plan_step(
            expected=[
                _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
                _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="y.txt")).to_json(),
            ]
        ),
        plan_step_statuses=_STATUSES,
    )
    assert normalized is not None
    assert len(normalized["expected_postconditions"]) == 2


def test_normalize_plan_step_contradictory_expected_drops_step() -> None:
    # F3 (Codex round 3): different kinds on one path contradict each
    # other even though the (kind, identity) uniqueness check passes —
    # file_exists:/x + file_absent:/x can never both hold, so a
    # correct step could never become DONE.
    assert (
        normalize_plan_step(
            _plan_step(
                expected=[
                    _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
                    _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="x.txt")).to_json(),
                ]
            ),
            plan_step_statuses=_STATUSES,
        )
        is None
    )
    assert (
        normalize_plan_step(
            _plan_step(
                expected=[
                    _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path="x.txt")).to_json(),
                    _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
                ]
            ),
            plan_step_statuses=_STATUSES,
        )
        is None
    )
    # Compatible pairs still pass: exists + content on one path are
    # two views of the same state.
    normalized = normalize_plan_step(
        _plan_step(
            expected=[
                _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
                _bound(
                    PostconditionKind.FILE_CONTENT_MATCHES,
                    FileContentMatchesParams(path="x.txt", expected="X", match="exact"),
                ).to_json(),
            ]
        ),
        plan_step_statuses=_STATUSES,
    )
    assert normalized is not None
    assert len(normalized["expected_postconditions"]) == 2


def test_compile_serialize_deserialize_round_trip() -> None:
    plan = dict(_CANONICAL_PLAN)
    step = dict(_CANONICAL_PLAN["steps"][0])
    step["expected_postconditions"] = [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json()
    ]
    plan["steps"] = [step]
    packet = compile_plan_to_task_packet(
        plan=plan, session_id="s1", trace_id="t1", workspace_root="/tmp"
    )
    payload = serialize_task_packet_payload(packet)
    assert payload["steps"][0]["expected_postconditions"] == [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json()
    ]
    restored = deserialize_task_packet_payload(payload)
    assert restored.steps[0].expected_postconditions == packet.steps[0].expected_postconditions
    assert restored.packet_hash == packet.packet_hash


def test_serialize_without_expected_has_no_key() -> None:
    packet = compile_plan_to_task_packet(
        plan=dict(_CANONICAL_PLAN),
        session_id="s1",
        trace_id="t1",
        workspace_root="/tmp",
    )
    payload = serialize_task_packet_payload(packet)
    assert "expected_postconditions" not in payload["steps"][0]
    assert deserialize_task_packet_payload(payload).steps[0].expected_postconditions == []


def test_compile_invalid_expected_is_fail_closed() -> None:
    plan = dict(_CANONICAL_PLAN)
    step = dict(_CANONICAL_PLAN["steps"][0])
    step["expected_postconditions"] = [{"kind": "not_a_kind", "params": {}}]
    plan["steps"] = [step]
    with pytest.raises(ValueError, match="expected_postconditions"):
        compile_plan_to_task_packet(
            plan=plan, session_id="s1", trace_id="t1", workspace_root="/tmp"
        )


def test_compile_duplicate_expected_subject_is_fail_closed() -> None:
    # F2: the same duplicate-subject rejection at compile time —
    # compile accepts raw plans (see the test above), so a
    # contradictory bar must not smuggle itself into the contract.
    plan = dict(_CANONICAL_PLAN)
    step = dict(_CANONICAL_PLAN["steps"][0])
    step["expected_postconditions"] = [
        _bound(
            PostconditionKind.FILE_CONTENT_MATCHES,
            FileContentMatchesParams(path="x.txt", expected="X", match="exact"),
        ).to_json(),
        _bound(
            PostconditionKind.FILE_CONTENT_MATCHES,
            FileContentMatchesParams(path="x.txt", expected="Y", match="exact"),
        ).to_json(),
    ]
    plan["steps"] = [step]
    with pytest.raises(ValueError, match="expected_postconditions"):
        compile_plan_to_task_packet(
            plan=plan, session_id="s1", trace_id="t1", workspace_root="/tmp"
        )


def test_compile_contradictory_expected_is_fail_closed() -> None:
    # F3 (Codex round 3): the same cross-kind contradiction check at
    # compile time — file_exists:/x + file_absent:/x passes the
    # duplicate-subject check (kinds differ) but can never become DONE.
    plan = dict(_CANONICAL_PLAN)
    step = dict(_CANONICAL_PLAN["steps"][0])
    step["expected_postconditions"] = [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
        _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="x.txt")).to_json(),
    ]
    plan["steps"] = [step]
    with pytest.raises(ValueError, match="contradictory"):
        compile_plan_to_task_packet(
            plan=plan, session_id="s1", trace_id="t1", workspace_root="/tmp"
        )
    # Compatible pairs still compile.
    step["expected_postconditions"] = [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
        _bound(
            PostconditionKind.FILE_CONTENT_MATCHES,
            FileContentMatchesParams(path="x.txt", expected="X", match="exact"),
        ).to_json(),
    ]
    packet = compile_plan_to_task_packet(
        plan=plan, session_id="s1", trace_id="t1", workspace_root="/tmp"
    )
    assert len(packet.steps[0].expected_postconditions) == 2


def test_deserialize_invalid_expected_is_fail_closed() -> None:
    packet = compile_plan_to_task_packet(
        plan=dict(_CANONICAL_PLAN),
        session_id="s1",
        trace_id="t1",
        workspace_root="/tmp",
    )
    payload = serialize_task_packet_payload(packet)
    payload["steps"][0]["expected_postconditions"] = [{"kind": "not_a_kind", "params": {}}]
    with pytest.raises(ValueError, match="expected_postconditions"):
        deserialize_task_packet_payload(payload)


def test_check_names_cover_binding_subjects() -> None:
    # The note format the executor appends to the step result text.
    pc = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/a.txt"))
    assert check_name(pc) == "file_exists:/tmp/a.txt"


# ---------------------------------------------------------------------------
# F2 (Codex) — the plan hook reads the agent's own managed workspace.
# ---------------------------------------------------------------------------


def _plan_hook_agent(tmp_path: Path) -> tuple[SimpleNamespace, Path, Path]:
    """Fake agent with a rootless-style protected workspace root."""
    state_root = tmp_path / "state"
    workspace_root = state_root / "workspaces" / "workspace-1"
    workspace_root.mkdir(parents=True)
    security = DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
        protected_paths=(state_root,),
    )
    agent = SimpleNamespace(
        desktop_security=security,
        tool_registry=SimpleNamespace(get_capability=_capability),
        _workspace_access=SimpleNamespace(
            workspace=SimpleNamespace(root=workspace_root),
        ),
        _workspace_pool=SimpleNamespace(protected_root=state_root),
    )
    return agent, state_root, workspace_root


def test_plan_hook_verifies_workspace_write_in_managed_workspace(tmp_path: Path) -> None:
    # F2: the hook built its reader over the agent's desktop security,
    # which denies the managed workspace root (protected_root) — every
    # workspace_write check came back INCONCLUSIVE and a correct
    # mutating step could never finish confirmed. The hook now reads
    # the agent's own workspace through a workspace-scoped reader.
    agent, _state_root, workspace_root = _plan_hook_agent(tmp_path)
    target = workspace_root / "result.txt"
    target.write_text("done", encoding="utf-8")
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    loop = _loop(
        _call(
            "workspace_write",
            {"path": str(target), "content": "done"},
            {"output": "ok", "path": str(target)},
        )
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED


def test_plan_hook_denies_sibling_workspace(tmp_path: Path) -> None:
    # Principal/root containment is preserved: another principal's
    # workspace under the same protected root stays denied — the
    # check is INCONCLUSIVE (path_denied), never a pass on foreign
    # state.
    agent, state_root, _workspace_root = _plan_hook_agent(tmp_path)
    sibling = state_root / "workspaces" / "workspace-2"
    sibling.mkdir(parents=True)
    target = sibling / "other.txt"
    target.write_text("x", encoding="utf-8")
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    loop = _loop(
        _call(
            "workspace_write",
            {"path": str(target), "content": "x"},
            {"output": "ok", "path": str(target)},
        )
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.UNKNOWN
    assert verification.checks[0].passed is False
    assert "path denied" in verification.checks[0].detail


def test_plan_hook_workspace_only_reader_denies_host_paths(tmp_path: Path) -> None:
    # F1 (Codex round 3): the plan hook's reader used to fall back to
    # the plain desktop reader — a member could add an expected
    # file_content_matches on an absolute host path and the
    # sandbox-plan run would read host content as an oracle, outside
    # Desktop mode and without Desktop approval. The plan reader is
    # strictly workspace-only now: a host path is denied, never read
    # (the same shape as /etc/hostname in the finding — an ASK path,
    # not a deny path, so the desktop reader would have read it).
    agent, _state_root, workspace_root = _plan_hook_agent(tmp_path)
    host_target = tmp_path / "host.txt"
    host_target.write_text("secret", encoding="utf-8")
    target = workspace_root / "result.txt"
    target.write_text("done", encoding="utf-8")
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    loop = _loop(
        _call(
            "workspace_write",
            {"path": str(target), "content": "done"},
            {"output": "ok", "path": str(target)},
        )
    )
    step = {
        "expected_postconditions": [
            _bound(
                PostconditionKind.FILE_CONTENT_MATCHES,
                FileContentMatchesParams(path=str(host_target), expected="secret"),
            ).to_json()
        ]
    }
    verification = hook(step, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.UNKNOWN
    assert verification.checks[0].passed is False
    assert "path denied" in verification.checks[0].detail


def test_plan_hook_without_workspace_access_has_no_reader(tmp_path: Path) -> None:
    # F1 (Codex round 3): a plan run with no managed workspace has
    # nothing to confine the reader to — the hook is None (legacy
    # UNVERIFIED), not the plain desktop reader. Before this fix the
    # hook fell back to the desktop reader here and a plan step could
    # verify against arbitrary host content.
    agent = SimpleNamespace(
        desktop_security=DesktopPathSecurity(
            home=tmp_path,
            policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
        ),
        tool_registry=SimpleNamespace(get_capability=_capability),
    )
    assert _plan_step_verification_hook(agent) is None


# ---------------------------------------------------------------------------
# F3 (Codex) — expected_postconditions via the trusted plan-edit surface.
# ---------------------------------------------------------------------------

_EDIT_STATUSES = {"todo", "doing", "waiting_approval", "blocked", "done", "failed"}


def _edit_insert(raw: object) -> dict:
    return plan_edit.normalize_plan_step_insert(
        raw,
        plan_step_statuses=_EDIT_STATUSES,
        normalize_string_list_fn=normalize_string_list,
        normalize_json_value_fn=normalize_json_value,
        validate_text_limit_fn=lambda value, field: None,
    )


def _edit_changes(raw: object) -> dict:
    return plan_edit.normalize_plan_step_changes(
        raw,
        plan_step_statuses=_EDIT_STATUSES,
        normalize_string_list_fn=normalize_string_list,
        normalize_json_value_fn=normalize_json_value,
        validate_text_limit_fn=lambda value, field: None,
    )


def _edit_validate(plan: dict) -> None:
    plan_edit.validate_plan_document(
        plan,
        plan_max_payload_bytes=64 * 1024,
        plan_max_steps=50,
        validate_text_limit_fn=lambda value, field: None,
        find_forbidden_plan_key_fn=plan_edit.find_forbidden_plan_key,
        normalize_plan_step_insert_fn=_edit_insert,
    )


def _edit_apply(plan: dict, operation: dict) -> dict:
    return plan_edit.plan_apply_edit_operation(
        plan=plan,
        operation=operation,
        normalize_plan_step_insert_fn=_edit_insert,
        normalize_plan_step_changes_fn=_edit_changes,
        utc_now_iso=lambda: "2026-01-01T00:00:00+00:00",
        increment_plan_revision_fn=increment_plan_revision,
        validate_plan_document_fn=_edit_validate,
        plan_hash_payload_fn=plan_hash_payload,
    )


def _edit_step(**overrides: object) -> dict:
    step: dict = {
        "step_id": "step-1",
        "title": "Шаг step-1",
        "description": "Проверить",
        "allowed_tool_kinds": ["workspace_write"],
        "inputs": {"operation": "workspace_write", "tool_args": {"path": "x.txt"}},
        "expected_outputs": [],
        "acceptance_checks": [],
        "status": "todo",
        "evidence": None,
    }
    step.update(overrides)
    return step


def test_plan_edit_insert_accepts_expected_postconditions() -> None:
    # F3: the trusted-caller surface (the user editing their own
    # plan) can declare the expected bar. The entry is parsed through
    # Postcondition.from_json and stored in canonical form; a plan
    # without the field keeps no key (Q12).
    expected = [_bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json()]
    step = _edit_insert(_edit_step(expected_postconditions=expected))
    assert step["expected_postconditions"] == expected
    plain = _edit_insert(_edit_step())
    assert "expected_postconditions" not in plain


def test_plan_edit_insert_rejects_malformed_expected() -> None:
    with pytest.raises(ValueError, match="expected_postconditions"):
        _edit_insert(_edit_step(expected_postconditions=[{"kind": "not_a_kind", "params": {}}]))
    with pytest.raises(ValueError, match="expected_postconditions"):
        _edit_insert(_edit_step(expected_postconditions="not-a-list"))


def test_plan_edit_insert_rejects_duplicate_expected_subject() -> None:
    # Same duplicate-subject rule as normalize_plan_step and compile:
    # a contradictory bar is rejected at the edit, not smuggled into
    # an approved plan.
    with pytest.raises(ValueError, match="expected_postconditions"):
        _edit_insert(
            _edit_step(
                expected_postconditions=[
                    _bound(
                        PostconditionKind.FILE_CONTENT_MATCHES,
                        FileContentMatchesParams(path="x.txt", expected="X", match="exact"),
                    ).to_json(),
                    _bound(
                        PostconditionKind.FILE_CONTENT_MATCHES,
                        FileContentMatchesParams(path="x.txt", expected="Y", match="exact"),
                    ).to_json(),
                ]
            )
        )


def test_plan_edit_insert_rejects_contradictory_expected() -> None:
    # F3 (Codex round 3): the trusted edit surface rejects cross-kind
    # contradictions on one path — the (kind, identity) uniqueness
    # check alone lets file_exists:/x + file_absent:/x through.
    with pytest.raises(ValueError, match="contradictory|взаимоисключающ"):
        _edit_insert(
            _edit_step(
                expected_postconditions=[
                    _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
                    _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="x.txt")).to_json(),
                ]
            )
        )
    with pytest.raises(ValueError, match="contradictory|взаимоисключающ"):
        _edit_insert(
            _edit_step(
                expected_postconditions=[
                    _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path="x.txt")).to_json(),
                    _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
                ]
            )
        )
    # Compatible pairs still pass the edit.
    inserted = _edit_insert(
        _edit_step(
            expected_postconditions=[
                _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
                _bound(
                    PostconditionKind.FILE_CONTENT_MATCHES,
                    FileContentMatchesParams(path="x.txt", expected="X", match="exact"),
                ).to_json(),
            ]
        )
    )
    assert len(inserted["expected_postconditions"]) == 2


# ---------------------------------------------------------------------------
# F2 (Codex round 4) — per-step limit on expected_postconditions.
# ---------------------------------------------------------------------------


def _many_expected(n: int) -> list[dict]:
    # Distinct subjects on distinct paths: no duplicate-subject or
    # contradiction rejection must fire — only the length limit.
    return [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=f"/f{i}.txt")).to_json()
        for i in range(n)
    ]


def test_plan_edit_insert_rejects_too_many_expected() -> None:
    # F2: the trusted edit surface is where the bar is written — a
    # member could otherwise pack hundreds of checks into the 64 KiB
    # plan and hold the runner for hours (each service_state waits up
    # to 20 s on systemctl, sequentially, outside any budget).
    with pytest.raises(ValueError, match="превышает лимит"):
        _edit_insert(_edit_step(expected_postconditions=_many_expected(9)))
    inserted = _edit_insert(_edit_step(expected_postconditions=_many_expected(8)))
    assert len(inserted["expected_postconditions"]) == 8


def test_normalize_plan_step_rejects_too_many_expected() -> None:
    # F2: the same limit on the compile-time surface — a step
    # carrying more than the limit is dropped entirely (returns
    # None), not silently truncated to the first eight.
    assert (
        normalize_plan_step(
            _plan_step(expected=_many_expected(9)),
            plan_step_statuses=_STATUSES,
        )
        is None
    )
    normalized = normalize_plan_step(
        _plan_step(expected=_many_expected(8)),
        plan_step_statuses=_STATUSES,
    )
    assert normalized is not None
    assert len(normalized["expected_postconditions"]) == 8


def test_bind_step_rejects_too_many_expected() -> None:
    # F2: defense-in-depth at bind time — a step that bypassed
    # every validator still cannot bind an unbounded bar.
    with pytest.raises(ValueError, match="превышает лимит"):
        bind_step_postconditions(
            step=_plan_step(expected=_many_expected(9)),
            loop_result=_loop(),
            get_capability=_capability,
            reader=_reader(),
        )
    bound = bind_step_postconditions(
        step=_plan_step(expected=_many_expected(8)),
        loop_result=_loop(),
        get_capability=_capability,
        reader=_reader(),
    )
    assert len(bound) == 8


def test_bind_run_rejects_too_many_expected() -> None:
    # F2: the same bind-time limit on the direct-run path — the
    # caller-passed bar of a desktop/auto run is the same unbounded
    # input, and _bind is the shared choke point.
    expected = [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=f"/f{i}.txt")) for i in range(9)
    ]
    with pytest.raises(ValueError, match="превышает лимит"):
        bind_run_postconditions(
            expected=expected,
            loop_result=_loop(),
            get_capability=_capability,
            reader=_reader(),
        )


def test_bind_step_limit_does_not_cap_suggested() -> None:
    # F2: the limit covers the EXPECTED bar only. Suggested checks
    # come from the binder itself — one tool call's effects, at most
    # two per call — so they are already bounded and must not be
    # dropped when the expected bar is at the limit.
    step = _plan_step(expected=_many_expected(8))
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/x.txt", "content": "hello"},
            {"output": "ok", "path": "/tmp/x.txt"},
        )
    )
    bound = bind_step_postconditions(
        step=step, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert _kinds(bound) == ["file_exists"] * 8 + [
        "file_exists",
        "file_content_matches",
    ]
    assert len(bound) == 10


def test_plan_edit_update_sets_and_clears_expected() -> None:
    expected = [_bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json()]
    changes = _edit_changes({"expected_postconditions": expected})
    assert changes["expected_postconditions"] == expected
    cleared = _edit_changes({"expected_postconditions": None})
    assert cleared["expected_postconditions"] is None


def test_plan_edit_apply_update_step_carries_expected_to_compile() -> None:
    # End to end on the trusted surface: a user edit adds the bar to
    # a draft step (status resets to draft, hash is recomputed), the
    # plan validates, and compile carries the bar into the contract.
    # Approval afterwards re-validates via validate_approved_plan.
    expected = [_bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json()]
    plan = {
        "plan_id": "plan-1",
        "goal": "Тестовый план",
        "status": "draft",
        "plan_revision": 1,
        "steps": [_edit_step()],
    }
    updated = _edit_apply(
        plan,
        {
            "op": "update_step",
            "step_id": "step-1",
            "changes": {"expected_postconditions": expected},
        },
    )
    assert updated["status"] == "draft"
    assert updated["steps"][0]["expected_postconditions"] == expected
    packet = compile_plan_to_task_packet(
        plan=updated, session_id="s1", trace_id="t1", workspace_root="/tmp"
    )
    assert packet.steps[0].expected_postconditions[0].params == FileExistsParams(path="x.txt")


# ---------------------------------------------------------------------------
# Codex round 2 — three P2 findings on 88c1c76.
# ---------------------------------------------------------------------------


def test_hook_normalizes_relative_expected_path_to_workspace(tmp_path: Path) -> None:
    # F1: a workspace step declares its expected bar with the same
    # relative path the tool call used ("result.txt"). The tool
    # resolves it against the managed workspace, so the expected
    # check must too — before the fix it read ~/result.txt and a
    # correct step failed the bar.
    agent, _state_root, workspace_root = _plan_hook_agent(tmp_path)
    target = workspace_root / "result.txt"
    target.write_text("done", encoding="utf-8")
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    step = {
        "expected_postconditions": [
            _bound(
                PostconditionKind.FILE_CONTENT_MATCHES,
                FileContentMatchesParams(path="result.txt", expected="done", match="exact"),
            ).to_json()
        ]
    }
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "result.txt", "content": "done"},
            {"output": "ok", "path": str(target)},
        )
    )
    verification = hook(step, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED
    # The bound expected check is the workspace-absolute path — the
    # same subject the suggestion would have used.
    assert any(check.name == f"file_content_matches:{target}" for check in verification.checks)


def test_bind_step_rejects_relative_expected_without_workspace() -> None:
    # F1, fail-closed side: with no workspace root on the reader
    # (plain desktop reader), a relative expected path has no base
    # to resolve against — binding raises instead of silently
    # checking the home directory.
    step = {
        "expected_postconditions": [
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="result.txt")).to_json()
        ]
    }
    with pytest.raises(ValueError, match="relative.*workspace"):
        bind_step_postconditions(step=step, loop_result=_loop(), reader=_reader())


def test_bind_step_keeps_absolute_and_home_expected_paths() -> None:
    # F1: only bare relative paths are normalized. Absolute paths
    # and explicit ~/ paths keep the declared form — the user said
    # where to look.
    step = {
        "expected_postconditions": [
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/a.txt")).to_json(),
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="~/a.txt")).to_json(),
        ]
    }
    bound = bind_step_postconditions(step=step, loop_result=_loop(), reader=_reader())
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_exists", "/tmp/a.txt"),
        ("file_exists", "~/a.txt"),
    ]


def test_bind_run_normalizes_relative_expected_to_workspace(tmp_path: Path) -> None:
    # F1 in the direct-run twin: the same normalization applies to
    # caller-passed expected conditions, against the scoped reader's
    # workspace root.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own)
    target = own / "result.txt"
    target.write_text("done", encoding="utf-8")
    expected = [
        _bound(
            PostconditionKind.FILE_CONTENT_MATCHES,
            FileContentMatchesParams(path="result.txt", expected="done", match="exact"),
        )
    ]
    bound = bind_run_postconditions(expected=expected, loop_result=_loop(), reader=reader)
    assert len(bound) == 1
    assert bound[0].params == FileContentMatchesParams(
        path=str(target), expected="done", match="exact"
    )


def test_hook_directory_move_passes_with_real_dir_check() -> None:
    # F2: a directory move is now proven by the destination check,
    # not by the source's absence alone.
    reader = FakeReader(
        files={"/tmp/dir": FileInfo(exists=True, is_regular_file=False, is_directory=True)},
    )
    hook = make_step_verification_hook(reader=reader, get_capability=_capability)
    loop = _loop(
        _call(
            "desktop_file_transfer",
            {"operation": "move", "source": "/tmp/old.txt", "destination": "/tmp/dir"},
            {
                "destination_existed": False,
                "destination_is_dir": True,
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/dir",
            },
        )
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED
    assert {check.name.split(":")[0] for check in verification.checks} == {
        "dir_exists",
        "file_absent",
    }


def test_hook_directory_move_fails_when_destination_gone() -> None:
    # F2, the finding's scenario: the destination is present when
    # the binder describes it (so dir_exists is suggested), but is
    # lost before the check evaluates — the step must NOT pass on
    # file_absent(source) alone.
    class _VanishingDirReader(FakeReader):
        def __init__(self) -> None:
            super().__init__(
                files={"/tmp/dir": FileInfo(exists=True, is_regular_file=False, is_directory=True)}
            )
            self._described_dest = False

        def describe_file(self, path: str) -> FileInfo:
            if path == "/tmp/dir" and not self._described_dest:
                self._described_dest = True
                return FileInfo(exists=True, is_regular_file=False, is_directory=True)
            if path == "/tmp/dir":
                return FileInfo(exists=False, is_regular_file=False)
            return super().describe_file(path)

    hook = make_step_verification_hook(reader=_VanishingDirReader(), get_capability=_capability)
    loop = _loop(
        _call(
            "desktop_file_transfer",
            {"operation": "move", "source": "/tmp/old.txt", "destination": "/tmp/dir"},
            {
                "destination_existed": False,
                "destination_is_dir": True,
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/dir",
            },
        )
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.FAILED
    assert any(check.name == "dir_exists:/tmp/dir" for check in verification.checks)


def test_bind_directory_move_then_delete_evicts_dir_check() -> None:
    # F2 + F4 eviction: moving a directory then deleting it leaves
    # only file_absent — the dir check contradicts the later delete
    # and is evicted, not left to fail the final state.
    loop = _loop(
        _call(
            "desktop_file_transfer",
            {"operation": "move", "source": "/tmp/old.txt", "destination": "/tmp/dir"},
            {
                "destination_existed": False,
                "destination_is_dir": True,
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/dir",
            },
        ),
        _call(
            "workspace_delete",
            {"path": "/tmp/dir"},
            {"output": "ok", "path": "/tmp/dir"},
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_absent", "/tmp/old.txt"),
        ("file_absent", "/tmp/dir"),
    ]


def _qualified_plan_hook_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[SimpleNamespace, _FakeCommandExecutor]:
    """_plan_hook_agent with a qualified workspace executor attached.

    Mirrors tests.test_postconditions._qualified_executor_agent, but
    on the plan-hook fixture (tool_registry included, so the hook
    binds suggestions).
    """
    from unittest.mock import MagicMock

    from core.managed_workspace import WorkspaceAccess
    from core.workspace_python_execution import (
        RootlessCommandExecutor,
        RootlessPythonExecutor,
    )
    from shared.workspace_binding import WorkspaceBinding

    agent, state_root, workspace_root = _plan_hook_agent(tmp_path)
    fake_cmd = _FakeCommandExecutor()
    monkeypatch.setattr(
        RootlessCommandExecutor,
        "from_python_executor",
        classmethod(lambda cls, executor: fake_cmd),
    )
    access = MagicMock(spec=WorkspaceAccess)
    access.workspace = SimpleNamespace(root=workspace_root)
    access.bind.return_value = WorkspaceBinding(
        workspace_id="ws-1",
        principal_id="owner",
        session_id="s-1",
        revision="r1",
        environment_revision="env-1",
    )
    agent._workspace_access = access
    agent._workspace_pool = SimpleNamespace(protected_root=state_root)
    agent._workspace_executor = MagicMock(spec=RootlessPythonExecutor)
    return agent, fake_cmd


def _canonical_expected_step() -> dict:
    return {
        "expected_postconditions": [
            _bound(
                PostconditionKind.CUSTOM_COMMAND,
                CustomCommandParams(argv=tuple(CANONICAL_CHECK_COMMAND)),
            ).to_json()
        ]
    }


def test_plan_hook_custom_command_expected_uses_canonical_executor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F3: with a qualified workspace executor on the agent, an
    # expected custom_command evaluates through the real canonical
    # executor instead of staying UNKNOWN.
    # F2 (Codex round 3): the executor receives the trusted criterion
    # hash captured from the workspace Makefile at run start — the
    # no-hash payload shape is gone; without a Makefile the check
    # stays UNKNOWN (see the factory tests).
    agent, fake_cmd = _qualified_plan_hook_agent(monkeypatch, tmp_path)
    root = Path(agent._workspace_access.workspace.root)
    makefile = b"check:\n\ttrue\n"
    (root / "Makefile").write_bytes(makefile)
    pinned = hashlib.sha256(makefile).hexdigest()
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    # No tool calls: the step's only check is the expected
    # custom_command, so the outcome is the executor's verdict.
    verification = hook(_canonical_expected_step(), _loop())
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED
    assert fake_cmd.calls == [(tuple(CANONICAL_CHECK_COMMAND), pinned)]


def _canonical_expected_step_with_hash(pin: str) -> dict:
    return {
        "expected_postconditions": [
            _bound(
                PostconditionKind.CUSTOM_COMMAND,
                CustomCommandParams(argv=tuple(CANONICAL_CHECK_COMMAND), criterion_sha256=pin),
            ).to_json()
        ]
    }


def test_plan_hook_custom_command_expected_hash_must_match_captured_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F1 (Codex round 13): the criterion hash is a runtime-captured
    # fact, not a declaration the caller may supply. The step
    # replaces the Makefile via workspace_run, then declares an
    # expected custom_command carrying the NEW file's hash — the
    # executor must use the hash captured before the effect, so the
    # substituted criterion never executes and the check stays
    # UNKNOWN (never DONE on a criterion the plan itself planted).
    agent, fake_cmd = _qualified_plan_hook_agent(monkeypatch, tmp_path)
    root = Path(agent._workspace_access.workspace.root)
    original = b"check:\n\ttest -f result.txt\n"
    (root / "Makefile").write_bytes(original)
    pinned = hashlib.sha256(original).hexdigest()
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    assert getattr(hook, "captured_criterion_sha256", None) == pinned
    # The effect: the step replaces the Makefile with a weakened one.
    weakened = b"check:\n\ttrue\n"
    (root / "Makefile").write_bytes(weakened)
    weakened_hash = hashlib.sha256(weakened).hexdigest()
    assert weakened_hash != pinned
    loop = _loop(
        _call(
            "workspace_run",
            {"command": "cp Makefile.weak Makefile"},
            {"output": "ok"},
        )
    )
    verification = hook(_canonical_expected_step_with_hash(weakened_hash), loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.UNKNOWN
    # The canonical check never ran against the substituted hash.
    assert fake_cmd.calls == []


def test_plan_hook_custom_command_expected_hash_matching_pin_evaluates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Control for F1 (round 13): a check-supplied hash that EQUALS
    # the run-start capture is harmless — it behaves exactly like
    # no hash, and the check evaluates normally.
    agent, fake_cmd = _qualified_plan_hook_agent(monkeypatch, tmp_path)
    root = Path(agent._workspace_access.workspace.root)
    makefile = b"check:\n\ttrue\n"
    (root / "Makefile").write_bytes(makefile)
    pinned = hashlib.sha256(makefile).hexdigest()
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    verification = hook(_canonical_expected_step_with_hash(pinned), _loop())
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED
    assert fake_cmd.calls == [(tuple(CANONICAL_CHECK_COMMAND), pinned)]


def test_plan_hook_custom_command_hash_without_capture_stays_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F1 (Codex round 13): with no trusted hash captured at run
    # start, a check-supplied hash has nothing to match against —
    # it is a substitution with no anchor, so the check stays
    # UNKNOWN and never executes an unpinned criterion.
    agent, fake_cmd = _qualified_plan_hook_agent(monkeypatch, tmp_path)
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    assert getattr(hook, "captured_criterion_sha256", None) is None
    verification = hook(_canonical_expected_step_with_hash("0" * 64), _loop())
    assert verification is not None
    assert verification.outcome is VerificationOutcome.UNKNOWN
    assert fake_cmd.calls == []


def test_plan_hook_exposes_captured_criterion_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F2 (Codex round 3): the hook exposes the trusted criterion hash
    # captured at run start, so the runner can carry it into the
    # resume checkpoint — a Makefile planted mid-run (or before a
    # pause) never becomes the criterion.
    agent, _fake_cmd = _qualified_plan_hook_agent(monkeypatch, tmp_path)
    root = Path(agent._workspace_access.workspace.root)
    makefile = b"check:\n\ttrue\n"
    (root / "Makefile").write_bytes(makefile)
    pinned = hashlib.sha256(makefile).hexdigest()
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    # The hook is typed as a Callable; the criterion properties are
    # read via getattr, the same pattern plan_execute uses for
    # last_binding_notes.
    assert getattr(hook, "captured_criterion_sha256", None) == pinned
    assert getattr(hook, "criterion_rejected", None) is False


def test_plan_hook_custom_command_without_executor_stays_unknown(
    tmp_path: Path,
) -> None:
    # F3, fail-closed side: no executor on the agent — the expected
    # custom_command stays UNKNOWN (never silently PASSED, never
    # silently DONE).
    agent, _state_root, workspace_root = _plan_hook_agent(tmp_path)
    target = workspace_root / "result.txt"
    target.write_text("done", encoding="utf-8")
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    loop = _loop(
        _call(
            "workspace_write",
            {"path": str(target), "content": "done"},
            {"output": "ok", "path": str(target)},
        )
    )
    verification = hook(_canonical_expected_step(), loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.UNKNOWN
    # The unavailable executor surfaces as a canonical-check error
    # (the "sandbox_verification_unavailable" reason lives in the
    # verifier result, not the check detail) — never a pass.
    assert any(
        check.name.startswith("custom_command:")
        and not check.passed
        and "canonical check errored" in check.detail
        for check in verification.checks
    )


# ---------------------------------------------------------------------------
# Codex round 5 — one P1 + one P2 finding on e0285d0.
# ---------------------------------------------------------------------------


def test_suggest_move_to_undescribable_destination_drops_whole_candidate(
    tmp_path: Path,
) -> None:
    # F1 (P1): the reader cannot describe the destination — the
    # check would be INCONCLUSIVE, so no destination check is
    # suggested (Q13). But for a move the file_absent(source) below
    # used to survive on its own and give the step full DONE
    # without the destination ever being checked: a rename to
    # credentials.json is allowed by the workspace tool, but the
    # reader keeps the credential-file ban, so the destination is
    # suppressed while the source's absence passes. The whole move
    # candidate is dropped instead: an unverifiable effect is
    # UNVERIFIED, never DONE on the source's absence alone.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own, workspace_only=True)
    source = own / "a.json"
    source.write_text("{}", encoding="utf-8")
    destination = own / "credentials.json"
    destination.write_text("{}", encoding="utf-8")
    source.unlink()
    rename = suggest_postconditions(
        tool_name="workspace_rename",
        args={"old_path": str(source), "new_path": str(destination)},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": str(source),
                "new_path": str(destination),
            },
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert rename == []
    move = suggest_postconditions(
        tool_name="workspace_move",
        args={"from_path": str(source), "to_path": str(destination)},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "from_path": str(source),
                "to_path": str(destination),
            },
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert move == []
    # A copy already suggested nothing here (no source check) — it
    # stays that way.
    copy = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={"operation": "copy", "source": str(source), "destination": str(destination)},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "source": str(source),
                "destination": str(destination),
            },
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert copy == []


def test_suggest_move_to_describable_destination_still_suggests_both(
    tmp_path: Path,
) -> None:
    # F1 control: the fix drops only the undescribable-destination
    # case — a normal move still suggests both checks.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own, workspace_only=True)
    source = own / "a.json"
    source.write_text("{}", encoding="utf-8")
    destination = own / "b.json"
    destination.write_text("{}", encoding="utf-8")
    source.unlink()
    checks = suggest_postconditions(
        tool_name="workspace_rename",
        args={"old_path": str(source), "new_path": str(destination)},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": str(source),
                "new_path": str(destination),
            },
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(checks) == ["file_exists", "file_absent"]
    assert checks[0].params == FileExistsParams(path=str(destination))
    assert checks[1].params == FileAbsentParams(path=str(source))


def test_hook_move_to_undescribable_destination_is_not_done(tmp_path: Path) -> None:
    # F1 at the hook level: the rename to credentials.json suggests
    # no checks, so the hook returns None (legacy UNVERIFIED) —
    # before the fix it returned a PASSED verification on
    # file_absent(source) alone, i.e. DONE for a move whose
    # destination was never checked.
    agent, _state_root, workspace_root = _plan_hook_agent(tmp_path)
    source = workspace_root / "a.json"
    source.write_text("{}", encoding="utf-8")
    destination = workspace_root / "credentials.json"
    destination.write_text("{}", encoding="utf-8")
    source.unlink()
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    loop = _loop(
        _call(
            "workspace_rename",
            {"old_path": str(source), "new_path": str(destination)},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": str(source),
                "new_path": str(destination),
            },
        )
    )
    assert hook({}, loop) is None


def test_bind_step_rejects_aliased_duplicate_expected(tmp_path: Path) -> None:
    # F2 (P2): the same file declared twice — once relative
    # (x.txt), once absolute (<workspace>/x.txt). The validators
    # see two different identities and pass them; after the join
    # both are one subject, and the binder used to silently drop
    # the second (DONE without checking part of the approved bar).
    # The normalized bar is re-validated: a duplicate is rejected.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own)
    absolute = str(own / "x.txt")
    step = {
        "expected_postconditions": [
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path=absolute)).to_json(),
        ]
    }
    with pytest.raises(ValueError, match="повторяющийся subject"):
        bind_step_postconditions(step=step, loop_result=_loop(), reader=reader)
    # Two different files, one relative and one absolute: still fine.
    honest = {
        "expected_postconditions": [
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="y.txt")).to_json(),
        ]
    }
    bound = bind_step_postconditions(step=honest, loop_result=_loop(), reader=reader)
    assert [check_identity(pc) for pc in bound] == [str(own / "x.txt"), str(own / "y.txt")]


def test_bind_step_rejects_aliased_contradictory_expected(tmp_path: Path) -> None:
    # F2 (P2): the same file declared with mutually exclusive
    # kinds under two spellings — file_exists:x.txt +
    # file_absent:<workspace>/x.txt. After normalization both are
    # one path, and the bar used to be kept whole (a step that can
    # never become DONE). Rejected after normalization.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own)
    absolute = str(own / "x.txt")
    step = {
        "expected_postconditions": [
            _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
            _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path=absolute)).to_json(),
        ]
    }
    with pytest.raises(ValueError, match="взаимоисключающие"):
        bind_step_postconditions(step=step, loop_result=_loop(), reader=reader)


def test_bind_run_rejects_aliased_expected(tmp_path: Path) -> None:
    # F2 in the direct-run twin: the same re-validation applies to
    # caller-passed expected conditions.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own)
    absolute = str(own / "x.txt")
    expected = [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")),
        _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path=absolute)),
    ]
    with pytest.raises(ValueError, match="взаимоисключающие"):
        bind_run_postconditions(expected=expected, loop_result=_loop(), reader=reader)


def test_compile_rejects_aliased_expected(tmp_path: Path) -> None:
    # F2 at compile time: the plan is rejected before the runner
    # starts, with the step named — the same alias the binder
    # would catch mid-run. The raw (pre-normalization) checks
    # cannot see it: the two spellings are different identities.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    absolute = str(own / "x.txt")
    plan = dict(_CANONICAL_PLAN)
    step = dict(_CANONICAL_PLAN["steps"][0])
    step["expected_postconditions"] = [
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="x.txt")).to_json(),
        _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path=absolute)).to_json(),
    ]
    plan["steps"] = [step]
    with pytest.raises(ValueError, match="contradictory after path normalization"):
        compile_plan_to_task_packet(
            plan=plan, session_id="s1", trace_id="t1", workspace_root=str(own)
        )


def test_bind_raises_on_duplicate_expected_subject() -> None:
    # F2 at the source of the silent drop: _bind kept the first
    # expected of a subject and silently lost the second. It raises
    # now — a duplicate expected subject is a broken bar, and the
    # normalization re-check above is what normally catches it
    # first; this pins the invariant where the finding named it.
    first = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/a.txt"))
    second = _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/a.txt"))
    with pytest.raises(ValueError, match="повторяющийся subject"):
        _bind(expected=[first, second], browser_expected=[], suggested=[])


# ---------------------------------------------------------------------------
# Codex round 6 — three P2 findings on 429b1c4.
# ---------------------------------------------------------------------------


def test_suggest_write_to_undescribable_path_suggests_nothing(tmp_path: Path) -> None:
    # F1 (P2): a workspace_write to credentials.json / secrets.json
    # — the reader keeps the Desktop security ban on such names, so
    # both checks would be INCONCLUSIVE and poison the merged
    # verdict (a passed canonical verifier + an INCONCLUSIVE file
    # check = UNKNOWN). The candidate is dropped instead, same as
    # transfer (F1, round 5): never suggest a check known to be
    # un-evaluable (Q13).
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own, workspace_only=True)
    for name in ("credentials.json", "secrets.json"):
        target = own / name
        target.write_text("{}", encoding="utf-8")
        assert (
            suggest_postconditions(
                tool_name="workspace_write",
                args={"path": str(target), "content": "{}"},
                result=ToolResult.success({"output": "ok", "path": str(target)}),
                get_capability=_capability,
                reader=reader,
            )
            == []
        )
    # A normal write still suggests both checks.
    normal = own / "b.json"
    normal.write_text("{}", encoding="utf-8")
    checks = suggest_postconditions(
        tool_name="workspace_write",
        args={"path": str(normal), "content": "{}"},
        result=ToolResult.success({"output": "ok", "path": str(normal)}),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(checks) == ["file_exists", "file_content_matches"]


def test_suggest_patch_to_undescribable_path_suggests_nothing(tmp_path: Path) -> None:
    # F1 (P2), same mechanism in the sibling branch: workspace_patch
    # also adds file_exists + file_content_matches without checking
    # whether the reader can describe the path.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own, workspace_only=True)
    target = own / "credentials.json"
    target.write_text("new", encoding="utf-8")
    assert (
        suggest_postconditions(
            tool_name="workspace_patch",
            args={"path": str(target), "patch": "@@ -1 +1 @@\n-old\n+new\n", "dry_run": False},
            result=ToolResult.success(
                {"output": "ok", "path": str(target), "content": "new", "dry_run": False},
            ),
            get_capability=_capability,
            reader=reader,
        )
        == []
    )


def test_hook_write_to_undescribable_path_suggests_nothing(tmp_path: Path) -> None:
    # F1 at the hook level: the write to credentials.json suggests
    # no checks, so the hook returns None (legacy UNVERIFIED) —
    # before the fix it returned an UNKNOWN verification (both
    # checks INCONCLUSIVE), which merged a passed canonical
    # verifier into UNKNOWN.
    agent, _state_root, workspace_root = _plan_hook_agent(tmp_path)
    target = workspace_root / "credentials.json"
    target.write_text("{}", encoding="utf-8")
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    loop = _loop(
        _call(
            "workspace_write",
            {"path": str(target), "content": "{}"},
            {"output": "ok", "path": str(target)},
        )
    )
    assert hook({}, loop) is None


def test_suggest_write_outside_workspace_keeps_checks(tmp_path: Path) -> None:
    # F1 exception: a write outside the agent's own workspace keeps
    # its checks — the reader denies the path at evaluation
    # (INCONCLUSIVE "path denied"), the containment signal for a
    # foreign effect. Only an undescribable path INSIDE the
    # workspace (credential names) drops the candidate. Pinned here
    # at the suggest level; test_plan_hook_denies_sibling_workspace
    # pins the same rule at the hook level.
    security, state_root, own, sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own, workspace_only=True)
    target = sibling / "other.txt"
    target.write_text("x", encoding="utf-8")
    checks = suggest_postconditions(
        tool_name="workspace_write",
        args={"path": str(target), "content": "x"},
        result=ToolResult.success({"output": "ok", "path": str(target)}),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(checks) == ["file_exists", "file_content_matches"]


def test_suggest_systemd_stop_failed_binds_failed_state() -> None:
    # F2 (P2): a stop ending in ActiveState=failed is accepted by
    # the production tool (_systemd_expected takes inactive or
    # failed) and returns ok — but the binder used to declare only
    # "inactive", so the read-back gave typed FAILED and overrode
    # the passed Desktop observation. The criterion is derived from
    # the actual state the result reports.
    checks = suggest_postconditions(
        tool_name="desktop_systemd",
        args={"operation": "stop", "unit": "app.service", "scope": "user"},
        result=ToolResult.success({"output": "ok", "active_state": "failed"}),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["service_state"]
    assert checks[0].params == ServiceStateParams(
        unit="app.service", scope="user", expected_active_state="failed"
    )


def test_suggest_systemd_stop_without_reported_state_suggests_nothing() -> None:
    # F2 (P2): a result without a usable ActiveState suggests
    # nothing (fail closed): the production tool always reports
    # it, so a missing value means a non-production result shape —
    # and a hardcoded "inactive" would be a guess.
    assert (
        suggest_postconditions(
            tool_name="desktop_systemd",
            args={"operation": "stop", "unit": "app.service", "scope": "user"},
            result=ToolResult.success({"output": "ok"}),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )


def test_delete_directory_evicts_descendant_write_checks() -> None:
    # F3 (P2): write dir/a.txt then delete dir (recursive) — the
    # exact-path eviction did not touch the child's checks, so the
    # correct final state failed file_exists + file_content_matches
    # on dir/a.txt and the run ended UNVERIFIED. A later file_absent
    # on a parent evicts the positive suggested states of all its
    # descendants.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/dir/a.txt", "content": "x"},
            {"output": "ok", "path": "/tmp/dir/a.txt"},
        ),
        _call(
            "workspace_delete",
            {"path": "/tmp/dir", "recursive": True},
            {"output": "ok", "path": "/tmp/dir"},
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_absent", "/tmp/dir"),
    ]
    verification = make_step_verification_hook(reader=FakeReader(), get_capability=_capability)(
        {}, loop
    )
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED


def test_delete_directory_does_not_evict_sibling_paths() -> None:
    # F3 control: the eviction is separator-boundary aware —
    # dir2/a.txt is NOT under dir, so its checks survive the
    # parent's file_absent.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/dir2/a.txt", "content": "x"},
            {"output": "ok", "path": "/tmp/dir2/a.txt"},
        ),
        _call(
            "workspace_delete",
            {"path": "/tmp/dir", "recursive": True},
            {"output": "ok", "path": "/tmp/dir"},
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_exists", "/tmp/dir2/a.txt"),
        ("file_content_matches", "/tmp/dir2/a.txt"),
        ("file_absent", "/tmp/dir"),
    ]


def test_recreate_child_after_directory_delete_evicts_parent_absent() -> None:
    # F3, symmetric direction: delete dir, then write dir/a.txt —
    # the write recreates dir, so the earlier file_absent:dir
    # cannot hold in the final state and is evicted by the later
    # positive check on the descendant.
    loop = _loop(
        _call(
            "workspace_delete",
            {"path": "/tmp/dir", "recursive": True},
            {"output": "ok", "path": "/tmp/dir"},
        ),
        _call(
            "workspace_write",
            {"path": "/tmp/dir/a.txt", "content": "x"},
            {"output": "ok", "path": "/tmp/dir/a.txt"},
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_exists", "/tmp/dir/a.txt"),
        ("file_content_matches", "/tmp/dir/a.txt"),
    ]


def test_bind_transfer_overwrite_evicts_stale_content_check() -> None:
    # F1 (Codex round 10): write content A to the destination, then
    # desktop_file_transfer with overwrite=true replaces it with
    # content B. The transfer suggests only file_exists — and
    # file_exists is compatible with file_content_matches (a write
    # suggests both), so _bind kept both checks and the correct
    # final state B inevitably failed the stale check A: UNVERIFIED.
    # A later transfer replaces the destination wholesale, so the
    # stale suggested content check is evicted. F1 (Codex round 11)
    # overturned the round-10 residual: the transfer's own existence
    # check does NOT remain — for an overwrite the destination
    # pre-existed, so existence alone is vacuous and the whole
    # candidate is dropped (the effect's content is unverified, not
    # wrongly certified). Round 12: the drop is driven by the
    # trusted `destination_existed` fact in the result, not by the
    # overwrite flag — a fresh overwrite destination keeps its
    # existence check (see the round-12 tests below).
    # The eviction still runs: it is driven by
    # the transfer event itself now, not by the transfer's
    # suggestion. Binding the new content instead is not feasible:
    # for a move the source is gone at bind time, and reading the
    # destination and checking it against itself would be vacuous;
    # for a copy a bind-time read of the source would be
    # stale-prone, and no hash kind exists.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "A"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "overwrite": True,
            },
            {
                "destination_existed": True,
                "destination_is_dir": False,
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "operation": "copy",
            },
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == []
    # The eviction is recorded in superseded, never silently lost.
    transfer_exists = Postcondition(
        kind=PostconditionKind.FILE_EXISTS,
        params=FileExistsParams(path="/tmp/a.txt"),
        source="suggested:desktop_file_transfer",
    ).with_revision()
    binding = _bind(
        expected=[],
        browser_expected=[],
        suggested=[
            _bound(
                PostconditionKind.FILE_CONTENT_MATCHES,
                FileContentMatchesParams(path="/tmp/a.txt", expected="A", match="exact"),
            ),
            transfer_exists,
        ],
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in binding.bound] == [
        ("file_exists", "/tmp/a.txt"),
    ]
    assert [(pc.kind.value, check_identity(pc)) for pc in binding.superseded] == [
        ("file_content_matches", "/tmp/a.txt"),
    ]
    assert any("replaced by" in note for note in binding.notes)


def test_bind_transfer_overwrite_directory_evicts_subtree_checks() -> None:
    # F1, directory case: the transfer replaces the whole directory
    # tree, so suggested checks on the replaced subtree — content,
    # existence, absence — are all stale and evicted, not just the
    # content check on the directory itself. F1 (Codex round 11):
    # the transfer's own dir_exists no longer remains either — the
    # whole candidate is dropped for an overwrite.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/dir/a.txt", "content": "A"},
            {"output": "ok", "path": "/tmp/dir/a.txt"},
        ),
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/dir2",
                "destination": "/tmp/dir",
                "overwrite": True,
            },
            {
                "destination_existed": True,
                "destination_is_dir": True,
                "output": "ok",
                "source": "/tmp/dir2",
                "destination": "/tmp/dir",
                "operation": "copy",
            },
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == []


def test_bind_transfer_to_fresh_destination_keeps_earlier_checks() -> None:
    # Control: a transfer to a path nothing wrote to before evicts
    # nothing — the earlier write's checks and the transfer's own
    # existence check are all bound.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "A"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "desktop_file_transfer",
            {"operation": "copy", "source": "/tmp/src.txt", "destination": "/tmp/b.txt"},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/b.txt",
                "operation": "copy",
            },
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_exists", "/tmp/a.txt"),
        ("file_content_matches", "/tmp/a.txt"),
        ("file_exists", "/tmp/b.txt"),
    ]


def test_bind_transfer_overwrite_does_not_evict_expected_content() -> None:
    # Deliberate boundary: eviction applies to SUGGESTED checks
    # only. A DECLARED bar the run did not meet fails the run by
    # design — the binder never silently drops an expected check,
    # even when a later transfer replaced the content it declares.
    expected = [
        _bound(
            PostconditionKind.FILE_CONTENT_MATCHES,
            FileContentMatchesParams(path="/tmp/a.txt", expected="A", match="exact"),
        )
    ]
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "A"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "overwrite": True,
            },
            {
                "destination_existed": True,
                "destination_is_dir": False,
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "operation": "copy",
            },
        ),
    )
    bound = bind_run_postconditions(
        expected=expected, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    # F1 (Codex round 11): the transfer's existence check no longer
    # remains — only the declared bar stands, untouched by eviction.
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_content_matches", "/tmp/a.txt"),
    ]


def test_bind_transfer_overwrite_directory_does_not_evict_sibling_paths() -> None:
    # Control, separator-boundary aware: replacing /tmp/dir does
    # not evict checks under /tmp/dir2.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/dir2/a.txt", "content": "A"},
            {"output": "ok", "path": "/tmp/dir2/a.txt"},
        ),
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/other",
                "destination": "/tmp/dir",
                "overwrite": True,
            },
            {
                "destination_existed": True,
                "destination_is_dir": True,
                "output": "ok",
                "source": "/tmp/other",
                "destination": "/tmp/dir",
                "operation": "copy",
            },
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    # F1 (Codex round 11): the transfer's dir_exists no longer
    # remains — the sibling checks are still untouched.
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_exists", "/tmp/dir2/a.txt"),
        ("file_content_matches", "/tmp/dir2/a.txt"),
    ]


def test_suggest_transfer_overwrite_suggests_nothing() -> None:
    # F1 (Codex round 11, reworked round 12): an overwrite-transfer
    # to a destination that REALLY pre-existed (trusted
    # `destination_existed` fact in the result) must not be
    # confirmed by existence alone — the destination existed before
    # the operation, so file_exists passes even when the transferred
    # data was restored or never landed. The whole candidate is
    # dropped (Q13): for a move, the file_absent(source) alone
    # would certify the transfer on source-absence without any
    # proof about the destination data.
    reader = _reader()
    for operation in ("copy", "move", "rename"):
        assert (
            suggest_postconditions(
                tool_name="desktop_file_transfer",
                args={
                    "operation": operation,
                    "source": "/tmp/src.txt",
                    "destination": "/tmp/a.txt",
                    "overwrite": True,
                },
                result=ToolResult.success(
                    {
                        "destination_existed": True,
                        "destination_is_dir": False,
                        "output": "ok",
                        "source": "/tmp/src.txt",
                        "destination": "/tmp/a.txt",
                        "operation": operation,
                    }
                ),
                get_capability=_capability,
                reader=reader,
            )
            == []
        )


def test_suggest_transfer_overwrite_truthy_non_bool_is_not_overwrite() -> None:
    # The transfer handler reads overwrite with `is True`
    # (DesktopFileTransferTool) — a truthy non-bool (1, "yes") does
    # NOT overwrite there: the tool fails when the destination
    # exists. So a successful transfer with such an arg landed on a
    # fresh destination, and existence IS the effect. The binder
    # follows the handler per tool (same discipline as the round-10
    # write/patch overwrite rule, where the tools disagree).
    assert _kinds(
        suggest_postconditions(
            tool_name="desktop_file_transfer",
            args={
                "operation": "copy",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "overwrite": 1,
            },
            result=ToolResult.success(
                {
                    "destination_existed": False,
                    "destination_is_dir": False,
                    "output": "ok",
                    "source": "/tmp/src.txt",
                    "destination": "/tmp/a.txt",
                    "operation": "copy",
                }
            ),
            get_capability=_capability,
            reader=_reader(),
        )
    ) == ["file_exists"]


def test_suggest_transfer_without_overwrite_keeps_existence() -> None:
    # Control: without overwrite the tool fails when the destination
    # exists, so a successful transfer landed on a fresh destination
    # and existence IS the effect — for a move, with the source's
    # absence as the second half.
    copy = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={"operation": "copy", "source": "/tmp/src.txt", "destination": "/tmp/a.txt"},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "operation": "copy",
            }
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(copy) == ["file_exists"]
    move = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={"operation": "move", "source": "/tmp/src.txt", "destination": "/tmp/a.txt"},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "operation": "move",
            }
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(move) == ["file_exists", "file_absent"]


def test_bind_transfer_overwrite_keeps_later_write_check() -> None:
    # F1 (Codex round 11), ordering: the replacement eviction hits
    # only EARLIER suggestions. A write after the transfer describes
    # the final state and must survive — the transfer replaces what
    # came before it, not what comes after. The surviving existence
    # check must be the write's own, not the transfer's: the
    # transfer certifies nothing.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "A"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "overwrite": True,
            },
            {
                "destination_existed": True,
                "destination_is_dir": False,
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "operation": "copy",
            },
        ),
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "C"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_exists", "/tmp/a.txt"),
        ("file_content_matches", "/tmp/a.txt"),
    ]
    assert bound[0].source == "suggested:workspace_write"
    content = next(pc for pc in bound if pc.kind is PostconditionKind.FILE_CONTENT_MATCHES)
    assert isinstance(content.params, FileContentMatchesParams)
    assert content.params.expected == "C"


def test_bind_transfer_overwrite_evicts_earlier_file_absent() -> None:
    # The replacement eviction is not only the round-10 content
    # case: a delete before the transfer leaves a file_absent on
    # the destination, and the transfer's replacement contradicts
    # it — the destination exists again. The stale absence check
    # must go with the stale content check, not fail the run.
    # The _bind-level path is checked directly too: the replacement
    # arrives as an event, not as a suggestion.
    loop = _loop(
        _call(
            "workspace_delete",
            {"path": "/tmp/a.txt"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "overwrite": True,
            },
            {
                "destination_existed": True,
                "destination_is_dir": False,
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "operation": "copy",
            },
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert bound == []
    binding = _bind(
        expected=[],
        browser_expected=[],
        suggested=[
            _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="/tmp/a.txt")),
        ],
        replaced=[(1, "/tmp/a.txt", False)],
    )
    assert binding.bound == ()
    assert [(pc.kind.value, check_identity(pc)) for pc in binding.superseded] == [
        ("file_absent", "/tmp/a.txt"),
    ]
    assert any("contradicted by" in note for note in binding.notes)


def test_bind_transfer_overwrite_does_not_evict_later_file_absent() -> None:
    # Mirror of the previous test, ordering the other way: a delete
    # AFTER the transfer describes the final state and must survive
    # — the replacement eviction hits only earlier suggestions.
    loop = _loop(
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "overwrite": True,
            },
            {
                "destination_existed": True,
                "destination_is_dir": False,
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "operation": "copy",
            },
        ),
        _call(
            "workspace_delete",
            {"path": "/tmp/a.txt"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_absent", "/tmp/a.txt"),
    ]


def test_bind_later_launch_replaces_earlier_same_pid() -> None:
    # Sweep (Codex round 10), re-verified round 11: two launches of
    # the same pid bind one check — the subject identity for
    # process_running is the pid alone (check_identity), so the
    # later launch supersedes the earlier one in _bind (last wins).
    # Without that, the stale create_time of the first launch would
    # fail the final state by construction. Pin test: it guards the
    # interaction of the round-11 launch fix (dead launches now
    # suggest their check) with last-wins.
    reader = FakeReader(os_processes={4242: (True, 1710000001.0)})
    loop = AgentToolLoopResult(
        text="done",
        messages=[],
        tool_calls=[
            ExecutedToolCall(
                call=ToolCall(
                    id="c-launch-1",
                    name="desktop_process",
                    arguments={"operation": "launch"},
                ),
                result=ToolResult.success(
                    {
                        "pid": 4242,
                        "create_time": 1710000000.0,
                        "verified": True,
                        "operation": "launch",
                    }
                ),
            ),
            ExecutedToolCall(
                call=ToolCall(
                    id="c-launch-2",
                    name="desktop_process",
                    arguments={"operation": "launch"},
                ),
                result=ToolResult.success(
                    {
                        "pid": 4242,
                        "create_time": 1710000001.0,
                        "verified": True,
                        "operation": "launch",
                    }
                ),
            ),
        ],
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=reader
    )
    assert len(bound) == 1
    assert bound[0].kind is PostconditionKind.PROCESS_RUNNING
    assert bound[0].params == ProcessRunningParams(pid=4242, create_time=1710000001.0)


def test_expected_absent_parent_drops_descendant_suggestion() -> None:
    # F3, expected wins per PATH including descendants: the step
    # declares file_absent:dir, the run writes dir/a.txt — the
    # suggestion contradicts the approved bar on a descendant path
    # and is dropped; the step is judged by the bar alone.
    expected = [_bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="/tmp/dir"))]
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/dir/a.txt", "content": "x"},
            {"output": "ok", "path": "/tmp/dir/a.txt"},
        ),
    )
    bound = bind_run_postconditions(
        expected=expected, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_absent", "/tmp/dir"),
    ]


# ---------------------------------------------------------------------------
# Round 7 — Codex wave 7 (head c2f2fd2).
# ---------------------------------------------------------------------------


def test_suggest_move_from_undescribable_source_drops_whole_candidate(
    tmp_path: Path,
) -> None:
    # F1 (P1): the mirror of the round-5 destination case. The reader
    # cannot describe the source (credentials.json is reader-banned
    # by name), so file_absent(source) would be INCONCLUSIVE — but
    # the destination check alone used to survive and confirm the
    # move: Auto moved credentials.json to out.json, recreated
    # credentials.json, and the single file_exists:out.json passed,
    # publishing DONE while the source existed again. For move/rename
    # the whole candidate is dropped when EITHER side cannot be
    # described.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own, workspace_only=True)
    source = own / "credentials.json"
    source.write_text("{}", encoding="utf-8")
    destination = own / "out.json"
    destination.write_text("{}", encoding="utf-8")
    source.unlink()  # the move happened; the reader still cannot describe the source name
    rename = suggest_postconditions(
        tool_name="workspace_rename",
        args={"old_path": str(source), "new_path": str(destination)},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "old_path": str(source),
                "new_path": str(destination),
            },
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert rename == []
    move = suggest_postconditions(
        tool_name="workspace_move",
        args={"from_path": str(source), "to_path": str(destination)},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "from_path": str(source),
                "to_path": str(destination),
            },
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert move == []
    transfer = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={"operation": "move", "source": str(source), "destination": str(destination)},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "source": str(source),
                "destination": str(destination),
            },
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert transfer == []
    # A copy has no source check — it is unaffected: the destination
    # is describable, so the copy still suggests its check.
    copy = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={"operation": "copy", "source": str(source), "destination": str(destination)},
        result=ToolResult.success(
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "source": str(source),
                "destination": str(destination),
            },
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(copy) == ["file_exists"]
    assert copy[0].params == FileExistsParams(path=str(destination))


def test_hook_move_from_undescribable_source_is_not_done(tmp_path: Path) -> None:
    # F1 at the hook level: the move from credentials.json suggests
    # no checks, so the hook returns None (legacy UNVERIFIED) — the
    # finding's repro (move, then recreate the source) used to return
    # a PASSED verification on file_exists(destination) alone, i.e.
    # DONE for a move whose source existed again in the final state.
    agent, _state_root, workspace_root = _plan_hook_agent(tmp_path)
    source = workspace_root / "credentials.json"
    destination = workspace_root / "out.json"
    destination.write_text("{}", encoding="utf-8")
    source.write_text("{}", encoding="utf-8")  # recreated after the move
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    loop = _loop(
        _call(
            "workspace_move",
            {"from_path": str(source), "to_path": str(destination)},
            {
                "destination_existed": False,
                "destination_is_dir": False,
                "output": "ok",
                "from_path": str(source),
                "to_path": str(destination),
            },
        )
    )
    assert hook({}, loop) is None


def test_suggest_delete_of_undescribable_path_suggests_nothing(tmp_path: Path) -> None:
    # F4 (P2): the same describe-gate as write/patch (F1, round 6),
    # applied to delete. A workspace_delete of credentials.json /
    # secrets.json is allowed by the tool, but the reader bans the
    # name — so file_absent would evaluate INCONCLUSIVE even after a
    # successful delete, and the typed check would override a passed
    # canonical verifier and leave a correct plan/Auto run UNVERIFIED.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own, workspace_only=True)
    for name in ("credentials.json", "secrets.json"):
        target = own / name
        target.write_text("{}", encoding="utf-8")
        for tool_name, args in (
            ("workspace_delete", {"path": str(target), "recursive": False}),
            ("desktop_file_delete", {"path": str(target)}),
        ):
            assert (
                suggest_postconditions(
                    tool_name=tool_name,
                    args=args,
                    result=ToolResult.success({"output": "ok", "path": str(target)}),
                    get_capability=_capability,
                    reader=reader,
                )
                == []
            )
    # A normal delete still suggests file_absent.
    normal = own / "old.txt"
    normal.write_text("x", encoding="utf-8")
    checks = suggest_postconditions(
        tool_name="workspace_delete",
        args={"path": str(normal), "recursive": False},
        result=ToolResult.success({"output": "ok", "path": str(normal)}),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(checks) == ["file_absent"]
    assert checks[0].params == FileAbsentParams(path=str(normal))


def test_hook_delete_of_undescribable_path_suggests_nothing(tmp_path: Path) -> None:
    # F4 at the hook level: the delete of credentials.json suggests
    # no checks, so the hook returns None (legacy UNVERIFIED) — before
    # the fix it returned an UNKNOWN verification (file_absent
    # INCONCLUSIVE), which merged a passed canonical verifier into
    # UNKNOWN.
    agent, _state_root, workspace_root = _plan_hook_agent(tmp_path)
    target = workspace_root / "credentials.json"
    target.write_text("{}", encoding="utf-8")
    hook = _plan_step_verification_hook(agent)
    assert hook is not None
    loop = _loop(
        _call(
            "workspace_delete",
            {"path": str(target), "recursive": False},
            {"output": "ok", "path": str(target)},
        )
    )
    assert hook({}, loop) is None


def test_suggest_delete_outside_workspace_keeps_check(tmp_path: Path) -> None:
    # F4 exception, same as write/patch (F1, round 6): a delete
    # outside the agent's own workspace keeps its check — the reader
    # denies the path at evaluation (INCONCLUSIVE "path denied"),
    # the containment signal for a foreign effect. Only an
    # undescribable path INSIDE the workspace drops the candidate.
    security, state_root, own, sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own, workspace_only=True)
    target = sibling / "other.txt"
    target.write_text("x", encoding="utf-8")
    checks = suggest_postconditions(
        tool_name="workspace_delete",
        args={"path": str(target), "recursive": False},
        result=ToolResult.success({"output": "ok", "path": str(target)}),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(checks) == ["file_absent"]
    assert checks[0].params == FileAbsentParams(path=str(target))


def test_hook_verification_time_budget_zero_skips_all_checks() -> None:
    # F2 (P2): with the plan-run verification budget already
    # exhausted, the hook evaluates nothing — every bound check is
    # listed UNKNOWN with the budget reason (fail-closed), never
    # silently skipped.
    hook = make_step_verification_hook(
        reader=_reader(),
        get_capability=_capability,
        verification_time_budget_seconds=0.0,
    )
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "written"},
            {"output": "ok", "path": "/tmp/a.txt"},
        )
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.UNKNOWN
    assert {check.name for check in verification.checks} == {
        "file_exists:/tmp/a.txt",
        "file_content_matches:/tmp/a.txt",
    }
    assert all(not check.passed for check in verification.checks)
    assert all(
        "verification time budget is exhausted" in check.detail for check in verification.checks
    )


def test_hook_verification_time_budget_accumulates_across_steps() -> None:
    # F2: one hook instance serves the whole plan run — the seconds
    # spent verifying step 1 count against step 2. A slow reader
    # (0.1 s per read) blows the 0.05 s budget on the first step, so
    # the second step's checks are UNKNOWN with the budget reason,
    # not evaluated on stale air.
    import time

    class _SlowReader(FakeReader):
        def describe_file(self, path: str) -> FileInfo:
            time.sleep(0.1)
            return super().describe_file(path)

        def read_file(self, path: str) -> bytes | None:
            time.sleep(0.1)
            return super().read_file(path)

    reader = _SlowReader(
        files={"/tmp/a.txt": FileInfo(exists=True, is_regular_file=True)},
        contents={"/tmp/a.txt": b"written"},
    )
    hook = make_step_verification_hook(
        reader=reader,
        get_capability=_capability,
        verification_time_budget_seconds=0.05,
    )
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "written"},
            {"output": "ok", "path": "/tmp/a.txt"},
        )
    )
    first = hook({}, loop)
    assert first is not None
    assert first.outcome is VerificationOutcome.PASSED
    second = hook({}, loop)
    assert second is not None
    assert second.outcome is VerificationOutcome.UNKNOWN
    assert all(not check.passed for check in second.checks)
    assert all("verification time budget is exhausted" in check.detail for check in second.checks)


def test_hook_verification_time_budget_survives_resume() -> None:
    # F1 (Codex round 14): the budget is cumulative across the whole
    # plan run, not per resume segment — a hook rebuilt for a resumed
    # run starts with the seconds the pre-pause hook already spent.
    # A slow reader (0.1 s per read) blows the 0.05 s budget on the
    # first step, so the resumed hook must report the second step
    # UNKNOWN for the budget, not evaluate it on a fresh 0.05 s.
    import time

    class _SlowReader(FakeReader):
        def describe_file(self, path: str) -> FileInfo:
            time.sleep(0.1)
            return super().describe_file(path)

        def read_file(self, path: str) -> bytes | None:
            time.sleep(0.1)
            return super().read_file(path)

    reader = _SlowReader(
        files={"/tmp/a.txt": FileInfo(exists=True, is_regular_file=True)},
        contents={"/tmp/a.txt": b"written"},
    )
    hook = make_step_verification_hook(
        reader=reader,
        get_capability=_capability,
        verification_time_budget_seconds=0.05,
    )
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "written"},
            {"output": "ok", "path": "/tmp/a.txt"},
        )
    )
    first = hook({}, loop)
    assert first is not None
    assert first.outcome is VerificationOutcome.PASSED
    assert hook.verification_seconds_spent > 0.0
    resumed = make_step_verification_hook(
        reader=reader,
        get_capability=_capability,
        verification_time_budget_seconds=0.05,
        verification_seconds_spent=hook.verification_seconds_spent,
    )
    second = resumed({}, loop)
    assert second is not None
    assert second.outcome is VerificationOutcome.UNKNOWN
    assert all(not check.passed for check in second.checks)
    assert all("verification time budget is exhausted" in check.detail for check in second.checks)


def test_plan_step_verification_hook_forwards_verification_seconds_spent(
    tmp_path: Path,
) -> None:
    # F1 (Codex round 14): the factory carries the restored spent
    # seconds into the resumed hook — the hook starts from the
    # pre-pause total, not from zero. A fresh hook (no checkpoint)
    # still starts at zero.
    agent, _state_root, _workspace_root = _plan_hook_agent(tmp_path)
    hook = _plan_step_verification_hook(agent, verification_seconds_spent=42.5)
    assert hook is not None
    assert getattr(hook, "verification_seconds_spent", None) == 42.5
    fresh = _plan_step_verification_hook(agent)
    assert fresh is not None
    assert getattr(fresh, "verification_seconds_spent", None) == 0.0


def test_plan_edit_insert_rejects_parent_descendant_contradiction() -> None:
    # F5 (P2): file_absent:dir + file_exists:dir/a.txt can never both
    # hold, but the validator grouped by exact normpath only, so the
    # bar passed plan-edit, compile and bind — and the step stayed
    # UNVERIFIED forever. The parent/descendant rule rejects it at
    # the edit surface.
    bar = [
        _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="dir")).to_json(),
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="dir/a.txt")).to_json(),
    ]
    with pytest.raises(ValueError, match="взаимоисключающие"):
        _edit_insert(_edit_step(expected_postconditions=bar))
    # Compatible: the directory exists, the child does not.
    compatible = [
        _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path="dir")).to_json(),
        _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="dir/a.txt")).to_json(),
    ]
    assert (
        _edit_insert(_edit_step(expected_postconditions=compatible))["expected_postconditions"]
        == compatible
    )


def test_validate_plan_document_rejects_total_expected_cap() -> None:
    # F2 (P2): the per-step cap (8) alone lets a legal 50-step plan
    # carry 400 checks — one custom_command per step, ~25 hours of
    # sequential verification. The whole-plan cap (100) rejects the
    # document at the edit surface.
    def _bar(step_index: int, count: int) -> list:
        return [
            _bound(
                PostconditionKind.FILE_EXISTS,
                FileExistsParams(path=f"f{step_index}_{j}.txt"),
            ).to_json()
            for j in range(count)
        ]

    steps = [_edit_step(step_id=f"step-{i}", expected_postconditions=_bar(i, 8)) for i in range(13)]
    with pytest.raises(ValueError, match="суммарный лимит"):
        _edit_validate({"plan_id": "p1", "goal": "g", "steps": steps})
    # Exactly 100 total validates: 12 steps x 8 + 1 step x 4.
    ok_steps = [
        _edit_step(step_id=f"step-{i}", expected_postconditions=_bar(i, 8)) for i in range(12)
    ]
    ok_steps.append(_edit_step(step_id="step-12", expected_postconditions=_bar(12, 4)))
    _edit_validate({"plan_id": "p1", "goal": "g", "steps": ok_steps})


def test_compile_parent_descendant_contradiction_is_fail_closed() -> None:
    # F5 (P2), compile surface: the same parent/descendant bar that
    # the edit surface rejects must not smuggle itself into the
    # contract through compile (compile accepts raw plans).
    plan = dict(_CANONICAL_PLAN)
    step = dict(_CANONICAL_PLAN["steps"][0])
    step["expected_postconditions"] = [
        _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="dir")).to_json(),
        _bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="dir/a.txt")).to_json(),
    ]
    plan["steps"] = [step]
    with pytest.raises(ValueError, match="contradictory"):
        compile_plan_to_task_packet(
            plan=plan, session_id="s1", trace_id="t1", workspace_root="/tmp"
        )
    # Compatible: the directory exists, the child does not.
    step["expected_postconditions"] = [
        _bound(PostconditionKind.DIR_EXISTS, DirExistsParams(path="dir")).to_json(),
        _bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="dir/a.txt")).to_json(),
    ]
    packet = compile_plan_to_task_packet(
        plan=plan, session_id="s1", trace_id="t1", workspace_root="/tmp"
    )
    assert len(packet.steps[0].expected_postconditions) == 2


def test_compile_total_expected_cap_is_fail_closed() -> None:
    # F2 (P2), compile surface: 13 steps x 8 checks = 104 > 100 —
    # a plan that bypassed the edit surface still cannot compile an
    # unbounded total bar into the contract.
    plan = dict(_CANONICAL_PLAN)
    steps = []
    for i in range(13):
        step = dict(_CANONICAL_PLAN["steps"][0])
        step["step_id"] = f"step-{i}"
        step["expected_postconditions"] = [
            _bound(
                PostconditionKind.FILE_EXISTS,
                FileExistsParams(path=f"f{i}_{j}.txt"),
            ).to_json()
            for j in range(8)
        ]
        steps.append(step)
    plan["steps"] = steps
    with pytest.raises(ValueError, match="суммарный лимит"):
        compile_plan_to_task_packet(
            plan=plan, session_id="s1", trace_id="t1", workspace_root="/tmp"
        )


# ---------------------------------------------------------------------------
# F1 (Codex round 8): the hook forwards `cancelled` to the verifier.
# ---------------------------------------------------------------------------


def test_hook_cancelled_before_verification_starts_no_check() -> None:
    # The run is already cancelled when the hook is called: no check
    # may start — every bound check evaluates UNKNOWN with the
    # cancellation reason, and the reader is never touched. Control:
    # the same hook with a clear token verifies normally.
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": "x"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
    )
    reader = FakeReader(
        files={"/tmp/a.txt": FileInfo(exists=True, is_regular_file=True)},
        contents={"/tmp/a.txt": b"x"},
    )
    cancelled_hook = make_step_verification_hook(
        reader=reader, get_capability=_capability, cancelled=lambda: True
    )
    verification = cancelled_hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.UNKNOWN
    assert len(verification.checks) == 2
    assert all(not check.passed for check in verification.checks)
    assert all("cancelled" in check.detail for check in verification.checks)
    # Binding still describes the path once (the round-6 F1 gate);
    # what must never happen is an EVALUATION read — no read_file,
    # no second describe for the file_exists check.
    assert reader.calls == [("describe_file", "/tmp/a.txt")]

    control = make_step_verification_hook(
        reader=reader, get_capability=_capability, cancelled=lambda: False
    )
    passed = control({}, loop)
    assert passed is not None
    assert passed.outcome is VerificationOutcome.PASSED
    assert reader.calls != []


# ---------------------------------------------------------------------------
# F1/F2/F3 (Codex round 12): trusted effect-time facts.
#
# The third consecutive wave in the overwrite class (waves 10-11-12).
# Every round so far fixed the cited symptom while the underlying
# defect survived: the binder decided what happened from the args
# (the overwrite flag, a permission) and from mutable bind-time
# state (the destination's type via _describe_safely), instead of
# from trusted facts fixed at effect time and carried in the tool
# result — the established pattern in this codebase (launch
# create_time, systemd scope/active_state). This round moves every
# "did it replace / was it fresh / what type was it" decision onto
# such a fact: `existed` on write results, `destination_existed` +
# `destination_is_dir` on transfer results.
# ---------------------------------------------------------------------------


def test_suggest_transfer_overwrite_to_fresh_destination_keeps_existence() -> None:
    # F1 (Codex round 12): the round-11 drop was too broad — it
    # dropped the whole candidate for ANY overwrite=true, but the
    # flag only permits replacement; the handler checks it only
    # inside `if destination.exists()`. When the destination did
    # NOT exist before the operation (a trusted `destination_existed`
    # fact in the result), the transfer created it and existence IS
    # the effect — for a move, with the source's absence as the
    # second half. A correct copy/move in an approved plan used to
    # stay UNVERIFIED.
    reader = _reader()
    copy = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={
            "operation": "copy",
            "source": "/tmp/src.txt",
            "destination": "/tmp/a.txt",
            "overwrite": True,
        },
        result=ToolResult.success(
            {
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "operation": "copy",
                "destination_existed": False,
                "destination_is_dir": False,
            }
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(copy) == ["file_exists"]
    move = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={
            "operation": "move",
            "source": "/tmp/src.txt",
            "destination": "/tmp/a.txt",
            "overwrite": True,
        },
        result=ToolResult.success(
            {
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "operation": "move",
                "destination_existed": False,
                "destination_is_dir": False,
            }
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(move) == ["file_exists", "file_absent"]


def test_suggest_transfer_overwrite_without_trusted_fact_suggests_nothing() -> None:
    # Pin: overwrite=true with no trusted fact about the prior
    # state still drops (fail closed, Q13). The flag alone proves
    # nothing — a missing fact means a non-production result shape,
    # never a guess that the destination was fresh.
    assert (
        suggest_postconditions(
            tool_name="desktop_file_transfer",
            args={
                "operation": "copy",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "overwrite": True,
            },
            result=ToolResult.success(
                {
                    "output": "ok",
                    "source": "/tmp/src.txt",
                    "destination": "/tmp/a.txt",
                    "operation": "copy",
                }
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )


def test_bind_fresh_overwrite_transfer_keeps_existence_and_evicts_absent() -> None:
    # F1 (Codex round 12) at the bind level: a delete leaves
    # file_absent on the destination; a later overwrite-transfer to
    # the now-fresh destination recreates it. The transfer suggests
    # file_exists (existence IS the effect for a fresh destination),
    # which contradicts and evicts the stale absence check. Before
    # the fix the transfer suggested nothing and the replacement
    # event evicted the absence too — but bound nothing, so the
    # correct transfer stayed UNVERIFIED.
    loop = _loop(
        _call(
            "workspace_delete",
            {"path": "/tmp/a.txt"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "overwrite": True,
            },
            {
                "output": "ok",
                "source": "/tmp/src.txt",
                "destination": "/tmp/a.txt",
                "operation": "copy",
                "destination_existed": False,
                "destination_is_dir": False,
            },
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_exists", "/tmp/a.txt"),
    ]


def test_suggest_write_over_cap_overwrite_to_fresh_path_keeps_file_exists() -> None:
    # F1 (Codex round 12): workspace_create / desktop_file_write /
    # workspace_write with overwrite=true and over-cap content used
    # to drop the whole candidate — but the flag only permits
    # replacement; the handlers check it only when the path already
    # exists. When the tool reports the path did NOT exist before
    # the operation (trusted `existed` fact in the result), the
    # write created a new file and file_exists is a non-vacuous
    # proof of the effect. A correct plan/Auto run used to stay
    # UNVERIFIED.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    for tool_name, args in (
        ("workspace_create", {"path": "/tmp/a.txt", "content": big, "overwrite": True}),
        ("desktop_file_write", {"path": "/tmp/a.txt", "content": big, "overwrite": True}),
        ("workspace_write", {"path": "/tmp/a.txt", "content": big}),
    ):
        checks = suggest_postconditions(
            tool_name=tool_name,
            args=args,
            result=ToolResult.success(
                {"output": "ok", "path": "/tmp/a.txt", "existed": False},
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        assert _kinds(checks) == ["file_exists"], tool_name


def test_suggest_write_over_cap_overwrite_to_replaced_path_suggests_nothing() -> None:
    # Pin: the same over-cap overwrite to a path that REALLY
    # pre-existed (trusted `existed: True`) still drops — file_exists
    # would be vacuous there (round-9 behavior, now on the fact
    # instead of the flag).
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    for tool_name, args in (
        ("workspace_create", {"path": "/tmp/a.txt", "content": big, "overwrite": True}),
        ("desktop_file_write", {"path": "/tmp/a.txt", "content": big, "overwrite": True}),
        ("workspace_write", {"path": "/tmp/a.txt", "content": big}),
    ):
        assert (
            suggest_postconditions(
                tool_name=tool_name,
                args=args,
                result=ToolResult.success(
                    {"output": "ok", "path": "/tmp/a.txt", "existed": True},
                ),
                get_capability=_capability,
                reader=_reader(),
            )
            == []
        ), tool_name


def test_bind_delete_then_over_cap_write_keeps_existence() -> None:
    # F1 (Codex round 12), consequence of the trusted `existed`
    # fact: a delete leaves file_absent on the path; a later
    # over-cap write to the now-fresh path reports existed=False,
    # so the binder keeps file_exists — which contradicts and
    # evicts the stale absence check. Before the fix the write
    # suggested nothing (over-cap + always-overwrites) and the stale
    # file_absent survived, failing a correct step by construction.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    loop = _loop(
        _call(
            "workspace_delete",
            {"path": "/tmp/a.txt"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": big},
            {"output": "ok", "path": "/tmp/a.txt", "existed": False},
        ),
    )
    bound = bind_run_postconditions(
        expected=None, loop_result=loop, get_capability=_capability, reader=_reader()
    )
    assert [(pc.kind.value, check_identity(pc)) for pc in bound] == [
        ("file_exists", "/tmp/a.txt"),
    ]


def test_suggest_transfer_uses_trusted_destination_type() -> None:
    # F1 (Codex round 12): the destination type comes from the
    # result's trusted `destination_is_dir`, fixed at effect time
    # by the tool — not from the bind-time describe. If a directory
    # is replaced by a regular file after a successful move/copy,
    # the binder used to suggest file_exists (and, for a move, a
    # passing file_absent(source)) and publish DONE without the
    # transferred directory; symmetrically a file replaced by a
    # directory became dir_exists.
    # Directory moved, regular file substituted before binding:
    # the kind must stay dir_exists (freshly FAILS), never adapt
    # to file_exists.
    reader = FakeReader(
        files={"/tmp/dir": FileInfo(exists=True, is_regular_file=True)},
    )
    move = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={"operation": "move", "source": "/tmp/old.txt", "destination": "/tmp/dir"},
        result=ToolResult.success(
            {
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/dir",
                "operation": "move",
                "destination_existed": False,
                "destination_is_dir": True,
            }
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(move) == ["dir_exists", "file_absent"]
    assert move[0].params == DirExistsParams(path="/tmp/dir")
    # File moved, directory substituted before binding: the kind
    # must stay file_exists.
    reader = FakeReader(
        files={"/tmp/a.txt": FileInfo(exists=True, is_regular_file=False, is_directory=True)},
    )
    move = suggest_postconditions(
        tool_name="desktop_file_transfer",
        args={"operation": "move", "source": "/tmp/old.txt", "destination": "/tmp/a.txt"},
        result=ToolResult.success(
            {
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/a.txt",
                "operation": "move",
                "destination_existed": False,
                "destination_is_dir": False,
            }
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert _kinds(move) == ["file_exists", "file_absent"]
    assert move[0].params == FileExistsParams(path="/tmp/a.txt")


def test_suggest_transfer_without_trusted_type_suggests_nothing() -> None:
    # Pin: a result without the trusted `destination_is_dir` drops
    # the candidate (fail closed, Q13) — the kind must come from
    # the effect-time fact, never from bind-time state.
    assert (
        suggest_postconditions(
            tool_name="desktop_file_transfer",
            args={"operation": "move", "source": "/tmp/old.txt", "destination": "/tmp/a.txt"},
            result=ToolResult.success(
                {
                    "output": "ok",
                    "source": "/tmp/old.txt",
                    "destination": "/tmp/a.txt",
                    "operation": "move",
                    "destination_existed": False,
                }
            ),
            get_capability=_capability,
            reader=_reader(),
        )
        == []
    )


def _overwrite_transfer_loop(
    *,
    destination_existed: bool | None,
    destination_is_dir: bool | None = False,
) -> AgentToolLoopResult:
    data: dict[str, object] = {
        "output": "ok",
        "source": "/tmp/old.txt",
        "destination": "/tmp/a.txt",
        "operation": "copy",
    }
    if destination_existed is not None:
        data["destination_existed"] = destination_existed
    if destination_is_dir is not None:
        data["destination_is_dir"] = destination_is_dir
    return _loop(
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/old.txt",
                "destination": "/tmp/a.txt",
                "overwrite": True,
            },
            data,  # type: ignore[arg-type]
        )
    )


def test_bind_run_dropped_overwrite_transfer_to_existing_destination() -> None:
    # F2 (Codex round 13): an overwrite-transfer to a pre-existing
    # destination drops its candidate — and the drop itself is now
    # reported: the binding carries the dropped reason, so the
    # runner can return an explicit UNKNOWN instead of an empty
    # suggestion list the legacy channel reads as "no objection".
    binding = bind_run_postconditions_detailed(
        loop_result=_overwrite_transfer_loop(destination_existed=True),
        get_capability=_capability,
        reader=_reader(),
    )
    assert binding.bound == ()
    assert len(binding.dropped) == 1
    assert "/tmp/a.txt" in binding.dropped[0]


def test_bind_run_dropped_over_cap_write_to_existing_file() -> None:
    # F2 (round 13, sweep): the round-9 over-cap drop gets the same
    # signal — a write whose exact content cannot be verified is an
    # unverified effect, not an empty suggestion.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    binding = bind_run_postconditions_detailed(
        loop_result=_loop(
            _call(
                "workspace_write",
                {"path": "/tmp/a.txt", "content": big},
                {"output": "ok", "path": "/tmp/a.txt", "existed": True},
            )
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert binding.bound == ()
    assert len(binding.dropped) == 1


def test_bind_run_dropped_malformed_transfer() -> None:
    # A successful transfer whose result carries no destination
    # cannot be described at all — the effect is unverified.
    binding = bind_run_postconditions_detailed(
        loop_result=_loop(
            _call(
                "desktop_file_transfer",
                {"operation": "copy", "source": "/tmp/old.txt"},
                {"output": "ok", "source": "/tmp/old.txt", "operation": "copy"},
            )
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert binding.bound == ()
    assert len(binding.dropped) == 1


def test_bind_run_dropped_unreadable_launch_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A launch whose liveness the reader cannot probe (the probe
    # raises) is an unverified effect: the process may or may not
    # be running, and no check can tell.
    reader = _reader()

    def _denied(pid: int) -> tuple[bool, float | None]:
        raise PermissionError("probe denied")

    monkeypatch.setattr(reader, "os_process_running", _denied)
    binding = bind_run_postconditions_detailed(
        loop_result=_loop(
            _call(
                "desktop_process",
                {"operation": "launch", "argv": ["/bin/true"]},
                {"pid": 4242, "create_time": 1710000000.0, "operation": "launch"},
            )
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert binding.bound == ()
    assert len(binding.dropped) == 1


def test_bind_run_fresh_overwrite_transfer_reports_no_drop() -> None:
    # Control: a fresh overwrite destination keeps its existence
    # check — nothing was dropped, nothing is unverified.
    binding = bind_run_postconditions_detailed(
        loop_result=_overwrite_transfer_loop(destination_existed=False),
        get_capability=_capability,
        reader=_reader(),
    )
    assert binding.dropped == ()
    assert [pc.kind.value for pc in binding.bound] == ["file_exists"]


def test_bind_run_dry_run_patch_reports_no_drop() -> None:
    # Control: a dry run changed nothing — no effect, no drop.
    binding = bind_run_postconditions_detailed(
        loop_result=_loop(
            _call(
                "workspace_patch",
                {"path": "/tmp/a.txt", "dry_run": True},
                {"output": "ok", "path": "/tmp/a.txt", "dry_run": True},
            )
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert binding.bound == ()
    assert binding.dropped == ()


def test_bind_run_credential_path_write_reports_no_drop(tmp_path: Path) -> None:
    # Control (F1, round 6 — deliberate scope exclusion): a write
    # to a path the reader cannot describe (a credential name
    # inside the workspace) drops the candidate WITHOUT reporting
    # it. The drop exists so the canonical verifier's PASSED verdict
    # can stand for a correct run; reporting the drop as UNKNOWN
    # would reintroduce the exact problem round 6 fixed.
    security, state_root, own, _sibling = _scoped_setup(tmp_path)
    reader = _scoped_reader(security, state_root, own, workspace_only=True)
    target = own / "credentials.json"
    target.write_text("{}", encoding="utf-8")
    binding = bind_run_postconditions_detailed(
        loop_result=_loop(
            _call(
                "workspace_write",
                {"path": str(target), "content": "{}"},
                {"output": "ok", "path": str(target)},
            )
        ),
        get_capability=_capability,
        reader=reader,
    )
    assert binding.bound == ()
    assert binding.dropped == ()


def test_bind_run_systemd_enable_reports_no_drop() -> None:
    # Control: enable/disable has no check kind — an uncovered
    # operation class, not a dropped candidate. Documented gap.
    binding = bind_run_postconditions_detailed(
        loop_result=_loop(
            _call(
                "desktop_systemd",
                {"operation": "enable", "unit": "app.service"},
                {
                    "output": "ok",
                    "unit": "app.service",
                    "operation": "enable",
                    "active_state": "inactive",
                },
            )
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert binding.bound == ()
    assert binding.dropped == ()


def test_bind_run_dropped_over_cap_write_evicted_by_later_delete() -> None:
    # F2 (Codex round 14): the finding's exact sequence — an over-cap
    # write to an existing file (unverifiable content, dropped) then
    # a delete of the same path. The delete's file_absent describes
    # the final state, so it evicts the write's dropped record: the
    # run is PASSED on the absence, not UNKNOWN on the stale drop.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    binding = bind_run_postconditions_detailed(
        loop_result=_loop(
            _call(
                "workspace_write",
                {"path": "/tmp/a.txt", "content": big},
                {"output": "ok", "path": "/tmp/a.txt", "existed": True},
            ),
            _call(
                "workspace_delete",
                {"path": "/tmp/a.txt"},
                {"output": "ok", "path": "/tmp/a.txt"},
            ),
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert [pc.kind.value for pc in binding.bound] == ["file_absent"]
    assert binding.dropped == ()


def test_bind_run_dropped_overwrite_transfer_evicted_by_later_delete() -> None:
    # Same eviction for the transfer drop: an overwrite-transfer to a
    # pre-existing destination (content unverified, dropped) then a
    # delete of the destination — the final absence evicts the drop.
    binding = bind_run_postconditions_detailed(
        loop_result=_loop(
            _call(
                "desktop_file_transfer",
                {
                    "operation": "copy",
                    "source": "/tmp/old.txt",
                    "destination": "/tmp/a.txt",
                    "overwrite": True,
                },
                {
                    "output": "ok",
                    "source": "/tmp/old.txt",
                    "destination": "/tmp/a.txt",
                    "operation": "copy",
                    "destination_existed": True,
                    "destination_is_dir": False,
                },
            ),
            _call(
                "workspace_delete",
                {"path": "/tmp/a.txt"},
                {"output": "ok", "path": "/tmp/a.txt"},
            ),
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert [pc.kind.value for pc in binding.bound] == ["file_absent"]
    assert binding.dropped == ()


def test_bind_run_dropped_record_survives_own_transfer_replacement() -> None:
    # Control for the strict ordinal rule: a small write's suggested
    # content check IS evicted by the transfer's replacement event,
    # but the transfer's own dropped record survives it — the
    # transfer's content is the current unverified state, not a stale
    # one. Without the strict `<`, the event would erase its own drop
    # and the run would pass on existence alone (round-11 hole).
    binding = bind_run_postconditions_detailed(
        loop_result=_loop(
            _call(
                "workspace_write",
                {"path": "/tmp/a.txt", "content": "written"},
                {"output": "ok", "path": "/tmp/a.txt"},
            ),
            _call(
                "desktop_file_transfer",
                {
                    "operation": "copy",
                    "source": "/tmp/old.txt",
                    "destination": "/tmp/a.txt",
                    "overwrite": True,
                },
                {
                    "output": "ok",
                    "source": "/tmp/old.txt",
                    "destination": "/tmp/a.txt",
                    "operation": "copy",
                    "destination_existed": True,
                    "destination_is_dir": False,
                },
            ),
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert binding.bound == ()
    assert len(binding.dropped) == 1
    assert "/tmp/a.txt" in binding.dropped[0]


def test_bind_run_dropped_records_keep_last_per_subject() -> None:
    # Two over-cap writes to one path: the later write replaces the
    # earlier effect wholesale, so only the latest dropped record
    # survives — same final-state rule as suggested checks (one
    # UNKNOWN per subject, not one per call).
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    binding = bind_run_postconditions_detailed(
        loop_result=_loop(
            _call(
                "workspace_write",
                {"path": "/tmp/a.txt", "content": big},
                {"output": "ok", "path": "/tmp/a.txt", "existed": True},
            ),
            _call(
                "workspace_write",
                {"path": "/tmp/a.txt", "content": big},
                {"output": "ok", "path": "/tmp/a.txt", "existed": True},
            ),
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert binding.bound == ()
    assert len(binding.dropped) == 1


def test_bind_run_dropped_record_evicted_by_expected_check() -> None:
    # An expected check verifies the final state fresh: an expected
    # file_absent on the written path evicts the over-cap write's
    # dropped record — the bar, not the drop, decides the verdict.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    binding = bind_run_postconditions_detailed(
        expected=[_bound(PostconditionKind.FILE_ABSENT, FileAbsentParams(path="/tmp/a.txt"))],
        loop_result=_loop(
            _call(
                "workspace_write",
                {"path": "/tmp/a.txt", "content": big},
                {"output": "ok", "path": "/tmp/a.txt", "existed": True},
            ),
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert [pc.kind.value for pc in binding.bound] == ["file_absent"]
    assert binding.dropped == ()


def test_bind_run_dropped_record_survives_non_contradicting_expected_check() -> None:
    # Negative pin: an expected file_exists does NOT verify the
    # write's content — existence is compatible with content, so the
    # over-cap drop survives and the run stays UNKNOWN. (The vacuous
    # pass round 9 forbids: existence alone certifies nothing about
    # an overwrite's content.)
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    binding = bind_run_postconditions_detailed(
        expected=[_bound(PostconditionKind.FILE_EXISTS, FileExistsParams(path="/tmp/a.txt"))],
        loop_result=_loop(
            _call(
                "workspace_write",
                {"path": "/tmp/a.txt", "content": big},
                {"output": "ok", "path": "/tmp/a.txt", "existed": True},
            ),
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert [pc.kind.value for pc in binding.bound] == ["file_exists"]
    assert len(binding.dropped) == 1


def test_hook_dropped_over_cap_write_evicted_by_later_delete() -> None:
    # F2 at the hook level: the evicted list must reach the Plan
    # runner — the step verifies PASSED on the delete's file_absent,
    # not UNKNOWN on the write's stale drop. The reader reports the
    # file absent (the delete happened), so file_absent evaluates
    # PASSED; the write's over-cap drop is evicted, not combined.
    big = "x" * (MAX_DESKTOP_READ_BYTES + 1)
    reader = FakeReader(files={})
    hook = make_step_verification_hook(reader=reader, get_capability=_capability)
    loop = _loop(
        _call(
            "workspace_write",
            {"path": "/tmp/a.txt", "content": big},
            {"output": "ok", "path": "/tmp/a.txt", "existed": True},
        ),
        _call(
            "workspace_delete",
            {"path": "/tmp/a.txt"},
            {"output": "ok", "path": "/tmp/a.txt"},
        ),
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED


def test_hook_transfer_substituted_destination_is_not_done() -> None:
    # F1 (Codex round 12) at the hook level: a directory is moved,
    # then replaced by a regular file before binding. The binder
    # must still suggest dir_exists (trusted type) — which freshly
    # FAILS — so the step is FAILED, never DONE on a passing
    # file_exists + file_absent(source).
    reader = FakeReader(
        files={"/tmp/dir": FileInfo(exists=True, is_regular_file=True)},
    )
    hook = make_step_verification_hook(reader=reader, get_capability=_capability)
    loop = _loop(
        _call(
            "desktop_file_transfer",
            {"operation": "move", "source": "/tmp/old.txt", "destination": "/tmp/dir"},
            {
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/dir",
                "operation": "move",
                "destination_existed": False,
                "destination_is_dir": True,
            },
        )
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.FAILED
    assert any(check.name == "dir_exists:/tmp/dir" for check in verification.checks)


def test_hook_overwrite_transfer_without_typed_verdict_is_unknown() -> None:
    # F2 (Codex round 13) at the hook level: an overwrite-transfer
    # to a pre-existing destination suggests no check — but the step
    # must NOT come back with no verification at all. The dropped
    # effect surfaces as an explicit UNKNOWN verification, so the
    # step cannot become DONE on the legacy channel alone.
    hook = make_step_verification_hook(reader=_reader(), get_capability=_capability)
    loop = _loop(
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/old.txt",
                "destination": "/tmp/a.txt",
                "overwrite": True,
            },
            {
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/a.txt",
                "operation": "copy",
                "destination_existed": True,
                "destination_is_dir": False,
            },
        )
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.UNKNOWN
    assert any(check.name == "unverified_effect" for check in verification.checks)
    assert any("/tmp/a.txt" in check.detail for check in verification.checks)


def test_hook_fresh_overwrite_transfer_still_verifies() -> None:
    # Control: the same transfer to a FRESH destination keeps its
    # existence check and verifies normally.
    hook = make_step_verification_hook(reader=_reader(), get_capability=_capability)
    loop = _loop(
        _call(
            "desktop_file_transfer",
            {
                "operation": "copy",
                "source": "/tmp/old.txt",
                "destination": "/tmp/a.txt",
                "overwrite": True,
            },
            {
                "output": "ok",
                "source": "/tmp/old.txt",
                "destination": "/tmp/a.txt",
                "operation": "copy",
                "destination_existed": False,
                "destination_is_dir": False,
            },
        )
    )
    verification = hook({}, loop)
    assert verification is not None
    assert verification.outcome is VerificationOutcome.PASSED


def test_hook_read_only_step_returns_none() -> None:
    # Sweep (b), round 13: a step with no state-changing call has
    # nothing to verify — the hook returns None, and plan_execute
    # maps that to not-applicable (never a pass on an effect).
    hook = make_step_verification_hook(reader=_reader(), get_capability=_capability)
    loop = _loop(
        _call(
            "desktop_file_read",
            {"path": "/tmp/a.txt"},
            {"output": "written", "path": "/tmp/a.txt"},
        )
    )
    assert hook({}, loop) is None


def test_suggest_systemd_unit_from_result() -> None:
    # Sweep (Codex round 12): the unit comes from the RESULT first
    # — the handler reports the stripped unit it actually ran — then
    # the call args. A successful result implies the handler ran:
    # with no unit in the args, the old rule dropped the whole
    # candidate and left the run UNVERIFIED.
    checks = suggest_postconditions(
        tool_name="desktop_systemd",
        args={"operation": "start", "scope": "user"},
        result=ToolResult.success(
            {"output": "ok", "unit": "app.service", "active_state": "active", "scope": "user"},
        ),
        get_capability=_capability,
        reader=_reader(),
    )
    assert _kinds(checks) == ["service_state"]
    assert checks[0].params == ServiceStateParams(
        unit="app.service", scope="user", expected_active_state="active"
    )
