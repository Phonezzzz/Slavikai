"""Bridge effect recorder (E03-T08, rev. 2 §1 + owner conditions).

Classification is tested with canned bridge answers (no live
daemon): the recorder's job is to turn an answer into the
journal's outcome trichotomy and persist it. The live-daemon
answers are covered by test_host_bridge_audit.py.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from core.bridge_effect_recorder import (
    DESKTOP_PRE_DISPATCH_NO_EFFECT_CODES,
    OBSERVATION_SOURCE_BINDER,
    OBSERVATION_SOURCE_MANUAL,
    OBSERVATION_SOURCE_POLL_LOOP,
    BridgeEffectRecorder,
)
from core.bridge_effect_store import BridgeEffectStore

_OWNER = "owner"
_BOOT = "b" * 32


@pytest.fixture()
def recorder(tmp_path: Path) -> BridgeEffectRecorder:
    return BridgeEffectRecorder(BridgeEffectStore(tmp_path / "effects.db"))


def _effect(*, seq: int = 1, kind: str = "fs.write", **fields: object) -> dict[str, object]:
    effect: dict[str, object] = {
        "seq": seq,
        "boot_id": _BOOT,
        "kind": kind,
        "at": "2026-11-25T00:00:00+00:00",
        "principal_id": _OWNER,
        "run_id": None,
    }
    effect.update(fields)
    return effect


def _write_result(
    *, effect: dict[str, object] | None = None, **fields: object
) -> dict[str, object]:
    result: dict[str, object] = {
        "root_id": "work",
        "path": "a.txt",
        "size": 1,
        "bytes_written": 1,
        "committed": True,
    }
    if effect is not None:
        result["effect"] = effect
    result.update(fields)
    return result


# --- success classification --------------------------------------------------


def test_effect_success_records_effect(recorder: BridgeEffectRecorder) -> None:
    outcome = recorder.record_success(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt", "content": "secret-bytes"},
        result=_write_result(effect=_effect(seq=1, root_id="work", path="a.txt", size=1)),
    )
    assert outcome.outcome == "effect"
    assert outcome.seq == 1
    assert outcome.audit_gap is False
    assert outcome.duplicate is False


def test_metadata_projection_excludes_content_and_args(recorder: BridgeEffectRecorder) -> None:
    """Owner condition 6 (structural): the params projection is a
    fixed whitelist — content, patch text and args can never reach
    the journal."""
    recorder.record_success(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={
            "root_id": "work",
            "path": "a.txt",
            "content": "TOP-SECRET-CONTENT",
            "mode": "create",
            "write_id": "w1",
            "commit": True,
        },
        result=_write_result(effect=_effect(seq=1)),
    )
    recorder.record_success(
        capability="host.process.run",
        request_id="req-2",
        principal_id=_OWNER,
        run_id="run-1",
        params={"profile_id": "sleep", "args": ["--api-key", "SECRET"], "timeout_s": 5},
        result={
            "process_id": "p1",
            "profile_id": "sleep",
            "state": "running",
            "started_at": "2026-11-25T00:00:00+00:00",
            "run_id": "run-1",
            "effect": _effect(seq=2, kind="process.run", process_id="p1", profile_id="sleep"),
        },
    )
    store = recorder._store
    first = store.get_record(1)
    second = store.get_record(2)
    assert first is not None and second is not None
    assert first["params"] == {
        "root_id": "work",
        "path": "a.txt",
        "mode": "create",
        "write_id": "w1",
        "commit": True,
    }
    assert "content" not in first["params"]
    assert second["params"] == {"profile_id": "sleep", "timeout_s": 5}
    assert "args" not in second["params"]
    assert json.dumps(first["params"]).find("TOP-SECRET") == -1
    assert json.dumps(second["params"]).find("SECRET") == -1


def test_missing_effect_block_on_commit_is_unknown(recorder: BridgeEffectRecorder) -> None:
    outcome = recorder.record_success(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        result=_write_result(),
    )
    assert outcome.outcome == "unknown"
    record = recorder._store.get_record(int(outcome.seq or 0))
    assert record is not None
    assert record["unknown_reason"] == "missing_effect_block"


def test_chunk_with_parents_effect_is_effect(recorder: BridgeEffectRecorder) -> None:
    """Codex round 2, finding 2 (recorder pin): a chunk answer
    that carries an fs.write effect for parent directories it
    created is a confirmed mutation — the effect branch accepts
    it, whatever the committed flag says. A chunk without an
    effect stays no_effect (test_chunk_abort_and_dry_run_are_no_effect)."""
    outcome = recorder.record_success(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "new-parent/file.txt", "create_parents": True},
        result={
            "root_id": "work",
            "path": "new-parent/file.txt",
            "size": 1,
            "bytes_written": 1,
            "committed": False,
            "write_id": "w1",
            "effect": _effect(
                seq=1, committed=False, parents_created=["new-parent"], size=1, bytes_written=1
            ),
        },
    )
    assert outcome.outcome == "effect"


def test_chunk_abort_and_dry_run_are_no_effect(recorder: BridgeEffectRecorder) -> None:
    chunk = recorder.record_success(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        result={
            "root_id": "work",
            "path": "a.txt",
            "size": 0,
            "bytes_written": 1,
            "write_id": "w1",
        },
    )
    assert chunk.outcome == "no_effect"
    abort = recorder.record_success(
        capability="host.fs.write",
        request_id="req-2",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt", "write_id": "w1", "abort": True},
        result={"root_id": "work", "path": "a.txt", "size": 0, "bytes_written": 0, "aborted": True},
    )
    assert abort.outcome == "no_effect"
    dry = recorder.record_success(
        capability="host.fs.patch",
        request_id="req-3",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt", "dry_run": True},
        result={"root_id": "work", "path": "a.txt", "applied": False, "dry_run": True, "size": 1},
    )
    assert dry.outcome == "no_effect"


def test_move_delete_and_stop_without_effect_are_unknown(recorder: BridgeEffectRecorder) -> None:
    for capability, result in (
        (
            "host.fs.move",
            {
                "root_id": "work",
                "path": "a.txt",
                "dest_root_id": "work",
                "dest_path": "b.txt",
                "moved": True,
            },
        ),
        (
            "host.fs.delete",
            {"root_id": "work", "path": "a.txt", "trash_name": "a.txt", "recoverable": True},
        ),
        ("host.process.stop", {"run_id": "run-1", "processes": [], "all_final": True}),
    ):
        outcome = recorder.record_success(
            capability=capability,
            request_id=f"req-{capability}",
            principal_id=_OWNER,
            run_id=None,
            params={"root_id": "work", "path": "a.txt"},
            result=result,
        )
        assert outcome.outcome == "unknown", capability


def test_kill_final_state_without_effect_is_no_effect(recorder: BridgeEffectRecorder) -> None:
    for state in ("exited", "killed", "timeout", "spawn_failed"):
        outcome = recorder.record_success(
            capability="host.process.kill",
            request_id=f"req-kill-{state}",
            principal_id=_OWNER,
            run_id=None,
            params={"process_id": "p1"},
            result={"process_id": "p1", "state": state, "exit_code": 0, "signal": None},
        )
        assert outcome.outcome == "no_effect", state


def test_kill_non_final_without_effect_is_unknown(recorder: BridgeEffectRecorder) -> None:
    outcome = recorder.record_success(
        capability="host.process.kill",
        request_id="req-kill",
        principal_id=_OWNER,
        run_id=None,
        params={"process_id": "p1"},
        result={"process_id": "p1", "state": "killing", "exit_code": None, "signal": None},
    )
    assert outcome.outcome == "unknown"


def test_run_without_effect_is_unknown(recorder: BridgeEffectRecorder) -> None:
    """A run result without an effect is unknown even for a
    spawn_failed state: the spawn_destroyed path means the command
    may have executed, so no-effect cannot be proven."""
    outcome = recorder.record_success(
        capability="host.process.run",
        request_id="req-run",
        principal_id=_OWNER,
        run_id="run-1",
        params={"profile_id": "sleep"},
        result={
            "process_id": "p1",
            "profile_id": "sleep",
            "state": "spawn_failed",
            "started_at": "",
            "run_id": "run-1",
        },
    )
    assert outcome.outcome == "unknown"


def test_malformed_effect_is_treated_as_missing(recorder: BridgeEffectRecorder) -> None:
    outcome = recorder.record_success(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        result=_write_result(effect={"seq": 0, "boot_id": _BOOT, "kind": "fs.write"}),
    )
    assert outcome.outcome == "unknown"


# --- error classification ------------------------------------------------------


@pytest.mark.parametrize(
    "code,is_retry,expected",
    [
        ("invalid_params", False, "no_effect"),
        ("invalid_params", True, "no_effect"),
        ("run_stopped", False, "no_effect"),
        ("patch_mismatch", False, "no_effect"),
        ("already_exists", False, "no_effect"),
        ("trash_unavailable", False, "no_effect"),
        ("process_unavailable", False, "no_effect"),
        ("effect_build_failed", False, "no_effect"),
        ("unknown_profile", False, "no_effect"),
        ("invalid_args", False, "no_effect"),
        ("binding_mismatch", False, "no_effect"),
        ("too_many_processes", False, "no_effect"),
        ("is_a_directory", False, "no_effect"),
        ("path_outside_root", False, "no_effect"),
        ("write_incomplete", False, "no_effect"),
        ("invalid_path", False, "no_effect"),
        ("unknown_root", False, "no_effect"),
        ("root_read_only", False, "no_effect"),
        ("process_not_found", False, "no_effect"),
        ("process_not_found", True, "unknown"),
        ("request_timeout", False, "unknown"),
        ("connection_closed", False, "unknown"),
        ("internal_error", False, "unknown"),
        ("spawn_failed", False, "unknown"),
        ("io_error", False, "unknown"),
        ("some_future_code", False, "unknown"),
    ],
)
def test_error_classification_table(
    recorder: BridgeEffectRecorder, code: str, is_retry: bool, expected: str
) -> None:
    if is_retry:
        # A prior row with the same request_id makes this a retry.
        recorder.record_transport_failure(
            capability="host.process.kill",
            request_id="req-1",
            principal_id=_OWNER,
            run_id=None,
            params={"process_id": "p1"},
            reason="timeout",
        )
    outcome = recorder.record_error(
        capability="host.process.kill",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"process_id": "p1"},
        code=code,
        message=f"{code} happened",
    )
    assert outcome.outcome == expected, code


# --- Codex #213 fix-pass (wave 2, P2 4765426197 / 4765426201, one finding
# posted twice): desktop pre-dispatch refusals are no_effect ---


@pytest.mark.parametrize("code", sorted(DESKTOP_PRE_DISPATCH_NO_EFFECT_CODES))
def test_desktop_pre_dispatch_refusal_is_no_effect(
    recorder: BridgeEffectRecorder, code: str
) -> None:
    """Every code in the desktop pre-dispatch set, on a control
    capability, proves no input was sent: each of its raise sites
    runs before any backend call capable of sending input."""
    outcome = recorder.record_error(
        capability="host.desktop.type_text_focused",
        request_id=f"req-{code}",
        principal_id=_OWNER,
        run_id="run-1",
        params={"window_id": 1},
        code=code,
        message=f"{code} happened",
    )
    assert outcome.outcome == "no_effect", code


@pytest.mark.parametrize(
    "code",
    [
        "denied",
        "route_not_portal",
        "route_not_atspi",
        "backend_error",
        "unverified",
        "request_timeout",
        "internal_error",
        "desktop_unavailable",
        # Codex #213 wave 4, P2 4780436813: window_not_focused is raised
        # by the post-click screenshot in visual-only click_at, AFTER
        # the portal click was sent — it is not a pre-dispatch code.
        "window_not_focused",
    ],
)
def test_desktop_post_dispatch_error_stays_unknown(
    recorder: BridgeEffectRecorder, code: str
) -> None:
    """Post-dispatch codes stay unknown even on a control capability:
    the input may already have been sent (denied/route checks run
    after the call; desktop_unavailable is raised by cul_mcp._call
    after the request was written, when the subprocess dies waiting
    for the reply)."""
    outcome = recorder.record_error(
        capability="host.desktop.type_text_focused",
        request_id=f"req-post-{code}",
        principal_id=_OWNER,
        run_id="run-1",
        params={"window_id": 1},
        code=code,
        message=f"{code} happened",
    )
    assert outcome.outcome == "unknown", code


@pytest.mark.parametrize("code", ["not_allowlisted", "password_field", "stale_snapshot"])
def test_desktop_pre_dispatch_code_on_other_capability_stays_unknown(
    recorder: BridgeEffectRecorder, code: str
) -> None:
    """The pre-dispatch set is capability-aware: the same code on a
    non-desktop capability proves nothing about that handler."""
    outcome = recorder.record_error(
        capability="host.fs.write",
        request_id=f"req-other-{code}",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        code=code,
        message=f"{code} happened",
    )
    assert outcome.outcome == "unknown", code


@pytest.mark.parametrize(
    "capability",
    [
        "host.desktop.observe",
        "host.desktop.list_windows",
        "host.desktop.focused_window",
        "host.desktop.screenshot",
        "host.desktop.health",
    ],
)
@pytest.mark.parametrize(
    "code",
    [
        # Codex #213 wave 8, P2 4783631577: these read failures were
        # classified unknown even though the observe handler sends no
        # input by contract (and already classifies as no_effect on
        # success without effect).
        "window_not_focused",
        "screenshot_failed",
        "window_mismatch",
        # Adjudicated boundary (same finding): even a timeout, a dead
        # backend or an unavailable indicator cannot have mutated —
        # the observe handler never dispatches input, so the error
        # proves no effect whatever the code.
        "request_timeout",
        "desktop_unavailable",
        "indicator_unavailable",
    ],
)
def test_desktop_observe_error_is_no_effect(
    recorder: BridgeEffectRecorder, capability: str, code: str
) -> None:
    """Any error on an observe capability is no_effect: the handler is
    read-only by construction, so no code — not even a timeout — can
    hide a desktop mutation."""
    outcome = recorder.record_error(
        capability=capability,
        request_id=f"req-obs-{capability}-{code}",
        principal_id=_OWNER,
        run_id="run-1",
        params={"window_id": 1},
        code=code,
        message=f"{code} happened",
    )
    assert outcome.outcome == "no_effect", (capability, code)


@pytest.mark.parametrize("code", ["window_not_focused", "screenshot_failed", "window_mismatch"])
def test_desktop_observe_error_code_on_other_capability_stays_unknown(
    recorder: BridgeEffectRecorder, code: str
) -> None:
    """The observe branch is capability-scoped too: the same code on a
    non-desktop capability proves nothing about that handler."""
    outcome = recorder.record_error(
        capability="host.fs.write",
        request_id=f"req-obs-other-{code}",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        code=code,
        message=f"{code} happened",
    )
    assert outcome.outcome == "unknown", code


def test_unknown_write_id_retry_is_unknown(recorder: BridgeEffectRecorder) -> None:
    """The daemon raises invalid_params with the message
    'unknown write_id' (no distinct wire code exists — verified in
    host_bridge/fs.py). First call: no_effect. Retry: unknown."""
    first = recorder.record_error(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt", "write_id": "w-nope"},
        code="invalid_params",
        message="unknown write_id",
    )
    assert first.outcome == "no_effect"
    retry = recorder.record_error(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt", "write_id": "w-nope"},
        code="invalid_params",
        message="unknown write_id",
    )
    assert retry.outcome == "unknown"
    record = recorder._store.get_record(int(retry.seq or 0))
    assert record is not None
    assert record["unknown_reason"] == "unknown_write_id_on_retry"


def test_process_not_found_retry_after_retention_prune_is_unknown(
    tmp_path: Path,
) -> None:
    """Codex round 8, finding 2: the retry test (has_request_id)
    must survive retention. With effect_cap=1, the timeout of
    the original kill is pruned by one foreign record — but the
    retry is still a retry: the process may be gone BECAUSE the
    first attempt killed it, so process_not_found proves
    nothing and the outcome stays unknown. Before the fix the
    retry was misread as a first call and recorded no_effect.
    A genuinely new request_id still reads no_effect."""
    store = BridgeEffectStore(tmp_path / "effects.db", effect_cap=1)
    recorder = BridgeEffectRecorder(store)
    unknown = recorder.record_transport_failure(
        capability="host.process.kill",
        request_id="kill-1",
        principal_id=_OWNER,
        run_id="run-A",
        params={"process_id": "p1"},
        reason="timeout",
    )
    assert unknown.outcome == "unknown"
    # One foreign record prunes the original unknown row (cap 1).
    foreign = recorder.record_success(
        capability="host.fs.write",
        request_id="other-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        result=_write_result(effect=_effect(seq=5, root_id="work", path="a.txt")),
    )
    assert foreign.outcome == "effect"
    assert store.get_record(int(unknown.seq or 0)) is None
    retry = recorder.record_error(
        capability="host.process.kill",
        request_id="kill-1",
        principal_id=_OWNER,
        run_id="run-A",
        params={"process_id": "p1"},
        code="process_not_found",
        message="process_not_found happened",
    )
    assert retry.outcome == "unknown"
    record = store.get_record(int(retry.seq or 0))
    assert record is not None
    assert record["unknown_reason"] == "process_not_found_on_retry"
    # A request_id never seen before is still a first call.
    first = recorder.record_error(
        capability="host.process.kill",
        request_id="kill-fresh",
        principal_id=_OWNER,
        run_id="run-A",
        params={"process_id": "p9"},
        code="process_not_found",
        message="process_not_found happened",
    )
    assert first.outcome == "no_effect"


def test_unknown_write_id_retry_after_retention_prune_is_unknown(
    tmp_path: Path,
) -> None:
    """Codex round 8, finding 2 (write side): the same
    retention hole for an unknown write session — the first
    chunk may have created parents before the timeout, so an
    unknown write_id on the retry cannot prove no_effect."""
    store = BridgeEffectStore(tmp_path / "effects.db", effect_cap=1)
    recorder = BridgeEffectRecorder(store)
    unknown = recorder.record_transport_failure(
        capability="host.fs.write",
        request_id="write-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt", "write_id": "w-1"},
        reason="timeout",
    )
    assert unknown.outcome == "unknown"
    # One foreign record prunes the original unknown row (cap 1).
    foreign = recorder.record_success(
        capability="host.fs.write",
        request_id="other-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        result=_write_result(effect=_effect(seq=5, root_id="work", path="a.txt")),
    )
    assert foreign.outcome == "effect"
    assert store.get_record(int(unknown.seq or 0)) is None
    retry = recorder.record_error(
        capability="host.fs.write",
        request_id="write-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt", "write_id": "w-1"},
        code="invalid_params",
        message="unknown write_id",
    )
    assert retry.outcome == "unknown"
    record = store.get_record(int(retry.seq or 0))
    assert record is not None
    assert record["unknown_reason"] == "unknown_write_id_on_retry"


# --- unknown resolution (owner condition 2) -----------------------------------


def test_retry_with_confirmed_effect_resolves_unknown(recorder: BridgeEffectRecorder) -> None:
    unknown = recorder.record_transport_failure(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        reason="timeout",
    )
    assert unknown.outcome == "unknown"
    effect = recorder.record_success(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        result=_write_result(effect=_effect(seq=5, root_id="work", path="a.txt")),
    )
    assert effect.outcome == "effect"
    assert effect.resolved_unknown_seqs == [unknown.seq]
    attempt = recorder._store.get_record(int(unknown.seq or 0))
    assert attempt is not None
    assert attempt["outcome"] == "unknown"
    assert attempt["resolved_by_seq"] == effect.seq


def test_kill_retry_effect_resolves_unknown(recorder: BridgeEffectRecorder) -> None:
    """Codex round 6, finding 2: the first kill raised
    TimeoutExpired after the signal landed (the client records a
    transport failure → unknown). The retry of the same request_id
    returns the confirmed kill effect → the unknown resolves to
    the effect, not to a second unknown."""
    unknown = recorder.record_transport_failure(
        capability="host.process.kill",
        request_id="kill-1",
        principal_id=_OWNER,
        run_id="run-A",
        params={"process_id": "p1"},
        reason="timeout",
    )
    assert unknown.outcome == "unknown"
    effect = recorder.record_success(
        capability="host.process.kill",
        request_id="kill-1",
        principal_id=_OWNER,
        run_id="run-A",
        params={"process_id": "p1"},
        result={
            "process_id": "p1",
            "state": "killed",
            "exit_code": None,
            "signal": None,
            "effect": _effect(
                seq=7, kind="process.kill", process_id="p1", state="killed", run_id="run-A"
            ),
        },
    )
    assert effect.outcome == "effect"
    assert effect.resolved_unknown_seqs == [unknown.seq]


def test_duplicate_effect_delivery_is_idempotent(recorder: BridgeEffectRecorder) -> None:
    first = recorder.record_success(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        result=_write_result(effect=_effect(seq=1)),
    )
    second = recorder.record_success(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        result=_write_result(effect=_effect(seq=1)),
    )
    assert first.seq == second.seq == 1
    assert second.duplicate is True
    assert recorder._store.count() == 1


# --- observations ---------------------------------------------------------------


def _seed_effect(recorder: BridgeEffectRecorder, *, seq: int = 1, kind: str = "fs.write") -> int:
    outcome = recorder.record_success(
        capability=f"host.{kind}",
        request_id=f"req-{seq}",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"}
        if kind.startswith("fs.")
        else {"process_id": "p1"},
        result=_write_result(effect=_effect(seq=seq, kind=kind, root_id="work", path="a.txt"))
        if kind.startswith("fs.")
        else {
            "process_id": "p1",
            "profile_id": "sleep",
            "state": "running",
            "started_at": "2026-11-25T00:00:00+00:00",
            "run_id": None,
            "effect": _effect(seq=seq, kind=kind, process_id="p1"),
        },
    )
    assert outcome.seq is not None
    return outcome.seq


def test_observation_attach_poll_loop(recorder: BridgeEffectRecorder) -> None:
    seq = _seed_effect(recorder)
    observation_id = recorder.attach_observation(
        effect_seq=seq,
        source=OBSERVATION_SOURCE_POLL_LOOP,
        source_ref="poll:1234",
        payload={
            "subject": "a.txt",
            "observed_at": "2026-11-25T00:01:00+00:00",
            "state": "exists",
        },
    )
    assert observation_id == 1
    record = recorder._store.get_record(seq)
    assert record is not None
    assert len(record["observations"]) == 1
    assert record["observations"][0]["source"] == "poll-loop"
    # Idempotent: the same payload again returns the same id.
    again = recorder.attach_observation(
        effect_seq=seq,
        source=OBSERVATION_SOURCE_POLL_LOOP,
        source_ref="poll:1234",
        payload={
            "subject": "a.txt",
            "observed_at": "2026-11-25T00:01:00+00:00",
            "state": "exists",
        },
    )
    assert again == observation_id


def test_observation_subject_mismatch_is_rejected(recorder: BridgeEffectRecorder) -> None:
    seq = _seed_effect(recorder)
    with pytest.raises(ValueError):
        recorder.attach_observation(
            effect_seq=seq,
            source=OBSERVATION_SOURCE_MANUAL,
            source_ref=None,
            payload={
                "subject": "other.txt",
                "observed_at": "2026-11-25T00:01:00+00:00",
                "state": "exists",
            },
        )


def test_observation_bool_window_id_is_not_a_subject(recorder: BridgeEffectRecorder) -> None:
    # Audit E03-T10 finding #7: isinstance(True, int) let a bool
    # window_id produce the bogus subject "window:True" — the bool
    # guard already exists in _window_audit and the health projection,
    # but not in _effect_subjects. An observation about "window:True"
    # must be rejected, while a real int window_id stays a subject.
    assert (
        BridgeEffectRecorder._effect_subjects(
            {"effect": {"kind": "desktop.click", "window_id": True}}
        )
        == set()
    )
    assert BridgeEffectRecorder._effect_subjects(
        {"effect": {"kind": "desktop.click", "window_id": 7}}
    ) == {"window:7"}
    outcome = recorder.record_success(
        capability="host.desktop.click_at",
        request_id="req-click-bool",
        principal_id=_OWNER,
        run_id=None,
        params={"window_id": True, "screenshot_id": "s1", "x": 10, "y": 20},
        result={"effect": _effect(seq=1, kind="desktop.click", window_id=True)},
    )
    assert outcome.outcome == "effect"
    assert outcome.seq is not None
    with pytest.raises(ValueError):
        recorder.attach_observation(
            effect_seq=outcome.seq,
            source=OBSERVATION_SOURCE_MANUAL,
            source_ref=None,
            payload={
                "subject": "window:True",
                "observed_at": "2026-11-25T00:01:00+00:00",
                "state": "exists",
            },
        )


def test_observation_for_stop_accepts_a_listed_process(recorder: BridgeEffectRecorder) -> None:
    outcome = recorder.record_success(
        capability="host.process.stop",
        request_id="req-stop",
        principal_id=_OWNER,
        run_id="run-1",
        params={"run_id": "run-1"},
        result={
            "run_id": "run-1",
            "processes": [{"process_id": "p9", "state": "killed", "exit_code": None, "signal": 15}],
            "all_final": True,
            "effect": _effect(
                seq=1,
                kind="process.stop",
                run_id="run-1",
                processes=[
                    {"process_id": "p9", "state": "killed", "exit_code": None, "signal": 15}
                ],
                all_final=True,
                mark_set=True,
            ),
        },
    )
    assert outcome.seq is not None
    # The run itself and any process the stop listed are valid subjects.
    recorder.attach_observation(
        effect_seq=outcome.seq,
        source=OBSERVATION_SOURCE_POLL_LOOP,
        source_ref=None,
        payload={
            "subject": "run-1",
            "observed_at": "2026-11-25T00:01:00+00:00",
            "state": "stopped",
        },
    )
    recorder.attach_observation(
        effect_seq=outcome.seq,
        source=OBSERVATION_SOURCE_POLL_LOOP,
        source_ref=None,
        payload={"subject": "p9", "observed_at": "2026-11-25T00:01:00+00:00", "state": "killed"},
    )
    with pytest.raises(ValueError):
        recorder.attach_observation(
            effect_seq=outcome.seq,
            source=OBSERVATION_SOURCE_POLL_LOOP,
            source_ref=None,
            payload={
                "subject": "p-other",
                "observed_at": "2026-11-25T00:01:00+00:00",
                "state": "running",
            },
        )


def test_observation_binder_source_is_a_tag_only_seam(recorder: BridgeEffectRecorder) -> None:
    """C-V1: the generic mechanism accepts the binder source tag,
    but there is NO binder field mapping in T08 — the mapping
    arrives with the E05-T02 binder. The test pins the seam: the
    tag attaches through the generic path, and no helper converts
    a binder outcome into an observation."""
    seq = _seed_effect(recorder)
    observation_id = recorder.attach_observation(
        effect_seq=seq,
        source=OBSERVATION_SOURCE_BINDER,
        source_ref="binder:rev-abc",
        payload={
            "subject": "a.txt",
            "observed_at": "2026-11-25T00:01:00+00:00",
            "state": "exists",
        },
    )
    assert observation_id == 1
    # No binder-mapping helper exists on the recorder.
    assert not hasattr(recorder, "attach_binder_observation")
    assert not hasattr(recorder, "binder_to_observation")


def test_observation_payload_must_be_metadata_only(recorder: BridgeEffectRecorder) -> None:
    seq = _seed_effect(recorder)
    with pytest.raises(ValueError):
        recorder.attach_observation(
            effect_seq=seq,
            source=OBSERVATION_SOURCE_MANUAL,
            source_ref=None,
            payload={
                "subject": "a.txt",
                "observed_at": "2026-11-25T00:01:00+00:00",
                "state": "exists",
                "content": "file bytes must never be an observation field",
            },
        )
    with pytest.raises(ValueError):
        recorder.attach_observation(
            effect_seq=seq,
            source=OBSERVATION_SOURCE_MANUAL,
            source_ref=None,
            payload={
                "subject": "a.txt",
                "observed_at": "2026-11-25T00:01:00+00:00",
                "state": "exists",
                "detail": "x" * 1025,
            },
        )


# --- audit gap (owner condition 4) ----------------------------------------------


def test_persist_failure_becomes_audit_gap_not_an_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = BridgeEffectStore(tmp_path / "effects.db")
    recorder = BridgeEffectRecorder(store)

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("injected store failure")

    monkeypatch.setattr(store, "record_call", _boom)
    outcome = recorder.record_success(
        capability="host.fs.write",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt"},
        result=_write_result(effect=_effect(seq=1)),
    )
    assert outcome.outcome == "effect"
    assert outcome.seq is None
    assert outcome.audit_gap is True


def test_error_retry_lookup_failure_is_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex round 1, finding 3: when the journal cannot be read
    (locked, schema unavailable), the retry lookup must not raise
    out of record_error and replace the typed bridge error. The
    history is unverifiable, so the call is classified as a retry
    (fail-closed: process_not_found is unknown, not no_effect),
    and the row is still persisted through _persist."""
    store = BridgeEffectStore(tmp_path / "effects.db")
    recorder = BridgeEffectRecorder(store)

    def _boom(request_id: str) -> bool:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "has_request_id", _boom)
    outcome = recorder.record_error(
        capability="host.process.kill",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"process_id": "p1"},
        code="process_not_found",
        message="process_not_found happened",
    )
    assert outcome.outcome == "unknown"
    assert outcome.seq is not None
    assert outcome.audit_gap is False
    record = store.get_record(int(outcome.seq or 0))
    assert record is not None
    assert record["unknown_reason"] == "process_not_found_on_retry"


def test_error_retry_lookup_and_persist_failure_keeps_bridge_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex round 1, finding 3, journal fully down: both the
    retry lookup and the persist fail. record_error still returns
    a fail-closed outcome with audit_gap=True instead of raising
    — the caller (BridgeClient) then raises RecordedBridgeError
    with the ORIGINAL bridge code, never the SQLite error."""
    store = BridgeEffectStore(tmp_path / "effects.db")
    recorder = BridgeEffectRecorder(store)

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("injected store failure")

    monkeypatch.setattr(store, "has_request_id", _boom)
    monkeypatch.setattr(store, "record_call", _boom)
    outcome = recorder.record_error(
        capability="host.process.kill",
        request_id="req-1",
        principal_id=_OWNER,
        run_id=None,
        params={"process_id": "p1"},
        code="process_not_found",
        message="process_not_found happened",
    )
    assert outcome.outcome == "unknown"
    assert outcome.seq is None
    assert outcome.audit_gap is True


# --- unknown resolution binding / long-path params (Codex round 4) -------------


def test_cross_principal_effect_does_not_resolve_unknown(recorder: BridgeEffectRecorder) -> None:
    """Codex round 4, finding 1, end to end: Alice times out on
    host.fs.write/run-a; Bob's confirmed host.process.stop/run-b
    reuses the same request_id. Bob's effect must not resolve
    Alice's unknown — it proves nothing about her operation, and
    her row must stay visible under outcome=unknown."""
    unknown = recorder.record_transport_failure(
        capability="host.fs.write",
        request_id="shared-id",
        principal_id="alice",
        run_id="run-a",
        params={"root_id": "work", "path": "a.txt"},
        reason="timeout",
    )
    assert unknown.outcome == "unknown"
    effect = recorder.record_success(
        capability="host.process.stop",
        request_id="shared-id",
        principal_id="bob",
        run_id="run-b",
        params={"run_id": "run-b"},
        result={
            "run_id": "run-b",
            "processes": [],
            "mark_set": True,
            "effect": _effect(
                seq=9, kind="process.stop", principal_id="bob", run_id="run-b", processes=[]
            ),
        },
    )
    assert effect.outcome == "effect"
    assert effect.resolved_unknown_seqs == []
    attempt = recorder._store.get_record(int(unknown.seq or 0))
    assert attempt is not None
    assert attempt["outcome"] == "unknown"
    assert attempt["resolved_by_seq"] is None
    assert attempt["resolved_at"] is None


def test_long_path_survives_sanitize_as_preview(recorder: BridgeEffectRecorder) -> None:
    """Codex round 4, finding 4: a path longer than 256 bytes is
    turned into a preview dict by sanitize_record, and the
    projection filter then dropped the field entirely — on a
    timeout path (no effect block) the journal lost the only
    pointer to the file whose state must be checked before a
    retry. The field must survive as a bounded string preview."""
    long_path = "/".join(["nested"] * 40 + ["file.txt"])
    assert len(long_path.encode("utf-8")) > 256
    outcome = recorder.record_transport_failure(
        capability="host.fs.write",
        request_id="req-long-path",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": long_path, "commit": True},
        reason="timeout",
    )
    assert outcome.outcome == "unknown"
    record = recorder._store.get_record(int(outcome.seq or 0))
    assert record is not None
    params = record["params"]
    assert isinstance(params, dict)
    assert "path" in params  # red before the fix: the field is dropped
    kept = params["path"]
    assert isinstance(kept, str)
    assert kept.startswith("nested/nested/nested")
    assert kept.endswith("…[truncated]")


def test_long_dest_path_survives_sanitize_as_preview(recorder: BridgeEffectRecorder) -> None:
    """Same shape as finding 4 for host.fs.move: a long dest_path
    must not vanish from the journal on a timeout either."""
    long_dest = "/".join(["nested"] * 40 + ["moved.txt"])
    assert len(long_dest.encode("utf-8")) > 256
    outcome = recorder.record_transport_failure(
        capability="host.fs.move",
        request_id="req-long-dest",
        principal_id=_OWNER,
        run_id=None,
        params={"root_id": "work", "path": "a.txt", "dest_path": long_dest},
        reason="timeout",
    )
    assert outcome.outcome == "unknown"
    record = recorder._store.get_record(int(outcome.seq or 0))
    assert record is not None
    params = record["params"]
    assert isinstance(params, dict)
    assert "dest_path" in params
    kept = params["dest_path"]
    assert isinstance(kept, str)
    assert kept.startswith("nested/nested/nested")
    assert kept.endswith("…[truncated]")


# --- E03-T10 Codex fix-pass (P2): record the actual desktop-read scope ---
# --- focused_window / list_windows / observe result metadata + both
# --- full-capture flags on screenshot.


def _window(
    window_id: int,
    app_id: str | None = "org.gnome.TextEditor",
    *,
    title: str = "Secret doc title",
) -> dict[str, object]:
    return {
        "window_id": window_id,
        "app_id": app_id,
        "title": title,
        "bounds": {"x": 0, "y": 0, "width": 800, "height": 600},
        "client_type": "wayland",
        "backend": "cul",
        "focused": window_id == 3,
        "hidden": False,
        "pid": 1234,
        "wm_class": "text-editor",
    }


def _stored_params(recorder: BridgeEffectRecorder, seq: int) -> dict[str, object]:
    record = recorder._store.get_record(seq)
    assert record is not None
    params = record["params"]
    assert isinstance(params, dict)
    return params


def test_screenshot_projection_keeps_both_full_capture_flags(
    recorder: BridgeEffectRecorder,
) -> None:
    outcome = recorder.record_success(
        capability="host.desktop.screenshot",
        request_id="req-shot-1",
        principal_id=_OWNER,
        run_id="run-1",
        params={"window_id": 7, "full_screen": True},
        result={
            "screenshot": {
                "screenshot_id": "shot-1",
                "width": 1280,
                "height": 720,
                "coordinate_width": 2560,
                "coordinate_height": 1440,
                "scale": 0.5,
                "source": "xdg-desktop-portal",
                "bytes": 1234,
                "sha256": "a" * 64,
                "root_id": "work",
                "path": "shots/shot-1",
                "target_window_id": 7,
                "cropped_to_window": False,
            },
            "cropped_to_window": False,
            "source": "xdg-desktop-portal",
        },
    )
    assert outcome.outcome == "no_effect"
    params = _stored_params(recorder, outcome.seq or 0)
    # Both spellings of the full-capture flag are request metadata: a
    # full-desktop capture with a window_id must not look window-targeted.
    assert params["window_id"] == 7
    assert params["full_screen"] is True
    result = params.get("result")
    assert isinstance(result, dict)
    assert result["screenshot_id"] == "shot-1"
    assert result["target_window_id"] == 7
    assert result["cropped_to_window"] is False


def test_screenshot_full_desktop_flag_still_projected(
    recorder: BridgeEffectRecorder,
) -> None:
    outcome = recorder.record_success(
        capability="host.desktop.screenshot",
        request_id="req-shot-2",
        principal_id=_OWNER,
        run_id="run-1",
        params={"full_desktop": True},
        result={
            "screenshot": {
                "screenshot_id": "shot-2",
                "source": "xdg-desktop-portal",
                "target_window_id": None,
                "cropped_to_window": False,
            },
            "cropped_to_window": False,
            "source": "xdg-desktop-portal",
        },
    )
    assert outcome.outcome == "no_effect"
    params = _stored_params(recorder, outcome.seq or 0)
    assert params["full_desktop"] is True
    result = params.get("result")
    assert isinstance(result, dict)
    assert result["target_window_id"] is None


def test_focused_window_records_actual_window_without_title(
    recorder: BridgeEffectRecorder,
) -> None:
    outcome = recorder.record_success(
        capability="host.desktop.focused_window",
        request_id="req-fw-1",
        principal_id=_OWNER,
        run_id="run-1",
        params={},
        result={"window": _window(3)},
    )
    assert outcome.outcome == "no_effect"
    params = _stored_params(recorder, outcome.seq or 0)
    result = params.get("result")
    assert isinstance(result, dict)
    assert result["window_id"] == 3
    assert result["app_id"] == "org.gnome.TextEditor"
    assert result["focused"] is True
    assert result["client_type"] == "wayland"
    assert json.dumps(params).find("Secret doc title") == -1


def test_focused_window_none_records_no_window(
    recorder: BridgeEffectRecorder,
) -> None:
    outcome = recorder.record_success(
        capability="host.desktop.focused_window",
        request_id="req-fw-2",
        principal_id=_OWNER,
        run_id="run-1",
        params={},
        result={"window": None},
    )
    assert outcome.outcome == "no_effect"
    params = _stored_params(recorder, outcome.seq or 0)
    result = params.get("result")
    assert isinstance(result, dict)
    assert result["window_id"] is None


def test_list_windows_records_bounded_window_list_without_titles(
    recorder: BridgeEffectRecorder,
) -> None:
    windows = [_window(i, app_id=f"org.example.App{i}") for i in range(1, 41)]
    outcome = recorder.record_success(
        capability="host.desktop.list_windows",
        request_id="req-lw-1",
        principal_id=_OWNER,
        run_id="run-1",
        params={},
        result={"windows": windows},
    )
    assert outcome.outcome == "no_effect"
    params = _stored_params(recorder, outcome.seq or 0)
    result = params.get("result")
    assert isinstance(result, dict)
    assert result["window_count"] == 40
    listed = result["windows"]
    assert isinstance(listed, list)
    assert len(listed) == 32
    assert listed[0]["window_id"] == 1
    assert listed[0]["app_id"] == "org.example.App1"
    assert json.dumps(params).find("Secret doc title") == -1


def test_list_windows_records_actual_total_and_truncated(
    recorder: BridgeEffectRecorder,
) -> None:
    # Codex #213 wave 4, P2 4780436829: the handler pages at 32 windows
    # and reports the real total in result["count"] + result["truncated"],
    # but the projection stored window_count = len(page) (32 for 100
    # windows) and dropped both fields. The read-audit must record what
    # the answer actually disclosed.
    windows = [_window(i, app_id=f"org.example.App{i}") for i in range(1, 33)]
    outcome = recorder.record_success(
        capability="host.desktop.list_windows",
        request_id="req-lw-2",
        principal_id=_OWNER,
        run_id="run-1",
        params={},
        result={"windows": windows, "count": 100, "truncated": True},
    )
    assert outcome.outcome == "no_effect"
    params = _stored_params(recorder, outcome.seq or 0)
    result = params.get("result")
    assert isinstance(result, dict)
    assert result["window_count"] == 100
    assert result["truncated"] is True
    listed = result["windows"]
    assert isinstance(listed, list)
    assert len(listed) == 32


def test_observe_records_actual_window_and_tree_size_without_content(
    recorder: BridgeEffectRecorder,
) -> None:
    outcome = recorder.record_success(
        capability="host.desktop.observe",
        request_id="req-obs-1",
        principal_id=_OWNER,
        run_id="run-1",
        params={"window_id": 3},
        result={
            "snapshot_id": "snap-1",
            "app_id": "org.gnome.TextEditor",
            "window": _window(3),
            "nodes": [
                {
                    "index": 0,
                    "role": "text box",
                    "name": "Secret field name",
                    "text": "TOP-SECRET-TEXT",
                    "value": "TOP-SECRET-VALUE",
                }
            ],
            "node_count": 1,
            "truncated": False,
            "has_tree": True,
            "tree_scoped": True,
            "backend": "cul",
            "screenshot": {
                "screenshot_id": "shot-9",
                "source": "xdg-desktop-portal",
                "target_window_id": 3,
            },
        },
    )
    assert outcome.outcome == "no_effect"
    params = _stored_params(recorder, outcome.seq or 0)
    assert params["window_id"] == 3
    result = params.get("result")
    assert isinstance(result, dict)
    assert result["snapshot_id"] == "snap-1"
    assert result["app_id"] == "org.gnome.TextEditor"
    assert result["window_id"] == 3
    assert result["node_count"] == 1
    assert result["truncated"] is False
    assert result["screenshot_id"] == "shot-9"
    stored = json.dumps(params)
    assert stored.find("Secret field name") == -1
    assert stored.find("TOP-SECRET-TEXT") == -1
    assert stored.find("TOP-SECRET-VALUE") == -1
    assert stored.find("Secret doc title") == -1


# --- host.desktop.health result metadata (Codex #213 wave 7, P2 4782114079).


def _health_observation(
    *,
    op: str = "host.desktop.click_at",
    run_id: str = "run-1",
    app_id: str | None = "org.gnome.TextEditor",
    window_id: int | None = 1,
    snapshot_id: str | None = "snap-9",
    error: str | None = None,
) -> dict[str, object]:
    observed: dict[str, object] = {
        "window_id": window_id,
        "app_id": app_id,
        "focused": True,
        "snapshot_id": snapshot_id,
    }
    if error is not None:
        observed["error"] = error
    return {
        "op": op,
        "principal_id": _OWNER,
        "run_id": run_id,
        "window_id": window_id,
        "app_id": app_id,
        "observed": observed,
        "at": "2026-12-03T00:00:00+00:00",
    }


def test_health_records_unverified_observations_without_error_text(
    recorder: BridgeEffectRecorder,
) -> None:
    # Codex #213 wave 7, P2 4782114079: health() discloses up to eight
    # unverified observations (run/app/window + snapshot metadata) and
    # the read-audit must record which apps and windows were disclosed
    # — like the other four desktop reads. observed.error is arbitrary
    # exception text and must never enter the journal; `at` and
    # principal_id already live in the call record and are not duplicated.
    outcome = recorder.record_success(
        capability="host.desktop.health",
        request_id="req-health-1",
        principal_id=_OWNER,
        run_id="run-1",
        params={},
        result={
            "available": True,
            "unverified_observations": [
                _health_observation(),
                _health_observation(
                    op="host.desktop.press_key",
                    run_id="run-2",
                    window_id=2,
                    snapshot_id=None,
                    error="SECRET-EXC-TEXT",
                ),
            ],
        },
    )
    assert outcome.outcome == "no_effect"
    params = _stored_params(recorder, outcome.seq or 0)
    result = params.get("result")
    assert isinstance(result, dict)
    observations = result["observations"]
    assert isinstance(observations, list)
    assert observations == [
        {
            "op": "host.desktop.click_at",
            "run_id": "run-1",
            "app_id": "org.gnome.TextEditor",
            "window_id": 1,
            "snapshot_id": "snap-9",
        },
        {
            "op": "host.desktop.press_key",
            "run_id": "run-2",
            "app_id": "org.gnome.TextEditor",
            "window_id": 2,
        },
    ]
    stored = json.dumps(params)
    assert stored.find("SECRET-EXC-TEXT") == -1


def test_health_with_no_observations_records_nothing(
    recorder: BridgeEffectRecorder,
) -> None:
    # Codex #213 wave 7, P2 4782114079: the file's own empty -> None
    # convention (as in observe) — a health answer with no observations
    # discloses nothing to audit.
    outcome = recorder.record_success(
        capability="host.desktop.health",
        request_id="req-health-2",
        principal_id=_OWNER,
        run_id="run-1",
        params={},
        result={"available": True, "unverified_observations": []},
    )
    assert outcome.outcome == "no_effect"
    params = _stored_params(recorder, outcome.seq or 0)
    assert params.get("result") is None


def test_health_observations_capped_at_eight(
    recorder: BridgeEffectRecorder,
) -> None:
    # Codex #213 wave 7, P2 4782114079: the projection caps at 8, matching
    # health()'s own cap on the records it returns.
    observations = [_health_observation(run_id=f"run-{i}", window_id=i) for i in range(10)]
    outcome = recorder.record_success(
        capability="host.desktop.health",
        request_id="req-health-3",
        principal_id=_OWNER,
        run_id="run-1",
        params={},
        result={"available": True, "unverified_observations": observations},
    )
    assert outcome.outcome == "no_effect"
    params = _stored_params(recorder, outcome.seq or 0)
    result = params.get("result")
    assert isinstance(result, dict)
    projected = result["observations"]
    assert isinstance(projected, list)
    assert len(projected) == 8
    assert projected[0]["run_id"] == "run-0"
    assert projected[7]["run_id"] == "run-7"


@pytest.mark.parametrize(
    "capability",
    [
        "host.desktop.click_at",
        "host.desktop.type_text_focused",
        "host.desktop.press_key",
    ],
)
def test_truncated_tree_is_no_effect_on_control_capabilities(
    recorder: BridgeEffectRecorder, capability: str
) -> None:
    """Codex #213 wave 10, P2 4786068885: truncated_tree is raised
    strictly pre-dispatch (after _pre_dispatch reads, before any
    backend input call) by _require_complete_tree on exactly these
    three handlers — a fail-closed refusal that proves no effect, so
    it belongs in DESKTOP_PRE_DISPATCH_NO_EFFECT_CODES instead of
    being journaled as unknown."""
    outcome = recorder.record_error(
        capability=capability,
        request_id=f"req-truncated-{capability}",
        principal_id=_OWNER,
        run_id="run-1",
        params={"window_id": 1},
        code="truncated_tree",
        message="truncated_tree happened",
    )
    assert outcome.outcome == "no_effect", capability


@pytest.mark.parametrize(
    "capability",
    [
        "host.desktop.activate_window",
        "host.desktop.click",
        "host.desktop.click_at",
        "host.desktop.set_text",
        "host.desktop.type_text_focused",
        "host.desktop.press_key",
    ],
)
def test_tree_not_scoped_is_no_effect_on_control_capabilities(
    recorder: BridgeEffectRecorder, capability: str
) -> None:
    """Codex #213 wave 11, P1 4787993784: tree_not_scoped is raised
    strictly pre-dispatch (in _pre_dispatch itself, after the fresh
    tree read, before any backend input call) on all six control
    branches — a fail-closed refusal that proves no effect, so it
    belongs in DESKTOP_PRE_DISPATCH_NO_EFFECT_CODES instead of being
    journaled as unknown."""
    outcome = recorder.record_error(
        capability=capability,
        request_id=f"req-unscoped-{capability}",
        principal_id=_OWNER,
        run_id="run-1",
        params={"window_id": 1},
        code="tree_not_scoped",
        message="tree_not_scoped happened",
    )
    assert outcome.outcome == "no_effect", capability
