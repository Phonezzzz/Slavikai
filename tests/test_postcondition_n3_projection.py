"""E05-T04 §9-N3: the postcondition bar stores references, never raw argv or file content.

A recorded postcondition keeps only what recovery can rebuild without forbidden
data (Negative 3: file contents, argv/env, stdout never land in RunState). A
check that cannot be projected safely is withheld at write time; the resume
count guard then refuses the short bar instead of verifying against a smaller
one (``resume_postconditions_unavailable``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.mwv.verifier_runtime import CANONICAL_CHECK_COMMAND, CANONICAL_CHECK_VERSION
from core.postconditions import (
    CustomCommandParams,
    DirExistsParams,
    FileAbsentParams,
    FileContentMatchesParams,
    FileExistsParams,
    Postcondition,
    PostconditionKind,
    ProcessExitParams,
    ProcessRunningParams,
    ServiceStateParams,
    UnstorablePostconditionError,
    postcondition_from_record,
    postcondition_record,
)
from core.run_state_recorder import RunOperatingStateRecorder
from core.run_state_recovery import (
    DurablePauseRefused,
    _restored_postconditions,
    restore_pause,
)
from core.task_run_storage import TaskRunStore
from shared.task_run import (
    CONTINUATION_SCHEMA_VERSION,
    RunContinuationState,
    RunOperatingState,
    RunPostconditionRecord,
    RunScope,
    canonical_json,
    sha256_hex,
)

SCOPE = RunScope("owner@example.com", "session-1")
DIGEST = "0123456789abcdef" * 4  # Valid-format SHA-256 digest (harmless test data).
FINGERPRINT = "a" * 64
SECRET = "tok_live_9f27d41c-secret"


def _store(path: Path) -> TaskRunStore:
    return TaskRunStore(path)


def _admitted(store: TaskRunStore):
    return store.admit(
        scope=SCOPE,
        request_key="request-1",
        goal="persist the run state",
        mode="act",
        request_fingerprint=FINGERPRINT,
    )


def _canonical_check(hash_value: str | None = DIGEST) -> Postcondition:
    return Postcondition(
        kind=PostconditionKind.CUSTOM_COMMAND,
        params=CustomCommandParams(
            argv=tuple(CANONICAL_CHECK_COMMAND), criterion_sha256=hash_value
        ),
    )


def test_custom_command_record_drops_argv() -> None:
    record = postcondition_record(_canonical_check(DIGEST))
    assert record.check == {
        "kind": "custom_command",
        "params": {"criterion_sha256": DIGEST, "criterion_version": CANONICAL_CHECK_VERSION},
    }
    assert "argv" not in repr(record.to_payload())
    assert record.revision == sha256_hex(canonical_json(record.check))


def test_custom_command_record_round_trips_canonical() -> None:
    check = _canonical_check(DIGEST).with_revision()
    restored = postcondition_from_record(postcondition_record(check).check).with_revision()
    assert restored == check
    assert restored.revision() == check.revision()


def test_custom_command_record_withholds_non_canonical_argv() -> None:
    check = Postcondition(
        kind=PostconditionKind.CUSTOM_COMMAND,
        params=CustomCommandParams(argv=("make", "test", SECRET), criterion_sha256="x"),
    )
    with pytest.raises(UnstorablePostconditionError):
        postcondition_record(check)


def test_file_content_matches_record_withheld() -> None:
    check = Postcondition(
        kind=PostconditionKind.FILE_CONTENT_MATCHES,
        params=FileContentMatchesParams(path="notes.txt", expected="s3cr3t-content"),
    )
    with pytest.raises(UnstorablePostconditionError):
        postcondition_record(check)


@pytest.mark.parametrize(
    "check",
    [
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS, params=FileExistsParams(path="README.md")
        ),
        Postcondition(kind=PostconditionKind.FILE_ABSENT, params=FileAbsentParams(path="gone.txt")),
        Postcondition(kind=PostconditionKind.DIR_EXISTS, params=DirExistsParams(path="src")),
        Postcondition(
            kind=PostconditionKind.PROCESS_RUNNING,
            params=ProcessRunningParams(process_id="proc-1"),
        ),
        Postcondition(
            kind=PostconditionKind.PROCESS_EXIT,
            params=ProcessExitParams(process_id="proc-1", expected_exit_code=0),
        ),
        Postcondition(
            kind=PostconditionKind.SERVICE_STATE,
            params=ServiceStateParams(
                unit="x.service", scope="user", expected_active_state="active"
            ),
        ),
    ],
)
def test_safe_kinds_record_unchanged(check: Postcondition) -> None:
    record = postcondition_record(check)
    assert record.check == {"kind": check.kind.value, "params": check.params.to_json()}
    assert record.revision == check.revision()


def test_old_record_with_argv_still_reads() -> None:
    """Records written before the projection still carry argv and read back exactly."""
    check = Postcondition(
        kind=PostconditionKind.CUSTOM_COMMAND,
        params=CustomCommandParams(argv=("make", "test"), criterion_sha256="abc"),
    ).with_revision()
    record = RunPostconditionRecord(
        check={"kind": check.kind.value, "params": check.params.to_json()},
        revision=check.revision(),
    )
    assert postcondition_from_record(record.check).with_revision() == check


def test_recorder_withholds_unstorable_check(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    recorder = RunOperatingStateRecorder(store, SCOPE, run.task_run_id)
    recorder.record_postconditions(
        [
            Postcondition(
                kind=PostconditionKind.FILE_EXISTS, params=FileExistsParams(path="README.md")
            ),
            Postcondition(
                kind=PostconditionKind.FILE_CONTENT_MATCHES,
                params=FileContentMatchesParams(path="notes.txt", expected="s3cr3t-content"),
            ),
        ]
    )
    stored = _store(path).run_state(SCOPE, run.task_run_id).postconditions
    assert len(stored) == 1
    assert stored[0].check == {"kind": "file_exists", "params": {"path": "README.md"}}
    assert "s3cr3t" not in repr(stored[0].to_payload())


def test_restored_bar_reads_back_after_restart(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    recorder = RunOperatingStateRecorder(store, SCOPE, run.task_run_id)
    bar = [
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS, params=FileExistsParams(path="README.md")
        ),
        _canonical_check(DIGEST),
    ]
    recorder.record_postconditions(bar)
    # Fresh store instance on the same file: the restart.
    state = _store(path).run_state(SCOPE, run.task_run_id)
    restored = _restored_postconditions(state)
    assert restored == tuple(check.with_revision() for check in bar)


def test_short_bar_after_withhold_refuses_resume(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    recorder = RunOperatingStateRecorder(store, SCOPE, run.task_run_id)
    recorder.record_postconditions(
        [
            Postcondition(
                kind=PostconditionKind.FILE_EXISTS, params=FileExistsParams(path="README.md")
            ),
            Postcondition(
                kind=PostconditionKind.FILE_CONTENT_MATCHES,
                params=FileContentMatchesParams(path="notes.txt", expected="s3cr3t-content"),
            ),
        ]
    )
    state = _store(path).run_state(SCOPE, run.task_run_id)
    assert len(state.postconditions) == 1
    continuation = RunContinuationState(
        schema_version=CONTINUATION_SCHEMA_VERSION,
        pending_subject=None,
        operation_ids=(),
        observation_ids=(),
        next_step=1,
        goal="resume the run",
        run_id=run.task_run_id,
        postconditions_declared=2,
    )
    with pytest.raises(DurablePauseRefused) as refused:
        restore_pause(
            RunOperatingState(continuation=continuation, postconditions=state.postconditions)
        )
    assert refused.value.code == "resume_postconditions_unavailable"


@pytest.mark.parametrize(
    "bad_digest", ["not-a-digest", "a" * 63, "A" * 64, "0123456789abcdef" * 4 + "0"]
)
def test_custom_command_record_withholds_bad_format_digest(bad_digest: str) -> None:
    """A criterion value that is not a verified SHA-256 digest is never stored."""
    with pytest.raises(UnstorablePostconditionError):
        postcondition_record(_canonical_check(bad_digest))


def test_projected_record_with_bad_format_digest_refuses_read() -> None:
    """A stored record carrying a non-digest criterion value refuses at read."""
    record = {
        "kind": "custom_command",
        "params": {
            "criterion_sha256": "not-a-digest",
            "criterion_version": CANONICAL_CHECK_VERSION,
        },
    }
    with pytest.raises(ValueError, match="SHA-256 digest"):
        postcondition_from_record(record)


def test_projected_record_with_unknown_version_refuses_read() -> None:
    """A record pinned to another criterion version refuses at read."""
    record = {
        "kind": "custom_command",
        "params": {"criterion_sha256": DIGEST, "criterion_version": CANONICAL_CHECK_VERSION + 1},
    }
    with pytest.raises(ValueError, match="criterion_version"):
        postcondition_from_record(record)


def test_projected_record_without_version_refuses_read() -> None:
    """A projected record without a pinned version refuses at read."""
    record = {
        "kind": "custom_command",
        "params": {"criterion_sha256": DIGEST},
    }
    with pytest.raises(ValueError, match="criterion_version"):
        postcondition_from_record(record)


def test_projected_record_pins_criterion_version() -> None:
    record = postcondition_record(_canonical_check(DIGEST))
    assert record.check["params"]["criterion_version"] == CANONICAL_CHECK_VERSION


def test_stale_version_bar_refuses_resume_before_claim(tmp_path: Path) -> None:
    """A bar pinned to another criterion version refuses in the prove step.

    ``restore_pause`` rebuilds the bar before any claim, so the refusal
    leaves the run untouched and no effect is dispatched.
    """
    stale = RunPostconditionRecord(
        check={
            "kind": "custom_command",
            "params": {
                "criterion_sha256": DIGEST,
                "criterion_version": CANONICAL_CHECK_VERSION + 1,
            },
        },
        revision=sha256_hex(
            canonical_json(
                {
                    "kind": "custom_command",
                    "params": {
                        "criterion_sha256": DIGEST,
                        "criterion_version": CANONICAL_CHECK_VERSION + 1,
                    },
                }
            )
        ),
    )
    continuation = RunContinuationState(
        schema_version=CONTINUATION_SCHEMA_VERSION,
        pending_subject=None,
        operation_ids=(),
        observation_ids=(),
        next_step=1,
        goal="resume the run",
        run_id="run-1",
        postconditions_declared=1,
    )
    with pytest.raises(DurablePauseRefused) as refused:
        restore_pause(RunOperatingState(continuation=continuation, postconditions=(stale,)))
    assert refused.value.code == "run_state_corrupt"


def test_custom_command_record_with_none_hash_round_trips() -> None:
    """No trusted hash (F2): the projection stores None and reads back exactly."""
    check = _canonical_check(None).with_revision()
    restored = postcondition_from_record(postcondition_record(check).check).with_revision()
    assert restored == check
    assert restored.params.criterion_sha256 is None
