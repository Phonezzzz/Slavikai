"""Bounded settlement facts: run_stop and plan_cancel are typed
small facts (RunStopOutcome.to_payload plus stream_id; the
plan-cancel fact) persisted and returned whole in every workflow
snapshot, SSE event, resync and export. The hub stored any dict
as supplied -- unknown keys, arbitrary nesting, unbounded
strings/collections -- shallow-copied, so one oversize fact grew
every snapshot without limit and caller mutation of a nested
block rewrote the stored fact. Facts are normalized at the
normalize ingresses to the producer contract: core booleans only
as exact bools (never invented, so an unreadable fact still reads
unknown, never settled; an unconfirmed warning is never
dropped), oversize optional fields/collections not recorded
whole and never truncated, deep copies on read.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest

from server.ui_hub import (
    MAX_SETTLEMENT_CODE_CHARS,
    MAX_SETTLEMENT_COVERS,
    MAX_SETTLEMENT_EVIDENCE_CHARS,
    MAX_SETTLEMENT_ID_CHARS,
    MAX_SETTLEMENT_TARGET_CHARS,
    MAX_SETTLEMENT_TARGETS,
    MAX_SETTLEMENT_UPDATED_AT_CHARS,
    UIHub,
)
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from shared.identity import principal_id_for_email
from shared.models import JSONValue

OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")
STAMP = "2026-01-01T00:00:00+00:00"
PLAN: dict[str, JSONValue] = {"plan_id": "plan-1", "status": "running"}
TASK: dict[str, JSONValue] = {
    "task_id": "task-1",
    "plan_id": "plan-1",
    "plan_hash": "hash-1",
    "status": "running",
}


def _run_stop(**overrides: JSONValue) -> dict[str, JSONValue]:
    fact: dict[str, JSONValue] = {
        "run_id": "run-1",
        "covers": ["host_bridge_processes", "workspace_processes"],
        "attempted": True,
        "settled": False,
        "unconfirmed": True,
        "reason": "unconfirmed_stop",
        "desktop": {"stopped": False, "unconfirmed": True},
        "error": None,
        "effect_seq": 7,
        "effect_outcome": "unknown",
        "workspace_processes": {
            "principal_id": OWNER,
            "run_id": "run-1",
            "requested": True,
            "outcome": "unconfirmed",
            "target_outcomes": {"workspace:proc-1": "unconfirmed"},
            "stopped": False,
            "unconfirmed": True,
            "reason_code": "unconfirmed",
            "expected_targets": ["workspace:proc-1"],
            "targets": [
                {
                    "target": "workspace:proc-1",
                    "state": "unconfirmed",
                    "evidence": "kill_unconfirmed",
                    "version": 1,
                    "updated_at": STAMP,
                }
            ],
            "census_complete": True,
        },
        "stream_id": "stream-1",
    }
    fact.update(overrides)
    return fact


def _plan_cancel(**overrides: JSONValue) -> dict[str, JSONValue]:
    fact: dict[str, JSONValue] = {
        "attempted": True,
        "settled": False,
        "unconfirmed": True,
        "plan_id": "plan-1",
        "task_id": "task-1",
        "reason_code": "cancel_unconfirmed",
    }
    fact.update(overrides)
    return fact


async def _hub_with_plan() -> tuple[UIHub, str]:
    hub = UIHub(storage=InMemoryUISessionStorage())
    session_id = await hub.create_session(OWNER)
    await hub.set_session_workflow(
        session_id, mode="plan", active_plan=dict(PLAN), active_task=dict(TASK)
    )
    return hub, session_id


def test_bounds_mirror_producer_contracts() -> None:
    assert MAX_SETTLEMENT_ID_CHARS == 256
    assert MAX_SETTLEMENT_CODE_CHARS == 128
    assert MAX_SETTLEMENT_COVERS == 8
    assert MAX_SETTLEMENT_TARGETS == 256
    assert MAX_SETTLEMENT_TARGET_CHARS == 64
    assert MAX_SETTLEMENT_EVIDENCE_CHARS == 512
    assert MAX_SETTLEMENT_UPDATED_AT_CHARS == 64


def test_oversize_and_unknown_not_recorded_warning_survives() -> None:
    async def run() -> None:
        hub, session_id = await _hub_with_plan()
        blob = "x" * 1_000_000
        await hub.claim_run_stop_generation(session_id, "stream-1", principal_id=OWNER)
        recorded = await hub.record_run_stop(
            session_id,
            generation_id="stream-1",
            principal_id=OWNER,
            run_stop=_run_stop(
                run_id="r" * (MAX_SETTLEMENT_ID_CHARS + 1),
                covers=[blob],
                reason=blob,
                desktop={"stopped": False, "unconfirmed": True, "blob": blob},
                error=blob,
                effect_seq=2**70,
                workspace_processes={
                    "requested": True,
                    "stopped": False,
                    "unconfirmed": True,
                    "reason_code": blob,
                    "expected_targets": [blob],
                    "targets": [{"target": blob, "evidence": blob}],
                    "blob": blob,
                },
                stream_id="s" * (MAX_SETTLEMENT_ID_CHARS + 1),
                extra={"nested": blob},
            ),
        )
        assert recorded is True
        recorded = await hub.record_plan_cancel(
            session_id,
            principal_id=OWNER,
            plan_cancel=_plan_cancel(reason_code=blob, extra=blob),
        )
        assert recorded is True
        workflow = await hub.get_session_workflow(session_id)
        # The facts and their unconfirmed warnings survive; every
        # oversize/unknown payload is gone, nothing truncated.
        assert workflow["run_stop"] == {
            "attempted": True,
            "settled": False,
            "unconfirmed": True,
            "desktop": {"stopped": False, "unconfirmed": True},
            "effect_outcome": "unknown",
            "workspace_processes": {
                "requested": True,
                "stopped": False,
                "unconfirmed": True,
            },
        }
        assert workflow["plan_cancel"] == {
            "attempted": True,
            "settled": False,
            "unconfirmed": True,
            "plan_id": "plan-1",
            "task_id": "task-1",
        }
        assert len(json.dumps(workflow)) < 10_000
        exported = await hub.export_sessions(OWNER)
        assert exported[0].run_stop == workflow["run_stop"]
        assert exported[0].plan_cancel == workflow["plan_cancel"]

    asyncio.run(run())


def test_at_cap_fact_kept_whole() -> None:
    async def run() -> None:
        hub, session_id = await _hub_with_plan()
        target = "t" * MAX_SETTLEMENT_TARGET_CHARS
        fact = _run_stop(
            run_id="r" * MAX_SETTLEMENT_ID_CHARS,
            covers=["c" * MAX_SETTLEMENT_CODE_CHARS] * MAX_SETTLEMENT_COVERS,
            reason="r" * MAX_SETTLEMENT_CODE_CHARS,
            workspace_processes={
                "principal_id": "p" * MAX_SETTLEMENT_ID_CHARS,
                "run_id": "r" * MAX_SETTLEMENT_ID_CHARS,
                "requested": True,
                "outcome": "o" * MAX_SETTLEMENT_CODE_CHARS,
                "target_outcomes": {target: "o" * MAX_SETTLEMENT_CODE_CHARS},
                "stopped": False,
                "unconfirmed": True,
                "reason_code": "r" * MAX_SETTLEMENT_CODE_CHARS,
                "expected_targets": [target] * MAX_SETTLEMENT_TARGETS,
                "targets": [
                    {
                        "target": target,
                        "state": "s" * MAX_SETTLEMENT_CODE_CHARS,
                        "evidence": "e" * MAX_SETTLEMENT_EVIDENCE_CHARS,
                        "version": 1,
                        "updated_at": "u" * MAX_SETTLEMENT_UPDATED_AT_CHARS,
                    }
                ]
                * MAX_SETTLEMENT_TARGETS,
                "census_complete": True,
            },
            stream_id="s" * MAX_SETTLEMENT_ID_CHARS,
        )
        await hub.claim_run_stop_generation(session_id, "stream-1", principal_id=OWNER)
        assert await hub.record_run_stop(
            session_id, generation_id="stream-1", principal_id=OWNER, run_stop=fact
        )
        workflow = await hub.get_session_workflow(session_id)
        assert workflow["run_stop"] == fact
        # One past any collection cap: the whole collection is
        # omitted, never truncated into a partial census.
        workspace = dict(fact["workspace_processes"])  # type: ignore[arg-type]
        workspace["targets"] = list(workspace["targets"]) + [  # type: ignore[arg-type]
            dict(workspace["targets"][0])  # type: ignore[index,arg-type]
        ]
        await hub.set_session_workflow(
            session_id, run_stop=_run_stop(workspace_processes=workspace)
        )
        workflow = await hub.get_session_workflow(session_id)
        stored_workspace = workflow["run_stop"]["workspace_processes"]  # type: ignore[index]
        assert "targets" not in stored_workspace
        assert stored_workspace["expected_targets"] == [target] * MAX_SETTLEMENT_TARGETS

    asyncio.run(run())


def test_wrong_typed_flags_never_invented() -> None:
    async def run() -> None:
        hub, session_id = await _hub_with_plan()
        # A present but unreadable fact stays present with no core
        # flags: the UI parse reads unknown, never settled, and
        # the fact is not silently absent either.
        await hub.set_session_workflow(
            session_id,
            run_stop={"attempted": "yes", "settled": 1, "unconfirmed": 0},  # type: ignore[dict-item]
            plan_cancel={"attempted": True, "settled": "true", "unconfirmed": None},  # type: ignore[dict-item]
        )
        workflow = await hub.get_session_workflow(session_id)
        run_stop = workflow["run_stop"]
        assert isinstance(run_stop, dict)
        assert "attempted" not in run_stop
        assert "settled" not in run_stop
        assert "unconfirmed" not in run_stop
        plan_cancel = workflow["plan_cancel"]
        assert isinstance(plan_cancel, dict)
        assert plan_cancel["attempted"] is True
        assert "settled" not in plan_cancel
        assert "unconfirmed" not in plan_cancel
        # Non-dict is no fact, as before.
        await hub.set_session_workflow(
            session_id,
            run_stop="settled",  # type: ignore[arg-type]
            plan_cancel=["settled"],  # type: ignore[arg-type]
        )
        workflow = await hub.get_session_workflow(session_id)
        assert workflow["run_stop"] is None
        assert workflow["plan_cancel"] is None

    asyncio.run(run())


def test_caller_and_reader_mutation_cannot_rewrite_stored_facts() -> None:
    async def run() -> None:
        hub, session_id = await _hub_with_plan()
        fact = _run_stop()
        await hub.claim_run_stop_generation(session_id, "stream-1", principal_id=OWNER)
        assert await hub.record_run_stop(
            session_id, generation_id="stream-1", principal_id=OWNER, run_stop=fact
        )
        cancel = _plan_cancel()
        assert await hub.record_plan_cancel(session_id, principal_id=OWNER, plan_cancel=cancel)
        # Caller mutation after the write, including nested blocks.
        fact["desktop"]["stopped"] = True  # type: ignore[index]
        fact["workspace_processes"]["targets"][0]["evidence"] = "mutated"  # type: ignore[index]
        fact["covers"].append("mutated")  # type: ignore[union-attr]
        cancel["reason_code"] = "mutated"
        workflow = await hub.get_session_workflow(session_id)
        assert workflow["run_stop"] == _run_stop()
        assert workflow["plan_cancel"] == _plan_cancel()
        # Reader mutation of a handed-out snapshot, nested included.
        workflow["run_stop"]["desktop"]["stopped"] = True  # type: ignore[index]
        workflow["run_stop"]["workspace_processes"]["targets"][0]["state"] = "x"  # type: ignore[index]
        workflow["plan_cancel"]["settled"] = True  # type: ignore[index]
        snapshot = await hub.get_session(session_id)
        assert snapshot is not None
        assert snapshot["run_stop"] == _run_stop()
        assert snapshot["plan_cancel"] == _plan_cancel()
        exported = await hub.export_sessions(OWNER)
        assert exported[0].run_stop is not None
        exported[0].run_stop["settled"] = True
        assert (await hub.get_session_workflow(session_id))["run_stop"] == _run_stop()

    asyncio.run(run())


def test_foreign_and_absent_sessions_stay_indistinguishable() -> None:
    async def run() -> None:
        hub, session_id = await _hub_with_plan()
        incarnation = hub._sessions[session_id].incarnation_id
        blob = "x" * 1_000_000
        for target, principal in ((session_id, MEMBER), ("absent-session", OWNER)):
            with pytest.raises(KeyError):
                await hub.record_run_stop(
                    target,
                    generation_id="stream-1",
                    principal_id=principal,
                    expected_incarnation=incarnation,
                    run_stop=_run_stop(reason=blob),
                )
            with pytest.raises(KeyError):
                await hub.record_plan_cancel(
                    target,
                    principal_id=principal,
                    expected_incarnation=incarnation,
                    plan_cancel=_plan_cancel(reason_code=blob),
                )
        workflow = await hub.get_session_workflow(session_id)
        assert workflow["run_stop"] is None
        assert workflow["plan_cancel"] is None
        assert await hub.get_session("absent-session") is None

    asyncio.run(run())


def _persisted(
    run_stop: dict[str, JSONValue] | None,
    plan_cancel: dict[str, JSONValue] | None,
) -> PersistedSession:
    return PersistedSession(
        session_id="s1",
        principal_id=OWNER,
        created_at=STAMP,
        updated_at=STAMP,
        status="ok",
        decision=None,
        messages=[],
        output_text=None,
        output_updated_at=None,
        files=[],
        artifacts=[],
        artifact_tombstones=[],
        workspace_root=None,
        policy_profile="index",
        yolo_armed=False,
        yolo_armed_at=None,
        tools_state={},
        mode="plan",
        active_plan=dict(PLAN),
        active_task=dict(TASK),
        auto_state=None,
        run_stop=run_stop,
        plan_cancel=plan_cancel,
    )


def test_import_and_restore_bound_legacy_facts() -> None:
    async def run() -> None:
        blob = "x" * 1_000_000
        legacy_run_stop = _run_stop(reason=blob, extra=blob, covers="host_bridge_processes")
        legacy_plan_cancel = _plan_cancel(reason_code=blob, extra=blob)
        expected_run_stop = _run_stop(covers=["host_bridge_processes"])
        del expected_run_stop["reason"]
        expected_plan_cancel = _plan_cancel()
        del expected_plan_cancel["reason_code"]

        hub = UIHub(storage=InMemoryUISessionStorage())
        await hub.import_sessions(
            [_persisted(legacy_run_stop, legacy_plan_cancel)],
            principal_id=OWNER,
            mode="merge",
        )
        workflow = await hub.get_session_workflow("s1")
        assert workflow["run_stop"] == expected_run_stop
        assert workflow["plan_cancel"] == expected_plan_cancel

        storage = InMemoryUISessionStorage()
        storage.save_session(_persisted(legacy_run_stop, legacy_plan_cancel))
        restored_hub = UIHub(storage=storage)
        workflow = await restored_hub.get_session_workflow("s1")
        assert workflow["run_stop"] == expected_run_stop
        assert workflow["plan_cancel"] == expected_plan_cancel

    asyncio.run(run())


def test_oversize_plan_task_ids_keep_exact_binding() -> None:
    """Plan/task ids are not length-bounded by their producer, so
    dropping an oversize id would unbind the fact and the next
    same-plan workflow write (or restore) would drop the
    unconfirmed warning. The bounded representation must keep
    exact binding: same execution keeps and settles the fact, a
    different execution sharing the id prefix does not, and a
    literal id spelled like the hashed form cannot forge it."""

    async def run() -> None:
        long_plan = "plan-" + "p" * 5000
        long_task = "task-" + "t" * 5000
        plan = {"plan_id": long_plan, "status": "running"}
        task = {
            "task_id": long_task,
            "plan_id": long_plan,
            "plan_hash": "hash-1",
            "status": "running",
        }
        hub = UIHub(storage=InMemoryUISessionStorage())
        session_id = await hub.create_session(OWNER)
        await hub.set_session_workflow(
            session_id, mode="plan", active_plan=dict(plan), active_task=dict(task)
        )
        assert await hub.record_plan_cancel(
            session_id,
            principal_id=OWNER,
            plan_cancel=_plan_cancel(plan_id=long_plan, task_id=long_task),
        )
        workflow = await hub.get_session_workflow(session_id)
        fact = workflow["plan_cancel"]
        assert isinstance(fact, dict)
        assert fact["unconfirmed"] is True
        assert isinstance(fact["plan_id"], str)
        assert len(fact["plan_id"]) <= MAX_SETTLEMENT_ID_CHARS
        assert fact["plan_id"] != long_plan
        # A same-plan workflow write keeps the warning.
        await hub.set_session_workflow(session_id, mode="plan")
        workflow = await hub.get_session_workflow(session_id)
        assert workflow["plan_cancel"] == fact
        # Terminal publication of the same execution settles it.
        await hub.set_session_workflow(
            session_id,
            active_plan={**plan, "status": "completed"},
            active_task={**task, "status": "completed"},
        )
        workflow = await hub.get_session_workflow(session_id)
        settled = workflow["plan_cancel"]
        assert isinstance(settled, dict)
        assert settled["settled"] is True
        assert settled["unconfirmed"] is False

        # A different oversize plan sharing the prefix does not
        # inherit the fact on import/restore.
        other_plan = {**plan, "plan_id": long_plan + "-other"}
        persisted = _persisted(None, _plan_cancel(plan_id=long_plan, task_id=long_task))
        persisted = replace(
            persisted,
            active_plan=other_plan,
            active_task={**task, "plan_id": long_plan + "-other"},
        )
        storage = InMemoryUISessionStorage()
        storage.save_session(persisted)
        restored = UIHub(storage=storage)
        assert (await restored.get_session_workflow("s1"))["plan_cancel"] is None
        # The same execution restores with the warning intact.
        persisted = replace(persisted, active_plan=dict(plan), active_task=dict(task))
        storage = InMemoryUISessionStorage()
        storage.save_session(persisted)
        restored = UIHub(storage=storage)
        restored_fact = (await restored.get_session_workflow("s1"))["plan_cancel"]
        assert isinstance(restored_fact, dict)
        assert restored_fact["unconfirmed"] is True
        assert restored_fact["plan_id"] == fact["plan_id"]

        # A literal plan id spelled like the hashed form is a
        # different identity from the long id it imitates.
        forged_plan = {"plan_id": fact["plan_id"], "status": "running"}
        forged_task = {
            "task_id": "task-1",
            "plan_id": fact["plan_id"],
            "plan_hash": "hash-1",
            "status": "running",
        }
        persisted = replace(persisted, active_plan=forged_plan, active_task=forged_task)
        storage = InMemoryUISessionStorage()
        storage.save_session(persisted)
        restored = UIHub(storage=storage)
        assert (await restored.get_session_workflow("s1"))["plan_cancel"] is None

    asyncio.run(run())


def test_oversize_settlement_ids_survive_persist_restore_cycles() -> None:
    """The stored canonical identity must survive real restarts.

    Persist saves the already-normalized fact, so restore reads
    the hashed form back: rehashing it as a raw literal would
    unbind the fact and drop the unconfirmed warning on the
    first restart. The fact marks a hashed identity explicitly
    and only the persisted ingress honours the marker, so a raw
    literal id spelled like the hashed form -- with or without a
    forged marker -- still cannot forge a long id's identity.
    """

    async def run() -> None:
        long_plan = "plan-" + "p" * 5000
        long_task = "task-" + "t" * 5000
        plan = {"plan_id": long_plan, "status": "running"}
        task = {
            "task_id": long_task,
            "plan_id": long_plan,
            "plan_hash": "hash-1",
            "status": "running",
        }
        storage = InMemoryUISessionStorage()
        hub = UIHub(storage=storage)
        session_id = await hub.create_session(OWNER)
        await hub.set_session_workflow(
            session_id, mode="plan", active_plan=dict(plan), active_task=dict(task)
        )
        assert await hub.record_plan_cancel(
            session_id,
            principal_id=OWNER,
            plan_cancel=_plan_cancel(plan_id=long_plan, task_id=long_task),
        )
        fact = (await hub.get_session_workflow(session_id))["plan_cancel"]
        assert isinstance(fact, dict)
        assert fact["plan_id_hashed"] is True
        assert fact["task_id_hashed"] is True
        # Record -> persist -> restore -> repeated restore: the
        # exact stored fact, warning included, every time.
        for _ in range(2):
            restored = UIHub(storage=storage)
            restored_fact = (await restored.get_session_workflow(session_id))["plan_cancel"]
            assert restored_fact == fact
            assert isinstance(restored_fact, dict)
            assert restored_fact["unconfirmed"] is True
        # Snapshot import of the exported canonical fact is the
        # same persisted identity, not a raw literal.
        imported = UIHub(storage=InMemoryUISessionStorage())
        await imported.import_sessions(
            [
                replace(
                    _persisted(None, dict(fact)),
                    active_plan=dict(plan),
                    active_task=dict(task),
                )
            ],
            principal_id=OWNER,
            mode="merge",
        )
        assert (await imported.get_session_workflow("s1"))["plan_cancel"] == fact

        # A raw literal plan id spelled like the hashed form is
        # its own identity: recorded, kept by a same-plan write,
        # and stable across restarts, but never the long plan's.
        literal_plan_id = fact["plan_id"]
        assert isinstance(literal_plan_id, str)
        literal_storage = InMemoryUISessionStorage()
        literal_hub = UIHub(storage=literal_storage)
        literal_session = await literal_hub.create_session(OWNER)
        await literal_hub.set_session_workflow(
            literal_session,
            mode="plan",
            active_plan={"plan_id": literal_plan_id, "status": "running"},
        )
        assert await literal_hub.record_plan_cancel(
            literal_session,
            principal_id=OWNER,
            plan_cancel=_plan_cancel(plan_id=literal_plan_id, task_id=None),
        )
        literal_fact = (await literal_hub.get_session_workflow(literal_session))["plan_cancel"]
        assert isinstance(literal_fact, dict)
        assert literal_fact["plan_id"] != literal_plan_id
        assert literal_fact["plan_id_hashed"] is True
        assert "task_id_hashed" not in literal_fact
        await literal_hub.set_session_workflow(literal_session, mode="plan")
        assert (await literal_hub.get_session_workflow(literal_session))[
            "plan_cancel"
        ] == literal_fact
        for _ in range(2):
            restored = UIHub(storage=literal_storage)
            assert (await restored.get_session_workflow(literal_session))[
                "plan_cancel"
            ] == literal_fact
        # The literal fact does not bind to the long plan it
        # imitates, and the long fact does not bind to it either.
        for stored_fact, active_plan, active_task in (
            (literal_fact, plan, task),
            (
                fact,
                {"plan_id": literal_plan_id, "status": "running"},
                {
                    "task_id": "task-1",
                    "plan_id": literal_plan_id,
                    "plan_hash": "hash-1",
                    "status": "running",
                },
            ),
        ):
            other_storage = InMemoryUISessionStorage()
            other_storage.save_session(
                replace(
                    _persisted(None, dict(stored_fact)),
                    active_plan=dict(active_plan),
                    active_task=dict(active_task),
                )
            )
            other = UIHub(storage=other_storage)
            assert (await other.get_session_workflow("s1"))["plan_cancel"] is None

        # A forged marker on the raw producer ingress claims
        # nothing: the canonical spelling is rehashed as a
        # literal and the next same-plan write drops the fact
        # instead of binding it to the long plan.
        forged = _plan_cancel(plan_id=literal_plan_id, task_id=long_task)
        forged["plan_id_hashed"] = True
        await hub.set_session_workflow(session_id, plan_cancel=forged)
        forged_fact = (await hub.get_session_workflow(session_id))["plan_cancel"]
        assert isinstance(forged_fact, dict)
        assert forged_fact["plan_id"] != literal_plan_id
        await hub.set_session_workflow(session_id, mode="plan")
        assert (await hub.get_session_workflow(session_id))["plan_cancel"] is None

        # A marker that is not exactly True claims nothing on
        # restore either, and a marker beside a short literal id
        # does not invent a hashed identity for it.
        malformed = dict(fact)
        malformed["plan_id_hashed"] = "true"
        malformed["task_id_hashed"] = 1
        malformed_storage = InMemoryUISessionStorage()
        malformed_storage.save_session(
            replace(
                _persisted(None, malformed),
                active_plan=dict(plan),
                active_task=dict(task),
            )
        )
        malformed_hub = UIHub(storage=malformed_storage)
        assert (await malformed_hub.get_session_workflow("s1"))["plan_cancel"] is None
        short_storage = InMemoryUISessionStorage()
        short_fact = _plan_cancel()
        short_fact["plan_id_hashed"] = True
        short_fact["task_id_hashed"] = True
        short_storage.save_session(_persisted(None, short_fact))
        short_hub = UIHub(storage=short_storage)
        assert (await short_hub.get_session_workflow("s1"))["plan_cancel"] == _plan_cancel()

    asyncio.run(run())
