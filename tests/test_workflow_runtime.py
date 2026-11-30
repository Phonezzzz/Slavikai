from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from core.postconditions import FileExistsParams, Postcondition, PostconditionKind
from server.http.common import workflow_runtime


class DummyHub:
    async def get_session_policy(self, session_id: str) -> dict[str, object]:
        assert session_id == "session-1"
        return {"profile": "sandbox"}

    async def get_session_tools_state(self, session_id: str) -> dict[str, bool] | None:
        assert session_id == "session-1"
        return {"safe_mode": False, "shell": True}

    async def get_session_workflow(self, session_id: str) -> dict[str, object]:
        assert session_id == "session-1"
        return {
            "mode": "act",
            "active_plan": {"plan_id": "p1"},
            "active_task": {"task_id": "t1"},
            "auto_state": {"status": "idle"},
        }

    async def set_session_workflow(
        self,
        session_id: str,
        *,
        mode: str | None = None,
        active_plan: dict[str, object] | None | object = None,
        active_task: dict[str, object] | None | object = None,
        auto_state: dict[str, object] | None | object = None,
    ) -> dict[str, object]:
        _ = (session_id, mode, active_plan, active_task, auto_state)
        return {}


class DummyAgent:
    def __init__(self) -> None:
        self.runtime_tools_state: dict[str, bool] | None = None
        self.runtime_workspace_root: str | None = None
        self.runtime_state: dict[str, object] | None = None

    def apply_runtime_tools_enabled(self, state: dict[str, bool]) -> None:
        self.runtime_tools_state = dict(state)

    def apply_runtime_workspace_root(self, workspace_root: str | None) -> None:
        self.runtime_workspace_root = workspace_root

    def set_runtime_state(
        self,
        *,
        mode: str,
        active_plan: dict[str, object] | None,
        active_task: dict[str, object] | None,
        auto_state: dict[str, object] | None = None,
        enforce_plan_guard: bool,
    ) -> None:
        self.runtime_state = {
            "mode": mode,
            "active_plan": active_plan,
            "active_task": active_task,
            "auto_state": auto_state,
            "enforce_plan_guard": enforce_plan_guard,
        }


def test_apply_agent_runtime_state_propagates_workspace_root(tmp_path: Path) -> None:
    async def run() -> None:
        hub = DummyHub()
        agent = DummyAgent()

        async def _security_loader(
            _hub: workflow_runtime.WorkflowHubProtocol,
            _session_id: str,
        ) -> tuple[dict[str, bool], dict[str, object]]:
            return {"safe_mode": True}, {"profile": "sandbox"}

        async def _workspace_root_loader(
            _hub: workflow_runtime.WorkflowHubProtocol,
            _session_id: str,
        ) -> Path:
            return tmp_path

        result = await workflow_runtime.apply_agent_runtime_state(
            agent=agent,
            hub=hub,
            session_id="session-1",
            load_effective_session_security_fn=_security_loader,
            resolve_workspace_root_fn=_workspace_root_loader,
            normalize_mode_value_fn=lambda value: str(value),
            normalize_plan_payload_fn=lambda value: value if isinstance(value, dict) else None,
            normalize_task_payload_fn=lambda value: value if isinstance(value, dict) else None,
            normalize_auto_state_fn=lambda value: value if isinstance(value, dict) else None,
        )

        assert result[0] == "act"
        assert agent.runtime_tools_state == {"safe_mode": True}
        assert agent.runtime_workspace_root == str(tmp_path)
        assert agent.runtime_state == {
            "mode": "act",
            "active_plan": {"plan_id": "p1"},
            "active_task": {"task_id": "t1"},
            "auto_state": {"status": "idle"},
            "enforce_plan_guard": True,
        }

    asyncio.run(run())


def test_load_effective_session_security_derives_safe_mode_from_profile() -> None:
    async def run() -> None:
        hub = DummyHub()

        effective_tools, effective_policy = await workflow_runtime.load_effective_session_security(
            hub=hub,
            session_id="session-1",
            normalize_policy_profile_fn=lambda value: str(value),
            build_effective_tools_state_fn=lambda override: (
                workflow_runtime.build_effective_tools_state(
                    session_override=override,
                    load_tools_state_fn=lambda: {"safe_mode": False, "shell": False},
                    default_tools_state_keys={"safe_mode", "shell"},
                )
            ),
        )

        assert effective_tools == {"safe_mode": True, "shell": True}
        assert effective_policy == {"profile": "sandbox"}

    asyncio.run(run())


def test_load_effective_session_security_for_yolo_forces_safe_mode_off() -> None:
    class YoloHub(DummyHub):
        async def get_session_policy(self, session_id: str) -> dict[str, object]:
            assert session_id == "session-1"
            return {"profile": "yolo"}

        async def get_session_tools_state(self, session_id: str) -> dict[str, bool] | None:
            assert session_id == "session-1"
            return {"safe_mode": True, "shell": True}

    async def run() -> None:
        hub = YoloHub()

        effective_tools, effective_policy = await workflow_runtime.load_effective_session_security(
            hub=hub,
            session_id="session-1",
            normalize_policy_profile_fn=lambda value: str(value),
            build_effective_tools_state_fn=lambda override: (
                workflow_runtime.build_effective_tools_state(
                    session_override=override,
                    load_tools_state_fn=lambda: {"safe_mode": True, "shell": False},
                    default_tools_state_keys={"safe_mode", "shell"},
                )
            ),
        )

        assert effective_tools == {"safe_mode": False, "shell": True}
        assert effective_policy == {"profile": "yolo"}

    asyncio.run(run())


def test_compile_plan_to_task_packet(tmp_path: Path) -> None:
    steps = [
        {
            "step_id": "step-1",
            "title": "Read",
            "description": "Read file",
            "allowed_tool_kinds": ["workspace_read"],
            "inputs": {"operation": "workspace_read", "tool_args": {"path": "README.md"}},
            "expected_outputs": ["content"],
            "acceptance_checks": ["read succeeded"],
        }
    ]
    plan = workflow_runtime.build_plan_draft(
        goal="Исправить файл",
        audit_log=[],
        steps=steps,
        verifier={},
        utc_now_iso_fn=lambda: "2026-01-01T00:00:00+00:00",
        plan_hash_payload_fn=lambda payload: "plan-hash",
    )

    packet = workflow_runtime.compile_plan_to_task_packet(
        plan=plan,
        session_id="session-1",
        trace_id="trace-1",
        workspace_root=str(tmp_path),
        approved_categories=["EXEC_ARBITRARY"],
    )

    assert packet.scope["workspace_root"] == str(tmp_path)
    assert packet.approvals["approved_categories"] == ["EXEC_ARBITRARY"]
    assert packet.packet_hash
    assert len(packet.steps) == 1
    assert packet.steps[0].inputs["operation"] == "workspace_read"


def test_compile_plan_to_task_packet_rejects_too_many_expected(tmp_path: Path) -> None:
    # F2 (Codex round 4): the same per-step limit at packet compile
    # time — a step carrying more than the limit cannot be compiled,
    # so the bound never reaches the runner.
    def _steps(n: int) -> list[dict]:
        return [
            {
                "step_id": "step-1",
                "title": "Write",
                "description": "Write files",
                "allowed_tool_kinds": ["workspace_write"],
                "inputs": {
                    "operation": "workspace_write",
                    "tool_args": {"path": "x.txt"},
                },
                "expected_outputs": ["written"],
                "acceptance_checks": ["write succeeded"],
                "expected_postconditions": [
                    Postcondition(
                        kind=PostconditionKind.FILE_EXISTS,
                        params=FileExistsParams(path=f"/f{i}.txt"),
                        source="test",
                    )
                    .with_revision()
                    .to_json()
                    for i in range(n)
                ],
            }
        ]

    def _plan(steps: list[dict]) -> dict:
        return workflow_runtime.build_plan_draft(
            goal="Исправить файл",
            audit_log=[],
            steps=steps,
            verifier={},
            utc_now_iso_fn=lambda: "2026-01-01T00:00:00+00:00",
            plan_hash_payload_fn=lambda payload: "plan-hash",
        )

    with pytest.raises(ValueError, match="лимит"):
        workflow_runtime.compile_plan_to_task_packet(
            plan=_plan(_steps(9)),
            session_id="session-1",
            trace_id="trace-1",
            workspace_root=str(tmp_path),
            approved_categories=["EXEC_ARBITRARY"],
        )
    packet = workflow_runtime.compile_plan_to_task_packet(
        plan=_plan(_steps(8)),
        session_id="session-1",
        trace_id="trace-1",
        workspace_root=str(tmp_path),
        approved_categories=["EXEC_ARBITRARY"],
    )
    assert len(packet.steps) == 1


def test_task_packet_payload_roundtrip_preserves_hash(tmp_path: Path) -> None:
    steps = [
        {
            "step_id": "step-1",
            "title": "Read",
            "description": "Read file",
            "allowed_tool_kinds": ["workspace_read"],
            "inputs": {"operation": "workspace_read", "tool_args": {"path": "README.md"}},
            "expected_outputs": ["content"],
            "acceptance_checks": ["read succeeded"],
        }
    ]
    plan = workflow_runtime.build_plan_draft(
        goal="Исправить файл",
        audit_log=[],
        steps=steps,
        verifier={},
        utc_now_iso_fn=lambda: "2026-01-01T00:00:00+00:00",
        plan_hash_payload_fn=lambda payload: "plan-hash",
    )
    packet = workflow_runtime.compile_plan_to_task_packet(
        plan=plan,
        session_id="session-1",
        trace_id="trace-1",
        workspace_root=str(tmp_path),
        approved_categories=["EXEC_ARBITRARY"],
    )

    payload = workflow_runtime.serialize_task_packet_payload(packet)
    restored = workflow_runtime.deserialize_task_packet_payload(payload)

    assert restored.task_id == packet.task_id
    assert restored.packet_hash == packet.packet_hash
    assert restored.scope == packet.scope
    assert restored.approvals == packet.approvals
    assert [step.step_id for step in restored.steps] == [step.step_id for step in packet.steps]
