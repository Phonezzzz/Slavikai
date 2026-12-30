"""S1: accepted dialogue facts survive a durable run and its explicit resume."""

from pathlib import Path

import pytest

from core.approval_policy import ApprovalRequired
from core.auto_preset import AutoPresetRunner
from core.task_run_storage import TaskRunStore
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from shared.models import LLMMessage, ToolResult
from shared.task_run import RunScope, RunState, TransitionAuthority
from shared.tool_capture import CaptureBinding
from tests.test_run_state_product_path import _agent

PRIOR = [
    LLMMessage(role="user", content="Inspect the parser."),
    LLMMessage(role="assistant", content="I propose keeping the old API."),
    LLMMessage(role="user", content="Constraint: do not modify any existing tests."),
    LLMMessage(role="assistant", content="Understood."),
]
GOAL = "Proceed with the agreed work."


class RecordingBrain(Brain):
    supports_native_tools = True

    def __init__(self) -> None:
        self.observed = []

    def generate(self, messages, config=None, tools=None):
        self.observed.append(tuple(messages))
        return LLMResult(usage=LLMUsage(0, 0, 0), text="done")


class PausingBrain(RecordingBrain):
    def generate(self, messages, config=None, tools=None):
        self.observed.append(tuple(messages))
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="",
            tool_calls=[ToolCall(id="net-1", name="pending_network", arguments={})],
        )


def _binding(tmp_path: Path, prior=PRIOR):
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("owner", "auto-session")
    run = store.admit(
        scope,
        request_key="task-context",
        goal=GOAL,
        mode="auto",
        request_fingerprint="a" * 64,
        context_messages=[*prior, LLMMessage(role="user", content=GOAL)],
    )
    run = store.transition(
        scope,
        run.task_run_id,
        expected_version=run.version,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="execution_claimed",
    )
    return CaptureBinding(store, run)


def test_accepted_dialogue_is_delivered_to_real_auto_model_path(tmp_path):
    brain = RecordingBrain()
    agent = _agent(tmp_path, brain)
    binding = _binding(tmp_path)
    AutoPresetRunner(agent, workspace_root=tmp_path).run(GOAL, capture_binding=binding)
    assert brain.observed
    for message in PRIOR:
        assert message in brain.observed[0]


def test_explicit_durable_resume_preserves_dialogue_after_process_loss(tmp_path):
    brain = PausingBrain()
    agent = _agent(tmp_path, brain)
    executed = []
    agent.tool_registry.register(
        "pending_network",
        lambda request: executed.append(request.name) or ToolResult.success({"output": "ok"}),
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )
    binding = _binding(tmp_path)
    with pytest.raises(ApprovalRequired):
        AutoPresetRunner(agent, workspace_root=tmp_path).run(GOAL, capture_binding=binding)
    assert not executed
    # No volatile continuation or original model message list is passed.
    reopened = TaskRunStore(binding.store.path)
    AutoPresetRunner(agent, workspace_root=tmp_path).resume_durable(
        CaptureBinding(reopened, binding.run)
    )
    assert executed == ["pending_network"]
    assert len(brain.observed) == 2
    for message in PRIOR:
        assert message in brain.observed[-1]


def test_incomplete_dialogue_refuses_effects_and_reports_gap(tmp_path):
    brain = RecordingBrain()
    agent = _agent(tmp_path, brain)
    binding = _binding(tmp_path, [LLMMessage(role="user", content="x" * 100_000)])
    outcome = AutoPresetRunner(agent, workspace_root=tmp_path).run(GOAL, capture_binding=binding)
    assert not brain.observed
    assert "task_context_incomplete" in outcome.text or "контекст" in outcome.text
    reopened = TaskRunStore(binding.store.path)
    reopened._mark_unfinished_for_recovery()
    payload = reopened.recovery_evidence(binding.run.scope, binding.run.task_run_id)
    assert payload["task_context"]["complete"] is False
    assert payload["external_effects"] == "unreconciled"
    with pytest.raises(LookupError):
        reopened.task_context(
            RunScope("foreign", binding.run.scope.session_id), binding.run.task_run_id
        )


def test_model_input_checkpoint_survives_restart_without_claiming_generation(tmp_path):
    brain = RecordingBrain()
    agent = _agent(tmp_path, brain)
    binding = _binding(tmp_path)
    AutoPresetRunner(agent, workspace_root=tmp_path).run(GOAL, capture_binding=binding)
    reopened = TaskRunStore(binding.store.path)
    reopened._mark_unfinished_for_recovery()
    payload = reopened.recovery_evidence(binding.run.scope, binding.run.task_run_id)
    checkpoint = payload["context_checkpoint"]
    assert checkpoint["phase"] == "adapter_input_prepared"
    assert checkpoint["generation_result"] == "unknown"
    assert checkpoint["prior_dialogue_present"] is True
    assert checkpoint["sequence"] == 1
    assert checkpoint["iteration"] == 1
    assert "Inspect the parser." not in str(checkpoint)


def test_checkpoint_write_fault_refuses_provider_call(tmp_path):
    import sqlite3

    brain = RecordingBrain()
    agent = _agent(tmp_path, brain)
    binding = _binding(tmp_path)
    with sqlite3.connect(binding.store.path) as conn:
        conn.execute(
            "CREATE TRIGGER broken_checkpoint BEFORE INSERT ON task_context_checkpoints "
            "BEGIN SELECT RAISE(ABORT, 'synthetic disk fault'); END;"
        )
    outcome = AutoPresetRunner(agent, workspace_root=tmp_path).run(GOAL, capture_binding=binding)
    assert not brain.observed
    assert not outcome.canonical_outcome or not outcome.canonical_outcome.is_full_done


def test_wrong_current_input_is_refused_before_any_model_call(tmp_path):
    brain = RecordingBrain()
    agent = _agent(tmp_path, brain)
    binding = _binding(tmp_path)
    AutoPresetRunner(agent, workspace_root=tmp_path).run("different goal", capture_binding=binding)
    assert not brain.observed


def test_prior_credentials_and_hidden_reasoning_are_not_copied(tmp_path):
    from shared.task_context import TaskContextCapsule

    previous = [
        LLMMessage(role="user", content="password=synthetic-secret"),
        LLMMessage(role="assistant", content="text", reasoning_content="hidden-reasoning"),
    ]
    binding = _binding(tmp_path, previous)
    capsule = binding.store.task_context(binding.run.scope, binding.run.task_run_id)
    assert isinstance(capsule, TaskContextCapsule)
    assert not capsule.complete
    assert set(capsule.gaps) == {"non_dialogue", "withheld_content"}
    assert "synthetic-secret" not in capsule.payload()
    assert "hidden-reasoning" not in capsule.payload()


def test_capsule_is_not_transplantable_between_same_goal_runs(tmp_path):
    import sqlite3

    from shared.task_run import RunStateCorruptError

    binding = _binding(tmp_path)
    store = binding.store
    other = store.admit(
        binding.run.scope,
        request_key="same-goal-different-task",
        goal=GOAL,
        mode="auto",
        request_fingerprint="b" * 64,
        context_messages=[LLMMessage(role="user", content=GOAL)],
    )
    with sqlite3.connect(store.path) as conn:
        conn.execute("DROP TRIGGER immutable_task_context_update")
        conn.execute(
            "UPDATE task_context_capsules SET (payload, payload_sha256) = "
            "(SELECT payload,payload_sha256 FROM task_context_capsules WHERE task_run_id=?) "
            "WHERE task_run_id=?",
            (binding.run.task_run_id, other.task_run_id),
        )
    with pytest.raises(RunStateCorruptError):
        store.task_context(other.scope, other.task_run_id)


def test_v11_upgrade_does_not_invent_complete_dialogue(tmp_path):
    import sqlite3

    binding = _binding(tmp_path)
    with sqlite3.connect(binding.store.path) as conn:
        conn.execute("DROP TABLE task_context_checkpoints")
        conn.execute("DROP TABLE task_context_capsules")
        conn.execute("DROP TABLE run_dispatch_evidence")
        conn.execute("DROP TABLE run_provider_attempts")
        conn.execute("PRAGMA user_version=11")
    reopened = TaskRunStore(binding.store.path)
    assert reopened.task_context(binding.run.scope, binding.run.task_run_id) is None
    reopened._mark_unfinished_for_recovery()
    payload = reopened.recovery_evidence(binding.run.scope, binding.run.task_run_id)
    assert payload["task_context"]["source"] == "legacy_unknown"
    assert payload["task_context"]["complete"] is False
    assert payload["context_checkpoint"] is None


def test_compaction_preserves_every_admitted_dialogue_message():
    from core.tool_loop import GenerationRequestView, GenerationTransformResult
    from llm.context_wiring import build_production_context
    from llm.types import ModelConfig

    original = [
        LLMMessage(role="system", content="System instruction"),
        *PRIOR,
        LLMMessage(role="user", content=GOAL),
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "read",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        ),
        LLMMessage(role="tool", content="verbose " * 1000, tool_call_id="read"),
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "small",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        ),
        LLMMessage(role="tool", content="small result", tool_call_id="small"),
    ]
    context = build_production_context(
        config=ModelConfig(
            provider="local",
            model="stub",
            input_budget_chars=4000,
            context_limit_source="route_configuration",
        ),
        initial_messages=original[:-4],
        result_factory=GenerationTransformResult,
        extra_preserve_indices=tuple(range(1, 1 + len(PRIOR))),
    )
    result = context.transform(GenerationRequestView(2, False, tuple(original)))
    assert result is not None
    for message in PRIOR:
        assert message in result.messages


def test_restored_pause_shows_bounded_receipts_not_raw_effect_payloads(tmp_path):
    from uuid import uuid4

    brain = PausingBrain()
    agent = _agent(tmp_path, brain)
    binding = _binding(tmp_path)
    with pytest.raises(ApprovalRequired):
        AutoPresetRunner(agent, workspace_root=tmp_path).run(GOAL, capture_binding=binding)

    class EvidenceStore:
        def __init__(self, base):
            self.base = base

        def __getattr__(self, name):
            return getattr(self.base, name)

        def run_dispatch_evidence(self, scope, task_run_id, limit=128):
            assert scope == binding.run.scope and task_run_id == binding.run.task_run_id
            assert limit <= 12
            return (
                {
                    "dispatch_id": str(uuid4()),
                    "tool": "write_file",
                    "status": "observed",
                    "subject_digest": "a" * 64,
                    "result_digest": "b" * 64,
                    "untrusted_raw_payload": "must-not-be-in-context",
                },
            )

    reopened = EvidenceStore(TaskRunStore(binding.store.path))
    AutoPresetRunner(agent, workspace_root=tmp_path).resume_durable(
        CaptureBinding(reopened, binding.run)
    )
    prompt = brain.observed[-1][0].content
    assert "write_file" in prompt and "observed" in prompt
    assert "must-not-be-in-context" not in prompt
    assert "not proof of success" in prompt


def test_pending_dispatch_refuses_restarted_pause_before_claim(tmp_path):
    from core.auto_preset import AutoContinuationUnavailable

    brain = PausingBrain()
    agent = _agent(tmp_path, brain)
    binding = _binding(tmp_path)
    with pytest.raises(ApprovalRequired):
        AutoPresetRunner(agent, workspace_root=tmp_path).run(GOAL, capture_binding=binding)
    before = binding.store.run_state(binding.run.scope, binding.run.task_run_id)

    class PendingStore:
        def __getattr__(self, name):
            return getattr(binding.store, name)

        def run_dispatch_evidence(self, scope, task_run_id, limit=128):
            return ({"status": "pending"},)

    with pytest.raises(AutoContinuationUnavailable, match="resume_targets_unreconciled"):
        AutoPresetRunner(agent, workspace_root=tmp_path).resume_durable(
            CaptureBinding(PendingStore(), binding.run)
        )
    assert binding.store.run_state(binding.run.scope, binding.run.task_run_id) == before
    assert len(brain.observed) == 1
