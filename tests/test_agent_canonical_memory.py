from __future__ import annotations

import json

import numpy as np

from config.memory_config import ContextBudgetConfig
from core.agent import Agent
from core.desktop_policy import DesktopPolicyStore
from llm.brain_base import Brain
from llm.stream_model import Done, TextDelta
from llm.types import LLMResult
from shared.models import LLMMessage


class DummyModel:
    def encode(self, texts):
        return np.array([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


class StaticBrain(Brain):
    def generate(self, messages, config=None):
        del messages, config
        return LLMResult(text="ok")


class JsonMemoryBrain(Brain):
    def generate(self, messages, config=None):
        del messages, config
        return LLMResult(
            text=(
                '[{"claim_type":"ENVIRONMENT","stable_key":"environment:editor",'
                '"value_json":{"value":"neovim"},"summary_text":"user editor is neovim",'
                '"confidence":0.82}]'
            )
        )


def _build_agent(tmp_path, monkeypatch) -> Agent:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: DummyModel(),
    )
    return Agent(
        brain=StaticBrain(),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "canonical.db"),
    )


def _confirmed_save(agent, text: str, *, source_kind: str, source_id: str):
    """Единственный путь записи: preview -> явный confirm (K-8)."""
    preview = agent.build_memory_save_preview(text, source_kind=source_kind, source_id=source_id)
    result = agent.apply_confirmed_memory_save(
        preview, source_kind=source_kind, source_id=source_id
    )
    assert result.ok
    return result.data["claims"]


def test_agent_build_context_includes_canonical_memory(tmp_path, monkeypatch) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    agent.memory.get_recent = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.memory.get_user_prefs = lambda: []  # type: ignore[attr-defined]

    applied = _confirmed_save(
        agent,
        "запомни: я предпочитаю короткие ответы",
        source_kind="chat.user_input",
        source_id="session-1",
    )
    assert applied

    context = agent._build_context_messages([LLMMessage(role="user", content="hi")], "коротко")
    assert context
    system = context[0]
    assert system.role == "system"
    assert context[1].role == "user"
    assert "[[SLOT:canonical_memory]]" in system.content
    assert "Каноническая память" in system.content


def test_agent_explicit_remember_response_builds_preview_without_write(
    tmp_path,
    monkeypatch,
) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    agent.runtime_mode = "ask"

    response = agent.respond(
        [LLMMessage(role="user", content="запомни: я предпочитаю короткие ответы")]
    ).text

    decision = json.loads(response)
    assert decision["decision_type"] == "memory_save"
    assert decision["status"] == "pending"
    assert decision["default_option_id"] == "reject"
    assert decision["proposed_action"]["claims"][0]["stable_key"] == ("preference:response_length")
    assert agent._canonical_store.get_by_stable_key("preference:response_length") is None
    assert agent._interaction_store.get_recent() == []


def test_agent_confirmed_preview_persists_exact_claim(tmp_path, monkeypatch) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    preview = agent.build_memory_save_preview(
        "запомни: я предпочитаю короткие ответы",
        source_kind="chat.explicit_remember",
        source_id="session-confirmed",
    )

    assert agent._canonical_store.get_by_stable_key("preference:response_length") is None

    result = agent.apply_confirmed_memory_save(
        preview,
        source_kind="chat.explicit_remember",
        source_id="session-confirmed",
    )

    assert result.ok
    applied = result.data.get("claims")
    assert isinstance(applied, list)
    assert applied[0]["stable_key"] == "preference:response_length"
    atom = agent._canonical_store.get_by_stable_key("preference:response_length")
    assert atom is not None
    assert atom.value_json == {
        "raw": "я предпочитаю короткие ответы",
        "value": "короткие ответы",
    }
    tool_calls = agent.get_recent_tool_calls()
    assert tool_calls[-1].tool == "memory_save_confirmed"
    assert tool_calls[-1].ok is True


def test_agent_confirmed_memory_save_is_available_in_desktop_mode(tmp_path, monkeypatch) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    agent.runtime_mode = "desktop"
    preview = agent.build_memory_save_preview(
        "remember my editor is neovim",
        source_kind="chat.explicit_remember",
        source_id="desktop-session",
    )

    result = agent.apply_confirmed_memory_save(
        preview,
        source_kind="chat.explicit_remember",
        source_id="desktop-session",
    )

    assert result.ok
    assert result.data["saved"] is True


def test_agent_starts_fail_closed_with_invalid_desktop_policy_store(
    tmp_path,
    monkeypatch,
) -> None:
    store_path = tmp_path / "desktop-approvals.json"
    store_path.write_text("{not-json", encoding="utf-8")
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: DummyModel(),
    )

    agent = Agent(
        brain=StaticBrain(),
        desktop_policy_store=DesktopPolicyStore(store_path),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "canonical.db"),
    )

    assert agent.desktop_policy_runtime._rules == []  # noqa: SLF001
    assert any(
        event.get("event") == "desktop_policy_store_invalid" for event in agent.tracer.read_recent()
    )


def test_agent_confirmed_memory_reports_vector_sync_failure_as_partial_success(
    tmp_path,
    monkeypatch,
) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    preview = agent.build_memory_save_preview(
        "remember my editor is neovim",
        source_kind="chat.explicit_remember",
        source_id="session-vector-failure",
    )

    def fail_vector_sync(_atom) -> None:
        raise RuntimeError("vector unavailable")

    monkeypatch.setattr(agent._atom_embedding_index, "sync_atom", fail_vector_sync)

    result = agent.apply_confirmed_memory_save(
        preview,
        source_kind="chat.explicit_remember",
        source_id="session-vector-failure",
    )

    assert result.ok
    assert result.data["saved"] is True
    assert result.data["index_status"] == "partial"
    assert result.data["index_errors"] == [
        {
            "stable_key": "fact:my_editor_is_neovim",
            "code": "vector_sync_failed",
        }
    ]
    assert agent._canonical_store.get_by_stable_key("fact:my_editor_is_neovim") is not None


def test_agent_confirmed_memory_rejects_unknown_claim_type_without_raising(
    tmp_path,
    monkeypatch,
) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    result = agent.apply_confirmed_memory_save(
        {
            "text": "bad claim type",
            "claims": [
                {
                    "claim_type": "made_up",
                    "stable_key": "fact:bad",
                    "value_json": {"value": "bad"},
                    "confidence": 0.9,
                    "summary_text": "bad",
                }
            ],
        },
        source_kind="chat.explicit_remember",
        source_id="session-invalid-preview",
    )

    assert not result.ok
    assert result.meta is not None
    assert result.meta["code"] == "memory_preview_invalid"
    assert agent._canonical_store.get_by_stable_key("fact:bad") is None


def test_agent_explicit_remember_stream_builds_preview_without_write(
    tmp_path,
    monkeypatch,
) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    agent.runtime_mode = "ask"

    chunks = list(
        agent.respond_stream(
            [LLMMessage(role="user", content="remember my laptop hostname is alpha")]
        )
    )

    assert isinstance(chunks[-1], Done)
    assert agent.last_stream_response_raw is not None
    decision = json.loads(agent.last_stream_response_raw)
    assert decision["decision_type"] == "memory_save"
    assert decision["proposed_action"]["claims"][0]["stable_key"] == (
        "fact:my_laptop_hostname_is_alpha"
    )
    streamed_text = "".join(chunk.text for chunk in chunks if isinstance(chunk, TextDelta))
    assert json.loads(streamed_text) == decision
    assert agent._canonical_store.get_by_stable_key("fact:my_laptop_hostname_is_alpha") is None


def test_agent_memory_preview_uses_llm_enrichment_and_waits_for_confirm(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: DummyModel(),
    )
    agent = Agent(
        brain=JsonMemoryBrain(),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "canonical.db"),
    )
    agent.runtime_mode = "ask"

    response = agent.respond([LLMMessage(role="user", content="remember my editor is neovim")]).text

    decision = json.loads(response)
    proposed_action = decision["proposed_action"]
    proposed_keys = {claim["stable_key"] for claim in proposed_action["claims"]}
    assert "environment:editor" in proposed_keys
    assert agent._canonical_store.get_by_stable_key("environment:editor") is None

    result = agent.apply_confirmed_memory_save(
        proposed_action,
        source_kind="chat.explicit_remember",
        source_id="session-enriched",
    )
    assert result.ok
    atom = agent._canonical_store.get_by_stable_key("environment:editor")
    assert atom is not None
    assert atom.value_json == {"value": "neovim"}


def test_agent_context_budget_caps_workspace_and_keeps_system_first(
    tmp_path,
    monkeypatch,
) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    agent.memory.get_recent = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.memory.get_user_prefs = lambda: []  # type: ignore[attr-defined]
    agent.vectors.search = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    object.__setattr__(
        agent.memory_config,
        "context_budget",
        ContextBudgetConfig(
            total_chars=300,
            workspace_file_chars=120,
        ),
    )
    agent.set_workspace_context("big.txt", "x" * 1000)

    context = agent._build_context_messages([LLMMessage(role="user", content="hi")], "hi")

    assert context[0].role == "system"
    assert context[1].role == "user"
    assert agent.last_context_text is not None
    assert len(agent.last_context_text) <= 300
    assert "[[SLOT:workspace_file]]" in agent.last_context_text
    assert "x" * 200 not in agent.last_context_text


def test_agent_context_includes_pinned_atoms_before_canonical_memory(tmp_path, monkeypatch) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    agent.memory.get_recent = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.memory.get_user_prefs = lambda: []  # type: ignore[attr-defined]
    agent.vectors.search = lambda *args, **kwargs: []  # type: ignore[attr-defined]

    applied = _confirmed_save(
        agent,
        "remember i prefer markdown output",
        source_kind="chat.explicit_remember",
        source_id="session-3",
    )
    assert applied
    pinned = agent.pin_memory_atom("preference:response_format")
    assert pinned is not None
    assert pinned["pinned"] is True

    context = agent._build_context_messages([LLMMessage(role="user", content="hi")], "format")

    assert context[0].role == "system"
    assert agent.last_context_text is not None
    assert "[[SLOT:pinned_atoms]]" in agent.last_context_text
    assert "preference:response_format" in agent.last_context_text
    assert agent.last_context_text.index("[[SLOT:pinned_atoms]]") < agent.last_context_text.index(
        "[[SLOT:canonical_memory]]"
    )


def test_pin_unpin_keeps_vector_revision_in_sync(tmp_path, monkeypatch) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    _confirmed_save(
        agent,
        "remember i prefer markdown output",
        source_kind="chat.explicit_remember",
        source_id="session-pin",
    )

    for action in (agent.pin_memory_atom, agent.unpin_memory_atom):
        assert action("preference:response_format") is not None
        atom = agent._canonical_store.get_by_stable_key("preference:response_format")
        assert atom is not None
        records = [
            r
            for r in agent.vectors.list_namespace("atoms")
            if r.path == "preference:response_format"
        ]
        assert len(records) == 1
        assert records[0].meta["revision"] == atom.revision


def test_pin_succeeds_when_vector_sync_fails(tmp_path, monkeypatch) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    _confirmed_save(
        agent,
        "remember i prefer markdown output",
        source_kind="chat.explicit_remember",
        source_id="session-pin-fail",
    )

    def _boom(atom):
        raise RuntimeError("embeddings unavailable")

    agent._atom_embedding_index.sync_atom = _boom  # type: ignore[method-assign]
    pinned = agent.pin_memory_atom("preference:response_format")
    assert pinned is not None
    assert pinned["pinned"] is True


def test_agent_context_includes_session_summary_slot(tmp_path, monkeypatch) -> None:
    agent = _build_agent(tmp_path, monkeypatch)
    agent.memory.get_recent = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.memory.get_user_prefs = lambda: []  # type: ignore[attr-defined]
    agent.vectors.search = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.short_term.extend(
        [
            LLMMessage(role="user", content="обсудили PR-05"),
            LLMMessage(role="assistant", content="сделали session summary"),
        ]
    )

    summary = agent.prepare_session_summary(agent.short_term)
    assert summary is not None
    assert agent._canonical_store.list_atoms(stable_key_prefix="session:") == []
    saved = agent.apply_confirmed_memory_save(summary, source_kind="session.summary")
    assert saved.ok

    context = agent._build_context_messages([LLMMessage(role="user", content="hi")], "memory")

    assert context[0].role == "system"
    assert agent.last_context_text is not None
    assert "[[SLOT:session_summary]]" in agent.last_context_text
    assert "session:" in agent.last_context_text
    assert "ok" in agent.last_context_text


def test_prefs_slot_packs_whole_entries_not_truncated_values(tmp_path, monkeypatch) -> None:
    from shared.models import MemoryKind, MemoryRecord

    agent = _build_agent(tmp_path, monkeypatch)
    agent.memory.get_recent = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    agent.vectors.search = lambda *args, **kwargs: []  # type: ignore[attr-defined]
    long_value = "never deploy on friday " + "x" * 200
    agent.memory.get_user_prefs = lambda: [  # type: ignore[attr-defined]
        MemoryRecord(
            id="1",
            kind=MemoryKind.USER_PREF,
            content="",
            tags=[],
            timestamp="",
            meta={"key": "editor", "value": "neovim"},
        ),
        MemoryRecord(
            id="2",
            kind=MemoryKind.USER_PREF,
            content="",
            tags=[],
            timestamp="",
            meta={"key": "deploy_rule", "value": long_value},
        ),
    ]
    object.__setattr__(
        agent.memory_config,
        "context_budget",
        ContextBudgetConfig(total_chars=2000, prefs_chars=80),
    )

    agent._build_context_messages([LLMMessage(role="user", content="hi")], "hi")

    assert agent.last_context_text is not None
    assert "- editor: neovim" in agent.last_context_text
    # The oversized pref is skipped whole, never char-truncated into a
    # partial rule the model could misread.
    assert "deploy_rule" not in agent.last_context_text
    assert "never deploy" not in agent.last_context_text


def test_confirmed_memory_recalled_on_cold_agent_without_chat_history(tmp_path, monkeypatch):
    from memory.management import MemoryManagement

    def build(root):
        root.mkdir(exist_ok=True)
        return Agent(
            brain=StaticBrain(),
            memory_db_path=str(root / "memory.db"),
            vectors_db_path=str(root / "vectors.db"),
            memory_companion_db_path=str(root / "mc.db"),
            memory_inbox_db_path=str(root / "inbox.db"),
            canonical_atoms_db_path=str(root / "canonical.db"),
        )

    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: DummyModel(),
    )
    owner_path = tmp_path / "owner"
    first = build(owner_path)
    _confirmed_save(
        first,
        "remember my project codename is quasar42",
        source_kind="chat.explicit_remember",
        source_id="old-dialog",
    )
    for i in range(10):
        _confirmed_save(
            first,
            f"remember unrelated preference item{i}",
            source_kind="chat.explicit_remember",
            source_id="old-dialog",
        )
    # An unconfirmed proposal must never enter curated recall.
    first.build_memory_save_preview(
        "remember rejected codename phantom99",
        source_kind="chat.explicit_remember",
        source_id="old-dialog",
    )
    assert first._atom_embedding_index.verify_from_store().verified
    first.close()

    def must_not_initialize(*args, **kwargs):
        raise AssertionError("cold Ask must not initialize embeddings")

    monkeypatch.setattr("memory.vector_index.VectorIndex.load_local_model", must_not_initialize)
    reopened = build(owner_path)
    reopened.runtime_mode = "ask"
    messages = [LLMMessage(role="user", content="what is my project codename?")]
    context = reopened._build_context_messages(messages, messages[0].content)
    assert "quasar42" in context[0].content
    assert "phantom99" not in context[0].content
    assert len(context) == 2

    other = build(tmp_path / "other")
    other.runtime_mode = "ask"
    other_context = other._build_context_messages(messages, messages[0].content)
    assert "quasar42" not in other_context[0].content
    other.close()

    saved = next(
        atom for atom in reopened._canonical_store.list_atoms() if "quasar42" in atom.stable_key
    )
    manager = MemoryManagement(
        canonical_path=owner_path / "canonical.db",
        vectors_path=owner_path / "vectors.db",
        principal_id="local",
    )
    try:
        revised = manager.edit(
            atom_id=saved.atom_id,
            revision=saved.revision,
            value_json={"text": "my project codename is nova43"},
            summary_text="project codename nova43",
        )
        assert revised.ok
        edited_context = reopened._build_context_messages(messages, messages[0].content)
        assert "nova43" in edited_context[0].content
        assert "quasar42" not in edited_context[0].content

        # A later accepted claim on the same identity (new source) must not
        # regenerate the previous stable key as the pinned factual summary.
        from shared.canonical_atom_models import AtomStatus, Claim, utc_now_iso

        assert reopened._canonical_store.set_pinned(saved.stable_key, True)
        current = reopened._canonical_store.get_by_id(saved.atom_id)
        assert current is not None
        support = Claim(
            claim_type=current.claim_type,
            stable_key=saved.stable_key,
            value_json=current.value_json,
            confidence=current.confidence,
            summary_text="project codename nova43",
            is_explicit=True,
            source_kind="chat.explicit_remember",
            source_id="support-after-edit",
            created_at=utc_now_iso(),
        )
        supported = reopened._canonical_aggregator.upsert_claim(support)
        assert supported.stable_key == saved.stable_key
        assert supported.summary_text == "project codename nova43"

        from dataclasses import replace

        contradicted = reopened._canonical_aggregator.upsert_claim(
            replace(support, source_id="conflict", value_json={"text": "another claim"})
        )
        assert contradicted.status is AtomStatus.CONFLICT
        assert contradicted.summary_text == supported.summary_text
        resolved = reopened._canonical_aggregator.resolve_conflict(
            stable_key=saved.stable_key, action="activate"
        )
        assert resolved is not None
        assert resolved.summary_text == supported.summary_text
        changed = reopened._canonical_aggregator.resolve_conflict(
            stable_key=saved.stable_key,
            action="set_value",
            value_json={"text": "project codename nova43 corrected"},
        )
        assert changed is not None and "quasar42" not in changed.summary_text

        # Simulate an existing row polluted by the previous deterministic
        # summary implementation. Rendering still must not resurrect its key.
        old_summary = f"{saved.stable_key}=" + json.dumps(
            changed.value_json, ensure_ascii=False, sort_keys=True
        )
        reopened._canonical_store.upsert(replace(changed, summary_text=old_summary))
        pinned_context = reopened._build_context_messages(messages, messages[0].content)
        assert "nova43" in pinned_context[0].content
        assert "quasar42" not in pinned_context[0].content

        # A warm semantic index full of old records must not starve the
        # newly edited canonical value that currently has no vector.
        monkeypatch.setattr(
            "memory.vector_index.VectorIndex.load_local_model",
            lambda _self, _name: DummyModel(),
        )
        reopened.vectors.encode_text("warm")
        warm_context = reopened._build_context_messages(messages, messages[0].content)
        assert "nova43" in warm_context[0].content
        assert "quasar42" not in warm_context[0].content
        revised_atom = reopened._canonical_store.get_by_id(saved.atom_id)
        assert revised_atom is not None
        preview = manager.preview(revised_atom.atom_id, revised_atom.revision)
        removed = manager.confirm(str(preview["operation_id"]))
        assert removed.ok
    finally:
        manager.close()
    reopened.close()
    after_delete = build(owner_path)
    after_delete.runtime_mode = "ask"
    context = after_delete._build_context_messages(messages, messages[0].content)
    assert "quasar42" not in context[0].content
    assert "phantom99" not in context[0].content
    assert "nova43" not in context[0].content
    assert all("quasar42" not in row.path for row in after_delete.vectors.list_namespace("atoms"))
    after_delete.close()


def test_edited_memory_confirmation_never_runs_model_enrichment(tmp_path, monkeypatch):
    agent = _build_agent(tmp_path, monkeypatch)

    def unexpected_extract(*args, **kwargs):
        raise AssertionError("edited confirmation must not consult the model")

    monkeypatch.setattr(agent._claim_extractor, "extract", unexpected_extract)
    preview = agent.build_memory_save_preview(
        "my exact codename is quasar42",
        source_kind="chat.explicit_remember",
        source_id="edited",
        deterministic_only=True,
    )
    result = agent.apply_confirmed_memory_save(preview, source_kind="chat.explicit_remember")
    assert result.ok
    atom = agent._canonical_store.get_by_stable_key("fact:my_exact_codename_is_quasar42")
    assert atom is not None
    assert atom.value_json == {"text": "my exact codename is quasar42"}
