"""Single source of protected-message selection (Intelligence, Slice 86).

Before this module the wiring manifest, history compaction, the
working set and the context pipeline each picked the "first/last user
message" independently. They disagreed when the first user message
was the saved response preferences inserted by
``core.response_preferences.compose_response_preferences``: the
manifest named the real first task as ``goal/initial-task`` while
compaction protected the preferences message, so compaction could
drop the goal and the transform then failed the whole run with
``preserved_missing`` (DOT P2 on PR #517).

``PreservedSelection.select`` is now the only place that decides
which messages are protected by role/semantics:

- every ``system`` message (policy and memory slots);
- every saved-preferences user message (protected as user settings,
  but never mistaken for the task);
- the initial task: first non-empty user message that is neither
  saved preferences nor a compaction stub;
- the current task: last such user message.

Consumers: ``llm.context_wiring`` (manifest + ``preserve_indices``),
``llm.history_compaction``, ``llm.working_set`` and
``llm.context_pipeline`` all derive their protected set from here.
Explicit ``preserve_indices`` from the run owner remain additive and
are not inferred from text. Selection marks text that must survive
verbatim; it creates no approval and raises no trust.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from llm.preserved_manifest import PreservedEntry, PreservedManifest
from shared.models import LLMMessage

#: Exact prefix of the saved-preferences user message inserted by
#: ``core.response_preferences.compose_response_preferences``. The
#: composer builds its content from this constant so the marker
#: cannot drift between producer and selectors.
SAVED_PREFERENCES_PREFIX = "These are the user's saved response preferences."

#: Prefix of the mechanical compaction stub (``llm.history_compaction``
#: re-exports it as ``STUB_PREFIX``). A stub is metadata about removed
#: history, never the user's task.
COMPACTION_STUB_PREFIX = "[COMPACTED HISTORY v1]"


def is_saved_preferences(message: LLMMessage) -> bool:
    """True for the saved response-preferences user message."""
    return message.role == "user" and message.content.startswith(SAVED_PREFERENCES_PREFIX)


def is_compaction_stub(message: LLMMessage) -> bool:
    """True for a mechanical compaction stub, not a user task."""
    return message.role == "user" and message.content.startswith(COMPACTION_STUB_PREFIX)


def _is_task(message: LLMMessage) -> bool:
    return (
        message.role == "user"
        and bool(message.content.strip())
        and not is_saved_preferences(message)
        and not is_compaction_stub(message)
    )


@dataclass(frozen=True)
class PreservedSelection:
    """Protected indices of one message list, by semantic role."""

    system_indices: tuple[int, ...] = ()
    preferences_indices: tuple[int, ...] = ()
    initial_task_index: int | None = None
    current_task_index: int | None = None
    task_count: int = 0

    @classmethod
    def select(cls, messages: Sequence[LLMMessage]) -> PreservedSelection:
        system: list[int] = []
        preferences: list[int] = []
        tasks: list[int] = []
        for index, message in enumerate(messages):
            if message.role == "system":
                system.append(index)
            elif is_saved_preferences(message):
                preferences.append(index)
            elif _is_task(message):
                tasks.append(index)
        return cls(
            system_indices=tuple(system),
            preferences_indices=tuple(preferences),
            initial_task_index=tasks[0] if tasks else None,
            current_task_index=tasks[-1] if tasks else None,
            task_count=len(tasks),
        )

    @property
    def protected_indices(self) -> tuple[int, ...]:
        """All indices compaction/working-set must keep verbatim."""
        indices = set(self.system_indices) | set(self.preferences_indices)
        if self.initial_task_index is not None:
            indices.add(self.initial_task_index)
        if self.current_task_index is not None:
            indices.add(self.current_task_index)
        return tuple(sorted(indices))

    def manifest(self, messages: Sequence[LLMMessage]) -> PreservedManifest:
        """Verbatim-preservation manifest for the same selection.

        System instructions present at run start and the initial (and,
        when distinct, current) user task must survive compaction
        verbatim. Approval/postcondition entries are not inferred
        from text; a caller with structured facts passes its own
        manifest. Preferences are protected by index, not claimed as
        a goal.
        """
        entries: list[PreservedEntry] = []
        for index in self.system_indices:
            content = messages[index].content
            if content.strip():
                entries.append(PreservedEntry.create("policy", f"system-{index}", content))
        if self.initial_task_index is not None:
            initial = messages[self.initial_task_index].content
            entries.append(PreservedEntry.create("goal", "initial-task", initial))
            if (
                self.current_task_index is not None
                and self.task_count > 1
                and messages[self.current_task_index].content != initial
            ):
                entries.append(
                    PreservedEntry.create(
                        "goal",
                        "current-task",
                        messages[self.current_task_index].content,
                    )
                )
        return PreservedManifest(entries=tuple(entries))
