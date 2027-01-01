from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field

from core.desktop_runtime import DesktopRunAdmission
from llm.cancellation import cancel_generation
from shared.models import ActiveGenerationSnapshot


class GenerationRunBinding:
    """Desktop run identity captured FOR ONE chat generation.

    #362 review P1: the Agent's ``_active_desktop_run_id`` is mutable
    and belongs to whatever run currently executes, so reading it at
    cancel time can target a newer generation's run (or a desktop
    run left over from an earlier turn). This holder is created with
    the generation, written once by the run that generation started,
    and read only by that generation's cancel — first binding wins,
    later writes never replace it.
    """

    __slots__ = ("_lock", "_run_id", "_desktop_admission")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._run_id: str | None = None
        self._desktop_admission: DesktopRunAdmission | None = None

    def bind(self, run_id: str | None) -> None:
        """Record the run identity once; a repeat bind is a no-op."""
        if not isinstance(run_id, str) or not run_id:
            return
        with self._lock:
            if self._run_id is None:
                self._run_id = run_id

    def bind_desktop(self, admission: DesktopRunAdmission) -> None:
        with self._lock:
            if self._run_id not in {None, admission.run.task_run_id}:
                raise ValueError("Desktop generation binding changed")
            if self._desktop_admission not in {None, admission}:
                raise ValueError("Desktop generation admission changed")
            self._run_id = admission.run.task_run_id
            self._desktop_admission = admission

    @property
    def desktop_admission(self) -> DesktopRunAdmission | None:
        with self._lock:
            return self._desktop_admission

    @property
    def run_id(self) -> str | None:
        with self._lock:
            return self._run_id


@dataclass(frozen=True, slots=True)
class ActiveChatGeneration:
    session_id: str
    stream_id: str
    token: asyncio.Event
    finished: asyncio.Event
    #: STOP target of this generation only (never the Agent's field).
    run_binding: GenerationRunBinding = field(default_factory=GenerationRunBinding)
    manual_terminal: bool = False


@dataclass(frozen=True, slots=True)
class ChatCancellationResult:
    generation: ActiveChatGeneration
    close_errors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ChatCancellationMismatch:
    """Expected-generation CAS refusal: nothing was cancelled.

    The caller named the generation it saw (``expected_stream_id``)
    and the registry holds a different one (or none): the token of
    the live generation is untouched, no retained result is
    replayed, and ``active_generation`` is the snapshot fact
    (``{"stream_id", "cancelling"}`` or None) read under the same
    lock, so the caller can refresh what it shows instead of
    stopping a generation the user never saw.
    """

    active_generation: ActiveGenerationSnapshot | None


class ChatGenerationAlreadyActive(RuntimeError):
    pass


# Retained cancelled generations for idempotent repeat cancel
# (STOP/TTL slice S): bounded, oldest evicted first. A repeat cancel
# after the generation finished answers the same cancelled result
# instead of 409, until a new generation starts for the session
# (then cancel targets the new generation, as before) or the entry
# is evicted by the bound.
_MAX_RETAINED_CANCELLED = 128


class ChatCancellationRegistry:
    """Хранит ровно одну активную генерацию на UI-сессию."""

    def __init__(self, *, lock: asyncio.Lock | None = None) -> None:
        self._active: dict[str, ActiveChatGeneration] = {}
        self._cancelled: dict[str, ActiveChatGeneration] = {}
        # The app wires one lock shared with UIHub: generation
        # mutations (start/finish/cancel-token) and workflow
        # mutations (run_stop claim/record) then exclude snapshot
        # reads of either store, so a snapshot pairing
        # active_generation with run_stop is one consistent cut,
        # never facts from two different generations.
        self._lock = lock if lock is not None else asyncio.Lock()

    async def start(self, *, session_id: str, stream_id: str) -> ActiveChatGeneration:
        async with self._lock:
            return self.start_now(session_id=session_id, stream_id=stream_id)

    def start_now(
        self, *, session_id: str, stream_id: str, manual_terminal: bool = False
    ) -> ActiveChatGeneration:
        """Synchronous generation start; caller holds the lock.

        UIHub runs this via ``run_if_incarnation_current`` under the
        shared hub/registry lock, so the incarnation check and the
        generation registration are one section: a successor
        installed by import either lands first -- and the stale
        send starts no generation under its id -- or after the
        generation committed. The caller must hold the registry
        lock; this method takes none.
        """
        generation = ActiveChatGeneration(
            session_id=session_id,
            stream_id=stream_id,
            token=asyncio.Event(),
            finished=asyncio.Event(),
            manual_terminal=manual_terminal,
        )
        existing = self._active.get(session_id)
        if existing is not None and not existing.finished.is_set():
            raise ChatGenerationAlreadyActive(session_id)
        self._active[session_id] = generation
        # A new generation supersedes the retained cancelled one:
        # a later cancel targets the new generation, never the old.
        self._cancelled.pop(session_id, None)
        return generation

    async def request_cancel(
        self,
        session_id: str,
        expected_stream_id: str | None = None,
    ) -> ChatCancellationResult | ChatCancellationMismatch | None:
        """Cancel the session generation, optionally CAS-bound.

        ``expected_stream_id`` is the generation the caller saw:
        the comparison and the token set happen under the same
        lock, so a generation that changed between the UI snapshot
        and this request is never the one stopped. A mismatch
        cancels nothing -- neither the live generation nor a
        retained cancelled one is replayed -- and answers the
        current snapshot for a UI refresh. ``None`` keeps the
        legacy unconditional behaviour for callers that name no
        generation (older clients, a send whose stream was not
        observed yet, and server-side teardown such as a mode
        switch or a dropped decision request, where stopping
        whatever runs is the intent).
        """
        async with self._lock:
            outcome = self.request_cancel_now(session_id, expected_stream_id)
            if not isinstance(outcome, ActiveChatGeneration):
                return outcome
            generation = outcome
        close_errors = await asyncio.to_thread(cancel_generation, generation.token)
        return ChatCancellationResult(
            generation=generation,
            close_errors=tuple(close_errors),
        )

    def request_cancel_now(
        self,
        session_id: str,
        expected_stream_id: str | None = None,
    ) -> ActiveChatGeneration | ChatCancellationResult | ChatCancellationMismatch | None:
        """Synchronous cancel-token commit; caller holds the lock.

        Same admission semantics as :meth:`request_cancel` (named
        CAS, retained replay, legacy unnamed), but the token set
        happens in the caller's lock section: UIHub runs this via
        ``run_if_incarnation_current`` under the shared hub/registry
        lock, so the incarnation check and the token set are one
        section and a stale cancel never stops a successor's
        generation. Returns the generation whose token was newly
        set (the caller then closes it via ``request_cancel`` with
        its stream id, idempotent through the retained entry), a
        retained result, a mismatch, or None. The caller must hold
        the registry lock; this method takes none.
        """
        generation = self._active.get(session_id)
        if generation is None or generation.finished.is_set():
            # Idempotent repeat (slice S): a generation whose
            # cancel was already requested answers the same
            # result (the handler still waits for ``finished``
            # settlement) instead of 409. No generation was ever
            # cancelled for this session -> None, as before.
            # A named generation that is neither live nor the
            # retained cancelled one is a mismatch, not a
            # replay of somebody else's stop.
            retained = self._cancelled.get(session_id)
            if expected_stream_id is not None and (
                retained is None or retained.stream_id != expected_stream_id
            ):
                return ChatCancellationMismatch(active_generation=None)
            if retained is None:
                return None
            return ChatCancellationResult(generation=retained, close_errors=())
        if expected_stream_id is not None and generation.stream_id != expected_stream_id:
            return ChatCancellationMismatch(
                active_generation={
                    "stream_id": generation.stream_id,
                    "cancelling": generation.token.is_set(),
                },
            )
        generation.token.set()
        self._cancelled[session_id] = generation
        while len(self._cancelled) > _MAX_RETAINED_CANCELLED:
            self._cancelled.pop(next(iter(self._cancelled)))
        return generation

    def cancel_now(self, session_id: str) -> ActiveChatGeneration | None:
        """Set the cancel token synchronously; caller holds the lock.

        UIHub calls this from its workflow-commit hook while
        holding the shared hub/registry lock, so the incarnation
        check, the workflow write and the token set are one
        section: a successor generation cannot start in between
        (``start`` takes the same lock) and a stale mode switch
        never cancels it. The caller closes the generation
        afterwards via ``request_cancel`` with the returned
        stream id (the retained entry makes that idempotent).
        """
        generation = self._active.get(session_id)
        if generation is None or generation.finished.is_set():
            return None
        generation.token.set()
        self._cancelled[session_id] = generation
        while len(self._cancelled) > _MAX_RETAINED_CANCELLED:
            self._cancelled.pop(next(iter(self._cancelled)))
        return generation

    def cancel_manual_terminal_now(self, session_id: str) -> None:
        """Invalidate a manual terminal worker when its incarnation is pruned.

        Caller holds the shared hub/registry lock. Keep the generation active
        until the worker settles, but do not publish a replayable success or
        retain a cancellation grant for the replacement incarnation.
        """
        generation = self._active.get(session_id)
        if generation is not None and generation.manual_terminal:
            generation.token.set()
            self._cancelled.pop(session_id, None)

    def snapshot_now(self, session_id: str) -> ActiveGenerationSnapshot | None:
        """Synchronous active-generation fact; caller holds the lock.

        UIHub calls this while holding the shared hub/registry lock
        and building the rest of the snapshot, so the generation
        fact and the workflow facts (run_stop included) are read in
        one locked section. A generation that already settled is
        never reported as active; ``cancelling`` is the token state
        at snapshot time.
        """
        generation = self._active.get(session_id)
        if generation is None or generation.finished.is_set():
            return None
        return {
            "stream_id": generation.stream_id,
            "cancelling": generation.token.is_set(),
        }

    def matches_live_locked(
        self, generation: ActiveChatGeneration, *, caller_lock: asyncio.Lock
    ) -> bool:
        """Internal identity comparison in the shared Hub/registry lock section.

        A stream id alone is not the active generation or its STOP token.
        This read changes no registry state and never accepts a foreign lock.
        """
        return (
            caller_lock is self._lock
            and caller_lock.locked()
            and type(generation) is ActiveChatGeneration
            and self._active.get(generation.session_id) is generation
            and not generation.manual_terminal
            and not generation.token.is_set()
            and not generation.finished.is_set()
        )

    async def snapshot(self, session_id: str) -> ActiveGenerationSnapshot | None:
        """Typed active-generation fact for resync snapshots."""
        async with self._lock:
            return self.snapshot_now(session_id)

    async def is_active(self, session_id: str) -> bool:
        async with self._lock:
            generation = self._active.get(session_id)
            return generation is not None and not generation.finished.is_set()

    async def finish(self, generation: ActiveChatGeneration) -> None:
        async with self._lock:
            current = self._active.get(generation.session_id)
            if current is generation:
                self._active.pop(generation.session_id, None)
            generation.finished.set()

    async def shutdown(self) -> tuple[str, ...]:
        async with self._lock:
            generations = list(self._active.values())
            for generation in generations:
                generation.token.set()
        error_groups = await asyncio.gather(
            *(asyncio.to_thread(cancel_generation, item.token) for item in generations),
        )
        errors = tuple(error for group in error_groups for error in group)
        if generations:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(item.finished.wait() for item in generations)),
                    timeout=10,
                )
            except TimeoutError:
                errors = (*errors, "Timed out waiting for active chat generations to stop.")
        return errors
