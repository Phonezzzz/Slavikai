from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import subprocess
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from config.shell_config import DEFAULT_SHELL_CONFIG_PATH, load_shell_config
from shared.command_safety import is_hard_unsafe_command as _is_unsafe_shell_command
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.sandbox_execution import SandboxExecutionUnavailable, sandbox_execution_failure
from tools.shell_tool import _validate_args as _validate_shell_args


class TerminalSubscriberCapacityError(RuntimeError):
    """A new terminal SSE subscriber would exceed its budget."""


# Same subscriber-budget class as the chat events hub (E08 slice 45):
# the per-subscriber queue was bounded, the subscriber count was not.
DEFAULT_MAX_TERMINAL_SUBSCRIBERS_PER_SESSION = 32
DEFAULT_MAX_TOTAL_TERMINAL_SUBSCRIBERS = 256


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


# Terminal facts are must-deliver under subscriber queue overflow, the
# same delivery class as the chat events hub: droppable output is
# evicted first, otherwise the subscriber is marked out of sync and an
# explicit resync signal tells the client to refetch the snapshot
# instead of silently continuing with a gap.
_MUST_DELIVER_EVENT_TYPES = frozenset({"terminal.closed", "terminal.exited"})


@dataclass(eq=False)
class _SubscriberState:
    queue: asyncio.Queue[dict[str, JSONValue]]
    pending_resync: bool = False


@dataclass
class _EventRecord:
    event_id: str
    event: dict[str, JSONValue]


@dataclass
class _TerminalState:
    terminal_id: str
    session_id: str
    workspace_root: str
    spawn_cwd: str
    rows: int
    cols: int
    status: str = "running"
    created_at: str = field(default_factory=_utc_iso_now)
    updated_at: str = field(default_factory=_utc_iso_now)
    closed_at: str | None = None
    exit_code: int | None = None
    output: str = ""
    event_buffer: deque[_EventRecord] = field(default_factory=deque)
    subscribers: dict[asyncio.Queue[dict[str, JSONValue]], _SubscriberState] = field(
        default_factory=dict
    )
    process: subprocess.Popen[bytes] | None = None
    master_fd: int | None = None
    read_task: asyncio.Task[None] | None = None
    wait_task: asyncio.Task[None] | None = None
    close_requested: bool = False
    # Set when the in-flight close attempt settles; concurrent
    # close/delete callers wait on it instead of confirming a stop
    # that is still being killed.
    close_settled: asyncio.Event | None = None
    # Set under the manager lock when the final session-deleted
    # signal has been force-delivered to this incarnation's
    # subscribers: concurrent delete paths (explicit delete plus
    # the scheduled prune cleanup) must not deliver it twice.
    session_deleted_notified: bool = False
    # Set when the bounded event buffer evicts its oldest event: a
    # cursorless replay from the buffer start is then a suffix, not
    # the whole history, and must say so instead of silently
    # presenting a truncated prefix as complete.
    events_evicted: bool = False


class TerminalTool:
    """Single terminal implementation for oneshot commands and PTY sessions."""

    def __init__(
        self,
        *,
        output_max_chars: int = 64_000,
        event_buffer_size: int = 256,
        subscriber_queue_maxsize: int = 256,
        max_subscribers_per_session: int = DEFAULT_MAX_TERMINAL_SUBSCRIBERS_PER_SESSION,
        max_total_subscribers: int = DEFAULT_MAX_TOTAL_TERMINAL_SUBSCRIBERS,
        default_rows: int = 24,
        default_cols: int = 80,
    ) -> None:
        self._output_max_chars = max(4_096, output_max_chars)
        self._event_buffer_size = max(16, event_buffer_size)
        self._subscriber_queue_maxsize = max(16, subscriber_queue_maxsize)
        self._max_subscribers_per_session = (
            max_subscribers_per_session
            if max_subscribers_per_session > 0
            else DEFAULT_MAX_TERMINAL_SUBSCRIBERS_PER_SESSION
        )
        self._max_total_subscribers = (
            max_total_subscribers
            if max_total_subscribers > 0
            else DEFAULT_MAX_TOTAL_TERMINAL_SUBSCRIBERS
        )
        self._default_rows = max(1, default_rows)
        self._default_cols = max(1, default_cols)
        self._states: dict[str, _TerminalState] = {}
        # Queue -> owning incarnation, so unsubscribe/flush stay
        # identity-bound after a successor replaces the state
        # under the same session id. Entries live exactly as long
        # as the subscription (handler finally unsubscribes).
        self._subscriber_states: dict[asyncio.Queue[dict[str, JSONValue]], _TerminalState] = {}
        self._lock = asyncio.Lock()
        self._cleanup_tasks: set[asyncio.Task[None]] = set()

    def handle(self, request: ToolRequest) -> ToolResult:
        mode = str(request.args.get("mode") or "oneshot").strip().lower()
        if mode != "oneshot":
            return ToolResult.failure(
                "PTY terminal mode is managed through the async terminal runtime."
            )
        command = str(request.args.get("command") or "").strip()
        cwd_mode = str(request.args.get("cwd_mode") or "session_root").strip().lower()
        workspace_root_raw = request.args.get("workspace_root")
        sandbox_root_raw = request.args.get("sandbox_root")
        workspace_root = (
            Path(workspace_root_raw).expanduser().resolve()
            if isinstance(workspace_root_raw, str) and workspace_root_raw.strip()
            else (Path("sandbox") / "project").resolve()
        )
        sandbox_root = (
            Path(sandbox_root_raw).expanduser().resolve()
            if isinstance(sandbox_root_raw, str) and sandbox_root_raw.strip()
            else Path("sandbox").resolve()
        )
        return self.run_oneshot(
            command=command,
            cwd_mode=cwd_mode,
            workspace_root=workspace_root,
            sandbox_root=sandbox_root,
        )

    def run_oneshot(
        self,
        *,
        command: str,
        cwd_mode: str,
        workspace_root: Path,
        sandbox_root: Path,
    ) -> ToolResult:
        command = command.strip()
        cwd_mode = cwd_mode.strip().lower()
        if not command:
            return ToolResult.failure("Не указана команда.")
        if _is_unsafe_shell_command(command):
            return ToolResult.failure("Опасная команда заблокирована.")

        try:
            cfg = load_shell_config(DEFAULT_SHELL_CONFIG_PATH)
        except Exception as exc:  # noqa: BLE001
            return ToolResult.failure(f"Ошибка загрузки shell config: {exc}")

        try:
            args = shlex.split(command)
        except ValueError as exc:
            return ToolResult.failure(f"Ошибка парсинга команды: {exc}")
        validation_error = _validate_shell_args(args, set(cfg.allowed_commands))
        if validation_error:
            return ToolResult.failure(validation_error)

        if cwd_mode == "session_root":
            cwd = workspace_root
        elif cwd_mode == "sandbox":
            cwd = sandbox_root
        else:
            return ToolResult.failure("cwd_mode должен быть session_root|sandbox.")
        if not cwd.exists() or not cwd.is_dir():
            return ToolResult.failure("Рабочая директория для команды не найдена.")

        return sandbox_execution_failure()

    async def create_or_get(
        self,
        session_id: str,
        *,
        workspace_root: str,
        rows: int | None = None,
        cols: int | None = None,
    ) -> dict[str, JSONValue]:
        raise SandboxExecutionUnavailable()

    async def get_snapshot(self, session_id: str) -> dict[str, JSONValue] | None:
        async with self._lock:
            state = self._states.get(session_id)
            if state is None:
                return None
            return self._snapshot_for_state(state)

    async def write_input(self, session_id: str, data: str) -> dict[str, JSONValue]:
        raise SandboxExecutionUnavailable()

    async def resize(
        self,
        session_id: str,
        *,
        rows: int,
        cols: int,
    ) -> dict[str, JSONValue]:
        raise SandboxExecutionUnavailable()

    async def close(self, session_id: str) -> dict[str, JSONValue]:
        async with self._lock:
            state = self._states.get(session_id)
            if state is None:
                raise KeyError("terminal not started")
        await self._close_state(state)
        return await self.require_snapshot(session_id)

    async def _close_state(self, state: _TerminalState) -> None:
        while True:
            async with self._lock:
                if state.status != "running":
                    return
                if (
                    state.close_requested
                    and state.close_settled is not None
                    and state.close_settled.is_set()
                    and (state.process is None or state.process.poll() is not None)
                ):
                    # A previous close attempt already settled with
                    # the process dead; the wait loop owns the
                    # status transition, this caller only confirms.
                    return
                if state.close_requested and state.close_settled is not None:
                    settled = state.close_settled
                    process = None
                    owner = False
                else:
                    state.close_requested = True
                    settled = asyncio.Event()
                    state.close_settled = settled
                    process = state.process
                    owner = True
            if not owner:
                # Another caller owns the in-flight kill; wait for
                # it to settle, then re-check: if that attempt was
                # cancelled with the process still alive, this
                # caller becomes the next owner instead of
                # confirming a stop that never completed.
                await settled.wait()
                continue
            try:
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        await asyncio.wait_for(asyncio.to_thread(process.wait), timeout=2)
                    except TimeoutError:
                        process.kill()
                        await asyncio.to_thread(process.wait)
                # The wait loop owns the status transition and the
                # closed/exited event; settle it before confirming
                # the close, or require_snapshot/delete can report
                # a stale "running" for a dead process.
                wait_task = state.wait_task
                if (
                    wait_task is not None
                    and wait_task is not asyncio.current_task()
                    and not wait_task.done()
                ):
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(asyncio.shield(wait_task), timeout=2)
            finally:
                if process is not None and process.poll() is None:
                    # Cancelled mid-kill: release ownership so a
                    # waiting caller retries the stop.
                    async with self._lock:
                        if state.close_settled is settled:
                            state.close_requested = False
                            state.close_settled = None
                settled.set()
            return

    def schedule_delete_session(self, session_id: str) -> None:
        """Schedule cleanup from the synchronous session-prune callback.

        The state object is captured now: if the session is
        recreated under the same id before the task runs, the
        cleanup must close and drop only the incarnation that was
        pruned, never its successor.
        """
        state = self._states.get(session_id)
        if state is None:
            return
        task = asyncio.create_task(
            self._delete_session_state(session_id, state),
            name=f"terminal-delete:{session_id}",
        )
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    async def delete_session(self, session_id: str) -> None:
        async with self._lock:
            state = self._states.get(session_id)
        if state is None:
            return
        await self._delete_session_state(session_id, state)

    def capture_session_state(self, session_id: str) -> object | None:
        """Opaque identity of the terminal incarnation now live.

        Pairs with :meth:`delete_captured_session_state`: a
        caller that verified a session incarnation and then
        awaits must close only the terminal that belonged to
        that incarnation, never a successor terminal created
        under the same session id in the window.
        """
        return self._states.get(session_id)

    async def delete_captured_session_state(
        self,
        session_id: str,
        expected: object | None,
    ) -> None:
        if expected is None:
            return
        await self._delete_session_state(session_id, cast(_TerminalState, expected))

    async def _delete_session_state(self, session_id: str, expected: _TerminalState) -> None:
        await self._close_state(expected)
        async with self._lock:
            if expected.session_deleted_notified:
                return
            expected.session_deleted_notified = True
            if self._states.get(session_id) is expected:
                self._states.pop(session_id, None)
            state = expected
            # The final fact of this incarnation. The reason
            # distinguishes session deletion (explicit delete,
            # TTL/capacity prune, import replace/merge-overwrite --
            # every path funnels here) from an ordinary terminal
            # close, whose semantics do not change: the stream
            # stays open for a successor terminal. With
            # reason=session_deleted no event can ever follow for
            # this incarnation, so the SSE handler ends the stream
            # (EOF) instead of holding an orphan on keep-alives,
            # exactly like the chat events stream. A successor
            # already installed under the same id survives; only
            # this incarnation's subscribers are notified.
            # No id: the final fact is not appended to the replay
            # buffer (the incarnation is gone), so a minted id is
            # not a replay position -- a client reconnecting with
            # it against a successor read stale instead of keeping
            # its last real cursor, which already reads stale
            # against the successor honestly. Same contract as the
            # chat session_deleted signal.
            closed_event: dict[str, JSONValue] = {
                "type": "terminal.closed",
                "ts": _utc_iso_now(),
                "payload": {
                    "session_id": session_id,
                    "terminal_id": state.terminal_id,
                    "status": state.status,
                    "reason": "session_deleted",
                },
            }
            for subscriber in list(state.subscribers.values()):
                # The state is gone after this, so no later publish or
                # drain-flush can deliver a pending resync: flush it
                # first, then force-deliver the terminal fact. A full
                # queue evicts droppable output, and as a last resort
                # its oldest event -- the closed fact supersedes it.
                self._flush_pending_resync_locked(state, subscriber, force=True)
                self._deliver_locked(subscriber, closed_event, force=True)

    async def shutdown(self) -> None:
        if self._cleanup_tasks:
            await asyncio.gather(*tuple(self._cleanup_tasks), return_exceptions=True)
        async with self._lock:
            session_ids = list(self._states.keys())
        for session_id in session_ids:
            with contextlib.suppress(KeyError, RuntimeError):
                await self.close(session_id)

    def _subscribe_locked(self, state: _TerminalState) -> asyncio.Queue[dict[str, JSONValue]]:
        queue: asyncio.Queue[dict[str, JSONValue]] = asyncio.Queue(
            maxsize=self._subscriber_queue_maxsize
        )
        # Refused at the budget, never evicting a live subscriber;
        # unsubscribe/disconnect frees the slot.
        if len(state.subscribers) >= self._max_subscribers_per_session:
            raise TerminalSubscriberCapacityError("terminal subscriber capacity exceeded")
        total = sum(len(item.subscribers) for item in self._states.values())
        if total >= self._max_total_subscribers:
            raise TerminalSubscriberCapacityError("terminal subscriber capacity exceeded")
        state.subscribers[queue] = _SubscriberState(queue=queue)
        self._subscriber_states[queue] = state
        return queue

    async def subscribe(self, session_id: str) -> asyncio.Queue[dict[str, JSONValue]]:
        async with self._lock:
            state = self._states.get(session_id)
            if state is None:
                raise KeyError("terminal not started")
            return self._subscribe_locked(state)

    async def subscribe_with_replay(
        self,
        session_id: str,
        *,
        last_event_id: str | None,
        from_start: bool = False,
    ) -> tuple[asyncio.Queue[dict[str, JSONValue]], list[dict[str, JSONValue]], bool]:
        """Subscribe and slice the replay buffer in one lock section.

        Returns (queue, replay_events, stale_last_event_id). The
        queue and the replay slice belong to the same terminal
        incarnation by construction: registering the subscriber and
        reading the buffer under separate lock acquisitions let a
        session delete + successor install land between them, so
        the stream replayed the successor's buffer while its live
        queue was the dropped incarnation's (final
        ``session_deleted`` fact, then EOF, successor live events
        never delivered). The chat events stream has the same
        atomic shape (``subscribe_with_initial_snapshot``).
        """
        async with self._lock:
            state = self._states.get(session_id)
            if state is None:
                raise KeyError("terminal not started")
            queue = self._subscribe_locked(state)
            replay, stale = self._events_since_locked(
                state, last_event_id=last_event_id, from_start=from_start
            )
            return queue, replay, stale

    def _owning_state_locked(
        self,
        session_id: str,
        queue: asyncio.Queue[dict[str, JSONValue]],
    ) -> _TerminalState | None:
        # Identity-bound: the queue names its incarnation. A
        # successor installed under the same session id must not
        # absorb the old subscriber's unsubscribe/flush, and the
        # old state (if still registered under another id) still
        # releases its slot.
        owner = self._subscriber_states.get(queue)
        if owner is not None and queue in owner.subscribers:
            return owner
        state = self._states.get(session_id)
        if state is not None and queue in state.subscribers:
            return state
        return None

    async def unsubscribe(
        self,
        session_id: str,
        queue: asyncio.Queue[dict[str, JSONValue]],
    ) -> None:
        async with self._lock:
            state = self._owning_state_locked(session_id, queue)
            self._subscriber_states.pop(queue, None)
            if state is None:
                return
            state.subscribers.pop(queue, None)

    @staticmethod
    def _events_since_locked(
        state: _TerminalState,
        *,
        last_event_id: str | None,
        from_start: bool,
    ) -> tuple[list[dict[str, JSONValue]], bool]:
        if last_event_id is None:
            if not from_start:
                # No replay position was named (ambiguous
                # cursor): the caller signals resync instead.
                return [], False
            # Cursorless connect replays the whole bounded
            # buffer: output and terminal facts published
            # before the connect (or between a snapshot fetch
            # and subscribe) are delivered, not silently lost
            # behind keep-alives. The flag reports a truncated
            # prefix when the buffer already evicted events.
            return (
                [dict(record.event) for record in state.event_buffer],
                state.events_evicted,
            )
        events = list(state.event_buffer)
        replay_start = -1
        for idx, record in enumerate(events):
            if record.event_id == last_event_id:
                replay_start = idx + 1
                break
        if replay_start < 0:
            # Unknown cursor: evicted, fabricated, or minted by a
            # previous incarnation of this session/terminal. All
            # three are stale -- resync, never replay a successor
            # suffix as if the position were valid.
            return [], True
        return [dict(record.event) for record in events[replay_start:]], False

    async def get_events_since(
        self,
        session_id: str,
        *,
        last_event_id: str | None,
        from_start: bool = False,
    ) -> tuple[list[dict[str, JSONValue]], bool]:
        async with self._lock:
            state = self._states.get(session_id)
            if state is None:
                raise KeyError("terminal not started")
            return self._events_since_locked(
                state, last_event_id=last_event_id, from_start=from_start
            )

    async def require_snapshot(self, session_id: str) -> dict[str, JSONValue]:
        snapshot = await self.get_snapshot(session_id)
        if snapshot is None:
            raise KeyError("terminal not started")
        return snapshot

    async def _read_loop(self, session_id: str, terminal_id: str) -> None:
        while True:
            async with self._lock:
                state = self._states.get(session_id)
                if state is None or state.terminal_id != terminal_id:
                    return
                master_fd = state.master_fd
            if master_fd is None:
                return
            try:
                chunk = await asyncio.to_thread(os.read, master_fd, 4096)
            except OSError:
                return
            if not chunk:
                return
            text = chunk.decode("utf-8", errors="replace")
            async with self._lock:
                state = self._states.get(session_id)
                if state is None or state.terminal_id != terminal_id:
                    return
                state.output = self._trim_output(state.output + text)
                state.updated_at = _utc_iso_now()
                self._append_event_locked(
                    state,
                    "terminal.output",
                    {
                        "session_id": session_id,
                        "terminal_id": state.terminal_id,
                        "data": text,
                    },
                )
                self._publish_to_subscribers_locked(state, state.event_buffer[-1].event)

    async def _wait_loop(self, session_id: str, terminal_id: str) -> None:
        async with self._lock:
            state = self._states.get(session_id)
            if state is None or state.terminal_id != terminal_id or state.process is None:
                return
            process = state.process
        exit_code = await asyncio.to_thread(process.wait)
        async with self._lock:
            state = self._states.get(session_id)
            if state is None or state.terminal_id != terminal_id:
                return
            if state.status == "closed":
                return
            state.exit_code = exit_code
            state.closed_at = _utc_iso_now()
            state.updated_at = state.closed_at
            state.status = "closed" if state.close_requested else "exited"
            self._cleanup_process_handles_locked(state)
            event_type = "terminal.closed" if state.close_requested else "terminal.exited"
            self._append_event_locked(
                state,
                event_type,
                {
                    "session_id": session_id,
                    "terminal_id": state.terminal_id,
                    "status": state.status,
                    "exit_code": exit_code,
                },
            )
            self._publish_to_subscribers_locked(state, state.event_buffer[-1].event)

    def _append_event_locked(
        self,
        state: _TerminalState,
        event_type: str,
        payload: dict[str, JSONValue],
    ) -> None:
        event: dict[str, JSONValue] = {
            "id": uuid.uuid4().hex,
            "type": event_type,
            "ts": _utc_iso_now(),
            "payload": payload,
        }
        event_id = str(event["id"])
        state.event_buffer.append(_EventRecord(event_id=event_id, event=event))
        while len(state.event_buffer) > self._event_buffer_size:
            state.event_buffer.popleft()
            state.events_evicted = True

    async def flush_pending_resync(
        self,
        session_id: str,
        queue: asyncio.Queue[dict[str, JSONValue]],
    ) -> None:
        """Deliver a pending resync signal once queue space frees up.

        The SSE loop calls this after draining an event: when overflow
        left the queue full, the resync could not be queued then, and
        no later publish is guaranteed to flush it.
        """
        async with self._lock:
            state = self._owning_state_locked(session_id, queue)
            if state is None:
                return
            subscriber = state.subscribers.get(queue)
            if subscriber is None:
                return
            self._flush_pending_resync_locked(state, subscriber)

    def _publish_to_subscribers_locked(
        self,
        state: _TerminalState,
        event: dict[str, JSONValue],
    ) -> None:
        for subscriber in list(state.subscribers.values()):
            self._flush_pending_resync_locked(state, subscriber)
            self._deliver_locked(subscriber, event)

    def _deliver_locked(
        self,
        subscriber: _SubscriberState,
        event: dict[str, JSONValue],
        *,
        force: bool = False,
    ) -> None:
        queue = subscriber.queue
        try:
            queue.put_nowait(event)
            return
        except asyncio.QueueFull:
            pass
        event_type = event.get("type")
        if force or event_type in _MUST_DELIVER_EVENT_TYPES:
            # Must-deliver: evict droppable output first. Queued
            # terminal facts are never evicted for another fact,
            # except under force (session deletion), where no later
            # delivery path exists and the closed fact supersedes
            # the oldest queued event.
            if self._evict_oldest_output(queue):
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    pass
                else:
                    # The evicted output is a gap in the stream: the
                    # terminal fact arrives, and a resync still tells
                    # the client to refetch the snapshot output.
                    # Under force (deletion) no flush path remains
                    # and the closed fact ends the stream anyway.
                    if not force:
                        subscriber.pending_resync = True
                    return
            if force and self._evict_oldest_event(queue):
                try:
                    queue.put_nowait(event)
                    return
                except asyncio.QueueFull:
                    pass
        # Delivery is impossible without dropping queued events: the
        # subscriber stays registered and is marked out of sync, so
        # an explicit resync signal replaces the silent gap. The
        # dropped event is recovered from the snapshot on refetch.
        subscriber.pending_resync = True

    def _flush_pending_resync_locked(
        self,
        state: _TerminalState,
        subscriber: _SubscriberState,
        *,
        force: bool = False,
    ) -> None:
        if not subscriber.pending_resync:
            return
        # No id: the signal is not a replay position (the manager
        # only knows buffer ids, so a fabricated cursor would
        # resync-loop on reconnect). The client contract is the
        # same as for a stale cursor: close the stream, refetch
        # the snapshot, reopen cursorless.
        event: dict[str, JSONValue] = {
            "type": "terminal.resync_required",
            "ts": _utc_iso_now(),
            "payload": {
                "session_id": state.session_id,
                "reason": "subscriber_overflow",
                "resync_only": True,
            },
        }
        queue = subscriber.queue
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            if not self._evict_oldest_output(queue) and not (
                force and self._evict_oldest_event(queue)
            ):
                # Queue holds only terminal facts; keep the resync
                # pending until the consumer drains space
                # (flush_pending_resync).
                return
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                return
        subscriber.pending_resync = False

    @staticmethod
    def _queue_items(
        queue: asyncio.Queue[dict[str, JSONValue]],
    ) -> deque[dict[str, JSONValue]] | None:
        items = getattr(queue, "_queue", None)
        if not isinstance(items, deque):
            return None
        return cast("deque[dict[str, JSONValue]]", items)

    def _evict_oldest_output(
        self,
        queue: asyncio.Queue[dict[str, JSONValue]],
    ) -> bool:
        items = self._queue_items(queue)
        if items is None:
            return False
        target_idx = None
        for idx, candidate in enumerate(items):
            if candidate.get("type") == "terminal.output":
                target_idx = idx
                break
        if target_idx is None:
            return False
        del items[target_idx]
        return True

    def _evict_oldest_event(
        self,
        queue: asyncio.Queue[dict[str, JSONValue]],
    ) -> bool:
        items = self._queue_items(queue)
        if not items:
            return False
        del items[0]
        return True

    def _snapshot_for_state(self, state: _TerminalState) -> dict[str, JSONValue]:
        return {
            "terminal_id": state.terminal_id,
            "status": state.status,
            "workspace_root": state.workspace_root,
            "spawn_cwd": state.spawn_cwd,
            "rows": state.rows,
            "cols": state.cols,
            "created_at": state.created_at,
            "updated_at": state.updated_at,
            "closed_at": state.closed_at,
            "exit_code": state.exit_code,
            "output": state.output,
            # Replay position of this snapshot: a client that
            # refetches the snapshot reopens the stream with this
            # cursor and receives exactly the events after the
            # snapshot -- no gap, no duplicate output. None when
            # nothing was published yet (cursorless replay is then
            # the whole history).
            "last_event_id": (state.event_buffer[-1].event_id if state.event_buffer else None),
        }

    def _cleanup_process_handles_locked(self, state: _TerminalState) -> None:
        if state.master_fd is not None:
            with contextlib.suppress(OSError):
                os.close(state.master_fd)
            state.master_fd = None

    def _trim_output(self, text: str) -> str:
        if len(text) <= self._output_max_chars:
            return text
        return text[-self._output_max_chars :]
