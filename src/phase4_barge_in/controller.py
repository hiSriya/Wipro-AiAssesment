"""Barge-in state machine and idempotent cancellation controller.

Lifecycle per assistant response::

    cancel = controller.start_response()      # IDLE -> GENERATING, fresh cancel event
    controller.register_task(generation_task)
    controller.register_task(playback_task)
    ...user speaks...
    ack = await controller.handle_speech_started(seq, detected_at=...)
    ...or the response completes...
    controller.finish_response()              # -> IDLE

``handle_speech_started`` sets the shared cancellation event (which stops the
VLM/TTS worker threads at their next step), stops and flushes playback, then
waits briefly for the registered tasks to exit before acknowledging, so the
acknowledgement means "generation and playback have stopped", not just "a flag
was set". Concurrent and repeated calls for one response return the same
acknowledgement.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from src.adapters.playback import PlaybackAdapter
from src.common.contracts import (
    BargeInDetected,
    CancellationAcknowledged,
    GenerationCancelled,
    PlaybackStopped,
    SessionState,
)

_RESPONDING = (SessionState.GENERATING, SessionState.SPEAKING)


@dataclass(slots=True)
class BargeInController:
    """Cancel generation/playback once per response and emit an acknowledgement."""

    session_id: str
    playback: PlaybackAdapter
    cancellation: asyncio.Event = field(default_factory=asyncio.Event)
    state: SessionState = SessionState.IDLE
    events: list[object] = field(default_factory=list)
    active_tasks: list[asyncio.Task[object]] = field(default_factory=list)
    task_stop_timeout_s: float = 0.1
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    _acknowledgement: CancellationAcknowledged | None = field(default=None, init=False, repr=False)

    @property
    def is_responding(self) -> bool:
        return self.state in _RESPONDING

    def start_response(self) -> asyncio.Event:
        """Begin a new response; returns its fresh cancellation event."""
        self.cancellation = asyncio.Event()
        self.active_tasks = []
        self._acknowledgement = None
        self.state = SessionState.GENERATING
        return self.cancellation

    def mark_speaking(self) -> None:
        if self.state == SessionState.GENERATING:
            self.state = SessionState.SPEAKING

    def finish_response(self) -> None:
        self.active_tasks = []
        self.state = SessionState.IDLE

    def register_task(self, task: asyncio.Task[object]) -> None:
        self.active_tasks.append(task)

    async def handle_speech_started(
        self, sequence_id: int, *, detected_at: float | None = None
    ) -> CancellationAcknowledged | None:
        """Cancel the active response.

        ``detected_at`` is the ``time.perf_counter`` time the VAD reported
        speech; it defaults to now. Returns ``None`` when no response is active.
        """
        detected = time.perf_counter() if detected_at is None else detected_at
        async with self._lock:
            if self._acknowledgement is not None:
                return self._acknowledgement
            if not self.is_responding:
                return None

            self.state = SessionState.INTERRUPTED
            self.events.append(BargeInDetected(self.session_id, detected, sequence_id))
            self.cancellation.set()
            pending = [task for task in self.active_tasks if not task.done()]
            for task in pending:
                task.cancel()

            # Audible output first: it is what the user perceives.
            await self.playback.stop()
            await self.playback.flush()
            self.events.append(PlaybackStopped(self.session_id, time.perf_counter()))

            if pending:
                await asyncio.wait(pending, timeout=self.task_stop_timeout_s)
            self.events.append(GenerationCancelled(self.session_id, time.perf_counter()))

            acknowledged = CancellationAcknowledged(self.session_id, detected, time.perf_counter())
            self.events.append(acknowledged)
            self._acknowledgement = acknowledged
            self.state = SessionState.COLLECTING_NEW_UTTERANCE
            return acknowledged
