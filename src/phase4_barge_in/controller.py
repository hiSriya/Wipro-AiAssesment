"""Barge-in state machine and idempotent cancellation controller."""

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


@dataclass(slots=True)
class BargeInController:
    """Cancel generation/playback once and emit an acknowledgement."""

    session_id: str
    playback: PlaybackAdapter
    cancellation: asyncio.Event = field(default_factory=asyncio.Event)
    state: SessionState = SessionState.IDLE
    events: list[object] = field(default_factory=list)
    active_tasks: list[asyncio.Task[object]] = field(default_factory=list)

    def register_task(self, task: asyncio.Task[object]) -> None:
        self.active_tasks.append(task)

    async def handle_speech_started(self, sequence_id: int) -> CancellationAcknowledged:
        detected_at = time.perf_counter()
        if self.cancellation.is_set():
            existing = next(
                event for event in reversed(self.events) if isinstance(event, CancellationAcknowledged)
            )
            return existing

        self.state = SessionState.INTERRUPTED
        self.events.append(BargeInDetected(self.session_id, detected_at, sequence_id))
        self.cancellation.set()
        for task in self.active_tasks:
            if not task.done():
                task.cancel()
        self.events.append(GenerationCancelled(self.session_id, time.perf_counter()))
        await self.playback.stop()
        self.events.append(PlaybackStopped(self.session_id, time.perf_counter()))
        await self.playback.flush()
        acknowledged = CancellationAcknowledged(
            self.session_id, detected_at, time.perf_counter()
        )
        self.events.append(acknowledged)
        self.state = SessionState.COLLECTING_NEW_UTTERANCE
        return acknowledged

