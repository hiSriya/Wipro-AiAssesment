"""Phase 1 session lifecycle, queues, transport validation, and VAD."""

from __future__ import annotations

import asyncio

from src.common.config import Phase1Config
from src.common.contracts import Event, Phase1Metrics, VideoFrame
from src.common.event_bus import BoundedEventQueue, QueueClosed
from src.phase1_ingestion.transport import TransportValidator
from src.phase1_ingestion.vad_factory import create_vad


class Phase1Session:
    """Own all state for one connection generation."""

    def __init__(self, session_id: str, config: Phase1Config | None = None) -> None:
        self.session_id = session_id
        self.config = config or Phase1Config()
        self.metrics = Phase1Metrics()
        self.transport = TransportValidator(self.config, self.metrics)
        self.vad = create_vad(self.config, self.metrics)
        self.audio_queue: BoundedEventQueue = BoundedEventQueue(self.config.audio_queue_size)
        self.video_queue: BoundedEventQueue = BoundedEventQueue(self.config.video_queue_size)
        self.events: asyncio.Queue[Event | None] = asyncio.Queue()
        self._closed = False

    async def ingest_audio(self, **kwargs: object) -> None:
        frame = self.transport.validate_audio(session_id=self.session_id, **kwargs)  # type: ignore[arg-type]
        await self.audio_queue.put(frame)
        queued_frame = await self.audio_queue.get()
        try:
            for event in self.vad.feed(queued_frame):
                await self.events.put(event)
        finally:
            self.audio_queue.task_done()

    async def ingest_video(self, **kwargs: object) -> None:
        frame = self.transport.validate_video(session_id=self.session_id, **kwargs)  # type: ignore[arg-type]
        if self.video_queue.closed:
            return
        if len(self.video_queue) >= self.video_queue.maxsize:
            # Live video: the freshest frame is the useful one, so evict the
            # oldest queued frame rather than rejecting the new one.
            self.video_queue.get_nowait()
            self.metrics.dropped_video_frames += 1
            self.metrics.queue_overflows += 1
        self.video_queue.put_nowait(frame)

    async def next_video(self) -> VideoFrame:
        """Return the next queued video frame (raises QueueClosed on close)."""
        frame = await self.video_queue.get()
        self.video_queue.task_done()
        return frame

    async def next_event(self) -> Event:
        event = await self.events.get()
        if event is None:
            raise QueueClosed
        return event

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for event in self.vad.finalize():
            await self.events.put(event)
        self.audio_queue.close()
        self.video_queue.close()
        await self.events.put(None)

    @property
    def closed(self) -> bool:
        return self._closed

