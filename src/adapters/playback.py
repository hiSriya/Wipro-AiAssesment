"""Playback adapters and the streaming playback loop used by Phases 3 and 4."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from typing import Any, Protocol

from src.common.contracts import AudioChunk
from src.common.event_bus import get_unless_cancelled


class PlaybackAdapter(Protocol):
    async def play(self, chunk: AudioChunk) -> None:
        """Queue one audio chunk for output (may apply backpressure)."""

    async def stop(self) -> None:
        """Stop currently playing audio immediately."""

    async def flush(self) -> None:
        """Discard queued audio that belongs to the interrupted response."""

    async def drain(self) -> None:
        """Wait until all queued audio has been played."""


async def play_stream(
    audio: asyncio.Queue[AudioChunk | None],
    playback: PlaybackAdapter,
    cancel: asyncio.Event,
) -> int:
    """Forward chunks from the orchestrator to playback until end or cancel.

    Returns the number of chunks handed to playback. On normal completion it
    also waits for the device to finish playing.
    """
    played = 0
    while True:
        received, chunk = await get_unless_cancelled(audio, cancel)
        if not received:
            return played
        if chunk is None:
            await playback.drain()
            return played
        await playback.play(chunk)
        played += 1


class PcmBuffer:
    """Thread-safe FIFO of mono int16 samples shared with an audio callback."""

    def __init__(self) -> None:
        import numpy as np

        self._np = np
        self._chunks: deque[Any] = deque()
        self._offset = 0
        self._pending = 0
        self._lock = threading.Lock()

    @property
    def pending_samples(self) -> int:
        return self._pending

    def write(self, samples: Any) -> None:
        if len(samples) == 0:
            return
        with self._lock:
            self._chunks.append(samples)
            self._pending += len(samples)

    def read(self, count: int) -> tuple[Any, int]:
        """Return exactly ``count`` samples (zero-padded) and how many were real."""
        out = self._np.zeros(count, dtype=self._np.int16)
        filled = 0
        with self._lock:
            while filled < count and self._chunks:
                head = self._chunks[0]
                take = min(count - filled, len(head) - self._offset)
                out[filled : filled + take] = head[self._offset : self._offset + take]
                filled += take
                self._offset += take
                if self._offset >= len(head):
                    self._chunks.popleft()
                    self._offset = 0
            self._pending -= filled
        return out, filled

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            self._pending = 0


class SoundDevicePlayback:
    """Low-latency speaker output on one continuous sounddevice stream.

    ``play`` only enqueues samples, so playback never blocks synthesis, and
    chunks play back-to-back without the gaps of per-chunk ``sd.play``.
    ``stop``/``flush`` clear the buffer, so audio stops after at most one
    device block plus the device's output latency.
    ``first_output_at`` estimates when the first sample of the current
    response reached the speaker (callback time + reported output latency).
    """

    def __init__(self, *, block_ms: int = 20, max_buffered_s: float = 3.0, device: int | None = None) -> None:
        self.block_ms = block_ms
        self.max_buffered_s = max_buffered_s
        self.device = device
        self.stop_count = 0
        self.flush_count = 0
        self.first_output_at: float | None = None
        self._buffer = PcmBuffer()
        self._stream: Any = None
        self._rate: int | None = None

    def begin_response(self) -> None:
        self.first_output_at = None

    def _ensure_stream(self, sample_rate: int) -> None:
        if self._stream is not None and self._rate == sample_rate:
            return
        import sounddevice as sd

        self.close()
        self._rate = sample_rate
        self._stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=sample_rate * self.block_ms // 1000,
            latency="low",
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()

    def _callback(self, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        del time_info, status
        samples, real = self._buffer.read(frames)
        outdata[:, 0] = samples
        if real and self.first_output_at is None:
            latency = float(getattr(self._stream, "latency", 0.0) or 0.0)
            self.first_output_at = time.perf_counter() + latency

    async def play(self, chunk: AudioChunk) -> None:
        import numpy as np

        if self._rate is not None and chunk.sample_rate != self._rate:
            await self.drain()
        self._ensure_stream(chunk.sample_rate)
        limit = int(self.max_buffered_s * chunk.sample_rate)
        while self._buffer.pending_samples > limit:
            await asyncio.sleep(self.block_ms / 1000)
        self._buffer.write(np.frombuffer(chunk.payload, dtype="<i2"))

    async def stop(self) -> None:
        self._buffer.clear()
        self.stop_count += 1

    async def flush(self) -> None:
        self._buffer.clear()
        self.flush_count += 1

    async def drain(self) -> None:
        while self._buffer.pending_samples > 0:
            await asyncio.sleep(self.block_ms / 1000)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
