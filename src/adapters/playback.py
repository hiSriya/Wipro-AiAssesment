"""Provider-neutral playback control used by the Phase 4 barge-in path."""

from __future__ import annotations

import asyncio
from typing import Protocol

from src.common.contracts import AudioChunk


class PlaybackAdapter(Protocol):
    async def play(self, chunk: AudioChunk) -> None:
        """Play one audio chunk."""

    async def stop(self) -> None:
        """Stop currently playing audio."""

    async def flush(self) -> None:
        """Discard queued audio that belongs to the interrupted response."""


class SoundDevicePlayback:
    """Real speaker playback using the installed sounddevice backend."""

    def __init__(self) -> None:
        self._playing = False
        self.stop_count = 0
        self.flush_count = 0

    async def play(self, chunk: AudioChunk) -> None:
        import numpy as np
        import sounddevice as sd

        samples = np.frombuffer(chunk.payload, dtype=np.int16)
        self._playing = True
        await asyncio.to_thread(sd.play, samples, chunk.sample_rate)
        await asyncio.to_thread(sd.wait)

    async def stop(self) -> None:
        import sounddevice as sd

        await asyncio.to_thread(sd.stop)
        self._playing = False
        self.stop_count += 1

    async def flush(self) -> None:
        self._playing = False
        self.flush_count += 1
