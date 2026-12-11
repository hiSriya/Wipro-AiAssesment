"""Deterministic playback fake for Phase 3/4 tests and benchmarks."""

from __future__ import annotations

import time

from src.common.contracts import AudioChunk


class FakePlayback:
    """Records every chunk and when it was played; stop/flush are counted."""

    def __init__(self) -> None:
        self.played: list[AudioChunk] = []
        self.played_at: list[float] = []
        self.stop_count = 0
        self.flush_count = 0
        self.first_output_at: float | None = None

    def begin_response(self) -> None:
        self.first_output_at = None

    async def play(self, chunk: AudioChunk) -> None:
        now = time.perf_counter()
        if self.first_output_at is None:
            self.first_output_at = now
        self.played.append(chunk)
        self.played_at.append(now)

    async def stop(self) -> None:
        self.stop_count += 1

    async def flush(self) -> None:
        self.flush_count += 1

    async def drain(self) -> None:
        return None
