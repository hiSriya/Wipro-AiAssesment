"""Deterministic playback fake for Phase 4 tests."""

from __future__ import annotations

from src.common.contracts import AudioChunk


class FakePlayback:
    def __init__(self) -> None:
        self.played: list[AudioChunk] = []
        self.stop_count = 0
        self.flush_count = 0

    async def play(self, chunk: AudioChunk) -> None:
        self.played.append(chunk)

    async def stop(self) -> None:
        self.stop_count += 1

    async def flush(self) -> None:
        self.flush_count += 1
