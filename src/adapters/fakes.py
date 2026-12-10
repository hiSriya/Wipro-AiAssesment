"""Deterministic fake transport/VAD/VLM/TTS/playback adapters for tests.

Input: fixture events and configurable delays.
Output: repeatable events and metrics without network access or credentials.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from src.common.contracts import AudioChunk, MultimodalRequest, PartialText


class FakeVLM:
    """Deterministic VLM that emits configured text chunks."""

    def __init__(self, chunks: tuple[str, ...] = ("Hello. ", "I can help."), delay_s: float = 0.0) -> None:
        self.chunks = chunks
        self.delay_s = delay_s

    async def stream_response(
        self, request: MultimodalRequest, cancel: object
    ) -> AsyncIterator[PartialText]:
        for index, chunk in enumerate(self.chunks):
            if cancel.is_set():
                return
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield PartialText(index, chunk, index == len(self.chunks) - 1)


class FakeTTS:
    """Deterministic TTS that converts each segment into one audio chunk."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s

    async def stream_audio(
        self, text: str, sequence_id: int, cancel: object
    ) -> AsyncIterator[AudioChunk]:
        if cancel.is_set():
            return
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if not cancel.is_set():
            yield AudioChunk(sequence_id, text, text.encode("utf-8"))

