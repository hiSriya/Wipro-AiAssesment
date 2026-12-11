"""Deterministic fake transport/VAD/VLM/TTS/playback adapters for tests.

Input: fixture events and configurable delays.
Output: repeatable events and metrics without network access or credentials.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Iterator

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



class FakeASR:
    """Deterministic ASR returning a fixed transcript after an optional delay."""

    def __init__(self, transcript: str = "What do you see?", delay_s: float = 0.0) -> None:
        self.transcript = transcript
        self.delay_s = delay_s

    async def transcribe(self, audio: object) -> str:
        del audio
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return self.transcript


class ThreadedFakeVLM:
    """Fake VLM that generates in a worker thread, like a real transformers model.

    Each token takes ``step_s`` of blocking ``time.sleep`` in the thread and the
    loop only checks the stop flag between steps, mirroring how a
    ``StoppingCriteria`` is evaluated once per decoding step. ``stopped_at``
    records when the worker thread actually exited, so tests and benchmarks can
    measure whether barge-in stopped *compute*, not just bookkeeping.
    """

    def __init__(self, tokens: tuple[str, ...], step_s: float = 0.02) -> None:
        self.tokens = tokens
        self.step_s = step_s
        self.stopped_at: float | None = None
        self.completed = False

    async def stream_response(
        self, request: MultimodalRequest, cancel: asyncio.Event
    ) -> AsyncIterator[PartialText]:
        from src.common.threaded_stream import iterate_in_thread

        self.stopped_at = None
        self.completed = False
        index = 0
        async for token in iterate_in_thread(self._generate, cancel, name="fake-vlm"):
            yield PartialText(index, token, False)
            index += 1
        if not cancel.is_set():
            yield PartialText(index, "", True)

    def _generate(self, stop: threading.Event) -> Iterator[str]:
        try:
            for token in self.tokens:
                if stop.is_set():
                    return
                time.sleep(self.step_s)
                yield token
            self.completed = True
        finally:
            self.stopped_at = time.perf_counter()
