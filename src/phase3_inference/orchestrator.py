"""Streaming multimodal reasoning and response orchestration.

Input: a multimodal request, a cancellation event and, optionally, an output
queue plus the time the user stopped speaking.
Output: audio chunks pushed to the output queue *as they are synthesized*,
and a ``Phase3Result`` (full text, chunks, metrics) when the response ends.

Pipeline (all stages run concurrently, joined by bounded queues):

    VLM token stream -> ResponseSegmenter -> segment queue -> TTS worker
                                                    -> audio_out queue -> playback / transport

Cancellation (barge-in) is a normal control-flow event: setting ``cancel``
unblocks every queue operation, stops the VLM/TTS worker threads at their next
step, and the run returns with ``metrics.cancelled`` and no memory commit.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from src.adapters.tts import TTSAdapter
from src.adapters.vlm import VLMAdapter
from src.common.contracts import (
    AudioChunk,
    MultimodalRequest,
    PartialText,
    Phase3Metrics,
    Phase3Result,
)
from src.common.event_bus import get_unless_cancelled, put_unless_cancelled
from src.phase3_inference.memory import ConversationMemory
from src.phase3_inference.response_segmenter import ResponseSegmenter


AudioOutput = asyncio.Queue  # asyncio.Queue[AudioChunk | None]; None marks end of response


class Phase3Orchestrator:
    """Overlap VLM text generation, TTS synthesis and audio output."""

    def __init__(
        self,
        vlm: VLMAdapter,
        tts: TTSAdapter,
        memory: ConversationMemory | None = None,
        segmenter: ResponseSegmenter | None = None,
        *,
        segment_queue_size: int = 8,
    ) -> None:
        if segment_queue_size <= 0:
            raise ValueError("segment_queue_size must be positive")
        self.vlm = vlm
        self.tts = tts
        self.memory = memory or ConversationMemory()
        self.segmenter = segmenter or ResponseSegmenter()
        self.segment_queue_size = segment_queue_size

    async def run(
        self,
        request: MultimodalRequest,
        cancel: asyncio.Event | None = None,
        *,
        audio_out: AudioOutput | None = None,
        utterance_ended_at: float | None = None,
    ) -> Phase3Result:
        """Run one response.

        ``audio_out`` receives each ``AudioChunk`` as soon as it exists,
        followed by ``None`` when the response completes (not on cancel; the
        consumer watches ``cancel``). ``utterance_ended_at`` is the
        ``time.perf_counter`` time the user stopped speaking; when given,
        ``metrics.ttfab_ms`` is measured from it.
        """
        cancellation = cancel or asyncio.Event()
        metrics = Phase3Metrics(
            utterance_ended_at=utterance_ended_at,
            response_started_at=time.perf_counter(),
        )
        partial_text: list[PartialText] = []
        audio_chunks: list[AudioChunk] = []
        final_text_parts: list[str] = []
        segments: asyncio.Queue[str | None] = asyncio.Queue(maxsize=self.segment_queue_size)
        self.segmenter.reset()

        tts_worker = asyncio.create_task(
            self._tts_worker(segments, cancellation, metrics, audio_chunks, audio_out)
        )
        try:
            async with _closing(self.vlm.stream_response(request, cancellation)) as stream:
                await self._consume_text(stream, cancellation, metrics, partial_text, final_text_parts, segments)
            if not cancellation.is_set():
                for segment in self.segmenter.flush():
                    metrics.text_segment_count += 1
                    await put_unless_cancelled(segments, segment, cancellation)
                await put_unless_cancelled(segments, None, cancellation)
            await self._join_worker(tts_worker, cancellation)
            if audio_out is not None and not cancellation.is_set():
                await put_unless_cancelled(audio_out, None, cancellation)
        except asyncio.CancelledError:
            # Task cancellation (e.g. by the barge-in controller): propagate it
            # to every stage, then re-raise so the caller sees the cancel.
            cancellation.set()
            metrics.cancelled = True
            await self._join_worker(tts_worker, cancellation)
            raise
        except Exception:
            metrics.provider_errors += 1
            cancellation.set()
            await self._join_worker(tts_worker, cancellation)
            raise
        finally:
            metrics.cancelled = metrics.cancelled or cancellation.is_set()
            metrics.response_completed_at = time.perf_counter()

        final_text = "".join(final_text_parts).strip()
        if not metrics.cancelled and final_text:
            self.memory.commit(request.transcript, final_text)
        return Phase3Result(tuple(partial_text), tuple(audio_chunks), final_text, metrics)

    async def _consume_text(
        self,
        stream: AsyncIterator[PartialText],
        cancel: asyncio.Event,
        metrics: Phase3Metrics,
        partial_text: list[PartialText],
        final_text_parts: list[str],
        segments: asyncio.Queue[str | None],
    ) -> None:
        async for partial in stream:
            if cancel.is_set():
                return
            partial_text.append(partial)
            final_text_parts.append(partial.text)
            if metrics.first_text_at is None and partial.text:
                metrics.first_text_at = time.perf_counter()
            for segment in self.segmenter.feed(partial.text, is_final=partial.is_final):
                metrics.text_segment_count += 1
                if not await put_unless_cancelled(segments, segment, cancel):
                    return

    @staticmethod
    async def _join_worker(worker: asyncio.Task[None], cancel: asyncio.Event) -> None:
        if cancel.is_set() and not worker.done():
            worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            if not cancel.is_set():
                raise

    async def _tts_worker(
        self,
        segments: asyncio.Queue[str | None],
        cancel: asyncio.Event,
        metrics: Phase3Metrics,
        audio_chunks: list[AudioChunk],
        audio_out: AudioOutput | None,
    ) -> None:
        """Synthesize segments in order and forward each chunk immediately."""
        sequence_id = 0
        while True:
            received, segment = await get_unless_cancelled(segments, cancel)
            if not received or segment is None:
                return
            async with _closing(self.tts.stream_audio(segment, sequence_id, cancel)) as stream:
                async for chunk in stream:
                    if cancel.is_set():
                        return
                    if audio_out is not None and not await put_unless_cancelled(audio_out, chunk, cancel):
                        return
                    if metrics.first_audio_at is None:
                        metrics.first_audio_at = time.perf_counter()
                    audio_chunks.append(chunk)
                    metrics.audio_chunk_count = len(audio_chunks)
            sequence_id += 1


@asynccontextmanager
async def _closing(stream: AsyncIterator[object]) -> AsyncIterator[AsyncIterator[object]]:
    """Always close adapter streams so their worker threads get the stop signal."""
    try:
        yield stream
    finally:
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()
