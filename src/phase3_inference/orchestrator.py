"""Concurrent multimodal reasoning and response orchestration.

Input: utterance, visual context, conversation memory, and cancellation token.
Output: ordered partial text, audio chunks, final response, and timing metrics.
"""

from __future__ import annotations

import asyncio
import time

from src.adapters.tts import TTSAdapter
from src.adapters.vlm import VLMAdapter
from src.common.contracts import (
    AudioChunk,
    MultimodalRequest,
    PartialText,
    Phase3Metrics,
    Phase3Result,
)
from src.phase3_inference.memory import ConversationMemory
from src.phase3_inference.response_segmenter import ResponseSegmenter


class Phase3Orchestrator:
    """Run VLM text streaming and TTS generation as overlapping tasks."""

    def __init__(
        self,
        vlm: VLMAdapter,
        tts: TTSAdapter,
        memory: ConversationMemory | None = None,
        segmenter: ResponseSegmenter | None = None,
    ) -> None:
        self.vlm = vlm
        self.tts = tts
        self.memory = memory or ConversationMemory()
        self.segmenter = segmenter or ResponseSegmenter()

    async def run(
        self,
        request: MultimodalRequest,
        cancel: asyncio.Event | None = None,
    ) -> Phase3Result:
        cancellation = cancel or asyncio.Event()
        metrics = Phase3Metrics(response_started_at=time.perf_counter())
        partial_text: list[PartialText] = []
        audio_chunks: list[AudioChunk] = []
        final_text_parts: list[str] = []
        tts_tasks: list[asyncio.Task[tuple[AudioChunk, ...]]] = []

        try:
            async for partial in self.vlm.stream_response(request, cancellation):
                if cancellation.is_set():
                    break
                partial_text.append(partial)
                final_text_parts.append(partial.text)
                if metrics.first_text_at is None:
                    metrics.first_text_at = time.perf_counter()
                for segment in self.segmenter.feed(partial.text, is_final=partial.is_final):
                    metrics.text_segment_count += 1
                    tts_tasks.append(
                        asyncio.create_task(
                            self._synthesize_segment(segment, metrics.text_segment_count - 1, cancellation, metrics)
                        )
                    )
            if not cancellation.is_set():
                for segment in self.segmenter.flush():
                    metrics.text_segment_count += 1
                    tts_tasks.append(
                        asyncio.create_task(
                            self._synthesize_segment(segment, metrics.text_segment_count - 1, cancellation, metrics)
                        )
                    )
            for task in tts_tasks:
                audio_chunks.extend(await task)
                metrics.audio_chunk_count = len(audio_chunks)
        except asyncio.CancelledError:
            cancellation.set()
            metrics.cancelled = True
        except Exception:
            metrics.provider_errors += 1
            raise
        finally:
            metrics.cancelled = metrics.cancelled or cancellation.is_set()
            metrics.response_completed_at = time.perf_counter()

        final_text = "".join(final_text_parts).strip()
        if not metrics.cancelled and final_text:
            self.memory.commit(request.transcript, final_text)
        return Phase3Result(tuple(partial_text), tuple(audio_chunks), final_text, metrics)

    async def _synthesize_segment(
        self,
        text: str,
        sequence_id: int,
        cancel: asyncio.Event,
        metrics: Phase3Metrics,
    ) -> tuple[AudioChunk, ...]:
        output: list[AudioChunk] = []
        async for chunk in self.tts.stream_audio(text, sequence_id, cancel):
            if cancel.is_set():
                break
            if metrics.first_audio_at is None:
                metrics.first_audio_at = time.perf_counter()
            output.append(chunk)
        return tuple(output)

