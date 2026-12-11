"""End-to-end local pipeline test using fake adapters.

Input: a recorded/synthetic audio-video scenario.
Output: ordered events, streamed audio, and phase metrics without external services.
"""

import asyncio

from src.adapters.fakes import FakeTTS, FakeVLM
from src.common.contracts import MultimodalRequest
from src.phase3_inference.memory import ConversationMemory
from src.phase3_inference.orchestrator import Phase3Orchestrator


def test_phase3_streams_audio_before_vlm_completion() -> None:
    """Input: two delayed VLM chunks; expected: audio and ordered final output."""
    async def run() -> tuple[object, ConversationMemory]:
        memory = ConversationMemory(max_turns=2)
        orchestrator = Phase3Orchestrator(
            FakeVLM(("First sentence. ", "Second sentence."), delay_s=0.01),
            FakeTTS(delay_s=0.001),
            memory,
        )
        return await orchestrator.run(MultimodalRequest("s1", "What is visible?", None)), memory

    result, memory = asyncio.run(run())

    assert result.final_text == "First sentence. Second sentence."
    assert [chunk.sequence_id for chunk in result.audio_chunks] == [0, 1]
    assert result.metrics.first_text_at is not None
    assert result.metrics.first_audio_at is not None
    assert result.metrics.ttfab_ms is not None
    assert memory.context() == (("What is visible?", "First sentence. Second sentence."),)


def test_phase3_cancellation_does_not_commit_memory() -> None:
    """Input: cancellation during VLM; expected: no committed assistant turn."""
    async def run() -> tuple[object, ConversationMemory]:
        memory = ConversationMemory()
        cancel = asyncio.Event()
        orchestrator = Phase3Orchestrator(
            FakeVLM(("one. ", "two. "), delay_s=0.02),
            FakeTTS(),
            memory,
        )
        task = asyncio.create_task(
            orchestrator.run(MultimodalRequest("s1", "question", None), cancel)
        )
        await asyncio.sleep(0.005)
        cancel.set()
        return await task, memory

    result, memory = asyncio.run(run())

    assert result.metrics.cancelled
    assert memory.context() == ()

