"""Phase 3 orchestrator streaming behaviour.

Input: fake VLM/TTS adapters with delays, an output queue, and cancellation.
Expected: audio reaches the output queue while the VLM is still generating
(not after the whole response), TTFAB is measured from the end of user speech
when that time is given, cancelled text never leaks into the next response,
and provider errors propagate.
"""

import asyncio
import time

import pytest

from src.adapters.fakes import FakeTTS, FakeVLM
from src.common.contracts import MultimodalRequest
from src.phase3_inference.orchestrator import Phase3Orchestrator


async def _drain(queue: asyncio.Queue, arrivals: list[float], texts: list[str]) -> None:
    while True:
        chunk = await queue.get()
        if chunk is None:
            return
        arrivals.append(time.perf_counter())
        texts.append(chunk.text)


def test_first_audio_is_delivered_before_the_response_finishes() -> None:
    """Input: 4 sentences, 100 ms per VLM chunk. Expected: first chunk arrives
    ~100 ms in, at least 250 ms before run() returns."""

    async def run():
        audio_out: asyncio.Queue = asyncio.Queue(maxsize=4)
        arrivals: list[float] = []
        texts: list[str] = []
        orchestrator = Phase3Orchestrator(
            FakeVLM(("One. ", "Two. ", "Three. ", "Four."), delay_s=0.1), FakeTTS(delay_s=0.005)
        )
        consumer = asyncio.create_task(_drain(audio_out, arrivals, texts))
        result = await orchestrator.run(MultimodalRequest("s", "q", None), audio_out=audio_out)
        await consumer
        return result, arrivals, texts

    result, arrivals, texts = asyncio.run(run())
    assert texts == ["One.", "Two.", "Three.", "Four."]
    assert result.metrics.response_completed_at - arrivals[0] > 0.25
    assert result.metrics.pipeline_ttfab_ms < 200


def test_ttfab_is_measured_from_end_of_user_speech() -> None:
    async def run():
        speech_ended = time.perf_counter() - 0.25  # user stopped 250 ms ago
        return await Phase3Orchestrator(FakeVLM(("Hi.",)), FakeTTS()).run(
            MultimodalRequest("s", "q", None), utterance_ended_at=speech_ended
        )

    metrics = asyncio.run(run()).metrics
    assert metrics.ttfab_ms >= 250
    assert metrics.pipeline_ttfab_ms < metrics.ttfab_ms


def test_cancelled_partial_text_does_not_leak_into_next_response() -> None:
    """Input: response 1 cancelled with an unfinished sentence in the segmenter.
    Expected: response 2 speaks only its own text."""

    async def run():
        orchestrator = Phase3Orchestrator(
            FakeVLM(("Unfinished clause without a stop", " still going"), delay_s=0.02), FakeTTS()
        )
        cancel = asyncio.Event()
        task = asyncio.create_task(orchestrator.run(MultimodalRequest("s", "q1", None), cancel))
        await asyncio.sleep(0.03)
        cancel.set()
        await task
        orchestrator.vlm = FakeVLM(("Fresh answer.",))
        return await orchestrator.run(MultimodalRequest("s", "q2", None))

    second = asyncio.run(run())
    assert [chunk.text for chunk in second.audio_chunks] == ["Fresh answer."]


def test_task_cancellation_propagates_and_skips_memory() -> None:
    async def run():
        orchestrator = Phase3Orchestrator(FakeVLM(("a. ", "b. ", "c."), delay_s=0.05), FakeTTS())
        task = asyncio.create_task(orchestrator.run(MultimodalRequest("s", "q", None)))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return orchestrator.memory.context()

    assert asyncio.run(run()) == ()


def test_vlm_error_propagates() -> None:
    class BrokenVLM:
        async def stream_response(self, request, cancel):
            yield __import__("src.common.contracts", fromlist=["PartialText"]).PartialText(0, "Hi. ", False)
            raise RuntimeError("provider down")

    async def run():
        await Phase3Orchestrator(BrokenVLM(), FakeTTS()).run(MultimodalRequest("s", "q", None))

    with pytest.raises(RuntimeError, match="provider down"):
        asyncio.run(run())
