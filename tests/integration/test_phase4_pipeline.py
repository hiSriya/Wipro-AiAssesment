"""Phase 4 integration tests.

Input: a running cancellable generation task and active fake playback; and a
real streaming Phase 3 response whose VLM generates in a worker thread.
Expected: the shared cancellation signal is set, tasks stop, playback is
stopped/flushed, exactly one acknowledgement is emitted, the generation thread
itself stops (compute is cancelled, not only bookkeeping), and no response
audio is played after the acknowledgement.
"""

import asyncio
import time

from src.adapters.fakes import FakeTTS, ThreadedFakeVLM
from src.adapters.phase4_fakes import FakePlayback
from src.adapters.playback import play_stream
from src.common.contracts import MultimodalRequest, SessionState
from src.phase3_inference.orchestrator import Phase3Orchestrator
from src.phase4_barge_in.controller import BargeInController


def test_barge_in_stops_running_generation_and_playback() -> None:
    async def run() -> tuple[BargeInController, bool]:
        async def generation() -> None:
            await asyncio.sleep(10)

        playback = FakePlayback()
        controller = BargeInController("s1", playback, state=SessionState.GENERATING)
        task = asyncio.create_task(generation())
        controller.register_task(task)
        await asyncio.sleep(0)
        acknowledgement = await controller.handle_speech_started(3)
        cancelled = False
        try:
            await task
        except asyncio.CancelledError:
            cancelled = True
        return controller, cancelled and acknowledgement.acknowledgement_ms < 150

    controller, acknowledged = asyncio.run(run())
    assert acknowledged
    assert controller.cancellation.is_set()
    assert controller.playback.stop_count == 1
    assert controller.playback.flush_count == 1


def test_barge_in_during_streaming_response_stops_compute_and_audio() -> None:
    """Input: 40-token threaded VLM (20 ms/token), interrupted after first audio.
    Expected: ack < 150 ms, worker thread exits within ~one step of the ack,
    generation did not complete, zero chunks played after the ack."""
    tokens = tuple(f"Word {i}. " for i in range(40))

    async def run() -> dict[str, object]:
        vlm = ThreadedFakeVLM(tokens, step_s=0.02)
        playback = FakePlayback()
        controller = BargeInController("s1", playback)
        cancel = controller.start_response()
        audio_out: asyncio.Queue = asyncio.Queue(maxsize=8)
        orchestrator = Phase3Orchestrator(vlm, FakeTTS())
        generation = asyncio.create_task(
            orchestrator.run(MultimodalRequest("s1", "q", None), cancel, audio_out=audio_out)
        )
        player = asyncio.create_task(play_stream(audio_out, playback, cancel))
        controller.register_task(generation)
        controller.register_task(player)
        while not playback.played:
            await asyncio.sleep(0.005)
        acknowledgement = await controller.handle_speech_started(1)
        await asyncio.sleep(0.15)  # give any leaked audio a chance to appear
        return {
            "ack": acknowledgement,
            "vlm": vlm,
            "late": [t for t in playback.played_at if t > acknowledgement.acknowledged_at],
            "generation_done": generation.done(),
        }

    result = asyncio.run(run())
    ack = result["ack"]
    vlm = result["vlm"]
    assert ack.acknowledgement_ms < 150
    assert vlm.stopped_at is not None, "generation thread kept running after barge-in"
    assert vlm.stopped_at - ack.acknowledged_at < 0.05
    assert not vlm.completed
    assert result["late"] == []
    assert result["generation_done"]
