"""Phase 4 integration tests.

Input: a running cancellable generation task and active fake playback.
Expected: the shared cancellation signal is set, the task stops, playback is
stopped/flushed, and exactly one acknowledgement is emitted.
"""

import asyncio

from src.adapters.phase4_fakes import FakePlayback
from src.common.contracts import SessionState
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
