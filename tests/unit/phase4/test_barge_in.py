"""Phase 4 controller tests.

Input: speech-start events while a fake response is active.
Expected: generation is cancelled, playback stops and flushes, acknowledgement
is emitted once, and repeated cancellation is idempotent.
"""

import asyncio

from src.adapters.phase4_fakes import FakePlayback
from src.common.contracts import (
    BargeInDetected,
    CancellationAcknowledged,
    GenerationCancelled,
    PlaybackStopped,
    SessionState,
)
from src.phase4_barge_in.controller import BargeInController


def test_barge_in_cancels_generation_and_playback() -> None:
    async def run() -> tuple[BargeInController, object]:
        playback = FakePlayback()
        controller = BargeInController("s1", playback, state=SessionState.SPEAKING)
        acknowledgement = await controller.handle_speech_started(7)
        return controller, acknowledgement

    controller, acknowledgement = asyncio.run(run())
    assert controller.cancellation.is_set()
    assert controller.state == SessionState.COLLECTING_NEW_UTTERANCE
    assert controller.playback.stop_count == 1
    assert controller.playback.flush_count == 1
    assert isinstance(acknowledgement, CancellationAcknowledged)
    assert [type(event) for event in controller.events] == [
        BargeInDetected,
        GenerationCancelled,
        PlaybackStopped,
        CancellationAcknowledged,
    ]


def test_repeated_barge_in_is_idempotent() -> None:
    async def run() -> tuple[BargeInController, object, object]:
        playback = FakePlayback()
        controller = BargeInController("s1", playback, state=SessionState.GENERATING)
        first = await controller.handle_speech_started(1)
        second = await controller.handle_speech_started(2)
        return controller, first, second

    controller, first, second = asyncio.run(run())
    assert first is second
    assert controller.playback.stop_count == 1
    assert controller.playback.flush_count == 1
    assert len(controller.events) == 4
