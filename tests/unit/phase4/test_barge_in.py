"""Phase 4 controller tests.

Input: speech-start events while a fake response is active.
Expected: generation is cancelled, playback stops and flushes, acknowledgement
is emitted once, repeated or concurrent cancellation is idempotent, and the
controller can be reused for the next response.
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
    # Audible output is stopped before waiting for generation tasks to exit.
    assert [type(event) for event in controller.events] == [
        BargeInDetected,
        PlaybackStopped,
        GenerationCancelled,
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


def test_concurrent_speech_starts_share_one_acknowledgement() -> None:
    """Input: two overlapping speech-start events while playback.stop() is slow.
    Expected: both calls return the same acknowledgement, no StopIteration crash."""

    class SlowStopPlayback(FakePlayback):
        async def stop(self) -> None:
            await asyncio.sleep(0.02)
            await super().stop()

    async def run() -> tuple[BargeInController, list[object]]:
        controller = BargeInController("s1", SlowStopPlayback(), state=SessionState.SPEAKING)
        results = await asyncio.gather(
            controller.handle_speech_started(1),
            controller.handle_speech_started(2),
            return_exceptions=True,
        )
        return controller, results

    controller, results = asyncio.run(run())
    assert all(isinstance(result, CancellationAcknowledged) for result in results)
    assert results[0] is results[1]
    assert controller.playback.stop_count == 1


def test_controller_interrupts_every_response_not_just_the_first() -> None:
    """Input: barge-in on response 1, then a new response 2 that is also interrupted.
    Expected: playback is stopped twice and response 2 gets its own acknowledgement."""

    async def run() -> tuple[FakePlayback, object, object, asyncio.Event, asyncio.Event]:
        playback = FakePlayback()
        controller = BargeInController("s1", playback)
        first_cancel = controller.start_response()
        first = await controller.handle_speech_started(1)
        controller.finish_response()
        second_cancel = controller.start_response()
        assert not second_cancel.is_set()
        second = await controller.handle_speech_started(2)
        return playback, first, second, first_cancel, second_cancel

    playback, first, second, first_cancel, second_cancel = asyncio.run(run())
    assert playback.stop_count == 2
    assert first is not second
    assert first_cancel.is_set() and second_cancel.is_set()


def test_speech_without_an_active_response_is_not_a_barge_in() -> None:
    """Input: speech start while idle. Expected: None, playback untouched."""

    async def run() -> tuple[BargeInController, object]:
        controller = BargeInController("s1", FakePlayback())
        return controller, await controller.handle_speech_started(1)

    controller, result = asyncio.run(run())
    assert result is None
    assert controller.playback.stop_count == 0
    assert controller.events == []
