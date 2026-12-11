"""Tests Silero adapter event conversion without requiring model inference.

Input: validated 20 ms PCM AudioFrame values and a deterministic fake iterator.
Expected output: fake start/end probabilities become the same Phase 1 speech
events as EnergyVAD, with inference counters recorded.
"""

import struct

from src.common.config import Phase1Config
from src.common.contracts import AudioFrame, Phase1Metrics, SpeechEnded, SpeechStarted, Utterance
from src.phase1_ingestion.silero_vad import SileroVAD


class FakeIterator:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, audio: object, *, return_seconds: bool) -> dict[str, float] | None:
        del audio, return_seconds
        self.calls += 1
        if self.calls == 1:
            return {"start": 0.0}
        if self.calls == 2:
            return {"end": 0.04}
        return None


def _frame(sequence_id: int) -> AudioFrame:
    payload = struct.pack("<320h", *([1000] * 320))
    return AudioFrame(
        session_id="test",
        sequence_id=sequence_id,
        capture_timestamp=sequence_id * 0.02,
        receive_timestamp=sequence_id * 0.02,
        sample_rate=16_000,
        channels=1,
        sample_width=2,
        payload=payload,
    )


def test_silero_adapter_converts_iterator_events() -> None:
    metrics = Phase1Metrics()
    backend = SileroVAD(
        Phase1Config(),
        metrics=metrics,
        iterator=FakeIterator(),
    )

    output = backend.feed(_frame(0)) + backend.feed(_frame(1))
    output += backend.feed(_frame(2)) + backend.feed(_frame(3))

    assert isinstance(output[0], SpeechStarted)
    assert isinstance(output[1], SpeechEnded)
    assert isinstance(output[2], Utterance)
    assert metrics.speech_started == 1
    assert metrics.speech_ended == 1
    assert metrics.utterances == 1
    assert metrics.extra["silero_inference_count"] == 2


class ScriptedIterator:
    """Replays (result, speech probability) pairs, one per 32 ms chunk."""

    def __init__(self, script: list[tuple[dict[str, float] | None, float]]) -> None:
        self.script = list(script)
        self.last_probability: float | None = None

    def __call__(self, audio: object, *, return_seconds: bool) -> dict[str, float] | None:
        del audio, return_seconds
        result, self.last_probability = self.script.pop(0) if self.script else (None, 0.0)
        return result


def _feed(backend: SileroVAD, count: int) -> list[object]:
    events: list[object] = []
    for sequence_id in range(count):
        events += backend.feed(_frame(sequence_id))
    return events


def test_short_noise_burst_is_rejected_without_events() -> None:
    # One 32 ms chunk of "speech" (a click or chirp), then silence until the end.
    script = [({"start": 0.0}, 0.9)] + [(None, 0.1)] * 8 + [({"end": 0.05}, 0.1)]
    metrics = Phase1Metrics()
    backend = SileroVAD(
        Phase1Config(min_speech_ms=200), metrics=metrics, iterator=ScriptedIterator(script)
    )

    assert _feed(backend, 20) == []
    assert metrics.speech_started == 0
    assert metrics.extra["silero_rejected_blips"] == 1


def test_sustained_speech_is_confirmed_after_min_speech_ms() -> None:
    script = [({"start": 0.0}, 0.9)] + [(None, 0.9)] * 9 + [({"end": 0.35}, 0.1)]
    backend = SileroVAD(Phase1Config(min_speech_ms=200), iterator=ScriptedIterator(script))

    events = _feed(backend, 24)

    started = [event for event in events if isinstance(event, SpeechStarted)]
    assert len(started) == 1
    assert started[0].sequence_id == 0  # the utterance still begins at the speech onset
    utterance = next(event for event in events if isinstance(event, Utterance))
    assert utterance.audio_frames[0].sequence_id == 0
