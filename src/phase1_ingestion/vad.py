"""Energy-based VAD and utterance segmentation.

The detector is intentionally dependency-free for the first milestone. It can
later be replaced by Silero/WebRTC VAD behind the same ``feed`` interface.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from src.common.config import Phase1Config
from src.common.contracts import (
    AudioFrame,
    Event,
    Phase1Metrics,
    SpeechEnded,
    SpeechStarted,
    Utterance,
)


@dataclass(frozen=True, slots=True)
class VADDecision:
    is_speech: bool
    energy: float


class EnergyVAD:
    """Streaming VAD with start confirmation and end-of-speech hangover."""

    def __init__(
        self,
        config: Phase1Config,
        *,
        speech_threshold: float = 0.02,
        metrics: Phase1Metrics | None = None,
    ) -> None:
        if not 0 <= speech_threshold <= 1:
            raise ValueError("speech_threshold must be between 0 and 1")
        self.config = config
        self.speech_threshold = speech_threshold
        self.metrics = metrics or Phase1Metrics()
        self._pending: list[AudioFrame] = []
        self._utterance_frames: list[AudioFrame] = []
        self._silence_ms = 0.0
        self._active = False
        self._utterance_number = 0
        self._last_speech_end: float | None = None

    def decide(self, frame: AudioFrame) -> VADDecision:
        if frame.sample_width != 2:
            raise ValueError("EnergyVAD supports 16-bit PCM only")
        sample_count = len(frame.payload) // 2
        if sample_count == 0:
            return VADDecision(False, 0.0)
        samples = struct.unpack(f"<{sample_count}h", frame.payload)
        rms = math.sqrt(sum(sample * sample for sample in samples) / sample_count)
        energy = rms / 32768.0
        return VADDecision(energy >= self.speech_threshold, energy)

    def feed(self, frame: AudioFrame) -> list[Event]:
        decision = self.decide(frame)
        events: list[Event] = []
        frame_ms = frame.duration_ms
        if decision.is_speech:
            self._last_speech_end = frame.capture_timestamp + frame_ms / 1000
        if not self._active:
            if decision.is_speech:
                self._pending.append(frame)
                if len(self._pending) >= self.config.speech_start_frames:
                    self._active = True
                    self._utterance_frames = self._pending.copy()
                    self._pending.clear()
                    self._silence_ms = 0.0
                    self.metrics.speech_started += 1
                    first = self._utterance_frames[0]
                    events.append(SpeechStarted(frame.session_id, first.capture_timestamp, first.sequence_id))
            else:
                self._pending.clear()
            return events

        self._utterance_frames.append(frame)
        if decision.is_speech:
            self._silence_ms = 0.0
            return events

        self._silence_ms += frame_ms
        if self._silence_ms < self.config.speech_end_silence_ms:
            return events
        events.extend(self._finish(frame))
        return events

    def finalize(self) -> list[Event]:
        if not self._active or not self._utterance_frames:
            self._pending.clear()
            return []
        return self._finish(self._utterance_frames[-1])

    def _finish(self, last_frame: AudioFrame) -> list[Event]:
        frames = tuple(self._utterance_frames)
        start = frames[0].capture_timestamp
        end = last_frame.capture_timestamp + last_frame.duration_ms / 1000
        self._utterance_number += 1
        utterance = Utterance(
            session_id=last_frame.session_id,
            utterance_id=f"{last_frame.session_id}-{self._utterance_number}",
            start_timestamp=start,
            end_timestamp=end,
            audio_frames=frames,
            last_speech_timestamp=self._last_speech_end,
        )
        events: list[Event] = [
            SpeechEnded(last_frame.session_id, end, last_frame.sequence_id),
            utterance,
        ]
        self.metrics.speech_ended += 1
        self.metrics.utterances += 1
        self._pending.clear()
        self._utterance_frames.clear()
        self._silence_ms = 0.0
        self._active = False
        return events

