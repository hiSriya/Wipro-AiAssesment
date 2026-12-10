"""Validated Phase 1 runtime settings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Phase1Config:
    audio_sample_rate: int = 16_000
    audio_channels: int = 1
    audio_sample_width: int = 2
    audio_frame_ms: int = 20
    audio_queue_size: int = 64
    video_queue_size: int = 16
    speech_start_frames: int = 2
    speech_end_silence_ms: int = 500
    minimum_utterance_ms: int = 200
    maximum_utterance_ms: int = 30_000
    maximum_audio_payload_bytes: int = 8_192
    maximum_video_payload_bytes: int = 2_000_000

    def __post_init__(self) -> None:
        if self.audio_sample_rate <= 0 or self.audio_channels <= 0:
            raise ValueError("audio format must have positive rate and channels")
        if self.audio_frame_ms not in {10, 20, 30}:
            raise ValueError("audio_frame_ms must be 10, 20, or 30")
        if self.audio_queue_size <= 0 or self.video_queue_size <= 0:
            raise ValueError("queue sizes must be positive")
        if not 0 < self.minimum_utterance_ms <= self.maximum_utterance_ms:
            raise ValueError("utterance duration limits are invalid")
        if self.speech_start_frames <= 0 or self.speech_end_silence_ms <= 0:
            raise ValueError("VAD hangover settings must be positive")

