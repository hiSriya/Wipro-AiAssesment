"""Shared event contracts for Phase 1.

Input: raw transport metadata and media payloads.
Output: immutable, timestamped events shared by every pipeline phase.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypeAlias


class MediaKind(StrEnum):
    AUDIO = "audio"
    VIDEO = "video"


@dataclass(frozen=True, slots=True)
class AudioFrame:
    session_id: str
    sequence_id: int
    capture_timestamp: float
    receive_timestamp: float
    sample_rate: int
    channels: int
    sample_width: int
    payload: bytes

    @property
    def duration_ms(self) -> float:
        samples = len(self.payload) / (self.sample_width * self.channels)
        return samples / self.sample_rate * 1000


@dataclass(frozen=True, slots=True)
class VideoFrame:
    session_id: str
    sequence_id: int
    capture_timestamp: float
    receive_timestamp: float
    width: int
    height: int
    payload: bytes
    codec: str = "jpeg"


@dataclass(frozen=True, slots=True)
class SpeechStarted:
    session_id: str
    timestamp: float
    sequence_id: int


@dataclass(frozen=True, slots=True)
class SpeechEnded:
    session_id: str
    timestamp: float
    sequence_id: int


@dataclass(frozen=True, slots=True)
class Utterance:
    session_id: str
    utterance_id: str
    start_timestamp: float
    end_timestamp: float
    audio_frames: tuple[AudioFrame, ...]
    transcript: str | None = None
    vad_confidence: float | None = None

    @property
    def duration_ms(self) -> float:
        return (self.end_timestamp - self.start_timestamp) * 1000


@dataclass(frozen=True, slots=True)
class TransportError:
    session_id: str
    code: str
    message: str
    sequence_id: int | None = None


@dataclass(slots=True)
class Phase1Metrics:
    received_audio_frames: int = 0
    received_video_frames: int = 0
    dropped_audio_frames: int = 0
    dropped_video_frames: int = 0
    duplicate_frames: int = 0
    out_of_order_frames: int = 0
    queue_overflows: int = 0
    transport_errors: int = 0
    speech_started: int = 0
    speech_ended: int = 0
    utterances: int = 0
    extra: dict[str, float] = field(default_factory=dict)


Event: TypeAlias = (
    AudioFrame | VideoFrame | SpeechStarted | SpeechEnded | Utterance | TransportError
)

