"""Shared event contracts for the realtime multimodal pipeline.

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
class VisualFrame:
    """A normalized video frame passed to Phase 2 selection."""

    session_id: str
    sequence_id: int
    capture_timestamp: float
    receive_timestamp: float
    width: int
    height: int
    payload: bytes
    codec: str = "jpeg"


@dataclass(frozen=True, slots=True)
class FrameScore:
    """Deterministic selection score and reasons for one visual frame."""

    sequence_id: int
    score: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ScoredVisualFrame:
    """A visual frame paired with its deterministic selection score."""

    frame: VisualFrame
    score: FrameScore


@dataclass(frozen=True, slots=True)
class VisualContext:
    """Selected visual frames and accounting exposed to later phases."""

    frames: tuple[VisualFrame, ...]
    scores: tuple[FrameScore, ...]
    estimated_token_cost: int
    dropped_frame_count: int
    duplicate_frame_count: int
    selection_reasons: dict[int, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MultimodalRequest:
    """Bounded request sent from Phase 3 to a VLM adapter."""

    session_id: str
    transcript: str
    visual_context: VisualContext | None
    conversation_context: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class PartialText:
    """Incremental text emitted by a VLM adapter."""

    sequence_id: int
    text: str
    is_final: bool = False


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """Ordered audio bytes emitted by a TTS adapter."""

    sequence_id: int
    text: str
    payload: bytes
    sample_rate: int = 16_000
    channels: int = 1


@dataclass(slots=True)
class Phase3Metrics:
    """Timing and ordering observations for one response pipeline run.

    All timestamps use ``time.perf_counter``. ``first_audio_at`` is when the
    first audio chunk was handed to the output (playback/transport queue),
    not merely produced by TTS.
    """

    utterance_ended_at: float | None = None
    response_started_at: float | None = None
    first_text_at: float | None = None
    first_audio_at: float | None = None
    response_completed_at: float | None = None
    text_segment_count: int = 0
    audio_chunk_count: int = 0
    provider_errors: int = 0
    cancelled: bool = False

    @property
    def pipeline_ttfab_ms(self) -> float | None:
        """First audio out, measured from the start of Phase 3 only."""
        if self.response_started_at is None or self.first_audio_at is None:
            return None
        return (self.first_audio_at - self.response_started_at) * 1000

    @property
    def ttfab_ms(self) -> float | None:
        """TTFAB as the problem statement defines it: from end of user speech.

        Falls back to ``pipeline_ttfab_ms`` when the caller did not supply the
        utterance end time (for example in isolated Phase 3 tests).
        """
        if self.first_audio_at is None:
            return None
        reference = self.utterance_ended_at
        if reference is None:
            return self.pipeline_ttfab_ms
        return (self.first_audio_at - reference) * 1000

    @property
    def total_response_ms(self) -> float | None:
        if self.response_started_at is None or self.response_completed_at is None:
            return None
        return (self.response_completed_at - self.response_started_at) * 1000


@dataclass(frozen=True, slots=True)
class Phase3Result:
    """Completed or cancelled output from the Phase 3 orchestrator."""

    partial_text: tuple[PartialText, ...]
    audio_chunks: tuple[AudioChunk, ...]
    final_text: str
    metrics: Phase3Metrics


@dataclass(slots=True)
class Phase2Metrics:
    """Runtime counters produced by the visual buffer and selector.

    ``received_frames``, ``dropped_frames``, ``corrupt_frames``,
    ``stale_frames`` and ``buffer_peak_size`` are cumulative ingest counters.
    ``selected_frames``, ``duplicate_frames``, ``estimated_token_cost`` and
    ``selection_latency_ms`` describe the most recent ``build_context`` call:
    the buffer is re-scored on every call, so accumulating them double-counts.
    """

    received_frames: int = 0
    selected_frames: int = 0
    dropped_frames: int = 0
    duplicate_frames: int = 0
    corrupt_frames: int = 0
    stale_frames: int = 0
    buffer_peak_size: int = 0
    estimated_token_cost: int = 0
    selection_latency_ms: float = 0.0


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
    # When the user actually stopped speaking. ``end_timestamp`` is later: it
    # includes the VAD end-of-speech silence wait. TTFAB is measured from here.
    last_speech_timestamp: float | None = None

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


class SessionState(StrEnum):
    IDLE = "idle"
    GENERATING = "generating"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    COLLECTING_NEW_UTTERANCE = "collecting_new_utterance"


@dataclass(frozen=True, slots=True)
class BargeInDetected:
    session_id: str
    timestamp: float
    utterance_sequence_id: int


@dataclass(frozen=True, slots=True)
class GenerationCancelled:
    session_id: str
    timestamp: float


@dataclass(frozen=True, slots=True)
class PlaybackStopped:
    session_id: str
    timestamp: float


@dataclass(frozen=True, slots=True)
class CancellationAcknowledged:
    session_id: str
    detected_at: float
    acknowledged_at: float

    @property
    def acknowledgement_ms(self) -> float:
        return (self.acknowledged_at - self.detected_at) * 1000


Event: TypeAlias = (
    AudioFrame | VideoFrame | SpeechStarted | SpeechEnded | Utterance | TransportError
)

