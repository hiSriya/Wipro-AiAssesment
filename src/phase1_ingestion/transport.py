"""Transport payload validation and sequence tracking.

The network adapter can call these methods before placing events on queues.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.common.config import Phase1Config
from src.common.contracts import AudioFrame, Phase1Metrics, VideoFrame


class FrameValidationError(ValueError):
    """Raised when a media frame violates the Phase 1 contract."""


@dataclass(slots=True)
class _SequenceState:
    audio: int | None = None
    video: int | None = None


class TransportValidator:
    """Validate media metadata and account for sequence anomalies."""

    def __init__(self, config: Phase1Config, metrics: Phase1Metrics | None = None) -> None:
        self.config = config
        self.metrics = metrics or Phase1Metrics()
        self._last = _SequenceState()

    def validate_audio(
        self,
        *,
        session_id: str,
        sequence_id: int,
        capture_timestamp: float,
        receive_timestamp: float,
        sample_rate: int,
        channels: int,
        sample_width: int,
        payload: bytes,
    ) -> AudioFrame:
        expected_size = (
            self.config.audio_sample_rate
            * self.config.audio_frame_ms
            // 1000
            * self.config.audio_channels
            * self.config.audio_sample_width
        )
        if not session_id:
            raise FrameValidationError("session_id is required")
        if sequence_id < 0:
            raise FrameValidationError("sequence_id must be non-negative")
        if sample_rate != self.config.audio_sample_rate:
            raise FrameValidationError("unsupported sample rate")
        if channels != self.config.audio_channels or sample_width != self.config.audio_sample_width:
            raise FrameValidationError("unsupported audio format")
        if len(payload) != expected_size:
            raise FrameValidationError(f"audio frame must contain {expected_size} bytes")
        if len(payload) > self.config.maximum_audio_payload_bytes:
            raise FrameValidationError("audio payload exceeds configured limit")
        self._record_sequence("audio", sequence_id)
        self.metrics.received_audio_frames += 1
        return AudioFrame(
            session_id=session_id,
            sequence_id=sequence_id,
            capture_timestamp=capture_timestamp,
            receive_timestamp=receive_timestamp,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
            payload=payload,
        )

    def validate_video(
        self,
        *,
        session_id: str,
        sequence_id: int,
        capture_timestamp: float,
        receive_timestamp: float,
        width: int,
        height: int,
        payload: bytes,
        codec: str = "jpeg",
    ) -> VideoFrame:
        if not session_id:
            raise FrameValidationError("session_id is required")
        if sequence_id < 0:
            raise FrameValidationError("sequence_id must be non-negative")
        if width <= 0 or height <= 0:
            raise FrameValidationError("video dimensions must be positive")
        if not payload:
            raise FrameValidationError("video payload cannot be empty")
        if len(payload) > self.config.maximum_video_payload_bytes:
            raise FrameValidationError("video payload exceeds configured limit")
        self._record_sequence("video", sequence_id)
        self.metrics.received_video_frames += 1
        return VideoFrame(
            session_id=session_id,
            sequence_id=sequence_id,
            capture_timestamp=capture_timestamp,
            receive_timestamp=receive_timestamp,
            width=width,
            height=height,
            payload=payload,
            codec=codec,
        )

    def _record_sequence(self, kind: str, sequence_id: int) -> None:
        previous = getattr(self._last, kind)
        if previous is not None:
            if sequence_id == previous:
                self.metrics.duplicate_frames += 1
            elif sequence_id < previous:
                self.metrics.out_of_order_frames += 1
            elif sequence_id > previous + 1:
                dropped = sequence_id - previous - 1
                if kind == "audio":
                    self.metrics.dropped_audio_frames += dropped
                else:
                    self.metrics.dropped_video_frames += dropped
        if previous is None or sequence_id > previous:
            setattr(self._last, kind, sequence_id)

