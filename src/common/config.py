"""Validated runtime settings shared by the pipeline phases."""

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
    vad_backend: str = "energy"
    silero_threshold: float = 0.5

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
        if self.vad_backend not in {"energy", "silero"}:
            raise ValueError("vad_backend must be 'energy' or 'silero'")
        if not 0.0 <= self.silero_threshold <= 1.0:
            raise ValueError("silero_threshold must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class Phase2Config:
    """Deterministic visual buffering and selection settings."""

    buffer_max_frames: int = 64
    buffer_window_seconds: float = 10.0
    normalized_width: int = 320
    normalized_height: int = 240
    duplicate_hash_threshold: int = 6
    scene_change_threshold: float = 0.20
    minimum_spacing_ms: int = 250
    token_budget: int = 1_024
    tokens_per_frame: int = 256
    visual_backend: str = "rules"
    embedding_model_name: str = "facebook/dinov2-small"
    embedding_similarity_threshold: float = 0.98

    def __post_init__(self) -> None:
        if self.buffer_max_frames <= 0 or self.buffer_window_seconds <= 0:
            raise ValueError("visual buffer limits must be positive")
        if self.normalized_width <= 0 or self.normalized_height <= 0:
            raise ValueError("normalized dimensions must be positive")
        if self.duplicate_hash_threshold < 0:
            raise ValueError("duplicate hash threshold must be non-negative")
        if not 0.0 <= self.scene_change_threshold <= 1.0:
            raise ValueError("scene change threshold must be between 0 and 1")
        if self.minimum_spacing_ms < 0 or self.token_budget <= 0:
            raise ValueError("spacing and token budget values are invalid")
        if self.tokens_per_frame <= 0:
            raise ValueError("tokens_per_frame must be positive")
        if self.visual_backend not in {"rules", "dinov2"}:
            raise ValueError("visual_backend must be 'rules' or 'dinov2'")
        if not self.embedding_model_name:
            raise ValueError("embedding_model_name is required")
        if not 0.0 <= self.embedding_similarity_threshold <= 1.0:
            raise ValueError("embedding similarity threshold must be between 0 and 1")

