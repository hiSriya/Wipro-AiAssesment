"""Validated runtime settings shared by the pipeline phases."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Phase1Config:
    audio_sample_rate: int = 16_000
    audio_channels: int = 1
    audio_sample_width: int = 2
    audio_frame_ms: int = 20
    audio_queue_size: int = 64
    video_queue_size: int = 16
    speech_start_frames: int = 2
    # End-of-speech silence the VAD waits for. Every millisecond here is spent
    # inside the 500 ms TTFAB budget, so keep it as small as false endpoints allow.
    speech_end_silence_ms: int = 250
    minimum_utterance_ms: int = 200
    maximum_utterance_ms: int = 30_000
    maximum_audio_payload_bytes: int = 8_192
    maximum_video_payload_bytes: int = 2_000_000
    # Energy is the dependency-free default for unit tests. Live use should
    # select "silero" (configs/default.yaml does): it is far more precise on
    # AVA-Speech (see reports/phase1_vad_comparison.txt).
    vad_backend: str = "energy"
    silero_threshold: float = 0.5
    # Silero only: a sound must contain this much voiced audio before it counts
    # as speech. Filters clicks, breath and wind bursts on the microphone. 0
    # keeps the raw VADIterator behaviour (fires on a single 32 ms chunk).
    min_speech_ms: int = 0
    energy_threshold: float = 0.02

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
        if not 0.0 <= self.energy_threshold <= 1.0:
            raise ValueError("energy_threshold must be between 0 and 1")
        if self.min_speech_ms < 0:
            raise ValueError("min_speech_ms must not be negative")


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



@dataclass(frozen=True, slots=True)
class LatencyTargets:
    ttfab_ms: float = 500.0
    barge_in_ms: float = 150.0


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    phase1: Phase1Config
    phase2: Phase2Config
    targets: LatencyTargets


_SECTIONS: dict[str, type] = {
    "phase1": Phase1Config,
    "phase2": Phase2Config,
    "targets": LatencyTargets,
}


def load_config(path: Path | str | None = None) -> RuntimeConfig:
    """Load ``configs/default.yaml``-style settings into the typed dataclasses.

    Unknown sections or keys raise ``ValueError`` so the YAML can never drift
    silently away from the code again. ``None`` returns code defaults.
    """
    if path is None:
        return RuntimeConfig(Phase1Config(), Phase2Config(), LatencyTargets())
    import yaml

    raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    unknown_sections = set(raw) - set(_SECTIONS)
    if unknown_sections:
        raise ValueError(f"{path}: unknown sections {sorted(unknown_sections)}")
    built: dict[str, object] = {}
    for section, cls in _SECTIONS.items():
        values = raw.get(section) or {}
        if not isinstance(values, dict):
            raise ValueError(f"{path}: section '{section}' must be a mapping")
        allowed = {item.name for item in fields(cls)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"{path}: unknown keys in '{section}': {sorted(unknown)}")
        built[section] = cls(**values)
    return RuntimeConfig(**built)  # type: ignore[arg-type]
