"""Common streaming interface for Phase 1 VAD backends."""

from __future__ import annotations

from typing import Protocol

from src.common.contracts import AudioFrame, Event


class VADBackend(Protocol):
    """Interface implemented by energy and pretrained VAD backends."""

    def feed(self, frame: AudioFrame) -> list[Event]:
        """Consume one validated audio frame and emit zero or more events."""

    def finalize(self) -> list[Event]:
        """Flush any active utterance and emit final events."""
