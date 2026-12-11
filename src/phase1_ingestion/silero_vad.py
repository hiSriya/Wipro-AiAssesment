"""Silero VAD adapter preserving the Phase 1 streaming event contract."""

from __future__ import annotations

import struct
import time
from typing import Any, Callable

from src.common.config import Phase1Config
from src.common.contracts import (
    AudioFrame,
    Event,
    Phase1Metrics,
    SpeechEnded,
    SpeechStarted,
    Utterance,
)


class SileroVAD:
    """Streaming Silero adapter with Phase 1-compatible events."""

    def __init__(
        self,
        config: Phase1Config,
        *,
        metrics: Phase1Metrics | None = None,
        iterator: Any | None = None,
        iterator_factory: Callable[[Any, Phase1Config], Any] | None = None,
    ) -> None:
        if config.audio_sample_rate != 16_000 or config.audio_channels != 1:
            raise ValueError("SileroVAD requires 16 kHz mono audio")
        if config.audio_sample_width != 2:
            raise ValueError("SileroVAD requires 16-bit PCM audio")
        self.config = config
        self.metrics = metrics or Phase1Metrics()
        self._iterator = iterator or self._load_iterator(iterator_factory)
        self._pending_bytes = bytearray()
        self._pending_frames: list[AudioFrame] = []
        self._utterance_frames: list[AudioFrame] = []
        self._active = False
        self._speech_state = False
        self._utterance_number = 0

    @property
    def is_speech(self) -> bool:
        """Latest model speech state, aligned to the most recent batch."""

        return self._speech_state

    def feed(self, frame: AudioFrame) -> list[Event]:
        self._pending_bytes.extend(frame.payload)
        self._pending_frames.append(frame)
        return self._process_ready_chunks()

    def finalize(self) -> list[Event]:
        events = self._process_ready_chunks(final=True)
        if self._active and self._utterance_frames:
            events.extend(self._finish(self._utterance_frames[-1]))
        self._pending_bytes.clear()
        self._pending_frames.clear()
        return events

    def _load_iterator(self, iterator_factory: Callable[[Any, Phase1Config], Any] | None) -> Any:
        try:
            import torch
            from silero_vad import VADIterator, load_silero_vad
        except ImportError as exc:
            raise RuntimeError(
                "SileroVAD requires the optional 'silero-vad' dependency"
            ) from exc
        model = load_silero_vad(sampling_rate=self.config.audio_sample_rate)
        if iterator_factory is not None:
            return iterator_factory(model, self.config)
        del torch
        return VADIterator(
            model,
            threshold=self.config.silero_threshold,
            sampling_rate=self.config.audio_sample_rate,
            min_silence_duration_ms=self.config.speech_end_silence_ms,
        )

    def _process_ready_chunks(self, *, final: bool = False) -> list[Event]:
        events: list[Event] = []
        minimum_bytes = 512 * self.config.audio_sample_width
        while len(self._pending_bytes) >= minimum_bytes or (final and self._pending_bytes):
            all_pending_bytes = bytes(self._pending_bytes)
            chunk_bytes = all_pending_bytes[:minimum_bytes]
            remaining_bytes = all_pending_bytes[minimum_bytes:]
            frames = list(self._pending_frames)
            self._pending_bytes = bytearray(remaining_bytes)
            self._pending_frames = [frames[-1]] if remaining_bytes and frames else []
            sample_count = len(chunk_bytes) // self.config.audio_sample_width
            if sample_count < 512:
                chunk_bytes += b"\x00" * ((512 - sample_count) * self.config.audio_sample_width)
            samples = struct.unpack(f"<{len(chunk_bytes) // 2}h", chunk_bytes)
            try:
                import torch

                audio = torch.tensor(samples, dtype=torch.float32) / 32768.0
                started_at = time.perf_counter()
                result = self._iterator(audio, return_seconds=True)
                elapsed_ms = (time.perf_counter() - started_at) * 1000
            except Exception:
                raise
            self.metrics.extra["silero_inference_count"] = (
                self.metrics.extra.get("silero_inference_count", 0.0) + 1
            )
            self.metrics.extra["silero_inference_ms"] = (
                self.metrics.extra.get("silero_inference_ms", 0.0) + elapsed_ms
            )
            if result and "start" in result and not self._active:
                self._active = True
                self._speech_state = True
                self._append_unique_frames(frames)
                self.metrics.speech_started += 1
                first = frames[0]
                events.append(SpeechStarted(first.session_id, first.capture_timestamp, first.sequence_id))
            elif self._active:
                self._append_unique_frames(frames)
            if result and "end" in result and self._active and self._utterance_frames:
                self._speech_state = False
                events.extend(self._finish(frames[-1]))
            if not final and len(self._pending_bytes) < minimum_bytes:
                break
        return events

    def _append_unique_frames(self, frames: list[AudioFrame]) -> None:
        existing = {frame.sequence_id for frame in self._utterance_frames}
        self._utterance_frames.extend(
            frame for frame in frames if frame.sequence_id not in existing
        )

    def _finish(self, last_frame: AudioFrame) -> list[Event]:
        frames = tuple(self._utterance_frames)
        end = last_frame.capture_timestamp + last_frame.duration_ms / 1000
        self._utterance_number += 1
        utterance = Utterance(
            session_id=last_frame.session_id,
            utterance_id=f"{last_frame.session_id}-{self._utterance_number}",
            start_timestamp=frames[0].capture_timestamp,
            end_timestamp=end,
            audio_frames=frames,
        )
        self._active = False
        self._speech_state = False
        self._utterance_frames.clear()
        self.metrics.speech_ended += 1
        self.metrics.utterances += 1
        return [SpeechEnded(last_frame.session_id, end, last_frame.sequence_id), utterance]
