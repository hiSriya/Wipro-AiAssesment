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
        to_model_input: Callable[[tuple[int, ...]], Any] | None = None,
    ) -> None:
        if config.audio_sample_rate != 16_000 or config.audio_channels != 1:
            raise ValueError("SileroVAD requires 16 kHz mono audio")
        if config.audio_sample_width != 2:
            raise ValueError("SileroVAD requires 16-bit PCM audio")
        self.config = config
        self.metrics = metrics or Phase1Metrics()
        # Injected iterators (tests) receive plain floats unless told otherwise,
        # so the event logic can be tested without torch installed.
        self._to_model_input = to_model_input or (
            _to_float_list if iterator is not None else _to_torch_tensor
        )
        self._iterator = iterator or self._load_iterator(iterator_factory)
        self._stream_origin: float | None = None
        self._pending_bytes = bytearray()
        self._pending_frames: list[AudioFrame] = []
        self._utterance_frames: list[AudioFrame] = []
        self._active = False  # the model reported a speech start
        self._confirmed = False  # ...and it lasted min_speech_ms (events emitted)
        self._voiced_ms = 0.0
        self._speech_state = False
        self._utterance_number = 0

    @property
    def is_speech(self) -> bool:
        """Latest model speech state, aligned to the most recent batch."""

        return self._speech_state

    def feed(self, frame: AudioFrame) -> list[Event]:
        if self._stream_origin is None:
            self._stream_origin = frame.capture_timestamp
        self._pending_bytes.extend(frame.payload)
        self._pending_frames.append(frame)
        return self._process_ready_chunks()

    def finalize(self) -> list[Event]:
        events = self._process_ready_chunks(final=True)
        if self._confirmed and self._utterance_frames:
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
        del torch, VADIterator
        return SileroStream(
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
            audio = self._to_model_input(samples)
            started_at = time.perf_counter()
            result = self._iterator(audio, return_seconds=True)
            elapsed_ms = (time.perf_counter() - started_at) * 1000
            self.metrics.extra["silero_inference_count"] = (
                self.metrics.extra.get("silero_inference_count", 0.0) + 1
            )
            self.metrics.extra["silero_inference_ms"] = (
                self.metrics.extra.get("silero_inference_ms", 0.0) + elapsed_ms
            )
            if result and "start" in result and not self._active:
                self._active = True
                self._voiced_ms = 0.0
                self._utterance_frames.clear()
            if self._active:
                self._append_unique_frames(frames)
                probability = getattr(self._iterator, "last_probability", None)
                if probability is None or probability >= self.config.silero_threshold:
                    self._voiced_ms += sample_count * 1000 / self.config.audio_sample_rate
                if not self._confirmed and self._voiced_ms >= self.config.min_speech_ms:
                    self._confirmed = True
                    self._speech_state = True
                    self.metrics.speech_started += 1
                    first = self._utterance_frames[0]
                    events.append(SpeechStarted(first.session_id, first.capture_timestamp, first.sequence_id))
            if result and "end" in result and self._active:
                if self._confirmed and self._utterance_frames:
                    events.extend(self._finish(frames[-1], speech_end_seconds=float(result["end"])))
                else:
                    # Too little voiced audio: a click, breath or background sound.
                    self.metrics.extra["silero_rejected_blips"] = (
                        self.metrics.extra.get("silero_rejected_blips", 0.0) + 1
                    )
                    self._utterance_frames.clear()
                self._active = False
                self._confirmed = False
                self._speech_state = False
            if not final and len(self._pending_bytes) < minimum_bytes:
                break
        return events

    def _append_unique_frames(self, frames: list[AudioFrame]) -> None:
        existing = {frame.sequence_id for frame in self._utterance_frames}
        self._utterance_frames.extend(
            frame for frame in frames if frame.sequence_id not in existing
        )

    def _finish(self, last_frame: AudioFrame, speech_end_seconds: float | None = None) -> list[Event]:
        frames = tuple(self._utterance_frames)
        end = last_frame.capture_timestamp + last_frame.duration_ms / 1000
        # VADIterator reports the speech end in seconds since the stream began;
        # map it onto the frame clock. Without it, fall back to the decision
        # time minus the configured silence wait.
        if speech_end_seconds is not None and self._stream_origin is not None:
            last_speech = min(end, self._stream_origin + speech_end_seconds)
        else:
            last_speech = end - self.config.speech_end_silence_ms / 1000
        self._utterance_number += 1
        utterance = Utterance(
            session_id=last_frame.session_id,
            utterance_id=f"{last_frame.session_id}-{self._utterance_number}",
            start_timestamp=frames[0].capture_timestamp,
            end_timestamp=end,
            audio_frames=frames,
            last_speech_timestamp=last_speech,
        )
        self._active = False
        self._confirmed = False
        self._speech_state = False
        self._utterance_frames.clear()
        self.metrics.speech_ended += 1
        self.metrics.utterances += 1
        return [SpeechEnded(last_frame.session_id, end, last_frame.sequence_id), utterance]


class SileroStream:
    """Streaming Silero decisions with the VADIterator start/end contract.

    Same hysteresis as silero_vad.VADIterator (start at ``threshold``, end after
    ``min_silence_duration_ms`` below ``threshold - 0.15``) but it also exposes
    the latest speech probability, so the adapter can count voiced audio.
    """

    def __init__(self, model: Any, *, threshold: float, sampling_rate: int, min_silence_duration_ms: int) -> None:
        self.model = model
        self.threshold = threshold
        self.sampling_rate = sampling_rate
        self.min_silence_samples = sampling_rate * min_silence_duration_ms // 1000
        self.last_probability: float | None = None
        self._triggered = False
        self._temp_end = 0
        self._current_sample = 0

    def __call__(self, x: Any, return_seconds: bool = False) -> dict[str, float] | None:
        probability = float(self.model(x, self.sampling_rate).item())
        self.last_probability = probability
        chunk_start = self._current_sample
        self._current_sample += len(x)
        scale = 1 / self.sampling_rate if return_seconds else 1
        if probability >= self.threshold:
            self._temp_end = 0
            if not self._triggered:
                self._triggered = True
                return {"start": chunk_start * scale}
            return None
        if self._triggered and probability < self.threshold - 0.15:
            if not self._temp_end:
                self._temp_end = self._current_sample
            if self._current_sample - self._temp_end >= self.min_silence_samples:
                end = self._temp_end
                self._temp_end = 0
                self._triggered = False
                return {"end": end * scale}
        return None


def _to_float_list(samples: tuple[int, ...]) -> list[float]:
    return [sample / 32768.0 for sample in samples]


def _to_torch_tensor(samples: tuple[int, ...]) -> Any:
    import torch

    return torch.tensor(samples, dtype=torch.float32) / 32768.0
