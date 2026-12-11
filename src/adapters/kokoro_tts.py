"""Optional local Kokoro-82M streaming TTS adapter.

Kokoro's pipeline yields audio per phrase. Each phrase is converted to PCM and
forwarded the moment it exists (previously the whole segment was synthesized
before the first byte left the adapter), and synthesis stops between phrases
once cancellation is set.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

from src.adapters.device import inference_device
from src.common.contracts import AudioChunk
from src.common.threaded_stream import iterate_in_thread

KOKORO_SAMPLE_RATE = 24_000


class KokoroTTS:
    """Generate local audio with the Apache-2.0 Kokoro-82M model."""

    def __init__(self, voice: str = "af_heart", language: str = "a") -> None:
        self.voice = voice
        self.language = language
        self._pipeline: Any = None
        self._load_lock = threading.Lock()

    def warm_up(self) -> None:
        """Load weights ahead of the first turn (blocking)."""
        self._load()

    def _load(self) -> None:
        with self._load_lock:
            if self._pipeline is not None:
                return
            try:
                from kokoro import KPipeline
            except ImportError as exc:
                raise RuntimeError(
                    "KokoroTTS requires the optional kokoro and misaki packages"
                ) from exc
            self._pipeline = KPipeline(lang_code=self.language, device=inference_device())

    async def stream_audio(
        self, text: str, sequence_id: int, cancel: asyncio.Event
    ) -> AsyncIterator[AudioChunk]:
        async for payload in iterate_in_thread(
            lambda stop: self._synthesize(text, stop), cancel, name="kokoro-tts"
        ):
            yield AudioChunk(sequence_id, text, payload, sample_rate=KOKORO_SAMPLE_RATE)

    def _synthesize(self, text: str, stop: threading.Event) -> Iterator[bytes]:
        self._load()
        for _, _, audio in self._pipeline(text, voice=self.voice):
            if stop.is_set():
                return
            if audio is not None:
                yield float_audio_to_pcm16(audio)


def float_audio_to_pcm16(audio: Any) -> bytes:
    """Convert float audio in [-1, 1] (numpy array or torch tensor) to PCM16 LE."""
    import numpy as np

    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    samples = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (samples * 32767.0).astype("<i2").tobytes()
