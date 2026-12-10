"""Optional local Kokoro-82M streaming TTS adapter."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from src.adapters.device import inference_device
from src.common.contracts import AudioChunk


class KokoroTTS:
    """Generate local audio with the Apache-2.0 Kokoro-82M model."""

    def __init__(self, voice: str = "af_heart", language: str = "a") -> None:
        self.voice = voice
        self.language = language
        self._pipeline: Any = None

    def _load(self) -> None:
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
        self, text: str, sequence_id: int, cancel: object
    ) -> AsyncIterator[AudioChunk]:
        if cancel.is_set():
            return
        await asyncio.to_thread(self._load)
        if cancel.is_set():
            return
        chunks = await asyncio.to_thread(self._synthesize, text)
        for payload in chunks:
            if cancel.is_set():
                return
            yield AudioChunk(sequence_id, text, payload, sample_rate=24_000)

    def _synthesize(self, text: str) -> tuple[bytes, ...]:
        import io
        import wave

        import numpy as np
        import soundfile as sf

        audio_chunks: list[bytes] = []
        for _, _, audio in self._pipeline(text, voice=self.voice):
            buffer = io.BytesIO()
            sf.write(buffer, np.asarray(audio), 24_000, format="WAV", subtype="PCM_16")
            with wave.open(io.BytesIO(buffer.getvalue()), "rb") as wav:
                audio_chunks.append(wav.readframes(wav.getnframes()))
        return tuple(audio_chunks)
