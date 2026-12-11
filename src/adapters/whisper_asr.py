"""Optional local Whisper large-v3-turbo transcription adapter."""

from __future__ import annotations

import asyncio
from typing import Any

from src.adapters.device import transformers_device


class WhisperASR:
    """Transcribe a PCM WAV payload locally with Whisper."""

    def __init__(self, model_name: str = "distil-whisper/distil-small.en") -> None:
        self.model_name = model_name
        self._pipeline: Any = None

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("WhisperASR requires transformers and torch") from exc
        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=self.model_name,
            device=transformers_device(),
        )

    async def transcribe(self, wav_payload: object) -> str:
        await asyncio.to_thread(self._load)
        if isinstance(wav_payload, tuple) and len(wav_payload) == 2:
            audio, sample_rate = wav_payload
            wav_payload = {"raw": audio, "sampling_rate": sample_rate}
        result = await asyncio.to_thread(self._pipeline, wav_payload)
        return str(result["text"]).strip()
