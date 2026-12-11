"""Optional local Distil-Whisper transcription adapter (implements ASRAdapter).

Default checkpoint: distil-whisper/distil-small.en. This is batch ASR: it runs
after the utterance ends, so its runtime sits fully inside the TTFAB budget.
A streaming ASR that finalizes during the end-of-speech wait is the next
latency step.
"""

from __future__ import annotations

import asyncio
from typing import Any

from src.adapters.device import inference_device, transformers_device

# Distil-Whisper emits roughly 3-4 tokens per second of speech. Capping
# generation by audio length stops the runaway ". . . ." hallucination on
# silence/noise, which otherwise decodes to the 448-token limit.
TOKENS_PER_SECOND = 6
TOKEN_FLOOR = 12
TOKEN_CEILING = 220


def max_tokens_for(duration_s: float) -> int:
    return max(TOKEN_FLOOR, min(TOKEN_CEILING, int(duration_s * TOKENS_PER_SECOND) + TOKEN_FLOOR))


class WhisperASR:
    """Transcribe float32 audio locally with a Whisper-family checkpoint."""

    def __init__(self, model_name: str = "distil-whisper/distil-small.en") -> None:
        self.model_name = model_name
        self._pipeline: Any = None

    def warm_up(self) -> None:
        """Load weights ahead of the first turn (blocking)."""
        self._load()

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("WhisperASR requires transformers and torch") from exc
        import torch

        # The checkpoint is float16. On CPUs without native fp16 math that is
        # ~4x slower than float32, so pick the dtype explicitly per device.
        dtype = torch.float16 if inference_device() == "cuda" else torch.float32
        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=self.model_name,
            device=transformers_device(),
            dtype=dtype,
        )

    async def transcribe(self, wav_payload: object) -> str:
        await asyncio.to_thread(self._load)
        generate_kwargs: dict[str, Any] = {}
        if isinstance(wav_payload, tuple) and len(wav_payload) == 2:
            audio, sample_rate = wav_payload
            wav_payload = {"raw": audio, "sampling_rate": sample_rate}
            generate_kwargs["max_new_tokens"] = max_tokens_for(len(audio) / sample_rate)
        result = await asyncio.to_thread(self._pipeline, wav_payload, generate_kwargs=generate_kwargs)
        return str(result["text"]).strip()
