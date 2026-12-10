"""Provider-neutral streaming text-to-speech interface.

Input: short text segment and cancellation signal.
Output: ordered audio chunks with a first-byte timestamp.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from src.common.contracts import AudioChunk


class TTSAdapter(Protocol):
    """Provider-neutral asynchronous streaming TTS contract."""

    async def stream_audio(
        self, text: str, sequence_id: int, cancel: object
    ) -> AsyncIterator[AudioChunk]:
        """Yield ordered audio chunks for one text segment."""

