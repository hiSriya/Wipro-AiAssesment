"""Provider-neutral speech-to-text interface.

Input: mono float32 samples in [-1, 1] and their sample rate.
Output: the transcript text.
"""

from __future__ import annotations

from typing import Any, Protocol


class ASRAdapter(Protocol):
    async def transcribe(self, audio: tuple[Any, int]) -> str:
        """Transcribe one complete utterance."""
