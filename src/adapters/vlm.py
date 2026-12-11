"""Provider-neutral vision-language model interface.

Input: multimodal request containing text and selected frames.
Output: asynchronous partial text stream.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from src.common.contracts import MultimodalRequest, PartialText


class VLMAdapter(Protocol):
    """Provider-neutral asynchronous VLM contract."""

    async def stream_response(
        self, request: MultimodalRequest, cancel: object
    ) -> AsyncIterator[PartialText]:
        """Yield ordered partial text until completion or cancellation."""

