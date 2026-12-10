"""Conversation context manager with bounded history.

Input: committed user utterances and assistant responses.
Output: compact context for the next multimodal request.
"""

from __future__ import annotations

from collections import deque

from src.common.contracts import MultimodalRequest


class ConversationMemory:
    """Bounded committed conversation history used to build VLM requests."""

    def __init__(self, max_turns: int = 8) -> None:
        if max_turns <= 0:
            raise ValueError("max_turns must be positive")
        self.max_turns = max_turns
        self._turns: deque[tuple[str, str]] = deque(maxlen=max_turns)

    def commit(self, user_text: str, assistant_text: str) -> None:
        if user_text.strip() and assistant_text.strip():
            self._turns.append((user_text.strip(), assistant_text.strip()))

    def context(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._turns)

    def build_request(self, session_id: str, transcript: str, visual_context: object) -> MultimodalRequest:
        return MultimodalRequest(
            session_id=session_id,
            transcript=transcript,
            visual_context=visual_context,
            conversation_context=self.context(),
        )

