"""Prompt construction shared by the local VLM adapters."""

from __future__ import annotations

from io import BytesIO
from typing import Any

from src.common.contracts import MultimodalRequest

VOICE_INSTRUCTIONS = (
    "You are a real-time voice assistant that can see the user's camera. "
    "Answer the spoken request directly in one or two short sentences, "
    "suitable for being read aloud. If the user greets you, greet them back. "
    "Use the image only when it helps answer; do not describe it unprompted."
)


def build_prompt(request: MultimodalRequest) -> str:
    """Instructions + committed conversation memory + the current utterance."""
    history = "\n".join(
        f"User: {user}\nAssistant: {assistant}" for user, assistant in request.conversation_context
    )
    parts = [VOICE_INSTRUCTIONS]
    if history:
        parts.append(f"Conversation so far:\n{history}")
    parts.append(f"User: {request.transcript}")
    return "\n\n".join(parts)


def decode_images(request: MultimodalRequest) -> list[Any]:
    """Decode the selected JPEG frames into RGB PIL images."""
    if request.visual_context is None or not request.visual_context.frames:
        return []
    from PIL import Image

    return [
        Image.open(BytesIO(frame.payload)).convert("RGB")
        for frame in request.visual_context.frames
    ]
