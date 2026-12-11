"""Local SmolVLM-256M adapter for resource-constrained Phase 3 inference."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from io import BytesIO
from typing import Any

from src.adapters.device import transformers_device
from src.common.contracts import MultimodalRequest, PartialText


class SmolVLM:
    """Apache-2.0 SmolVLM image/text adapter using Transformers."""

    def __init__(self, model_name: str = "HuggingFaceTB/SmolVLM-256M-Instruct") -> None:
        self.model_name = model_name
        self._pipeline: Any = None

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("SmolVLM requires transformers, torch, and accelerate") from exc
        try:
            self._pipeline = pipeline(
                "image-text-to-text",
                model=self.model_name,
                device=transformers_device(),
            )
        except Exception as exc:
            raise RuntimeError(f"Could not load local SmolVLM checkpoint: {exc}") from exc

    async def stream_response(
        self, request: MultimodalRequest, cancel: object
    ) -> AsyncIterator[PartialText]:
        if cancel.is_set():
            return
        await asyncio.to_thread(self._load)
        if cancel.is_set():
            return
        from PIL import Image

        content: list[dict[str, Any]] = []
        if request.visual_context is not None:
            for frame in request.visual_context.frames:
                content.append(
                    {"type": "image", "image": Image.open(BytesIO(frame.payload)).convert("RGB")}
                )
        content.append(
            {
                "type": "text",
                "text": (
                    "You are a conversational multimodal voice assistant. Answer the user's "
                    "spoken request directly and briefly. If the user is greeting you, greet "
                    "them back. Use the image only when it helps answer the request; do not "
                    "describe the image unprompted. User said: "
                    f"{request.transcript}"
                ),
            }
        )
        messages = [{"role": "user", "content": content}]
        output = await asyncio.to_thread(
            self._pipeline, text=messages, max_new_tokens=96
        )
        text = str(output[0]["generated_text"][-1]["content"])
        yield PartialText(0, text, True)
