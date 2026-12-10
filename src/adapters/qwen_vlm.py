"""Optional local Qwen2.5-VL adapter.

Input: MultimodalRequest containing transcript, memory, and selected JPEG
frames. Output: asynchronous text chunks. The checkpoint is loaded lazily so
unit tests do not download several GB of weights.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from io import BytesIO
from typing import Any

from src.adapters.device import inference_device
from src.common.contracts import MultimodalRequest, PartialText


class QwenVLM:
    """Local Qwen2.5-VL-3B-Instruct adapter using Transformers."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct") -> None:
        self.model_name = model_name
        self._processor: Any = None
        self._model: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "QwenVLM requires transformers, torch, accelerate, and qwen-vl-utils"
            ) from exc
        try:
            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name,
                device_map={"": inference_device()},
                torch_dtype="auto",
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load local Qwen checkpoint '{self.model_name}'. "
                "Download the checkpoint and verify available RAM/VRAM."
            ) from exc

    async def stream_response(
        self, request: MultimodalRequest, cancel: object
    ) -> AsyncIterator[PartialText]:
        if cancel.is_set():
            return
        await asyncio.to_thread(self._load)
        if cancel.is_set():
            return
        images: list[Any] = []
        content: list[dict[str, Any]] = []
        if request.visual_context is not None:
            from PIL import Image

            for frame in request.visual_context.frames:
                images.append(Image.open(BytesIO(frame.payload)).convert("RGB"))
                content.append({"type": "image"})
        content.append(
            {
                "type": "text",
                "text": self._prompt(request),
            }
        )
        messages = [{"role": "user", "content": content}]
        prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[prompt], images=images or None, return_tensors="pt", padding=True
        )
        inputs = inputs.to(self._model.device)
        generated = await asyncio.to_thread(
            self._model.generate, **inputs, max_new_tokens=128
        )
        prompt_length = inputs.input_ids.shape[1]
        text = self._processor.batch_decode(
            generated[:, prompt_length:], skip_special_tokens=True
        )[0]
        yield PartialText(0, text, True)

    @staticmethod
    def _prompt(request: MultimodalRequest) -> str:
        memory = "\n".join(
            f"User: {user}\nAssistant: {assistant}"
            for user, assistant in request.conversation_context
        )
        return (
            "Answer concisely and naturally. Use the visual context only when "
            "it helps answer the user.\n"
            f"Conversation:\n{memory}\nUser: {request.transcript}"
        )
