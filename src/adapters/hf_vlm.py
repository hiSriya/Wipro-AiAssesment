"""Base class for local transformers vision-language adapters.

Loading, preprocessing and generation all run in a worker thread; text is
streamed token-by-token and generation stops at the next decoding step after
the cancellation event is set.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

from src.adapters.hf_streaming import stream_generate
from src.adapters.prompting import build_prompt, decode_images
from src.common.contracts import MultimodalRequest, PartialText
from src.common.threaded_stream import iterate_in_thread


class TransformersVLM:
    """Shared streaming implementation; subclasses provide ``_load_components``."""

    def __init__(self, model_name: str, *, max_new_tokens: int = 96) -> None:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self._processor: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()

    def _load_components(self) -> tuple[Any, Any]:
        """Return ``(processor, model)``; called once, in a worker thread."""
        raise NotImplementedError

    def _model_inputs(self, prompt: str, images: list[Any]) -> Any:
        """Processor call; batch-of-one text with a flat image list (Qwen2.5-VL style)."""
        return self._processor(text=[prompt], images=images or None, return_tensors="pt", padding=True)

    def warm_up(self) -> None:
        """Load weights ahead of the first turn (blocking)."""
        self._load()

    def _load(self) -> None:
        with self._load_lock:
            if self._model is None:
                self._processor, self._model = self._load_components()

    async def stream_response(
        self, request: MultimodalRequest, cancel: asyncio.Event
    ) -> AsyncIterator[PartialText]:
        index = 0
        async for text in iterate_in_thread(
            lambda stop: self._generate(request, stop), cancel, name=f"{type(self).__name__}-generate"
        ):
            yield PartialText(index, text, False)
            index += 1
        if not cancel.is_set():
            yield PartialText(index, "", True)

    def _generate(self, request: MultimodalRequest, stop: threading.Event) -> Iterator[str]:
        self._load()
        if stop.is_set():
            return
        images = decode_images(request)
        content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": build_prompt(request)})
        prompt = self._processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
        )
        inputs = self._model_inputs(prompt, images).to(self._model.device)
        yield from stream_generate(
            self._model,
            self._processor.tokenizer,
            inputs,
            max_new_tokens=self.max_new_tokens,
            stop=stop,
        )
