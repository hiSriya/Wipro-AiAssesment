"""Optional local Qwen2.5-VL adapter with token streaming.

The checkpoint is loaded lazily so unit tests do not download several GB of
weights.
"""

from __future__ import annotations

from typing import Any

from src.adapters.device import inference_device
from src.adapters.hf_vlm import TransformersVLM


class QwenVLM(TransformersVLM):
    """Local Qwen2.5-VL-3B-Instruct adapter using Transformers."""

    def __init__(
        self, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct", *, max_new_tokens: int = 128
    ) -> None:
        super().__init__(model_name, max_new_tokens=max_new_tokens)

    def _load_components(self) -> tuple[Any, Any]:
        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "QwenVLM requires transformers, torch, accelerate, and qwen-vl-utils"
            ) from exc
        try:
            processor = AutoProcessor.from_pretrained(self.model_name)
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name,
                device_map={"": inference_device()},
                dtype="auto",
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load local Qwen checkpoint '{self.model_name}'. "
                "Download the checkpoint and verify available RAM/VRAM."
            ) from exc
        return processor, model.eval()
