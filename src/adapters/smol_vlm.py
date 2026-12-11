"""Local SmolVLM-256M adapter for resource-constrained Phase 3 inference."""

from __future__ import annotations

from typing import Any

from src.adapters.device import inference_device
from src.adapters.hf_vlm import TransformersVLM


class SmolVLM(TransformersVLM):
    """Apache-2.0 SmolVLM image/text adapter with token streaming."""

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolVLM-256M-Instruct",
        *,
        max_new_tokens: int = 96,
        image_splitting: bool = False,
        image_longest_edge: int = 512,
    ) -> None:
        super().__init__(model_name, max_new_tokens=max_new_tokens)
        self.image_splitting = image_splitting
        self.image_longest_edge = image_longest_edge

    def _load_components(self) -> tuple[Any, Any]:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("SmolVLM requires the [local_phase3] extra (torch, transformers)") from exc
        device = inference_device()
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        try:
            # Default preprocessing upscales every frame to 2048 px and splits it
            # into 512 px tiles: ~880 tokens and ~14 s of CPU prefill for one
            # webcam frame. One 512 px tile is ~80 tokens and ~1 s.
            processor = AutoProcessor.from_pretrained(
                self.model_name,
                do_image_splitting=self.image_splitting,
                size={"longest_edge": self.image_longest_edge},
            )
            model = AutoModelForImageTextToText.from_pretrained(self.model_name, dtype=dtype)
        except Exception as exc:
            raise RuntimeError(f"Could not load local SmolVLM checkpoint: {exc}") from exc
        return processor, model.to(device).eval()

    def _model_inputs(self, prompt: str, images: list[Any]) -> Any:
        # Idefics3/SmolVLM processor: a single prompt string with all of its images.
        return self._processor(text=prompt, images=images or None, return_tensors="pt")
