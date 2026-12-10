"""Runtime device selection for optional local Phase 3 models."""

from __future__ import annotations


def inference_device() -> str:
    """Return CUDA when usable, otherwise CPU as the intentional fallback."""
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def transformers_device() -> int:
    """Return the Transformers pipeline device index."""
    return 0 if inference_device() == "cuda" else -1
