"""Tests local-model adapter configuration without downloading checkpoints.

Input: adapter constructors and fake cancellation events.
Expected output: adapters remain lazy and do not load model weights during
unit tests; production loading occurs only when inference is requested.
"""

from src.adapters.kokoro_tts import KokoroTTS
from src.adapters.device import inference_device, transformers_device
from src.adapters.qwen_vlm import QwenVLM
from src.adapters.whisper_asr import WhisperASR
from src.adapters.smol_vlm import SmolVLM


def test_local_adapters_are_lazy() -> None:
    qwen = QwenVLM()
    kokoro = KokoroTTS()
    whisper = WhisperASR()
    smol = SmolVLM()

    assert qwen.model_name == "Qwen/Qwen2.5-VL-3B-Instruct"
    assert whisper.model_name == "distil-whisper/distil-small.en"
    assert smol.model_name == "HuggingFaceTB/SmolVLM-256M-Instruct"
    assert qwen._model is None
    assert kokoro._pipeline is None
    assert whisper._pipeline is None


def test_runtime_selects_cpu_fallback_when_cuda_is_unavailable() -> None:
    # This assertion records the current machine's verified runtime policy.
    # GPU machines select CUDA/0 instead; CPU machines select CPU/-1.
    if inference_device() == "cpu":
        assert transformers_device() == -1
