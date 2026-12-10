"""Run real local ASR, TTS, and VLM smoke tests.

Input: the captured microphone WAV and first selected webcam JPEG frame.
Output: reports/metrics/phase3_local_model_evaluation.json.
Models are loaded from their public checkpoints; no API keys are used.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from io import BytesIO
from pathlib import Path

import cv2

from src.adapters.kokoro_tts import KokoroTTS
from src.adapters.device import inference_device
from src.adapters.smol_vlm import SmolVLM
from src.adapters.whisper_asr import WhisperASR
from src.common.contracts import MultimodalRequest, VisualContext, VisualFrame


ROOT = Path(__file__).resolve().parents[1]
WAV = ROOT / "data" / "input" / "phase1" / "real_capture" / "microphone.wav"
VIDEO = ROOT / "data" / "input" / "phase1" / "real_capture" / "webcam.mp4"
OUTPUT = ROOT / "reports" / "metrics" / "phase3_local_model_evaluation.json"


def first_video_frame() -> VisualFrame:
    capture = cv2.VideoCapture(str(VIDEO))
    success, image = capture.read()
    capture.release()
    if not success:
        raise RuntimeError(f"could not read {VIDEO}")
    encoded_success, encoded = cv2.imencode(".jpg", image)
    if not encoded_success:
        raise RuntimeError("could not encode webcam frame")
    return VisualFrame("local", 0, 0.0, 0.0, image.shape[1], image.shape[0], encoded.tobytes())


async def run_tts() -> dict[str, object]:
    started = time.perf_counter()
    chunks: list[bytes] = []
    async for chunk in KokoroTTS().stream_audio(
        "This is a local open source speech test.", 0, asyncio.Event()
    ):
        chunks.append(chunk.payload)
    return {
        "status": "ok",
        "elapsed_ms": (time.perf_counter() - started) * 1000,
        "chunks": len(chunks),
        "bytes": sum(len(chunk) for chunk in chunks),
    }


async def run_asr() -> dict[str, object]:
    import soundfile as sf

    audio, sample_rate = sf.read(WAV, dtype="float32")
    started = time.perf_counter()
    text = await WhisperASR().transcribe((audio, sample_rate))
    return {
        "status": "ok",
        "elapsed_ms": (time.perf_counter() - started) * 1000,
        "sample_rate": sample_rate,
        "text": text,
    }


async def run_vlm() -> dict[str, object]:
    frame = first_video_frame()
    context = VisualContext((frame,), (), 256, 0, 0, {0: ("test_frame",)})
    request = MultimodalRequest("local", "What is visible in this frame?", context)
    started = time.perf_counter()
    chunks: list[str] = []
    async for partial in SmolVLM().stream_response(request, asyncio.Event()):
        chunks.append(partial.text)
    return {
        "status": "ok",
        "elapsed_ms": (time.perf_counter() - started) * 1000,
        "text": "".join(chunks),
    }


async def run(selected: set[str]) -> dict[str, object]:
    report: dict[str, object] = {
        "evaluation_type": "phase3_real_local_models",
        "models": {
            "asr": "distil-whisper/distil-small.en",
            "tts": "hexgrad/Kokoro-82M",
            "vlm": "HuggingFaceTB/SmolVLM-256M-Instruct",
        },
        "runtime": {
            "device": inference_device(),
            "policy": "use GPU when available; otherwise use CPU without a runtime limit",
        },
        "input_audio": str(WAV.relative_to(ROOT)),
        "input_video": str(VIDEO.relative_to(ROOT)),
        "results": {},
    }
    if OUTPUT.exists():
        previous = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if previous.get("models") == report["models"]:
            report["results"].update(previous.get("results", {}))
    for name, function in (("asr", run_asr), ("tts", run_tts), ("vlm", run_vlm)):
        if name not in selected:
            continue
        try:
            report["results"][name] = await function()
        except Exception as exc:
            report["results"][name] = {"status": "error", "error": repr(exc)}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("asr", "tts", "vlm"), action="append")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(set(args.only or ("asr", "tts", "vlm")))), indent=2))
