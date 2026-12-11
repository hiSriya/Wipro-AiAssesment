"""Benchmark end-to-end TTFAB across repeated runs and write a JSON report.

TTFAB is measured the way the problem statement defines it: from the moment
the user stops speaking to the first response audio chunk being handed to the
output (playback/transport) queue. For a recorded input the end-of-speech
wait is a fixed configuration constant, so it is added explicitly:

    ttfab = endpoint_wait (config) + ASR + Phase 3 time-to-first-chunk

Backends:
  fake   deterministic fake ASR/VLM/TTS with configurable delays; measures the
         orchestration overhead and proves first audio precedes completion.
  local  real Distil-Whisper + SmolVLM + Kokoro on the recorded capture in
         data/input/phase1/real_capture (needs the [local_phase3] extra).
         Run 1 is reported as cold (includes model load); the rest as warm.

Output: reports/metrics/phase3_ttfab_<backend>.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import time
from pathlib import Path
from typing import Any

from src.adapters.fakes import FakeASR, FakeTTS, FakeVLM
from src.common.config import load_config
from src.common.contracts import MultimodalRequest, VisualContext, VisualFrame
from src.common.stats import summarize
from src.phase3_inference.memory import ConversationMemory
from src.phase3_inference.orchestrator import Phase3Orchestrator

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = ROOT / "data" / "input" / "phase1" / "real_capture"


async def _consume(queue: asyncio.Queue, first_at: list[float]) -> None:
    while (chunk := await queue.get()) is not None:
        if not first_at:
            first_at.append(time.perf_counter())


async def one_run(asr: Any, vlm: Any, tts: Any, audio: Any, context: VisualContext | None, endpoint_ms: float) -> dict[str, float]:
    # Treat "now" as the instant the endpoint wait finished; the user stopped
    # speaking endpoint_ms earlier.
    endpoint_done = time.perf_counter()
    speech_end = endpoint_done - endpoint_ms / 1000
    transcript = await asr.transcribe(audio)
    asr_done = time.perf_counter()
    audio_out: asyncio.Queue = asyncio.Queue(maxsize=16)
    first_chunk: list[float] = []
    consumer = asyncio.create_task(_consume(audio_out, first_chunk))
    result = await Phase3Orchestrator(vlm, tts, ConversationMemory()).run(
        MultimodalRequest("benchmark", transcript or "What do you see?", context),
        audio_out=audio_out,
        utterance_ended_at=speech_end,
    )
    await consumer
    m = result.metrics
    if not first_chunk or m.ttfab_ms is None:
        raise RuntimeError("run produced no audio")
    return {
        "endpoint_wait_ms": endpoint_ms,
        "asr_ms": (asr_done - endpoint_done) * 1000,
        "vlm_first_text_ms": (m.first_text_at - m.response_started_at) * 1000,
        "phase3_first_chunk_ms": m.pipeline_ttfab_ms,
        "ttfab_ms": (first_chunk[0] - speech_end) * 1000,
        "total_response_ms": (m.response_completed_at - speech_end) * 1000,
    }


def load_local(context_frames: bool) -> tuple[Any, Any, Any, Any, VisualContext | None, dict[str, str]]:
    import cv2
    import soundfile as sf

    from src.adapters.device import inference_device
    from src.adapters.kokoro_tts import KokoroTTS
    from src.adapters.smol_vlm import SmolVLM
    from src.adapters.whisper_asr import WhisperASR

    samples, rate = sf.read(CAPTURE / "microphone.wav", dtype="float32")
    context = None
    if context_frames:
        capture = cv2.VideoCapture(str(CAPTURE / "webcam.mp4"))
        ok, image = capture.read()
        capture.release()
        if ok:
            ok, jpeg = cv2.imencode(".jpg", cv2.resize(image, (320, 240)))
            frame = VisualFrame("benchmark", 0, 0.0, 0.0, 320, 240, jpeg.tobytes())
            context = VisualContext((frame,), (), 256, 0, 0, {0: ("first_frame",)})
    asr, vlm, tts = WhisperASR(), SmolVLM(), KokoroTTS()
    info = {
        "asr": asr.model_name, "vlm": vlm.model_name, "tts": "hexgrad/Kokoro-82M",
        "device": inference_device(),
    }
    return asr, vlm, tts, (samples, rate), context, info


async def benchmark(backend: str, runs: int, endpoint_ms: float, target_ms: float) -> dict[str, Any]:
    if backend == "fake":
        asr = FakeASR(delay_s=0.03)
        vlm = FakeVLM(("Hello there. ", "I can see ", "a desk and ", "a laptop. ", "Anything else?"), delay_s=0.04)
        tts = FakeTTS(delay_s=0.02)
        audio, context = None, None
        info = {"asr": "FakeASR 30 ms", "vlm": "FakeVLM 40 ms/chunk", "tts": "FakeTTS 20 ms/segment", "device": "n/a"}
    else:
        asr, vlm, tts, audio, context, info = load_local(context_frames=True)

    samples = []
    for _ in range(runs):
        samples.append(await one_run(asr, vlm, tts, audio, context, endpoint_ms))
    warm = samples[1:] if backend == "local" and len(samples) > 1 else samples
    ttfab_warm = [s["ttfab_ms"] for s in warm]
    report: dict[str, Any] = {
        "evaluation_type": f"phase3_end_to_end_ttfab_{backend}",
        "definition": "end of user speech -> first response audio chunk handed to output; "
                      "endpoint wait (config) + ASR + Phase 3 time-to-first-chunk",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "models": info,
        "target_ms": target_ms,
        "endpoint_wait_ms": endpoint_ms,
        "runs": runs,
        "cold_run": samples[0] if backend == "local" else None,
        "warm": {key: summarize([s[key] for s in warm]) for key in warm[0]},
        "target_met_p95": summarize(ttfab_warm)["p95"] < target_ms,
        "first_audio_before_completion": all(s["ttfab_ms"] < s["total_response_ms"] for s in samples),
        "samples": samples,
    }
    if backend == "fake":
        report["note"] = "Fake providers: measures pipeline overhead and streaming, not model latency."
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("fake", "local"), default="fake")
    parser.add_argument("--runs", type=int, default=None, help="default 20 (fake) / 5 (local)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    runs = args.runs or (20 if args.backend == "fake" else 5)
    if runs <= 0:
        raise SystemExit("--runs must be positive")
    report = asyncio.run(
        benchmark(args.backend, runs, config.phase1.speech_end_silence_ms, config.targets.ttfab_ms)
    )
    output = args.output or ROOT / "reports" / "metrics" / f"phase3_ttfab_{args.backend}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {k: report[k] for k in ("evaluation_type", "target_ms", "target_met_p95", "first_audio_before_completion")}
    summary["warm_ttfab_ms"] = report["warm"]["ttfab_ms"]
    print(json.dumps(summary, indent=2))
    print(f"Report: {output.relative_to(ROOT) if output.is_relative_to(ROOT) else output}")


if __name__ == "__main__":
    main()
