"""Benchmark barge-in against a response that is actually streaming.

Each run starts a real Phase 3 response (threaded fake VLM generating one
token per 20 ms in a worker thread, like a transformers model; fake TTS),
streams it into playback, waits until audio is playing, then fires two
overlapping speech-start events. Everything reported is observed, not assumed:

  acknowledgement_ms           detection -> playback stopped + tasks exited
  generation_thread_stop_ms    detection -> VLM worker thread actually exited
  stale_audio_chunks           chunks played after the acknowledgement
  duplicate_acknowledgements   distinct acks returned for one interruption

Output: reports/metrics/barge_in.json
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from src.adapters.fakes import FakeTTS, ThreadedFakeVLM
from src.adapters.phase4_fakes import FakePlayback
from src.adapters.playback import play_stream
from src.common.contracts import MultimodalRequest
from src.common.stats import summarize
from src.phase3_inference.orchestrator import Phase3Orchestrator
from src.phase4_barge_in.controller import BargeInController

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports" / "metrics" / "barge_in.json"
TARGET_MS = 150.0


async def one_run(controller: BargeInController, playback: FakePlayback) -> dict[str, float]:
    vlm = ThreadedFakeVLM(tuple(f"Sentence number {i}. " for i in range(60)), step_s=0.02)
    cancel = controller.start_response()
    audio_out: asyncio.Queue = asyncio.Queue(maxsize=8)
    playback.played.clear()
    playback.played_at.clear()
    generation = asyncio.create_task(
        Phase3Orchestrator(vlm, FakeTTS(delay_s=0.005)).run(MultimodalRequest("b", "q", None), cancel, audio_out=audio_out)
    )
    player = asyncio.create_task(play_stream(audio_out, playback, cancel))
    controller.register_task(generation)
    controller.register_task(player)
    while len(playback.played) < 2:
        await asyncio.sleep(0.002)
    detected = time.perf_counter()
    acks = await asyncio.gather(
        controller.handle_speech_started(1, detected_at=detected),
        controller.handle_speech_started(2, detected_at=detected),
    )
    await asyncio.sleep(0.1)  # window in which leaked audio would show up
    ack = acks[0]
    controller.finish_response()
    if vlm.stopped_at is None:
        raise RuntimeError("generation thread did not stop")
    return {
        "acknowledgement_ms": ack.acknowledgement_ms,
        "generation_thread_stop_ms": (vlm.stopped_at - detected) * 1000,
        "stale_audio_chunks": sum(t > ack.acknowledged_at for t in playback.played_at),
        "duplicate_acknowledgements": len({id(a) for a in acks}) - 1,
        "generation_completed_anyway": int(vlm.completed),
    }


async def run_all(runs: int) -> list[dict[str, float]]:
    playback = FakePlayback()
    controller = BargeInController("benchmark", playback)  # reused: covers per-response reset
    return [await one_run(controller, playback) for _ in range(runs)]


def main(runs: int = 30) -> None:
    samples = asyncio.run(run_all(runs))
    ack = summarize([s["acknowledgement_ms"] for s in samples])
    thread_stop = summarize([s["generation_thread_stop_ms"] for s in samples])
    report = {
        "evaluation_type": "phase4_barge_in_streaming_benchmark",
        "scope": "in-process: threaded fake VLM + fake TTS + fake playback. Excludes VAD "
                 "confirmation time and real audio-device output latency.",
        "target_ms": TARGET_MS,
        "acknowledgement_ms": ack,
        "generation_thread_stop_ms": thread_stop,
        "target_met_p95": ack["p95"] < TARGET_MS and thread_stop["p95"] < TARGET_MS,
        "stale_audio_chunks_total": sum(s["stale_audio_chunks"] for s in samples),
        "duplicate_acknowledgements_total": sum(s["duplicate_acknowledgements"] for s in samples),
        "generation_completed_anyway_total": sum(s["generation_completed_anyway"] for s in samples),
        "samples": samples,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
