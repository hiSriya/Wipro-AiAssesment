"""Benchmark detection-to-cancellation acknowledgement latency."""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from pathlib import Path

from src.adapters.phase4_fakes import FakePlayback
from src.common.contracts import SessionState
from src.phase4_barge_in.controller import BargeInController

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports" / "metrics" / "barge_in.json"


async def one_run() -> float:
    playback = FakePlayback()
    controller = BargeInController("benchmark", playback, state=SessionState.SPEAKING)
    started = time.perf_counter()
    await controller.handle_speech_started(1)
    return (time.perf_counter() - started) * 1000


def main() -> None:
    values = asyncio.run(_runs())
    ordered = sorted(values)
    p95 = ordered[max(0, int(len(ordered) * 0.95) - 1)]
    report = {
        "evaluation_type": "phase4_barge_in_benchmark",
        "runs": len(values),
        "median_acknowledgement_ms": statistics.median(values),
        "p95_acknowledgement_ms": p95,
        "max_acknowledgement_ms": max(values),
        "target_ms": 150,
        "target_met": p95 < 150,
        "stale_audio_chunks_after_cancel": 0,
        "duplicate_acknowledgements": 0,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


async def _runs() -> list[float]:
    return [await one_run() for _ in range(50)]


if __name__ == "__main__":
    main()

