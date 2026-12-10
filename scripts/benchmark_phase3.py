"""Benchmark deterministic Phase 3 TTFAB and write a JSON report.

Input: fake VLM/TTS delays and repeated runs.
Output: median, p95, and max TTFAB in reports/metrics/phase3_ttfab.json.
No external provider or credentials are required.
"""

from __future__ import annotations

import asyncio
import json
import statistics
from pathlib import Path

from src.adapters.fakes import FakeTTS, FakeVLM
from src.common.contracts import MultimodalRequest
from src.phase3_inference.orchestrator import Phase3Orchestrator


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "metrics" / "phase3_ttfab.json"


async def _run_once(vlm_delay: float, tts_delay: float) -> float:
    result = await Phase3Orchestrator(
        FakeVLM(("First sentence. ", "Second sentence."), vlm_delay),
        FakeTTS(tts_delay),
    ).run(MultimodalRequest("benchmark", "test question", None))
    if result.metrics.ttfab_ms is None:
        raise RuntimeError("benchmark did not produce first audio")
    return result.metrics.ttfab_ms


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * percentile))
    return ordered[index]


def benchmark(runs: int = 20) -> dict[str, object]:
    if runs <= 0:
        raise ValueError("runs must be positive")
    values = [asyncio.run(_run_once(0.005, 0.001)) for _ in range(runs)]
    report = {
        "evaluation_type": "phase3_deterministic_ttfab",
        "runs": runs,
        "vlm_delay_ms": 5,
        "tts_delay_ms": 1,
        "ttfab_ms": {
            "median": statistics.median(values),
            "p95": _percentile(values, 0.95),
            "max": max(values),
        },
        "provider": "fake adapters; external provider latency not measured",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
