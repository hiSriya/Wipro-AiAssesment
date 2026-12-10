"""Benchmark Phase 2 selection latency and bounded output.

Input: generated gradual-motion JPEG sequence.
Expected output: repeated selection completes and always respects the token
budget. This is a lightweight benchmark, not a quality benchmark.
"""

import json
import time
from pathlib import Path

from src.common.config import Phase2Config
from src.common.contracts import VideoFrame
from src.phase2_visual.pipeline import VisualPipeline


ROOT = Path(__file__).resolve().parents[2]


def run_benchmark(iterations: int = 10) -> dict[str, float | int]:
    scenario = ROOT / "data" / "input" / "phase2" / "synthetic" / "gradual_motion"
    manifest = json.loads((scenario / "manifest.json").read_text(encoding="utf-8"))
    elapsed: list[float] = []
    selected = 0
    for _ in range(iterations):
        pipeline = VisualPipeline(Phase2Config(token_budget=1_024))
        for item in manifest["frames"]:
            pipeline.ingest(
                VideoFrame(
                    session_id="benchmark",
                    sequence_id=item["sequence_id"],
                    capture_timestamp=item["capture_timestamp"],
                    receive_timestamp=item["capture_timestamp"],
                    width=64,
                    height=64,
                    payload=(scenario / item["path"]).read_bytes(),
                )
            )
        start = time.perf_counter()
        context = pipeline.build_context(current_timestamp=10.0)
        elapsed.append((time.perf_counter() - start) * 1000)
        assert context.estimated_token_cost <= pipeline.config.token_budget
        selected = len(context.frames)
    return {
        "iterations": iterations,
        "selected_frames": selected,
        "mean_selection_latency_ms": sum(elapsed) / len(elapsed),
        "max_selection_latency_ms": max(elapsed),
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
