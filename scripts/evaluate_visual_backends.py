"""Compare rule-based and optional DINOv2 Phase 2 visual selection.

Input: generated Phase 2 scenarios with expected retained frame IDs and the
local webcam recording. Output: a JSON and text report. DINOv2 is evaluated
only when its pretrained checkpoint can be loaded; unavailable model weights
are reported explicitly.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.common.config import Phase2Config
from src.common.contracts import VideoFrame
from src.phase2_visual.pipeline import VisualPipeline
from scripts.evaluate_phase2_video import DEFAULT_VIDEO, evaluate as evaluate_video


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = ROOT / "data" / "input" / "phase2" / "synthetic"
JSON_OUTPUT = ROOT / "reports" / "metrics" / "phase2_backend_comparison.json"
TEXT_OUTPUT = ROOT / "reports" / "phase2_backend_comparison.txt"


def _evaluate_synthetic_backend(backend: str) -> dict[str, object]:
    scenarios: list[dict[str, object]] = []
    config = Phase2Config(visual_backend=backend)
    for manifest_path in sorted(FIXTURE_ROOT.glob("*/manifest.json")):
        scenario_root = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pipeline = VisualPipeline(config)
        for item in manifest["frames"]:
            pipeline.ingest(
                VideoFrame(
                    session_id=f"phase2-{backend}",
                    sequence_id=item["sequence_id"],
                    capture_timestamp=item["capture_timestamp"],
                    receive_timestamp=item["capture_timestamp"],
                    width=64,
                    height=64,
                    payload=(scenario_root / item["path"]).read_bytes(),
                )
            )
        context = pipeline.build_context(current_timestamp=10.0)
        actual = {frame.sequence_id for frame in context.frames}
        expected = set(manifest["expected_retained_sequence_ids"])
        true_positive = len(actual & expected)
        scenarios.append(
            {
                "scenario": manifest["scenario"],
                "expected_retained_sequence_ids": sorted(expected),
                "actual_retained_sequence_ids": sorted(actual),
                "precision": true_positive / len(actual) if actual else None,
                "recall": true_positive / len(expected) if expected else None,
                "input_frames": len(manifest["frames"]),
                "selected_frames": len(actual),
                "duplicate_suppression_count": pipeline.metrics.duplicate_frames,
                "corrupt_frame_count": pipeline.metrics.corrupt_frames,
                "estimated_token_cost": context.estimated_token_cost,
            }
        )
    return {"status": "available", "scenarios": scenarios}


def _evaluate_backend(backend: str) -> dict[str, object]:
    try:
        return {
            "synthetic": _evaluate_synthetic_backend(backend),
            "real_video": evaluate_video(
                DEFAULT_VIDEO,
                ROOT / "reports" / "metrics" / f"phase2_{backend}_video.json",
                backend=backend,
            ),
        }
    except RuntimeError as exc:
        return {"status": "unavailable", "reason": str(exc)}


def evaluate_all() -> dict[str, object]:
    report = {
        "evaluation_type": "phase2_visual_backend_comparison",
        "model": "facebook/dinov2-small",
        "ground_truth": "synthetic manifests; local webcam has no human keyframe labels",
        "backends": {
            "rules": _evaluate_backend("rules"),
            "dinov2": _evaluate_backend("dinov2"),
        },
    }
    JSON_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "PHASE 2 VISUAL BACKEND COMPARISON",
        "==================================",
        "",
        "Ground truth: synthetic manifests contain expected retained IDs; the local webcam has no human keyframe labels.",
    ]
    for backend, result in report["backends"].items():
        lines.extend(["", f"Backend: {backend}"])
        if result.get("status") == "unavailable":
            lines.append(f"- status: unavailable ({result['reason']})")
            continue
        for scenario in result["synthetic"]["scenarios"]:
            lines.append(
                f"- {scenario['scenario']}: precision={scenario['precision']} "
                f"recall={scenario['recall']} selected={scenario['actual_retained_sequence_ids']}"
            )
        real = result["real_video"]
        lines.extend(
            [
                f"- real video: input={real['input_frame_count']} buffered={real['buffered_frame_count']} "
                f"selected={real['selected_frame_count']}",
                f"- real semantic precision/recall: {real['semantic_precision']}/{real['semantic_recall']} "
                "(no human keyframe labels)",
            ]
        )
    TEXT_OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_all(), indent=2))
