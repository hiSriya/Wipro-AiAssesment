"""Run the complete Phase 2 synthetic and real-video evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from src.common.config import Phase2Config
from src.common.contracts import VideoFrame
from src.phase2_visual.pipeline import VisualPipeline
from scripts.evaluate_phase2_video import DEFAULT_OUTPUT, DEFAULT_VIDEO, evaluate


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = ROOT / "data" / "input" / "phase2" / "synthetic"
SUMMARY_OUTPUT = ROOT / "reports" / "phase2_test_summary.txt"


def evaluate_synthetic() -> dict[str, object]:
    results: list[dict[str, object]] = []
    for manifest_path in sorted(FIXTURE_ROOT.glob("*/manifest.json")):
        scenario_root = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pipeline = VisualPipeline(
            Phase2Config(
                buffer_max_frames=64,
                token_budget=1_024,
                tokens_per_frame=256,
            )
        )
        for item in manifest["frames"]:
            pipeline.ingest(
                VideoFrame(
                    session_id="phase2-synthetic",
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
        precision = true_positive / len(actual) if actual else None
        recall = true_positive / len(expected) if expected else None
        results.append(
            {
                "scenario": manifest["scenario"],
                "expected_retained_sequence_ids": sorted(expected),
                "actual_retained_sequence_ids": sorted(actual),
                "precision": precision,
                "recall": recall,
                "input_frames": len(manifest["frames"]),
                "selected_frames": len(actual),
                "duplicate_suppression_count": pipeline.metrics.duplicate_frames,
                "corrupt_frame_count": pipeline.metrics.corrupt_frames,
                "estimated_token_cost": context.estimated_token_cost,
            }
        )
    return {"scenarios": results}


def evaluate_all() -> dict[str, object]:
    real_video = evaluate(DEFAULT_VIDEO, DEFAULT_OUTPUT)
    report = {
        "evaluation_type": "phase2_synthetic_and_real_video",
        "synthetic": evaluate_synthetic(),
        "real_video": real_video,
    }
    DEFAULT_OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "PHASE 2 VISUAL BUFFERING SUMMARY",
        "=================================",
        "",
        "Synthetic scenarios:",
    ]
    for scenario in report["synthetic"]["scenarios"]:
        lines.append(
            f"- {scenario['scenario']}: expected={scenario['expected_retained_sequence_ids']} "
            f"actual={scenario['actual_retained_sequence_ids']} "
            f"precision={scenario['precision']} recall={scenario['recall']}"
        )
    lines.extend(
        [
            "",
            "Real video:",
            f"- input frames: {real_video['input_frame_count']}",
            f"- buffered frames: {real_video['buffered_frame_count']}",
            f"- selected frames: {real_video['selected_frame_count']}",
            f"- reduction ratio: {real_video['frame_reduction_ratio']}",
            f"- duplicate suppression: {real_video['duplicate_suppression_count']}",
            f"- estimated token cost: {real_video['estimated_token_cost']} / {real_video['token_budget']}",
            "- semantic precision: unavailable; no human keyframe labels",
            "- semantic recall: unavailable; no human keyframe labels",
            "",
            "Machine report: reports/metrics/phase2_visual_evaluation.json.",
        ]
    )
    SUMMARY_OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_all(), indent=2))
