"""Evaluate Phase 2 selection on a real local webcam recording.

Input: an encoded video file, defaulting to the Phase 1 local webcam capture.
Output: reports/metrics/phase2_visual_evaluation.json with buffering,
deduplication, selection, budget, and latency observations. The real video has
no independent human keyframe labels, so semantic precision and recall are
reported as unavailable rather than guessed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from src.common.config import Phase2Config
from src.common.contracts import VideoFrame
from src.phase2_visual.pipeline import VisualPipeline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / "data" / "input" / "phase1" / "real_capture" / "webcam.mp4"
DEFAULT_OUTPUT = ROOT / "reports" / "metrics" / "phase2_visual_evaluation.json"


def evaluate(
    video_path: Path,
    output_path: Path,
    *,
    backend: str = "rules",
) -> dict[str, object]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pipeline = VisualPipeline(
        Phase2Config(
            buffer_max_frames=64,
            buffer_window_seconds=10.0,
            normalized_width=320,
            normalized_height=240,
            token_budget=1_024,
            tokens_per_frame=256,
            visual_backend=backend,
        )
    )
    frame_count = 0
    last_timestamp = 0.0
    start = time.perf_counter()
    try:
        while True:
            success, image = capture.read()
            if not success:
                break
            encoded_success, encoded = cv2.imencode(".jpg", image)
            if not encoded_success:
                continue
            last_timestamp = frame_count / fps
            pipeline.ingest(
                VideoFrame(
                    session_id="phase2-real-video",
                    sequence_id=frame_count,
                    capture_timestamp=last_timestamp,
                    receive_timestamp=last_timestamp,
                    width=width,
                    height=height,
                    payload=encoded.tobytes(),
                )
            )
            frame_count += 1
    finally:
        capture.release()

    context = pipeline.build_context(current_timestamp=last_timestamp)
    elapsed_ms = (time.perf_counter() - start) * 1000
    buffered_count = len(pipeline.buffer.snapshot())
    selected_count = len(context.frames)
    reduction_ratio = (
        1.0 - selected_count / buffered_count if buffered_count else 0.0
    )
    report: dict[str, object] = {
        "evaluation_type": "real_video_visual_selection",
        "visual_backend": backend,
        "input_video": str(video_path.relative_to(ROOT)),
        "video_width": width,
        "video_height": height,
        "fps": fps,
        "input_frame_count": frame_count,
        "buffered_frame_count": buffered_count,
        "selected_frame_count": selected_count,
        "frame_reduction_ratio": reduction_ratio,
        "duplicate_suppression_count": pipeline.metrics.duplicate_frames,
        "corrupt_frame_count": pipeline.metrics.corrupt_frames,
        "stale_frame_count": pipeline.metrics.stale_frames,
        "estimated_token_cost": context.estimated_token_cost,
        "token_budget": pipeline.config.token_budget,
        "selection_latency_ms": elapsed_ms,
        "semantic_precision": None,
        "semantic_recall": None,
        "semantic_scene_change_recall": None,
        "semantic_ground_truth": "not available for local capture",
        "selection_reasons": context.selection_reasons,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = evaluate(args.video, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
