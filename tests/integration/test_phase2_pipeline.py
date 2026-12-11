"""Tests the complete Phase 2 pipeline using generated JPEG fixtures.

Input: synthetic Phase 2 frame sequences from data/input/phase2/synthetic.
Expected output: valid frames become VisualContext entries, duplicates and
corrupt frames are accounted for, and token cost remains within budget.
"""

import json
from pathlib import Path

from src.common.config import Phase2Config
from src.common.contracts import VideoFrame
from src.phase2_visual.pipeline import VisualPipeline


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = ROOT / "data" / "input" / "phase2" / "synthetic"


def _run_scenario(name: str, *, budget: int = 1_024) -> tuple[VisualPipeline, object]:
    scenario_root = FIXTURE_ROOT / name
    manifest = json.loads((scenario_root / "manifest.json").read_text(encoding="utf-8"))
    pipeline = VisualPipeline(
        Phase2Config(
            buffer_max_frames=32,
            token_budget=budget,
            tokens_per_frame=256,
            duplicate_hash_threshold=6,
        )
    )
    for item in manifest["frames"]:
        payload = (scenario_root / item["path"]).read_bytes()
        pipeline.ingest(
            VideoFrame(
                session_id="phase2-test",
                sequence_id=item["sequence_id"],
                capture_timestamp=item["capture_timestamp"],
                receive_timestamp=item["capture_timestamp"],
                width=64,
                height=64,
                payload=payload,
            )
        )
    return pipeline, pipeline.build_context(current_timestamp=10.0)


def test_static_scene_is_reduced() -> None:
    pipeline, context = _run_scenario("static_scene")

    assert len(context.frames) == 1
    assert pipeline.metrics.duplicate_frames >= 5


def test_sudden_scene_change_is_retained() -> None:
    _, context = _run_scenario("sudden_scene_change")

    assert [frame.sequence_id for frame in context.frames] == [0, 2]
    assert "scene_change" in context.selection_reasons[2]


def test_corrupt_frame_does_not_stop_pipeline() -> None:
    pipeline, context = _run_scenario("corrupt_frames")

    assert [frame.sequence_id for frame in context.frames] == [0, 2]
    assert pipeline.metrics.corrupt_frames == 1


def test_context_respects_configured_budget() -> None:
    _, context = _run_scenario("gradual_motion", budget=256)

    assert context.estimated_token_cost <= 256
    assert len(context.frames) <= 1
