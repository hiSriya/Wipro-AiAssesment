"""Phase 2 metrics are not double-counted by repeated context builds.

Input: 10 random frames, build_context() called twice on the same buffer.
Expected: selected/duplicate counts describe the latest build only.
"""

import cv2
import numpy as np

from src.common.config import Phase2Config
from src.common.contracts import VideoFrame
from src.phase2_visual.pipeline import VisualPipeline


def test_repeated_build_context_does_not_inflate_metrics() -> None:
    pipeline = VisualPipeline(Phase2Config())
    rng = np.random.default_rng(0)
    for index in range(10):
        image = (rng.random((240, 320, 3)) * 255).astype(np.uint8)
        _, jpeg = cv2.imencode(".jpg", image)
        pipeline.ingest(VideoFrame("s", index, index / 30, index / 30, 320, 240, jpeg.tobytes()))
    first = pipeline.build_context(current_timestamp=1.0)
    selected, duplicates = pipeline.metrics.selected_frames, pipeline.metrics.duplicate_frames
    pipeline.build_context(current_timestamp=1.0)
    assert pipeline.metrics.selected_frames == selected == len(first.frames)
    assert pipeline.metrics.duplicate_frames == duplicates
