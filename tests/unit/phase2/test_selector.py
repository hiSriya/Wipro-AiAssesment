"""Tests Phase 2 duplicate detection and deterministic visual scoring.

Input: repeated static JPEG frames and frames with a meaningful pixel change.
Expected output: duplicates are dropped; changed frames remain candidates with
an explainable reason and a deterministic score.
"""

import cv2
import numpy as np

from src.common.config import Phase2Config
from src.common.contracts import VideoFrame
from src.phase2_visual.buffer import VisualRingBuffer
from src.phase2_visual.selector import VisualSelector


def _jpeg(value: int) -> bytes:
    image = np.full((32, 32, 3), value, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    return encoded.tobytes()


def _frames(values: list[int]) -> tuple:
    return tuple(
        VideoFrame(
            session_id="test",
            sequence_id=index,
            capture_timestamp=float(index),
            receive_timestamp=float(index),
            width=32,
            height=32,
            payload=_jpeg(value),
        )
        for index, value in enumerate(values)
    )


def _normalized(values: list[int]):
    buffer = VisualRingBuffer(Phase2Config(minimum_spacing_ms=0))
    for frame in _frames(values):
        buffer.add(frame)
    return buffer.snapshot()


def test_static_duplicate_frames_are_removed() -> None:
    metrics = None
    selector = VisualSelector(Phase2Config(duplicate_hash_threshold=64), metrics)

    candidates = selector.score_candidates(_normalized([10, 10, 10]))

    assert [item.frame.sequence_id for item in candidates] == [0]
    assert selector.metrics.duplicate_frames == 2


def test_scene_change_is_retained_with_reason() -> None:
    selector = VisualSelector(Phase2Config(duplicate_hash_threshold=0))

    candidates = selector.score_candidates(_normalized([0, 255]))

    assert [item.frame.sequence_id for item in candidates] == [0, 1]
    assert "scene_change" in candidates[1].score.reasons
    assert candidates[1].score.score > candidates[0].score.score


def test_time_spacing_reason_is_deterministic() -> None:
    selector = VisualSelector(
        Phase2Config(minimum_spacing_ms=500, duplicate_hash_threshold=0)
    )

    candidates = selector.score_candidates(_normalized([0, 255]))

    assert "minimum_time_spacing" in candidates[1].score.reasons
