"""Tests DINOv2 selector logic with deterministic fake embeddings.

Input: visual frames and injected embeddings; no model download is used.
Expected output: near-identical embeddings are deduplicated and changed
embeddings are retained with an explainable embedding-change reason.
"""

import cv2
import numpy as np

from src.common.config import Phase2Config
from src.common.contracts import VideoFrame, VisualFrame
from src.phase2_visual.embedding_selector import DinoV2Selector


def _frame(sequence_id: int) -> VideoFrame:
    image = np.full((8, 8, 3), sequence_id, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    return VideoFrame("test", sequence_id, float(sequence_id), float(sequence_id), 8, 8, encoded.tobytes())


def test_embedding_selector_deduplicates_and_retains_change() -> None:
    values = {0: np.array([1.0, 0.0]), 1: np.array([1.0, 0.0]), 2: np.array([0.0, 1.0])}
    selector = DinoV2Selector(
        Phase2Config(visual_backend="dinov2", embedding_similarity_threshold=0.98),
        embedder=lambda frame: values[frame.sequence_id],
    )
    frames = tuple(
        VisualFrame(
            "test", index, float(index), float(index), 8, 8, b"frame"
        )
        for index in range(3)
    )

    candidates = selector.score_candidates(frames)

    assert [candidate.frame.sequence_id for candidate in candidates] == [0, 2]
    assert "embedding_change" in candidates[1].score.reasons
    assert selector.metrics.duplicate_frames == 1
