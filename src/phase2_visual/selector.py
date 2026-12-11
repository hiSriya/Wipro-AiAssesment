"""Deterministic visual duplicate and change-aware candidate scoring."""

from __future__ import annotations

import cv2
import numpy as np

from src.common.config import Phase2Config
from src.common.contracts import (
    FrameScore,
    Phase2Metrics,
    ScoredVisualFrame,
    VisualFrame,
)


class VisualSelector:
    """Score buffered frames without a model or network call."""

    def __init__(
        self,
        config: Phase2Config | None = None,
        metrics: Phase2Metrics | None = None,
    ) -> None:
        self.config = config or Phase2Config()
        self.metrics = metrics or Phase2Metrics()

    def score_candidates(
        self,
        frames: tuple[VisualFrame, ...],
        *,
        conversation_state: str | None = None,
    ) -> tuple[ScoredVisualFrame, ...]:
        """Return non-duplicate frames ordered by source timestamp.

        ``conversation_state`` is accepted for API compatibility and is not
        used by the deterministic baseline.
        """

        del conversation_state
        if not frames:
            return ()

        candidates: list[ScoredVisualFrame] = []
        previous = frames[0]
        previous_hash = self._average_hash(previous)
        candidates.append(
            ScoredVisualFrame(
                frame=previous,
                score=FrameScore(previous.sequence_id, 0.5, ("initial_frame",)),
            )
        )

        for frame in frames[1:]:
            current_hash = self._average_hash(frame)
            hash_distance = self._hamming_distance(previous_hash, current_hash)
            change = self._change_score(previous, frame)
            if (
                hash_distance <= self.config.duplicate_hash_threshold
                and change < self.config.scene_change_threshold
            ):
                self.metrics.duplicate_frames += 1
                self.metrics.dropped_frames += 1
                previous_hash = current_hash
                continue

            reasons: list[str] = []
            score = change
            elapsed_ms = (frame.capture_timestamp - previous.capture_timestamp) * 1000
            if elapsed_ms >= self.config.minimum_spacing_ms:
                reasons.append("minimum_time_spacing")
                score += 0.1
            if change >= self.config.scene_change_threshold:
                reasons.append("scene_change")
                score += 0.6
            elif change > 0:
                reasons.append("motion")
                score += 0.3
            candidates.append(
                ScoredVisualFrame(
                    frame=frame,
                    score=FrameScore(frame.sequence_id, min(score, 1.0), tuple(reasons)),
                )
            )
            previous = frame
            previous_hash = current_hash
        return tuple(candidates)

    @staticmethod
    def _average_hash(frame: VisualFrame) -> np.ndarray:
        encoded = np.frombuffer(frame.payload, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return np.zeros((8, 8), dtype=np.uint8)
        resized = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
        return (resized >= resized.mean()).astype(np.uint8)

    @staticmethod
    def _hamming_distance(first: np.ndarray, second: np.ndarray) -> int:
        return int(np.count_nonzero(first != second))

    @staticmethod
    def _change_score(first: VisualFrame, second: VisualFrame) -> float:
        first_encoded = np.frombuffer(first.payload, dtype=np.uint8)
        second_encoded = np.frombuffer(second.payload, dtype=np.uint8)
        first_image = cv2.imdecode(first_encoded, cv2.IMREAD_GRAYSCALE)
        second_image = cv2.imdecode(second_encoded, cv2.IMREAD_GRAYSCALE)
        if first_image is None or second_image is None:
            return 0.0
        second_image = cv2.resize(
            second_image,
            (first_image.shape[1], first_image.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        difference = cv2.absdiff(first_image, second_image)
        return float(np.mean(difference) / 255.0)

