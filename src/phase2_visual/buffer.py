"""Frame normalization and bounded visual ring buffer."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from src.common.config import Phase2Config
from src.common.contracts import Phase2Metrics, VideoFrame, VisualFrame


class VisualRingBuffer:
    """Decode, normalize, and retain a bounded time window of video frames."""

    def __init__(
        self,
        config: Phase2Config | None = None,
        metrics: Phase2Metrics | None = None,
    ) -> None:
        self.config = config or Phase2Config()
        self.metrics = metrics or Phase2Metrics()
        self._frames: deque[VisualFrame] = deque(maxlen=self.config.buffer_max_frames)

    def add(self, frame: VideoFrame) -> VisualFrame | None:
        """Normalize one encoded frame and append it if it is decodable."""

        self.metrics.received_frames += 1
        normalized = self._normalize(frame)
        if normalized is None:
            self.metrics.dropped_frames += 1
            self.metrics.corrupt_frames += 1
            return None

        if len(self._frames) == self.config.buffer_max_frames:
            self.metrics.dropped_frames += 1
        self._frames.append(normalized)
        self.metrics.buffer_peak_size = max(self.metrics.buffer_peak_size, len(self._frames))
        return normalized

    def snapshot(self, *, current_timestamp: float | None = None) -> tuple[VisualFrame, ...]:
        """Return recent frames, expiring frames outside the configured window."""

        if current_timestamp is not None:
            cutoff = current_timestamp - self.config.buffer_window_seconds
            while self._frames and self._frames[0].capture_timestamp < cutoff:
                self._frames.popleft()
                self.metrics.stale_frames += 1
                self.metrics.dropped_frames += 1
        return tuple(self._frames)

    def _normalize(self, frame: VideoFrame) -> VisualFrame | None:
        encoded = np.frombuffer(frame.payload, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            return None
        normalized = cv2.resize(
            image,
            (self.config.normalized_width, self.config.normalized_height),
            interpolation=cv2.INTER_AREA,
        )
        success, encoded_normalized = cv2.imencode(".jpg", normalized)
        if not success:
            return None
        return VisualFrame(
            session_id=frame.session_id,
            sequence_id=frame.sequence_id,
            capture_timestamp=frame.capture_timestamp,
            receive_timestamp=frame.receive_timestamp,
            width=self.config.normalized_width,
            height=self.config.normalized_height,
            payload=encoded_normalized.tobytes(),
            codec="jpeg",
        )

