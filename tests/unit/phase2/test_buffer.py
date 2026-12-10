"""Tests Phase 2 frame normalization and bounded buffering.

Input: encoded JPEG VideoFrame values, a corrupt payload, and frames outside
the configured time/capacity limits.
Expected output: valid frames are normalized and retained; corrupt, stale, and
capacity-evicted frames are counted without stopping the buffer.
"""

import cv2
import numpy as np

from src.common.config import Phase2Config
from src.common.contracts import VideoFrame
from src.phase2_visual.buffer import VisualRingBuffer


def _jpeg(value: int) -> bytes:
    image = np.full((8, 8, 3), value, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    return encoded.tobytes()


def _video(sequence_id: int, timestamp: float, payload: bytes | None = None) -> VideoFrame:
    return VideoFrame(
        session_id="test",
        sequence_id=sequence_id,
        capture_timestamp=timestamp,
        receive_timestamp=timestamp + 0.01,
        width=8,
        height=8,
        payload=_jpeg(sequence_id) if payload is None else payload,
    )


def test_valid_frame_is_decoded_and_normalized() -> None:
    buffer = VisualRingBuffer(Phase2Config(normalized_width=4, normalized_height=3))

    result = buffer.add(_video(1, 1.0))

    assert result is not None
    assert (result.width, result.height) == (4, 3)
    assert buffer.snapshot() == (result,)


def test_corrupt_frame_is_dropped_without_exception() -> None:
    buffer = VisualRingBuffer()

    result = buffer.add(_video(1, 1.0, b"not-an-image"))

    assert result is None
    assert buffer.snapshot() == ()
    assert buffer.metrics.corrupt_frames == 1
    assert buffer.metrics.dropped_frames == 1


def test_capacity_is_bounded_and_oldest_frame_is_evicted() -> None:
    buffer = VisualRingBuffer(Phase2Config(buffer_max_frames=2))

    buffer.add(_video(1, 1.0))
    buffer.add(_video(2, 2.0))
    buffer.add(_video(3, 3.0))

    assert [frame.sequence_id for frame in buffer.snapshot()] == [2, 3]
    assert buffer.metrics.buffer_peak_size == 2
    assert buffer.metrics.dropped_frames == 1


def test_stale_frames_expire_from_snapshot() -> None:
    buffer = VisualRingBuffer(Phase2Config(buffer_window_seconds=2.0))
    buffer.add(_video(1, 1.0))
    buffer.add(_video(2, 3.0))

    result = buffer.snapshot(current_timestamp=4.0)

    assert [frame.sequence_id for frame in result] == [2]
    assert buffer.metrics.stale_frames == 1
