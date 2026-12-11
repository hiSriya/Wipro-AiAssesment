"""Phase 1 session video queue under sustained load.

Input: 100 valid video frames with a 16-frame queue and a consumer.
Expected: the oldest frames are evicted (freshest kept), overflow is counted,
and next_video() returns the queued frames in order.
"""

import asyncio

import cv2
import numpy as np

from src.phase1_ingestion.session import Phase1Session


def test_video_queue_keeps_freshest_frames_and_is_consumable() -> None:
    async def run():
        session = Phase1Session("s1")
        ok, jpeg = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
        assert ok
        for index in range(100):
            await session.ingest_video(
                sequence_id=index, capture_timestamp=index / 30, receive_timestamp=index / 30,
                width=8, height=8, payload=jpeg.tobytes(),
            )
        first = await session.next_video()
        return session, first

    session, first = asyncio.run(run())
    assert first.sequence_id == 100 - session.config.video_queue_size
    assert session.metrics.dropped_video_frames == 100 - session.config.video_queue_size
