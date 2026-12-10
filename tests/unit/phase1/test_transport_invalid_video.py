"""
TEST CASE: Reject an empty video payload.
INPUT: Positive video dimensions with an empty JPEG payload.
EXPECTED OUTPUT: FrameValidationError is raised and no video frame is accepted.
"""

import pytest

from src.common.config import Phase1Config
from src.phase1_ingestion.transport import FrameValidationError, TransportValidator


def test_empty_video_payload_is_rejected() -> None:
    with pytest.raises(FrameValidationError, match="video payload"):
        TransportValidator(Phase1Config()).validate_video(
            session_id="s1", sequence_id=0, capture_timestamp=0, receive_timestamp=0,
            width=640, height=480, payload=b"",
        )
