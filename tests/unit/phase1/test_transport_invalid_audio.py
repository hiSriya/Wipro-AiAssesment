"""
TEST CASE: Reject an audio frame with the wrong payload size.
INPUT: Valid metadata but a payload containing only the bytes for the text "bad".
EXPECTED OUTPUT: FrameValidationError is raised and no frame is accepted.
"""

import pytest

from src.common.config import Phase1Config
from src.phase1_ingestion.transport import FrameValidationError, TransportValidator


def test_invalid_audio_size_is_rejected() -> None:
    with pytest.raises(FrameValidationError, match="audio frame"):
        TransportValidator(Phase1Config()).validate_audio(
            session_id="s1", sequence_id=0, capture_timestamp=0, receive_timestamp=0,
            sample_rate=16000, channels=1, sample_width=2, payload=b"bad",
        )
