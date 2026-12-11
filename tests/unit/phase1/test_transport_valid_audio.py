"""
TEST CASE: Accept one valid audio frame.
INPUT: 20 ms, 16 kHz, mono, 16-bit PCM payload with valid metadata.
EXPECTED OUTPUT: AudioFrame is returned with a 20 ms duration and no errors.
"""

import pytest

from src.common.config import Phase1Config
from src.common.contracts import Phase1Metrics
from src.phase1_ingestion.transport import TransportValidator


def test_valid_audio_frame_is_accepted() -> None:
    config = Phase1Config()
    frame = TransportValidator(config, Phase1Metrics()).validate_audio(
        session_id="s1", sequence_id=0, capture_timestamp=1.0, receive_timestamp=1.01,
        sample_rate=16000, channels=1, sample_width=2, payload=bytes(640),
    )
    assert frame.duration_ms == pytest.approx(20.0)
