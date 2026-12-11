"""
TEST CASE: Track missing, duplicate, and out-of-order audio frames.
INPUT: Sequence IDs 0, 2, 2, and 1.
EXPECTED OUTPUT: One dropped frame, one duplicate, and one out-of-order frame are counted.
"""

from src.common.config import Phase1Config
from src.common.contracts import Phase1Metrics
from src.phase1_ingestion.transport import TransportValidator


def test_sequence_anomalies_are_counted() -> None:
    validator = TransportValidator(Phase1Config(), Phase1Metrics())
    arguments = dict(
        session_id="s1", capture_timestamp=0, receive_timestamp=0,
        sample_rate=16000, channels=1, sample_width=2, payload=bytes(640),
    )
    for sequence_id in (0, 2, 2, 1):
        validator.validate_audio(sequence_id=sequence_id, **arguments)
    assert validator.metrics.dropped_audio_frames == 1
    assert validator.metrics.duplicate_frames == 1
    assert validator.metrics.out_of_order_frames == 1
