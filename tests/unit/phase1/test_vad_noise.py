"""
TEST CASE: Reject low-amplitude background noise.
INPUT: Ten 20 ms PCM frames at amplitude 500 with a 0.05 speech threshold.
EXPECTED OUTPUT: No speech or utterance events are emitted.
"""

import struct

from src.common.config import Phase1Config
from src.common.contracts import AudioFrame
from src.phase1_ingestion.vad import EnergyVAD


def test_low_amplitude_noise_is_ignored() -> None:
    payload = struct.pack("<320h", *([500] * 320))
    vad = EnergyVAD(Phase1Config(), speech_threshold=0.05)
    output = [
        event
        for sequence in range(10)
        for event in vad.feed(AudioFrame("s1", sequence, sequence * 0.02, sequence * 0.02, 16000, 1, 2, payload))
    ]
    assert output == []
