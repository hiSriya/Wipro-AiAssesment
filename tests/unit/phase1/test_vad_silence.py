"""
TEST CASE: Ignore continuous silence.
INPUT: Ten 20 ms PCM frames with zero amplitude.
EXPECTED OUTPUT: No SpeechStarted, SpeechEnded, or Utterance events are emitted.
"""

import struct

from src.common.config import Phase1Config
from src.common.contracts import AudioFrame
from src.phase1_ingestion.vad import EnergyVAD


def test_silence_does_not_create_utterance() -> None:
    payload = struct.pack("<320h", *([0] * 320))
    vad = EnergyVAD(Phase1Config())
    output = [
        event
        for sequence in range(10)
        for event in vad.feed(AudioFrame("s1", sequence, sequence * 0.02, sequence * 0.02, 16000, 1, 2, payload))
    ]
    assert output == []
