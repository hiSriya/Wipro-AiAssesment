"""
TEST CASE: Detect speech start and end with hangover.
INPUT: Two loud speech frames followed by four silent frames.
EXPECTED OUTPUT: SpeechStarted, SpeechEnded, and exactly one Utterance event.
"""

import struct

from src.common.config import Phase1Config
from src.common.contracts import AudioFrame, SpeechEnded, SpeechStarted, Utterance
from src.phase1_ingestion.vad import EnergyVAD


def _frame(sequence: int, amplitude: int) -> AudioFrame:
    payload = struct.pack("<320h", *([amplitude] * 320))
    return AudioFrame("s1", sequence, sequence * 0.02, sequence * 0.02, 16000, 1, 2, payload)


def test_speech_boundaries_are_emitted() -> None:
    vad = EnergyVAD(Phase1Config(speech_end_silence_ms=60))
    output = []
    for sequence in range(6):
        output.extend(vad.feed(_frame(sequence, 3000 if sequence < 2 else 0)))
    assert isinstance(output[0], SpeechStarted)
    assert isinstance(output[-2], SpeechEnded)
    assert isinstance(output[-1], Utterance)
