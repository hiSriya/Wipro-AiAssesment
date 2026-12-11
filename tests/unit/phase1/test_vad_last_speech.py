"""Utterances carry the time the user actually stopped speaking.

Input: 3 speech frames then silence, 60 ms end-of-speech wait.
Expected: last_speech_timestamp is the end of the last speech frame (0.06 s),
earlier than end_timestamp, which includes the silence wait.
"""

import struct

from src.common.config import Phase1Config
from src.common.contracts import AudioFrame, Utterance
from src.phase1_ingestion.vad import EnergyVAD


def _frame(index: int, amplitude: int) -> AudioFrame:
    payload = struct.pack("<320h", *([amplitude] * 320))
    return AudioFrame("s", index, index * 0.02, index * 0.02, 16_000, 1, 2, payload)


def test_utterance_reports_end_of_speech_separately_from_endpoint() -> None:
    vad = EnergyVAD(Phase1Config(speech_end_silence_ms=60))
    events = []
    for index in range(10):
        events += vad.feed(_frame(index, 3000 if index < 3 else 0))
    utterance = next(event for event in events if isinstance(event, Utterance))
    assert abs(utterance.last_speech_timestamp - 0.06) < 1e-9
    assert utterance.end_timestamp - utterance.last_speech_timestamp >= 0.06 - 1e-9
