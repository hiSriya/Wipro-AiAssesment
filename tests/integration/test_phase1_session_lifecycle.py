"""
TEST CASE: Run one complete Phase 1 session and close it cleanly.
INPUT: Six timestamped audio frames: two speech frames followed by silence.
EXPECTED OUTPUT: Speech events and one Utterance are emitted; session closes without hanging.
"""

import asyncio
import struct

from src.common.config import Phase1Config
from src.common.contracts import SpeechEnded, SpeechStarted, Utterance
from src.common.event_bus import QueueClosed
from src.phase1_ingestion.session import Phase1Session


def test_session_emits_events_and_closes() -> None:
    async def scenario() -> None:
        session = Phase1Session("s1", Phase1Config(speech_end_silence_ms=60))
        for sequence in range(6):
            await session.ingest_audio(
                sequence_id=sequence, capture_timestamp=sequence * 0.02,
                receive_timestamp=sequence * 0.02, sample_rate=16000,
                channels=1, sample_width=2,
                payload=struct.pack("<320h", *([3000 if sequence < 2 else 0] * 320)),
            )
        await session.close()
        events = []
        while True:
            try:
                events.append(await session.next_event())
            except QueueClosed:
                break
        assert any(isinstance(event, SpeechStarted) for event in events)
        assert any(isinstance(event, SpeechEnded) for event in events)
        assert any(isinstance(event, Utterance) for event in events)
        assert session.closed

    asyncio.run(scenario())
