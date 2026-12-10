"""Replay a generated WAV fixture as 20 ms live-like audio frames.

Input: a WAV file under data/input/phase1/audio/.
Output: detected Phase 1 events and a compact metrics summary.
"""

from __future__ import annotations

import argparse
import asyncio
import wave
from pathlib import Path

from src.common.config import Phase1Config
from src.common.event_bus import QueueClosed
from src.phase1_ingestion.session import Phase1Session


async def replay(path: Path) -> None:
    session = Phase1Session(path.stem, Phase1Config(speech_end_silence_ms=500))
    with wave.open(str(path), "rb") as wav:
        assert wav.getframerate() == 16_000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        sequence = 0
        while payload := wav.readframes(320):
            await session.ingest_audio(
                sequence_id=sequence,
                capture_timestamp=sequence * 0.02,
                receive_timestamp=sequence * 0.02,
                sample_rate=16_000,
                channels=1,
                sample_width=2,
                payload=payload,
            )
            sequence += 1
    await session.close()
    events = []
    while True:
        try:
            events.append(await session.next_event())
        except QueueClosed:
            break
    print(f"{path.name}: {len(events)} events; utterances={session.metrics.utterances}; speech_started={session.metrics.speech_started}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    asyncio.run(replay(args.fixture))


if __name__ == "__main__":
    main()
