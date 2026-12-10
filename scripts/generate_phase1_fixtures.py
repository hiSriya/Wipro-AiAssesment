"""Generate small, deterministic PCM fixtures for Phase 1.

Input: no external data; optional output directory argument.
Output: WAV files and JSON manifests under data/input/phase1/.
These fixtures validate the pipeline mechanics; use AVA-Speech/MUSAN for
realistic evaluation after the local pipeline is stable.
"""

from __future__ import annotations

import json
import math
import random
import wave
from pathlib import Path


SAMPLE_RATE = 16_000
FRAME_MS = 20


def write_wav(path: Path, samples: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(b"".join(int(sample).to_bytes(2, "little", signed=True) for sample in samples))


def signal(duration_s: float, speech: tuple[float, float] | None = None, noise: int = 0) -> list[int]:
    samples: list[int] = []
    randomizer = random.Random(7)
    for index in range(int(duration_s * SAMPLE_RATE)):
        timestamp = index / SAMPLE_RATE
        in_speech = speech is not None and speech[0] <= timestamp < speech[1]
        tone = int(5000 * math.sin(2 * math.pi * 220 * timestamp)) if in_speech else 0
        samples.append(max(-32768, min(32767, tone + randomizer.randint(-noise, noise))))
    return samples


def main() -> None:
    root = Path("data/input/phase1")
    audio = root / "audio"
    manifests = root / "manifests"
    cases = {
        "normal_utterance": (signal(3.0, (1.0, 2.2)), [(1000, 2200)]),
        "silence": (signal(2.0), []),
        "noise": (signal(2.0, noise=700), []),
        "speech_with_noise": (signal(3.0, (0.8, 2.4), noise=700), [(800, 2400)]),
    }
    for name, (samples, intervals) in cases.items():
        write_wav(audio / f"{name}.wav", samples)
        (manifests / f"{name}.json").parent.mkdir(parents=True, exist_ok=True)
        (manifests / f"{name}.json").write_text(
            json.dumps({"sample_rate": SAMPLE_RATE, "frame_ms": FRAME_MS, "expected_speech_intervals_ms": intervals}, indent=2),
            encoding="utf-8",
        )
    print(f"Generated {len(cases)} Phase 1 fixtures in {root}")


if __name__ == "__main__":
    main()
