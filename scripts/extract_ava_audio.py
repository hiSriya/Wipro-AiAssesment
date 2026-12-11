"""Extract 16 kHz mono WAV from an AVA paired media file.

Input: AVA .mp4/.mkv containing an audio stream.
Output: data/external/ava_speech/audio/<video_id>.wav for AVA-only evaluation.
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import av


def extract(media_path: Path, output_path: Path) -> None:
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16_000)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(media_path)) as container, wave.open(str(output_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        audio_stream = next((stream for stream in container.streams if stream.type == "audio"), None)
        if audio_stream is None:
            raise RuntimeError(f"No audio stream found in {media_path}")
        for frame in container.decode(audio_stream):
            for converted in resampler.resample(frame):
                wav.writeframes(converted.to_ndarray().tobytes())
        for converted in resampler.resample(None):
            wav.writeframes(converted.to_ndarray().tobytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("media", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path("data/external/ava_speech/audio") / f"{args.media.stem}.wav"
    extract(args.media, output)
    print(f"Extracted {output}")


if __name__ == "__main__":
    main()
