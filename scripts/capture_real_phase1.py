"""Capture real microphone and webcam input for Phase 1 evaluation.

Input: local microphone and camera 0.
Output: WAV audio, MP4 webcam video, and a manifest with the instructed
speech intervals. This requires local device permission.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import wave
from pathlib import Path

import cv2
import numpy as np
import sounddevice as sd


SAMPLE_RATE = 16_000
BLOCK_SIZE = 320
DURATION_SECONDS = 12
EXPECTED_INTERVALS_MS = [[2000, 5000], [7000, 10000]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/input/phase1/real_capture"))
    parser.add_argument("--duration", type=int, default=DURATION_SECONDS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    audio_blocks: list[np.ndarray] = []
    audio_lock = threading.Lock()

    def audio_callback(indata: np.ndarray, frames: int, callback_time: object, status: object) -> None:
        del frames, callback_time
        if status:
            print(f"audio_status={status}")
        with audio_lock:
            audio_blocks.append(indata.copy())

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError("camera 0 could not be opened")
    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = 30.0
    writer = cv2.VideoWriter(str(args.output / "webcam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        camera.release()
        raise RuntimeError("could not open webcam video writer")

    print("Capture starting. Follow this protocol:")
    print("0-2s silence | 2-5s speak | 5-7s silence | 7-10s speak | 10-12s silence")
    started = time.monotonic()
    with sd.InputStream(
        samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE, channels=1,
        dtype="int16", callback=audio_callback,
    ):
        video_frames = 0
        while time.monotonic() - started < args.duration:
            ok, frame = camera.read()
            if ok:
                writer.write(frame)
                video_frames += 1
            time.sleep(1 / fps)
    camera.release()
    writer.release()

    with audio_lock:
        audio = np.concatenate(audio_blocks, axis=0) if audio_blocks else np.empty((0, 1), dtype=np.int16)
    with wave.open(str(args.output / "microphone.wav"), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(audio.astype(np.int16).tobytes())
    (args.output / "manifest.json").write_text(json.dumps({
        "sample_rate": SAMPLE_RATE,
        "frame_ms": 20,
        "duration_seconds": args.duration,
        "expected_speech_intervals_ms": EXPECTED_INTERVALS_MS,
        "audio_frames": len(audio) // BLOCK_SIZE,
        "video_frames": video_frames,
        "camera_index": 0,
        "source": "local microphone and webcam",
    }, indent=2), encoding="utf-8")
    print(f"Saved real capture to {args.output}")


if __name__ == "__main__":
    main()
