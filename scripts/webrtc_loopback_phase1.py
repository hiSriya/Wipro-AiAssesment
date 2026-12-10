"""Replay the real microphone/webcam capture through an aiortc loopback.

Input: data/input/phase1/real_capture/microphone.wav and webcam.mp4.
Output: receiver-side audio/video frame counts, decoded-format observations,
Phase 1 VAD events, and reports/metrics/phase1_webrtc_loopback.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import wave
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from aiortc import AudioStreamTrack, RTCPeerConnection, VideoStreamTrack
from aiortc.mediastreams import MediaStreamError
from av.audio.resampler import AudioResampler
from av.video.frame import VideoFrame

from src.common.config import Phase1Config
from src.common.contracts import SpeechEnded, SpeechStarted, Utterance
from src.phase1_ingestion.session import Phase1Session


class FileAudioTrack(AudioStreamTrack):
    kind = "audio"

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.wav = wave.open(str(path), "rb")
        self.sequence = 0

    async def recv(self) -> av.AudioFrame:
        payload = self.wav.readframes(320)
        if not payload:
            self.wav.close()
            raise MediaStreamError
        array = np.frombuffer(payload, dtype=np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(array, format="s16", layout="mono")
        frame.sample_rate = 16_000
        frame.pts = self.sequence * 320
        frame.time_base = Fraction(1, 16_000)
        self.sequence += 1
        await asyncio.sleep(0.02)
        return frame


class FileVideoTrack(VideoStreamTrack):
    def __init__(self, path: Path) -> None:
        super().__init__()
        self.capture = cv2.VideoCapture(str(path))
        self.sequence = 0

    async def recv(self) -> VideoFrame:
        ok, frame_array = self.capture.read()
        if not ok:
            self.capture.release()
            raise MediaStreamError
        frame = VideoFrame.from_ndarray(frame_array, format="bgr24")
        frame.pts = self.sequence
        frame.time_base = Fraction(1, 30)
        self.sequence += 1
        await asyncio.sleep(1 / 30)
        return frame


async def run(root: Path, output: Path) -> None:
    sender = RTCPeerConnection()
    receiver = RTCPeerConnection()
    session = Phase1Session("webrtc-loopback", Phase1Config(speech_end_silence_ms=500))
    observations = {"audio_frames": 0, "video_frames": 0, "audio_sample_rates": [], "video_sizes": [], "errors": []}
    consumer_tasks: list[asyncio.Task[None]] = []
    audio_buffer = bytearray()

    async def consume_audio(track: object) -> None:
        resampler = AudioResampler(format="s16", layout="mono", rate=16_000)
        try:
            while True:
                frame = await track.recv()  # type: ignore[attr-defined]
                observations["audio_frames"] += 1
                observations["audio_sample_rates"].append(frame.sample_rate)
                for output_frame in resampler.resample(frame):
                    audio_buffer.extend(output_frame.to_ndarray().astype(np.int16).tobytes())
                    while len(audio_buffer) >= 640:
                        payload = bytes(audio_buffer[:640])
                        del audio_buffer[:640]
                        sequence = session.metrics.received_audio_frames
                        await session.ingest_audio(
                            sequence_id=sequence, capture_timestamp=sequence * 0.02,
                            receive_timestamp=sequence * 0.02, sample_rate=16_000,
                            channels=1, sample_width=2, payload=payload,
                        )
        except MediaStreamError:
            return
        except Exception as error:
            observations["errors"].append(f"audio: {error}")

    async def consume_video(track: object) -> None:
        try:
            while True:
                frame = await track.recv()  # type: ignore[attr-defined]
                observations["video_frames"] += 1
                observations["video_sizes"].append([frame.width, frame.height])
        except MediaStreamError:
            return
        except Exception as error:
            observations["errors"].append(f"video: {error}")

    @receiver.on("track")
    def on_track(track: object) -> None:
        if track.kind == "audio":
            consumer_tasks.append(asyncio.create_task(consume_audio(track)))
        elif track.kind == "video":
            consumer_tasks.append(asyncio.create_task(consume_video(track)))

    sender.addTrack(FileAudioTrack(root / "microphone.wav"))
    sender.addTrack(FileVideoTrack(root / "webcam.mp4"))
    offer = await sender.createOffer()
    await sender.setLocalDescription(offer)
    await receiver.setRemoteDescription(sender.localDescription)
    answer = await receiver.createAnswer()
    await receiver.setLocalDescription(answer)
    await sender.setRemoteDescription(receiver.localDescription)
    await asyncio.sleep(15)
    for task in consumer_tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*consumer_tasks, return_exceptions=True)
    await session.close()
    events = []
    while True:
        try:
            events.append(await session.next_event())
        except Exception:
            break
    report = {
        "evaluation_type": "real_device_webrtc_loopback",
        "connection_state": receiver.connectionState,
        "observations": observations,
        "speech_started": sum(isinstance(event, SpeechStarted) for event in events),
        "speech_ended": sum(isinstance(event, SpeechEnded) for event in events),
        "utterances": sum(isinstance(event, Utterance) for event in events),
        "phase1_metrics": session.metrics.__dict__ if hasattr(session.metrics, "__dict__") else {
            "received_audio_frames": session.metrics.received_audio_frames,
            "received_video_frames": session.metrics.received_video_frames,
            "transport_errors": session.metrics.transport_errors,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    await sender.close()
    await receiver.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/input/phase1/real_capture"))
    parser.add_argument("--output", type=Path, default=Path("reports/metrics/phase1_webrtc_loopback.json"))
    args = parser.parse_args()
    asyncio.run(run(args.root, args.output))


if __name__ == "__main__":
    main()
