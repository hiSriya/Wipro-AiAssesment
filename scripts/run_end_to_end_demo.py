"""Run a visible Phase 1-4 demo from a video file and its audio.

Input: --video and --audio. A separate WAV is required because OpenCV reads
video frames but not the audio track. Output: live phase summaries and a JSON
report under reports/metrics/end_to_end_demo.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from io import BytesIO
from pathlib import Path

import cv2
import soundfile as sf

from scripts.evaluate_phase1 import evaluate_audio
from scripts.evaluate_phase2_video import evaluate
from src.adapters.kokoro_tts import KokoroTTS
from src.adapters.fakes import FakeTTS, ThreadedFakeVLM
from src.adapters.phase4_fakes import FakePlayback
from src.adapters.playback import SoundDevicePlayback, play_stream
from src.adapters.smol_vlm import SmolVLM
from src.adapters.whisper_asr import WhisperASR
from src.common.contracts import MultimodalRequest, VisualContext, VisualFrame
from src.phase3_inference.memory import ConversationMemory
from src.phase3_inference.orchestrator import Phase3Orchestrator
from src.phase4_barge_in.controller import BargeInController

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / "data" / "input" / "phase1" / "real_capture" / "webcam.mp4"
DEFAULT_AUDIO = ROOT / "data" / "input" / "phase1" / "real_capture" / "microphone.wav"
OUTPUT = ROOT / "reports" / "metrics" / "end_to_end_demo.json"


def phase1(audio: Path, manifest: Path | None) -> dict[str, object]:
    intervals: list[list[int]] = []
    if manifest and manifest.exists():
        intervals = json.loads(manifest.read_text(encoding="utf-8"))["expected_speech_intervals_ms"]
    result = evaluate_audio(audio, intervals, fixture_name=str(audio))
    if not intervals:
        for key in ("precision", "recall", "false_positive_rate", "missed_speech_rate", "endpoint_timing_error_ms"):
            result[key] = None
        result["ground_truth"] = "unavailable for this input"
    else:
        result["ground_truth"] = str(manifest)
    return result


def first_frame(video: Path) -> VisualFrame:
    capture = cv2.VideoCapture(str(video))
    success, image = capture.read()
    capture.release()
    if not success:
        raise RuntimeError(f"Could not read first frame from {video}")
    encoded_success, encoded = cv2.imencode(".jpg", image)
    if not encoded_success:
        raise RuntimeError("Could not encode first video frame")
    return VisualFrame("demo", 0, 0.0, 0.0, image.shape[1], image.shape[0], encoded.tobytes())


async def phase3(audio: Path, video: Path) -> dict[str, object]:
    memory = ConversationMemory()
    started = time.perf_counter()
    samples, sample_rate = sf.read(audio, dtype="float32")
    transcript = await WhisperASR().transcribe((samples, sample_rate))
    context = VisualContext((first_frame(video),), (), 256, 0, 0, {0: ("demo_frame",)})
    result = await Phase3Orchestrator(
        SmolVLM(),
        KokoroTTS(),
        memory,
    ).run(MultimodalRequest("demo", transcript or "Describe the input video.", context))
    return {
        "asr_transcript": transcript,
        "final_text": result.final_text,
        "audio_chunks": len(result.audio_chunks),
        "ttfab_ms": result.metrics.ttfab_ms,
        "total_response_ms": result.metrics.total_response_ms,
        "runtime_ms": (time.perf_counter() - started) * 1000,
        "backend": "real local ASR + SmolVLM + Kokoro TTS",
    }


async def phase4(real_playback: bool) -> dict[str, object]:
    """Interrupt a response that is actually streaming into playback."""
    playback = SoundDevicePlayback() if real_playback else FakePlayback()
    controller = BargeInController("demo", playback)
    cancel = controller.start_response()
    vlm = ThreadedFakeVLM(tuple(f"This is streamed sentence {i}. " for i in range(40)), step_s=0.02)
    audio_out: asyncio.Queue = asyncio.Queue(maxsize=8)
    generation = asyncio.create_task(
        Phase3Orchestrator(vlm, FakeTTS(delay_s=0.005)).run(
            MultimodalRequest("demo", "barge-in demo", None), cancel, audio_out=audio_out
        )
    )
    player = asyncio.create_task(play_stream(audio_out, playback, cancel))
    controller.register_task(generation)
    controller.register_task(player)
    await asyncio.sleep(0.2)  # let the response stream for a moment
    acknowledgement = await controller.handle_speech_started(1)
    await asyncio.sleep(0.1)
    if isinstance(playback, SoundDevicePlayback):
        playback.close()
    return {
        "acknowledgement_ms": acknowledgement.acknowledgement_ms,
        "generation_thread_stop_ms": (vlm.stopped_at - acknowledgement.detected_at) * 1000 if vlm.stopped_at else None,
        "generation_completed_anyway": vlm.completed,
        "target_ms": 150,
        "target_met": acknowledgement.acknowledgement_ms < 150,
        "playback_stops": playback.stop_count,
        "playback_flushes": playback.flush_count,
        "event_count": len(controller.events),
        "vlm_backend": "threaded fake (worker-thread generation, 20 ms/token)",
        "playback_backend": "sounddevice" if real_playback else "fake",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--real-playback", action="store_true", help="Use the real speaker via sounddevice")
    args = parser.parse_args()
    if not args.video.exists() or not args.audio.exists():
        raise SystemExit("Both --video and --audio must exist. OpenCV does not extract audio from video.")
    manifest = args.manifest or (args.audio.parent / "manifest.json")

    print("[Phase 1/4] Ingestion + VAD")
    p1 = phase1(args.audio, manifest if manifest.exists() else None)
    print(json.dumps({key: p1.get(key) for key in ("frames", "precision", "recall", "utterances")}, indent=2))
    print("[Phase 2/4] Visual buffering + token budget")
    p2 = evaluate(args.video, args.output.parent / "demo_phase2_visual.json")
    print(json.dumps({key: p2.get(key) for key in ("input_frame_count", "selected_frame_count", "frame_reduction_ratio", "estimated_token_cost", "semantic_precision", "semantic_recall")}, indent=2))
    print("[Phase 3/4] Pipelined VLM + TTS")
    p3 = asyncio.run(phase3(args.audio, args.video))
    print(json.dumps(p3, indent=2))
    print("[Phase 4/4] Barge-in cancellation")
    p4 = asyncio.run(phase4(args.real_playback))
    print(json.dumps(p4, indent=2))

    report = {
        "evaluation_type": "reproducible_end_to_end_demo",
        "input_video": str(args.video),
        "input_audio": str(args.audio),
        "phase1": p1,
        "phase2": p2,
        "phase3": p3,
        "phase4": p4,
        "limitations": [
            "Phase 1: offline WAV replay; no network WebSocket server; reconnect not measured.",
            "Phase 2: no human keyframe labels, so semantic retention is not measured.",
            "Phase 3: ttfab_ms here excludes the VAD endpoint wait; see scripts/benchmark_phase3.py "
            "for end-of-speech TTFAB. Visual-verbal accuracy is not evaluated.",
            "Phase 4: in-process fake VLM; excludes VAD confirmation and audio-device latency.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
