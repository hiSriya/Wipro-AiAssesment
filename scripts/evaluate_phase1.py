"""Evaluate Phase 1 against the generated labelled fixtures.

Input: WAV files and JSON speech intervals under data/input/phase1.
Output: frame-level VAD metrics, endpoint timing, transport anomaly metrics,
and a JSON report under reports/metrics/phase1_evaluation.json.

This is a provisional evaluation because the fixtures are synthetic and do
not represent real microphones, webcams, or network conditions.
"""

from __future__ import annotations

import asyncio
import json
import struct
import wave
import argparse
from pathlib import Path
from typing import Any

from src.common.config import Phase1Config
from src.common.contracts import AudioFrame, Phase1Metrics, SpeechEnded, SpeechStarted, Utterance
from src.phase1_ingestion.session import Phase1Session
from src.phase1_ingestion.transport import TransportValidator
from src.phase1_ingestion.vad import VADDecision
from src.phase1_ingestion.vad_factory import create_vad


ROOT = Path("data/input/phase1")
OUTPUT = Path("reports/metrics/phase1_evaluation.json")


def frame_from_payload(sequence: int, payload: bytes) -> AudioFrame:
    timestamp = sequence * 0.02
    return AudioFrame("evaluation", sequence, timestamp, timestamp, 16_000, 1, 2, payload)


def overlap_ms(frame_start: float, frame_end: float, interval: list[int]) -> float:
    start = max(frame_start * 1000, interval[0])
    end = min(frame_end * 1000, interval[1])
    return max(0.0, end - start)


def evaluate_audio(
    wav_path: Path,
    intervals: list[list[int]],
    fixture_name: str | None = None,
    evaluation_window_ms: list[int] | None = None,
    backend: str = "energy",
) -> dict[str, Any]:
    config = Phase1Config(speech_end_silence_ms=500, vad_backend=backend)
    vad = create_vad(config, Phase1Metrics())
    true_positive = false_positive = false_negative = true_negative = 0
    events: list[Any] = []
    with wave.open(str(wav_path), "rb") as wav:
        sequence = 0
        while payload := wav.readframes(320):
            frame = frame_from_payload(sequence, payload)
            frame_start_ms = sequence * 20
            if evaluation_window_ms and frame_start_ms + 20 <= evaluation_window_ms[0]:
                sequence += 1
                continue
            if evaluation_window_ms and frame_start_ms >= evaluation_window_ms[1]:
                break
            frame_start = sequence * 0.02
            frame_end = frame_start + frame.duration_ms / 1000
            is_truth = any(overlap_ms(frame_start, frame_end, interval) >= frame.duration_ms / 2 for interval in intervals)
            if backend == "energy":
                decision = vad.decide(frame)  # type: ignore[attr-defined]
                events.extend(vad.feed(frame))
            else:
                events.extend(vad.feed(frame))
                decision = VADDecision(vad.is_speech, 0.0)  # type: ignore[attr-defined]
            if decision.is_speech and is_truth:
                true_positive += 1
            elif decision.is_speech:
                false_positive += 1
            elif is_truth:
                false_negative += 1
            else:
                true_negative += 1
            sequence += 1
        events.extend(vad.finalize())

    starts = [event.timestamp * 1000 for event in events if isinstance(event, SpeechStarted)]
    ends = [event.timestamp * 1000 for event in events if isinstance(event, SpeechEnded)]
    expected_start = intervals[0][0] if intervals else None
    expected_end = intervals[-1][1] if intervals else None
    endpoint_errors = []
    if expected_start is not None and starts:
        endpoint_errors.append(abs(starts[0] - expected_start))
    if expected_end is not None and ends:
        endpoint_errors.append(abs(ends[-1] - expected_end))
    return {
        "fixture": fixture_name or wav_path.name,
        "backend": backend,
        "frames": sequence,
        "true_positive_frames": true_positive,
        "false_positive_frames": false_positive,
        "false_negative_frames": false_negative,
        "true_negative_frames": true_negative,
        "precision": true_positive / (true_positive + false_positive) if true_positive + false_positive else None,
        "recall": true_positive / (true_positive + false_negative) if true_positive + false_negative else None,
        "false_positive_rate": false_positive / (false_positive + true_negative) if false_positive + true_negative else None,
        "missed_speech_rate": false_negative / (true_positive + false_negative) if true_positive + false_negative else None,
        "endpoint_timing_error_ms": sum(endpoint_errors) / len(endpoint_errors) if endpoint_errors else None,
        "utterances": sum(isinstance(event, Utterance) for event in events),
    }


def evaluate_fixture(wav_path: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    intervals: list[list[int]] = manifest["expected_speech_intervals_ms"]
    return evaluate_audio(wav_path, intervals)


def evaluate_transport() -> dict[str, Any]:
    validator = TransportValidator(Phase1Config(), Phase1Metrics())
    payload = bytes(640)
    for sequence_id in (0, 2, 2, 1):
        validator.validate_audio(
            session_id="transport-evaluation", sequence_id=sequence_id,
            capture_timestamp=0, receive_timestamp=0, sample_rate=16_000,
            channels=1, sample_width=2, payload=payload,
        )
    return {
        "dropped_frame_count": validator.metrics.dropped_audio_frames,
        "duplicate_frame_count": validator.metrics.duplicate_frames,
        "out_of_order_frame_count": validator.metrics.out_of_order_frames,
    }


async def evaluate_queue_pressure() -> dict[str, int]:
    session = Phase1Session("queue-evaluation")
    for sequence_id in range(session.config.video_queue_size + 1):
        await session.ingest_video(
            sequence_id=sequence_id, capture_timestamp=0, receive_timestamp=0,
            width=640, height=480, payload=b"jpeg",
        )
    return {
        "queue_overflow_count": session.metrics.queue_overflows,
        "dropped_video_frame_count": session.metrics.dropped_video_frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    root = args.root
    fixtures = []
    manifests = [root / "manifest.json"] if (root / "manifest.json").exists() else sorted((root / "manifests").glob("*.json"))
    for manifest_path in manifests:
        wav_path = root / "microphone.wav" if (root / "microphone.wav").exists() else root / "audio" / f"{manifest_path.stem}.wav"
        fixtures.append(evaluate_fixture(wav_path, manifest_path))
    totals = {
        key: sum(fixture[key] for fixture in fixtures)
        for key in ("true_positive_frames", "false_positive_frames", "false_negative_frames", "true_negative_frames")
    }
    endpoint_values = [fixture["endpoint_timing_error_ms"] for fixture in fixtures if fixture["endpoint_timing_error_ms"] is not None]
    aggregate = {
        **totals,
        "precision": totals["true_positive_frames"] / (totals["true_positive_frames"] + totals["false_positive_frames"]),
        "recall": totals["true_positive_frames"] / (totals["true_positive_frames"] + totals["false_negative_frames"]),
        "false_positive_rate": totals["false_positive_frames"] / (totals["false_positive_frames"] + totals["true_negative_frames"]),
        "missed_speech_rate": totals["false_negative_frames"] / (totals["true_positive_frames"] + totals["false_negative_frames"]),
        "mean_endpoint_timing_error_ms": sum(endpoint_values) / len(endpoint_values),
    }
    report = {
        "evaluation_type": "synthetic_fixture_provisional",
        "fixtures": fixtures,
        "aggregate_vad_metrics": aggregate,
        "transport_anomaly_metrics": evaluate_transport(),
        "queue_metrics": asyncio.run(evaluate_queue_pressure()),
        "reconnect_success": "not_measured",
        "real_audio_video_evaluation": "completed_controlled_capture" if (root / "microphone.wav").exists() else "pending",
    }
    report["evaluation_type"] = "real_device_controlled_capture" if (root / "microphone.wav").exists() else "synthetic_fixture_provisional"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
