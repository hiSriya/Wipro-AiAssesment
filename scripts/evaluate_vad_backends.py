"""Compare EnergyVAD and SileroVAD on identical labelled audio inputs.

Input: Phase 1 synthetic manifests, local microphone capture, and available
AVA-Speech WAV/annotation pairs.
Output: separate JSON and text comparison reports. No backend is selected as
production automatically; the report provides measured evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.evaluate_phase1 import evaluate_audio
from src.phase1_ingestion.ava_speech import (
    annotation_windows_ms,
    read_ava_speech_annotations,
    speech_intervals_ms,
)


ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_ROOT = ROOT / "data" / "input" / "phase1"
AVA_ROOT = ROOT / "data" / "external" / "ava_speech"
JSON_OUTPUT = ROOT / "reports" / "metrics" / "phase1_vad_backend_comparison.json"
TEXT_OUTPUT = ROOT / "reports" / "phase1_vad_comparison.txt"
BACKENDS = ("energy", "silero")


def _aggregate(fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    totals = {
        key: sum(fixture[key] for fixture in fixtures)
        for key in (
            "true_positive_frames",
            "false_positive_frames",
            "false_negative_frames",
            "true_negative_frames",
        )
    }
    tp, fp, fn, tn = (totals[key] for key in totals)
    endpoint_values = [
        fixture["endpoint_timing_error_ms"]
        for fixture in fixtures
        if fixture["endpoint_timing_error_ms"] is not None
    ]
    return {
        **totals,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "missed_speech_rate": fn / (tp + fn) if tp + fn else None,
        "mean_endpoint_timing_error_ms": (
            sum(endpoint_values) / len(endpoint_values) if endpoint_values else None
        ),
        "utterances": sum(fixture["utterances"] for fixture in fixtures),
    }


def _evaluate_synthetic(backend: str) -> dict[str, Any]:
    fixtures: list[dict[str, Any]] = []
    for manifest_path in sorted((SYNTHETIC_ROOT / "manifests").glob("*.json")):
        wav_path = SYNTHETIC_ROOT / "audio" / f"{manifest_path.stem}.wav"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fixtures.append(
            evaluate_audio(
                wav_path,
                manifest["expected_speech_intervals_ms"],
                fixture_name=manifest_path.stem,
                backend=backend,
            )
        )
    return {"fixtures": fixtures, "aggregate": _aggregate(fixtures)}


def _evaluate_local_capture(backend: str) -> dict[str, Any]:
    root = SYNTHETIC_ROOT / "real_capture"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    fixture = evaluate_audio(
        root / "microphone.wav",
        manifest["expected_speech_intervals_ms"],
        fixture_name="microphone.wav",
        backend=backend,
    )
    return {"fixtures": [fixture], "aggregate": _aggregate([fixture])}


def _evaluate_ava(backend: str) -> dict[str, Any]:
    annotation_path = AVA_ROOT / "annotations" / "ava_speech_labels_v1.csv"
    annotations = read_ava_speech_annotations(annotation_path)
    intervals = speech_intervals_ms(annotations)
    windows = annotation_windows_ms(annotations)
    fixtures: list[dict[str, Any]] = []
    missing = 0
    for video_id, video_intervals in sorted(intervals.items()):
        wav_path = AVA_ROOT / "audio" / f"{video_id}.wav"
        if not wav_path.exists():
            missing += 1
            continue
        fixtures.append(
            evaluate_audio(
                wav_path,
                video_intervals,
                fixture_name=video_id,
                evaluation_window_ms=windows[video_id],
                backend=backend,
            )
        )
    return {
        "evaluated_video_count": len(fixtures),
        "missing_audio_video_count": missing,
        "fixtures": fixtures,
        "aggregate": _aggregate(fixtures) if fixtures else None,
    }


def evaluate_all() -> dict[str, Any]:
    report: dict[str, Any] = {
        "evaluation_type": "phase1_vad_backend_comparison",
        "backends": {},
    }
    for backend in BACKENDS:
        report["backends"][backend] = {
            "synthetic": _evaluate_synthetic(backend),
            "local_capture": _evaluate_local_capture(backend),
            "ava_speech": _evaluate_ava(backend),
        }
    JSON_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "PHASE 1 VAD BACKEND COMPARISON",
        "===============================",
        "",
    ]
    for backend in BACKENDS:
        lines.append(f"{backend.upper()}")
        lines.append("-" * len(backend))
        for dataset in ("synthetic", "local_capture", "ava_speech"):
            aggregate = report["backends"][backend][dataset]["aggregate"]
            lines.append(
                f"{dataset}: precision={aggregate['precision'] if aggregate else None}, "
                f"recall={aggregate['recall'] if aggregate else None}, "
                f"FPR={aggregate['false_positive_rate'] if aggregate else None}, "
                f"missed={aggregate['missed_speech_rate'] if aggregate else None}, "
                f"endpoint_ms={aggregate['mean_endpoint_timing_error_ms'] if aggregate else None}"
            )
        lines.append("")
    lines.append("JSON report: reports/metrics/phase1_vad_backend_comparison.json")
    TEXT_OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_all(), indent=2))
