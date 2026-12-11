"""Evaluate Phase 1 VAD on AVA-Speech audio only.

Input: official AVA-Speech CSV and matching WAV files named <video_id>.wav.
Output: AVA-only VAD metrics; no synthetic or local-device inputs are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.evaluate_phase1 import evaluate_audio
from src.phase1_ingestion.ava_speech import annotation_windows_ms, read_ava_speech_annotations, speech_intervals_ms


DEFAULT_ROOT = Path("data/external/ava_speech")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=Path("reports/metrics/phase1_ava_speech_evaluation.json"))
    parser.add_argument("--backend", choices=("energy", "silero"), default="energy")
    args = parser.parse_args()
    annotation_path = args.root / "annotations" / "ava_speech_labels_v1.csv"
    audio_dir = args.root / "audio"
    if not annotation_path.exists():
        raise SystemExit(f"AVA-Speech annotations not found: {annotation_path}. Run import_ava_speech first.")
    annotations = read_ava_speech_annotations(annotation_path)
    intervals = speech_intervals_ms(annotations)
    windows = annotation_windows_ms(annotations)
    fixtures = []
    missing_media = []
    for video_id, video_intervals in sorted(intervals.items()):
        wav_path = audio_dir / f"{video_id}.wav"
        if not wav_path.exists():
            missing_media.append(video_id)
            continue
        fixtures.append(
            evaluate_audio(
                wav_path,
                video_intervals,
                video_id,
                windows[video_id],
                backend=args.backend,
            )
        )
    if not fixtures:
        raise SystemExit(
            f"No AVA-Speech audio was found in {audio_dir}. Download/extract matching WAV files before evaluation."
        )
    totals = {key: sum(item[key] for item in fixtures) for key in (
        "true_positive_frames", "false_positive_frames", "false_negative_frames", "true_negative_frames")}
    tp, fp, fn, tn = (totals[key] for key in ("true_positive_frames", "false_positive_frames", "false_negative_frames", "true_negative_frames"))
    endpoint_values = [item["endpoint_timing_error_ms"] for item in fixtures if item["endpoint_timing_error_ms"] is not None]
    report = {
        "evaluation_type": "ava_speech_external_ground_truth_only",
        "backend": args.backend,
        "annotation_file": str(annotation_path),
        "evaluated_video_count": len(fixtures),
        "missing_audio_video_count": len(missing_media),
        "missing_audio_video_ids": missing_media,
        "aggregate_vad_metrics": {
            **totals,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "missed_speech_rate": fn / (tp + fn) if tp + fn else None,
            "mean_endpoint_timing_error_ms": sum(endpoint_values) / len(endpoint_values) if endpoint_values else None,
        },
        "fixtures": fixtures,
        "ground_truth": "AVA-Speech human-labelled interval annotations",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
