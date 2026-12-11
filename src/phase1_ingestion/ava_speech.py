"""AVA-Speech annotation import helpers.

Input: the official AVA-Speech CSV annotation file.
Output: validated per-video speech intervals suitable for Phase 1 VAD evaluation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


AVA_LABELS = {"NO_SPEECH", "CLEAN_SPEECH", "SPEECH_WITH_MUSIC", "SPEECH_WITH_NOISE"}
SPEECH_LABELS = {"CLEAN_SPEECH", "SPEECH_WITH_MUSIC", "SPEECH_WITH_NOISE"}


@dataclass(frozen=True)
class AvaSpeechInterval:
    video_id: str
    start_seconds: float
    end_seconds: float
    label: str

    @property
    def is_speech(self) -> bool:
        return self.label in SPEECH_LABELS


def read_ava_speech_annotations(path: Path) -> list[AvaSpeechInterval]:
    """Read and validate AVA-Speech rows, accepting the official headerless CSV."""
    intervals: list[AvaSpeechInterval] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        for line_number, row in enumerate(reader, start=1):
            if not row or all(not value.strip() for value in row):
                continue
            if row[0].strip().lower() == "video_id":
                continue
            if len(row) != 4:
                raise ValueError(f"AVA-Speech row {line_number} must contain 4 columns: {row!r}")
            video_id, start, end, label = (value.strip() for value in row)
            if label not in AVA_LABELS:
                raise ValueError(f"AVA-Speech row {line_number} has unknown label {label!r}")
            start_seconds = float(start)
            end_seconds = float(end)
            if not video_id or start_seconds < 0 or end_seconds < start_seconds:
                raise ValueError(f"AVA-Speech row {line_number} has invalid interval: {row!r}")
            intervals.append(AvaSpeechInterval(video_id, start_seconds, end_seconds, label))
    return intervals


def speech_intervals_ms(intervals: list[AvaSpeechInterval]) -> dict[str, list[list[int]]]:
    """Group speech-labelled AVA intervals by video ID in milliseconds."""
    grouped: dict[str, list[list[int]]] = {}
    for interval in intervals:
        if interval.is_speech and interval.end_seconds > interval.start_seconds:
            grouped.setdefault(interval.video_id, []).append([
                round(interval.start_seconds * 1000),
                round(interval.end_seconds * 1000),
            ])
    return grouped


def annotation_windows_ms(intervals: list[AvaSpeechInterval]) -> dict[str, list[int]]:
    """Return the full labelled time window for each AVA video."""
    grouped: dict[str, list[float]] = {}
    for interval in intervals:
        values = grouped.setdefault(interval.video_id, [])
        values.extend((interval.start_seconds, interval.end_seconds))
    return {
        video_id: [round(min(values) * 1000), round(max(values) * 1000)]
        for video_id, values in grouped.items()
    }
