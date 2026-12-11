"""Generate deterministic Phase 2 JPEG sequences and ground-truth manifests.

Input: no external input; all scenes are generated from fixed pixel patterns.
Output: data/input/phase2/synthetic/<scenario>/frames/*.jpg and manifest.json.
The manifest records expected retained frame IDs and corrupt-frame IDs.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "data" / "input" / "phase2" / "synthetic"


def _encode(image: np.ndarray) -> bytes:
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise RuntimeError("failed to encode generated fixture")
    return encoded.tobytes()


def _static_scene() -> tuple[list[bytes], list[int], list[int]]:
    image = np.full((64, 64, 3), 60, dtype=np.uint8)
    return ([_encode(image)] * 6, [0], [])


def _gradual_motion() -> tuple[list[bytes], list[int], list[int]]:
    frames: list[bytes] = []
    for index in range(6):
        image = np.full((64, 64, 3), 30, dtype=np.uint8)
        start = 4 + index * 8
        cv2.rectangle(image, (start, 20), (start + 12, 44), (220, 220, 220), -1)
        frames.append(_encode(image))
    return frames, list(range(6)), []


def _sudden_scene_change() -> tuple[list[bytes], list[int], list[int]]:
    dark = np.full((64, 64, 3), 0, dtype=np.uint8)
    bright = np.full((64, 64, 3), 255, dtype=np.uint8)
    return ([_encode(dark), _encode(dark), _encode(bright), _encode(bright)], [0, 2], [])


def _duplicate_frames() -> tuple[list[bytes], list[int], list[int]]:
    first = np.full((64, 64, 3), 20, dtype=np.uint8)
    second = np.full((64, 64, 3), 200, dtype=np.uint8)
    return ([_encode(first), _encode(first), _encode(first), _encode(second), _encode(second)], [0, 3], [])


def _corrupt_frames() -> tuple[list[bytes], list[int], list[int]]:
    first = np.full((64, 64, 3), 80, dtype=np.uint8)
    second = np.full((64, 64, 3), 180, dtype=np.uint8)
    return ([_encode(first), b"corrupt-jpeg", _encode(second)], [0, 2], [1])


SCENES = {
    "static_scene": _static_scene,
    "gradual_motion": _gradual_motion,
    "sudden_scene_change": _sudden_scene_change,
    "duplicate_frames": _duplicate_frames,
    "corrupt_frames": _corrupt_frames,
}


def generate() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, factory in SCENES.items():
        frame_payloads, expected_retained, corrupt_frames = factory()
        scenario_root = OUTPUT_ROOT / name
        frames_root = scenario_root / "frames"
        frames_root.mkdir(parents=True, exist_ok=True)
        manifest_frames: list[dict[str, object]] = []
        for index, payload in enumerate(frame_payloads):
            filename = f"frame_{index:03d}.jpg"
            (frames_root / filename).write_bytes(payload)
            manifest_frames.append(
                {
                    "sequence_id": index,
                    "capture_timestamp": index * 0.25,
                    "path": f"frames/{filename}",
                    "expected": "retain" if index in expected_retained else "drop",
                    "corrupt": index in corrupt_frames,
                }
            )
        manifest = {
            "scenario": name,
            "expected_retained_sequence_ids": expected_retained,
            "corrupt_sequence_ids": corrupt_frames,
            "frames": manifest_frames,
        }
        (scenario_root / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    generate()
