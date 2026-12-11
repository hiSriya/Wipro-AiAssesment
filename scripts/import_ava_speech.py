"""Download and import the official AVA-Speech annotation CSV.

Input: official AVA-Speech annotation URL or a local CSV.
Output: data/external/ava_speech/annotations/ava_speech_labels_v1.csv and
        data/external/ava_speech/annotations/manifest.json.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.phase1_ingestion.ava_speech import read_ava_speech_annotations


URL = "https://s3.amazonaws.com/ava-dataset/annotations/ava_speech_labels_v1.csv"
DEFAULT_ROOT = Path("data/external/ava_speech")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    annotations_dir = args.root / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    destination = annotations_dir / "ava_speech_labels_v1.csv"
    if args.source:
        destination.write_bytes(args.source.read_bytes())
    elif not destination.exists():
        print(f"Downloading official AVA-Speech annotations from {URL}")
        urllib.request.urlretrieve(URL, destination)
    intervals = read_ava_speech_annotations(destination)
    labels = Counter(interval.label for interval in intervals)
    videos = sorted({interval.video_id for interval in intervals})
    manifest = {
        "source_url": URL,
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "annotation_file": str(destination),
        "video_count": len(videos),
        "row_count": len(intervals),
        "labels": dict(labels),
        "media_note": "AVA publishes labels keyed by video_id; audio/video media must be downloaded separately.",
    }
    (annotations_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
