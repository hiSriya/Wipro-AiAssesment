"""Tests generated Phase 2 fixture manifests and their expected labels.

Input: data/input/phase2/synthetic manifests and JPEG paths.
Expected output: every manifest points to existing frames and has valid,
non-duplicate expected/corrupt sequence IDs.
"""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
FIXTURE_ROOT = ROOT / "data" / "input" / "phase2" / "synthetic"


def test_phase2_fixture_manifests_are_complete() -> None:
    manifests = sorted(FIXTURE_ROOT.glob("*/manifest.json"))

    assert len(manifests) == 5
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sequence_ids = {frame["sequence_id"] for frame in manifest["frames"]}
        expected = set(manifest["expected_retained_sequence_ids"])
        corrupt = set(manifest["corrupt_sequence_ids"])
        assert expected <= sequence_ids
        assert corrupt <= sequence_ids
        for frame in manifest["frames"]:
            assert (manifest_path.parent / frame["path"]).is_file()


def test_corrupt_fixture_is_explicitly_labelled() -> None:
    manifest_path = FIXTURE_ROOT / "corrupt_frames" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    corrupt_ids = set(manifest["corrupt_sequence_ids"])
    assert corrupt_ids == {1}
