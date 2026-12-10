"""Test AVA-Speech CSV import.

Input: a temporary four-column AVA-Speech CSV with speech and non-speech labels.
Expected output: validated rows and only speech-labelled intervals grouped by video.
"""

from src.phase1_ingestion.ava_speech import annotation_windows_ms, read_ava_speech_annotations, speech_intervals_ms


def test_imports_and_groups_ava_speech_labels(tmp_path):
    csv_path = tmp_path / "ava.csv"
    csv_path.write_text(
        "video-a,900.0,901.0,CLEAN_SPEECH\n"
        "video-a,901.0,902.0,NO_SPEECH\n"
        "video-a,902.0,903.5,SPEECH_WITH_NOISE\n",
        encoding="utf-8",
    )
    rows = read_ava_speech_annotations(csv_path)
    assert len(rows) == 3
    assert speech_intervals_ms(rows) == {"video-a": [[900000, 901000], [902000, 903500]]}
    assert annotation_windows_ms(rows) == {"video-a": [900000, 903500]}
