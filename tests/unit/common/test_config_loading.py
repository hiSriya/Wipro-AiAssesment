"""configs/default.yaml is loaded into the typed config and cannot drift.

Input: the shipped default.yaml and a YAML file with a typo'd key.
Expected: the shipped file loads (Silero VAD, 250 ms endpoint); unknown keys
raise ValueError instead of being silently ignored.
"""

from pathlib import Path

import pytest

from src.common.config import load_config

ROOT = Path(__file__).resolve().parents[3]


def test_default_yaml_loads_into_dataclasses() -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    assert config.phase1.vad_backend == "silero"
    assert config.phase1.speech_end_silence_ms == 250
    assert config.phase2.token_budget == 1024
    assert config.targets.ttfab_ms == 500


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("phase2:\n  visual_token_budget: 1200\n", encoding="utf-8")
    with pytest.raises(ValueError, match="visual_token_budget"):
        load_config(path)
