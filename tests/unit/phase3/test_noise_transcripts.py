"""Whisper's stock outputs on background noise are not treated as questions."""

import pytest

from scripts.live_multimodal_demo import is_noise_transcript


@pytest.mark.parametrize("text", ["", " you", "Thank you.", "[Music]", "(wind blowing)", "Hmm.", "♪ ♪"])
def test_noise_outputs_on_short_audio_are_ignored(text: str) -> None:
    assert is_noise_transcript(text, duration_ms=600)


@pytest.mark.parametrize("text", ["Hi.", "Yes.", "Stop.", "What am I holding?"])
def test_real_short_utterances_are_kept(text: str) -> None:
    assert not is_noise_transcript(text, duration_ms=600)


def test_stock_phrase_in_long_speech_is_kept() -> None:
    assert not is_noise_transcript("Thank you.", duration_ms=2500)
