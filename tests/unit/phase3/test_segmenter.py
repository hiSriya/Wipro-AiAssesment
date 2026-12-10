"""Unit tests for incremental text segmentation and duplicate prevention."""

from src.phase3_inference.response_segmenter import ResponseSegmenter


def test_segmenter_emits_complete_sentences_once() -> None:
    """Input: partial chunks; expected: each sentence emitted once."""
    segmenter = ResponseSegmenter()

    assert segmenter.feed("Hello. ") == ("Hello.",)
    assert segmenter.feed("The camera sees") == ()
    assert segmenter.feed(" a cup.", is_final=True) == ("The camera sees a cup.",)


def test_segmenter_splits_long_text_at_word_boundary() -> None:
    """Input: text longer than limit; expected: bounded non-empty segments."""
    segmenter = ResponseSegmenter(max_segment_chars=10)

    output = segmenter.feed("one two three four", is_final=True)

    assert output == ("one two", "three four")

