"""Convert partial model text into safe incremental TTS segments.

Input: partial text tokens/chunks.
Output: complete clauses or sentences ready for TTS without re-speaking text.
"""

from __future__ import annotations


class ResponseSegmenter:
    """Buffer partial text and emit each safe TTS segment exactly once."""

    def __init__(self, max_segment_chars: int = 240) -> None:
        if max_segment_chars <= 0:
            raise ValueError("max_segment_chars must be positive")
        self.max_segment_chars = max_segment_chars
        self._buffer = ""

    def feed(self, text: str, *, is_final: bool = False) -> tuple[str, ...]:
        self._buffer += text
        segments: list[str] = []
        while True:
            boundary = self._find_boundary(self._buffer, is_final=is_final)
            if boundary is None:
                break
            segment = self._buffer[:boundary].strip()
            self._buffer = self._buffer[boundary:].lstrip()
            if segment:
                segments.append(segment)
        if is_final and self._buffer.strip():
            segments.append(self._buffer.strip())
            self._buffer = ""
        return tuple(segments)

    def reset(self) -> None:
        """Drop buffered text, e.g. left over from a cancelled response."""
        self._buffer = ""

    def flush(self) -> tuple[str, ...]:
        return self.feed("", is_final=True)

    def _find_boundary(self, value: str, *, is_final: bool) -> int | None:
        if len(value) > self.max_segment_chars:
            split = value.rfind(" ", 0, self.max_segment_chars + 1)
            return split if split > 0 else self.max_segment_chars
        punctuation = max(value.rfind(mark) for mark in ".!?;\n")
        if punctuation >= 0:
            return punctuation + 1
        return None

