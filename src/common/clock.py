"""Clock abstraction for production timing and deterministic tests."""

from __future__ import annotations

import time
from collections.abc import Callable


Clock: type[Callable[[], float]]


def monotonic_time() -> float:
    """Return a monotonic timestamp suitable for latency calculations."""
    return time.monotonic()

