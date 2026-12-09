"""Wall-clock timing helpers."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def timer_ms() -> Iterator[list[float]]:
    """Yield a one-element list that will hold elapsed milliseconds after the block."""
    slot: list[float] = [0.0]
    start = time.perf_counter()
    try:
        yield slot
    finally:
        slot[0] = (time.perf_counter() - start) * 1000.0
