"""Timing helpers."""

from __future__ import annotations

import time
from datetime import UTC, datetime


def elapsed_ms(started: float) -> float:
    """Milliseconds since a ``time.perf_counter()`` value, rounded to 0.1."""
    return round((time.perf_counter() - started) * 1000.0, 1)


def utc_now_iso() -> str:
    """Current UTC time as ISO-8601 with seconds precision."""
    return datetime.now(UTC).isoformat(timespec="seconds")
