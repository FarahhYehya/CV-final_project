"""Make arbitrary JSON-like data strictly valid JSON."""

from __future__ import annotations

import math
from typing import Any


def sanitize_non_finite(value: Any) -> Any:
    """Recursively replace NaN / +-Infinity floats with None (JSON null)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: sanitize_non_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_non_finite(item) for item in value]
    return value
