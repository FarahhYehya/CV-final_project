"""Coercion of loosely typed request parameters (form strings, JSON values)."""

from __future__ import annotations

from typing import Any

from backend.core.errors import InputError

TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
MAX_K_VALUES = 50


def _is_blank(value: Any) -> bool:
    """None or an empty / whitespace string."""
    return value is None or (isinstance(value, str) and not value.strip())


def as_bool(value: Any) -> bool:
    """True / 'true' / '1' / 'yes' / 'on' -> True, everything else False."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in TRUE_STRINGS


def as_optional_float(value: Any, name: str) -> float | None:
    """Number or numeric string -> float; blank -> None."""
    if _is_blank(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must be a number") from exc


def as_optional_int(value: Any, name: str, default: int | None) -> int | None:
    """Number or numeric string -> int (truncated); blank -> default."""
    if _is_blank(value):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{name} must be an integer") from exc


def clamp(value: int, low: int, high: int) -> int:
    """Limit value to [low, high]."""
    return max(low, min(value, high))


def _parse_int_list(text: str) -> list[int]:
    """'10, 50,,200' -> [10, 50, 200]; InputError on a non-integer."""
    try:
        return [int(v) for v in text.split(",") if v.strip()]
    except ValueError as exc:
        raise InputError("k must be an integer or a comma separated list of integers") from exc


def parse_k_list(text: str | None, default: list[int]) -> list[int]:
    """'10,50,200' -> [10, 50, 200]; blank -> default; 1..50 values allowed."""
    if _is_blank(text):
        return list(default)
    values = _parse_int_list(str(text))
    if not 1 <= len(values) <= MAX_K_VALUES:
        raise InputError(f"give between 1 and {MAX_K_VALUES} values of k")
    return values
