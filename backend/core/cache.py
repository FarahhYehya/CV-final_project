"""A small thread-safe memoizing cache."""

from __future__ import annotations

import threading
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

T = TypeVar("T")


class LockedCache(Generic[T]):
    """Dict cache safe to share between thread-pool workers.

    The value is computed outside the lock; two racing threads may both
    compute it once, which is harmless for the pure functions cached here.
    """

    def __init__(self) -> None:
        """Create an empty cache."""
        self._lock = threading.Lock()
        self._items: dict[Hashable, T] = {}

    def get_or_compute(self, key: Hashable, compute: Callable[[], T]) -> T:
        """Return the cached value for key, computing and storing it if missing."""
        with self._lock:
            if key in self._items:
                return self._items[key]
        value = compute()
        with self._lock:
            return self._items.setdefault(key, value)
