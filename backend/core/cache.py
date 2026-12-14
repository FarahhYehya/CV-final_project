"""A small thread-safe memoizing cache."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

T = TypeVar("T")


class LockedCache(Generic[T]):
    """Dict cache safe to share between thread-pool workers.

    The value is computed outside the lock; two racing threads may both
    compute it once, which is harmless for the pure functions cached here.
    With max_items, the least recently used entry is dropped when full.
    """

    def __init__(self, max_items: int | None = None) -> None:
        """Create an empty cache (unbounded when max_items is None)."""
        self._lock = threading.Lock()
        self._items: OrderedDict[Hashable, T] = OrderedDict()
        self._max_items = max_items

    def get_or_compute(self, key: Hashable, compute: Callable[[], T]) -> T:
        """Return the cached value for key, computing and storing it if missing."""
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        value = compute()
        with self._lock:
            value = self._items.setdefault(key, value)
            if self._max_items is not None and len(self._items) > self._max_items:
                self._items.popitem(last=False)
            return value
