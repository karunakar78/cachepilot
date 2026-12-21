"""First-In-First-Out eviction."""

from __future__ import annotations

from collections import OrderedDict

from cachepilot.base import Cache, K, V


class FIFOCache(Cache[K, V]):
    """Evicts the oldest inserted entry; hits do not change the order. O(1)."""

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._order: OrderedDict[K, None] = OrderedDict()  # oldest first

    def _on_insert(self, key: K) -> None:
        self._order[key] = None

    def _on_hit(self, key: K) -> None:
        pass  # FIFO ignores accesses by definition

    def _on_remove(self, key: K) -> None:
        del self._order[key]

    def _on_clear(self) -> None:
        self._order.clear()

    def _choose_victim(self) -> K:
        return next(iter(self._order))
