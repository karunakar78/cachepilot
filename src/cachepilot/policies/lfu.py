"""Least Frequently Used eviction."""

from __future__ import annotations

from collections import OrderedDict

from cachepilot.base import Cache, K, V


class LFUCache(Cache[K, V]):
    """Evicts the least frequently used entry; ties go to the least recently used.

    Entries live in per-frequency buckets, so insert and hit are O(1). Eviction is
    O(1) except when the lowest bucket empties on removal; then finding the next
    non-empty bucket costs O(F), where F is the number of distinct frequencies
    currently present.
    """

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._freq: dict[K, int] = {}
        self._buckets: dict[int, OrderedDict[K, None]] = {}  # oldest first per bucket
        self._min_freq = 0

    def _on_insert(self, key: K) -> None:
        self._freq[key] = 1
        self._buckets.setdefault(1, OrderedDict())[key] = None
        self._min_freq = 1

    def _on_hit(self, key: K) -> None:
        freq = self._freq[key]
        bucket = self._buckets[freq]
        del bucket[key]
        if not bucket:
            del self._buckets[freq]
            if self._min_freq == freq:
                self._min_freq = freq + 1
        self._freq[key] = freq + 1
        self._buckets.setdefault(freq + 1, OrderedDict())[key] = None

    def _on_remove(self, key: K) -> None:
        freq = self._freq.pop(key)
        bucket = self._buckets[freq]
        del bucket[key]
        if not bucket:
            del self._buckets[freq]  # _min_freq may now be stale; fixed lazily

    def _on_clear(self) -> None:
        self._freq.clear()
        self._buckets.clear()
        self._min_freq = 0

    def _choose_victim(self) -> K:
        if self._min_freq not in self._buckets:
            self._min_freq = min(self._buckets)
        return next(iter(self._buckets[self._min_freq]))
