"""Base cache: storage, weight accounting and statistics.

Concrete policies (LRU, LFU, FIFO, and later the adaptive policy) only implement
the small set of hooks at the bottom of :class:`Cache`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Generic, TypeVar

from cachepilot.stats import CacheStats

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass(slots=True)
class Entry:
    """A stored object. ``metadata`` is reserved for ML features (e.g. retrieval cost)."""

    value: Any
    weight: int
    metadata: Mapping[str, Any] | None = None


def _require_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


class Cache(ABC, Generic[K, V]):
    """Weight-aware in-memory cache. Not thread-safe.

    ``capacity`` and ``weight`` are in the same arbitrary integer units
    (entries, bytes, ...). The default weight of 1 gives a classic entry-count cache.
    """

    def __init__(self, capacity: int) -> None:
        _require_positive_int("capacity", capacity)
        self._capacity = capacity
        self._data: dict[K, Entry] = {}
        self._weight = 0
        self._stats = CacheStats()

    # ---- public API -------------------------------------------------------

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def current_weight(self) -> int:
        return self._weight

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        """Membership test with no side effects on statistics or policy state."""
        return key in self._data

    def get(self, key: K, default: V | None = None) -> V | None:
        """Return the cached value, or ``default`` on a miss. Records a hit or miss."""
        entry = self._data.get(key)
        if entry is None:
            self._stats.misses += 1
            return default
        self._stats.hits += 1
        self._on_hit(key)
        return entry.value

    def set(
        self,
        key: K,
        value: V,
        weight: int = 1,
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        """Offer an object to the cache. Returns True if it was admitted.

        Overwriting an existing key removes the old entry first and then inserts
        the new one as a fresh entry. If the new object is rejected (too heavy, or
        refused by the admission hook), the old value is gone too, so a stale value
        is never served.
        """
        _require_positive_int("weight", weight)
        if key in self._data:
            self._remove(key)
        if weight > self._capacity or not self._admit(key, weight):
            self._stats.rejections += 1
            return False
        while self._weight + weight > self._capacity:
            victim = self._choose_victim()
            self._remove(victim)
            self._stats.evictions += 1
        self._data[key] = Entry(value, weight, metadata)
        self._weight += weight
        self._stats.admissions += 1
        self._on_insert(key)
        return True

    def delete(self, key: K) -> bool:
        """Remove a key. Returns True if it was present. Not counted as an eviction."""
        if key not in self._data:
            return False
        self._remove(key)
        return True

    def clear(self) -> None:
        """Remove all entries. Statistics are kept; see :meth:`reset_stats`."""
        self._data.clear()
        self._weight = 0
        self._on_clear()

    def stats(self) -> CacheStats:
        """Return a snapshot copy of the statistics."""
        return replace(self._stats)

    def reset_stats(self) -> None:
        self._stats = CacheStats()

    # ---- internals --------------------------------------------------------

    def _remove(self, key: K) -> None:
        entry = self._data.pop(key)
        self._weight -= entry.weight
        self._on_remove(key)

    # ---- policy hooks -----------------------------------------------------

    def _admit(self, key: K, weight: int) -> bool:
        """Admission hook. Default: admit everything that fits in the cache at all."""
        return True

    @abstractmethod
    def _on_insert(self, key: K) -> None:
        """Called after a new key has been stored."""

    @abstractmethod
    def _on_hit(self, key: K) -> None:
        """Called after a successful ``get``."""

    @abstractmethod
    def _on_remove(self, key: K) -> None:
        """Called after a key has been removed (eviction, delete or overwrite)."""

    @abstractmethod
    def _on_clear(self) -> None:
        """Called after ``clear``; reset all policy state."""

    @abstractmethod
    def _choose_victim(self) -> K:
        """Return the key to evict. Only called when the cache is non-empty."""
