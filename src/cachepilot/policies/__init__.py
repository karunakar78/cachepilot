"""Baseline cache policies."""

from cachepilot.policies.fifo import FIFOCache
from cachepilot.policies.lfu import LFUCache
from cachepilot.policies.lru import LRUCache

__all__ = ["FIFOCache", "LFUCache", "LRUCache"]
