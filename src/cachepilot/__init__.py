"""CachePilot: adaptive ML-powered caching engine."""

from cachepilot.base import Cache
from cachepilot.policies import FIFOCache, LFUCache, LRUCache
from cachepilot.stats import CacheStats

__version__ = "0.1.0"

__all__ = ["Cache", "CacheStats", "FIFOCache", "LFUCache", "LRUCache", "__version__"]
