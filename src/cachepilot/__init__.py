"""CachePilot: adaptive ML-powered caching engine.

The baseline policies are imported eagerly. ``AdaptiveCache`` and ``AdaptiveConfig`` are
resolved on first use, so ``import cachepilot`` stays light and never touches the
machine-learning code unless you ask for it::

    from cachepilot import AdaptiveCache
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from cachepilot.base import Cache
from cachepilot.policies import FIFOCache, LFUCache, LRUCache
from cachepilot.stats import CacheStats

if TYPE_CHECKING:
    from cachepilot.policies.adaptive import AdaptiveCache, AdaptiveConfig
    from cachepilot.policies.adaptive_native import FastAdaptiveCache

__version__ = "0.7.0"

_LAZY = {
    "AdaptiveCache": "cachepilot.policies.adaptive",
    "AdaptiveConfig": "cachepilot.policies.adaptive",
    "FastAdaptiveCache": "cachepilot.policies.adaptive_native",
}

__all__ = [
    "AdaptiveCache",
    "AdaptiveConfig",
    "Cache",
    "CacheStats",
    "FIFOCache",
    "FastAdaptiveCache",
    "LFUCache",
    "LRUCache",
    "__version__",
]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'cachepilot' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # cache it, so __getattr__ runs once per name
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
