"""Using AdaptiveCache as a read-through cache in front of a slow lookup.

    uv run python examples/read_through.py

The pattern is always: ``get``, and on a miss load the value and ``set`` it. Pass the
object's size as ``weight`` and its retrieval cost in ``metadata`` so the cache can weigh
cheap, large objects against dear, small ones.
"""

from __future__ import annotations

import random

from cachepilot import AdaptiveCache, AdaptiveConfig

SENTINEL_MISS = None  # get() returns None on a miss, so never cache None itself


def slow_lookup(key: str) -> dict[str, str]:
    """Stand-in for a database or remote call."""
    return {"key": key, "payload": key.upper()}


def main(requests: int = 30_000, seed: int = 0) -> int:
    config = AdaptiveConfig(window=5_000, retrain_every=3_000, min_samples=1_000)
    cache: AdaptiveCache[str, dict[str, str]] = AdaptiveCache.from_config(200, config)

    def fetch(key: str) -> dict[str, str]:
        value = cache.get(key)
        if value is SENTINEL_MISS:
            value = slow_lookup(key)
            cache.set(key, value, weight=1, metadata={"cost": 1.0})
        return value

    rng = random.Random(seed)
    weights = [1 / (rank + 1) ** 0.9 for rank in range(3_000)]
    for index in rng.choices(range(3_000), weights=weights, k=requests):
        fetch(f"user:{index}")

    stats = cache.stats()
    print(f"hit ratio {stats.hit_ratio:.2%} over {stats.requests} requests")
    print(f"admitted {stats.admissions}, rejected {stats.rejections}, evicted {stats.evictions}")
    print("model:", cache.adaptive_stats())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
