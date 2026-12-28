"""Compare LRU, LFU and the adaptive cache on a synthetic workload.

    uv run python examples/adaptive_demo.py --workload shift

Uses only the public API plus the benchmark helpers; needs the ``ml`` extra.
"""

from __future__ import annotations

import argparse

from cachepilot import AdaptiveCache, LFUCache, LRUCache
from cachepilot.bench.simulator import simulate
from cachepilot.bench.workloads import WORKLOAD_NAMES, generate, make_catalog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workload", choices=WORKLOAD_NAMES, default="shift")
    parser.add_argument("--requests", type=int, default=100_000)
    parser.add_argument("--objects", type=int, default=5_000)
    parser.add_argument("--capacity-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--native", action="store_true", help="also run the C++ implementation"
    )
    args = parser.parse_args(argv)

    capacity = max(1, int(args.objects * args.capacity_frac))
    catalog = make_catalog(args.objects, seed=args.seed)
    requests = list(generate(args.workload, catalog, args.requests, seed=args.seed))

    caches = {
        "lru": LRUCache(capacity),
        "lfu": LFUCache(capacity),
        "adaptive": AdaptiveCache(capacity),
    }
    if args.native:  # needs `uv sync --group native`
        from cachepilot import FastAdaptiveCache

        caches["adaptive-native"] = FastAdaptiveCache(capacity)
    print(f"{args.workload}: {args.requests} requests, {args.objects} objects, capacity {capacity}")
    for name, cache in caches.items():
        result = simulate(cache, requests, policy_name=name)
        print(
            f"  {name:<9} hit ratio {result.hit_ratio:6.2%}"
            f"   mean {result.mean_us:5.1f} us/request"
        )
    for name, cache in caches.items():
        if hasattr(cache, "adaptive_stats"):
            stats = cache.adaptive_stats()
            print(
                f"  {name}: {stats['retrains']} retrains, "
                f"{stats['fallbacks']} fallbacks to LRU"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
