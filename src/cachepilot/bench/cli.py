"""``cachepilot-bench``: generate traces and compare cache policies on them."""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

from cachepilot.base import Cache
from cachepilot.bench.simulator import SimulationResult, simulate
from cachepilot.bench.trace import read_trace, write_trace
from cachepilot.bench.workloads import WORKLOAD_NAMES, generate, make_catalog
from cachepilot.policies import FIFOCache, LFUCache, LRUCache

BASELINE_POLICIES = {"lru": LRUCache, "lfu": LFUCache, "fifo": FIFOCache}
POLICY_NAMES = (*BASELINE_POLICIES, "adaptive", "adaptive-native")


def make_cache(name: str, capacity: int) -> Cache:
    """Build a policy by name.

    ``adaptive`` needs the ML dependencies (``uv sync``); ``adaptive-native`` also needs the
    C++ extension (``uv sync --group native``).
    """
    if name == "adaptive-native":
        try:
            from cachepilot.policies.adaptive_native import FastAdaptiveCache

            return FastAdaptiveCache(capacity)
        except ImportError as exc:
            raise ValueError(str(exc)) from exc
    if name == "adaptive":
        try:
            from cachepilot.policies.adaptive import AdaptiveCache

            return AdaptiveCache(capacity)
        except ImportError as exc:
            raise ValueError(str(exc)) from exc
    return BASELINE_POLICIES[name](capacity)

_ROW = "{:<8}{:>10}{:>8}{:>10}{:>12}{:>9}{:>9}{:>9}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cachepilot-bench", description="Generate traces and benchmark cache policies."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="generate a synthetic trace CSV")
    gen.add_argument("--workload", required=True, choices=WORKLOAD_NAMES)
    gen.add_argument("--objects", type=int, default=10_000, help="catalog size")
    gen.add_argument("--requests", type=int, default=200_000)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--variable-size", action="store_true", help="variable sizes and costs")
    gen.add_argument("--alpha", type=float, default=0.9, help="Zipf skew")
    gen.add_argument("--loop-size", type=int, default=1_000)
    gen.add_argument("--hot-set", type=int, default=20)
    gen.add_argument("--burst-len", type=int, default=200)
    gen.add_argument("--calm-len", type=int, default=800)
    gen.add_argument("--phases", type=int, default=4)
    gen.add_argument("--out", required=True, help="output CSV path")

    run = sub.add_parser("run", help="replay a trace against one or more policies")
    run.add_argument("--trace", required=True)
    run.add_argument(
        "--policies", nargs="+", choices=list(POLICY_NAMES), default=list(BASELINE_POLICIES)
    )
    run.add_argument(
        "--capacity", nargs="*", type=int, default=[], help="capacities in weight units"
    )
    run.add_argument(
        "--capacity-frac",
        nargs="*",
        type=float,
        default=[],
        help="capacities as fractions of the total size of all unique objects in the trace",
    )
    run.add_argument("--out", help="also write results to this CSV")
    return parser


def _cmd_generate(args: argparse.Namespace) -> int:
    catalog = make_catalog(args.objects, variable=args.variable_size, seed=args.seed)
    requests = generate(
        args.workload,
        catalog,
        args.requests,
        seed=args.seed,
        alpha=args.alpha,
        loop_size=args.loop_size,
        hot_set=args.hot_set,
        burst_len=args.burst_len,
        calm_len=args.calm_len,
        phases=args.phases,
    )
    count = write_trace(args.out, requests)
    print(f"wrote {count} requests to {args.out}")
    return 0


def _print_table(results: list[SimulationResult]) -> None:
    header = ("policy", "capacity", "hit%", "bytehit%", "misscost", "evict")
    print(_ROW.format(*header, "mean_us", "p99_us"))
    for r in results:
        print(
            _ROW.format(
                r.policy,
                r.capacity,
                f"{r.hit_ratio * 100:.2f}",
                f"{r.byte_hit_ratio * 100:.2f}",
                f"{r.miss_cost:.1f}",
                r.evictions,
                f"{r.mean_us:.2f}",
                f"{r.p99_us:.2f}",
            )
        )


def _cmd_run(args: argparse.Namespace) -> int:
    requests = list(read_trace(args.trace))  # loaded once: identical input for every run
    if not requests:
        raise ValueError(f"{args.trace}: trace is empty")
    capacities = list(args.capacity)
    if args.capacity_frac:
        unique: dict[str, int] = {}
        for req in requests:
            unique[req.key] = req.size
        total = sum(unique.values())
        capacities += [max(1, int(total * frac)) for frac in args.capacity_frac]
    results: list[SimulationResult] = []
    notes: list[str] = []
    for capacity in capacities:
        for name in args.policies:
            cache = make_cache(name, capacity)
            results.append(simulate(cache, requests, policy_name=name))
            if hasattr(cache, "adaptive_stats"):
                stats = cache.adaptive_stats()
                notes.append(
                    f"{name} @ capacity {capacity}: {stats['retrains']} retrains, "
                    f"{stats['train_seconds']:.1f}s training, {stats['fallbacks']} fallbacks to LRU"
                )
    _print_table(results)
    for note in notes:
        print(note)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].as_dict()))
            writer.writeheader()
            writer.writerows(r.as_dict() for r in results)
        print(f"wrote {len(results)} rows to {out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run" and not (args.capacity or args.capacity_frac):
        parser.error("run needs at least one --capacity or --capacity-frac")
    try:
        if args.command == "generate":
            return _cmd_generate(args)
        return _cmd_run(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
