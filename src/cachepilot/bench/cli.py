"""``cachepilot-bench``: generate traces and compare cache policies on them."""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

from cachepilot.base import Cache
from cachepilot.bench.convert import OPERATIONS, READ_OPERATIONS, convert_twitter
from cachepilot.bench.evaluate import (
    VARIANTS,
    format_summary,
    run_evaluation,
    split_segments,
    summarize,
)
from cachepilot.bench.simulator import SimulationResult, simulate
from cachepilot.bench.sweep import PARAMETERS, format_table, parse_grid, run_sweep
from cachepilot.bench.trace import read_trace, write_trace
from cachepilot.bench.workloads import WORKLOAD_NAMES, generate, make_catalog
from cachepilot.policies import FIFOCache, LFUCache, LRUCache

BASELINE_POLICIES = {"lru": LRUCache, "lfu": LFUCache, "fifo": FIFOCache}
POLICY_NAMES = (*BASELINE_POLICIES, "adaptive", "adaptive-native")


def make_cache(name: str, capacity: int, horizon: int | None = None) -> Cache:
    """Build a policy by name.

    ``adaptive`` needs the ML dependencies (``uv sync``); ``adaptive-native`` also needs the
    C++ extension (``uv sync --group native``). ``horizon`` (in requests) is how soon an
    object must return to count as "reused"; it matters when weights are not all 1.
    """
    if name == "adaptive-native":
        try:
            from cachepilot.policies.adaptive_native import FastAdaptiveCache

            return FastAdaptiveCache(capacity, horizon=horizon)
        except ImportError as exc:
            raise ValueError(str(exc)) from exc
    if name == "adaptive":
        try:
            from cachepilot.policies.adaptive import AdaptiveCache

            return AdaptiveCache(capacity, horizon=horizon)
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
    run.add_argument(
        "--horizon",
        type=int,
        help="adaptive policies: reuse horizon in requests "
        "(default: how many average-sized objects fit in the cache)",
    )
    run.add_argument("--out", help="also write results to this CSV")

    sweep = sub.add_parser(
        "sweep", help="run many adaptive-policy configurations next to the baselines"
    )
    sweep.add_argument("--trace", required=True)
    sweep.add_argument("--capacity-frac", nargs="+", type=float, required=True)
    sweep.add_argument(
        "--grid",
        nargs="*",
        default=[],
        metavar="NAME=V1,V2",
        help=f"parameters to vary (all combinations run); choices: {', '.join(PARAMETERS)}",
    )
    sweep.add_argument("--backend", choices=["auto", "python", "native"], default="auto")
    sweep.add_argument("--out", help="also write results to this CSV")

    ev = sub.add_parser(
        "evaluate",
        help="cut traces into segments and report paired differences with 95% intervals",
    )
    ev.add_argument("--trace", nargs="+", required=True, help="one or more trace CSVs")
    ev.add_argument("--capacity-frac", nargs="+", type=float, required=True)
    ev.add_argument("--segments", type=int, default=5, help="segments per trace (default 5)")
    ev.add_argument(
        "--variants",
        nargs="*",
        default=["adaptive"],
        choices=sorted(VARIANTS),
        help="adaptive-policy variants to include next to LRU, LFU and FIFO",
    )
    ev.add_argument("--backend", choices=["auto", "python", "native"], default="auto")
    ev.add_argument("--out", help="write per-segment samples to this CSV")
    ev.add_argument("--summary-out", help="write the summary table to this CSV")

    conv = sub.add_parser(
        "convert-twitter", help="convert a Twitter cache trace (OSDI '20) into trace CSV"
    )
    conv.add_argument("--input", required=True, help="plain-text Twitter trace file")
    conv.add_argument("--out", required=True, help="output CSV path")
    conv.add_argument(
        "--ops",
        nargs="+",
        choices=list(OPERATIONS),
        default=list(READ_OPERATIONS),
        help="operations that count as requests (default: get gets)",
    )
    conv.add_argument("--limit", type=int, help="only read the first N rows of the input")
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


def _cmd_convert_twitter(args: argparse.Namespace) -> int:
    summary = convert_twitter(args.input, args.out, operations=args.ops, limit=args.limit)
    print("\n".join(summary.lines()))
    print(f"wrote {summary.requests_written} requests to {args.out}")
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    requests = list(read_trace(args.trace))
    if not requests:
        raise ValueError(f"{args.trace}: trace is empty")
    rows = run_sweep(
        requests, args.capacity_frac, parse_grid(args.grid), backend=args.backend
    )
    print(format_table(rows))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].as_dict()))
            writer.writeheader()
            writer.writerows(r.as_dict() for r in rows)
        print(f"wrote {len(rows)} rows to {out}")
    return 0


def _write_rows(path: str, rows: Sequence[dict]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


def _cmd_evaluate(args: argparse.Namespace) -> int:
    units = []
    for path in args.trace:
        requests = list(read_trace(path))
        if not requests:
            raise ValueError(f"{path}: trace is empty")
        for i, part in enumerate(split_segments(requests, args.segments), start=1):
            units.append((f"{Path(path).stem}#{i}", part))
    samples = run_evaluation(units, args.capacity_frac, args.variants, backend=args.backend)
    summaries = summarize(samples)
    print(format_summary(summaries))
    if args.out:
        _write_rows(args.out, [s.as_dict() for s in samples])
    if args.summary_out:
        _write_rows(args.summary_out, [s.as_dict() for s in summaries])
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
    unique: dict[str, int] = {}
    for req in requests:
        unique[req.key] = req.size
    total = sum(unique.values())
    mean_size = total / len(unique)
    capacities = list(args.capacity)
    capacities += [max(1, int(total * frac)) for frac in args.capacity_frac]
    results: list[SimulationResult] = []
    notes: list[str] = []
    for capacity in capacities:
        for name in args.policies:
            horizon = args.horizon or max(1, round(capacity / mean_size))
            cache = make_cache(name, capacity, horizon=horizon)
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
        if args.command == "convert-twitter":
            return _cmd_convert_twitter(args)
        if args.command == "sweep":
            return _cmd_sweep(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        return _cmd_run(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
