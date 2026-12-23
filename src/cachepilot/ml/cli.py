"""``cachepilot-ml``: build leakage-safe, labelled datasets from traces."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from cachepilot.bench.trace import read_trace
from cachepilot.ml.dataset import (
    SPLITS,
    build_dataset,
    horizon_for_capacity,
    write_dataset,
)
from cachepilot.ml.features import FeatureConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cachepilot-ml", description="CachePilot machine-learning tooling."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ds = sub.add_parser("dataset", help="build a labelled, split feature dataset from a trace")
    ds.add_argument("--trace", required=True)
    ds.add_argument("--out", required=True, help="output CSV path")
    horizon = ds.add_mutually_exclusive_group(required=True)
    horizon.add_argument("--horizon", type=int, help="label horizon in requests")
    horizon.add_argument("--capacity", type=int, help="derive the horizon from this capacity")
    horizon.add_argument(
        "--capacity-frac",
        type=float,
        help="derive the horizon from this fraction of the total unique object size",
    )
    ds.add_argument(
        "--horizon-factor",
        type=float,
        default=1.0,
        help="multiplier applied to the capacity-derived horizon (default 1.0)",
    )
    ds.add_argument("--windows", nargs="+", type=int, default=[100, 1000, 10000])
    ds.add_argument("--phase-window", type=int, default=1000)
    ds.add_argument("--train-frac", type=float, default=0.6)
    ds.add_argument("--val-frac", type=float, default=0.2)
    return parser


def _cmd_dataset(args: argparse.Namespace) -> int:
    requests = list(read_trace(args.trace))
    if not requests:
        raise ValueError(f"{args.trace}: trace is empty")
    if args.horizon is not None:
        horizon = args.horizon
        origin = "explicit"
    else:
        capacity = args.capacity
        if capacity is None:
            unique = {req.key: req.size for req in requests}
            capacity = max(1, int(sum(unique.values()) * args.capacity_frac))
        horizon = horizon_for_capacity(requests, capacity, args.horizon_factor)
        origin = f"capacity {capacity} x factor {args.horizon_factor}"
    config = FeatureConfig(windows=tuple(args.windows), phase_window=args.phase_window)
    rows = build_dataset(
        requests, horizon, config, train_frac=args.train_frac, val_frac=args.val_frac
    )
    summary = write_dataset(args.out, rows, config)

    print(f"horizon: {horizon} requests ({origin})")
    print(f"{'split':<8}{'rows':>10}{'positive%':>12}")
    for split in SPLITS:
        rate = summary.positive_rate(split) * 100
        print(f"{split:<8}{summary.rows[split]:>10}{rate:>12.2f}")
    dropped = len(requests) - summary.total
    print(f"kept {summary.total} of {len(requests)} requests")
    print(f"dropped {dropped}: censored at the trace end, or purged at split boundaries")
    print(f"wrote {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _cmd_dataset(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
