"""``cachepilot-ml``: build datasets from traces and run model experiments."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from cachepilot.bench.trace import read_trace
from cachepilot.ml.dataset import (
    SPLITS,
    build_dataset,
    horizon_for_capacity,
    write_dataset,
)
from cachepilot.ml.features import FeatureConfig

_MODEL_CHOICES = ("logreg", "rf", "hgb")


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

    cmp_ = sub.add_parser("compare", help="compare models and heuristics on one dataset")
    cmp_.add_argument("--dataset", required=True)
    _add_model_args(cmp_)
    cmp_.add_argument(
        "--tolerance",
        type=float,
        default=0.005,
        help="pick the cheapest model within this validation AUC of the best (default 0.005)",
    )
    cmp_.add_argument("--out", help="also write results to this CSV")

    tr = sub.add_parser("transfer", help="leave-one-workload-out generalisation test")
    tr.add_argument("--datasets", nargs="+", required=True, help="two or more dataset CSVs")
    _add_model_args(tr)
    tr.add_argument("--out", help="also write results to this CSV")
    return parser


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", nargs="+", choices=_MODEL_CHOICES, default=list(_MODEL_CHOICES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=100_000,
        help="subsample the training split to at most this many rows (default 100000)",
    )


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


def _load_ml():
    try:
        from cachepilot.ml import data, evaluate
    except ImportError as exc:
        raise ValueError("this command needs the ML dependencies; run `uv sync`") from exc
    return data, evaluate


def _num(value: float, spec: str) -> str:
    return "-" if math.isnan(value) else format(value, spec)


def _write_csv(path: str, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


def _score_line(row) -> str:
    m = row.metrics
    return (
        f"{row.name:<11}{row.kind:<10}{_num(m.auc, '.4f'):>8}{_num(m.logloss, '.4f'):>9}"
        f"{_num(m.brier, '.4f'):>8}{_num(row.single_us, '.0f'):>11}{_num(row.batch_us, '.1f'):>10}"
        f"{_num(row.exported_us, '.1f'):>11}{_num(row.train_s, '.1f'):>9}"
    )


_SCORE_HEADER = (
    f"{'name':<11}{'kind':<10}{'auc':>8}{'logloss':>9}{'brier':>8}"
    f"{'single_us':>11}{'batch_us':>10}{'export_us':>11}{'train_s':>9}"
)


def _cmd_compare(args: argparse.Namespace) -> int:
    data, evaluate = _load_ml()
    df = data.load_dataset(args.dataset)
    result = evaluate.compare_models(
        df,
        models=args.models,
        seed=args.seed,
        tolerance=args.tolerance,
        max_train_rows=args.max_train_rows,
    )
    sizes, rates = result.sizes, result.positive_rate
    print(f"dataset: {args.dataset}")
    for split in SPLITS:
        print(f"  {split:<6}{sizes[split]:>8} rows  {rates[split] * 100:5.1f}% positive")
    print("\nvalidation")
    print(_SCORE_HEADER)
    for row in result.val:
        print(_score_line(row))
    best_heuristic = max(
        (r for r in result.val if r.name in ("recency", "frequency")), key=lambda r: r.metrics.auc
    )
    chosen = next(r for r in result.val if r.name == result.selected)
    lift = chosen.metrics.auc - best_heuristic.metrics.auc
    print(
        f"\nselected: {result.selected} (cheapest within {args.tolerance} AUC of the best model); "
        f"AUC lift over best heuristic ({best_heuristic.name}): {lift:+.4f}"
    )
    print("\ntest (selected model evaluated once; baselines need no fitting)")
    print(_SCORE_HEADER)
    for row in result.test:
        print(_score_line(row))
    if args.out:
        header = ("split", "name", "kind", "auc", "logloss", "brier", "single_us", "batch_us",
                  "exported_us", "train_s")
        rows = [
            (r.split, r.name, r.kind, r.metrics.auc, r.metrics.logloss, r.metrics.brier,
             r.single_us, r.batch_us, r.exported_us, r.train_s)
            for r in [*result.val, *result.test]
        ]
        _write_csv(args.out, header, rows)
    return 0


def _cmd_transfer(args: argparse.Namespace) -> int:
    data, evaluate = _load_ml()
    datasets = {Path(p).stem: data.load_dataset(p) for p in args.datasets}
    if len(datasets) != len(args.datasets):
        raise ValueError("dataset file names (without extension) must be unique")
    rows = evaluate.transfer_experiment(
        datasets, models=args.models, seed=args.seed, max_train_rows=args.max_train_rows
    )
    print("test AUC / log-loss. in-family: trained on the workload itself;")
    print("transfer: trained only on the other workloads (never saw this one)\n")
    print(
        f"{'held-out':<10}{'name':<11}{'kind':<10}{'auc_in':>8}{'auc_xfer':>10}{'delta':>8}"
        f"{'ll_in':>8}{'ll_xfer':>9}"
    )
    for r in rows:
        delta = r.transfer.auc - r.in_family.auc
        print(
            f"{r.workload:<10}{r.name:<11}{r.kind:<10}{_num(r.in_family.auc, '.4f'):>8}"
            f"{_num(r.transfer.auc, '.4f'):>10}{_num(delta, '+.4f'):>8}"
            f"{_num(r.in_family.logloss, '.4f'):>8}{_num(r.transfer.logloss, '.4f'):>9}"
        )
    if args.out:
        header = ("workload", "name", "kind", "auc_in_family", "auc_transfer",
                  "logloss_in_family", "logloss_transfer")
        out_rows = [
            (r.workload, r.name, r.kind, r.in_family.auc, r.transfer.auc,
             r.in_family.logloss, r.transfer.logloss)
            for r in rows
        ]
        _write_csv(args.out, header, out_rows)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"dataset": _cmd_dataset, "compare": _cmd_compare, "transfer": _cmd_transfer}
    try:
        return handlers[args.command](args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
