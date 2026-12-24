"""Model comparison and cross-workload transfer experiments.

Protocol: models are fit on the train split and compared on validation; the model chosen
on validation is evaluated once on the test split. Heuristic baselines need no fitting, so
they are reported on both. Hyperparameters are fixed in advance (see ``models.make_model``).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cachepilot.ml.data import feature_names, split_xy
from cachepilot.ml.metrics import NAN, Metrics, is_nan, summarize
from cachepilot.ml.models import (
    BASELINES,
    MODEL_NAMES,
    baseline_scores,
    export_logreg,
    make_model,
)


@dataclass(slots=True)
class ModelScore:
    name: str
    kind: str  # "baseline" or "model"
    split: str
    metrics: Metrics
    single_us: float = NAN  # one-row predict_proba, median microseconds
    batch_us: float = NAN  # per row when scoring a batch
    exported_us: float = NAN  # pure-Python export (logreg only)
    train_s: float = NAN


@dataclass(slots=True)
class Comparison:
    val: list[ModelScore]
    test: list[ModelScore]
    selected: str
    sizes: dict[str, int]
    positive_rate: dict[str, float]


@dataclass(slots=True)
class TransferRow:
    workload: str  # the held-out workload
    name: str
    kind: str
    in_family: Metrics  # trained on the workload's own train split
    transfer: Metrics  # trained on the other workloads, tested on the same test split


def subsample(X: np.ndarray, y: np.ndarray, max_rows: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Every k-th row (chronological order kept) so training cost stays bounded."""
    if max_rows is None or len(y) <= max_rows:
        return X, y
    step = -(-len(y) // max_rows)
    return X[::step], y[::step]


def _median_us(call: Callable, items: Iterable) -> float:
    times = []
    for item in items:
        start = time.perf_counter_ns()
        call(item)
        times.append(time.perf_counter_ns() - start)
    return float(np.median(times)) / 1000 if times else NAN


def measure_latency(model, X: np.ndarray, *, single_calls: int = 200, batch_rows: int = 5000):
    """Return (median one-row latency, per-row batch latency) in microseconds."""
    model.predict_proba(X[:1])  # warm-up
    rows = (X[i : i + 1] for i in range(min(single_calls, len(X))))
    single = _median_us(model.predict_proba, rows)
    batch = X[:batch_rows]
    start = time.perf_counter_ns()
    model.predict_proba(batch)
    return single, (time.perf_counter_ns() - start) / 1000 / len(batch)


def _fit(name: str, X: np.ndarray, y: np.ndarray, names: Sequence[str], seed: int):
    if len(np.unique(y)) < 2:
        raise ValueError("train data has a single class; nothing to learn")
    model = make_model(name, names, seed)
    start = time.perf_counter()
    model.fit(X, y)
    seconds = time.perf_counter() - start
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)  # inference is one row at a time; threads only add overhead
    return model, seconds


def _proba(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def _prior_metrics(y_train: np.ndarray, y: np.ndarray) -> Metrics:
    return summarize(y, np.full(len(y), float(y_train.mean())), probabilistic=True)


def select_model(rows: Iterable[ModelScore], tolerance: float) -> str:
    """Cheapest model (lowest one-row latency) within ``tolerance`` AUC of the best."""
    models = [r for r in rows if r.kind == "model" and not is_nan(r.metrics.auc)]
    if not models:
        raise ValueError("no model has a defined validation AUC")
    best = max(r.metrics.auc for r in models)
    eligible = [r for r in models if r.metrics.auc >= best - tolerance]
    return min(eligible, key=lambda r: r.single_us).name


def _baseline_rows(split: str, y_train, X, y, names) -> list[ModelScore]:
    rows = [ModelScore("prior", "baseline", split, _prior_metrics(y_train, y))]
    for name in BASELINES:
        metrics = summarize(y, baseline_scores(name, X, names), probabilistic=False)
        rows.append(ModelScore(name, "baseline", split, metrics))
    return rows


def compare_models(
    df: pd.DataFrame,
    *,
    models: Sequence[str] = MODEL_NAMES,
    seed: int = 0,
    tolerance: float = 0.005,
    max_train_rows: int | None = 100_000,
) -> Comparison:
    names = feature_names(df)
    X_train, y_train = subsample(*split_xy(df, "train"), max_train_rows)
    X_val, y_val = split_xy(df, "val")
    X_test, y_test = split_xy(df, "test")
    if len(y_val) == 0 or len(y_test) == 0:
        raise ValueError("validation and test splits must not be empty")

    val = _baseline_rows("val", y_train, X_val, y_val, names)
    fitted = {}
    for name in models:
        model, seconds = _fit(name, X_train, y_train, names, seed)
        single, batch = measure_latency(model, X_val)
        exported = NAN
        if name == "logreg":
            scorer = export_logreg(model, names)
            exported = _median_us(scorer.predict_proba, X_val[:200].tolist())
        metrics = summarize(y_val, _proba(model, X_val), probabilistic=True)
        val.append(ModelScore(name, "model", "val", metrics, single, batch, exported, seconds))
        fitted[name] = model

    selected = select_model(val, tolerance)
    test = _baseline_rows("test", y_train, X_test, y_test, names)
    test_metrics = summarize(y_test, _proba(fitted[selected], X_test), probabilistic=True)
    test.append(ModelScore(selected, "model", "test", test_metrics))
    sizes = {"train": len(y_train), "val": len(y_val), "test": len(y_test)}
    rates = {
        "train": float(y_train.mean()),
        "val": float(y_val.mean()),
        "test": float(y_test.mean()),
    }
    return Comparison(val, test, selected, sizes, rates)


def transfer_experiment(
    datasets: dict[str, pd.DataFrame],
    *,
    models: Sequence[str] = MODEL_NAMES,
    seed: int = 0,
    max_train_rows: int | None = 100_000,
) -> list[TransferRow]:
    """Leave-one-workload-out: how much is lost when the test workload was never seen?"""
    if len(datasets) < 2:
        raise ValueError("transfer needs at least two datasets")
    column_sets = {tuple(feature_names(df)) for df in datasets.values()}
    if len(column_sets) != 1:
        raise ValueError("datasets have different feature columns")
    names = list(next(iter(column_sets)))

    rows: list[TransferRow] = []
    for held, df in datasets.items():
        X_test, y_test = split_xy(df, "test")
        X_own, y_own = subsample(*split_xy(df, "train"), max_train_rows)
        parts = [split_xy(d, "train") for key, d in datasets.items() if key != held]
        X_mix, y_mix = subsample(
            np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), max_train_rows
        )

        rows.append(
            TransferRow(
                held,
                "prior",
                "baseline",
                _prior_metrics(y_own, y_test),
                _prior_metrics(y_mix, y_test),
            )
        )
        for name in BASELINES:
            metrics = summarize(y_test, baseline_scores(name, X_test, names), probabilistic=False)
            rows.append(TransferRow(held, name, "baseline", metrics, metrics))
        for name in models:
            own, _ = _fit(name, X_own, y_own, names, seed)
            mix, _ = _fit(name, X_mix, y_mix, names, seed)
            rows.append(
                TransferRow(
                    held,
                    name,
                    "model",
                    summarize(y_test, _proba(own, X_test), probabilistic=True),
                    summarize(y_test, _proba(mix, X_test), probabilistic=True),
                )
            )
    return rows
