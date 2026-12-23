"""Labelled, chronologically split datasets built from a trace."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from cachepilot.bench.trace import Request
from cachepilot.ml.features import FeatureConfig, extract_features
from cachepilot.ml.labels import CENSORED, next_access_indices, reuse_labels

SPLITS = ("train", "val", "test")


class DatasetRow(NamedTuple):
    index: int  # position in the trace; this is the decision point
    key: str
    split: str
    features: tuple[float, ...]
    label: int


@dataclass(slots=True)
class DatasetSummary:
    rows: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SPLITS, 0))
    positives: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SPLITS, 0))

    @property
    def total(self) -> int:
        return sum(self.rows.values())

    def positive_rate(self, split: str) -> float:
        return self.positives[split] / self.rows[split] if self.rows[split] else 0.0


def horizon_for_capacity(requests: Iterable[Request], capacity: int, factor: float = 1.0) -> int:
    """Label horizon, in requests, tied to how many objects the cache can hold.

    ``capacity`` is in weight units, so it is divided by the mean unique-object size to
    get an object count, then scaled by ``factor``. Heuristic: an object that comes back
    within about one cache-full of requests is one a cache could plausibly have kept.
    """
    if capacity <= 0 or factor <= 0:
        raise ValueError("capacity and factor must be positive")
    sizes: dict[str, int] = {}
    for req in requests:
        sizes[req.key] = req.size
    if not sizes:
        raise ValueError("trace is empty")
    mean_size = sum(sizes.values()) / len(sizes)
    return max(1, round(factor * capacity / mean_size))


def split_bounds(n: int, train_frac: float, val_frac: float) -> tuple[int, int]:
    """Chronological boundaries: train is [0, b1), val is [b1, b2), test is [b2, n)."""
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError("need train_frac > 0, val_frac > 0 and train_frac + val_frac < 1")
    return round(n * train_frac), round(n * (train_frac + val_frac))


def split_for(index: int, horizon: int, bounds: tuple[int, int]) -> str | None:
    """Split of a decision point, or None if purged.

    A row's label looks ``horizon`` requests ahead. Rows whose label window would reach
    into the next split are purged, so no train or val label is built from later data.
    """
    b1, b2 = bounds
    if index < b1:
        return "train" if index + horizon < b1 else None
    if index < b2:
        return "val" if index + horizon < b2 else None
    return "test"


def build_dataset(
    requests: Sequence[Request],
    horizon: int,
    config: FeatureConfig | None = None,
    *,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> Iterator[DatasetRow]:
    """Features and labels for every decision point that has a usable label.

    Censored rows (window runs past the end of the trace) and purged rows (window crosses
    a split boundary) are dropped. Arguments are validated immediately, not on first use.
    """
    config = config or FeatureConfig()
    bounds = split_bounds(len(requests), train_frac, val_frac)
    keys = [req.key for req in requests]
    labels = reuse_labels(next_access_indices(keys), horizon)

    def rows() -> Iterator[DatasetRow]:
        for i, features in enumerate(extract_features(requests, config)):
            if labels[i] == CENSORED:
                continue
            split = split_for(i, horizon, bounds)
            if split is None:
                continue
            yield DatasetRow(i, keys[i], split, features, labels[i])

    return rows()


def write_dataset(
    path: str | Path, rows: Iterable[DatasetRow], config: FeatureConfig | None = None
) -> DatasetSummary:
    """Write rows as CSV (atomically) and return per-split counts."""
    config = config or FeatureConfig()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    summary = DatasetSummary()
    try:
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("index", "key", "split", *config.feature_names, "label"))
            for row in rows:
                writer.writerow((row.index, row.key, row.split, *row.features, row.label))
                summary.rows[row.split] += 1
                summary.positives[row.split] += row.label
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return summary
