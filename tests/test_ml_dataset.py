import csv
import random

import pytest

from cachepilot.bench.trace import Request
from cachepilot.ml.dataset import (
    build_dataset,
    horizon_for_capacity,
    split_bounds,
    split_for,
    write_dataset,
)
from cachepilot.ml.features import FeatureConfig
from cachepilot.ml.labels import next_access_indices, reuse_labels

CONFIG = FeatureConfig(windows=(5, 20, 80), phase_window=25)


def random_trace(n=400, seed=0):
    rng = random.Random(seed)
    return [Request(float(i), f"k{rng.randrange(60)}") for i in range(n)]


def test_horizon_scales_with_capacity_factor_and_size():
    reqs = [Request(0.0, "a", 2), Request(1.0, "b", 4)]  # mean unique size 3
    assert horizon_for_capacity(reqs, 30) == 10
    assert horizon_for_capacity(reqs, 30, factor=2.0) == 20
    assert horizon_for_capacity(reqs, 1) == 1  # never below 1


def test_horizon_rejects_bad_input():
    with pytest.raises(ValueError):
        horizon_for_capacity([], 10)
    with pytest.raises(ValueError):
        horizon_for_capacity([Request(0.0, "a")], 0)
    with pytest.raises(ValueError):
        horizon_for_capacity([Request(0.0, "a")], 10, factor=0)


def test_split_bounds_and_validation():
    assert split_bounds(100, 0.6, 0.2) == (60, 80)
    for train, val in [(0, 0.2), (0.6, 0), (0.7, 0.3), (0.8, 0.4)]:
        with pytest.raises(ValueError):
            split_bounds(100, train, val)


def test_split_for_purges_rows_whose_label_window_crosses_a_boundary():
    bounds, horizon = (60, 80), 5
    assert split_for(54, horizon, bounds) == "train"
    assert split_for(55, horizon, bounds) is None  # window 56..60 reaches the val period
    assert split_for(59, horizon, bounds) is None
    assert split_for(60, horizon, bounds) == "val"
    assert split_for(74, horizon, bounds) == "val"
    assert split_for(75, horizon, bounds) is None
    assert split_for(80, horizon, bounds) == "test"


def test_no_label_window_crosses_a_split_boundary():
    trace, horizon = random_trace(), 8
    rows = list(build_dataset(trace, horizon, CONFIG, train_frac=0.5, val_frac=0.25))
    b1, b2 = split_bounds(len(trace), 0.5, 0.25)
    by_split = {"train": [], "val": [], "test": []}
    for row in rows:
        by_split[row.split].append(row.index)
    assert all(i + horizon < b1 for i in by_split["train"])
    assert all(b1 <= i and i + horizon < b2 for i in by_split["val"])
    assert all(i >= b2 for i in by_split["test"])
    assert max(by_split["train"]) < min(by_split["val"]) < max(by_split["val"])
    assert max(by_split["val"]) < min(by_split["test"])
    assert all(by_split.values())


def test_censored_rows_are_dropped_and_labels_are_consistent():
    trace, horizon = random_trace(200, 1), 10
    labels = reuse_labels(next_access_indices([r.key for r in trace]), horizon)
    rows = list(build_dataset(trace, horizon, CONFIG))
    assert all(labels[row.index] == row.label for row in rows)
    assert all(row.label in (0, 1) for row in rows)
    kept = {row.index for row in rows}
    assert all(i not in kept for i, label in enumerate(labels) if label == -1)


def test_invalid_arguments_fail_immediately():
    with pytest.raises(ValueError):
        build_dataset(random_trace(50), 0)
    with pytest.raises(ValueError):
        build_dataset(random_trace(50), 5, train_frac=0.9, val_frac=0.2)


def test_write_dataset_roundtrip(tmp_path):
    path = tmp_path / "out" / "ds.csv"
    rows = build_dataset(random_trace(), 8, CONFIG)
    summary = write_dataset(path, rows, CONFIG)
    with path.open(newline="") as f:
        read = list(csv.DictReader(f))
    assert len(read) == summary.total > 0
    assert list(read[0]) == ["index", "key", "split", *CONFIG.feature_names, "label"]
    assert {r["split"] for r in read} == {"train", "val", "test"}
    assert sum(int(r["label"]) for r in read) == sum(summary.positives.values())
    assert 0 < summary.positive_rate("train") < 1


def test_failed_write_leaves_no_partial_file(tmp_path):
    path = tmp_path / "ds.csv"

    def broken():
        yield from build_dataset(random_trace(100), 5, CONFIG)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        write_dataset(path, broken(), CONFIG)
    assert list(tmp_path.iterdir()) == []
