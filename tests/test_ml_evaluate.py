import math
import random

import numpy as np
import pytest

from cachepilot.bench.trace import Request
from cachepilot.ml.data import load_dataset
from cachepilot.ml.dataset import build_dataset, write_dataset
from cachepilot.ml.evaluate import (
    ModelScore,
    compare_models,
    select_model,
    subsample,
    transfer_experiment,
)
from cachepilot.ml.features import FeatureConfig
from cachepilot.ml.metrics import Metrics

CONFIG = FeatureConfig(windows=(5, 20, 80), phase_window=25)


def zipfish_trace(n=3000, objects=100, seed=0):
    rng = random.Random(seed)
    weights = [1 / (i + 1) for i in range(objects)]
    keys = rng.choices(range(objects), weights=weights, k=n)
    return [Request(float(i), f"k{k}") for i, k in enumerate(keys)]


@pytest.fixture
def dataset_path(tmp_path):
    path = tmp_path / "ds.csv"
    write_dataset(path, build_dataset(zipfish_trace(), 20, CONFIG), CONFIG)
    return path


def score(name, auc, single_us, kind="model"):
    return ModelScore(name, kind, "val", Metrics(auc=auc), single_us=single_us)


def test_select_model_prefers_cheapest_within_tolerance():
    rows = [score("a", 0.90, 5000), score("b", 0.897, 100), score("c", 0.80, 1)]
    assert select_model(rows, 0.005) == "b"  # c is cheapest but far too weak
    assert select_model(rows, 0.0) == "a"
    assert select_model(rows, 0.2) == "c"


def test_select_model_ignores_baselines_and_undefined_auc():
    rows = [score("prior", 0.99, 0, kind="baseline"), score("a", math.nan, 1), score("b", 0.7, 9)]
    assert select_model(rows, 0.005) == "b"
    with pytest.raises(ValueError):
        select_model([score("a", math.nan, 1)], 0.005)


def test_subsample_is_strided_and_bounded():
    X, y = np.arange(100).reshape(100, 1), np.arange(100)
    Xs, ys = subsample(X, y, 30)
    assert len(ys) <= 30 and list(ys[:3]) == [0, 4, 8]
    assert subsample(X, y, None)[1] is y
    assert subsample(X, y, 500)[1] is y


def test_compare_models_end_to_end(dataset_path):
    result = compare_models(load_dataset(dataset_path), seed=0, max_train_rows=None)
    names = {r.name for r in result.val}
    assert {"prior", "recency", "frequency", "logreg", "rf", "hgb"} <= names
    assert result.selected in {"logreg", "rf", "hgb"}
    assert [r.name for r in result.test][-1] == result.selected
    assert all(r.split == "test" for r in result.test)
    prior = next(r for r in result.val if r.name == "prior")
    best = max(r.metrics.auc for r in result.val if r.kind == "model")
    assert prior.metrics.auc == 0.5 and best > 0.7
    logreg = next(r for r in result.val if r.name == "logreg")
    assert logreg.exported_us < logreg.single_us  # the plain-Python export is the cheap path


def test_compare_is_deterministic_for_a_seed(dataset_path):
    df = load_dataset(dataset_path)
    a = compare_models(df, models=("rf",), seed=3)
    b = compare_models(df, models=("rf",), seed=3)
    assert [(r.name, r.metrics.auc) for r in a.val] == [(r.name, r.metrics.auc) for r in b.val]


def test_transfer_experiment_reports_every_pair(tmp_path):
    frames = {}
    for name, seed in (("a", 1), ("b", 2), ("c", 3)):
        path = tmp_path / f"{name}.csv"
        write_dataset(path, build_dataset(zipfish_trace(seed=seed), 20, CONFIG), CONFIG)
        frames[name] = load_dataset(path)
    rows = transfer_experiment(frames, models=("logreg",), max_train_rows=None)
    assert {r.workload for r in rows} == {"a", "b", "c"}
    assert len(rows) == 3 * (1 + 2 + 1)  # prior + 2 heuristics + 1 model per held-out workload
    heuristic = next(r for r in rows if r.name == "recency")
    assert heuristic.in_family == heuristic.transfer  # no training, so no transfer gap
    model = next(r for r in rows if r.name == "logreg")
    assert model.in_family.auc > 0.7 and model.transfer.auc > 0.7


def test_transfer_needs_two_datasets_with_matching_columns(tmp_path, dataset_path):
    df = load_dataset(dataset_path)
    with pytest.raises(ValueError, match="at least two"):
        transfer_experiment({"a": df})
    other = df.drop(columns=["count_w5"])
    with pytest.raises(ValueError, match="different feature columns"):
        transfer_experiment({"a": df, "b": other})
