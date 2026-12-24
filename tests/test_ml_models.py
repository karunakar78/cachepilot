import math
import random

import numpy as np
import pytest

from cachepilot.ml.metrics import summarize
from cachepilot.ml.models import (
    MODEL_NAMES,
    baseline_scores,
    export_logreg,
    make_model,
)

NAMES = ["size", "is_first", "total_count", "time_since_last", "recent_unique_ratio"]


def synthetic(n=600, seed=0):
    rng = random.Random(seed)
    rows, labels = [], []
    for _ in range(n):
        count = rng.randint(0, 50)
        since = rng.randint(1, 1000)
        row = [rng.randint(1, 9), int(count == 0), count, since, rng.random()]
        rows.append(row)
        # frequent and recent objects tend to be reused
        p = 1 / (1 + math.exp(-(0.08 * count - 0.004 * since)))
        labels.append(int(rng.random() < p))
    return np.array(rows, dtype=float), np.array(labels)


def test_summarize_perfect_and_constant_scores():
    y = np.array([0, 0, 1, 1])
    assert summarize(y, np.array([0.1, 0.2, 0.8, 0.9]), probabilistic=False).auc == 1.0
    const = summarize(y, np.full(4, 0.5), probabilistic=True)
    assert const.auc == 0.5
    assert const.logloss == pytest.approx(math.log(2))
    assert const.brier == pytest.approx(0.25)


def test_summarize_single_class_has_undefined_auc():
    metrics = summarize(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9]), probabilistic=True)
    assert math.isnan(metrics.auc)
    assert not math.isnan(metrics.logloss)


def test_baseline_scores_orient_features_so_higher_means_more_reuse():
    X = np.array([[1, 0, 5, 10, 0.5], [1, 0, 1, 900, 0.5]], dtype=float)
    assert baseline_scores("recency", X, NAMES)[0] > baseline_scores("recency", X, NAMES)[1]
    assert baseline_scores("frequency", X, NAMES)[0] > baseline_scores("frequency", X, NAMES)[1]
    with pytest.raises(ValueError):
        baseline_scores("nope", X, NAMES)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        make_model("svm", NAMES)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_learns_the_signal(name):
    X, y = synthetic()
    model = make_model(name, NAMES, seed=0).fit(X[:400], y[:400])
    scores = model.predict_proba(X[400:])[:, 1]
    assert summarize(y[400:], scores, probabilistic=True).auc > 0.7


def test_exported_logreg_matches_sklearn():
    X, y = synthetic()
    model = make_model("logreg", NAMES).fit(X, y)
    scorer = export_logreg(model, NAMES)
    expected = model.predict_proba(X)[:, 1]
    got = [scorer.predict_proba(row) for row in X.tolist()]
    assert got == pytest.approx(expected, abs=1e-9)


def test_exported_scorer_handles_extreme_inputs_without_overflow():
    X, y = synthetic()
    scorer = export_logreg(make_model("logreg", NAMES).fit(X, y), NAMES)
    for row in ([1, 0, 10**9, 1, 0.5], [1, 1, 0, 10**9, 0.5]):
        assert 0.0 <= scorer.predict_proba(row) <= 1.0
