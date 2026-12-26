import random

import pytest

from cachepilot.bench.trace import Request
from cachepilot.ml.features import FeatureConfig, FeatureTracker, extract_features
from cachepilot.ml.labels import next_access_indices, reuse_labels
from cachepilot.ml.learner import OnlineLearner
from cachepilot.ml.scorer import LinearScorer

CONFIG = FeatureConfig(windows=(5, 20, 80), phase_window=25)


def scorer():
    n = len(CONFIG.feature_names)
    return LinearScorer((0.0,) * n, 0.0, (False,) * n)


def never_train(rows, labels):  # pragma: no cover - must not be called
    raise AssertionError("trainer should not run")


def run(keys, horizon, **kwargs):
    learner = OnlineLearner(horizon, kwargs.pop("trainer", never_train), **kwargs)
    for t, key in enumerate(keys):
        learner.observe(t, key, [float(t)])
    return learner


def test_label_is_positive_only_if_the_next_access_is_within_the_horizon():
    # "a" is requested again 3 requests later; horizon 3 counts it, horizon 2 does not
    keys = ["a", "x", "y", "a", "p", "q", "r", "s", "t"]
    rows3 = {int(r[0]): label for r, label in run(keys, 3, window=100).matured()}
    rows2 = {int(r[0]): label for r, label in run(keys, 2, window=100).matured()}
    assert rows3[0] == 1
    assert rows2[0] == 0


def test_only_matured_rows_enter_the_buffer():
    keys = [f"k{i % 7}" for i in range(50)]
    learner = run(keys, 10, window=1000)
    # after observing request 49, records with t + 10 < 49 have matured, i.e. t <= 38
    assert sorted(int(r[0]) for r, _ in learner.matured()) == list(range(39))


def test_online_training_data_equals_the_offline_dataset():
    rng = random.Random(5)
    trace = [Request(float(i), f"k{rng.randrange(40)}") for i in range(500)]
    horizon = 12
    offline_rows = list(extract_features(trace, CONFIG))
    offline_labels = reuse_labels(next_access_indices([r.key for r in trace]), horizon)

    tracker = FeatureTracker(CONFIG)
    learner = OnlineLearner(horizon, never_train, window=10_000)
    for t, req in enumerate(trace):
        row = list(tracker.observe(req.key, req.size, req.cost))
        learner.observe(t, req.key, row)
    matured = learner.matured()
    assert matured  # sanity
    for index, (row, label) in enumerate(matured):
        assert tuple(row) == offline_rows[index]
        assert label == offline_labels[index]


def test_rows_patched_after_observe_reach_the_buffer():
    learner = OnlineLearner(2, never_train, window=100)
    row = [1.0, 1.0]
    learner.observe(0, "a", row)
    row[0], row[1] = 9.0, 4.0  # size and cost learned later, as AdaptiveCache.set does
    for t, key in enumerate(["x", "y", "z", "w"], start=1):
        learner.observe(t, key, [0.0, 0.0])
    assert learner.matured()[0][0] == [9.0, 4.0]


def test_retraining_respects_min_samples_interval_and_single_class():
    calls = []

    def trainer(rows, labels):
        calls.append((len(rows), sum(labels)))
        return scorer()

    learner = OnlineLearner(5, trainer, window=1000, retrain_every=40, min_samples=20)
    # k0 and k1 return every 4 requests (within the horizon of 5); the u keys never return
    for t in range(200):
        learner.observe(t, f"k{t % 2}" if t % 4 < 2 else f"u{t}", [0.0])
        learner.maybe_retrain(t)
    assert learner.retrains == len(calls) >= 3
    assert calls[0][0] >= 20  # never before min_samples matured rows exist
    assert all(0 < pos < n for n, pos in calls)
    assert learner.scorer is not None and learner.train_seconds >= 0

    never = OnlineLearner(2, trainer, window=100, retrain_every=5, min_samples=5)
    for t in range(60):
        never.observe(t, f"unique{t}", [0.0])  # every label is 0
        never.maybe_retrain(t)
    assert never.retrains == 0 and never.scorer is None


def test_window_bounds_the_buffer():
    learner = run([f"k{i}" for i in range(300)], 5, window=50)
    assert learner.buffered == 50


@pytest.mark.parametrize(
    "kwargs", [{"horizon": 0}, {"window": 0}, {"retrain_every": 0}, {"min_samples": 0}]
)
def test_invalid_parameters(kwargs):
    params = {"horizon": 5, "window": 10, "retrain_every": 10, "min_samples": 10, **kwargs}
    horizon = params.pop("horizon")
    with pytest.raises(ValueError):
        OnlineLearner(horizon, never_train, **params)
