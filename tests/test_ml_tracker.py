import random

import pytest

from cachepilot.bench.trace import Request
from cachepilot.ml.features import FeatureConfig, FeatureTracker, extract_features


def random_trace(n, seed, objects=30):
    rng = random.Random(seed)
    return [Request(float(i), f"k{rng.randrange(objects)}", 1, 1.0) for i in range(n)]


def test_peek_does_not_change_state_and_matches_the_next_observe():
    tracker = FeatureTracker(FeatureConfig(windows=(5, 20), phase_window=10))
    for req in random_trace(60, 0):
        tracker.observe(req.key, req.size, req.cost)
    before = tracker.t
    first = tracker.peek("k3", 4, 2.5)
    assert tracker.peek("k3", 4, 2.5) == first
    assert tracker.t == before
    assert tracker.observe("k3", 4, 2.5) == first  # peek is "what observe would return now"


def test_peek_of_an_unseen_key_looks_like_a_first_access():
    tracker = FeatureTracker(FeatureConfig(windows=(5, 20), phase_window=10))
    row = dict(zip(tracker.config.feature_names, tracker.peek("new"), strict=True))
    assert row["is_first"] == 1 and row["total_count"] == 0


def test_pruned_window_counts_match_brute_force():
    windows = (3, 10, 30)
    config = FeatureConfig(windows=windows, phase_window=15)
    trace = random_trace(600, 7, objects=12)
    rows = list(extract_features(trace, config))
    names = config.feature_names
    for t in (50, 200, 333, 599):
        key = trace[t].key
        past = [i for i in range(t) if trace[i].key == key]
        row = dict(zip(names, rows[t], strict=True))
        for w in windows:
            assert row[f"count_w{w}"] == sum(1 for i in past if i >= t - w)
        assert row["total_count"] == len(past)


def test_max_keys_bounds_memory_and_forgotten_keys_look_new():
    tracker = FeatureTracker(FeatureConfig(windows=(5,), phase_window=5), max_keys=3)
    for key in ("a", "b", "c", "d", "e"):
        tracker.observe(key)
    assert tracker.tracked_keys == 3
    row = dict(zip(tracker.config.feature_names, tracker.peek("a"), strict=True))
    assert row["is_first"] == 1  # "a" was forgotten
    row = dict(zip(tracker.config.feature_names, tracker.peek("e"), strict=True))
    assert row["is_first"] == 0


def test_invalid_max_keys():
    with pytest.raises(ValueError):
        FeatureTracker(max_keys=0)
