import random

import pytest

from cachepilot.bench.trace import Request
from cachepilot.ml.features import FeatureConfig, extract_features


def as_dicts(keys, config):
    reqs = [Request(float(i), k) for i, k in enumerate(keys)]
    names = config.feature_names
    return [dict(zip(names, row, strict=True)) for row in extract_features(reqs, config)]


def random_trace(n, seed):
    rng = random.Random(seed)
    return [
        Request(float(i), f"k{rng.randrange(30)}", rng.randint(1, 9), rng.uniform(1, 5))
        for i in range(n)
    ]


def test_row_length_matches_feature_names():
    config = FeatureConfig(windows=(5, 20), phase_window=10)
    rows = list(extract_features(random_trace(50, 0), config))
    assert all(len(row) == len(config.feature_names) for row in rows)
    assert config.feature_names[-4:] == (
        "count_w5",
        "count_w20",
        "recent_unique_ratio",
        "recent_new_ratio",
    )


def test_cold_start_row():
    config = FeatureConfig(windows=(2, 5), phase_window=4)
    first = as_dicts(["a"], config)[0]
    assert first == {
        "size": 1, "cost": 1.0, "is_first": 1, "total_count": 0, "time_since_last": 5,
        "age": 0, "iat_mean": 5, "iat_std": 0.0, "overdue_ratio": 1.0,
        "count_w2": 0, "count_w5": 0, "recent_unique_ratio": 1.0, "recent_new_ratio": 1.0,
    }


def test_hand_checked_repeat_access():
    config = FeatureConfig(windows=(2, 5), phase_window=4)
    row = as_dicts(["a", "b", "a", "a"], config)[3]
    assert row["is_first"] == 0
    assert row["total_count"] == 2
    assert row["time_since_last"] == 1
    assert row["age"] == 3
    assert row["iat_mean"] == 2.0
    assert row["iat_std"] == 0.0
    assert row["overdue_ratio"] == 0.5
    assert row["count_w2"] == 1  # only the access at index 2 is within the last 2 requests
    assert row["count_w5"] == 2
    assert row["recent_unique_ratio"] == pytest.approx(2 / 3)
    assert row["recent_new_ratio"] == pytest.approx(2 / 3)


def test_interarrival_mean_and_std():
    config = FeatureConfig(windows=(10,), phase_window=4)
    row = as_dicts(["a", "x", "a", "y", "z", "w", "a", "a"], config)[7]
    assert row["total_count"] == 3
    assert row["iat_mean"] == pytest.approx(3.0)  # gaps 2 and 4
    assert row["iat_std"] == pytest.approx(1.0)
    assert row["time_since_last"] == 1
    assert row["overdue_ratio"] == pytest.approx(1 / 3)
    assert row["count_w10"] == 3


def test_values_are_capped_at_the_largest_window():
    config = FeatureConfig(windows=(3,), phase_window=4)
    row = as_dicts(["a", "x", "y", "z", "w", "v", "a"], config)[6]
    assert row["time_since_last"] == 3  # real distance is 6
    assert row["count_w3"] == 0


def test_phase_features_track_scans_and_repeats():
    config = FeatureConfig(windows=(10,), phase_window=5)
    scan = as_dicts([f"k{i}" for i in range(20)], config)
    assert scan[-1]["recent_unique_ratio"] == 1.0
    assert scan[-1]["recent_new_ratio"] == 1.0
    repeat = as_dicts(["a"] * 10, config)
    assert repeat[-1]["recent_unique_ratio"] == pytest.approx(1 / 5)
    assert repeat[-1]["recent_new_ratio"] == 0.0  # the only first-ever access left the window


def test_features_use_only_the_past():
    """Leakage test: rewriting everything after request m must not change rows 0..m."""
    config = FeatureConfig(windows=(5, 20, 80), phase_window=25)
    trace = random_trace(300, 1)
    full = list(extract_features(trace, config))
    m = 150
    rng = random.Random(2)
    other_future = [
        Request(float(i), f"z{rng.randrange(5)}", 1, 1.0) for i in range(m + 1, len(trace))
    ]
    changed = trace[: m + 1] + other_future
    assert len(changed) == len(trace)
    assert list(extract_features(changed, config))[: m + 1] == full[: m + 1]


def test_features_are_deterministic():
    config = FeatureConfig(windows=(5, 20), phase_window=10)
    trace = random_trace(200, 3)
    assert list(extract_features(trace, config)) == list(extract_features(trace, config))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"windows": ()},
        {"windows": (0, 5)},
        {"windows": (5, 5)},
        {"windows": (10, 5)},
        {"phase_window": 0},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        FeatureConfig(**kwargs)
