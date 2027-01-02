"""The C++ cache must make exactly the same decisions as the pure-Python reference."""

import random

import pytest

pytest.importorskip("cachepilot_native")

from cachepilot import AdaptiveCache, AdaptiveConfig, Cache, FastAdaptiveCache  # noqa: E402
from cachepilot.bench.simulator import simulate  # noqa: E402
from cachepilot.bench.trace import Request  # noqa: E402
from cachepilot.ml.features import FeatureConfig  # noqa: E402
from cachepilot.ml.scorer import LinearScorer  # noqa: E402

CONFIG = FeatureConfig(windows=(5, 20, 80), phase_window=25)
N = len(CONFIG.feature_names)
_NO_LOG = {"is_first", "recent_unique_ratio", "recent_new_ratio"}
LOG_MASK = tuple(name not in _NO_LOG for name in CONFIG.feature_names)


def never_train(rows, labels):  # pragma: no cover - must not be called
    raise AssertionError("trainer should not run")


def random_scorer(seed):
    """A scorer that depends on every feature, so any feature mismatch changes decisions."""
    rng = random.Random(seed)
    weights = tuple(rng.uniform(-0.6, 0.6) for _ in range(N))
    return LinearScorer(weights, rng.uniform(-1.0, 0.5), LOG_MASK)


def build_pair(capacity, scorer, **kwargs):
    kwargs.setdefault("guard", False)
    common = dict(features=CONFIG, trainer=never_train, min_samples=10**9, **kwargs)
    python = AdaptiveCache(capacity, **common)
    native = FastAdaptiveCache(capacity, **common)
    if scorer is not None:
        python._learner.scorer = scorer
        native.set_scorer(list(scorer.weights), scorer.bias, list(scorer.log_mask))
    return python, native


def comparable(stats):
    return {k: v for k, v in stats.items() if k != "train_seconds"}


def assert_same_state(python, native):
    assert native.stats() == python.stats()
    assert len(native) == len(python)
    assert native.current_weight == python.current_weight
    assert comparable(native.adaptive_stats()) == comparable(python.adaptive_stats())


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"admission": False, "eviction_sample": 4},
        {"eviction_sample": 3, "admit_margin": 1.3},
        {"guard": True, "guard_window": 150, "guard_cooldown": 1, "eviction_sample": 5},
        {"max_tracked_keys": 25},
        {"horizon": 17, "guard": True, "guard_window": 90, "guard_margin": 0.0},
    ],
)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_operation_sequences_match_step_by_step(kwargs, seed):
    python, native = build_pair(40, random_scorer(seed), **kwargs)
    rng = random.Random(100 + seed)
    for step in range(6000):
        key = f"k{min(int(rng.expovariate(0.06)), 119)}"
        op = rng.random()
        if op < 0.7:
            got_py, got_native = python.get(key), native.get(key)
            assert got_py == got_native
            if got_py is None:
                weight = rng.choice((1, 1, 2, 3, 7))
                meta = {"cost": rng.choice((1.0, 2.5, 6.0))}
                value = step
                assert python.set(key, value, weight, meta) == native.set(key, value, weight, meta)
        elif op < 0.78:  # set with no preceding get
            weight = rng.randint(1, 5)
            assert python.set(key, step, weight) == native.set(key, step, weight)
        elif op < 0.9:
            assert python.delete(key) == native.delete(key)
        elif op < 0.905:
            python.clear()
            native.clear()
        else:
            assert (key in python) == (key in native)
        if step % 500 == 0:
            assert_same_state(python, native)
    assert_same_state(python, native)


def test_feature_rows_are_bit_identical():
    python, native = build_pair(30, None, max_tracked_keys=None)
    rng = random.Random(9)
    keys = [f"k{i}" for i in range(50)]
    for step in range(3000):
        key = rng.choice(keys[: 10 + step // 100])
        python.get(key)
        native.get(key)
        if step % 7 == 0:
            probe = rng.choice(keys)
            size, cost = rng.randint(1, 9), rng.choice((1.0, 3.5))
            assert tuple(native.peek_features(probe, size, cost)) == python._tracker.peek(
                probe, size, cost
            )


def test_real_training_matches_the_python_implementation():
    pytest.importorskip("sklearn")
    rng = random.Random(4)
    keys = rng.choices(range(1500), weights=[1 / (i + 1) ** 0.9 for i in range(1500)], k=25_000)
    trace = [
        Request(float(i), f"k{k}", 1 + (k % 3), 1.0 + (k % 5)) for i, k in enumerate(keys)
    ]
    options = {"window": 4_000, "retrain_every": 2_500, "min_samples": 1_000}
    python = simulate(AdaptiveCache(120, **options), trace)
    native_cache = FastAdaptiveCache(120, **options)
    native = simulate(native_cache, trace)
    fields = ("hits", "admissions", "rejections", "evictions", "miss_cost", "hit_bytes")
    assert [getattr(native, f) for f in fields] == [getattr(python, f) for f in fields]
    assert native_cache.adaptive_stats()["retrains"] >= 4


def test_trainer_receives_numpy_arrays_and_its_scorer_is_used():
    np = pytest.importorskip("numpy")
    seen = []

    def trainer(rows, labels):
        seen.append((rows.shape, labels.shape, rows.dtype))
        return LinearScorer((0.0,) * N, 0.0, (False,) * N)

    cache = FastAdaptiveCache(
        10, features=CONFIG, trainer=trainer, window=300, retrain_every=100, min_samples=50
    )
    rng = random.Random(0)
    for _ in range(2000):
        key = f"k{rng.randrange(15)}"
        if cache.get(key) is None:
            cache.set(key, 1)
    assert seen and cache.adaptive_stats()["retrains"] == len(seen)
    rows_shape, labels_shape, dtype = seen[0]
    assert rows_shape[1] == N and rows_shape[0] == labels_shape[0] and dtype == np.float64
    assert cache.adaptive_stats()["mode"] in ("model", "fallback")


def test_scorer_with_wrong_number_of_features_is_rejected():
    def bad_trainer(rows, labels):
        return LinearScorer((0.0,), 0.0, (False,))

    cache = FastAdaptiveCache(
        10, features=CONFIG, trainer=bad_trainer, window=300, retrain_every=100, min_samples=50
    )
    rng = random.Random(0)
    with pytest.raises(ValueError, match="features"):
        for _ in range(2000):
            key = f"k{rng.randrange(15)}"
            if cache.get(key) is None:
                cache.set(key, 1)


def test_interface_and_validation():
    cache = FastAdaptiveCache(5, features=CONFIG, trainer=never_train)
    assert isinstance(cache, Cache)
    assert cache.capacity == 5 and cache.current_weight == 0 and len(cache) == 0
    assert cache.get("missing") is None and cache.get("missing", "dflt") == "dflt"
    assert cache.set("a", {"v": 1}, weight=2, metadata={"cost": 3.0}) is True
    assert cache.get("a") == {"v": 1} and "a" in cache and 5 not in cache
    assert cache.current_weight == 2
    assert cache.delete("a") is True and cache.delete("a") is False
    cache.reset_stats()
    assert cache.stats().requests == 0
    with pytest.raises(TypeError):
        cache.get(5)
    with pytest.raises(TypeError):
        cache.set(5, "x")
    for bad in (0, -1, True, 1.5, "2"):
        with pytest.raises(ValueError):
            cache.set("w", 1, weight=bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"eviction_sample": 0},
        {"admit_margin": 0},
        {"guard_window": 0},
        {"guard_cooldown": 0},
        {"window": 0},
        {"max_tracked_keys": 0},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        FastAdaptiveCache(5, features=CONFIG, trainer=never_train, **kwargs)
    with pytest.raises(ValueError):
        FastAdaptiveCache(0, features=CONFIG, trainer=never_train)


def test_from_config_matches_the_python_class():
    config = AdaptiveConfig(
        features=CONFIG, trainer=never_train, window=500, min_samples=10**9, eviction_sample=2
    )
    native = FastAdaptiveCache.from_config(12, config)
    python = AdaptiveCache.from_config(12, config)
    rng = random.Random(1)
    for _ in range(500):
        key = f"k{rng.randrange(30)}"
        assert (native.get(key) is None) == (python.get(key) is None)
        if key not in native:
            native.set(key, 1)
        if key not in python:
            python.set(key, 1)
    assert native.stats() == python.stats()


@pytest.mark.parametrize("seed", [1, 2])
def test_automatic_margin_selection_matches_the_python_implementation(seed):
    python, native = build_pair(
        40,
        random_scorer(seed),
        guard=True,
        guard_window=100,
        guard_cooldown=1,
        guard_margin=0.05,
        admit_arms=(0.25, 0.5, 1.0),
    )
    assert native.adaptive_stats()["admit_margin"] == python.adaptive_stats()["admit_margin"]
    rng = random.Random(seed)
    margins = []
    for step in range(30_000):
        key = f"k{min(int(rng.expovariate(0.03)), 199)}"
        assert python.get(key) == native.get(key)
        if key not in python:
            weight, meta = rng.choice((1, 2, 4)), {"cost": rng.choice((1.0, 3.0))}
            assert python.set(key, step, weight, meta) == native.set(key, step, weight, meta)
        if step % 100 == 99:
            margins.append(python.adaptive_stats()["admit_margin"])
            assert native.adaptive_stats()["admit_margin"] == margins[-1]
    assert_same_state(python, native)
    assert set(margins) == {0.25, 0.5, 1.0}  # the selector really moved between margins
