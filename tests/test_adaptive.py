import random

import pytest

from cachepilot import LRUCache
from cachepilot.bench.simulator import simulate
from cachepilot.bench.trace import Request
from cachepilot.ml.features import FeatureConfig
from cachepilot.ml.scorer import LinearScorer
from cachepilot.policies.adaptive import AdaptiveCache, AdaptiveConfig

CONFIG = FeatureConfig(windows=(5, 20, 80), phase_window=25)
NAMES = CONFIG.feature_names
_NO_LOG = {"is_first", "recent_unique_ratio", "recent_new_ratio"}


def never_train(rows, labels):  # pragma: no cover - must not be called
    raise AssertionError("trainer should not run")


def count_scorer(weight=2.0, bias=-3.0):
    """p(reuse) rises with how often an object was seen (weight < 0 inverts it)."""
    weights = [0.0] * len(NAMES)
    weights[NAMES.index("total_count")] = weight
    return LinearScorer(
        tuple(weights), bias, tuple(name not in _NO_LOG for name in NAMES)
    )


def make_cache(capacity, scorer=None, **kwargs):
    """Adaptive cache whose model is injected by hand, so tests are fast and deterministic."""
    kwargs.setdefault("guard", False)
    cache = AdaptiveCache(
        capacity, features=CONFIG, trainer=never_train, min_samples=10**9, **kwargs
    )
    cache._learner.scorer = scorer
    return cache


def touch(cache, key, times=1, **set_kwargs):
    """Request a key the way the simulator does: get, then set on a miss."""
    for _ in range(times):
        if cache.get(key) is None:
            cache.set(key, 1, **set_kwargs)


def zipf_requests(n, objects, seed, alpha=1.0):
    rng = random.Random(seed)
    weights = [1 / (i + 1) ** alpha for i in range(objects)]
    keys = rng.choices(range(objects), weights=weights, k=n)
    return [Request(float(i), f"k{k}") for i, k in enumerate(keys)]


def test_without_a_model_it_behaves_exactly_like_lru():
    rng = random.Random(3)
    trace = [
        Request(float(i), f"k{rng.randrange(60)}", rng.randint(1, 3), 1.0) for i in range(3000)
    ]
    expected = simulate(LRUCache(30), trace)
    actual = simulate(make_cache(30), trace)
    fields = ("hits", "admissions", "rejections", "evictions", "miss_cost")
    assert [getattr(actual, f) for f in fields] == [getattr(expected, f) for f in fields]


def test_a_one_hit_wonder_is_rejected_but_a_proven_object_eventually_gets_in():
    cache = make_cache(3, count_scorer())
    for key in "abc":
        touch(cache, key, times=10)  # three frequently used objects fill the cache
    touch(cache, "x")  # first sighting: looks like a one-hit wonder
    assert "x" not in cache and all(k in cache for k in "abc")
    assert cache.stats().rejections == 1

    attempts = 0
    while "d" not in cache and attempts < 40:
        touch(cache, "d")
        attempts += 1
    assert "d" in cache
    assert attempts >= 10  # it had to prove itself first
    assert cache.stats().rejections >= 10


def test_sampled_eviction_removes_the_lowest_value_candidate_not_just_the_oldest():
    cache = make_cache(3, count_scorer(), admission=False, eviction_sample=3)
    touch(cache, "a", times=10)
    touch(cache, "b", times=1)
    touch(cache, "c", times=10)  # LRU order is now a, b, c; "a" is oldest but valuable
    touch(cache, "d")
    assert "b" not in cache
    assert all(k in cache for k in "acd")


def test_plain_lru_eviction_when_sampling_is_off():
    cache = make_cache(3, count_scorer(), admission=False, eviction_sample=1)
    touch(cache, "a", times=10)
    touch(cache, "b", times=1)
    touch(cache, "c", times=10)
    touch(cache, "d")
    assert "a" not in cache  # the oldest goes, whatever its value


def test_value_density_prefers_small_and_expensive_objects():
    cache = make_cache(10, count_scorer(weight=0.0, bias=0.0))  # p = 0.5 for everyone
    touch(cache, "big", weight=8, metadata={"cost": 1.0})
    touch(cache, "small", weight=2, metadata={"cost": 1.0})
    assert cache._value("small") > cache._value("big")
    touch(cache, "dear", weight=2, metadata={"cost": 5.0})
    assert cache._value("dear") > cache._value("small")


def test_guard_falls_back_to_lru_when_the_model_does_worse():
    trace = zipf_requests(20_000, objects=300, seed=1)
    inverted = count_scorer(weight=-3.0, bias=4.0)  # prefers rarely used objects: harmful
    kwargs = {"eviction_sample": 8, "guard_window": 500, "guard_cooldown": 1}
    unguarded = make_cache(30, inverted, **kwargs)
    guarded = make_cache(30, inverted, **{**kwargs, "guard": True})
    lru_hits = simulate(LRUCache(30), trace).hits
    bad = simulate(unguarded, trace).hits
    good = simulate(guarded, trace).hits
    assert bad < lru_hits  # the injected model really is harmful
    assert guarded.fallbacks >= 1
    assert good > bad
    assert good >= 0.9 * lru_hits  # damage is limited to a few percent of LRU
    assert guarded.adaptive_stats()["fallbacks"] == guarded.fallbacks


def test_get_then_set_patches_size_and_cost_into_the_training_row():
    cache = make_cache(100)
    assert cache.get("a") is None
    cache.set("a", 1, weight=7, metadata={"cost": 3.0})
    row = cache._learner._pending[-1].row
    assert row[0] == 7 and row[1] == 3.0


def test_set_without_a_preceding_get_still_works():
    cache = make_cache(5, count_scorer())
    assert cache.set("warm", 1) is True
    assert cache.get("warm") == 1


def test_delete_and_clear_reach_the_shadow_cache():
    cache = make_cache(5, guard=True)
    touch(cache, "a")
    assert "a" in cache._shadow
    cache.delete("a")
    assert "a" not in cache._shadow
    touch(cache, "b")
    cache.clear()
    assert len(cache._shadow) == 0 and len(cache) == 0


def test_randomised_operations_keep_weight_accounting_correct():
    rng = random.Random(11)
    cache = make_cache(25, count_scorer(), eviction_sample=4, guard=True, guard_window=200)
    for _ in range(4000):
        key = f"k{rng.randrange(40)}"
        op = rng.random()
        if op < 0.6:
            touch(cache, key, weight=rng.randint(1, 6), metadata={"cost": rng.uniform(1, 5)})
        elif op < 0.9:
            cache.get(key)
        elif op < 0.98:
            cache.delete(key)
        else:
            cache.clear()
        assert cache.current_weight <= cache.capacity
        assert cache.current_weight == sum(e.weight for e in cache._data.values())
        assert set(cache._order) == set(cache._data)


def test_real_training_learns_and_beats_lru_on_a_skewed_workload():
    pytest.importorskip("sklearn")
    trace = zipf_requests(30_000, objects=2000, seed=4, alpha=0.9)
    cache = AdaptiveCache(100, window=5_000, retrain_every=3_000, min_samples=1_000)
    adaptive = simulate(cache, trace)
    lru = simulate(LRUCache(100), trace)
    stats = cache.adaptive_stats()
    assert stats["retrains"] >= 3
    assert stats["mode"] in ("model", "fallback")
    assert adaptive.hit_ratio > lru.hit_ratio


def test_adaptive_stats_start_in_warmup():
    stats = make_cache(5).adaptive_stats()
    assert stats["mode"] == "warmup" and stats["retrains"] == 0 and stats["requests"] == 0


@pytest.mark.parametrize(
    "kwargs",
    [{"eviction_sample": 0}, {"admit_margin": 0}, {"guard_window": 0}, {"guard_cooldown": 0}],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        make_cache(5, **kwargs)


# ---- automatic admission margin ------------------------------------------------------------


def test_margin_selection_tries_every_margin_then_prefers_the_best():
    cache = make_cache(5, guard=True, admit_arms=(0.25, 0.5, 1.0))
    assert cache._arms == (0.25, 0.5, 1.0) and cache._admit_margin == 0.25
    cache._select_margin(0.10)  # scored 0.25 -> next untried
    assert cache._admit_margin == 0.5
    cache._select_margin(-0.50)
    assert cache._admit_margin == 1.0
    for _ in range(3):  # windows 3-5: all tried, so the best (1.0) runs
        cache._select_margin(0.30)
        assert cache._admit_margin == 1.0
    cache._select_margin(0.30)  # window 6: trial of the first other margin
    assert cache._admit_margin == 0.25
    cache._select_margin(0.10)
    assert cache._admit_margin == 1.0


def test_margin_selection_settles_on_the_best_margin():
    cache = make_cache(5, guard=True, admit_arms=(0.25, 0.5, 1.0))
    lead = {0.25: -0.02, 0.5: 0.0, 1.0: 0.05}
    used = []
    for _ in range(100):
        used.append(cache._admit_margin)
        cache._select_margin(lead[cache._admit_margin])
    assert used.count(1.0) >= 75 and 0.25 in used and 0.5 in used  # trials continue


def test_margin_selection_follows_a_change_in_what_works():
    cache = make_cache(5, guard=True, admit_arms=(0.25, 0.5, 1.0))
    lead = {0.25: 0.05, 0.5: 0.0, 1.0: -0.05}
    tail = []
    for window in range(300):
        if window == 100:  # the workload changes: strict admission now wins
            lead = {0.25: -0.05, 0.5: 0.0, 1.0: 0.05}
        if window >= 250:
            tail.append(cache._admit_margin)
        cache._select_margin(lead[cache._admit_margin])
    assert tail.count(1.0) >= 40


def test_automatic_margin_runs_and_a_fixed_margin_never_moves():
    pytest.importorskip("sklearn")
    trace = zipf_requests(20_000, objects=1500, seed=5, alpha=0.9)
    options = {"window": 4_000, "retrain_every": 2_000, "min_samples": 800, "guard_window": 300}
    auto, fixed = AdaptiveCache(80, **options), AdaptiveCache(80, admit_margin=0.7, **options)
    seen = set()
    for cache, margins in ((auto, seen), (fixed, set())):
        for req in trace:
            if cache.get(req.key) is None:
                cache.set(req.key, 1)
            margins.add(cache._admit_margin)
    assert seen == {0.25, 0.5}
    assert fixed.adaptive_stats()["admit_margin"] == 0.7 and fixed._arms == ()
    assert auto.adaptive_stats()["admit_margin"] in (0.25, 0.5)


def test_automatic_margin_needs_the_guard_and_validates_its_arms():
    assert make_cache(5, guard=False).adaptive_stats()["admit_margin"] == 1.0
    assert make_cache(5, admit_arms=(0.4,)).adaptive_stats()["admit_margin"] == 0.4
    for bad in ((), (0.5, 0), (-1.0, 1.0)):
        with pytest.raises(ValueError, match="admit_arms"):
            make_cache(5, admit_arms=bad)
    assert AdaptiveConfig().admit_margin is None
    assert AdaptiveConfig().admit_arms == (0.25, 0.5)
    assert AdaptiveCache.from_config(5, AdaptiveConfig(admit_margin=2.0))._admit_margin == 2.0
