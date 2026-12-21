"""Behaviour every cache policy must satisfy."""

import random

import pytest

from cachepilot import FIFOCache, LFUCache, LRUCache


@pytest.fixture(params=[LRUCache, LFUCache, FIFOCache], ids=lambda c: c.__name__)
def cache_cls(request):
    return request.param


def test_set_then_get(cache_cls):
    c = cache_cls(2)
    assert c.set("a", 1) is True
    assert c.get("a") == 1


def test_miss_returns_default_and_counts(cache_cls):
    c = cache_cls(2)
    assert c.get("x") is None
    assert c.get("x", default=42) == 42
    s = c.stats()
    assert (s.hits, s.misses) == (0, 2)


def test_contains_has_no_side_effects(cache_cls):
    c = cache_cls(2)
    c.set("a", 1)
    assert "a" in c
    assert "b" not in c
    s = c.stats()
    assert (s.hits, s.misses) == (0, 0)


def test_cached_none_is_distinguishable_from_miss(cache_cls):
    c = cache_cls(2)
    c.set("a", None)
    assert c.get("a", default="missing") is None
    assert c.stats().hits == 1


def test_delete(cache_cls):
    c = cache_cls(2)
    c.set("a", 1)
    assert c.delete("a") is True
    assert c.delete("a") is False
    assert "a" not in c
    assert c.current_weight == 0
    assert c.stats().evictions == 0


def test_clear_keeps_stats_and_cache_stays_usable(cache_cls):
    c = cache_cls(2)
    c.set("a", 1)
    c.get("a")
    c.clear()
    assert len(c) == 0
    assert c.current_weight == 0
    assert c.stats().hits == 1
    c.set("b", 2)
    assert c.get("b") == 2


def test_capacity_is_measured_in_weight(cache_cls):
    c = cache_cls(10)
    c.set("a", 1, weight=4)
    c.set("b", 2, weight=4)
    assert c.current_weight == 8
    c.set("c", 3, weight=4)  # 12 > 10, so exactly one 4-weight entry must go
    assert c.current_weight == 8
    assert len(c) == 2
    assert c.stats().evictions == 1


def test_object_larger_than_capacity_is_rejected(cache_cls):
    c = cache_cls(5)
    assert c.set("big", 1, weight=6) is False
    assert "big" not in c
    s = c.stats()
    assert (s.rejections, s.admissions) == (1, 0)


def test_rejected_overwrite_drops_stale_value(cache_cls):
    c = cache_cls(5)
    c.set("a", "old")
    assert c.set("a", "new", weight=6) is False
    assert "a" not in c


def test_overwrite_updates_value_and_weight(cache_cls):
    c = cache_cls(10)
    c.set("a", 1, weight=3)
    c.set("a", 2, weight=5)
    assert c.get("a") == 2
    assert len(c) == 1
    assert c.current_weight == 5


@pytest.mark.parametrize("bad", [0, -1, 1.5, "3", True])
def test_invalid_capacity(cache_cls, bad):
    with pytest.raises(ValueError):
        cache_cls(bad)


@pytest.mark.parametrize("bad", [0, -1, 2.5])
def test_invalid_weight(cache_cls, bad):
    c = cache_cls(5)
    with pytest.raises(ValueError):
        c.set("a", 1, weight=bad)


def test_stats_returns_a_snapshot(cache_cls):
    c = cache_cls(2)
    snap = c.stats()
    c.set("a", 1)
    assert snap.admissions == 0
    assert c.stats().admissions == 1


def test_stats_ratios_and_reset(cache_cls):
    c = cache_cls(2)
    assert c.stats().hit_ratio == 0.0
    c.set("a", 1)
    c.get("a")
    c.get("b")
    s = c.stats()
    assert (s.requests, s.hit_ratio, s.miss_ratio) == (2, 0.5, 0.5)
    c.reset_stats()
    assert c.stats().requests == 0
    assert "a" in c


def test_randomized_operations_keep_invariants(cache_cls):
    rng = random.Random(1234)
    c = cache_cls(20)
    for _ in range(5000):
        key = rng.randrange(50)
        op = rng.random()
        if op < 0.5:
            c.get(key)
        elif op < 0.9:
            c.set(key, key, weight=rng.randint(1, 25))
        else:
            c.delete(key)
        assert c.current_weight <= c.capacity
        assert c.current_weight == sum(e.weight for e in c._data.values())
    # Deleting everything through the public API fails loudly if policy state drifted.
    for key in list(c._data):
        assert c.delete(key)
    assert len(c) == 0
    assert c.current_weight == 0
    c.set("x", 1)
    assert c.get("x") == 1
