import pytest

from cachepilot import FIFOCache, LRUCache
from cachepilot.bench.simulator import simulate
from cachepilot.bench.trace import Request


def reqs(keys, size=1, cost=1.0):
    return [Request(float(i), k, size, cost) for i, k in enumerate(keys)]


def test_lru_hand_checked_sequence():
    # a miss, b miss, a hit, c miss (evicts b), b miss (evicts a)
    result = simulate(LRUCache(2), reqs("abacb"))
    assert (result.requests, result.hits) == (5, 1)
    assert result.evictions == 2
    assert result.miss_cost == 4.0
    assert result.hit_ratio == 0.2


def test_lru_and_fifo_get_no_hits_on_a_loop_larger_than_capacity():
    trace = reqs("abcd" * 5)
    assert simulate(LRUCache(3), trace).hits == 0
    assert simulate(FIFOCache(3), trace).hits == 0


def test_loop_that_fits_hits_after_warmup():
    result = simulate(LRUCache(4), reqs("abcd" * 5))
    assert result.hits == 16
    assert result.hit_ratio == 0.8


def test_byte_hit_ratio_is_weighted_by_size():
    trace = [Request(0.0, "big", 10), Request(1.0, "big", 10), Request(2.0, "small", 1)]
    result = simulate(LRUCache(20), trace)
    assert result.hit_ratio == pytest.approx(1 / 3)
    assert result.byte_hit_ratio == pytest.approx(10 / 21)


def test_object_larger_than_capacity_never_hits():
    result = simulate(LRUCache(5), [Request(0.0, "x", 9), Request(1.0, "x", 9)])
    assert result.hits == 0
    assert result.rejections == 2


def test_latency_summary_is_ordered():
    result = simulate(LRUCache(10), reqs("ab" * 50))
    assert 0 <= result.p50_us <= result.p95_us <= result.p99_us
    assert result.mean_us >= 0


def test_empty_trace():
    result = simulate(LRUCache(3), [])
    assert result.requests == 0
    assert result.hit_ratio == 0.0
    assert result.byte_hit_ratio == 0.0
    assert result.p99_us == 0.0


def test_policy_name_defaults_to_class_name():
    assert simulate(LRUCache(2), reqs("a")).policy == "LRUCache"
    assert simulate(LRUCache(2), reqs("a"), policy_name="lru").policy == "lru"
