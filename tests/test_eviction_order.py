"""Policy-specific eviction behaviour."""

from cachepilot import FIFOCache, LFUCache, LRUCache


def present(cache, universe):
    return {k for k in universe if k in cache}


def fill(cache, keys):
    for k in keys:
        cache.set(k, k)


def test_lru_evicts_least_recently_used():
    c = LRUCache(3)
    fill(c, "abc")
    c.get("a")  # b is now the oldest
    c.set("d", "d")
    assert present(c, "abcd") == {"a", "c", "d"}


def test_lru_overwrite_counts_as_use():
    c = LRUCache(3)
    fill(c, "abc")
    c.set("a", "new")
    c.set("d", "d")
    assert present(c, "abcd") == {"a", "c", "d"}


def test_fifo_ignores_hits():
    c = FIFOCache(3)
    fill(c, "abc")
    c.get("a")  # would save a under LRU, not under FIFO
    c.set("d", "d")
    assert present(c, "abcd") == {"b", "c", "d"}


def test_lfu_evicts_least_frequently_used():
    c = LFUCache(3)
    fill(c, "abc")
    c.get("a")
    c.get("a")
    c.get("b")
    c.set("d", "d")  # c has the lowest frequency
    assert present(c, "abcd") == {"a", "b", "d"}


def test_lfu_ties_go_to_least_recently_used():
    c = LFUCache(2)
    fill(c, "ab")
    c.get("a")
    c.get("b")  # both frequency 2; a reached it first
    c.set("c", "c")
    assert present(c, "abc") == {"b", "c"}


def test_lfu_evicts_across_frequency_buckets():
    c = LFUCache(4)
    fill(c, "abcd")
    c.get("a")
    c.get("a")  # a: 3
    c.get("b")  # b: 2; c, d: 1
    c.set("e", "e", weight=3)  # must evict c, d (bucket 1 empties), then b (bucket 2)
    assert present(c, "abcde") == {"a", "e"}
    assert c.current_weight == 4
