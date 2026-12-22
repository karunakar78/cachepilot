from collections import Counter

import pytest

from cachepilot.bench.workloads import (
    WORKLOAD_NAMES,
    bursty,
    generate,
    loop,
    make_catalog,
    scan,
    shifting_zipf,
    zipf,
)


def keys(requests):
    return [r.key for r in requests]


def test_catalog_fixed_and_variable():
    fixed = make_catalog(5)
    assert fixed.sizes == (1,) * 5
    assert fixed.costs == (1.0,) * 5
    var = make_catalog(100, variable=True, seed=3)
    assert var == make_catalog(100, variable=True, seed=3)
    assert all(s >= 1 for s in var.sizes)
    assert len(set(var.sizes)) > 1
    assert all(1.0 <= c <= 10.0 for c in var.costs)


@pytest.mark.parametrize("name", WORKLOAD_NAMES)
def test_every_workload_is_deterministic_and_well_formed(name):
    catalog = make_catalog(200, seed=1)
    a = list(generate(name, catalog, 1000, seed=7, loop_size=50))
    b = list(generate(name, catalog, 1000, seed=7, loop_size=50))
    assert a == b
    assert len(a) == 1000
    stamps = [r.timestamp for r in a]
    assert stamps == sorted(stamps)
    assert all(r.key.startswith("obj") for r in a)


def test_unknown_workload_name():
    with pytest.raises(ValueError, match="unknown workload"):
        generate("nope", make_catalog(5), 10)


def test_different_seeds_give_different_zipf_traces():
    catalog = make_catalog(200)
    assert list(zipf(catalog, 500, seed=1)) != list(zipf(catalog, 500, seed=2))


def test_scan_visits_each_object_once_in_order():
    assert keys(scan(make_catalog(10), 10)) == [f"obj{i}" for i in range(10)]


def test_loop_cycles_through_loop_size_objects():
    got = keys(loop(make_catalog(10), 9, loop_size=3))
    assert got == ["obj0", "obj1", "obj2"] * 3


def test_loop_size_larger_than_catalog_is_rejected():
    with pytest.raises(ValueError):
        list(loop(make_catalog(5), 10, loop_size=6))


def test_zipf_is_skewed_towards_low_ranks():
    counts = Counter(keys(zipf(make_catalog(1000), 20000, alpha=1.0, seed=0)))
    assert counts["obj0"] > 3 * counts["obj10"]
    assert counts["obj10"] > counts["obj500"]


def test_burst_concentrates_on_hot_set():
    reqs = list(
        bursty(make_catalog(500), 70, hot_set=5, burst_len=50, calm_len=10, hot_prob=1.0, seed=0)
    )
    assert len(reqs) == 70
    assert len({r.key for r in reqs[10:60]}) <= 5


def test_shift_changes_the_hottest_object_between_phases():
    reqs = list(shifting_zipf(make_catalog(1000), 4000, alpha=1.2, phases=2, seed=0))
    first = Counter(keys(reqs[:2000])).most_common(1)[0][0]
    second = Counter(keys(reqs[2000:])).most_common(1)[0][0]
    assert first != second


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        list(shifting_zipf(make_catalog(5), 10, phases=0))
    with pytest.raises(ValueError):
        list(bursty(make_catalog(5), 10, hot_set=6))
    with pytest.raises(ValueError):
        list(zipf(make_catalog(5), 10, alpha=-1))
