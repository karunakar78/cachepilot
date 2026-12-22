"""Synthetic workload generators.

Every generator is deterministic for a given seed and uses logical time: the
timestamp of request ``t`` is ``float(t)``.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate

from cachepilot.bench.trace import Request

WORKLOAD_NAMES = ("zipf", "scan", "loop", "bursty", "shift")


@dataclass(frozen=True, slots=True)
class Catalog:
    """The universe of objects: per-object size and retrieval cost."""

    sizes: tuple[int, ...]
    costs: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.sizes)

    def request(self, index: int, timestamp: float) -> Request:
        return Request(timestamp, f"obj{index}", self.sizes[index], self.costs[index])


def make_catalog(num_objects: int, *, variable: bool = False, seed: int = 0) -> Catalog:
    """Build a catalog. ``variable=False``: every object has size 1 and cost 1.0.

    ``variable=True``: log-normal sizes (median ~20) and uniform costs in [1, 10].
    """
    if num_objects <= 0:
        raise ValueError("num_objects must be positive")
    if not variable:
        return Catalog((1,) * num_objects, (1.0,) * num_objects)
    rng = random.Random(seed)
    sizes = tuple(max(1, int(rng.lognormvariate(3.0, 1.0))) for _ in range(num_objects))
    costs = tuple(round(rng.uniform(1.0, 10.0), 3) for _ in range(num_objects))
    return Catalog(sizes, costs)


def _zipf_cum_weights(n: int, alpha: float) -> list[float]:
    if alpha < 0:
        raise ValueError("alpha must be >= 0")
    return list(accumulate(1.0 / (rank**alpha) for rank in range(1, n + 1)))


def zipf(
    catalog: Catalog, num_requests: int, *, alpha: float = 0.9, seed: int = 0
) -> Iterator[Request]:
    """Static Zipf popularity: object ``i`` has weight ``1 / (i + 1) ** alpha``."""
    rng = random.Random(seed)
    cum = _zipf_cum_weights(len(catalog), alpha)
    picks = rng.choices(range(len(catalog)), cum_weights=cum, k=num_requests)
    for t, index in enumerate(picks):
        yield catalog.request(index, float(t))


def scan(catalog: Catalog, num_requests: int) -> Iterator[Request]:
    """Sequential scan over the catalog (wraps if num_requests > len(catalog))."""
    for t in range(num_requests):
        yield catalog.request(t % len(catalog), float(t))


def loop(catalog: Catalog, num_requests: int, *, loop_size: int) -> Iterator[Request]:
    """Cycle through the first ``loop_size`` objects forever (LRU's worst case)."""
    if not 0 < loop_size <= len(catalog):
        raise ValueError("loop_size must be between 1 and the catalog size")
    for t in range(num_requests):
        yield catalog.request(t % loop_size, float(t))


def bursty(
    catalog: Catalog,
    num_requests: int,
    *,
    alpha: float = 0.9,
    hot_set: int = 20,
    burst_len: int = 200,
    calm_len: int = 800,
    hot_prob: float = 0.9,
    seed: int = 0,
) -> Iterator[Request]:
    """Calm Zipf traffic interrupted by bursts concentrated on a fresh random hot set."""
    n = len(catalog)
    if not 0 < hot_set <= n:
        raise ValueError("hot_set must be between 1 and the catalog size")
    if burst_len <= 0 or calm_len <= 0:
        raise ValueError("burst_len and calm_len must be positive")
    rng = random.Random(seed)
    cum = _zipf_cum_weights(n, alpha)
    population = range(n)
    t = 0
    while t < num_requests:
        for _ in range(min(calm_len, num_requests - t)):
            index = rng.choices(population, cum_weights=cum)[0]
            yield catalog.request(index, float(t))
            t += 1
        hot = rng.sample(population, hot_set)
        for _ in range(min(burst_len, num_requests - t)):
            if rng.random() < hot_prob:
                index = rng.choice(hot)
            else:
                index = rng.choices(population, cum_weights=cum)[0]
            yield catalog.request(index, float(t))
            t += 1


def shifting_zipf(
    catalog: Catalog,
    num_requests: int,
    *,
    alpha: float = 0.9,
    phases: int = 4,
    seed: int = 0,
) -> Iterator[Request]:
    """Zipf whose popularity ranking is reshuffled at each phase boundary."""
    if phases <= 0:
        raise ValueError("phases must be positive")
    n = len(catalog)
    rng = random.Random(seed)
    cum = _zipf_cum_weights(n, alpha)
    phase_len = -(-num_requests // phases)  # ceiling division
    ranking = list(range(n))
    t = 0
    while t < num_requests:
        rng.shuffle(ranking)
        count = min(phase_len, num_requests - t)
        for rank in rng.choices(range(n), cum_weights=cum, k=count):
            yield catalog.request(ranking[rank], float(t))
            t += 1


def generate(
    name: str,
    catalog: Catalog,
    num_requests: int,
    *,
    seed: int = 0,
    alpha: float = 0.9,
    loop_size: int = 1000,
    hot_set: int = 20,
    burst_len: int = 200,
    calm_len: int = 800,
    phases: int = 4,
) -> Iterator[Request]:
    """Dispatch by workload name; used by the CLI."""
    if name == "zipf":
        return zipf(catalog, num_requests, alpha=alpha, seed=seed)
    if name == "scan":
        return scan(catalog, num_requests)
    if name == "loop":
        return loop(catalog, num_requests, loop_size=loop_size)
    if name == "bursty":
        return bursty(
            catalog,
            num_requests,
            alpha=alpha,
            hot_set=hot_set,
            burst_len=burst_len,
            calm_len=calm_len,
            seed=seed,
        )
    if name == "shift":
        return shifting_zipf(catalog, num_requests, alpha=alpha, phases=phases, seed=seed)
    raise ValueError(f"unknown workload {name!r}; choose from {WORKLOAD_NAMES}")
