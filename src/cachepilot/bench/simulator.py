"""Trace-driven cache simulator (read-through).

On a miss the object is immediately offered to the cache with its trace size as
weight and its retrieval cost in ``metadata``, as if fetched from a backend. The
cache's own admission logic decides whether it is kept.
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from time import perf_counter_ns

from cachepilot.base import Cache
from cachepilot.bench.trace import Request

_MISS = object()


@dataclass(slots=True)
class SimulationResult:
    policy: str
    capacity: int
    requests: int
    hits: int
    total_bytes: int
    hit_bytes: int
    miss_cost: float
    admissions: int
    rejections: int
    evictions: int
    mean_us: float
    p50_us: float
    p95_us: float
    p99_us: float

    @property
    def hit_ratio(self) -> float:
        return self.hits / self.requests if self.requests else 0.0

    @property
    def byte_hit_ratio(self) -> float:
        return self.hit_bytes / self.total_bytes if self.total_bytes else 0.0

    def as_dict(self) -> dict[str, int | float | str]:
        data: dict[str, int | float | str] = dict(asdict(self))
        data["hit_ratio"] = self.hit_ratio
        data["byte_hit_ratio"] = self.byte_hit_ratio
        return data


def _percentile(sorted_values: Sequence[int], p: float) -> float:
    """Nearest-rank percentile."""
    if not sorted_values:
        return 0.0
    rank = max(1, math.ceil(p / 100 * len(sorted_values)))
    return float(sorted_values[rank - 1])


def simulate(
    cache: Cache, requests: Iterable[Request], *, policy_name: str | None = None
) -> SimulationResult:
    """Replay ``requests`` against ``cache`` and summarise the outcome."""
    before = cache.stats()
    latencies = array("q")  # nanoseconds per request, stored compactly
    count = hits = hit_bytes = total_bytes = 0
    miss_cost = 0.0
    for req in requests:
        start = perf_counter_ns()
        if cache.get(req.key, _MISS) is _MISS:
            cache.set(req.key, None, weight=req.size, metadata={"cost": req.cost})
            hit = False
        else:
            hit = True
        latencies.append(perf_counter_ns() - start)
        count += 1
        total_bytes += req.size
        if hit:
            hits += 1
            hit_bytes += req.size
        else:
            miss_cost += req.cost
    after = cache.stats()
    ordered = sorted(latencies)
    mean_us = sum(ordered) / len(ordered) / 1000 if ordered else 0.0
    return SimulationResult(
        policy=policy_name or type(cache).__name__,
        capacity=cache.capacity,
        requests=count,
        hits=hits,
        total_bytes=total_bytes,
        hit_bytes=hit_bytes,
        miss_cost=miss_cost,
        admissions=after.admissions - before.admissions,
        rejections=after.rejections - before.rejections,
        evictions=after.evictions - before.evictions,
        mean_us=mean_us,
        p50_us=_percentile(ordered, 50) / 1000,
        p95_us=_percentile(ordered, 95) / 1000,
        p99_us=_percentile(ordered, 99) / 1000,
    )
