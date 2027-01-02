"""Repeated evaluation with paired confidence intervals.

A trace is cut into contiguous segments; every policy is replayed from a cold start on every
segment, so each segment is one sample. For each sample the adaptive policy is compared with
LRU and with the best baseline *on the same segment* (paired differences, in percentage
points), and the samples give a mean and a 95% t-interval. Several traces (e.g. synthetic
seeds) can be given; every segment of every trace is a sample.

Caveat: neighbouring segments of one real trace are not independent (popularity drifts
slowly), so the intervals are somewhat optimistic for a single trace.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cachepilot.bench.simulator import simulate
from cachepilot.bench.sweep import BASELINES, _adaptive_cache
from cachepilot.bench.trace import Request

# Named adaptive-policy variants: the default, fixed margins, and one-component ablations.
VARIANTS: dict[str, dict[str, Any]] = {
    "adaptive": {},
    "fixed-0.25": {"admit_margin": 0.25},
    "fixed-0.5": {"admit_margin": 0.5},
    "fixed-1.0": {"admit_margin": 1.0},
    "no-guard": {"guard": False, "admit_margin": 0.5},
    "no-admission": {"admission": False, "eviction_sample": 4},
    "sampled-eviction": {"eviction_sample": 4},
}

# two-sided 95% Student t critical values for 1..30 degrees of freedom
_T95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


def mean_ci(values: Sequence[float]) -> tuple[float, float]:
    """Mean and half-width of the 95% interval (nan with fewer than two values)."""
    mean = statistics.fmean(values)
    n = len(values)
    if n < 2:
        return mean, math.nan
    t = _T95[n - 2] if n - 1 <= len(_T95) else 1.96
    return mean, t * statistics.stdev(values) / math.sqrt(n)


def split_segments(requests: Sequence[Request], count: int) -> list[Sequence[Request]]:
    """Cut into ``count`` contiguous, nearly equal parts."""
    if count < 1:
        raise ValueError("segments must be at least 1")
    if len(requests) < count:
        raise ValueError(f"cannot split {len(requests)} requests into {count} segments")
    size, extra = divmod(len(requests), count)
    parts, start = [], 0
    for i in range(count):
        end = start + size + (1 if i < extra else 0)
        parts.append(requests[start:end])
        start = end
    return parts


@dataclass(frozen=True, slots=True)
class Sample:
    unit: str
    capacity_fraction: float
    capacity: int
    policy: str
    hit_ratio: float
    byte_hit_ratio: float
    vs_lru: float  # points, same unit and capacity
    vs_best: float  # points over the best baseline on the same unit and capacity

    def as_dict(self) -> dict[str, Any]:
        return {
            "unit": self.unit,
            "capacity_fraction": self.capacity_fraction,
            "capacity": self.capacity,
            "policy": self.policy,
            "hit_ratio": self.hit_ratio,
            "byte_hit_ratio": self.byte_hit_ratio,
            "vs_lru_points": self.vs_lru,
            "vs_best_points": self.vs_best,
        }


def run_evaluation(
    units: Sequence[tuple[str, Sequence[Request]]],
    fractions: Sequence[float],
    variants: Sequence[str] = ("adaptive",),
    *,
    backend: str = "auto",
) -> list[Sample]:
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variant {unknown[0]!r}; choose from {sorted(VARIANTS)}")
    samples: list[Sample] = []
    for label, requests in units:
        sizes: dict[str, int] = {}
        for req in requests:
            sizes[req.key] = req.size
        total = sum(sizes.values())
        mean_size = total / len(sizes)
        for fraction in fractions:
            capacity = max(1, int(total * fraction))
            horizon = max(1, round(capacity / mean_size))
            results = {
                name: simulate(cls(capacity), requests, policy_name=name)
                for name, cls in BASELINES.items()
            }
            for name in variants:
                cache = _adaptive_cache(capacity, horizon, VARIANTS[name], backend)
                results[name] = simulate(cache, requests, policy_name=name)
            lru = results["lru"].hit_ratio
            best = max(results[name].hit_ratio for name in BASELINES)
            for name, r in results.items():
                samples.append(
                    Sample(label, fraction, capacity, name, r.hit_ratio, r.byte_hit_ratio,
                           (r.hit_ratio - lru) * 100, (r.hit_ratio - best) * 100)
                )
    return samples


@dataclass(frozen=True, slots=True)
class Summary:
    policy: str
    capacity_fraction: float
    units: int
    hit_pct: float
    byte_hit_pct: float
    vs_lru: float
    vs_lru_ci: float
    vs_best: float
    vs_best_ci: float
    wins_vs_lru: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "capacity_fraction": self.capacity_fraction,
            "units": self.units,
            "hit_pct": self.hit_pct,
            "byte_hit_pct": self.byte_hit_pct,
            "vs_lru_points": self.vs_lru,
            "vs_lru_ci95": self.vs_lru_ci,
            "vs_best_points": self.vs_best,
            "vs_best_ci95": self.vs_best_ci,
            "wins_vs_lru": self.wins_vs_lru,
        }


def summarize(samples: Sequence[Sample]) -> list[Summary]:
    groups: dict[tuple[float, str], list[Sample]] = {}
    for s in samples:
        groups.setdefault((s.capacity_fraction, s.policy), []).append(s)
    out = []
    for (fraction, policy), group in groups.items():
        lru_mean, lru_ci = mean_ci([s.vs_lru for s in group])
        best_mean, best_ci = mean_ci([s.vs_best for s in group])
        out.append(
            Summary(
                policy, fraction, len(group),
                statistics.fmean(s.hit_ratio for s in group) * 100,
                statistics.fmean(s.byte_hit_ratio for s in group) * 100,
                lru_mean, lru_ci, best_mean, best_ci,
                sum(1 for s in group if s.vs_lru > 1e-9),
            )
        )
    return out


def _pm(value: float, ci: float) -> str:
    half = "   -" if math.isnan(ci) else f"{ci:4.2f}"
    return f"{value:+6.2f} ±{half}"


def format_summary(summaries: Sequence[Summary]) -> str:
    width = max(len(s.policy) for s in summaries)
    head = (
        f"{'policy':<{width}} {'cap%':>5} {'n':>3} {'hit%':>6} {'bytehit%':>8}  "
        f"{'vs_lru (95% CI)':<15}  {'vs_best (95% CI)':<16} {'wins':>5}"
    )
    lines = [head]
    last = None
    for s in summaries:
        if last is not None and s.capacity_fraction != last:
            lines.append("")
        last = s.capacity_fraction
        lines.append(
            f"{s.policy:<{width}} {s.capacity_fraction * 100:>5.1f} {s.units:>3} "
            f"{s.hit_pct:>6.2f} {s.byte_hit_pct:>8.2f}  {_pm(s.vs_lru, s.vs_lru_ci):<15}  "
            f"{_pm(s.vs_best, s.vs_best_ci):<16} {s.wins_vs_lru:>2}/{s.units}"
        )
    return "\n".join(lines)
