"""Parameter sweeps for the adaptive policy: one trace, many configurations, one table.

Each configuration is a point in the grid built from ``name=v1,v2,...`` arguments, run at every
requested capacity, next to the baseline policies. The ``vs_lru`` column (hit-ratio difference
in percentage points) is the number to look at: positive means the configuration beats LRU.

``horizon_scale`` multiplies the default reuse horizon (how many average-sized objects fit in
the cache); the other names are :class:`AdaptiveConfig` fields.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from cachepilot.bench.simulator import SimulationResult, simulate
from cachepilot.bench.trace import Request
from cachepilot.policies import FIFOCache, LFUCache, LRUCache

# name -> parser. Booleans are written 0/1 on the command line.
PARAMETERS: dict[str, Any] = {
    "horizon_scale": float,
    "admit_margin": float,
    "admit_arms": lambda text: tuple(float(x) for x in text.split(":")),  # 0.25:0.5
    "admission": lambda text: bool(int(text)),
    "eviction_sample": int,
    "guard": lambda text: bool(int(text)),
    "guard_margin": float,
    "guard_window": int,
    "guard_cooldown": int,
    "window": int,
    "retrain_every": int,
    "min_samples": int,
}
BASELINES = {"lru": LRUCache, "lfu": LFUCache, "fifo": FIFOCache}


@dataclass(frozen=True, slots=True)
class SweepRow:
    config: str
    capacity_fraction: float
    capacity: int
    result: SimulationResult
    vs_lru: float  # hit-ratio difference to LRU, in percentage points
    retrains: int | None
    fallbacks: int | None

    def as_dict(self) -> dict[str, Any]:
        row = {
            "config": self.config,
            "capacity_fraction": self.capacity_fraction,
            "capacity": self.capacity,
            "hit_ratio": self.result.hit_ratio,
            "byte_hit_ratio": self.result.byte_hit_ratio,
            "miss_cost": self.result.miss_cost,
            "evictions": self.result.evictions,
            "vs_lru_points": self.vs_lru,
            "retrains": self.retrains,
            "fallbacks": self.fallbacks,
        }
        return row


def parse_grid(items: Iterable[str]) -> dict[str, list[Any]]:
    """Parse ``name=v1,v2`` arguments into ``{name: [values]}``."""
    grid: dict[str, list[Any]] = {}
    for item in items:
        name, sep, values = item.partition("=")
        if not sep or not values:
            raise ValueError(f"bad grid entry {item!r}: expected name=value1,value2")
        if name not in PARAMETERS:
            raise ValueError(f"unknown parameter {name!r}; choose from {sorted(PARAMETERS)}")
        if name in grid:
            raise ValueError(f"parameter {name!r} given twice")
        try:
            grid[name] = [PARAMETERS[name](v) for v in values.split(",")]
        except ValueError as exc:
            raise ValueError(f"bad value in {item!r}: {exc}") from exc
    return grid


def expand(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Every combination in the grid (a single empty configuration if the grid is empty)."""
    names = list(grid)
    return [dict(zip(names, combo, strict=True)) for combo in itertools.product(*grid.values())]


def _show(value: Any) -> str:
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, tuple):
        return ":".join(f"{x:g}" for x in value)
    return str(value)


def label(config: dict[str, Any]) -> str:
    parts = (f"{k}={_show(v)}" for k, v in config.items())
    return " ".join(parts) or "default"


def _adaptive_cache(capacity: int, base_horizon: int, config: dict[str, Any], backend: str):
    options = dict(config)
    scale = options.pop("horizon_scale", 1.0)
    options["horizon"] = max(1, round(base_horizon * scale))
    if backend in ("auto", "native"):
        try:
            from cachepilot.policies.adaptive_native import FastAdaptiveCache

            return FastAdaptiveCache(capacity, **options)
        except ImportError:
            if backend == "native":
                raise
    from cachepilot.policies.adaptive import AdaptiveCache

    return AdaptiveCache(capacity, **options)


def run_sweep(
    requests: Sequence[Request],
    capacity_fractions: Sequence[float],
    grid: dict[str, list[Any]],
    *,
    backend: str = "auto",
    baselines: Sequence[str] = ("lru", "lfu", "fifo"),
) -> list[SweepRow]:
    if "lru" not in baselines:
        raise ValueError("baselines must include lru (it is the reference for vs_lru)")
    unique: dict[str, int] = {}
    for req in requests:
        unique[req.key] = req.size
    total = sum(unique.values())
    mean_size = total / len(unique)
    configs = expand(grid)

    rows: list[SweepRow] = []
    for fraction in capacity_fractions:
        capacity = max(1, int(total * fraction))
        base_horizon = max(1, round(capacity / mean_size))
        results = {name: simulate(BASELINES[name](capacity), requests, policy_name=name)
                   for name in baselines}
        lru_ratio = results["lru"].hit_ratio
        for name in baselines:
            r = results[name]
            rows.append(SweepRow(name, fraction, capacity, r, (r.hit_ratio - lru_ratio) * 100,
                                 None, None))
        for config in configs:
            cache = _adaptive_cache(capacity, base_horizon, config, backend)
            r = simulate(cache, requests, policy_name="adaptive")
            stats = cache.adaptive_stats()
            rows.append(SweepRow(label(config), fraction, capacity, r,
                                 (r.hit_ratio - lru_ratio) * 100,
                                 stats["retrains"], stats["fallbacks"]))
    return rows


def format_table(rows: Sequence[SweepRow]) -> str:
    width = max(len(r.config) for r in rows)
    head = (
        f"{'config':<{width}} {'cap%':>6} {'hit%':>7} {'bytehit%':>9} "
        f"{'vs_lru':>7} {'retrain':>8} {'fallbk':>7}"
    )
    lines = [head]
    last = None
    for r in rows:
        if last is not None and r.capacity_fraction != last:
            lines.append("")
        last = r.capacity_fraction
        retrains = "-" if r.retrains is None else str(r.retrains)
        fallbacks = "-" if r.fallbacks is None else str(r.fallbacks)
        lines.append(
            f"{r.config:<{width}} {r.capacity_fraction * 100:>6.1f} "
            f"{r.result.hit_ratio * 100:>7.2f} {r.result.byte_hit_ratio * 100:>9.2f} "
            f"{r.vs_lru:>+7.2f} {retrains:>8} {fallbacks:>7}"
        )
    return "\n".join(lines)
