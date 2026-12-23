"""Decision-time features computed from the request history.

Leakage rule: the feature row for request ``t`` uses only requests ``0 .. t-1`` plus the
size and cost of request ``t`` itself (known when the request arrives). Time is logical:
distances are measured in number of requests, which keeps features independent of the
trace's clock. Features that depend on cache state (hit/miss history, time since
insertion) need a running cache and are added when the model is wired into the policy.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from cachepilot.bench.trace import Request

_BASE_FEATURES = (
    "size",
    "cost",
    "is_first",
    "total_count",
    "time_since_last",
    "age",
    "iat_mean",
    "iat_std",
    "overdue_ratio",
)
_GLOBAL_FEATURES = ("recent_unique_ratio", "recent_new_ratio")


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """Window sizes, in requests.

    ``windows`` (strictly increasing) are the lookbacks for per-object access counts; the
    largest doubles as the cap for "never seen / very long ago" values. ``phase_window``
    is the lookback for the workload-wide indicators.
    """

    windows: tuple[int, ...] = (100, 1000, 10000)
    phase_window: int = 1000

    def __post_init__(self) -> None:
        if not self.windows:
            raise ValueError("windows must not be empty")
        if any(w <= 0 for w in self.windows):
            raise ValueError("windows must be positive")
        if any(a >= b for a, b in zip(self.windows, self.windows[1:], strict=False)):
            raise ValueError("windows must be strictly increasing")
        if self.phase_window <= 0:
            raise ValueError("phase_window must be positive")

    @property
    def cap(self) -> int:
        return self.windows[-1]

    @property
    def feature_names(self) -> tuple[str, ...]:
        counts = tuple(f"count_w{w}" for w in self.windows)
        return (*_BASE_FEATURES, *counts, *_GLOBAL_FEATURES)


def extract_features(
    requests: Iterable[Request], config: FeatureConfig | None = None
) -> Iterator[tuple[float, ...]]:
    """Yield one feature row per request, ordered as ``config.feature_names``."""
    config = config or FeatureConfig()
    cap = config.cap
    windows = config.windows
    history: dict[str, list[int]] = {}  # key -> indices of its past accesses
    gaps: dict[str, list[float]] = {}  # key -> [count, mean, m2] of inter-arrival gaps
    recent: deque[tuple[str, bool]] = deque()  # last phase_window (key, was_first_ever)
    recent_counts: dict[str, int] = {}
    recent_new = 0

    for t, req in enumerate(requests):
        past = history.get(req.key)

        # ---- features: only information from before request t ----
        if past is None:
            base: tuple[float, ...] = (req.size, req.cost, 1, 0, cap, 0, cap, 0.0, 1.0)
            counts: tuple[int, ...] = (0,) * len(windows)
        else:
            since_last = min(t - past[-1], cap)
            stats = gaps.get(req.key)
            if stats is None:  # only one past access, so no gap yet
                iat_mean, iat_std = float(cap), 0.0
            else:
                iat_mean = min(stats[1], float(cap))
                iat_std = math.sqrt(stats[2] / stats[0])
            base = (
                req.size,
                req.cost,
                0,
                len(past),
                since_last,
                t - past[0],
                iat_mean,
                iat_std,
                since_last / iat_mean,
            )
            counts = tuple(len(past) - bisect_left(past, t - w) for w in windows)
        if recent:
            unique_ratio = len(recent_counts) / len(recent)
            new_ratio = recent_new / len(recent)
        else:
            unique_ratio = new_ratio = 1.0  # nothing seen yet: treat as all-new
        yield (*base, *counts, unique_ratio, new_ratio)

        # ---- state update: request t becomes history ----
        is_new = past is None
        if past is None:
            past = history[req.key] = []
        else:
            gap = t - past[-1]
            stats = gaps.get(req.key)
            if stats is None:
                gaps[req.key] = [1, float(gap), 0.0]
            else:
                stats[0] += 1
                delta = gap - stats[1]
                stats[1] += delta / stats[0]
                stats[2] += delta * (gap - stats[1])
        past.append(t)
        recent.append((req.key, is_new))
        recent_counts[req.key] = recent_counts.get(req.key, 0) + 1
        recent_new += is_new
        if len(recent) > config.phase_window:
            old_key, old_new = recent.popleft()
            remaining = recent_counts[old_key] - 1
            if remaining:
                recent_counts[old_key] = remaining
            else:
                del recent_counts[old_key]
            recent_new -= old_new
