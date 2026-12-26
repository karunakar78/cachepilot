"""Decision-time features computed from the request history.

Leakage rule: the feature row for request ``t`` uses only requests ``0 .. t-1`` plus the
size and cost of request ``t`` itself (known when the request arrives). Time is logical:
distances are measured in number of requests, which keeps features independent of the
trace's clock. Features that depend on cache state (hit/miss history, time since
insertion) are not included; the adaptive policy gets the same features online through
:class:`FeatureTracker`, so training and serving can never drift apart.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import OrderedDict, deque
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


class _KeyState:
    """Everything remembered about one object."""

    __slots__ = ("count", "first", "gap_m2", "gap_mean", "gap_n", "last", "recent")

    def __init__(self, t: int) -> None:
        self.first = t
        self.last = t
        self.count = 1
        self.recent = [t]  # access indices within the largest window, ascending
        self.gap_n = 0  # inter-arrival gaps seen (Welford running mean / variance)
        self.gap_mean = 0.0
        self.gap_m2 = 0.0


class FeatureTracker:
    """Incremental feature extraction, shared by the offline pipeline and the live policy.

    ``observe`` returns the feature row for the request that is arriving now (history only)
    and then records it. ``peek`` returns the row an object would have if it were requested
    next, without changing any state; the adaptive policy uses it to score cached objects.

    ``max_keys`` bounds memory: the least recently seen keys are forgotten and look new if
    they come back. ``None`` (the default, used for offline datasets) keeps everything.
    """

    def __init__(self, config: FeatureConfig | None = None, *, max_keys: int | None = None) -> None:
        if max_keys is not None and max_keys <= 0:
            raise ValueError("max_keys must be positive")
        self.config = config or FeatureConfig()
        self._max_keys = max_keys
        self._keys: OrderedDict[str, _KeyState] = OrderedDict()
        self._t = 0
        self._recent: deque[tuple[str, bool]] = deque()  # last phase_window (key, was_first_ever)
        self._recent_counts: dict[str, int] = {}
        self._recent_new = 0

    @property
    def t(self) -> int:
        """Number of requests observed so far (the index of the next request)."""
        return self._t

    @property
    def tracked_keys(self) -> int:
        return len(self._keys)

    def peek(self, key: str, size: float = 1, cost: float = 1.0) -> tuple[float, ...]:
        return self._row(self._keys.get(key), self._t, size, cost)

    def observe(self, key: str, size: float = 1, cost: float = 1.0) -> tuple[float, ...]:
        t = self._t
        state = self._keys.get(key)
        row = self._row(state, t, size, cost)
        self._update(key, state, t)
        self._t = t + 1
        return row

    # ---- internals ---------------------------------------------------------

    def _row(self, state: _KeyState | None, t: int, size: float, cost: float) -> tuple[float, ...]:
        windows = self.config.windows
        cap = self.config.cap
        if state is None:
            base: tuple[float, ...] = (size, cost, 1, 0, cap, 0, cap, 0.0, 1.0)
            counts: tuple[int, ...] = (0,) * len(windows)
        else:
            since_last = min(t - state.last, cap)
            if state.gap_n == 0:  # only one past access, so no gap yet
                iat_mean, iat_std = float(cap), 0.0
            else:
                iat_mean = min(state.gap_mean, float(cap))
                iat_std = math.sqrt(state.gap_m2 / state.gap_n)
            base = (
                size,
                cost,
                0,
                state.count,
                since_last,
                t - state.first,
                iat_mean,
                iat_std,
                since_last / iat_mean,
            )
            recent = state.recent
            counts = tuple(len(recent) - bisect_left(recent, t - w) for w in windows)
        if self._recent:
            unique_ratio = len(self._recent_counts) / len(self._recent)
            new_ratio = self._recent_new / len(self._recent)
        else:
            unique_ratio = new_ratio = 1.0  # nothing seen yet: treat as all-new
        return (*base, *counts, unique_ratio, new_ratio)

    def _update(self, key: str, state: _KeyState | None, t: int) -> None:
        is_new = state is None
        if state is None:
            self._keys[key] = _KeyState(t)
            if self._max_keys is not None and len(self._keys) > self._max_keys:
                self._keys.popitem(last=False)
        else:
            gap = t - state.last
            state.gap_n += 1
            delta = gap - state.gap_mean
            state.gap_mean += delta / state.gap_n
            state.gap_m2 += delta * (gap - state.gap_mean)
            state.last = t
            state.count += 1
            stale = bisect_left(state.recent, t - self.config.cap)
            if stale:
                del state.recent[:stale]
            state.recent.append(t)
            self._keys.move_to_end(key)
        self._recent.append((key, is_new))
        self._recent_counts[key] = self._recent_counts.get(key, 0) + 1
        self._recent_new += is_new
        if len(self._recent) > self.config.phase_window:
            old_key, old_new = self._recent.popleft()
            remaining = self._recent_counts[old_key] - 1
            if remaining:
                self._recent_counts[old_key] = remaining
            else:
                del self._recent_counts[old_key]
            self._recent_new -= old_new


def extract_features(
    requests: Iterable[Request], config: FeatureConfig | None = None
) -> Iterator[tuple[float, ...]]:
    """Yield one feature row per request, ordered as ``config.feature_names``."""
    tracker = FeatureTracker(config)
    for req in requests:
        yield tracker.observe(req.key, req.size, req.cost)
