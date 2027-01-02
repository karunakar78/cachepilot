"""Adaptive cache: LRU whose admission and eviction decisions use a learned reuse model.

How it works
  * Every request updates a :class:`FeatureTracker` (the same code that builds the offline
    datasets) and an :class:`OnlineLearner`, which retrains a logistic model periodically
    on a sliding window of requests whose labels have matured.
  * Admission: when the cache is full, a missed object is admitted only if its expected
    value (reuse probability x retrieval cost / size) is at least that of the entry it
    would displace. With ``eviction_sample > 1`` the victim is the lowest-value entry among
    that many least recently used ones, instead of always the least recently used.
  * The admission margin is chosen while running: the guard's windows score a few
    candidate margins against the shadow LRU (``admit_margin=None``; pass a number to fix it).
  * Safeguards: until a model exists the cache behaves exactly like LRU. A shadow LRU of the
    same capacity sees the same requests; if the adaptive cache does clearly worse over a
    window, it falls back to plain LRU for a cooldown period and then tries the model again.
    Each consecutive failed trial doubles the cooldown, so a harmful model is tried ever
    less often.

Not thread-safe. Use ``get`` then ``set`` on a miss, as the benchmark simulator does; the
request's size and cost are only known at ``set`` time and are patched into its features.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from itertools import islice
from typing import Any

from cachepilot.base import K, V
from cachepilot.ml.features import FeatureConfig, FeatureTracker
from cachepilot.ml.learner import OnlineLearner, Trainer, logreg_trainer
from cachepilot.policies.lru import LRUCache

_MISS = object()


def _cost(metadata: Mapping[str, Any] | None) -> float:
    return 1.0 if metadata is None else float(metadata.get("cost", 1.0))


# Automatic admission margin: strict admission wins on stable popularity, loose admission on
# noisier traffic, so the cache measures. The default leaves out 1.0: on real traces every
# trial of it cost more than it gained. Pass admit_arms=(0.25, 0.5, 1.0) to include it.
# Keep the constants below in sync with native/src/adaptive.hpp.
DEFAULT_ADMIT_ARMS: tuple[float, ...] = (0.25, 0.5)
_ARM_ALPHA = 0.3  # weight of the newest window in a margin's running score
_ARM_GAP_EARLY = 6  # windows between trials of a non-best margin while learning ...
_ARM_GAP_LATE = 24  # ... and afterwards
_ARM_EARLY_WINDOWS = 60


def resolve_admit(
    admit_margin: float | None, admit_arms: Sequence[float], guard: bool
) -> tuple[float, tuple[float, ...]]:
    """Return ``(margin to start with, margins to select among)``; no arms means fixed."""
    if admit_margin is not None:
        return float(admit_margin), ()
    arms = tuple(float(a) for a in admit_arms)
    if not arms or min(arms) <= 0:
        raise ValueError("admit_arms must be a non-empty sequence of positive margins")
    if len(arms) == 1:
        return arms[0], ()
    if not guard:  # the shadow LRU is what scores the margins
        return 1.0, ()
    return arms[0], arms


@dataclass(frozen=True, slots=True)
class AdaptiveConfig:
    """Every tuning knob of :class:`AdaptiveCache`, in one reusable, documented object.

    Learning
      horizon: a request counts as "reused" if its key returns within this many requests.
          ``None`` means the cache capacity, which works well when sizes are uniform.
      window: how many matured training rows the model learns from (sliding window).
      retrain_every: requests between retrains.
      min_samples: matured rows needed before the first model is trained; until then the
          cache behaves exactly like LRU.
      features: feature windows; ``None`` uses :class:`FeatureConfig` defaults.
      trainer: ``(rows, labels) -> scorer``; ``None`` trains scikit-learn logistic regression.
      max_tracked_keys: bound on per-key history kept in memory; ``None`` is unbounded.
    Decisions
      admission: reject a missed object that looks less valuable than the entry it displaces.
      admit_margin: required ratio of new value to victim value (above 1 is stricter).
        None (the default) picks it while running from ``admit_arms``: each guard window
        is scored against the shadow LRU, the best margin is used most of the time and
        the others are re-tried now and then. Needs the guard; without it 1.0 is used.
      admit_arms: the margins the automatic selection chooses between.
      eviction_sample: pick the victim among this many least recently used entries by value;
          1 is plain LRU eviction.
    Safeguard
      guard: run a shadow LRU and fall back to LRU if the adaptive cache is clearly behind.
      guard_window: requests per comparison window.
      guard_margin: tolerated shortfall in hit ratio, e.g. 0.02 = two points.
      guard_cooldown: base number of windows to stay in LRU mode (doubles on repeat failures).
    """

    horizon: int | None = None
    window: int = 20_000
    retrain_every: int = 10_000
    min_samples: int = 2_000
    features: FeatureConfig | None = None
    trainer: Trainer | None = None
    max_tracked_keys: int | None = None
    admission: bool = True
    admit_margin: float | None = None
    admit_arms: tuple[float, ...] = DEFAULT_ADMIT_ARMS
    eviction_sample: int = 1
    guard: bool = True
    guard_window: int = 5_000
    guard_margin: float = 0.02
    guard_cooldown: int = 2


class AdaptiveCache(LRUCache[K, V]):
    @classmethod
    def from_config(
        cls, capacity: int, config: AdaptiveConfig | None = None
    ) -> AdaptiveCache[K, V]:
        """Build a cache from an :class:`AdaptiveConfig` (defaults if omitted)."""
        config = config or AdaptiveConfig()
        return cls(capacity, **{f.name: getattr(config, f.name) for f in fields(config)})

    def __init__(
        self,
        capacity: int,
        *,
        horizon: int | None = None,
        features: FeatureConfig | None = None,
        window: int = 20_000,
        retrain_every: int = 10_000,
        min_samples: int = 2_000,
        trainer: Trainer | None = None,
        admission: bool = True,
        admit_margin: float | None = None,
        admit_arms: Sequence[float] = DEFAULT_ADMIT_ARMS,
        eviction_sample: int = 1,
        guard: bool = True,
        guard_window: int = 5_000,
        guard_margin: float = 0.02,
        guard_cooldown: int = 2,
        max_tracked_keys: int | None = None,
    ) -> None:
        super().__init__(capacity)
        if eviction_sample < 1:
            raise ValueError("eviction_sample must be at least 1")
        if (admit_margin is not None and admit_margin <= 0) or guard_window <= 0 or (
            guard_cooldown < 1
        ):
            raise ValueError("admit_margin, guard_window and guard_cooldown must be positive")
        self._tracker = FeatureTracker(features, max_keys=max_tracked_keys)
        self._learner = OnlineLearner(
            horizon or capacity,
            trainer or logreg_trainer(self._tracker.config.feature_names),
            window=window,
            retrain_every=retrain_every,
            min_samples=min_samples,
        )
        self._admission = admission
        self._admit_margin, self._arms = resolve_admit(admit_margin, admit_arms, guard)
        self._arm = 0  # index of the margin in use
        self._arm_value: list[float | None] = [None] * len(self._arms)
        self._arm_windows = 0
        self._probe = 0
        self._sample = eviction_sample
        # the request currently being processed: set by get(), consumed by set()
        self._current_key: Any = None
        self._current_row: list[float] | None = None
        self._candidate: tuple[list[float], float] | None = None
        self._planned_victim: Any = None
        # shadow LRU and fallback guard
        self._shadow: LRUCache | None = LRUCache(capacity) if guard else None
        self._shadow_miss_key: Any = None
        self._guard_window = guard_window
        self._guard_margin = guard_margin
        self._guard_cooldown = guard_cooldown
        self._mode = "model"
        self._cooldown = 0
        self._streak = 0  # consecutive failed model trials; lengthens the next fallback
        self._g_n = self._g_hits = self._g_shadow = 0
        self.fallbacks = 0

    # ---- public API ---------------------------------------------------------

    def get(self, key: K, default: V | None = None) -> V | None:
        entry = self._data.get(key)
        if entry is None:
            size, cost = 1, 1.0
        else:
            size, cost = entry.weight, _cost(entry.metadata)
        t = self._tracker.t
        row = list(self._tracker.observe(key, size, cost))
        self._current_key, self._current_row = key, row
        self._learner.observe(t, key, row)
        self._learner.maybe_retrain(t)
        if self._shadow is not None:
            shadow_hit = self._shadow.get(key, _MISS) is not _MISS
            self._shadow_miss_key = None if shadow_hit else key
            self._guard_tick(entry is not None, shadow_hit)
        return super().get(key, default)

    def set(
        self,
        key: K,
        value: V,
        weight: int = 1,
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        cost = _cost(metadata)
        if self._current_row is not None and self._current_key == key:
            row = self._current_row
            row[0], row[1] = weight, cost  # now the request's size and cost are known
            self._current_row, self._current_key = None, None
        else:
            row = list(self._tracker.peek(key, weight, cost))
        self._candidate = (row, cost)
        if self._shadow is not None and self._shadow_miss_key == key:
            self._shadow.set(key, None, weight, metadata)
            self._shadow_miss_key = None
        try:
            return super().set(key, value, weight, metadata)
        finally:
            self._candidate = None
            self._planned_victim = None

    def delete(self, key: K) -> bool:
        if self._shadow is not None:
            self._shadow.delete(key)
        return super().delete(key)

    def clear(self) -> None:
        if self._shadow is not None:
            self._shadow.clear()
        super().clear()

    def adaptive_stats(self) -> dict[str, float | int | str]:
        """Model and overhead counters, for benchmarks and debugging."""
        return {
            "mode": self._mode if self._learner.scorer is not None else "warmup",
            "retrains": self._learner.retrains,
            "train_seconds": self._learner.train_seconds,
            "training_rows": self._learner.buffered,
            "fallbacks": self.fallbacks,
            "admit_margin": self._admit_margin,
            "tracked_keys": self._tracker.tracked_keys,
            "requests": self._tracker.t,
        }

    # ---- policy hooks -------------------------------------------------------

    def _model_active(self) -> bool:
        return self._mode == "model" and self._learner.scorer is not None

    def _admit(self, key: K, weight: int) -> bool:
        if not self._admission or not self._model_active():
            return True
        if self._weight + weight <= self._capacity:
            return True  # nothing has to be displaced
        assert self._candidate is not None  # set() always provides it
        row, cost = self._candidate
        victim = self._pick_victim()
        self._planned_victim = victim
        new_value = self._learner.scorer.predict_proba(row) * cost / weight
        return new_value >= self._admit_margin * self._value(victim)

    def _choose_victim(self) -> K:
        victim, self._planned_victim = self._planned_victim, None
        if victim is not None and victim in self._data:
            return victim
        return self._pick_victim()

    # ---- internals ----------------------------------------------------------

    def _value(self, key: K) -> float:
        """Expected benefit per unit of space of keeping ``key``: p(reuse) x cost / size."""
        entry = self._data[key]
        cost = _cost(entry.metadata)
        row = self._tracker.peek(key, entry.weight, cost)
        return self._learner.scorer.predict_proba(row) * cost / entry.weight

    def _pick_victim(self) -> K:
        if self._sample == 1 or not self._model_active():
            return next(iter(self._order))
        return min(islice(self._order, self._sample), key=self._value)

    def _guard_tick(self, hit: bool, shadow_hit: bool) -> None:
        self._g_n += 1
        self._g_hits += hit
        self._g_shadow += shadow_hit
        if self._g_n < self._guard_window:
            return
        if self._arms and self._mode == "model" and self._learner.scorer is not None:
            self._select_margin((self._g_hits - self._g_shadow) / self._g_n)
        if self._mode == "model":
            behind = self._g_shadow - self._guard_margin * self._g_n
            if self._learner.scorer is not None and self._g_hits < behind:
                self._streak += 1
                self._mode = "fallback"
                # back off: each consecutive failed trial doubles the wait (capped at 32x)
                self._cooldown = self._guard_cooldown * 2 ** min(self._streak - 1, 5)
                self.fallbacks += 1
            elif self._learner.scorer is not None:
                self._streak = 0
        else:
            self._cooldown -= 1
            if self._cooldown <= 0:
                self._mode = "model"
        self._g_n = self._g_hits = self._g_shadow = 0

    def _select_margin(self, advantage: float) -> None:
        """Score the margin that just ran (hit-ratio lead over the shadow LRU) and pick the next.

        Every margin is tried once, in order. After that the best one runs, except that every
        few windows one of the others gets a trial window (more often while learning).
        """
        values = self._arm_value
        old = values[self._arm]
        values[self._arm] = advantage if old is None else old + _ARM_ALPHA * (advantage - old)
        self._arm_windows += 1
        untried = [i for i, v in enumerate(values) if v is None]
        if untried:
            nxt = untried[0]
        else:
            best = max(range(len(values)), key=lambda i: values[i])  # first one on ties
            early = self._arm_windows < _ARM_EARLY_WINDOWS
            if self._arm_windows % (_ARM_GAP_EARLY if early else _ARM_GAP_LATE) == 0:
                others = [i for i in range(len(values)) if i != best]
                nxt = others[self._probe % len(others)]
                self._probe += 1
            else:
                nxt = best
        self._arm = nxt
        self._admit_margin = self._arms[nxt]
