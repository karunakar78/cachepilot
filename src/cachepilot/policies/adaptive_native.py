"""C++ implementation of the adaptive cache, with the same behaviour as ``AdaptiveCache``.

``FastAdaptiveCache`` takes the same arguments and makes the same decisions as
:class:`cachepilot.policies.adaptive.AdaptiveCache`, but the per-request work (feature
tracking, scoring, delayed-label bookkeeping, admission and the guard) runs in C++. Training
stays in Python: a custom ``trainer`` receives numpy arrays ``(rows, labels)`` instead of lists.

Differences from the pure-Python class: keys must be ``str``, and it needs the optional
``cachepilot-native`` package (``uv sync --group native``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cachepilot.base import Cache, _require_positive_int
from cachepilot.ml.features import FeatureConfig
from cachepilot.ml.learner import logreg_trainer
from cachepilot.policies.adaptive import DEFAULT_ADMIT_ARMS, AdaptiveConfig, resolve_admit

try:
    from cachepilot_native import NativeAdaptiveCache as _NativeAdaptiveCache
except ImportError as exc:  # pragma: no cover - exercised only without the extension
    raise ImportError(
        "FastAdaptiveCache needs the C++ extension: run `uv sync --group native` "
        "(requires a C++17 compiler), or use cachepilot.AdaptiveCache"
    ) from exc


class FastAdaptiveCache(_NativeAdaptiveCache):
    def __init__(
        self,
        capacity: int,
        *,
        horizon: int | None = None,
        features: FeatureConfig | None = None,
        window: int = 20_000,
        retrain_every: int = 10_000,
        min_samples: int = 2_000,
        trainer: Any = None,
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
        _require_positive_int("capacity", capacity)
        if eviction_sample < 1:
            raise ValueError("eviction_sample must be at least 1")
        if (admit_margin is not None and admit_margin <= 0) or guard_window <= 0 or (
            guard_cooldown < 1
        ):
            raise ValueError("admit_margin, guard_window and guard_cooldown must be positive")
        if max_tracked_keys is not None and max_tracked_keys <= 0:
            raise ValueError("max_keys must be positive")
        margin, arms = resolve_admit(admit_margin, admit_arms, guard)
        config = features or FeatureConfig()
        horizon = horizon or capacity
        if min(horizon, window, retrain_every, min_samples) <= 0:
            raise ValueError("horizon, window, retrain_every and min_samples must be positive")
        super().__init__(
            capacity,
            list(config.windows),
            config.phase_window,
            horizon,
            window,
            retrain_every,
            min_samples,
            trainer or logreg_trainer(config.feature_names),
            admission,
            margin,
            list(arms),
            eviction_sample,
            guard,
            guard_window,
            guard_margin,
            guard_cooldown,
            max_tracked_keys or 0,
        )

    @classmethod
    def from_config(
        cls, capacity: int, config: AdaptiveConfig | None = None
    ) -> FastAdaptiveCache:
        """Build a cache from an :class:`AdaptiveConfig` (defaults if omitted)."""
        config = config or AdaptiveConfig()
        names = (
            "horizon features window retrain_every min_samples trainer max_tracked_keys "
            "admission admit_margin admit_arms eviction_sample guard guard_window guard_margin "
            "guard_cooldown"
        ).split()
        return cls(capacity, **{name: getattr(config, name) for name in names})


Cache.register(FastAdaptiveCache)
